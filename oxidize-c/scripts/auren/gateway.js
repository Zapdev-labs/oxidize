import { createHash, timingSafeEqual } from 'node:crypto';
import { parseCall } from './tools.js';

const model = 'Auren-Flash-EXL3-4bit';
const info = { id: model, object: 'model', created: 0, owned_by: 'Zapdev-Labs' };
// Run from a private directory containing the checkpoint, the native server's
// api.key and the SHA-256 hex digest of a different bearer key in gateway.sha256.
const digest = (await Bun.file(process.env.AUREN_DIGEST_FILE ?? 'gateway.sha256').text()).trim();
const upstreamKey = (await Bun.file('api.key').text()).trim();
if (!/^[0-9a-f]{64}$/i.test(digest) || !upstreamKey) throw Error('Invalid gateway credentials');
const verifier = Buffer.from(digest, 'hex');
const headers = { authorization: `Bearer ${upstreamKey}`, 'content-type': 'application/json' };
const upstream = 'http://127.0.0.1:8080/v1';
const encoder = new TextEncoder();
const json = (data, status = 200) => Response.json(data, { status, headers: { 'cache-control': 'no-store' } });
function error(status, message, type = 'invalid_request_error') {
  return json({ error: { message, type, code: null, param: null } }, status);
}
function authorized(req) {
  const match = /^Bearer (\S+)$/i.exec(req.headers.get('authorization') ?? '');
  return match && timingSafeEqual(verifier, createHash('sha256').update(match[1]).digest());
}

async function* lines(stream) {
  const decoder = new TextDecoder();
  let rest = '';
  for await (const bytes of stream) {
    rest += decoder.decode(bytes, { stream: true });
    let from = 0, end;
    while ((end = rest.indexOf('\n', from)) >= 0) {
      yield rest.slice(from, end);
      from = end + 1;
    }
    rest = rest.slice(from);
  }
  if (rest || decoder.decode()) throw Error('Incomplete record');
}

// Keep the trusted checkpoint template compiled. Only one request owns this
// pipe and the GPU at a time; cancellation must still consume its render reply.
const renderer = Bun.spawn(['python3', '-u', `${import.meta.dir}/render.py`], { stdin: 'pipe', stdout: 'pipe', stderr: 'ignore' });
renderer.exited.then(() => process.exit(1));
const prompts = lines(renderer.stdout);
async function render(input) {
  renderer.stdin.write(JSON.stringify(input) + '\n');
  await renderer.stdin.flush();
  const { value } = await prompts.next();
  const prompt = JSON.parse(value);
  if (!prompt || prompt.includes('\0') || Buffer.byteLength(prompt) > 12 * 1024 * 1024) throw Error('Invalid prompt');
  return prompt;
}

const object = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const usableName = s => typeof s === 'string' && /^[\w.-]{1,128}$/.test(s) && !['user', 'self', 'commentary'].includes(s);
function prepare(body) {
  const limit = body.max_completion_tokens ?? body.max_tokens ?? 4096;
  if (!Number.isInteger(limit) || limit < 1 || limit > 32768) throw Error('Token limit must be between 1 and 32768');
  if ((body.n ?? 1) !== 1) throw Error('Only one generation at a time is supported');
  if (body.stream != null && typeof body.stream !== 'boolean') throw Error('stream must be boolean');
  if (!['none', 'auto'].includes(body.tool_choice ?? 'auto')) throw Error('Use tool_choice auto or none');
  const effort = body.reasoning_effort ?? 'low';
  if (!['low', 'medium', 'high', 'xhigh'].includes(effort)) throw Error('Invalid reasoning_effort');
  if (!Array.isArray(body.messages) || !body.messages.length) throw Error('Expected messages');
  const history = new Map();
  const messages = body.messages.map(m => {
    if (!['system', 'developer', 'user', 'assistant', 'tool'].includes(m?.role)) throw Error('Unknown role');
    let content = m.content ?? '';
    if (Array.isArray(content)) {
      content = content.map(p => {
        if (!['text', 'input_text', 'output_text'].includes(p?.type) || typeof p.text !== 'string') throw Error('Only text input is supported');
        return p.text;
      }).join('');
    }
    if (typeof content !== 'string' || content.includes('\0')) throw Error('Invalid content');
    const message = { role: m.role, content };
    if (m.role === 'assistant' && m.tool_calls?.length) {
      message.tool_calls = m.tool_calls.map(c => {
        const { name, arguments: value } = c.function;
        const args = typeof value === 'string' ? JSON.parse(value) : value;
        if (!usableName(name) || !object(args) || typeof c.id !== 'string' || !c.id) throw Error('Invalid tool call');
        history.set(c.id, name);
        return { type: 'function', id: c.id, function: { name, arguments: args } };
      });
    } else if (m.role === 'tool') {
      message.name = history.get(m.tool_call_id) ?? m.name;
      if (!usableName(message.name)) throw Error('Unpaired tool result');
    }
    return message;
  });
  const schemas = new Map();
  const tools = body.tool_choice === 'none' ? [] : (body.tools ?? []);
  if (!Array.isArray(tools)) throw Error('Expected a list of tools');
  for (const tool of tools) {
    const fn = tool?.function;
    if (tool?.type !== 'function' || !usableName(fn?.name) || !object(fn.parameters ?? {}) || schemas.has(fn.name)) throw Error('Invalid function');
    schemas.set(fn.name, fn.parameters ?? {});
  }
  return { limit, schemas, input: { messages, tools, effort, format: body.response_format } };
}

async function generate(job, emit, signal) {
  signal.throwIfAborted();
  const prompt = await render(job.input);
  const response = await fetch(upstream + '/completions', {
    method: 'POST', headers, signal, redirect: 'error',
    body: JSON.stringify({ stream: true, muse_channels: true, max_tokens: job.limit, prompt }),
  });
  if (!response.ok) throw Error('Engine is unavailable');
  let recipient = null, block = '', text = '', usage;
  const calls = [];
  function closeMessage() {
    if (recipient && recipient !== 'user') calls.push(parseCall(recipient, block, job.schemas));
    recipient = null;
    block = '';
  }
  for await (const line of lines(response.body)) {
    if (!line.startsWith('data: ')) continue;
    const event = JSON.parse(line.slice(6));
    if (event.error) throw Error('Engine rejected generation');
    if (event.recipient) {
      if (recipient || !(event.recipient === 'user' || job.schemas.has(event.recipient) || (event.recipient === 'tool' && job.schemas.size))) throw Error('Invalid recipient');
      recipient = event.recipient;
    } else if (event.end) {
      closeMessage();
    } else if (Number.isInteger(event.prompt_tokens)) {
      const { prompt_tokens, completion_tokens, cached_tokens } = event;
      usage = { prompt_tokens, completion_tokens, total_tokens: prompt_tokens + completion_tokens,
        prompt_tokens_details: { cached_tokens } };
      break;
    } else {
      const piece = event.choices?.[0]?.text;
      if (!recipient || typeof piece !== 'string') throw Error('Unexpected engine record');
      if (recipient === 'user') {
        if (emit) emit({ content: piece });
        else text += piece;
      } else block += piece;
    }
  }
  if (!usage) throw Error('Lost engine connection');
  const truncated = usage.completion_tokens >= job.limit;
  if (!truncated) closeMessage();
  const message = { role: 'assistant', content: text || null };
  if (!truncated && calls.length) {
    message.tool_calls = calls;
    if (emit) emit({ tool_calls: calls.map((c, index) => ({ index, ...c })) });
  }
  return { message, usage, finish_reason: truncated ? 'length' : calls.length ? 'tool_calls' : 'stop' };
}

// Pi can send a short title request while a turn is active. Bound the queue
// and serialize generations rather than racing the shared model cache.
let pending = 0, tail = Promise.resolve();
function enqueue(fn) {
  pending++;
  const job = tail.then(fn);
  const done = () => { pending--; };
  tail = job.then(done, done);
  return job;
}
function stream(job, meta, withUsage, requestSignal) {
  const ctl = new AbortController();
  const signal = AbortSignal.any([requestSignal, ctl.signal, AbortSignal.timeout(900000)]);
  const out = new ReadableStream({
    start(controller) {
      const write = s => { if (!signal.aborted) controller.enqueue(encoder.encode(s)); };
      const send = (choices, usage) => write(`data: ${JSON.stringify({ ...meta, object: 'chat.completion.chunk', choices, usage })}\n\n`);
      const delta = (delta, finish_reason = null) => send([{ index: 0, delta, finish_reason }]);
      delta({ role: 'assistant', content: '' });
      const ping = setInterval(() => write(': keep-alive\n\n'), 8000);
      enqueue(() => generate(job, delta, signal)).then(({ finish_reason, usage }) => {
        delta({}, finish_reason);
        if (withUsage) send([], usage);
        write('data: [DONE]\n\n');
      }, () => {
        write('data: {"error":{"message":"Auren generation failed or returned an invalid tool call","type":"server_error"}}\n\n');
      }).finally(() => {
        clearInterval(ping);
        if (!ctl.signal.aborted) controller.close();
      });
    },
    cancel() { ctl.abort(); },
  });
  return new Response(out, { headers: { 'content-type': 'text/event-stream; charset=utf-8', 'cache-control': 'no-cache, no-store, no-transform', 'x-accel-buffering': 'no' } });
}

Bun.serve({
  hostname: process.env.AUREN_BIND ?? '127.0.0.1', port: 8181, development: false,
  maxRequestBodySize: 8 * 1024 * 1024, idleTimeout: 30,
  async fetch(req, server) {
    if (!authorized(req)) return error(401, 'Invalid API key', 'authentication_error');
    const path = new URL(req.url).pathname;
    if (req.method === 'GET' && (path === '/v1/models' || path === `/v1/models/${model}`)) {
      const ready = await fetch(upstream + '/models', { headers, redirect: 'error', signal: AbortSignal.timeout(3000) }).catch(() => null);
      if (!ready?.ok) return error(503, 'Model is loading', 'server_error');
      await ready.body.cancel();
      return json(path === '/v1/models' ? { object: 'list', data: [info] } : info);
    }
    if (req.method !== 'POST' || path !== '/v1/chat/completions') return error(404, 'Unknown endpoint');
    if (pending >= 4) return error(429, 'Auren is busy', 'rate_limit_error');
    const body = await req.json().catch(() => null);
    if (!object(body)) return error(400, 'Expected a JSON object');
    if (body.model !== model) return error(404, 'Unknown model');
    let job;
    try { job = prepare(body); } catch { return error(400, 'Invalid messages, parameters or tools. Expected text chat and OpenAI functions (auto or none).'); }
    if (pending >= 4) return error(429, 'Auren is busy', 'rate_limit_error');
    server.timeout(req, 0);
    const meta = { id: `chatcmpl-${crypto.randomUUID()}`, created: Math.floor(Date.now() / 1000), model };
    if (body.stream) return stream(job, meta, body.stream_options?.include_usage, req.signal);
    try {
      const signal = AbortSignal.any([req.signal, AbortSignal.timeout(900000)]);
      const { message, finish_reason, usage } = await enqueue(() => generate(job, null, signal));
      return json({ ...meta, object: 'chat.completion', choices: [{ index: 0, message, finish_reason }], usage });
    } catch { return error(502, 'Auren generation failed or returned an invalid tool call', 'server_error'); }
  },
  error() { return error(500, 'Gateway error', 'server_error'); },
});
