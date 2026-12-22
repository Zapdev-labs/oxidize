const $ = id => document.getElementById(id);
const number = (n, places = 0) => Number.isFinite(n)
  ? n.toLocaleString('en-US', { minimumFractionDigits: places, maximumFractionDigits: places }) : '—';
const prompts = {
  code: 'Write a concise Python function for binary search on a sorted list of integers. Return -1 when not found. Include two tests.',
  explain: 'Explain how the seasons on Earth arise in three paragraphs. Include an example from Australia.',
  small: 'In one word, what is the capital of Japan?',
  custom: '',
};

// Read static files on demand. Never serialize the live DOM, which may
// contain previous prompts and answers.
const edits = {
  html: {
    path: '/',
    task: 'Apply these two copy edits in this HTML: change the main heading to "Model performance" and the Run prompt label to "Generate answer". Output the complete updated file in one HTML code block. Keep all other markup intact.',
  },
  javascript: {
    path: '/bench.js',
    task: 'Modify this JavaScript file: keep only the last 10 runs instead of 20, and rename the JSON download file to model-bench.json. Return the full edited file in a single JavaScript code block without any other changes.',
  },
};

// Vary records without changing the prompt between trials. Only the server's
// tokenizer can supply the actual input length. Never derive rates from bytes.
function archive(k) {
  const cities = ['Paris', 'London', 'Dallas', 'Sydney', 'Boston', 'Berlin', 'Madrid'];
  const rows = Math.floor((k * 1024 - 240) / 21);
  const lines = ['Find the three project codes in this archive. Ignore shipping records.'];
  for (let i = 0; i < rows; i++) {
    if (i === Math.floor(rows / 10)) lines.push('Project Violet Orchard has code OAK-52197.');
    if (i === Math.floor(rows / 2)) lines.push('Project Amber Ferry has code FOX-61342.');
    if (i === Math.floor(rows * 0.9)) lines.push('Project Crimson Lantern has code RED-80761.');
    lines.push(`Entry ${i}: the ${cities[i % 7]} office shipped a watch from ${cities[(i * 3 + 1) % 7]} on Monday. Quantity: ${100 + (i * 43) % 900}.`);
  }
  lines.push('What are the exact codes for Violet Orchard, Amber Ferry, and Crimson Lantern? Reply with only these three codes, in order, separated by commas.');
  return lines.join('\n');
}

const history = [];
const table = document.querySelector('table');
const editor = $('prompt');
const run = $('run');
const submitLabel = [...run.childNodes];
const locked = [...document.querySelectorAll('form input, form textarea, form select'), $('clear')];
let active, server, deadline;

async function connect() {
  const button = $('connect');
  button.disabled = true;
  button.textContent = 'Connecting';
  button.dataset.state = '';
  run.disabled = !active;
  try {
    const response = await fetch('/api/info');
    const info = await response.json();
    if (!response.ok) throw new Error(info.error);
    server = info;
    $('model').textContent = info.model;
    $('device').textContent = [info.device, 'Single stream'].filter(Boolean).join(' · ');
    button.dataset.state = 'ready';
    button.textContent = 'Connected';
    run.disabled = false;
    clearTimeout(deadline);
    if (info.expires) {
      const end = new Date(info.expires);
      $('expires').textContent = `Ends ${end.toISOString().slice(11, 16)} UTC`;
      deadline = setTimeout(() => {
        $('expires').textContent = 'Session ended';
        button.dataset.state = 'offline';
        button.textContent = 'Reconnect';
        run.disabled = !active;
      }, Math.max(0, end - Date.now()));
    }
    if (!active) notice('Run a prompt to see the streamed answer.');
  } catch (error) {
    button.dataset.state = 'offline';
    button.textContent = 'Reconnect';
    notice(error.message, true);
  } finally {
    button.disabled = false;
  }
}
function notice(text, error = false) {
  $('notice').textContent = text;
  $('notice').classList.toggle('error', error);
}
function promptInfo() {
  $('promptInfo').textContent = `${number(editor.value.length)} characters`;
}
async function preset() {
  const key = $('example').value;
  const edit = edits[key];
  if (edit && !prompts[key]) {
    editor.value = '';
    promptInfo();
    try {
      const response = await fetch(edit.path);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const source = (await response.text()).trim();
      prompts[key] = `${edit.task}\n\n\`\`\`${key}\n${source}\n\`\`\``;
    } catch (error) {
      if ($('example').value === key) notice(`Could not load ${edit.path}: ${error.message}`, true);
      return;
    }
    if ($('example').value !== key) return;
  }
  editor.value = prompts[key] ?? archive(Number(key));
  editor.scrollTop = 0;
  promptInfo();
}
function controls() {
  for (const control of locked) control.disabled = !!active;
  $('seed').disabled = !!active || $('temperature').valueAsNumber === 0;
  $('reuse').disabled = !!active || $('temperature').valueAsNumber !== 0;
  if ($('temperature').valueAsNumber !== 0) $('reuse').checked = false;
  $('connect').disabled = !!active;
  run.disabled = !active && $('connect').dataset.state !== 'ready';
  if (active) run.textContent = 'Stop';
  else run.replaceChildren(...submitLabel);
  for (const load of table.querySelectorAll('button')) load.disabled = !!active;
}
function options() {
  return { prompt: editor.value, max_tokens: $('budget').valueAsNumber,
    temperature: $('temperature').valueAsNumber, reasoning_effort: $('effort').value,
    seed: $('seed').valueAsNumber || 0, cache_prompt: $('reuse').checked };
}
function prefillRate(m) {
  return m.prompt_tokens === m.cached_tokens ? '—' : number(m.prefill_tps, 1);
}
function metrics(m = {}) {
  $('ttft').textContent = number(m.ttft_ms, 1);
  $('prefill').textContent = prefillRate(m);
  $('decode').textContent = number(m.decode_tokens ? m.decode_tps : null, 1);
  $('input').textContent = number(m.prompt_tokens);
  $('cached').textContent = number(m.cached_tokens);
  $('generated').textContent = number(m.completion_tokens);
  $('steps').textContent = number(m.verification_steps);
  $('stats').textContent = m.verification_steps ? `${number(m.decode_tokens / m.verification_steps, 2)} tokens / pass` : '';
}
function select(record) {
  const { settings: s, timings: m } = record;
  $('example').value = record.preset;
  editor.value = s.prompt;
  editor.scrollTop = 0;
  $('effort').value = s.reasoning_effort;
  $('budget').value = s.max_tokens;
  $('seed').value = s.seed;
  $('temperature').value = s.temperature;
  $('reuse').checked = s.cache_prompt;
  $('answer').textContent = record.answer;
  $('stream').scrollTop = 0;
  $('copy').disabled = !record.answer;
  $('visible').textContent = number(record.visible_ms, 1);
  $('elapsed').textContent = number(record.total_ms / 1000, 2);
  metrics(m);
  promptInfo();
  controls();
  finish(record);
}
function finish(record) {
  const limited = record.finish_reason === 'length';
  $('phase').textContent = limited ? 'Token limit reached' : 'Complete';
  notice(record.answer.trim() ? '' : limited ? 'No visible answer yet. Increase max tokens or reduce effort.' : 'No visible answer.');
  for (const [index, button] of [...table.querySelectorAll('button')].entries()) {
    button.setAttribute('aria-current', String(record === history[index]));
  }
}
function save(record) {
  history.unshift(record);
  if (history.length > 20) { history.pop(); table.deleteRow(-1); }
  table.hidden = false;
  $('empty').hidden = true;
  $('export').disabled = false;
  const row = table.tBodies[0].insertRow(0);
  const load = document.createElement('button');
  load.className = 'text';
  load.title = 'Restore prompt, settings and answer';
  load.textContent = record.settings.prompt.trim().slice(0, 100);
  load.onclick = () => select(record);
  row.insertCell().append(load);
  const m = record.timings;
  for (const text of [number(m.prompt_tokens), number(m.cached_tokens), number(m.completion_tokens),
    number(m.ttft_ms, 1), prefillRate(m), number(m.decode_tokens ? m.decode_tps : null, 1),
    number(record.visible_ms, 1), number(record.total_ms / 1000, 2)]) row.insertCell().textContent = text;
  finish(record);
}

// TCP and UTF-8 boundaries need not coincide with an SSE event. A heartbeat
// is not a token, and a clean socket close is not a successful completion.
async function* events(body) {
  let pending = '';
  for await (const block of body.pipeThrough(new TextDecoderStream())) {
    pending += block;
    const lines = pending.split('\n');
    pending = lines.pop();
    for (const line of lines) {
      if (!line.startsWith('data:')) continue;
      const data = line.slice(5).trim();
      if (data === '[DONE]') return;
      yield JSON.parse(data);
    }
  }
  throw new Error('Stream ended early. Check the connection and prompt length.');
}
async function start(event) {
  event.preventDefault();
  if (active) { active.abort(); return; }
  const settings = options();
  if (!settings.prompt.trim()) { editor.focus(); notice('Enter a prompt first.', true); return; }
  active = new AbortController();
  const record = { ...server, started: new Date().toISOString(), settings, preset: $('example').value, visible_ms: null };
  controls();
  metrics();
  const output = document.createTextNode('');
  $('answer').replaceChildren(output);
  $('copy').disabled = true;
  $('phase').textContent = 'Prefilling';
  $('visible').textContent = '—';
  notice('Waiting for the first model token…');
  const start = performance.now();
  const clock = () => { $('elapsed').textContent = number((performance.now() - start) / 1000, 2); };
  clock();
  const timer = setInterval(clock, 80);
  try {
    const res = await fetch('/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings), signal: active.signal });
    if (!res.ok) throw new Error((await res.json()).error);
    for await (const event of events(res.body)) {
      active.signal.throwIfAborted();
      if (event.error) throw new Error(event.error.message ?? event.error);
      if (event.timings) {
        record.timings = event.timings;
        metrics(event.timings);
        if (event.timings.phase === 'prefill') {
          $('phase').textContent = 'Decoding';
          notice('Generating. Private reasoning counts toward the token limit.');
        }
      }
      const choice = event.choices?.[0];
      if (choice?.finish_reason) record.finish_reason = choice.finish_reason;
      const part = choice?.delta?.content;
      if (!part) continue;
      if (record.visible_ms === null && part.trim()) {
        record.visible_ms = performance.now() - start;
        $('visible').textContent = number(record.visible_ms, 1);
        notice('');
        $('phase').textContent = 'Streaming';
      }
      const view = $('stream');
      const follow = view.scrollHeight - view.scrollTop - view.clientHeight < 35;
      output.appendData(part);
      if (follow) view.scrollTop = view.scrollHeight;
    }
    active.signal.throwIfAborted();
    record.total_ms = performance.now() - start;
    if (record.timings?.phase !== 'done' || !record.finish_reason)
      throw new Error('No complete timing record. Check the context limit and the oxidize-c server version.');
    record.answer = output.data;
    save(record);
  } catch (error) {
    $('phase').textContent = active.signal.aborted ? 'Stopped' : 'Request failed';
    notice(active.signal.aborted ? 'Stopped. Partial runs are not saved.' : error.message, !active.signal.aborted);
  } finally {
    clearInterval(timer);
    $('elapsed').textContent = number((record.total_ms ?? performance.now() - start) / 1000, 2);
    $('copy').disabled = !output.length;
    active = null;
    controls();
  }
}
$('example').onchange = preset;
editor.oninput = () => { $('example').value = 'custom'; promptInfo(); };
editor.onkeydown = e => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && !run.disabled) {
    e.preventDefault(); $('form').requestSubmit();
  }
};
$('form').onsubmit = start;
$('temperature').oninput = controls;
$('clear').onclick = () => { $('example').value = 'custom'; preset(); editor.focus(); };
$('guide').onclick = () => document.querySelector('dialog').showModal();
$('close').onclick = () => document.querySelector('dialog').close();
$('connect').onclick = connect;
$('copy').onclick = async () => {
  try { await navigator.clipboard.writeText($('answer').textContent); $('copy').textContent = 'Copied'; }
  catch { $('copy').textContent = 'Copy denied'; }
  setTimeout(() => { $('copy').textContent = 'Copy text'; }, 1500);
};
$('export').onclick = () => {
  const link = document.createElement('a');
  link.download = 'oxidize-runs.json';
  link.href = URL.createObjectURL(new Blob([JSON.stringify(history, null, 2)], { type: 'application/json' }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
};
preset();
controls();
connect();
