// bun scripts/bench-web/server.ts — same-origin viewer for oxidize-c serve.
// Only the configured model endpoint is reachable; never proxy arbitrary URLs.
import { join } from 'node:path';

const upstream = new URL(Bun.env.OXIDIZE_URL ?? 'http://127.0.0.1:8080');
const port = Number(Bun.env.PORT ?? 18986);
const auth = new Headers({ 'Content-Type': 'application/json' });
if (Bun.env.OXIDIZE_API_KEY) auth.set('Authorization', `Bearer ${Bun.env.OXIDIZE_API_KEY}`);
const assets = new Map(['index.html', 'bench.css', 'bench.js'].map(name => [
  name === 'index.html' ? '/' : '/' + name, Bun.file(join(import.meta.dir, name)),
]));
const error = (message: string, status = 400) => Response.json({ error: message }, { status });
const server = Bun.serve({
  hostname: '127.0.0.1', port, idleTimeout: 240, maxRequestBodySize: 2 * 1024 * 1024,
  async fetch(req) {
    const url = new URL(req.url);
    if (!['127.0.0.1', 'localhost'].includes(url.hostname) ||
        (req.headers.has('Origin') && req.headers.get('Origin') !== url.origin))
      return error('Use this server over a local connection.', 403);
    const asset = assets.get(url.pathname);
    if (asset && req.method === 'GET') return new Response(asset, { headers: {
      'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
      'Content-Security-Policy': "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
    } });
    try {
      if (url.pathname === '/api/info' && req.method === 'GET') {
        const r = await fetch(new URL('/v1/models', upstream), { headers: auth, signal: AbortSignal.timeout(5000), redirect: 'error' });
        if (!r.ok) return error(`Model server returned ${r.status}.`, 502);
        const { data } = await r.json() as { data: { id: string }[] };
        if (!data?.[0]?.id || data[0].id === 'placeholder') return error('No model loaded.', 503);
        return Response.json({ model: data[0].id, device: Bun.env.OXIDIZE_DEVICE_LABEL,
          expires: Bun.env.OXIDIZE_EXPIRES }, { headers: { 'Cache-Control': 'no-store' } });
      }
      if (url.pathname !== '/api/run' || req.method !== 'POST') return error('Not found.', 404);
      if (!req.headers.get('content-type')?.startsWith('application/json')) return error('Expected JSON.', 415);
      const input = await req.json().catch(() => null) as Record<string, unknown> | null;
      if (!input || typeof input.prompt !== 'string' || !input.prompt.trim()) return error('Enter a prompt.');
      const { prompt, max_tokens, temperature, reasoning_effort, seed, cache_prompt } = input;
      if (typeof max_tokens !== 'number' || !Number.isInteger(max_tokens) || max_tokens < 1 || max_tokens > 8192 ||
          typeof temperature !== 'number' || !(temperature >= 0 && temperature <= 2) ||
          typeof seed !== 'number' || !Number.isInteger(seed) || seed < 0 || seed > 2147483647 ||
          typeof reasoning_effort !== 'string' || !['low', 'medium', 'high', 'xhigh'].includes(reasoning_effort))
        return error('Invalid generation settings.');
      const r = await fetch(new URL('/v1/chat/completions', upstream), {
        method: 'POST', headers: auth, signal: req.signal, redirect: 'error',
        body: JSON.stringify({ stream: true, timings: true, max_tokens, temperature, seed,
          reasoning_effort, cache_prompt: cache_prompt === true, messages: [{ role: 'user', content: prompt }] }),
      });
      if (!r.ok || !r.headers.get('Content-Type')?.startsWith('text/event-stream')) {
        await r.body?.cancel();
        return error(`Expected an oxidize-c stream, got HTTP ${r.status}.`, 502);
      }
      return new Response(r.body, { headers: { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' } });
    } catch {
      return error('Cannot reach the model. Check oxidize-c serve and the SSH tunnel.', 502);
    }
  },
});
console.log(`Inference bench: ${server.url}`);
