// A static server for the browser tests: the package at /, the test bundle at /models/ with its
// manifest at /models/manifest.json, and a log of model requests at /__requests.
import { createHash } from 'node:crypto';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize } from 'node:path';

const pkg = join(import.meta.dirname, '..');
const models = process.env.OBADH_TEST_MODELS ?? join(pkg, '..', '..', '..', 'target', 'web-test-bundle');
const port = Number(process.env.PORT ?? 4173);
const TIER = { 'bn.fst': 1, 'en_bn_loanwords.fst': 1, 'translit.bin': 1, 'bn_emoji.bin': 1, 'obadh-lm.obnlm': 2, 'ranker.obrank': 2 };
const TYPES = { '.js': 'text/javascript', '.wasm': 'application/wasm', '.html': 'text/html', '.json': 'application/json' };
// Model requests by client: a test passes its own id, so tests in parallel keep separate logs.
const requests = new Map();

function manifest(origin, client) {
  const files = readdirSync(models).filter((n) => n in TIER).map((name) => {
    const b = readFileSync(join(models, name));
    return { name, url: `${origin}/models/${client}/${name}`, size: b.length, sha256: createHash('sha256').update(b).digest('hex'), tier: TIER[name] };
  });
  return { files };
}

createServer((req, res) => {
  const url = new URL(req.url, `http://${req.headers.host}`);
  const send = (status, body, type = 'text/plain') => {
    res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store' });
    res.end(body);
  };
  const client = url.searchParams.get('client') ?? 'default';
  if (url.pathname === '/__requests') return send(200, JSON.stringify(requests.get(client) ?? []), 'application/json');
  if (url.pathname === '/__reset') return requests.delete(client), send(200, '[]', 'application/json');
  if (url.pathname === '/models/manifest.json') return send(200, JSON.stringify(manifest(url.origin, client)), 'application/json');
  const model = /^\/models\/([\w-]+)\/([\w.-]+)$/.exec(url.pathname);
  if (model) {
    const [, id, name] = model;
    if (!(name in TIER)) return send(404, 'no such file');
    requests.set(id, [...(requests.get(id) ?? []), name]);
    return send(200, readFileSync(join(models, name)), 'application/octet-stream');
  }
  const path = normalize(join(pkg, url.pathname === '/' ? 'browser/page.html' : url.pathname));
  if (!path.startsWith(pkg)) return send(403, 'no');
  try {
    if (!statSync(path).isFile()) return send(404, 'not found');
    return send(200, readFileSync(path), TYPES[extname(path)] ?? 'application/octet-stream');
  } catch {
    return send(404, 'not found');
  }
}).listen(port, '127.0.0.1');
