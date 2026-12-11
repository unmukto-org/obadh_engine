// Installs the packed library into each consumer project, builds it, serves the result and types
// in it with Chromium: the wasm and the worker must be found under every bundler the README names.
//
//   node web/fixtures/consumers/run.mjs [obadh-engine-x.y.z.tgz] [project ...]
//
// Without a tarball, the built package in web/packages/obadh is packed first (`npm run build`
// there before). The projects are copied to target/consumers/ and installed there; the model files
// are the engine's test bundle, served from another origin as a model host would be.
import { spawn, execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from '@playwright/test';

const here = fileURLToPath(new URL('.', import.meta.url));
const root = resolve(here, '../../..');
const pkg = join(root, 'web/packages/obadh');
const work = join(root, 'target/consumers');
const bundleDir = join(root, 'target/web-test-bundle');

const PROJECTS = {
  plain: { out: 'out' },
  vite: { out: 'dist', dev: ['npx', 'vite', '--host', '127.0.0.1', '--strictPort', '--port'] },
  webpack: { out: 'dist' },
  esbuild: { out: 'dist' },
  next: { out: 'out' },
};
const TIER = { 'bn.fst': 1, 'en_bn_loanwords.fst': 1, 'translit.bin': 1, 'obadh-lm.obnlm': 2, 'ranker.obrank': 2 };
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.json': 'application/json',
  '.wasm': 'application/wasm',
  '.css': 'text/css',
  '.txt': 'text/plain',
  '.map': 'application/json',
};

const args = process.argv.slice(2);
const tarballArg = args.find((a) => a.endsWith('.tgz'));
const chosen = args.filter((a) => !a.endsWith('.tgz'));
const names = chosen.length ? chosen : Object.keys(PROJECTS);

const run = (cmd, argv, cwd, env = {}) =>
  execFileSync(cmd, argv, { cwd, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, NEXT_TELEMETRY_DISABLED: '1', ...env } });

function listen(server) {
  return new Promise((ok) => server.listen(0, '127.0.0.1', () => ok(`http://127.0.0.1:${server.address().port}`)));
}

/** The test bundle with a manifest, from its own origin and with the CORS headers a model host sends. */
async function modelServer() {
  if (!existsSync(join(bundleDir, 'bn.fst'))) {
    run('cargo', ['run', '--locked', '--quiet', '--example', 'fixture_bundle', '--', bundleDir], root);
  }
  const files = readdirSync(bundleDir).filter((n) => n in TIER);
  const server = createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    res.setHeader('access-control-allow-origin', '*');
    if (url.pathname === '/manifest.json') {
      const origin = `http://${req.headers.host}`;
      const manifest = {
        files: files.map((name) => {
          const b = readFileSync(join(bundleDir, name));
          return { name, url: `${origin}/${name}`, size: b.length, sha256: createHash('sha256').update(b).digest('hex'), tier: TIER[name] };
        }),
      };
      res.setHeader('content-type', 'application/json');
      return res.end(JSON.stringify(manifest));
    }
    const name = url.pathname.slice(1);
    if (!files.includes(name)) return res.writeHead(404).end();
    res.setHeader('content-type', 'application/octet-stream');
    res.end(readFileSync(join(bundleDir, name)));
  });
  return { server, url: await listen(server) };
}

/** A static server for a built project. */
async function staticServer(dir) {
  const server = createServer((req, res) => {
    let path = normalize(join(dir, decodeURIComponent(new URL(req.url, 'http://x').pathname)));
    if (!path.startsWith(dir)) return res.writeHead(403).end();
    if (existsSync(path) && statSync(path).isDirectory()) path = join(path, 'index.html');
    if (!existsSync(path)) return res.writeHead(404).end();
    res.setHeader('content-type', TYPES[extname(path)] ?? 'application/octet-stream');
    res.end(readFileSync(path));
  });
  return { server, url: await listen(server) };
}

/** Starts the library on the page and types a word: what a consumer must be able to do. */
async function check(browser, url, models) {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  try {
    await page.goto(`${url}/?models=${encodeURIComponent(`${models}/manifest.json`)}`);
    await page.waitForFunction(() => window.consumer, null, { timeout: 30000 });
    const started = await page.evaluate(() => window.consumer);
    if (started.error) throw new Error(started.error);
    if (started.mode !== 'worker' || started.tier !== 2) throw new Error(`started as ${JSON.stringify(started)}`);
    await page.focus('#field');
    await page.keyboard.type('ami');
    await page.waitForFunction(() => document.querySelectorAll('#bar [role=option]').length > 1, null, { timeout: 10000 });
    await page.keyboard.type(' ');
    const value = await page.$eval('#field', (el) => el.value);
    if (value !== 'আমি ') throw new Error(`the field holds ${JSON.stringify(value)}`);
    if (errors.length) throw new Error(errors.join('; '));
  } finally {
    await page.close();
  }
}

async function freePort() {
  const s = createServer();
  const url = await listen(s);
  await new Promise((ok) => s.close(ok));
  return Number(new URL(url).port);
}

/** Runs the project's dev server and checks the page it serves. */
async function checkDev(browser, dir, command, models) {
  const port = await freePort();
  const [cmd, ...argv] = command;
  const child = spawn(cmd, [...argv, String(port)], { cwd: dir, stdio: 'ignore', env: process.env });
  try {
    const url = `http://127.0.0.1:${port}`;
    for (let i = 0; ; i++) {
      try {
        if ((await fetch(url)).ok) break;
      } catch {
        if (i > 100) throw new Error('the dev server did not start');
      }
      await new Promise((ok) => setTimeout(ok, 200));
    }
    await check(browser, url, models);
  } finally {
    child.kill();
  }
}

mkdirSync(work, { recursive: true });
let tarball = tarballArg && resolve(tarballArg);
if (!tarball) {
  if (!existsSync(join(pkg, 'dist/index.js'))) throw new Error('build the package first: npm run build in web/packages/obadh');
  const name = run('npm', ['pack', '--silent', '--pack-destination', work], pkg).toString().trim().split('\n').pop();
  tarball = join(work, name);
}

const models = await modelServer();
const browser = await chromium.launch();
const failures = [];
try {
  for (const name of names) {
    const project = PROJECTS[name];
    if (!project) throw new Error(`no consumer project ${name}`);
    const dir = join(work, name);
    process.stdout.write(`${name}: `);
    try {
      rmSync(dir, { recursive: true, force: true });
      cpSync(join(here, name), dir, { recursive: true });
      cpSync(join(here, 'app.js'), join(dir, 'src/app.js'));
      const manifest = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));
      manifest.dependencies['obadh-engine'] = `file:${tarball}`;
      writeFileSync(join(dir, 'package.json'), JSON.stringify(manifest, null, 2));
      run('npm', ['install', '--no-audit', '--no-fund', '--loglevel=error'], dir);
      run('npm', ['run', 'build'], dir);
      const site = await staticServer(join(dir, project.out));
      try {
        await check(browser, site.url, models.url);
      } finally {
        site.server.close();
      }
      if (project.dev) await checkDev(browser, dir, project.dev, models.url);
      console.log(project.dev ? 'build and dev server pass' : 'pass');
    } catch (e) {
      const detail = [e.message, e.stderr?.toString().trim().split('\n').slice(-15).join('\n')].filter(Boolean).join('\n');
      console.log(`FAIL\n${detail}`);
      failures.push(name);
    }
  }
} finally {
  await browser.close();
  models.server.close();
}
if (failures.length) {
  console.error(`failed: ${failures.join(', ')}`);
  process.exit(1);
}
