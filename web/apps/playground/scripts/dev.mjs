#!/usr/bin/env node
/**
 * `npm run dev`: the playground on the engine in this checkout.
 *
 * Builds the obadh library (the wasm from the Rust crate, then the TypeScript), starts Vite and
 * keeps both current: a change to the crate (src/, Cargo.toml, Cargo.lock) rebuilds the wasm, a
 * change to the library's src/ rebuilds its TypeScript, and the page reloads after each good
 * build. A failed build is printed and the page keeps the last good one.
 *
 *   npm run dev                  build, serve, rebuild on change
 *   npm run dev -- --no-build    serve the library as last built
 *   npm run dev -- --no-watch    no rebuilds while serving
 */
import { spawn } from 'node:child_process';
import { existsSync, watch } from 'node:fs';
import { join, relative } from 'node:path';
import { createServer } from 'vite';
import { REPO } from './models.mjs';

const args = new Set(process.argv.slice(2));
const LIBRARY = join(REPO, 'web', 'packages', 'obadh');
const BUILD = join(LIBRARY, 'scripts', 'build.mjs');

/** Runs the library's build; `wasm: false` keeps the wasm already built. Resolves whether it passed. */
function build({ wasm }) {
  const started = performance.now();
  console.log(`\n  Building the library${wasm ? ' (wasm, then TypeScript)' : ' (TypeScript)'}...`);
  return new Promise((done) => {
    const child = spawn(process.execPath, [BUILD, ...(wasm ? [] : ['--no-wasm'])], { cwd: LIBRARY, stdio: 'inherit' });
    child.on('exit', (code) => {
      const seconds = ((performance.now() - started) / 1000).toFixed(1);
      console.log(code === 0 ? `  Built in ${seconds} s.` : `  The build failed (exit ${code}); the page keeps the last good build.`);
      done(code === 0);
    });
  });
}

if (!args.has('--no-build')) {
  const first = await build({ wasm: true });
  if (!first && !existsSync(join(LIBRARY, 'dist', 'index.js'))) process.exit(1);
} else if (!existsSync(join(LIBRARY, 'dist', 'index.js'))) {
  console.error('The library is not built yet: run without --no-build once.');
  process.exit(1);
}

const server = await createServer({ configFile: join(import.meta.dirname, '..', 'vite.config.ts') });
await server.listen();
server.printUrls();

if (!args.has('--no-watch')) {
  // One build at a time; changes during a build are collected and built after it.
  let pending = null;
  let running = false;
  let timer;

  const run = async () => {
    if (running || !pending) return;
    const job = pending;
    pending = null;
    running = true;
    const ok = await build(job);
    running = false;
    if (ok) server.ws.send({ type: 'full-reload' });
    void run();
  };

  const changed = (wasm) => (_, file) => {
    if (!file || /(^|\/)(generated|target)\//.test(file) || file.endsWith('~')) return;
    pending = { wasm: wasm || pending?.wasm === true };
    clearTimeout(timer);
    timer = setTimeout(run, 300);
  };

  watch(join(REPO, 'src'), { recursive: true }, changed(true));
  for (const file of ['Cargo.toml', 'Cargo.lock']) watch(join(REPO, file), changed(true));
  watch(join(LIBRARY, 'src'), { recursive: true }, changed(false));
  console.log(`  Rebuilding on changes to ${relative(process.cwd(), join(REPO, 'src')) || '.'} and the library's src/\n`);
}
