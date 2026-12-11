// Checks the size budgets (docs/design/web-1.0.md, section 3): each entry bundled and minified as
// an app's bundler ships it (the wasm-bindgen glue included, the wasm and the worker excluded),
// compressed with brotli; and the wasm itself. The worker's size is reported, not budgeted.
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { brotliCompressSync, constants } from 'node:zlib';
import { build } from 'esbuild';

const pkg = join(dirname(fileURLToPath(import.meta.url)), '..');
const brotli = (b) => brotliCompressSync(b, { params: { [constants.BROTLI_PARAM_QUALITY]: 11 } }).length;
const budgets = [
  ['obadh-engine', 'dist/index.js', 15000],
  ['obadh-engine/input', 'dist/input/index.js', 15000],
  ['worker', 'dist/worker.js', null],
];
let over = false;
for (const [name, entry, limit] of budgets) {
  const out = await build({
    entryPoints: [join(pkg, entry)],
    bundle: true,
    minify: true,
    format: 'esm',
    write: false,
    external: ['*.wasm'],
    logLevel: 'error',
  });
  const size = brotli(out.outputFiles[0].contents);
  over ||= limit !== null && size > limit;
  console.log(`${name.padEnd(12)} ${String(size).padStart(7)} bytes brotli${limit === null ? '' : ` (budget ${limit})`}`);
}
const wasm = readFileSync(join(pkg, 'wasm', 'obadh_bg.wasm'));
const wasmBrotli = brotli(wasm);
over ||= wasm.length > 900000 || wasmBrotli > 300000;
console.log(`${'wasm'.padEnd(12)} ${String(wasmBrotli).padStart(7)} bytes brotli, ${wasm.length} raw (budget 300000, 900000)`);
if (over) {
  console.error('over a budget in docs/design/web-1.0.md section 3');
  process.exit(1);
}
