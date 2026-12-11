import { build } from 'esbuild';
import { cpSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

rmSync('dist', { recursive: true, force: true });
await build({ entryPoints: ['src/main.js'], bundle: true, format: 'esm', outfile: 'dist/main.js' });
cpSync('index.html', 'dist/index.html');
cpSync(fileURLToPath(import.meta.resolve('obadh-engine/obadh.wasm')), 'dist/obadh/obadh.wasm');
cpSync(fileURLToPath(import.meta.resolve('obadh-engine/worker.js')), 'dist/obadh/worker.js');
