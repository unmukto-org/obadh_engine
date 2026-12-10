import { run } from './app.js';

// esbuild does not resolve `new URL(..., import.meta.url)`: the build copies both files and the
// page names them.
run({ wasmUrl: '/obadh/obadh.wasm', workerUrl: '/obadh/worker.js' });
