// Builds the package: the wasm with wasm-pack (docs/design/web-1.0.md, section 3), the generated
// sources, then the TypeScript. `--no-wasm` keeps the wasm already built.
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const pkg = join(dirname(fileURLToPath(import.meta.url)), '..');
const root = join(pkg, '..', '..', '..');
const run = (cmd, args, cwd) => execFileSync(cmd, args, { cwd, stdio: 'inherit' });

if (!process.argv.includes('--no-wasm')) run('wasm-pack', ['build', '--target', 'web', '--release', '--no-pack', '--out-name', 'obadh',
  '--out-dir', join(pkg, 'wasm'), '--', '--locked', '--features', 'wasm'], root);
run('node', [join(pkg, 'scripts', 'generate.mjs')], pkg);
run(join(pkg, '..', '..', 'node_modules', '.bin', 'tsc'), ['-p', 'tsconfig.build.json'], pkg);

// The worker as one file with its imports, so an app can copy it next to its own files
// (`workerUrl`). It never fetches the wasm: the client posts the module or the bytes.
const { build } = await import('esbuild');
await build({
  entryPoints: [join(pkg, 'dist', 'worker.js')],
  outfile: join(pkg, 'dist', 'worker.js'),
  allowOverwrite: true,
  bundle: true,
  format: 'esm',
  logLevel: 'error',
});
