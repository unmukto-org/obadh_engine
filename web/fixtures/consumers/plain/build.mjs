// A plain page needs no build: the package is copied next to the page and an import map names it.
import { cpSync, rmSync } from 'node:fs';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const pkg = dirname(fileURLToPath(import.meta.resolve('obadh-engine/package.json')));
rmSync('out', { recursive: true, force: true });
cpSync(pkg, 'out/obadh', { recursive: true });
cpSync('index.html', 'out/index.html');
cpSync('src/app.js', 'out/app.js');
