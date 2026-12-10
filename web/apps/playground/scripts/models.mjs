/**
 * Serves a directory of Obadh model files at /models/ on the dev and preview servers, the way a
 * model host would: /models/manifest.json lists every file the directory holds under its fixed
 * name, with its size, SHA-256 and tier, and each file is served beside it. The files are read
 * where they are and never copied.
 *
 * The directory is OBADH_MODELS, or the checkout's models/ (`make models` fills it from
 * models.lock). A file rebuilt while the server runs is hashed again on the next manifest request.
 */
import { createHash } from 'node:crypto';
import { createReadStream, existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadEnv } from 'vite';

/** The checkout's root, three levels above this app. */
export const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..', '..');

/** The engine's files by their fixed names, and the tier each belongs to (docs/design/web-1.0.md, 2.3). */
export const TIERS = {
  'bn.fst': 1,
  'en_bn_loanwords.fst': 1,
  'translit.bin': 1,
  'bn_emoji.bin': 1,
  'obadh-lm.obnlm': 2,
  'ranker.obrank': 2,
};

export const MANIFEST_PATH = '/models/manifest.json';

/** The model directory this run serves: OBADH_MODELS, or the checkout's models/. */
export function modelDir() {
  return resolve(process.env.OBADH_MODELS || join(REPO, 'models'));
}

/** Every model file in `dir` with its size, SHA-256 and tier; a hash is kept while the file is unchanged. */
function lister(dir) {
  const hashes = new Map();
  return () =>
    Object.keys(TIERS)
      .filter((name) => existsSync(join(dir, name)))
      .map((name) => {
        const path = join(dir, name);
        const { size, mtimeMs } = statSync(path);
        const key = `${size}:${mtimeMs}`;
        let known = hashes.get(name);
        if (known?.key !== key) {
          known = { key, sha256: createHash('sha256').update(readFileSync(path)).digest('hex') };
          hashes.set(name, known);
        }
        return { name, path, size, sha256: known.sha256, tier: TIERS[name] };
      });
}

/** The Vite plugin. With no bn.fst in the directory it serves nothing and the page uses the library's set. */
export function localModels() {
  const dir = modelDir();
  const present = existsSync(join(dir, 'bn.fst'));
  const files = lister(dir);

  const middleware = (req, res, next) => {
    const path = new URL(req.url ?? '/', 'http://x').pathname;
    if (!present || !path.startsWith('/models/')) return next();
    if (req.method !== 'GET' && req.method !== 'HEAD') {
      res.writeHead(405, { allow: 'GET, HEAD' }).end();
      return;
    }
    const listed = files();
    if (path === MANIFEST_PATH) {
      const origin = `http://${req.headers.host}`;
      const manifest = {
        files: listed.map(({ name, size, sha256, tier }) => ({ name, url: `${origin}/models/${name}`, size, sha256, tier })),
      };
      res.writeHead(200, { 'content-type': 'application/json', 'cache-control': 'no-store' });
      res.end(req.method === 'HEAD' ? undefined : JSON.stringify(manifest, null, 2));
      return;
    }
    const file = listed.find((f) => path === `/models/${f.name}`);
    if (!file) {
      res.writeHead(404, { 'content-type': 'text/plain' }).end('not found');
      return;
    }
    res.writeHead(200, {
      'content-type': 'application/octet-stream',
      'content-length': String(file.size),
      'cache-control': 'no-store',
    });
    if (req.method === 'HEAD') res.end();
    else createReadStream(file.path).pipe(res);
  };

  return {
    name: 'obadh-local-models',
    // On the dev server the page reads this list unless VITE_OBADH_MODELS names another.
    config(config, { command, mode }) {
      if (command !== 'serve' || !present) return;
      if (loadEnv(mode, config.root ?? process.cwd(), 'VITE_').VITE_OBADH_MODELS) return;
      return { define: { 'import.meta.env.VITE_OBADH_MODELS': JSON.stringify(MANIFEST_PATH) } };
    },
    configureServer(server) {
      server.middlewares.use(middleware);
      server.httpServer?.once('listening', () => {
        server.config.logger.info(
          present ? `  Models from ${dir}` : `  No model files in ${dir}: run \`make models\` or set OBADH_MODELS`,
        );
      });
    },
    configurePreviewServer(server) {
      server.middlewares.use(middleware);
    },
  };
}
