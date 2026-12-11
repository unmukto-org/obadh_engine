import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig, loadEnv, type Plugin } from 'vite';
import { localModels } from './scripts/models.mjs';

/**
 * The page's policy, as a meta element in the built page (the obadh-engine README's policy): scripts
 * and the worker from this origin only, and model files from Hugging Face or the host
 * VITE_OBADH_MODELS names.
 */
function contentSecurityPolicy(models: string | undefined): Plugin {
  const connect = ["'self'", 'https://huggingface.co', 'https://*.hf.co'];
  if (models && /^https?:/.test(models)) connect.push(new URL(models).origin);
  const policy = [
    "default-src 'self'",
    "script-src 'self' 'wasm-unsafe-eval'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:",
    "font-src 'self' data:",
    `connect-src ${connect.join(' ')}`,
    "worker-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
  ].join('; ');
  return {
    name: 'obadh-content-security-policy',
    apply: 'build',
    transformIndexHtml: () => [
      { tag: 'meta', attrs: { 'http-equiv': 'content-security-policy', content: policy }, injectTo: 'head-prepend' },
    ],
  };
}

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), 'VITE_');
  return {
    plugins: [svelte(), localModels(), contentSecurityPolicy(env.VITE_OBADH_MODELS)],
    // A fixed origin: the text and the learned words are kept per origin, so a run on another
    // port or host name would start empty.
    server: { host: '127.0.0.1', port: 4321, strictPort: true },
    preview: { host: '127.0.0.1', port: 4322, strictPort: true },
    build: { target: 'es2022' },
  };
});
