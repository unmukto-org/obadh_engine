// What every consumer project runs: start the library with the model manifest named in the page's
// query, type in the page's textarea with the bar, and leave the outcome on `window.consumer`.
import { start } from 'obadh-engine';
import { attach, defineObadhBar } from 'obadh-engine/input';

export async function run(options = {}) {
  try {
    const manifest = new URL(location.href).searchParams.get('models');
    const obadh = await start({ models: await (await fetch(manifest)).json(), personal: null, ...options });
    await obadh.ready(2);
    defineObadhBar();
    attach(document.getElementById('field'), obadh, { bar: document.getElementById('bar') });
    window.consumer = { mode: obadh.mode, tier: obadh.tier };
  } catch (e) {
    window.consumer = { error: `${e.name}: ${e.message}` };
  }
}
