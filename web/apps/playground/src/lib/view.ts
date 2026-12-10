/**
 * What the reader chose to look at: whether the inspector is open, and its tab. It lives in the
 * URL hash, so a link opens the same view. Typed text never goes there.
 */
import { writable } from 'svelte/store';

export const TABS = ['candidates', 'next', 'timings', 'raw'] as const;
export type Tab = (typeof TABS)[number];

export interface View {
  open: boolean;
  tab: Tab;
}

const DEFAULT: View = { open: false, tab: 'candidates' };

/** The view a hash names, or `null` when the hash is not one of ours. */
function parse(hash: string): View | null {
  const body = hash.replace(/^#/, '');
  if (!body.includes('=')) return null;
  const params = new URLSearchParams(body);
  const tab = params.get('tab');
  return {
    open: params.get('inspect') === '1',
    tab: (TABS as readonly string[]).includes(tab ?? '') ? (tab as Tab) : DEFAULT.tab,
  };
}

function serialize(view: View): string {
  if (!view.open) return '';
  const params = new URLSearchParams({ inspect: '1' });
  if (view.tab !== DEFAULT.tab) params.set('tab', view.tab);
  return `#${params}`;
}

function createView() {
  const store = writable<View>(parse(location.hash) ?? DEFAULT);
  let current = DEFAULT;

  store.subscribe((view) => {
    current = view;
    const hash = serialize(view);
    const ours = parse(location.hash) !== null || location.hash === '';
    // Replaced rather than pushed: opening a panel is not a step the back button should retrace.
    if (ours && hash !== location.hash) {
      history.replaceState(history.state, '', `${location.pathname}${location.search}${hash}`);
    }
  });

  addEventListener('hashchange', () => {
    const view = parse(location.hash);
    if (view) store.set(view);
  });

  return {
    subscribe: store.subscribe,
    showTab: (tab: Tab) => store.set({ ...current, tab }),
    toggle: (open = !current.open) => store.set({ ...current, open }),
  };
}

export const view = createView();
