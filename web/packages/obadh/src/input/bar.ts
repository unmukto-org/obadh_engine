// `<obadh-bar>`: the candidate bar, a listbox the text field controls as a combobox
// (docs/design/web-1.0.md, 2.6). It shows what it is given and reports what is chosen; the
// input layer decides what to show and what a choice does. The options are the element's own
// children, not shadow content, because the field's `aria-activedescendant` must reach them and an
// ID reference does not cross into a shadow root; pages style them as `obadh-bar [role=option]`.

/** One entry of the bar. */
export interface BarItem {
  text: string;
  /** What the entry is, for styling (`data-kind="literal"`, ...). */
  kind: 'literal' | 'correction' | 'next' | 'emoji';
  /** The literal shown as "keep my spelling": in quotes, with `data-quoted`. */
  quoted?: boolean;
  /** A second line under the text (the Roman keys of the open word), in `[data-part=detail]`. */
  detail?: string;
}

/** The `choose` event's detail. */
export interface BarChoice {
  index: number;
  item: BarItem;
}

const STYLE = `
:host {
  display: flex;
  gap: var(--obadh-bar-gap, 0.25rem);
  min-height: var(--obadh-bar-height, 2.5rem);
  align-items: stretch;
  overflow-x: auto;
  font: inherit;
}
:host([hidden]) { display: none; }
::slotted([role="option"]) {
  box-sizing: border-box;
  padding: var(--obadh-bar-item-padding, 0.25rem 0.75rem);
  border-radius: var(--obadh-bar-item-radius, 0.375rem);
  background: var(--obadh-bar-item-background, transparent);
  color: var(--obadh-bar-item-color, inherit);
  cursor: pointer;
  white-space: nowrap;
  display: flex;
  align-items: center;
}
::slotted([data-detail]) { flex-direction: column; justify-content: center; line-height: 1.15; }
::slotted([role="option"]:hover) { background: var(--obadh-bar-item-hover-background, rgb(127 127 127 / 0.12)); }
::slotted([role="option"][aria-selected="true"]) {
  background: var(--obadh-bar-item-active-background, rgb(127 127 127 / 0.24));
  outline: var(--obadh-bar-focus-outline, 2px solid currentColor);
  outline-offset: -2px;
}
`;

let sequence = 0;

/**
 * Registers `<obadh-bar>` (or `name`). Importing the module registers nothing, so it stays safe
 * where `customElements` does not exist.
 */
export function defineObadhBar(name = 'obadh-bar'): void {
  if (!customElements.get(name)) customElements.define(name, defineClass());
}

/** The element's interface; `defineObadhBar()` registers the class. */
export interface ObadhBarElement extends HTMLElement {
  items: readonly BarItem[];
  /** The active entry (arrow keys move it), or -1. */
  active: number;
  /** The id of the active entry's element, for the field's `aria-activedescendant`, or ''. */
  readonly activeId: string;
  /** Moves the active entry by `step`, wrapping; from none, +1 is the first and -1 the last. */
  move(step: number): void;
  /** Reports the entry at `index` as chosen (the `choose` event). */
  choose(index: number): void;
}

function defineClass(): CustomElementConstructor {
  return class ObadhBar extends HTMLElement implements ObadhBarElement {
    private list: readonly BarItem[] = [];
    private current = -1;
    private readonly root: ShadowRoot;
    private readonly idPrefix = `obadh-bar-${++sequence}`;

    constructor() {
      super();
      this.root = this.attachShadow({ mode: 'open' });
      const style = document.createElement('style');
      style.textContent = STYLE;
      this.root.append(style, document.createElement('slot'));
      // A press on an entry must not take focus from the field.
      this.addEventListener('pointerdown', (e) => e.preventDefault());
      this.addEventListener('click', (e) => {
        const target = (e.target as Element | null)?.closest('[data-index]');
        if (target) this.choose(Number(target.getAttribute('data-index')));
      });
    }

    connectedCallback(): void {
      if (!this.id) this.id = this.idPrefix;
      this.setAttribute('role', 'listbox');
      if (!this.hasAttribute('aria-label')) this.setAttribute('aria-label', 'Suggestions');
      this.render();
    }

    get items(): readonly BarItem[] {
      return this.list;
    }

    set items(items: readonly BarItem[]) {
      this.list = items.slice();
      this.current = -1;
      this.render();
    }

    get active(): number {
      return this.current;
    }

    set active(index: number) {
      this.current = index >= 0 && index < this.list.length ? index : -1;
      this.querySelectorAll(':scope > [data-index]').forEach((el) => {
        el.setAttribute('aria-selected', String(Number(el.getAttribute('data-index')) === this.current));
      });
      this.querySelector(':scope > [aria-selected="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      this.dispatchEvent(new CustomEvent('activechange', { detail: this.current }));
    }

    get activeId(): string {
      return this.current < 0 ? '' : `${this.idPrefix}-${this.current}`;
    }

    move(step: number): void {
      const n = this.list.length;
      if (n === 0) return;
      this.active = this.current < 0 ? (step > 0 ? 0 : n - 1) : (((this.current + step) % n) + n) % n;
    }

    choose(index: number): void {
      const item = this.list[index];
      if (!item) return;
      this.dispatchEvent(new CustomEvent<BarChoice>('choose', { detail: { index, item } }));
    }

    private render(): void {
      this.querySelectorAll(':scope > [data-index]').forEach((el) => el.remove());
      this.hidden = this.list.length === 0;
      this.list.forEach((item, index) => {
        const el = document.createElement('div');
        el.id = `${this.idPrefix}-${index}`;
        el.setAttribute('data-kind', item.kind);
        el.setAttribute('role', 'option');
        el.setAttribute('aria-selected', String(index === this.current));
        el.setAttribute('data-index', String(index));
        el.lang = item.kind === 'emoji' ? '' : 'bn';
        if (item.quoted) el.setAttribute('data-quoted', '');
        el.textContent = item.quoted ? `\u201c${item.text}\u201d` : item.text;
        if (item.detail) {
          el.setAttribute('data-detail', '');
          const detail = document.createElement('span');
          detail.setAttribute('data-part', 'detail');
          detail.lang = 'en';
          detail.style.cssText = 'font-size: var(--obadh-bar-detail-size, 0.7em); opacity: var(--obadh-bar-detail-opacity, 0.7)';
          detail.textContent = item.detail;
          el.append(detail);
        }
        this.append(el);
      });
    }
  };
}
