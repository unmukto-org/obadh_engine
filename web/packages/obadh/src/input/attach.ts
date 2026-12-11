// `attach()`: Obadh typing in a textarea or a text input (docs/design/web-1.0.md, 2.6). The
// composer decides; this module turns the field's input events into composer events, writes the
// composer's text back, asks the engine for what the bar needs, and drives `<obadh-bar>`.
import type { Obadh, ObadhSession, RankAnswer, SuggestAnswer } from '../index.js';
import type { ObadhBarElement, BarChoice, BarItem } from './bar.js';
import {
  Composer,
  type CommitBy,
  type EventResult,
  type FieldKind,
  type FieldOptions,
  type Offer,
  type OpenWord,
} from './composer.js';

export type TextField = HTMLTextAreaElement | HTMLInputElement;

export interface AttachOptions {
  /** The bar that shows the candidates; the field controls it. */
  bar?: ObadhBarElement | null;
  /** The field's kind; by default read from the element (its type, `inputmode` and `autocomplete`). */
  kind?: FieldKind;
  /** Replace a misspelled word when it commits, by the shared gate (default false: offers only). */
  autoReplace?: boolean;
  /** Commit an exact English loanword as the Bangla word (default: as `autoReplace`). */
  loanwords?: boolean;
  /** Text entries the bar shows, 1 to 7 (default 3). */
  slots?: number;
  /** Teach the personal store what is typed and chosen (default true). */
  learn?: boolean;
  /** Curly quotes, `--` to a dash, `...` to an ellipsis and a double space to a dari (default true). */
  smartPunctuation?: boolean;
  /** Show the open word's Roman keys under its entry in the bar (default false). */
  showKeys?: boolean;
  /**
   * Offer emoji for the word or phrase being typed, and for the one just committed, when the word
   * emoji file is loaded (`start({ wordEmoji: true })`; default true).
   */
  wordEmoji?: boolean;
}

/** A field Obadh types in. Events: `change` when the open word or the bar changes, `commit`, and `error`. */
export interface ObadhField extends EventTarget {
  readonly element: TextField;
  readonly kind: FieldKind;
  /** The word being typed, or null. */
  readonly open: OpenWord | null;
  /** What the bar offers. */
  readonly offered: readonly Offer[];
  /** The bar entry shown in quotes as "keep my spelling", or null. */
  readonly quoted: string | null;
  /** The engine's ranking for the open word, once it has answered. */
  readonly ranking: RankAnswer | null;
  /** The next words the bar offers, once the engine has answered. */
  readonly nextWords: SuggestAnswer | null;
  /** Commits entry `index` of `offered`. */
  choose(index: number): void;
  /** Stops typing in the field and restores the attributes it changed. */
  detach(): void;
}

/** The `commit` event's detail. */
export interface CommitDetail {
  word: string;
  by: CommitBy;
  /** The Roman keys typed for the word; null for a word taken from the bar without typing. */
  keys: string | null;
}

/** The engine reads at most this much committed text; longer text is cut to its end first. */
const COMMITTED_UNITS = 4096;
/**
 * The word emoji lookup reads the last 4,096 bytes of its text and needs the character before them
 * to tell a word that window cuts: it is sent at least 4,097 bytes, which this many UTF-16 units
 * always are, even after a split surrogate pair is dropped.
 */
const EMOJI_CONTEXT_UNITS = 4098;
/** A second space within this time after a space is a double space (dari). */
const DOUBLE_SPACE_MS = 350;
/** Receipts kept for undo. Only the latest commit can be undone. */
const RECEIPTS_KEPT = 16;
const NAME_TOKENS = new Set(['name', 'given-name', 'additional-name', 'family-name', 'nickname', 'honorific-prefix', 'honorific-suffix']);
/** What the keys of a keyboard type: printable ASCII, the dari, Bangla digits and the taka sign. */
const TYPABLE = /^[\x20-\x7e\n।০-৯৳]+$/u;

/** The field kind of an element. */
export function kindOf(el: TextField): FieldKind {
  if (el instanceof HTMLTextAreaElement) return 'text';
  const type = el.type;
  const mode = el.inputMode;
  const tokens = (el.getAttribute('autocomplete') ?? '').toLowerCase().split(/\s+/);
  if (type === 'password') return 'password';
  if (type === 'email' || mode === 'email') return 'email';
  if (type === 'url' || mode === 'url') return 'url';
  if (type === 'number' || type === 'tel' || mode === 'numeric' || mode === 'decimal' || mode === 'tel') return 'number';
  if (tokens.includes('one-time-code')) return 'oneTimeCode';
  if (tokens.some((t) => NAME_TOKENS.has(t))) return 'personName';
  if (type === 'search' || mode === 'search') return 'search';
  return 'text';
}

/**
 * Types Bangla in `el` with Obadh. Kinds that do not take Bangla (password, email, URL, number,
 * one-time code) are left alone entirely.
 */
export function attach(el: TextField, obadh: Obadh, options: AttachOptions = {}): ObadhField {
  return new Field(el, obadh, options);
}

class Field extends EventTarget implements ObadhField {
  readonly kind: FieldKind;
  ranking: RankAnswer | null = null;
  nextWords: SuggestAnswer | null = null;
  private readonly composer: Composer;
  private readonly session: ObadhSession | null;
  private readonly bar: ObadhBarElement | null;
  private readonly slots: number;
  private readonly learns: boolean;
  private readonly showKeys: boolean;
  private readonly restore: (() => void)[] = [];
  private readonly receipts = new Map<string, Promise<bigint>>();
  /** Bumped by every change; an answer for an older revision is dropped. */
  private revision = 0;
  private active = -1;
  private writing = false;
  private composing = false;
  private composed: string | null = null;
  private lastSpace = -Infinity;
  private shown = '';
  /** Escape put the bar away: it stays empty until the next key or caret move. */
  private hidden = false;
  /** How many entries the bar shows, and their texts. */
  private showing = 0;
  private shownTexts: string[] = [];
  private detached = false;

  constructor(
    readonly element: TextField,
    private readonly obadh: Obadh,
    options: AttachOptions,
  ) {
    super();
    this.kind = options.kind ?? kindOf(element);
    this.slots = Math.min(7, Math.max(1, Math.trunc(options.slots ?? 3)));
    this.learns = options.learn ?? true;
    this.showKeys = options.showKeys ?? false;
    const autoReplace = options.autoReplace ?? false;
    const smart = options.smartPunctuation ?? true;
    const fieldOptions: FieldOptions = smart ? {} : { smartQuotes: false, smartDashes: false, doubleSpacePeriod: false };
    this.composer = new Composer(
      {
        literal: (keys) => obadh.preview(keys),
        smiley: (keys) => {
          const s = obadh.smiley(keys, { banglaDigits: true });
          return s.emoji !== null || s.longer ? { emoji: s.emoji, prefix: true } : null;
        },
      },
      this.kind,
      fieldOptions,
      { slots: this.slots, autoReplace, loanwords: options.loanwords ?? autoReplace, wordEmoji: options.wordEmoji ?? true },
      { text: element.value, cursor: element.selectionEnd ?? element.value.length },
    );
    if (!this.composer.composes) {
      this.session = null;
      this.bar = null;
      return;
    }
    this.session = obadh.session();
    this.bar = options.bar ?? null;
    this.setAttributes();
    const on = (target: EventTarget, type: string, f: (e: never) => void) => {
      target.addEventListener(type, f as EventListener);
      this.restore.push(() => target.removeEventListener(type, f as EventListener));
    };
    on(element, 'beforeinput', (e: InputEvent) => this.beforeInput(e));
    on(element, 'input', () => this.afterNativeInput());
    on(element, 'keydown', (e: KeyboardEvent) => this.keyDown(e));
    on(element, 'compositionstart', () => this.compositionStart());
    on(element, 'compositionend', (e: CompositionEvent) => this.compositionEnd(e));
    on(element, 'blur', () => this.blurred());
    on(element, 'focus', () => {
      this.reconcile();
      this.refresh();
    });
    on(element.ownerDocument, 'selectionchange', () => {
      if (element.ownerDocument.activeElement === element) this.changed();
    });
    on(obadh, 'parts', () => {
      this.composer.modelChanged();
      this.refresh();
    });
    if (this.bar) on(this.bar, 'choose', (e: CustomEvent<BarChoice>) => this.choose(e.detail.index));
    this.refresh();
  }

  get open(): OpenWord | null {
    return this.composer.open;
  }

  get offered(): readonly Offer[] {
    return this.composer.offered();
  }

  get quoted(): string | null {
    return this.composer.quoted();
  }

  choose(index: number): void {
    if (this.detached) return;
    this.reconcile();
    this.apply([this.composer.tap(index)]);
  }

  detach(): void {
    if (this.detached) return;
    this.detached = true;
    this.revision++;
    for (const f of this.restore.splice(0).reverse()) f();
    this.session?.close();
    if (this.bar) {
      this.bar.items = [];
      this.bar.active = -1;
    }
  }

  // ------------------------------------------------------------------------------- events

  private beforeInput(e: InputEvent): void {
    // Some browsers announce the field's own editing commands too; those are this layer's writes.
    if (this.writing) return;
    this.flushComposition();
    this.composed = null;
    if (this.composing || e.isComposing || !e.cancelable) return;
    this.reconcile();
    const el = this.element;
    if (el.selectionStart !== el.selectionEnd) return;
    switch (e.inputType) {
      case 'insertText': {
        const data = e.data ?? '';
        if (!TYPABLE.test(data)) return;
        e.preventDefault();
        this.apply(this.type(data));
        return;
      }
      case 'insertLineBreak':
      case 'insertParagraph':
        if (!(el instanceof HTMLTextAreaElement)) return;
        e.preventDefault();
        this.apply([this.composer.enter('\n')]);
        return;
      case 'deleteContentBackward':
      case 'deleteWordBackward': {
        const result = this.composer.deleteBackward(e.inputType === 'deleteWordBackward' ? 'word' : 'character');
        // On committed text the browser deletes, and `input` brings the result back.
        if (result.hostDelete) return;
        e.preventDefault();
        this.apply([result]);
        return;
      }
      default:
      // Paste, drop, undo and redo, forward deletion and replacements are the browser's.
    }
  }

  /** Keys typed in one event: each character as its key. */
  private type(data: string): EventResult[] {
    const results: EventResult[] = [];
    for (const c of Array.from(data)) {
      if (c === ' ') {
        const now = performance.now();
        results.push(this.composer.space(now - this.lastSpace < DOUBLE_SPACE_MS));
        this.lastSpace = now;
      } else if (c === '\n') {
        results.push(this.composer.enter('\n'));
      } else {
        results.push(this.composer.press(c));
      }
    }
    return results;
  }

  private keyDown(e: KeyboardEvent): void {
    if (e.isComposing || e.altKey || e.ctrlKey || e.metaKey) return;
    const count = this.showing;
    if (count > 0 && !e.shiftKey) {
      // Whenever the bar shows, down enters it on the entry a commit would take by choice (the
      // first that is not what was typed), left and right move along it and stop at its ends, up
      // leaves it. Escape puts the bar away until the next key or caret move; outside it every
      // arrow moves the caret.
      const along = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0;
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        if (this.active < 0) {
          const first = this.composer.offered().findIndex((o) => o.kind !== 'literal');
          this.active = first >= 0 ? first : 0;
          this.render();
        }
        return;
      }
      if (this.active >= 0 && (e.key === 'ArrowUp' || along !== 0)) {
        e.preventDefault();
        this.active = e.key === 'ArrowUp' ? -1 : Math.min(count - 1, Math.max(0, this.active + along));
        this.render();
        return;
      }
      if (this.active < 0 && e.key === 'Escape') {
        e.preventDefault();
        this.hidden = true;
        this.render();
        return;
      }
    }
    if (this.active >= 0) {
      if (e.key === 'Escape') {
        e.preventDefault();
        this.active = -1;
        this.render();
      } else if (e.key === 'Enter' || e.key === ' ') {
        // In the list, Return and the space bar both take the highlighted entry.
        e.preventDefault();
        this.choose(this.active);
      } else if (/^[1-9]$/.test(e.key) && Number(e.key) <= count) {
        e.preventDefault();
        this.choose(Number(e.key) - 1);
      }
      return;
    }
    if (e.key === 'Enter' && this.element instanceof HTMLInputElement && this.composer.open) {
      // A single-line field submits on Enter: the open word commits first.
      this.reconcile();
      this.apply([this.composer.commit()]);
    }
  }

  private afterNativeInput(): void {
    if (this.writing || this.composing) return;
    if (this.flushComposition()) return;
    // The text the composition handed over is not at the caret: it stays as it is.
    this.composed = null;
    this.changed();
  }

  private compositionStart(): void {
    // The native composition takes over: the open word stays as its literal.
    this.composing = true;
    this.composed = null;
    const el = this.element;
    this.composer.sync(el.value, el.selectionEnd ?? el.value.length);
    this.active = -1;
    this.refresh();
  }

  private compositionEnd(e: CompositionEvent): void {
    this.composing = false;
    this.composed = e.data;
    this.flushComposition();
  }

  /**
   * A phone keyboard composes a word of Roman letters natively and hands it over when it ends; what
   * it typed then becomes keys. Other compositions (another script, accents) stay as they are.
   * Browsers update the text before or after `compositionend`, so this runs at whichever comes later.
   */
  private flushComposition(): boolean {
    const data = this.composed;
    if (data === null || this.composing) return false;
    const el = this.element;
    const cursor = el.selectionStart ?? 0;
    const before = el.value.slice(0, cursor);
    if (!TYPABLE.test(data)) {
      this.composed = null;
      this.changed();
      return true;
    }
    if (cursor !== el.selectionEnd || !before.endsWith(data)) return false;
    this.composed = null;
    this.composer.sync(before.slice(0, -data.length) + el.value.slice(cursor), cursor - data.length);
    this.apply(this.type(data));
    return true;
  }

  // ------------------------------------------------------------------------------- state

  /** Brings the composer in line with the field when something else changed it. */
  private reconcile(): boolean {
    const el = this.element;
    const cursor = el.selectionEnd ?? el.value.length;
    if (el.value === this.composer.text && cursor === this.composer.cursor && el.selectionStart === cursor) return false;
    this.composer.sync(el.value, cursor);
    return true;
  }

  /** The text or the caret may have changed outside the composer: if so, drop what is pending and ask again. */
  private changed(): void {
    if (this.detached || !this.reconcile()) return;
    this.active = -1;
    this.hidden = false;
    this.refresh();
  }

  /** Answers still on their way are dropped; the open word stays open. */
  private blurred(): void {
    this.revision++;
    this.active = -1;
    this.render();
  }

  /** Writes what the composer did, reports it, and asks the engine for the bar. */
  private apply(results: EventResult[]): void {
    this.write(this.composer.text, this.composer.cursor);
    this.report(results);
  }

  private report(results: EventResult[]): void {
    this.active = -1;
    this.hidden = false;
    for (const r of results) {
      for (const call of r.learn) {
        if (!this.learns) continue;
        const receipt = this.obadh.personal.learn({ committed: tail(call.committed), word: call.word, event: call.eventName });
        receipt.catch((e: unknown) => this.fail(e));
        this.receipts.set(call.receipt, receipt);
        if (this.receipts.size > RECEIPTS_KEPT) this.receipts.delete(this.receipts.keys().next().value!);
      }
      for (const label of r.unlearn) {
        this.receipts
          .get(label)
          ?.then((receipt) => this.obadh.personal.unlearn(receipt))
          .catch((e: unknown) => this.fail(e));
      }
      if (r.committed) this.dispatchEvent(new CustomEvent<CommitDetail>('commit', { detail: r.committed }));
    }
    this.refresh();
  }

  private write(text: string, cursor: number): void {
    const el = this.element;
    const old = el.value;
    let inserted = '';
    if (old !== text) {
      let start = 0;
      while (start < old.length && start < text.length && old.charCodeAt(start) === text.charCodeAt(start)) start++;
      let endOld = old.length;
      let endNew = text.length;
      while (endOld > start && endNew > start && old.charCodeAt(endOld - 1) === text.charCodeAt(endNew - 1)) {
        endOld--;
        endNew--;
      }
      // Never split a surrogate pair.
      if (start > 0 && isLowSurrogate(text.charCodeAt(start))) start--;
      if (endNew < text.length && isLowSurrogate(text.charCodeAt(endNew))) {
        endNew++;
        endOld++;
      }
      inserted = text.slice(start, endNew);
      this.writing = true;
      try {
        // As an edit of the browser's own, the change joins its undo history and fires `input` for
        // frameworks that control the field's value. Where the browser refuses the command (the
        // field is not focused, or it does not support it), the text is set directly and `input`
        // is sent here; that edit has no undo step.
        if (!this.edit(start, endOld, inserted)) {
          el.setRangeText(inserted, start, endOld, 'end');
          el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: inserted }));
        } else if (el.value !== text) {
          el.value = text;
          el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: inserted }));
        }
      } finally {
        this.writing = false;
      }
    }
    el.setSelectionRange(cursor, cursor);
  }

  /** Replaces `start` to `end` with `text` through the browser's editing commands; false if refused. */
  private edit(start: number, end: number, text: string): boolean {
    const el = this.element;
    const doc = el.ownerDocument;
    // A command acts on the focused element, so it is sent only when that is this field.
    if (doc.activeElement !== el || typeof doc.execCommand !== 'function') return false;
    el.setSelectionRange(start, end);
    try {
      return text === '' ? doc.execCommand('delete', false) : doc.execCommand('insertText', false, text);
    } catch {
      return false;
    }
  }

  /** Asks the engine for whatever the bar still lacks, then shows the bar. */
  private refresh(): void {
    if (this.detached) return;
    const revision = ++this.revision;
    const wants = this.composer.wants();
    const open = this.composer.open;
    if (!open) this.ranking = null;
    if (wants.answer && open && this.obadh.tier > 0 && this.session) {
      const { keys, committed } = wants.answer;
      const literal = open.literal;
      const personal = this.obadh.personal;
      Promise.all([
        this.session.rank({ committed: tail(committed), keys, gate: this.slots + 1, revision }),
        this.obadh.frequency(literal),
        personal.isProtected(literal),
      ])
        .then(async ([ranking, literalFrequency, literalProtected]) => {
          const gate = ranking.gate ?? [];
          const top = gate.find((r) => r.text !== literal);
          const topProtected = top ? await personal.isProtected(top.text) : false;
          if (revision !== this.revision) return;
          this.ranking = ranking;
          this.composer.answer(keys, {
            literalFrequency,
            gate,
            display: ranking.items.filter((i) => !i.literal).map((i) => i.text),
            literalProtected,
            topProtected,
          });
          this.render();
        })
        .catch((e: unknown) => this.fail(e));
    }
    if (wants.alternatives !== null && this.obadh.tier > 0) {
      const word = wants.alternatives;
      this.obadh
        .alternatives(word, this.slots + 1)
        .then((list) => {
          if (revision !== this.revision) return;
          this.composer.alternatives(word, list);
          this.render();
        })
        .catch((e: unknown) => this.fail(e));
    }
    if (wants.emoji !== null && this.obadh.parts?.wordEmoji === 'Ok') {
      const text = wants.emoji;
      this.obadh
        .wordEmoji(emojiContext(text))
        .then((answer) => {
          if (revision !== this.revision) return;
          this.composer.wordEmoji(text, answer);
          this.render();
        })
        .catch((e: unknown) => this.fail(e));
    }
    if (wants.nextWords !== null && this.obadh.tier > 0 && this.session) {
      const context = wants.nextWords;
      this.session
        .suggest({ committed: tail(context), limit: this.slots, revision })
        .then((answer) => {
          if (revision !== this.revision) return;
          this.nextWords = answer;
          this.composer.nextWords(
            context,
            answer.words.map((w) => w.text),
          );
          this.render();
        })
        .catch((e: unknown) => this.fail(e));
    }
    this.render();
  }

  private render(): void {
    const offered = this.hidden ? [] : this.composer.offered();
    const quoted = this.composer.quoted();
    const keys = this.showKeys ? this.composer.open?.keys : undefined;
    // When the entries change under the highlight (an answer arriving), it stays on its text, or
    // goes when that text has gone.
    const was = this.active >= 0 ? this.shownTexts[this.active] : undefined;
    if (was !== undefined && offered[this.active]?.text !== was) this.active = offered.findIndex((o) => o.text === was);
    if (this.active >= offered.length) this.active = -1;
    this.shownTexts = offered.map((o) => o.text);
    const items: BarItem[] = offered.map((o) => ({
      text: o.text,
      kind: o.kind === 'alternative' ? 'correction' : o.kind,
      ...(o.kind === 'literal' && o.text === quoted ? { quoted: true } : {}),
      ...(o.kind === 'literal' && keys ? { detail: keys } : {}),
    }));
    this.showing = items.length;
    const shown = JSON.stringify([items, this.active, this.composer.open]);
    if (shown === this.shown) return;
    this.shown = shown;
    const el = this.element;
    if (this.bar) {
      this.bar.items = items;
      this.bar.active = this.active;
      if (el instanceof HTMLInputElement) el.setAttribute('aria-expanded', String(items.length > 0));
      if (this.active >= 0) el.setAttribute('aria-activedescendant', this.bar.activeId);
      else el.removeAttribute('aria-activedescendant');
    }
    this.dispatchEvent(new Event('change'));
  }

  private fail(e: unknown): void {
    if (e instanceof DOMException && e.name === 'AbortError') return;
    if (e instanceof Error && e.name === 'NoModel') return;
    this.dispatchEvent(new CustomEvent<unknown>('error', { detail: e }));
  }

  // ------------------------------------------------------------------------------- attributes

  private setAttributes(): void {
    const el = this.element;
    const set = (name: string, value: string | null) => {
      const old = el.getAttribute(name);
      if (value === null) el.removeAttribute(name);
      else el.setAttribute(name, value);
      this.restore.push(() => (old === null ? el.removeAttribute(name) : el.setAttribute(name, old)));
    };
    // Roman keys must reach Obadh as typed: no browser corrections, capitals or suggestions.
    const autocomplete = el.getAttribute('autocomplete');
    if (autocomplete === null || autocomplete === '' || autocomplete === 'on') set('autocomplete', 'off');
    set('autocorrect', 'off');
    set('autocapitalize', 'off');
    set('spellcheck', 'false');
    if (this.bar) {
      if (!this.bar.id) this.bar.id = `obadh-bar-${Math.random().toString(36).slice(2, 10)}`;
      set('aria-controls', this.bar.id);
      // A textarea keeps its textbox role, which takes `aria-activedescendant`; an input is a combobox.
      if (el instanceof HTMLInputElement) {
        set('role', 'combobox');
        set('aria-autocomplete', 'list');
        set('aria-expanded', 'false');
      }
      set('aria-activedescendant', null);
    }
  }
}

/** The end of the committed text the engine reads, at most `units` UTF-16 units. */
function tail(text: string, units = COMMITTED_UNITS): string {
  if (text.length <= units) return text;
  const cut = text.slice(-units);
  return isLowSurrogate(cut.charCodeAt(0)) ? cut.slice(1) : cut;
}

/** The end of `text` a word emoji lookup reads, with what the engine needs to see where its words begin. */
function emojiContext(text: string): string {
  return text.length <= EMOJI_CONTEXT_UNITS ? text : tail(text, EMOJI_CONTEXT_UNITS);
}

function isLowSurrogate(code: number): boolean {
  return code >= 0xdc00 && code <= 0xdfff;
}
