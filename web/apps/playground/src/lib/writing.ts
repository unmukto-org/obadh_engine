/**
 * The writing surface: the field `obadh-engine/input` types in, and the page's record of it.
 *
 * Every word committed through Obadh here is kept with its keys and the engine's answer for it,
 * at its place in the text. An edit that touches a word drops its record: pasted or edited text
 * cannot be traced back to keys. These records live as long as the page; the text itself is kept
 * by editor.ts.
 */
import {
  attach,
  type CommitDetail,
  type ObadhBarElement,
  type ObadhField,
} from 'obadh-engine/input';
import type { NextWord, Obadh, ObadhSession, RankAnswer, WordScore } from 'obadh-engine';
import { derived, get, writable } from 'svelte/store';
import { client, engine } from './engine';
import { language } from './editor';

/** How a word was finished: one of the input layer's commits, or left open when the caret moved away. */
export type CommitBy = CommitDetail['by'] | 'left';

/** The word being typed. */
export interface OpenWord {
  keys: string;
  /** What the field shows for it, ending at the caret. */
  literal: string;
  /** The engine's answer for exactly these keys, once it has arrived. */
  ranking: RankAnswer | null;
  /** The last key: from the key to the Bangla in the field, and to the candidates in the bar. */
  fieldMs: number | null;
  candidatesMs: number | null;
}

/** A word committed through Obadh on this page, where it stands in the text. */
export interface WordRecord {
  id: number;
  start: number;
  end: number;
  word: string;
  /** The Roman keys typed for it; `null` for a word taken from the bar without typing. */
  keys: string | null;
  by: CommitBy;
  ranking: RankAnswer | null;
  fieldMs: number | null;
  candidatesMs: number | null;
}

export interface Doc {
  text: string;
  caret: number;
  records: WordRecord[];
  open: OpenWord | null;
}

/** What the inspector looks at: the word under the caret, and the text before it. */
export type Selection =
  | { kind: 'open'; open: OpenWord; context: string }
  | { kind: 'record'; record: WordRecord; context: string }
  | { kind: 'untracked'; context: string }
  | { kind: 'none'; context: string };

/** Recent measurements, newest last. */
export interface Timings {
  keyToField: number[];
  keyToCandidates: number[];
  commitToNextWords: number[];
  inspectorNext: number[];
}

/**
 * The inspector's own answers: the next words after `context`, obadh-lm's score for `word` there,
 * and the lexicon frequency of `literal`. Each is shown only while it still matches the selection,
 * so the panel keeps the next words of a context while a word is typed after it.
 */
export interface Inspection {
  context: string;
  next: NextWord[] | 'needsModel' | 'error' | null;
  word: string | null;
  score: WordScore | null;
  literal: string | null;
  literalFrequency: bigint | null;
}

export const doc = writable<Doc>({ text: '', caret: 0, records: [], open: null });
export const timings = writable<Timings>({
  keyToField: [],
  keyToCandidates: [],
  commitToNextWords: [],
  inspectorNext: [],
});
/** Words committed through Obadh on this visit. */
export const committed = writable(0);
/** The last call the engine refused, by its status name; cleared by the next answer. */
export const refused = writable<string | null>(null);
export const inspection = writable<Inspection | null>(null);

const KEPT = 50;
/** The engine reads at most this much text before the word, as the input layer cuts it. */
const CONTEXT_UNITS = 4096;
const WORD_CHARACTER = /[\p{L}\p{M}]/u;

function remember(name: keyof Timings, ms: number) {
  timings.update((t) => ({ ...t, [name]: [...t[name], ms].slice(-KEPT) }));
}

// ------------------------------------------------------------------------------- the field

let textarea: HTMLTextAreaElement | null = null;
let bar: ObadhBarElement | null = null;
let field: ObadhField | null = null;
let inspectorSession: ObadhSession | null = null;
let attachedTo: Obadh | null = null;
let nextId = 1;
/** When the last key went down, and the keys it left open. */
let keyAt = 0;
let pending: { at: number; keys: string } | null = null;
let lastRanking: RankAnswer | null = null;
let openAt: number | null = null;
let lastNextWords: unknown = null;
let commitAt: number | null = null;
let unmount: (() => void)[] = [];

/** Something else learned from: the next words the inspector holds may have changed. */
const learnedListeners = new Set<() => void>();
export function onLearned(f: () => void): () => void {
  learnedListeners.add(f);
  return () => learnedListeners.delete(f);
}

/**
 * Takes the elements the view rendered: the field, its bar, and the element around both, which
 * hears each key before the input layer does and after it has finished.
 */
export function mountWriter(el: HTMLTextAreaElement, barEl: HTMLElement, around: HTMLElement): () => void {
  textarea = el;
  bar = barEl as ObadhBarElement;

  const listen = (target: EventTarget, type: string, f: (e: Event) => void, capture = false) => {
    target.addEventListener(type, f, capture);
    unmount.push(() => target.removeEventListener(type, f, capture));
  };
  listen(around, 'beforeinput', () => (keyAt = performance.now()), true);
  listen(around, 'beforeinput', () => keyHandled());
  listen(el, 'input', () => reconcile());
  listen(document, 'selectionchange', () => {
    if (document.activeElement === el) moveCaret();
  });
  listen(el, 'focus', () => moveCaret());

  doc.update((d) => ({ ...d, text: el.value, caret: el.selectionEnd ?? el.value.length }));
  // English types as the browser does: the input layer is attached only for Bangla.
  const stop = derived([client, language], ([obadh, lang]) => (lang === 'bn' ? obadh : null)).subscribe((obadh) =>
    attachTo(obadh),
  );
  unmount.push(stop);

  return () => {
    for (const f of unmount.splice(0).reverse()) f();
    attachTo(null);
    textarea = null;
    bar = null;
  };
}

function attachTo(obadh: Obadh | null) {
  if (obadh === attachedTo) return;
  // A word open when the engine goes away stays as it was written, with its answer.
  wordLeft();
  field?.detach();
  inspectorSession?.close();
  field = null;
  inspectorSession = null;
  attachedTo = obadh;
  lastRanking = null;
  pending = null;
  openAt = null;
  doc.update((d) => ({ ...d, open: null }));
  if (!obadh || !textarea) return;

  field = attach(textarea, obadh, { bar, slots: 5 });
  inspectorSession = obadh.session();
  field.addEventListener('change', fieldChanged);
  field.addEventListener('commit', (e) => wordCommitted((e as CustomEvent<CommitDetail>).detail));
  field.addEventListener('error', (e) => {
    const error = (e as CustomEvent<unknown>).detail;
    refused.set(error instanceof Error ? error.name : String(error));
  });
}

/** After the input layer handled a key: its open word, and how long the Bangla took to appear. */
function keyHandled() {
  const open = field?.open;
  if (!open) return;
  const ms = performance.now() - keyAt;
  remember('keyToField', ms);
  pending = { at: keyAt, keys: open.keys };
  doc.update((d) => (d.open ? { ...d, open: { ...d.open, fieldMs: ms, candidatesMs: null } } : d));
}

function fieldChanged() {
  if (!field) return;
  const now = performance.now();
  const open = field.open;
  const ranking = field.ranking;
  // A ranking the field did not have before is the answer for the keys that are open: the input
  // layer drops every answer for an older state of the field.
  const answered = ranking !== null && ranking !== lastRanking;
  lastRanking = ranking;
  if (answered) refused.set(null);

  // Where the open word starts, while the caret is at its end.
  if (open && textarea) {
    const caret = textarea.selectionEnd ?? 0;
    const at = caret - open.literal.length;
    if (at >= 0 && textarea.value.startsWith(open.literal, at)) openAt = at;
  } else if (!open) {
    wordLeft();
  }

  doc.update((d) => {
    if (!open) return { ...d, open: null };
    const same = d.open?.keys === open.keys ? d.open : null;
    let candidatesMs = same?.candidatesMs ?? null;
    if (answered && pending?.keys === open.keys) {
      candidatesMs = now - pending.at;
      remember('keyToCandidates', candidatesMs);
      pending = null;
    }
    return {
      ...d,
      open: {
        keys: open.keys,
        literal: open.literal,
        ranking: answered ? ranking : (same?.ranking ?? null),
        fieldMs: same?.fieldMs ?? null,
        candidatesMs,
      },
    };
  });

  if (field.nextWords !== lastNextWords) {
    lastNextWords = field.nextWords;
    if (field.nextWords && commitAt !== null) {
      remember('commitToNextWords', now - commitAt);
      commitAt = null;
    }
  }
  moveCaret();
}

function wordCommitted({ word, by, keys }: CommitDetail) {
  commitAt = performance.now();
  committed.update((n) => n + 1);
  for (const f of learnedListeners) f();
  if (!textarea || word === '') return;

  const text = textarea.value;
  const caret = textarea.selectionEnd ?? text.length;
  const start =
    openAt !== null && text.startsWith(word, openAt)
      ? openAt
      : text.lastIndexOf(word, Math.max(0, caret - word.length));
  openAt = null;
  if (start < 0) return;
  const end = start + word.length;

  doc.update((d) => {
    const typed = keys !== null && d.open?.keys === keys ? d.open : null;
    const record: WordRecord = {
      id: nextId++,
      start,
      end,
      word,
      keys,
      by,
      ranking: typed?.ranking ?? null,
      fieldMs: typed?.fieldMs ?? null,
      candidatesMs: typed?.candidatesMs ?? null,
    };
    const kept = d.records.filter((r) => r.end <= start || r.start >= end);
    return { ...d, text, caret, records: [...kept, record].sort((a, b) => a.start - b.start) };
  });
}

/**
 * The open word closed without a commit: the caret moved away and the input layer left it as its
 * literal, unlearned. It was still written through Obadh here, so its answer stays inspectable.
 */
function wordLeft() {
  const at = openAt;
  openAt = null;
  if (at === null || !textarea) return;
  const text = textarea.value;
  doc.update((d) => {
    const open = d.open;
    if (!open || !text.startsWith(open.literal, at)) return d;
    const end = at + open.literal.length;
    // Only a whole word: not one the change ran into.
    if (WORD_CHARACTER.test(text[at - 1] ?? '') || WORD_CHARACTER.test(text[end] ?? '')) return d;
    const record: WordRecord = {
      id: nextId++,
      start: at,
      end,
      word: open.literal,
      keys: open.keys,
      by: 'left',
      ranking: open.ranking,
      fieldMs: open.fieldMs,
      candidatesMs: open.candidatesMs,
    };
    const kept = d.records.filter((r) => r.end <= at || r.start >= end);
    return { ...d, text, records: [...kept, record].sort((a, b) => a.start - b.start) };
  });
}

/**
 * The text changed: words before the change keep their place, words after it move with it, and
 * a word the change touched is not the word that was typed.
 */
function reconcile() {
  if (!textarea) return;
  const text = textarea.value;
  doc.update((d) => {
    const old = d.text;
    if (old === text) return d;
    let from = 0;
    while (from < old.length && from < text.length && old[from] === text[from]) from++;
    let oldEnd = old.length;
    let newEnd = text.length;
    while (oldEnd > from && newEnd > from && old[oldEnd - 1] === text[newEnd - 1]) {
      oldEnd--;
      newEnd--;
    }
    const shift = newEnd - oldEnd;
    const records = d.records
      .map((r) => {
        if (r.end <= from) return r;
        if (r.start >= oldEnd) return { ...r, start: r.start + shift, end: r.end + shift };
        return null;
      })
      .filter((r): r is WordRecord => r !== null)
      // A letter typed against a word makes it another word.
      .filter(
        (r) =>
          text.slice(r.start, r.end) === r.word &&
          !WORD_CHARACTER.test(text[r.start - 1] ?? '') &&
          !WORD_CHARACTER.test(text[r.end] ?? ''),
      );
    return { ...d, text, records, caret: textarea?.selectionEnd ?? d.caret };
  });
}

function moveCaret() {
  if (!textarea) return;
  const caret = textarea.selectionEnd ?? 0;
  if (get(doc).caret !== caret) doc.update((d) => ({ ...d, caret }));
}

/**
 * The find field types Bangla too while the editor does, without a bar and without teaching the
 * personal store: a search is not writing.
 */
export function mountFindField(el: HTMLInputElement): () => void {
  let attached: ObadhField | null = null;
  const stop = derived([client, language], ([obadh, lang]) => (lang === 'bn' ? obadh : null)).subscribe((obadh) => {
    attached?.detach();
    attached = obadh ? attach(el, obadh, { learn: false, smartPunctuation: false, wordEmoji: false }) : null;
  });
  return () => {
    stop();
    attached?.detach();
  };
}

// ------------------------------------------------------------------------------- the selection

function tail(text: string): string {
  if (text.length <= CONTEXT_UNITS) return text;
  const cut = text.slice(-CONTEXT_UNITS);
  const first = cut.charCodeAt(0);
  return first >= 0xdc00 && first <= 0xdfff ? cut.slice(1) : cut;
}

export const selection = derived(doc, (d): Selection => {
  if (d.open) {
    return { kind: 'open', open: d.open, context: tail(d.text.slice(0, d.caret - d.open.literal.length)) };
  }
  // The word the caret is in, or the one it has just passed with a space or a mark after it.
  const record = d.records.findLast((r) => r.start <= d.caret && d.caret <= r.end + 1);
  if (record) return { kind: 'record', record, context: tail(d.text.slice(0, record.start)) };
  const near = (d.text[d.caret - 1] ?? '') + (d.text[d.caret] ?? '');
  if (WORD_CHARACTER.test(near)) return { kind: 'untracked', context: '' };
  return { kind: 'none', context: tail(d.text.slice(0, d.caret)) };
});

/** The literal of the selected word: what its keys give, which the generator's corrections are for. */
export function literalOf(s: Selection, obadh: Obadh | null): string | null {
  if (s.kind === 'open') return s.open.literal;
  if (s.kind !== 'record') return null;
  const fromRanking = s.record.ranking?.items.find((i) => i.literal)?.text;
  if (fromRanking) return fromRanking;
  return s.record.keys && obadh ? obadh.preview(s.record.keys) : null;
}

// ------------------------------------------------------------------------------- inspector calls

/*
  The inspector asks its own questions on its own session, so they never supersede the field's.
  They wait until the field has its answer for the open word, because the engine answers one
  call at a time and the field's call is the one a reader is waiting for.
*/
const nextWordsCache = new Map<string, NextWord[]>();
let inspectTimer: ReturnType<typeof setTimeout> | null = null;
let inspected = '';

onLearned(() => nextWordsCache.clear());

function selectionKey(s: Selection): string {
  if (s.kind === 'open') return `open ${s.open.keys} ${s.open.ranking ? 'answered' : ''}`;
  if (s.kind === 'record') return `record ${s.record.id}`;
  return `${s.kind} ${s.context.length}`;
}

async function inspect(s: Selection, key: string) {
  const obadh = get(client);
  const session = inspectorSession;
  const tier = get(engine).tier;
  if (!obadh || !session || s.kind === 'untracked') return;
  const word = s.kind === 'open' ? s.open.literal : s.kind === 'record' ? s.record.word : null;
  const literal = literalOf(s, obadh);
  const result: Inspection = { context: s.context, next: null, word, score: null, literal, literalFrequency: null };

  try {
    if (tier >= 1 && literal) result.literalFrequency = await obadh.frequency(literal);
    if (tier < 2) {
      result.next = 'needsModel';
    } else {
      const cached = nextWordsCache.get(s.context);
      if (cached) {
        result.next = cached;
      } else {
        const at = performance.now();
        const answer = await session.suggest({ committed: s.context, limit: 8 });
        remember('inspectorNext', performance.now() - at);
        nextWordsCache.set(s.context, answer.words);
        if (nextWordsCache.size > 64) nextWordsCache.delete(nextWordsCache.keys().next().value!);
        result.next = answer.words;
      }
      if (word) result.score = (await session.score({ committed: s.context, words: [word] })).scores[0] ?? null;
    }
  } catch (error) {
    // A newer question superseded this one; its own answer follows.
    if (error instanceof DOMException && error.name === 'AbortError') return;
    if (error instanceof Error && error.name === 'NoModel') result.next = 'needsModel';
    else result.next = 'error';
  }
  if (inspected === key) inspection.set(result);
}

derived([selection, engine], ([s, e]) => [s, e.tier] as const).subscribe(([s, tier]) => {
  const key = `${selectionKey(s)} ${tier}`;
  if (key === inspected) return;
  inspected = key;
  if (inspectTimer) clearTimeout(inspectTimer);
  // An open word is inspected once its candidates are in, and not on every key.
  if (s.kind === 'open' && !s.open.ranking && tier > 0) return;
  inspectTimer = setTimeout(() => void inspect(s, key), s.kind === 'open' ? 120 : 30);
});
