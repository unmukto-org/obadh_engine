/**
 * The editor around the field: the typing language, the document's name and text kept in this
 * browser, undo and redo, files, find and replace, text size and the counts.
 *
 * The input layer writes with `setRangeText`, which the browser's own undo does not record, so
 * the editor keeps its own history: a step is the state before a run of typing, and a run ends at
 * a space, a pause, or any edit that is not plain typing.
 */
import { derived, get, writable } from 'svelte/store';

export type Language = 'bn' | 'en';

const KEY = {
  text: 'obadh-playground:text',
  name: 'obadh-playground:name',
  size: 'obadh-playground:size',
  language: 'obadh-playground:language',
};

function read(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function write(key: string, value: string) {
  try {
    if (value === '') localStorage.removeItem(key);
    else localStorage.setItem(key, value);
  } catch {
    // Storage full or blocked: the document still works for this visit.
  }
}

export const SIZES = [18, 20, 22, 25, 28] as const;
const DEFAULT_SIZE = 22;

function stored<T extends string | number>(key: string, initial: T, parse: (s: string) => T | null) {
  const raw = read(key);
  const store = writable<T>(raw === null ? initial : (parse(raw) ?? initial));
  store.subscribe((value) => write(key, value === initial ? '' : String(value)));
  return store;
}

export const language = stored<Language>(KEY.language, 'bn', (s) => (s === 'en' ? 'en' : s === 'bn' ? 'bn' : null));
export const name = stored<string>(KEY.name, '', (s) => s);
export const size = stored<number>(KEY.size, DEFAULT_SIZE, (s) =>
  (SIZES as readonly number[]).includes(Number(s)) ? Number(s) : null,
);

export function toggleLanguage() {
  language.update((l) => (l === 'bn' ? 'en' : 'bn'));
}

export function stepSize(step: 1 | -1) {
  size.update((s) => {
    const at = SIZES.indexOf(s as (typeof SIZES)[number]);
    return SIZES[Math.min(SIZES.length - 1, Math.max(0, (at < 0 ? SIZES.indexOf(DEFAULT_SIZE) : at) + step))];
  });
}

// ----------------------------------------------------------------------------------- the text

let field: HTMLTextAreaElement | null = null;
let saveTimer: ReturnType<typeof setTimeout> | null = null;

/** The document's text, as of the last edit: what the counts and find read. */
export const text = writable('');

/** The saved text, for the field to start with. */
export function savedText(): string {
  return read(KEY.text) ?? '';
}

function changed() {
  if (!field) return;
  const value = field.value;
  text.set(value);
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => write(KEY.text, value), 300);
}

// -------------------------------------------------------------------------------- the history

interface State {
  text: string;
  start: number;
  end: number;
}

const LIMIT = 500;
const PAUSE_MS = 700;
const undoStack: State[] = [];
const redoStack: State[] = [];
let current: State = { text: '', start: 0, end: 0 };
let sawBefore = false;
let lastTypedAt = 0;
let restoring = false;

export const canUndo = writable(false);
export const canRedo = writable(false);

function snapshot(): State {
  return field
    ? { text: field.value, start: field.selectionStart ?? 0, end: field.selectionEnd ?? 0 }
    : current;
}

function push(state: State) {
  const top = undoStack.at(-1);
  if (top && top.text === state.text) return;
  undoStack.push(state);
  if (undoStack.length > LIMIT) undoStack.shift();
  redoStack.length = 0;
  canUndo.set(true);
  canRedo.set(false);
}

function beforeInput(e: Event) {
  const event = e as InputEvent;
  if (event.inputType === 'historyUndo' || event.inputType === 'historyRedo') {
    event.preventDefault();
    event.stopImmediatePropagation();
    if (event.inputType === 'historyUndo') undo();
    else redo();
    return;
  }
  const now = performance.now();
  const typing = event.inputType === 'insertText' || event.inputType === 'deleteContentBackward';
  const boundary = !typing || now - lastTypedAt > PAUSE_MS || /[\s।,.?!;:]/u.test(event.data ?? '');
  lastTypedAt = now;
  sawBefore = true;
  if (boundary) push(current);
}

function input() {
  if (!restoring && !sawBefore) push(current);
  sawBefore = false;
  current = snapshot();
  changed();
}

function select() {
  if (field && document.activeElement === field) current = { ...current, ...snapshotSelection() };
}

function snapshotSelection() {
  return { start: field?.selectionStart ?? 0, end: field?.selectionEnd ?? 0 };
}

function restore(state: State, inputType: 'historyUndo' | 'historyRedo' | 'insertReplacementText') {
  if (!field) return;
  restoring = true;
  try {
    field.value = state.text;
    field.setSelectionRange(state.start, state.end);
    field.dispatchEvent(new InputEvent('input', { bubbles: true, inputType }));
  } finally {
    restoring = false;
  }
  current = snapshot();
  changed();
}

export function undo() {
  const state = undoStack.pop();
  if (!state) return;
  redoStack.push(snapshot());
  canUndo.set(undoStack.length > 0);
  canRedo.set(true);
  restore(state, 'historyUndo');
}

export function redo() {
  const state = redoStack.pop();
  if (!state) return;
  undoStack.push(snapshot());
  canUndo.set(true);
  canRedo.set(redoStack.length > 0);
  restore(state, 'historyRedo');
}

/** Replaces `from`..`to` with `insert` as one undoable step, leaving the selection on `select`. */
export function replaceRange(from: number, to: number, insert: string, select?: [number, number]) {
  if (!field) return;
  push(snapshot());
  const value = field.value.slice(0, from) + insert + field.value.slice(to);
  const end = from + insert.length;
  restore({ text: value, start: select?.[0] ?? end, end: select?.[1] ?? end }, 'insertReplacementText');
}

/** Replaces the whole text as one undoable step. */
export function replaceAll(value: string, caret = value.length) {
  if (!field) return;
  replaceRange(0, field.value.length, value, [caret, caret]);
}

// ------------------------------------------------------------------------------------- files

export function newDocument() {
  replaceAll('', 0);
  name.set('');
  field?.focus();
}

export async function openFile(file: File) {
  const content = await file.text();
  replaceAll(content.replace(/\r\n?/g, '\n'), 0);
  name.set(file.name.replace(/\.(txt|text|md)$/i, ''));
  field?.focus();
}

export function saveFile() {
  if (!field) return;
  const blob = new Blob([field.value], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${(get(name).trim() || 'Untitled').replace(/[\\/:*?"<>|]/g, '-')}.txt`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function copyAll(): Promise<boolean> {
  if (!field) return false;
  try {
    await navigator.clipboard.writeText(field.value);
    return true;
  } catch {
    return false;
  }
}

// ------------------------------------------------------------------------------------ counts

const words = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter('bn', { granularity: 'word' }) : null;
const graphemes = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter('bn', { granularity: 'grapheme' }) : null;

export const counts = derived(text, (t) => {
  let w = 0;
  let c = 0;
  if (words && graphemes) {
    for (const s of words.segment(t)) if (s.isWordLike) w++;
    for (const _ of graphemes.segment(t)) c++;
  } else {
    w = t.trim() ? t.trim().split(/\s+/).length : 0;
    c = [...t].length;
  }
  return { words: w, characters: c };
});

// -------------------------------------------------------------------------------------- find

export interface Find {
  open: boolean;
  query: string;
  replacement: string;
  matchCase: boolean;
  /** The current match, an index into `matches`. */
  at: number;
}

export const find = writable<Find>({ open: false, query: '', replacement: '', matchCase: false, at: 0 });

const MATCHES_KEPT = 2000;

export const matches = derived([text, find], ([t, f]): [number, number][] => {
  if (!f.open || !f.query) return [];
  const hay = f.matchCase ? t : t.toLocaleLowerCase();
  const needle = f.matchCase ? f.query : f.query.toLocaleLowerCase();
  const out: [number, number][] = [];
  for (let i = hay.indexOf(needle); i >= 0 && out.length < MATCHES_KEPT; i = hay.indexOf(needle, i + needle.length)) {
    out.push([i, i + needle.length]);
  }
  return out;
});

/** Moves to the next (1) or previous (-1) match, from the caret when `fromCaret`. */
export function findStep(step: 1 | -1, fromCaret = false) {
  const list = get(matches);
  if (list.length === 0) return;
  find.update((f) => {
    let at = f.at;
    if (fromCaret && field) {
      const caret = field.selectionEnd ?? 0;
      at = list.findIndex(([s]) => s >= caret);
      if (at < 0) at = 0;
    } else {
      at = (((f.at + step) % list.length) + list.length) % list.length;
    }
    return { ...f, at };
  });
}

export function replaceCurrent() {
  const list = get(matches);
  const f = get(find);
  const m = list[Math.min(f.at, list.length - 1)];
  if (!m) return;
  replaceRange(m[0], m[1], f.replacement);
}

export function replaceEvery() {
  const list = get(matches);
  if (!field || list.length === 0) return;
  const f = get(find);
  let value = '';
  let from = 0;
  for (const [s, e] of list) {
    value += field.value.slice(from, s) + f.replacement;
    from = e;
  }
  value += field.value.slice(from);
  replaceAll(value, field.selectionEnd ?? 0);
}

/** Closes find and puts the caret on the current match. */
export function closeFind() {
  const list = get(matches);
  const m = list[get(find).at];
  find.update((f) => ({ ...f, open: false }));
  if (field) {
    field.focus();
    if (m) field.setSelectionRange(m[0], m[1]);
  }
}

// ----------------------------------------------------------------------------------- mounting

/** Takes the field: restores the saved text into it and starts the history. */
export function mountEditor(el: HTMLTextAreaElement, around: HTMLElement): () => void {
  field = el;
  current = snapshot();
  text.set(el.value);
  around.addEventListener('beforeinput', beforeInput, true);
  el.addEventListener('input', input);
  document.addEventListener('selectionchange', select);
  return () => {
    around.removeEventListener('beforeinput', beforeInput, true);
    el.removeEventListener('input', input);
    document.removeEventListener('selectionchange', select);
    if (saveTimer) {
      clearTimeout(saveTimer);
      write(KEY.text, el.value);
    }
    field = null;
  };
}
