// The input policy: what each key does to a text field's text, what the bar offers, what commits,
// and what is learned. It is the behaviour the shared typing cases state (tests/typing-cases), as a
// synchronous state machine over a model of the field: the DOM layer (attach.ts) feeds it events
// and engine answers and writes its text back. The engine's own output (literals, the generator's
// list, smileys, protection, word emoji) comes in through `ComposerEngine`, `answer()` and the
// other answer methods.
import type { Correction } from '../../wasm/obadh.js';
import { gateReplaces, allowsCorrectionOf } from './gate.js';

export type FieldKind =
  | 'text'
  | 'search'
  | 'ascii'
  | 'personName'
  | 'password'
  | 'email'
  | 'url'
  | 'number'
  | 'oneTimeCode';

/** A host's opt-outs; an absent option is the default (on). */
export interface FieldOptions {
  autocorrection?: boolean;
  spellCheck?: boolean;
  smartQuotes?: boolean;
  smartDashes?: boolean;
  smartSpacing?: boolean;
  /** A double space after a word to a dari (a period where Bangla is not typed), and `...` to an ellipsis. */
  doubleSpacePeriod?: boolean;
}

export interface ComposerSettings {
  /** How many text entries the bar shows. */
  slots: number;
  /** The user's automatic replacement setting. */
  autoReplace: boolean;
  /**
   * An exact English loanword commits as the Bangla word even with `autoReplace` off, as on iOS
   * (default true). With false, it is offered like any other correction.
   */
  loanwords?: boolean;
  /** Offer emoji for the word or phrase before the cursor (default true). */
  wordEmoji?: boolean;
}

/** The engine's synchronous answers. */
export interface ComposerEngine {
  /** The deterministic literal of raw keys. */
  literal(keys: string): string;
  /**
   * A smiley's emoji (or null), and whether some smiley starts with these keys; null for neither.
   * A Bangla digit matches the ASCII digit in its place.
   */
  smiley(keys: string): { emoji: string | null; prefix: boolean } | null;
}

/** The engine's answer for an open word, with the personal store's protection of its two words. */
export interface WordAnswer {
  /** The literal's lexicon frequency; 0 when it is not a lexicon word. */
  literalFrequency: bigint;
  /** The generator's list in its own order. */
  gate: Correction[];
  /** The texts the bar shows after the literal, when they are not the gate's texts (a learned order). */
  display?: string[];
  /** Whether the literal is protected. */
  literalProtected: boolean;
  /** Whether the first gate record that differs from the literal is protected (false when none). */
  topProtected: boolean;
}

export type LearnEventName = 'typed' | 'autoKept' | 'tapped' | 'keptLiteral' | 'undo';
const LEARN_NAMES: readonly LearnEventName[] = ['typed', 'autoKept', 'tapped', 'keptLiteral', 'undo'];

export interface LearnCall {
  /** A label for the receipt this call returns (`r1`, `r2`, ... in call order). */
  receipt: string;
  event: number;
  eventName: LearnEventName;
  /** The text before the word, from the start of the field. */
  committed: string;
  word: string;
}

export type CommitBy = 'literal' | 'gate' | 'loanword' | 'tap' | 'tapLiteral' | 'alternative' | 'nextWord' | 'emoji';

/** The engine's word emoji for a text: how many of its last words the match covers, and the emoji. */
export interface EmojiAnswer {
  words: number;
  emoji: string[];
}

/** What an event did, besides the text. */
export interface EventResult {
  /** The committed word, how, and the keys typed for it (null for a word taken from the bar untyped). */
  committed: { word: string; by: CommitBy; keys: string | null } | null;
  undo: { removed: string; restored: string } | null;
  learn: LearnCall[];
  /** Receipt labels to unlearn. */
  unlearn: string[];
  /** Backspace on committed text: the host deletes one grapheme, then the text is passed to `sync`. */
  hostDelete: boolean;
}

export interface OpenWord {
  keys: string;
  literal: string;
  replacement: string | null;
  protection: { literal: boolean; top: boolean | null } | null;
}

/** One entry the bar offers. */
export interface Offer {
  text: string;
  kind: 'literal' | 'correction' | 'emoji' | 'next' | 'alternative';
}

/** What the composer needs from the engine to complete its bar. */
export interface Wants {
  /** The answer for the open word's keys, after the text before it. */
  answer: { keys: string; committed: string } | null;
  /** Alternatives for the committed word at the cursor. */
  alternatives: string | null;
  /** Next words after the text before the cursor. */
  nextWords: string | null;
  /** Word emoji for this text: the text before the cursor or before a committed word's end, ending with a word. */
  emoji: string | null;
}

// ------------------------------------------------------------------------------- field policy

interface Policy {
  numeric: boolean;
  usesBangla: boolean;
  allowsSuggestions: boolean;
  allowsCorrections: boolean;
  allowsCursorCorrections: boolean;
  allowsLearning: boolean;
  allowsSmileys: boolean;
  allowsWordEmoji: boolean;
  smartQuotes: boolean;
  smartDashes: boolean;
  smartSpacing: boolean;
  doubleSpacePeriod: boolean;
}

function policyOf(kind: FieldKind, o: FieldOptions): Policy {
  const secure = kind === 'password';
  const privateText = kind === 'password' || kind === 'oneTimeCode';
  const numeric = kind === 'number';
  const layout = numeric ? 'number' : kind === 'email' || kind === 'url' || kind === 'search' ? kind : 'standard';
  const prose = !secure && !numeric && layout !== 'email' && layout !== 'url' && !privateText;
  const usesBangla = prose && kind !== 'ascii';
  const personName = kind === 'personName';
  const allowsCorrections = usesBangla && o.autocorrection !== false && !personName;
  return {
    numeric,
    usesBangla,
    allowsSuggestions: usesBangla,
    allowsCorrections,
    allowsCursorCorrections: allowsCorrections && o.spellCheck !== false,
    allowsLearning: usesBangla && !personName,
    allowsSmileys: prose && o.autocorrection !== false && !personName,
    allowsWordEmoji: usesBangla && !personName,
    smartQuotes: prose && o.smartQuotes !== false,
    smartDashes: prose && o.smartDashes !== false,
    smartSpacing: prose && o.smartSpacing !== false,
    doubleSpacePeriod: prose && layout !== 'search' && o.doubleSpacePeriod !== false,
  };
}

// ------------------------------------------------------------------------------- characters

const EM_DASH = '—';
const ELLIPSIS = '…';
export const DARI = '।';
const TERMINATORS = new Set([DARI, '?', '!']);
const SMILEY_ENDERS = new Set(['.', ',', '!', '?', DARI, ' ', '\n', '\t']);

const isSpace = (c: string) => /^\s$/u.test(c);
const isLetterOrDigit = (c: string) => /^[\p{L}\p{Nd}]$/u.test(c);
const isBoundary = (c: string) => isSpace(c) || /^[\p{P}\p{S}]$/u.test(c);
const isAsciiLetter = (c: string) => /^[A-Za-z]$/.test(c);
/**
 * A character of a word as the engine's word emoji lookup reads one: alphabetic (Ⓐ included, as
 * Rust's `is_alphanumeric` counts it), a number, a mark or a joiner, but not an emoji's variation
 * selector or keycap mark.
 */
const isWordChar = (c: string) =>
  /^[\p{Alphabetic}\p{N}\p{M}\u200C\u200D]$/u.test(c) && !/^[\uFE00-\uFE0F\u20E3\u{E0100}-\u{E01EF}]$/u.test(c);
const lastChar = (s: string) => (s ? (Array.from(s.slice(-2)).pop() ?? '') : '');

/** Bangla digits as their ASCII keys. */
/** A Bangla digit continues a smiley but never starts one: on its own it is a numeral. */
const isBanglaDigit = (c: string) => /^[০-৯]$/u.test(c);

function isOpeningContext(before: string): boolean {
  if (before === '') return true;
  const last = lastChar(before);
  return isSpace(last) || '([{“‘।'.includes(last);
}

/** Smart punctuation: how many characters before the cursor to replace, and what to insert. */
function substitute(raw: string, before: string, p: Policy): [number, string] {
  if (raw === '-' && p.smartDashes && before.endsWith('-') && !before.endsWith(EM_DASH)) return [1, EM_DASH];
  if (raw === '.' && p.doubleSpacePeriod && before.length - before.replace(/\.+$/, '').length >= 2) return [2, ELLIPSIS];
  if (raw === '"' && p.smartQuotes) return [0, isOpeningContext(before) ? '“' : '”'];
  if (raw === "'" && p.smartQuotes) return [0, isOpeningContext(before) ? '‘' : '’'];
  return [0, raw];
}

/** Double space after a word: the space becomes the terminator and a space. */
function doubleSpace(before: string, terminator: string): string | null {
  if (!before.endsWith(' ')) return null;
  const chars = Array.from(before.slice(0, -1));
  let i = chars.length - 1;
  while (i > 0 && /^\p{M}$/u.test(chars[i]!)) i--;
  const base = chars[i];
  if (base === undefined || !/^[\p{L}\p{N}]$/u.test(base)) return null;
  return terminator + ' ';
}

/** The word around the cursor, if the cursor touches one: [whole word, part before, part after]. */
function cursorWord(before: string, after: string): [string, string, string] | null {
  const b = Array.from(before);
  let i = b.length;
  while (i > 0 && !isBoundary(b[i - 1]!)) i--;
  const part = b.slice(i).join('');
  if (part === '') return null;
  const a = Array.from(after);
  let j = 0;
  while (j < a.length && !isBoundary(a[j]!)) j++;
  const rest = a.slice(0, j).join('');
  return [part + rest, part, rest];
}

const segmenter = typeof Intl !== 'undefined' && 'Segmenter' in Intl ? new Intl.Segmenter() : null;

/** The length of the last grapheme of `s` (what a host's backspace removes). */
function lastGraphemeLength(s: string): number {
  if (s === '') return 0;
  if (segmenter) {
    let last = '';
    for (const { segment } of segmenter.segment(s.slice(-32))) last = segment;
    return last.length;
  }
  return lastChar(s).length;
}

// ------------------------------------------------------------------------------- the composer

interface Undo {
  literal: string;
  inserted: string;
  tail: string;
  learnsKeep: boolean;
  receipt: string | null;
}

/** A shown bar entry while a word is open: deterministic (the literal) or offered. */
type Entry = [text: string, det: boolean];

/** The emoji the bar shows at most. */
const EMOJI_SHOWN = 3;

export class Composer {
  text: string;
  cursor: number;
  private readonly p: Policy;
  // The open word.
  private keys = '';
  private literalInput = false;
  private smileysAllowed = false;
  private quotePreview: string | null = null;
  private comp: Entry[] = [];
  private target: string | null = null;
  private loanword: string | null = null;
  private resolved = false;
  private protection: OpenWord['protection'] = null;
  private oov = false;
  /** What the field shows for the open word, ending at the cursor. */
  private composed = '';
  // Around commits.
  private undo: Undo | null = null;
  /** The text before the cursor right after `.` became a dari: the bar offers the dot until the next event. */
  private dot: string | null = null;
  private dotOffered = false;
  private previousSpace = false;
  private receipts = 0;
  private result: EventResult = emptyResult();
  // Answers for the bar without an open word.
  private alternativesFor: { word: string; list: string[] } | null = null;
  private nextWordsFor: { context: string; list: string[] } | null = null;
  private emojiFor: { text: string; answer: EmojiAnswer } | null = null;
  /**
   * After a commit, the text up to the committed word's end: the bar keeps offering its emoji
   * beside the next words until the next key other than a space, a tap, or any outside change.
   */
  private carry: string | null = null;

  constructor(
    private readonly engine: ComposerEngine,
    readonly kind: FieldKind,
    options: FieldOptions,
    private readonly settings: ComposerSettings,
    start: { text: string; cursor: number } = { text: '', cursor: 0 },
  ) {
    this.p = policyOf(kind, options);
    this.text = start.text;
    this.cursor = start.cursor;
  }

  /** Whether the field takes Obadh's typing at all (a password field does not). */
  get composes(): boolean {
    return this.p.usesBangla;
  }

  // ----------------------------------------------------------------------------- events

  /** A character key: a letter, a digit or a mark, as the key types it. */
  press(c: string): EventResult {
    return this.event(() => {
      if (isAsciiLetter(c) || this.joinsWord(c)) this.pressCharacter(c);
      else if (c === '.' && this.typesDari()) this.pressDot();
      else this.pressSymbol(c);
    });
  }

  /** The space key; `quick` when it follows a space key press within 0.35 s. */
  space(quick = false): EventResult {
    return this.event(() => this.pressSpace(quick));
  }

  /** Return (`'\n'`), or Tab (`'\t'`) where the platform types it. */
  enter(glyph = '\n'): EventResult {
    return this.event(() => this.pressEnter(glyph));
  }

  /** Commits the open word where it stands, with nothing after it (Return in a single-line field). */
  commit(): EventResult {
    return this.event(() => {
      this.undo = null;
      this.commitOpen();
      this.previousSpace = false;
    });
  }

  /** Backspace: one unit, or the word unit (a delete-word command). */
  deleteBackward(unit: 'character' | 'word' = 'character'): EventResult {
    return this.event(() => this.pressBackspace(unit));
  }

  /** A tap on entry `index` of `offered()`. */
  tap(index: number): EventResult {
    return this.event(() => this.tapEntry(index));
  }

  /** The text or the cursor changed outside the composer: everything open is dropped. */
  sync(text: string, cursor: number): EventResult {
    return this.event(() => {
      this.resetBookkeeping();
      this.text = text;
      this.cursor = cursor;
    });
  }

  /** The engine's answer for `keys`; ignored unless they are still the open word's keys. */
  answer(keys: string, answer: WordAnswer): boolean {
    if (keys !== this.keys || this.keys === '') return false;
    if (!this.suggests()) return false;
    this.oov = false;
    if (!this.p.allowsCorrections || this.isSmiley()) return false;
    const shown = this.preview();
    const baseline = shown === '' ? 0n : answer.literalFrequency;
    this.oov = shown !== '' && baseline === 0n;
    this.mergeCandidates(answer.display ?? answer.gate.map((r) => r.text));
    this.resolve(this.settings.autoReplace, baseline, answer.gate, answer.literalProtected, answer.topProtected);
    const top = answer.gate.find((r) => r.text !== shown);
    this.protection = { literal: answer.literalProtected, top: top === undefined ? null : answer.topProtected };
    return true;
  }

  /** Alternatives for the committed word `word` (the engine's list; the word itself is dropped). */
  alternatives(word: string, list: string[]): void {
    this.alternativesFor = { word, list };
  }

  /** Next words after `context`. */
  nextWords(context: string, list: string[]): void {
    this.nextWordsFor = { context, list };
  }

  /** Word emoji for `text`, as `wants().emoji` asked; shown only while it is still the text asked for. */
  wordEmoji(text: string, answer: EmojiAnswer): void {
    this.emojiFor = { text, answer };
  }

  /**
   * The model changed: the open word's emoji are asked again, and a committed word's offer ends
   * rather than appear late.
   */
  modelChanged(): void {
    this.emojiFor = null;
    this.carry = null;
  }

  // ----------------------------------------------------------------------------- state

  get open(): OpenWord | null {
    if (this.keys === '') return null;
    const corrects = !this.isSmiley() && !this.literalInput && this.p.allowsCorrections;
    return {
      keys: this.keys,
      literal: this.preview(),
      replacement: corrects ? (this.loanword ?? this.target) : null,
      protection: this.resolved ? this.protection : null,
    };
  }

  /** What the bar offers. */
  offered(): Offer[] {
    if (!this.suggests()) return [];
    return this.withEmoji(this.textOffers());
  }

  /** The bar's text entries, without word emoji; right after `.` became a dari, the dot comes first. */
  private textOffers(): Offer[] {
    const offers = this.wordOffers();
    if (this.keys !== '' || this.dot === null || this.dot !== this.before()) return offers;
    return [{ text: '.', kind: 'literal' as const }, ...offers].slice(0, Math.max(1, this.settings.slots));
  }

  private wordOffers(): Offer[] {
    if (this.keys !== '') {
      return this.active().map(([text, det], i) => ({
        text,
        kind: det ? 'literal' : this.smileyEmoji() !== null && i === 0 ? 'emoji' : 'correction',
      }));
    }
    const before = this.before();
    if (!/\S/u.test(before)) return [];
    const word = cursorWord(before, this.text.slice(this.cursor));
    if (word) {
      if (!this.p.allowsCursorCorrections) return [];
      if (this.alternativesFor?.word !== word[0]) return [];
      return this.alternativesFor.list
        .filter((a) => a !== '' && a !== word[0])
        .slice(0, this.settings.slots)
        .map((text) => ({ text, kind: 'alternative' }));
    }
    if (this.nextWordsFor?.context !== before) return [];
    return [...new Set(this.nextWordsFor.list.filter((w) => w !== ''))]
      .slice(0, this.settings.slots)
      .map((text) => ({ text, kind: 'next' }));
  }

  /** Word emoji go after the text entries and take the last text slot, as on iOS; two text entries always stay. */
  private withEmoji(texts: Offer[]): Offer[] {
    const emoji = this.emojiShown();
    if (emoji === null) return texts;
    return [
      ...texts.slice(0, Math.max(2, this.settings.slots - 1)),
      ...emoji.emoji.slice(0, EMOJI_SHOWN).map((text): Offer => ({ text, kind: 'emoji' })),
    ];
  }

  /** The text whose word emoji the bar offers now, or null. */
  private emojiText(): string | null {
    if (!this.p.allowsWordEmoji || this.settings.wordEmoji === false) return null;
    if (this.keys === '') return this.carry;
    if (this.isSmiley() || this.literalInput || this.preview() === '') return null;
    // Only a whole word: nothing attached to it on either side of the open word.
    const start = this.cursor - this.composed.length;
    const previous = lastChar(this.text.slice(0, start));
    const next = Array.from(this.text.slice(this.cursor, this.cursor + 2))[0];
    if (previous !== '' && isWordChar(previous)) return null;
    if (next !== undefined && isWordChar(next)) return null;
    return this.before();
  }

  /** The word emoji answer for the text now, when it has emoji. */
  private emojiShown(): EmojiAnswer | null {
    const text = this.emojiText();
    if (text === null || this.emojiFor?.text !== text || this.emojiFor.answer.emoji.length === 0) return null;
    return this.emojiFor.answer;
  }

  /** The entry the bar shows in quotes as "keep my spelling", or null. */
  quoted(): string | null {
    if (this.keys === '') return null;
    return this.smileyEmoji() !== null || this.loanword !== null || this.oov ? this.preview() : null;
  }

  /** What the bar needs from the engine now. */
  wants(): Wants {
    const none: Wants = { answer: null, alternatives: null, nextWords: null, emoji: null };
    if (!this.suggests()) return none;
    const text = this.emojiText();
    const emoji = text !== null && this.emojiFor?.text !== text ? text : null;
    if (this.keys !== '') {
      // A token without letters (digits, ৳) has no corrections to ask for.
      const word = /[A-Za-z]/.test(this.keys);
      if (this.resolved || !this.p.allowsCorrections || this.isSmiley() || this.literalInput || !word) return { ...none, emoji };
      return { ...none, emoji, answer: { keys: this.keys, committed: this.text.slice(0, this.cursor - this.composed.length) } };
    }
    const before = this.before();
    if (!/\S/u.test(before)) return { ...none, emoji };
    const word = cursorWord(before, this.text.slice(this.cursor));
    if (word) {
      const alternatives = this.p.allowsCursorCorrections && this.alternativesFor?.word !== word[0] ? word[0] : null;
      return { ...none, emoji, alternatives };
    }
    return { ...none, emoji, nextWords: this.nextWordsFor?.context === before ? null : before };
  }

  // ----------------------------------------------------------------------------- internals

  private event(f: () => void): EventResult {
    this.result = emptyResult();
    this.dotOffered = false;
    f();
    if (!this.dotOffered) this.dot = null;
    return this.result;
  }

  /**
   * In a Bangla field, digits, `$` and `^` join the word as letters do, and the engine writes them
   * (১, ৳, ঁ). A dot after a digit joins the number: ৩.৫, or ১। when nothing follows.
   */
  private joinsWord(c: string): boolean {
    if (!this.p.usesBangla || this.p.numeric) return false;
    if (/^[0-9$^]$/.test(c)) return true;
    return c === '.' && /[0-9]$/.test(this.keys) && !this.isSmiley() && !this.literalInput;
  }

  /** Whether `.` types a dari: in a Bangla field, unless it continues a smiley or a literal token. */
  private typesDari(): boolean {
    if (!this.p.usesBangla) return false;
    return this.keys === '' || !(this.isSmiley() || this.literalInput || this.canAppendSmiley('.'));
  }

  private before(): string {
    return this.text.slice(0, this.cursor);
  }

  private suggests(): boolean {
    return this.p.allowsSuggestions || (this.p.allowsSmileys && this.isSmiley());
  }

  private smileyOf(keys: string) {
    return keys === '' ? null : this.engine.smiley(keys);
  }

  private isSmileyPrefix(keys: string): boolean {
    return this.smileyOf(keys)?.prefix === true;
  }

  private isSmiley(): boolean {
    if (!this.smileysAllowed || !this.isSmileyPrefix(this.keys)) return false;
    return Array.from(this.keys).some((c) => !isLetterOrDigit(c)) || this.smileyOf(this.keys)?.emoji != null;
  }

  private smileyEmoji(): string | null {
    return this.smileysAllowed ? (this.smileyOf(this.keys)?.emoji ?? null) : null;
  }

  private preview(): string {
    return this.comp[0]?.[0] ?? '';
  }

  private beginInput(literal: boolean, smileys: boolean, quote: string | null = null): void {
    if (this.keys !== '') return;
    this.literalInput = literal;
    this.smileysAllowed = smileys;
    this.quotePreview = quote;
  }

  private canAppendSmiley(c: string): boolean {
    if (this.keys === '' && isBanglaDigit(c)) return false;
    return this.smileysAllowed && this.isSmileyPrefix(this.keys + c);
  }

  private refreshDeterministic(): void {
    this.target = null;
    this.loanword = null;
    this.resolved = false;
    this.protection = null;
    this.oov = false;
    if (this.keys === '') {
      this.comp = [];
      return;
    }
    let shown: string;
    if (this.smileysAllowed && this.keys === "'" && this.quotePreview !== null) shown = this.quotePreview;
    else shown = this.literalInput || this.isSmiley() ? this.keys : this.engine.literal(this.keys);
    this.comp = shown ? [[shown, true]] : [];
  }

  private append(s: string): void {
    this.keys += s;
    this.refreshDeterministic();
  }

  private deleteKey(): boolean {
    if (this.keys === '') return false;
    const trailing = this.keys.length - this.keys.replace(/q+$/, '').length;
    // A pair of q keys (the chandrabindu) is one unit; an odd trailing q deletes alone.
    this.keys = this.keys.slice(0, -(trailing > 0 && trailing % 2 === 0 ? 2 : 1));
    this.refreshDeterministic();
    return true;
  }

  private clearInput(): void {
    this.keys = '';
    this.comp = [];
    this.target = null;
    this.loanword = null;
    this.resolved = false;
  }

  private active(): Entry[] {
    const list = this.activeEntries();
    const typed = this.typedForm();
    if (typed !== null && !list.some(([text]) => text === typed)) list.splice(1, 0, [typed, true]);
    return list;
  }

  /** A token without letters that the engine changed (১২৩ for 123, ৳৫ for $5) is offered as typed too. */
  private typedForm(): string | null {
    if (this.keys === '' || /[A-Za-z]/.test(this.keys) || this.isSmiley() || this.literalInput) return null;
    return this.keys !== this.preview() ? this.keys : null;
  }

  private activeEntries(): Entry[] {
    const emoji = this.smileyEmoji();
    if (emoji) return [[emoji, false], [this.preview(), true]];
    if (this.loanword === null) return this.comp.slice();
    const merged: Entry[] = [];
    const seen = new Set<string>();
    for (const entry of [[this.loanword, false] as Entry, ...this.comp.slice(0, 1), ...this.comp]) {
      if (!entry[0] || seen.has(entry[0])) continue;
      seen.add(entry[0]);
      merged.push(entry);
      if (merged.length === Math.max(2, this.settings.slots)) break;
    }
    return merged;
  }

  private mergeCandidates(texts: string[]): void {
    if (this.keys === '' || this.isSmiley() || this.literalInput) return;
    const merged: Entry[] = [];
    const seen = new Set<string>();
    const first = this.comp[0];
    if (first?.[1]) {
      merged.push(first);
      seen.add(first[0]);
    }
    for (const t of texts) {
      if (!t || seen.has(t)) continue;
      seen.add(t);
      merged.push([t, false]);
      if (merged.length === this.settings.slots) break;
    }
    if (merged.length) this.comp = merged;
  }

  private resolve(auto: boolean, baseline: bigint, gate: Correction[], literalProtected: boolean, topProtected: boolean): void {
    this.target = null;
    this.loanword = null;
    this.resolved = true;
    if (this.keys === '' || this.isSmiley() || this.literalInput) return;
    const first = this.comp[0];
    if (!first?.[1]) return;
    const shown = first[0];
    const loanword =
      this.settings.loanwords === false
        ? undefined
        : gate.find((r) => r.source === 9 && r.romanRepairCost === 0 && r.text !== '');
    if (loanword) {
      if (loanword.text !== shown) this.loanword = loanword.text;
      return;
    }
    if (!auto || !allowsCorrectionOf(this.keys) || literalProtected) return;
    const top = gate.find((r) => r.text !== shown);
    if (!top || !gateReplaces(baseline, top, topProtected)) return;
    if (!this.comp.some(([t]) => t === top.text)) return;
    this.target = top.text;
  }

  /** Commits the open word: what it inserts and how. Before any answer, the literal (or a smiley as typed). */
  private commitInput(allowCorrections: boolean): [string, CommitBy] | null {
    if (this.keys === '') return null;
    const literal = this.preview();
    const committed =
      this.isSmiley() || this.literalInput || !allowCorrections ? literal : (this.loanword ?? this.target ?? literal);
    const by: CommitBy = committed === literal ? 'literal' : committed === this.loanword ? 'loanword' : 'gate';
    this.clearInput();
    return [committed, by];
  }

  private setComposition(next: string): void {
    const start = this.cursor - this.composed.length;
    this.text = this.text.slice(0, start) + next + this.text.slice(this.cursor);
    this.cursor = start + next.length;
    this.composed = next;
  }

  private insert(s: string): void {
    this.text = this.text.slice(0, this.cursor) + s + this.text.slice(this.cursor);
    this.cursor += s.length;
  }

  private deleteBefore(): void {
    const n = lastGraphemeLength(this.before());
    this.text = this.text.slice(0, this.cursor - n) + this.text.slice(this.cursor);
    this.cursor -= n;
  }

  private learn(event: number, before: string, word: string): string | null {
    if (!this.p.allowsLearning || !/\S/u.test(word)) return null;
    const receipt = `r${++this.receipts}`;
    this.result.learn.push({ receipt, event, eventName: LEARN_NAMES[event]!, committed: before, word });
    return receipt;
  }

  private prepareInput(c: string): void {
    if (this.keys !== '') return;
    if (!(this.p.allowsSmileys && !isBanglaDigit(c) && this.isSmileyPrefix(c))) {
      this.beginInput(!this.p.usesBangla, false);
      return;
    }
    const context = this.before();
    const atBoundary = context === '' || isSpace(lastChar(context));
    const quote = substitute("'", context, { ...this.p, smartDashes: false, doubleSpacePeriod: false })[1];
    this.beginInput(!this.p.usesBangla, this.p.allowsSmileys && atBoundary, quote);
  }

  private commitOpen(trailing = ''): boolean {
    if (this.keys === '') return false;
    const literal = this.preview();
    const smiley = this.isSmiley();
    const literalMode = this.literalInput;
    const start = this.cursor - this.composed.length;
    const before = this.text.slice(0, start);
    const keys = this.keys;
    const offersEmoji = this.emojiText() !== null;
    const [committed, by] = this.commitInput(this.p.allowsCorrections)!;
    // The emoji stay offered for the word as it commits; a correction is looked up again.
    this.carry = offersEmoji && committed !== '' ? before + committed : null;
    if (committed && committed !== this.composed) this.setComposition(committed);
    if (trailing) this.insert(trailing);
    this.composed = '';
    let undo: Undo | null = null;
    if (committed !== literal && !literalMode && this.before().endsWith(committed + trailing)) {
      undo = { literal, inserted: committed + trailing, tail: this.before().slice(-128), learnsKeep: !smiley, receipt: null };
      this.undo = undo;
    }
    const word = /[A-Za-z]/.test(keys);
    const receipt = !smiley && !literalMode && word ? this.learn(committed === literal ? 0 : 1, before, committed) : null;
    if (undo) undo.receipt = receipt;
    this.result.committed = { word: committed, by, keys };
    return true;
  }

  private pressCharacter(c: string): void {
    if (this.p.numeric) return;
    this.undo = null;
    this.carry = null;
    this.prepareInput(c);
    if (this.canAppendSmiley(c)) {
      this.append(c);
      this.setComposition(this.preview());
      this.previousSpace = false;
      return;
    }
    if (this.keys !== '' && (this.isSmiley() || this.literalInput)) {
      this.commitOpen();
      this.prepareInput(c);
    }
    if (!this.p.usesBangla) {
      this.insert(c);
      this.previousSpace = false;
      return;
    }
    this.append(c);
    this.setComposition(this.preview());
    this.previousSpace = false;
  }

  private pressSymbol(c: string): void {
    if (this.p.numeric && !/^[0-9]$/.test(c)) return;
    const terminator = TERMINATORS.has(c) && this.p.usesBangla;
    this.undo = null;
    this.carry = null;
    this.prepareInput(c);
    if (!terminator && this.canAppendSmiley(c)) {
      this.append(c);
      this.setComposition(this.preview());
      this.previousSpace = false;
      return;
    }
    if (!terminator && c === ':' && this.keys !== '' && !this.isSmiley() && !this.literalInput) {
      // A colon inside a word is the bisarga.
      this.append(c);
      this.setComposition(this.preview());
      return;
    }
    if (terminator) {
      if (!this.commitOpen(c)) this.insert(c);
    } else {
      let done = false;
      if (this.smileyEmoji() !== null && SMILEY_ENDERS.has(c)) done = this.commitOpen(c);
      if (!done) {
        this.commitOpen();
        const [n, inserted] = substitute(c, this.before(), this.p);
        for (let i = 0; i < n; i++) this.deleteBefore();
        this.insert(inserted);
      }
    }
    this.previousSpace = false;
  }

  /** `.` in a Bangla field: a dari, with the dot offered in the bar; a second `.` right after gives `..`. */
  private pressDot(): void {
    const before = this.before();
    if (this.keys === '' && this.dot !== null && this.dot === before) {
      this.deleteBefore();
      this.insert('..');
      this.previousSpace = false;
      return;
    }
    if (this.keys === '' && before.endsWith('.')) {
      this.pressSymbol('.');
      return;
    }
    this.pressSymbol(DARI);
    if (this.before().endsWith(DARI)) {
      this.dot = this.before();
      this.dotOffered = true;
    }
  }

  private pressSpace(quick: boolean): void {
    if (this.p.numeric) return;
    this.undo = null;
    const within = this.previousSpace && quick;
    if (this.commitOpen(' ')) {
      this.previousSpace = true;
      return;
    }
    if (this.p.doubleSpacePeriod && within && this.text.slice(this.cursor) === '') {
      const replaced = doubleSpace(this.before(), this.p.usesBangla ? DARI : '.');
      if (replaced) {
        this.deleteBefore();
        this.insert(replaced);
        this.previousSpace = true;
        return;
      }
    }
    this.insert(' ');
    this.previousSpace = true;
  }

  private pressEnter(glyph: string): void {
    if (this.p.numeric) return;
    this.undo = null;
    this.carry = null;
    this.commitOpen();
    this.insert(glyph);
    this.previousSpace = false;
  }

  private pressBackspace(unit: 'character' | 'word'): void {
    this.carry = null;
    if (this.keys !== '') {
      if (unit === 'character') {
        if (this.deleteKey()) {
          this.setComposition(this.preview());
          this.previousSpace = false;
          return;
        }
      } else {
        this.clearInput();
        this.setComposition('');
        this.previousSpace = false;
        return;
      }
    }
    const u = this.undo;
    this.undo = null;
    if (u) {
      const before = this.before();
      if (unit === 'character' && before.slice(-128) === u.tail && before.endsWith(u.inserted)) {
        const start = this.cursor - u.inserted.length;
        this.text = this.text.slice(0, start) + u.literal + this.text.slice(this.cursor);
        this.cursor = start + u.literal.length;
        if (u.learnsKeep) {
          this.learn(4, this.text.slice(0, start), u.literal);
          if (u.receipt !== null) this.result.unlearn.push(u.receipt);
        }
        this.result.undo = { removed: u.inserted, restored: u.literal };
        this.previousSpace = false;
        return;
      }
    }
    this.previousSpace = false;
    if (this.cursor > 0) this.result.hostDelete = true;
  }

  private tapEntry(index: number): void {
    if (!this.suggests()) return;
    const offer = this.offered()[index];
    if (!offer) return;
    // Word emoji never show beside a smiley, so with them on show every emoji entry is one.
    const wordEmoji = offer.kind === 'emoji' && this.emojiShown() !== null;
    this.undo = null;
    this.carry = null;
    if (this.keys === '' && offer.kind === 'literal' && this.dot !== null && this.dot === this.before()) {
      // The dot the dari came from.
      this.deleteBefore();
      this.insert(offer.text);
      this.result.committed = { word: offer.text, by: 'literal', keys: null };
      return;
    }
    if (this.keys !== '') {
      if (wordEmoji) {
        this.pickWordEmoji(offer.text);
        return;
      }
      const entry = this.active()[index];
      if (!entry) return;
      const [text, keeps] = entry;
      const keys = this.keys;
      const learns = !this.isSmiley() && !this.literalInput && /[A-Za-z]/.test(keys);
      const start = this.cursor - this.composed.length;
      const before = this.text.slice(0, start);
      this.setComposition(text);
      this.composed = '';
      if (this.p.smartSpacing) this.insert(' ');
      this.clearInput();
      if (learns) this.learn(keeps ? 3 : 2, before, text);
      this.result.committed = { word: text, by: keeps ? 'tapLiteral' : 'tap', keys };
      return;
    }
    if (wordEmoji) {
      // After a commit the emoji goes in at the cursor; the words stay.
      this.insert(offer.text);
      this.result.committed = { word: offer.text, by: 'emoji', keys: null };
      return;
    }
    const word = cursorWord(this.before(), this.text.slice(this.cursor));
    if (word && offer.kind === 'alternative') {
      this.cursor += word[2].length;
      const start = this.cursor - word[0].length;
      const before = this.text.slice(0, start);
      this.text = before + offer.text + this.text.slice(this.cursor);
      this.cursor = start + offer.text.length;
      this.learn(2, before, offer.text);
      this.result.committed = { word: offer.text, by: 'alternative', keys: null };
      return;
    }
    if (this.p.smartSpacing && this.before() !== '' && !isSpace(lastChar(this.before()))) this.insert(' ');
    const before = this.before();
    this.insert(offer.text);
    if (this.p.smartSpacing) this.insert(' ');
    this.learn(2, before, offer.text);
    this.result.committed = { word: offer.text, by: 'nextWord', keys: null };
  }

  /**
   * An emoji picked for the open word. A match of the word alone takes the word's place, and neither
   * is learned: the word was the emoji's query. A phrase stays as it shows, the open word as its
   * literal (a correction never changes the phrase the emoji was offered for), and the emoji follows it.
   */
  private pickWordEmoji(emoji: string): void {
    const words = this.emojiShown()?.words ?? 1;
    const keys = this.keys;
    const literal = this.preview();
    const before = this.text.slice(0, this.cursor - this.composed.length);
    this.clearInput();
    if (words <= 1) {
      this.setComposition('');
      this.composed = '';
      this.insert(emoji);
    } else {
      this.setComposition(literal);
      this.composed = '';
      this.insert(this.p.smartSpacing ? ' ' + emoji : emoji);
      this.learn(0, before, literal);
    }
    this.result.committed = { word: emoji, by: 'emoji', keys };
  }

  private resetBookkeeping(): void {
    this.clearInput();
    this.carry = null;
    this.undo = null;
    this.composed = '';
    this.oov = false;
    this.previousSpace = false;
  }
}

function emptyResult(): EventResult {
  return { committed: null, undo: null, learn: [], unlearn: [], hostDelete: false };
}
