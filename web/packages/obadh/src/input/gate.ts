// The automatic replacement rule (tests/typing-cases/gate.json): whether the generator's top
// correction replaces the literal when the word commits. The engine supplies the provenance; the
// input layer decides.
import type { Correction } from '../../wasm/obadh.js';

/** Sources that repair a slip rather than complete or guess a word. */
const CONFIDENT_SOURCES = new Set([1, 2, 3, 7, 8, 9]);
const TRANSLITERATION = 12;
/** A correction rarer than this is never trusted. */
const FREQUENCY_FLOOR = 40;
/** A literal that is a lexicon word gives way only to a correction this many times more frequent. */
const RARE_LITERAL_RATIO = 50;
/** The transliteration channel replaces outright at this confidence (thousandths). */
const CONFIDENCE_FLOOR = 900;
/** Below it, the channel must still prefer the word for the ratio rule to apply. */
const RATIO_CONFIDENCE_FLOOR = 500;
/** One- and two-letter words are complete as typed. */
const MINIMUM_TYPED_LENGTH = 3;

/** Whether typed keys may be replaced at all: three keys or more, and no capital (a capital is deliberate). */
export function allowsCorrectionOf(keys: string): boolean {
  const typed = Array.from(keys).filter((c) => !/^\s$/u.test(c));
  return typed.length >= MINIMUM_TYPED_LENGTH && !typed.some((c) => c >= 'A' && c <= 'Z');
}

/** Whether `top`, the first correction that differs from the literal, replaces it. */
export function gateReplaces(literalFrequency: bigint, top: Correction, topProtected: boolean): boolean {
  if (topProtected) return false;
  const frequency = Number(top.frequency);
  const literal = Number(literalFrequency);
  if (top.source === TRANSLITERATION) {
    const confidence = top.confidence ?? 0;
    if (confidence >= CONFIDENCE_FLOOR) return true;
    return (
      confidence >= RATIO_CONFIDENCE_FLOOR &&
      literal > 0 &&
      frequency >= FREQUENCY_FLOOR &&
      frequency >= RARE_LITERAL_RATIO * literal
    );
  }
  if (!CONFIDENT_SOURCES.has(top.source)) return false;
  if (top.editCost > (top.source === 7 ? 3 : 1)) return false;
  if ((top.romanRepairCost ?? 0) > 1) return false;
  if (frequency < FREQUENCY_FLOOR) return false;
  return literal === 0 || frequency >= RARE_LITERAL_RATIO * literal;
}
