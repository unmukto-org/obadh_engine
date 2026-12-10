// The shared typing cases (tests/typing-cases) against the input policy, with the stub engine the
// cases describe: every answer comes from the case itself. The literals and smileys a case gives
// must be the engine's own: each one the composer asks for is checked against the wasm.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, test } from 'vitest';
import { initSync, smiley as probe, transliterateKeys, type Correction } from '../wasm/obadh.js';

initSync({ module: readFileSync(fileURLToPath(new URL('../wasm/obadh_bg.wasm', import.meta.url))) });

/** The engine's smiley answer in the cases' terms (a smiley is a prefix of itself). */
function engineSmiley(keys: string): { emoji: string | null; prefix: boolean } | null {
  const s = probe(keys, 1);
  return s.emoji !== null || s.longer ? { emoji: s.emoji, prefix: true } : null;
}
import { Composer, type ComposerEngine, type EventResult, type FieldKind, type FieldOptions } from '../src/input/composer.js';

interface CaseCorrection extends Omit<Correction, 'frequency'> {
  frequency: string;
}

interface Case {
  id: string;
  appliesTo: string[];
  field: FieldKind;
  fieldOptions: FieldOptions;
  settings: { slots: number; autoReplace: boolean };
  start: { text: string; cursor: number };
  engine: {
    literals: Record<string, string>;
    answers: Record<string, { literalFrequency: string; gate: CaseCorrection[]; display?: string[] }>;
    alternatives: Record<string, string[]>;
    nextWords: Record<string, string[]>;
    smileys: Record<string, { emoji: string | null; prefix: boolean }>;
    protected: string[];
    wordEmoji?: Record<string, { words: number; emoji: string[] }>;
  };
  steps: { event: Event; expect: Expect }[];
}

type Event =
  | { type: 'insert'; text: string; answer?: 'pending' }
  | { type: 'space'; quick?: boolean }
  | { type: 'enter' }
  | { type: 'tab' }
  | { type: 'deleteBackward'; unit?: 'word' }
  | { type: 'tap'; index: number }
  | { type: 'moveCursor'; cursor: number }
  | { type: 'externalEdit'; text: string; cursor: number };

interface Expect {
  text: string;
  cursor: number;
  open: unknown;
  offered: string[];
  quoted: string | null;
  committed: unknown;
  undo: unknown;
  learn: unknown[];
  unlearn: string[];
}

const casesPath = fileURLToPath(new URL('../../../../tests/typing-cases/cases.json', import.meta.url));
const cases = JSON.parse(readFileSync(casesPath, 'utf8')) as Case[];

/** One case, step by step, returning what the input layer did in the cases' own terms. */
function play(c: Case): Expect[] {
  const learned = new Set<string>();
  const isProtected = (word: string) => c.engine.protected.includes(word) || learned.has(word);
  const engine: ComposerEngine = {
    literal: (keys) => {
      const literal = c.engine.literals[keys];
      if (literal === undefined) throw new Error(`no literal for ${keys}`);
      expect(literal, `literal for ${keys}`).toBe(transliterateKeys(keys));
      return literal;
    },
    smiley: (keys) => {
      const fixture = c.engine.smileys[keys] ?? null;
      expect(fixture, `smiley for ${keys}`).toEqual(engineSmiley(keys));
      return fixture;
    },
  };
  const composer = new Composer(engine, c.field, c.fieldOptions, c.settings, c.start);
  const out: Expect[] = [];
  for (const { event } of c.steps) {
    let pending = false;
    const results: EventResult[] = [];
    switch (event.type) {
      case 'insert':
        for (const key of Array.from(event.text)) results.push(composer.press(key));
        pending = event.answer === 'pending';
        break;
      case 'space':
        results.push(composer.space(event.quick ?? false));
        break;
      case 'enter':
        results.push(composer.enter('\n'));
        break;
      case 'tab':
        results.push(composer.enter('\t'));
        break;
      case 'deleteBackward': {
        const result = composer.deleteBackward(event.unit ?? 'character');
        results.push(result);
        if (result.hostDelete) {
          // The host removes one character before the cursor.
          const before = Array.from(composer.text.slice(0, composer.cursor));
          const removed = before.pop() ?? '';
          composer.sync(before.join('') + composer.text.slice(composer.cursor), composer.cursor - removed.length);
        }
        break;
      }
      case 'tap':
        results.push(composer.tap(event.index));
        break;
      case 'moveCursor':
        composer.sync(composer.text, event.cursor);
        break;
      case 'externalEdit':
        composer.sync(event.text, event.cursor);
        break;
    }
    // Every learn call of this event, with its receipt; a keep or an undo protects the word.
    const learn = results.flatMap((r) => r.learn);
    for (const call of learn) if (call.event === 3 || call.event === 4) learned.add(call.word);
    // The answers the bar asks for arrive, unless the event says they do not.
    const wants = composer.wants();
    if (wants.answer && !pending) {
      const fixture = c.engine.answers[wants.answer.keys];
      if (fixture === undefined) throw new Error(`no answer for ${wants.answer.keys}`);
      const gate = fixture.gate.map((r) => ({ ...r, frequency: BigInt(r.frequency) }));
      const literal = composer.open!.literal;
      const top = gate.find((r) => r.text !== literal);
      composer.answer(wants.answer.keys, {
        literalFrequency: BigInt(fixture.literalFrequency),
        gate,
        ...(fixture.display ? { display: fixture.display } : {}),
        literalProtected: isProtected(literal),
        topProtected: top !== undefined && isProtected(top.text),
      });
    }
    if (wants.alternatives !== null) composer.alternatives(wants.alternatives, c.engine.alternatives[wants.alternatives] ?? []);
    if (wants.nextWords !== null) composer.nextWords(wants.nextWords, c.engine.nextWords[wants.nextWords] ?? []);
    if (wants.emoji !== null && !pending) {
      composer.wordEmoji(wants.emoji, c.engine.wordEmoji?.[wants.emoji] ?? { words: 0, emoji: [] });
    }
    const committed = results.map((r) => r.committed).filter((x) => x !== null);
    const undo = results.map((r) => r.undo).filter((x) => x !== null);
    out.push({
      text: composer.text,
      cursor: composer.cursor,
      open: composer.open,
      offered: composer.offered().map((o) => o.text),
      quoted: composer.quoted(),
      committed: committed.map(({ word, by }) => ({ word, by })).at(-1) ?? null,
      undo: undo.at(-1) ?? null,
      learn,
      unlearn: results.flatMap((r) => r.unlearn),
    });
  }
  return out;
}

describe('typing cases', () => {
  const web = cases.filter((c) => c.appliesTo.includes('web'));
  test('the file holds the cases', () => {
    expect(web.length).toBeGreaterThan(100);
  });
  for (const c of web) {
    test(c.id, () => {
      const got = play(c);
      c.steps.forEach((step, i) => {
        expect({ step: i, event: step.event, ...got[i] }).toEqual({ step: i, event: step.event, ...step.expect });
      });
    });
  }
});
