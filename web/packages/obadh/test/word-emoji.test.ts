// Word emoji in the input policy, where the shared typing cases cannot reach: answers that arrive
// late or from a model that changed, and the settings and fields that turn the offers off.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, test } from 'vitest';
import { initSync, transliterateKeys } from '../wasm/obadh.js';
import { Composer, type ComposerEngine, type ComposerSettings, type FieldKind } from '../src/input/composer.js';

initSync({ module: readFileSync(fileURLToPath(new URL('../wasm/obadh_bg.wasm', import.meta.url))) });

const engine: ComposerEngine = { literal: transliterateKeys, smiley: () => null };
const RAG = { words: 1, emoji: ['😠', '😡', '💢'] };

function composer(kind: FieldKind = 'text', settings: Partial<ComposerSettings> = {}) {
  return new Composer(engine, kind, { autocorrection: false }, { slots: 3, autoReplace: false, ...settings });
}

function type(c: Composer, keys: string) {
  for (const k of Array.from(keys)) c.press(k);
}

describe('word emoji', () => {
  test('an answer for an earlier text never shows', () => {
    const c = composer();
    type(c, 'ra');
    expect(c.wants().emoji).toBe('রা');
    c.press('g');
    // The answer asked for রা arrives after the next key.
    c.wordEmoji('রা', RAG);
    expect(c.offered().map((o) => o.text)).toEqual(['রাগ']);
    expect(c.wants().emoji).toBe('রাগ');
    c.wordEmoji('রাগ', RAG);
    expect(c.offered().map((o) => o.text)).toEqual(['রাগ', '😠', '😡', '💢']);
  });

  test('an answer for a committed word never shows once the next word starts', () => {
    const c = composer();
    type(c, 'rag');
    c.space();
    type(c, 'a');
    c.wordEmoji('রাগ', RAG);
    expect(c.offered().map((o) => o.kind)).not.toContain('emoji');
  });

  test('a model change asks again', () => {
    const c = composer();
    type(c, 'rag');
    // Before the word emoji file loads, the answer is empty.
    c.wordEmoji('রাগ', { words: 0, emoji: [] });
    expect(c.wants().emoji).toBeNull();
    c.modelChanged();
    expect(c.wants().emoji).toBe('রাগ');
  });

  test("a model change ends a committed word's offer", () => {
    const c = composer();
    type(c, 'rag');
    c.wordEmoji('রাগ', RAG);
    c.space();
    expect(c.offered().map((o) => o.kind)).toContain('emoji');
    c.modelChanged();
    expect(c.wants().emoji).toBeNull();
    expect(c.offered()).toEqual([]);
  });

  test('a commit by a mark, Return or a double-space dari keeps the offer, as on iOS', () => {
    for (const end of [(c: Composer) => c.press('!'), (c: Composer) => c.enter('\n'), (c: Composer) => (c.space(), c.space(true))]) {
      const c = composer('text', {});
      type(c, 'rag');
      c.wordEmoji('রাগ', RAG);
      end(c);
      expect(c.offered().map((o) => o.text)).toEqual(['😠', '😡', '💢']);
    }
  });

  test("an emoji's variation selector or keycap mark is not part of the word after it", () => {
    for (const start of ['❤️', '1️⃣']) {
      const c = new Composer(engine, 'text', { autocorrection: false }, { slots: 3, autoReplace: false }, {
        text: start,
        cursor: start.length,
      });
      type(c, 'rag');
      expect(c.wants().emoji).toBe(`${start}রাগ`);
    }
  });

  test('an alphabetic symbol right after the caret joins the word, as in the engine', () => {
    const c = new Composer(engine, 'text', { autocorrection: false }, { slots: 3, autoReplace: false }, {
      text: 'Ⓐ',
      cursor: 0,
    });
    type(c, 'rag');
    expect(c.wants().emoji).toBeNull();
  });

  test('a tap on an offered emoji ends the offer', () => {
    const c = composer();
    type(c, 'rag');
    c.wordEmoji('রাগ', RAG);
    c.space();
    expect(c.offered().map((o) => o.text)).toEqual(['😠', '😡', '💢']);
    const result = c.tap(0);
    expect(result.committed).toEqual({ word: '😠', by: 'emoji', keys: null });
    expect(result.learn).toEqual([]);
    expect(c.text).toBe('রাগ 😠');
    expect(c.offered()).toEqual([]);
    expect(c.wants().emoji).toBeNull();
  });

  test('a backspace ends the offer', () => {
    const c = composer();
    type(c, 'rag');
    c.wordEmoji('রাগ', RAG);
    c.space();
    expect(c.deleteBackward().hostDelete).toBe(true);
    expect(c.offered()).toEqual([]);
  });

  test('two text entries stay beside the emoji', () => {
    const c = composer('text', { slots: 1 });
    type(c, 'rag');
    c.wordEmoji('রাগ', RAG);
    expect(c.offered().map((o) => o.kind)).toEqual(['literal', 'emoji', 'emoji', 'emoji']);
  });

  test('the setting and name fields turn the offers off', () => {
    for (const c of [composer('text', { wordEmoji: false }), composer('personName')]) {
      type(c, 'rag');
      expect(c.wants().emoji).toBeNull();
      c.wordEmoji('রাগ', RAG);
      expect(c.offered().map((o) => o.kind)).not.toContain('emoji');
    }
  });

  test('a phrase pick keeps the words without a space when smart spacing is off', () => {
    const c = new Composer(engine, 'text', { autocorrection: false, smartSpacing: false }, { slots: 3, autoReplace: false }, {
      text: 'শুভ ',
      cursor: 4,
    });
    type(c, 'kamona');
    c.wordEmoji('শুভ কামনা', { words: 2, emoji: ['🍀'] });
    c.tap(1);
    expect(c.text).toBe('শুভ কামনা🍀');
  });
});
