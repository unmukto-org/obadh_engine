// The engine side of the client: it owns the wasm objects and answers `Request`s in order. It runs
// in the worker, or on the main thread when the client is started without one.
import {
  Model,
  Personal,
  Session,
  statusNames,
  transliterateKeys,
  type ModelFiles,
  type Parts,
  type Ranking,
} from '../wasm/obadh.js';
import { PART_OF, type FileName } from './models/manifest.js';
import type { Request } from './protocol.js';

/** What `activate` reports. */
export interface Activation {
  activated: boolean;
  parts: Parts;
  /** The set's fingerprint when activated. */
  fingerprint: bigint | null;
}

export interface Answer {
  value: unknown;
  transfer?: Transferable[];
}

export class Core {
  generation = 0;
  private model: Model | null = null;
  private held: Partial<Record<FileName, Uint8Array>> = {};
  private readonly personal = new Personal();
  private readonly sessions = new Map<number, { session: Session; generation: number }>();

  handle(r: Request): Answer {
    switch (r.op) {
      case 'activate':
        return { value: this.activate(r.generation, r.files, r.expect, r.keep) };
      case 'drop':
        this.held = {};
        return { value: undefined };
      case 'rank': {
        const s = this.session(r.session);
        if (!s) return { value: literalOnly(r.keys, r.gate) };
        return { value: s.rank(r.committed, r.keys, r.gate > 0 ? 1 : 0, Math.max(r.gate, 1)) };
      }
      case 'suggest': {
        const s = this.session(r.session);
        return { value: s ? s.suggest(r.committed, '', r.limit, r.now) : [] };
      }
      case 'score': {
        const s = this.session(r.session);
        if (!s) throw noModel();
        return { value: s.score(r.committed, r.words) };
      }
      case 'close':
        this.sessions.get(r.session)?.session.free();
        this.sessions.delete(r.session);
        return { value: undefined };
      case 'learn':
        return {
          value: this.model
            ? this.personal.learn(this.model, r.committed, r.word, r.event, r.now)
            : this.personal.learnWithoutModel(r.committed, r.word, r.event, r.now),
        };
      case 'unlearn':
        return { value: this.personal.unlearn(r.receipt) };
      case 'import':
        this.personal.import(r.bytes, r.marker, r.now);
        return { value: undefined };
      case 'export': {
        const bytes = this.personal.export();
        return { value: bytes, transfer: [bytes.buffer] };
      }
      case 'clear':
        this.personal.clear(r.marker);
        return { value: undefined };
      case 'isProtected':
        return { value: this.personal.isProtected(r.word, r.now) };
      case 'detailed':
        return { value: this.model ? this.model.detailed(r.keys, r.limit) : [] };
      case 'alternatives':
        return { value: this.model ? this.model.alternatives(r.word, r.limit) : [] };
      case 'frequency':
        return { value: this.model ? this.model.frequency(r.word) : 0n };
      case 'wordEmoji':
        return { value: this.model ? this.model.wordEmoji(r.text) : { words: 0, emoji: [] } };
    }
  }

  /**
   * Opens the generation's files (with any kept from the tier before) as a new model, and makes it
   * the current one only when every expected part loaded. Sessions reopen on it at their next call.
   */
  private activate(
    generation: number,
    files: Partial<Record<FileName, Uint8Array>>,
    expect: FileName[],
    keep: boolean,
  ): Activation {
    const all = { ...this.held, ...files };
    this.held = keep ? all : {};
    const model = Model.open(all as ModelFiles);
    const parts = model.parts();
    const ok = expect.every((name) => name === 'bn.fst' || parts[PART_OF[name] as keyof Parts] === 'Ok');
    if (!ok) {
      model.free();
      return { activated: false, parts, fingerprint: null };
    }
    this.model?.free();
    this.model = model;
    this.generation = generation;
    for (const { session } of this.sessions.values()) session.free();
    this.sessions.clear();
    return { activated: true, parts, fingerprint: model.fingerprint() };
  }

  private session(id: number): Session | null {
    if (!this.model) return null;
    let entry = this.sessions.get(id);
    if (!entry || entry.generation !== this.generation) {
      entry?.session.free();
      entry = { session: Session.withPersonal(this.model, this.personal), generation: this.generation };
      this.sessions.set(id, entry);
    }
    return entry.session;
  }
}

/** The answer before any model: the literal alone, as `rank` reports it without a model. */
function literalOnly(keys: string, gate: number): Ranking {
  return {
    items: [{ text: transliterateKeys(keys), literal: true, proposed: false, generator: null, probability: null }],
    none: null,
    probabilities: false,
    rankerBoundElsewhere: false,
    noRanker: true,
    noModel: true,
    gate: gate > 0 ? [] : null,
  };
}

function noModel(): Error {
  return Object.assign(new Error('no model is open yet'), {
    name: 'NoModel',
    status: statusNames().indexOf('NoModel'),
  });
}
