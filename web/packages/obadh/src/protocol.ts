import type { WireError } from './errors.js';
import type { FileName } from './models/manifest.js';

/** A call to the engine. The engine answers calls in the order they arrive. */
export type Request =
  | {
      op: 'activate';
      generation: number;
      files: Partial<Record<FileName, Uint8Array>>;
      /** The optional files that must load, or the generation is not activated. */
      expect: FileName[];
      /** Keep the files for the next tier's model, which opens them again with its own. */
      keep: boolean;
    }
  /** Drops the files kept for the next tier. */
  | { op: 'drop' }
  | { op: 'rank'; session: number; committed: string; keys: string; gate: number }
  | { op: 'suggest'; session: number; committed: string; limit: number; now: number }
  | { op: 'score'; session: number; committed: string; words: string[] }
  | { op: 'close'; session: number }
  | { op: 'learn'; committed: string; word: string; event: number; now: number }
  | { op: 'unlearn'; receipt: bigint }
  | { op: 'import'; bytes: Uint8Array; marker: bigint; now: number }
  | { op: 'export' }
  | { op: 'clear'; marker: bigint }
  | { op: 'isProtected'; word: string; now: number }
  | { op: 'detailed'; keys: string; limit: number }
  | { op: 'alternatives'; word: string; limit: number }
  | { op: 'frequency'; word: string }
  | { op: 'wordEmoji'; word: string };

/** The first message to a worker: the compiled module, or the verified bytes to compile. */
export interface Init {
  id: 0;
  op: 'init';
  wasm: WebAssembly.Module | ArrayBuffer;
}

export type Envelope = Request & { id: number };

/** An answer, with the model generation the engine answered from (0 before any model). */
export type Reply =
  | { id: number; ok: true; value: unknown; generation: number }
  | { id: number; ok: false; error: WireError; generation: number };
