import type { StatusName } from '../wasm/obadh.js';

/** The engine refused a call. `name` is the status name, `status` its code (shared with the C ABI). */
export class ObadhError extends Error {
  override readonly name: StatusName;
  readonly status: number;

  constructor(name: StatusName, status: number, message: string) {
    super(message);
    this.name = name;
    this.status = status;
  }
}

/** A model file could not be downloaded. `httpStatus` is `null` when no response arrived. */
export class DownloadError extends Error {
  override readonly name = 'DownloadError';
  readonly file: string;
  readonly httpStatus: number | null;

  constructor(file: string, httpStatus: number | null, message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.file = file;
    this.httpStatus = httpStatus;
  }
}

/** A file's bytes are not the ones the manifest names. The bytes were dropped, never cached. */
export class IntegrityError extends Error {
  override readonly name = 'IntegrityError';
  readonly file: string;
  readonly expected: string;
  readonly actual: string;

  constructor(file: string, expected: string, actual: string) {
    super(
      `${file} does not match the manifest: SHA-256 ${actual}, expected ${expected}. ` +
        'The file was not used; check the host serving it.',
    );
    this.file = file;
    this.expected = expected;
    this.actual = actual;
  }
}

/** The personal store could not be read or written. */
export class StorageError extends Error {
  override readonly name = 'StorageError';

  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
  }
}

/** The engine's worker stopped (it failed to start or crashed); the client cannot answer. */
export class WorkerError extends Error {
  override readonly name = 'WorkerError';

  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
  }
}

/** An `AbortError`, as `fetch` and the DOM raise it. */
export function abortError(message: string): DOMException {
  return new DOMException(message, 'AbortError');
}

/** How an error crosses from the engine to the client. */
export interface WireError {
  kind: 'status' | 'fatal';
  name: string;
  status: number;
  message: string;
}

/** An error the engine threw, as it crosses to the client. */
export function toWire(error: unknown): WireError {
  const e = error as { name?: unknown; status?: unknown; message?: unknown } | null;
  if (e && typeof e.status === 'number' && typeof e.name === 'string') {
    return { kind: 'status', name: e.name, status: e.status, message: String(e.message) };
  }
  // Anything else is a trap in the engine (a Rust panic), after which the instance is not used.
  return {
    kind: 'fatal',
    name: e && typeof e.name === 'string' ? e.name : 'Error',
    status: -1,
    message: e && e.message !== undefined ? String(e.message) : String(error),
  };
}

/** The client's error for a wire error. */
export function fromWire(w: WireError): Error {
  return w.kind === 'status'
    ? new ObadhError(w.name as StatusName, w.status, w.message)
    : new WorkerError(`the engine stopped: ${w.name}: ${w.message}`);
}
