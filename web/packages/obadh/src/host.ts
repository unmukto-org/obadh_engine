// Where the engine runs: a dedicated worker, or this thread. Both answer `Request`s in order.
import { Core } from './core.js';
import { abortError, fromWire, toWire, WorkerError } from './errors.js';
import type { Envelope, Init, Reply, Request } from './protocol.js';

export interface Answered {
  value: unknown;
  generation: number;
}

export interface Host {
  call(request: Request, transfer?: Transferable[]): Promise<Answered>;
  /** Settles every outstanding call with `reason` and stops the engine. */
  dispose(reason: Error): void;
  /** Called once if the engine stops on its own. */
  onFailure: ((error: Error) => void) | null;
}

/** The engine on this thread. Calls still answer asynchronously and in order. */
export class LocalHost implements Host {
  onFailure: ((error: Error) => void) | null = null;
  private core: Core | null = new Core();
  private stopped: Error | null = null;
  private queue: Promise<unknown> = Promise.resolve();

  call(request: Request): Promise<Answered> {
    const run = this.queue.then(() => {
      if (this.stopped || !this.core) throw this.stopped ?? new WorkerError('the engine stopped');
      try {
        const { value } = this.core.handle(request);
        return { value, generation: this.core.generation };
      } catch (e) {
        const wire = toWire(e);
        const error = fromWire(wire);
        if (wire.kind === 'fatal') this.fail(error);
        throw error;
      }
    });
    this.queue = run.catch(() => undefined);
    return run;
  }

  dispose(reason: Error): void {
    this.stopped = reason;
    this.core = null;
  }

  private fail(error: Error): void {
    if (this.stopped) return;
    this.dispose(error);
    this.onFailure?.(error);
  }
}

/** The engine in a dedicated module worker. */
export class WorkerHost implements Host {
  onFailure: ((error: Error) => void) | null = null;
  private readonly pending = new Map<number, { resolve: (a: Answered) => void; reject: (e: Error) => void }>();
  private next = 1;
  private stopped: Error | null = null;

  constructor(private readonly worker: Worker) {
    worker.addEventListener('message', (e: MessageEvent<Reply>) => this.receive(e.data));
    worker.addEventListener('error', (e: ErrorEvent) => {
      e.preventDefault();
      this.fail(new WorkerError(`the engine's worker failed: ${e.message || 'it did not load'}`));
    });
    worker.addEventListener('messageerror', () => this.fail(new WorkerError("a message from the engine's worker could not be read")));
  }

  /** Starts the engine in the worker; resolves with the engine version it reports. */
  init(wasm: WebAssembly.Module | ArrayBuffer): Promise<string> {
    return new Promise((resolve, reject) => {
      if (this.stopped) return reject(this.stopped);
      this.pending.set(0, { resolve: (a) => resolve(a.value as string), reject });
      const message: Init = { id: 0, op: 'init', wasm };
      try {
        this.worker.postMessage(message);
      } catch (e) {
        this.pending.delete(0);
        reject(e);
      }
    });
  }

  call(request: Request, transfer: Transferable[] = []): Promise<Answered> {
    return new Promise((resolve, reject) => {
      if (this.stopped) return reject(this.stopped);
      const id = this.next++;
      this.pending.set(id, { resolve, reject });
      const envelope: Envelope = { ...request, id };
      try {
        this.worker.postMessage(envelope, transfer);
      } catch (e) {
        this.pending.delete(id);
        reject(e);
      }
    });
  }

  dispose(reason: Error): void {
    if (this.stopped) return;
    this.stopped = reason;
    this.worker.terminate();
    for (const p of this.pending.values()) p.reject(reason);
    this.pending.clear();
  }

  private receive(reply: Reply): void {
    const p = this.pending.get(reply.id);
    if (!p) return;
    this.pending.delete(reply.id);
    if (reply.ok) {
      p.resolve({ value: reply.value, generation: reply.generation });
      return;
    }
    const error = fromWire(reply.error);
    p.reject(error);
    if (reply.error.kind === 'fatal') this.fail(error);
  }

  private fail(error: Error): void {
    if (this.stopped) return;
    this.dispose(error);
    this.onFailure?.(error);
  }
}

export function disposedError(): DOMException {
  return abortError('the Obadh client was disposed');
}
