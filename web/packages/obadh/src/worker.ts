// The engine's dedicated worker. The client posts the compiled module (or the verified bytes) first,
// then `Request`s, which are answered in order.
import { engineVersion, initSync } from '../wasm/obadh.js';
import { Core } from './core.js';
import { toWire } from './errors.js';
import type { Envelope, Init, Reply } from './protocol.js';

interface WorkerScope {
  postMessage(message: Reply, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (e: MessageEvent<Init | Envelope>) => void): void;
}

const scope = globalThis as unknown as WorkerScope;
let core: Core | null = null;
let stopped = false;

scope.addEventListener('message', (e) => {
  const m = e.data;
  if (m.op === 'init') {
    try {
      initSync({ module: m.wasm });
      core = new Core();
      scope.postMessage({ id: 0, ok: true, value: engineVersion(), generation: 0 });
    } catch (error) {
      scope.postMessage({ id: 0, ok: false, error: { ...toWire(error), kind: 'fatal' }, generation: 0 });
    }
    return;
  }
  if (!core || stopped) {
    const error = toWire(new Error('the engine is not running'));
    scope.postMessage({ id: m.id, ok: false, error, generation: 0 });
    return;
  }
  try {
    const { value, transfer } = core.handle(m);
    scope.postMessage({ id: m.id, ok: true, value, generation: core.generation }, transfer ?? []);
  } catch (error) {
    const wire = toWire(error);
    // After a trap the instance's state is unknown: answer nothing more.
    if (wire.kind === 'fatal') stopped = true;
    scope.postMessage({ id: m.id, ok: false, error: wire, generation: core.generation });
  }
});
