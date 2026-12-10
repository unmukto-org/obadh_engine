/**
 * The resolution of `performance.now()` in this browser. Browsers coarsen it (to 0.1 ms or
 * 1 ms, more finely on a cross-origin isolated page), so timings are shown to the step the clock
 * really takes, measured here rather than assumed.
 */
import { readable } from 'svelte/store';

function measure(): number {
  let step = Infinity;
  for (let sample = 0; sample < 12; sample++) {
    const from = performance.now();
    let to = performance.now();
    // Spins until the clock ticks: one step at most, a millisecond on the coarsest browsers.
    while (to === from) to = performance.now();
    step = Math.min(step, to - from);
  }
  // Snap to one significant figure, so jitter of a few microseconds does not read as precision.
  const magnitude = 10 ** Math.floor(Math.log10(step));
  return Math.round(step / magnitude) * magnitude;
}

/** The measured step in milliseconds, or `null` until it has been measured. */
export const clockStep = readable<number | null>(null, (set) => {
  const id = setTimeout(() => set(measure()), 0);
  return () => clearTimeout(id);
});
