<script lang="ts">
  /*
    How long the engine took, measured in this browser. Each measurement is a strip of every
    sample on one shared logarithmic axis, its median marked and the selected word's own sample
    ringed; start-up is a small chart of its own. Times are shown to the step the clock really
    moves in.
  */
  import type { PlaygroundContent } from '../copy';
  import { clockStep } from '../lib/clock';
  import { engine } from '../lib/engine';
  import { duration, fill, stepText } from '../lib/format';
  import { timings, type Selection, type Timings } from '../lib/writing';

  let { copy, selection }: { copy: PlaygroundContent; selection: Selection } = $props();
  const t = $derived(copy.inspector);
  const step = $derived($clockStep ?? 0.1);

  /** A sample without its unit, for the numbers beside a strip; the axis carries the unit. */
  function bare(ms: number | null | undefined): string {
    return time(ms).replace(/ ms$/, '');
  }

  function time(ms: number | null | undefined): string {
    if (ms === null || ms === undefined) return t.notMeasured;
    if (ms < step) return fill(t.under, { step: stepText(step) });
    return duration(ms, step);
  }

  function median(list: number[]): number | null {
    if (list.length === 0) return null;
    const sorted = [...list].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  }

  type Label = 'keyToField' | 'keyToCandidates' | 'commitToNextWords' | 'inspectorCall';
  const ROWS: { label: Label; of: keyof Timings; own?: 'fieldMs' | 'candidatesMs' }[] = [
    { label: 'keyToField', of: 'keyToField', own: 'fieldMs' },
    { label: 'keyToCandidates', of: 'keyToCandidates', own: 'candidatesMs' },
    { label: 'commitToNextWords', of: 'commitToNextWords' },
    { label: 'inspectorCall', of: 'inspectorNext' },
  ];

  const word = $derived(selection.kind === 'open' ? selection.open : selection.kind === 'record' ? selection.record : null);

  /** One log axis for every strip: whole decades from the clock's step to past the slowest sample. */
  const axis = $derived.by(() => {
    const all = ROWS.flatMap((r) => $timings[r.of]);
    const lo = 10 ** Math.floor(Math.log10(Math.max(step, 0.01)));
    const hi = 10 ** Math.max(Math.ceil(Math.log10(Math.max(...all, 10))), Math.log10(lo) + 2);
    const ticks: number[] = [];
    for (let v = lo; v <= hi * 1.0001; v *= 10) ticks.push(v);
    return { lo, hi, ticks };
  });

  const x = (ms: number) =>
    ((Math.log10(Math.max(ms, axis.lo)) - Math.log10(axis.lo)) / (Math.log10(axis.hi) - Math.log10(axis.lo))) * 100;
  /** A position on a strip, inset so a mark at either end stays whole. */
  const at = (ms: number) => `calc(7px + (100% - 14px) * ${x(ms) / 100})`;
  const tickText = (v: number) => (v < 1 ? `${v} ms` : v >= 1000 ? `${v / 1000} s` : `${v} ms`);

  const start = $derived.by(() => {
    const rows = [
      { label: t.engineReady, ms: $engine.previewMs },
      ...$engine.tiers.map((tier) => ({ label: tier.id === 1 ? t.lexiconInUse : t.languageModelInUse, ms: tier.readyMs })),
    ];
    const max = Math.max(...rows.map((r) => r.ms ?? 0), 1);
    return { rows, max };
  });

  const ownShown = $derived(word !== null && (word.fieldMs !== null || word.candidatesMs !== null));
</script>

<div class="in-strips">
  {#each ROWS as row (row.of)}
    {@const list = $timings[row.of]}
    {@const m = median(list)}
    {@const own = row.own && word ? word[row.own] : null}
    <section class="in-strip" aria-label={t[row.label]}>
      <header>
        <span class="in-strip__name">{t[row.label]}</span>
        <span class="in-strip__nums">
          <span><small>{t.lastKey}</small>{bare(list.at(-1))}</span>
          <span><small>{t.median}</small><b>{bare(m)}</b></span>
          <span><small>{t.slowest}</small>{bare(list.length ? Math.max(...list) : null)}</span>
        </span>
      </header>
      <div class="in-strip__plot" aria-hidden="true">
        {#each axis.ticks as v (v)}<s style:left={at(v)}></s>{/each}
        {#each list as v, i (i)}<i style:left={at(v)}></i>{/each}
        {#if m !== null}<b style:left={at(m)}></b>{/if}
        {#if own !== null && own !== undefined}<em style:left={at(own)}></em>{/if}
      </div>
    </section>
  {/each}
  <div class="in-axis" aria-hidden="true">
    {#each axis.ticks as v (v)}<span style:left={at(v)}>{tickText(v)}</span>{/each}
  </div>
  {#if ownShown}
    <p class="in-legend" aria-hidden="true">
      <span><i class="dot"></i>{t.sample}</span>
      <span><i class="tick"></i>{t.median}</span>
      <span><i class="ring"></i>{t.thisWordSample}</span>
    </p>
  {/if}
</div>

<p class="in-label in-label--gap">{t.start}</p>
<div class="in-gantt">
  {#each start.rows as r (r.label)}
    <div class="in-gantt__row">
      <span class="in-gantt__name">{r.label}</span>
      <span class="in-gantt__track" aria-hidden="true">
        {#if r.ms !== null}<i style:width={`${(r.ms / start.max) * 100}%`}></i>{/if}
      </span>
      <span class="in-gantt__value">{time(r.ms)}</span>
    </div>
  {/each}
</div>

<p class="in-foot">{fill(t.clock, { step: stepText(step) })}</p>
