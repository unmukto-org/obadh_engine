<script lang="ts">
  /*
    How the ranker reordered the generator: the generator's order on the left, the ranked order
    on the right with each word's probability, a line for each word between its two places. The
    generator's list is cut where automatic replacement stops reading. Pointing at a word (or
    focusing it) draws its line and shows its facts under the chart.
  */
  import type { RankAnswer } from 'obadh-engine';
  import type { PlaygroundContent } from '../copy';
  import { confidence, count, fill, percent } from '../lib/format';

  let {
    copy,
    ranking,
    literal,
    literalFrequency,
    tier,
    waiting,
    empty,
  }: {
    copy: PlaygroundContent;
    ranking: RankAnswer | null;
    literal: string | null;
    literalFrequency: bigint | null;
    tier: number;
    waiting: boolean;
    empty: boolean;
  } = $props();

  const t = $derived(copy.inspector);
  const ROW = 32;
  const GAP = 14;
  const MID = 44;

  interface Facts {
    source: number;
    editCost: number;
    romanRepairCost: number | null;
    frequency: bigint;
    confidence: number | null;
  }
  interface Left {
    text: string;
    place: number | null;
    tag: string | null;
    facts: Facts | null;
    y: number;
  }
  interface Right {
    text: string;
    p: number | null;
    y: number;
    literal: boolean;
  }

  /** The generator's order (the gate's list, then what else it offered), then what it did not offer. */
  const left = $derived.by((): Left[] => {
    if (!ranking) return [];
    const byIndex = new Map<number, Left>();
    (ranking.gate ?? []).forEach((c, index) => byIndex.set(index, { text: c.text, place: index + 1, tag: null, facts: c, y: 0 }));
    for (const item of ranking.items) {
      const g = item.generator;
      if (g && !byIndex.has(g.index)) byIndex.set(g.index, { text: item.text, place: g.index + 1, tag: null, facts: g, y: 0 });
    }
    const offered = [...byIndex.entries()].sort((a, b) => a[0] - b[0]).map(([, l]) => l);
    const extra = ranking.items
      .filter((i) => !i.generator && !offered.some((o) => o.text === i.text))
      .map((i) => ({ text: i.text, place: null, tag: i.literal ? t.asTyped : t.proposed, facts: null, y: 0 }));
    offered.forEach((l, i) => (l.y = i * ROW));
    extra.forEach((l, i) => (l.y = (offered.length + i) * ROW + (offered.length ? GAP : 0)));
    return [...offered, ...extra];
  });

  const right = $derived.by((): Right[] =>
    ranking?.probabilities ? ranking.items.map((i, n) => ({ text: i.text, p: i.probability, y: n * ROW, literal: i.literal })) : [],
  );

  const read = $derived(Math.min(ranking?.gate?.length ?? 0, left.filter((l) => l.place !== null).length));
  const noneY = $derived(right.length * ROW + GAP);
  const height = $derived(
    Math.max(left.length ? left[left.length - 1].y + ROW : 0, right.length ? noneY + (ranking?.none !== null ? ROW : 0) : 0),
  );

  let pointed = $state<string | null>(null);
  const known = (text: string | null) => text !== null && (left.some((l) => l.text === text) || right.some((r) => r.text === text));
  const focus = $derived(known(pointed) ? pointed : (right[0]?.text ?? left[0]?.text ?? null));

  const links = $derived(
    left.flatMap((l) => {
      const r = right.find((x) => x.text === l.text);
      return [{ text: l.text, y1: l.y + ROW / 2, y2: r ? r.y + ROW / 2 : null }];
    }),
  );

  function path(y1: number, y2: number) {
    return `M0 ${y1} C${MID / 2} ${y1} ${MID / 2} ${y2} ${MID} ${y2}`;
  }

  function reason(r: RankAnswer): string {
    if (r.noModel) return t.noModel;
    if (r.rankerBoundElsewhere) return t.rankerBoundElsewhere;
    return t.noRanker;
  }

  const detail = $derived.by(() => {
    if (!focus) return null;
    const l = left.find((x) => x.text === focus);
    const r = right.find((x) => x.text === focus);
    const rows: [string, string][] = [];
    if (r?.p !== null && r?.p !== undefined) rows.push([t.probability, percent(r.p)]);
    rows.push([t.place, l?.place ? String(l.place) : t.notOffered]);
    if (l?.facts) {
      rows.push([t.source, t.sources[l.facts.source] ?? fill(t.unknownSource, { code: l.facts.source })]);
      rows.push([t.edit, String(l.facts.editCost)]);
      if (l.facts.romanRepairCost !== null) rows.push([t.keyRepair, String(l.facts.romanRepairCost)]);
      rows.push([t.frequency, count(l.facts.frequency)]);
      if (l.facts.confidence !== null) rows.push([t.confidence, confidence(l.facts.confidence)]);
    } else if (focus === literal && literalFrequency !== null) {
      rows.push([t.frequency, literalFrequency > 0n ? count(literalFrequency) : t.literalNotInLexicon]);
    }
    const tag = focus === literal ? t.asTyped : l?.tag;
    return { text: focus, rows, tag };
  });

  const point = (text: string | null) => () => (pointed = text);
</script>

{#if tier === 0}
  <p class="in-quiet">{t.needsLexicon}</p>
{:else if !ranking}
  {#if !empty}<p class="in-quiet">{waiting ? t.waiting : t.rawNone}</p>{/if}
{:else}
  {#if !ranking.probabilities}<p class="in-quiet">{reason(ranking)}</p>{/if}
  {#if left.length === 0}
    <p class="in-quiet">{t.noCorrections}</p>
  {:else}
    <div class="in-bump" class:solo={right.length === 0} style:--row={`${ROW}px`} style:--mid={`${MID}px`}>
      <p class="in-bump__head" id="pg-generator">{t.generator}</p>
      {#if right.length}<p class="in-bump__head in-bump__head--right" id="pg-learned">{t.ranked}</p>{/if}

      <ol class="in-bump__col" aria-labelledby="pg-generator" style:height={`${height}px`}>
        {#each left as l (l.text)}
          <li style:top={`${l.y}px`}>
            <button
              type="button"
              class="in-bump__item"
              class:on={focus === l.text}
              onpointerenter={point(l.text)}
              onfocus={point(l.text)}
            >
              <span class="in-bump__place">{l.place ?? ''}</span>
              <span class="in-bump__text" lang="bn">{l.text}</span>
              {#if l.tag}<span class="in-tag">{l.tag}</span>{/if}
            </button>
          </li>
        {/each}
        {#if read > 0}
          <li class="in-bump__cut" style:top={`${read * ROW}px`} aria-hidden="true"><span>{t.gateCut}</span></li>
        {/if}
      </ol>

      {#if right.length}
        <svg class="in-bump__links" width={MID} height={height} viewBox={`0 0 ${MID} ${height}`} aria-hidden="true">
          {#each links as k (k.text)}
            {#if k.y2 === null}
              <path class="stub" class:on={focus === k.text} d={`M0 ${k.y1} H${MID / 3}`} />
            {:else}
              <path class:on={focus === k.text} class:dim={known(pointed) && focus !== k.text} d={path(k.y1, k.y2)} />
            {/if}
          {/each}
        </svg>

        <ol class="in-bump__col in-bump__col--right" aria-labelledby="pg-learned" style:height={`${height}px`}>
          {#each right as r (r.text)}
            <li style:top={`${r.y}px`}>
              <button
                type="button"
                class="in-bump__item"
                class:on={focus === r.text}
                onpointerenter={point(r.text)}
                onfocus={point(r.text)}
              >
                <span class="in-bump__text" lang="bn">{r.text}</span>
                <span class="in-bump__bar" aria-hidden="true"><i style:width={`${(r.p ?? 0) * 100}%`}></i></span>
                <span class="in-bump__value">{r.p === null ? '' : percent(r.p)}</span>
              </button>
            </li>
          {/each}
          {#if ranking.none !== null}
            <li style:top={`${noneY}px`}>
              <div class="in-bump__item in-bump__item--none">
                <span class="in-bump__text">{t.noneOfThese}</span>
                <span class="in-bump__bar" aria-hidden="true"><i style:width={`${ranking.none * 100}%`}></i></span>
                <span class="in-bump__value">{percent(ranking.none)}</span>
              </div>
            </li>
          {/if}
        </ol>
      {/if}
    </div>

    {#if detail}
      <div class="in-detail" aria-live="polite">
        <p class="in-detail__word"><span lang="bn">{detail.text}</span>{#if detail.tag}<span class="in-tag">{detail.tag}</span>{/if}</p>
        <dl class="in-facts">
          {#each detail.rows as [k, v] (k)}
            <div><dt>{k}</dt><dd>{v}</dd></div>
          {/each}
        </dl>
      </div>
    {/if}
  {/if}
{/if}
