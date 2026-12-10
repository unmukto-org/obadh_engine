<script lang="ts">
  /*
    What obadh-lm expected at the word's place: each next word's probability as a bar, words the
    learned store raised marked with a ring, the word actually written there picked out, and the
    model's probability for that word under the chart when it is not in the list.
  */
  import type { PlaygroundContent } from '../copy';
  import { fill, percent, score } from '../lib/format';
  import type { Inspection, Selection } from '../lib/writing';

  let {
    copy,
    selection,
    word,
    inspection,
    tier,
  }: {
    copy: PlaygroundContent;
    selection: Selection;
    word: string | null;
    inspection: Inspection | null;
    tier: number;
  } = $props();

  const t = $derived(copy.inspector);
  const current = $derived(inspection && inspection.context === selection.context ? inspection : null);
  const own = $derived(current && word !== null && current.word === word ? current.score : null);
  const list = $derived(current && Array.isArray(current.next) ? current.next : []);
  const top = $derived(Math.max(...list.map((n) => Math.exp(n.score)), 1e-9));
  const learned = $derived(list.some((n) => n.personalEvidence));
  const ownListed = $derived(word !== null && list.some((n) => n.text === word));
</script>

{#if selection.kind !== 'untracked'}
  <p class="in-label">{selection.kind === 'none' ? t.nextCaret : t.nextHere}</p>
  {#if tier < 2 || current?.next === 'needsModel'}
    <p class="in-quiet">{t.nextNeedsModel}</p>
  {:else if !current || current.next === null}
    <p class="in-quiet">{t.waiting}</p>
  {:else if current.next === 'error'}
    <p class="in-quiet">{fill(t.refused, { name: 'suggest' })}</p>
  {:else if list.length === 0}
    <p class="in-quiet">{t.nextNone}</p>
  {:else}
    <ol class="in-bars">
      {#each list as next, i (i)}
        {@const p = Math.exp(next.score)}
        <li class="in-bars__row" class:hit={next.text === word} title={`ln ${score(next.score)}`}>
          <span class="in-bars__mark" class:learned={next.personalEvidence} aria-hidden="true"></span>
          <span class="in-bars__text" lang="bn">{next.text}</span>
          <span class="in-bars__track" aria-hidden="true"><i style:width={`${(p / top) * 100}%`}></i></span>
          <span class="in-bars__value">{percent(p)}</span>
          {#if next.personalEvidence}<span class="in-sr">{t.learned}</span>{/if}
          {#if next.text === word}<span class="in-sr">{t.taken}</span>{/if}
        </li>
      {/each}
    </ol>
    {#if learned}
      <p class="in-legend" aria-hidden="true">
        <span><i class="ring"></i>{t.learned}</span>
      </p>
    {/if}
  {/if}

  {#if own && word && !ownListed}
    <div class="in-own">
      <span class="in-own__label">{t.thisWordHere}</span>
      <span class="in-own__word" lang="bn">{word}</span>
      <span class="in-own__value">{own.known ? percent(Math.exp(own.logProbability)) : t.notInVocabulary}</span>
      {#if own.suppressed}<span class="in-own__flag">{t.suppressed}</span>{/if}
    </div>
  {:else if own?.suppressed}
    <p class="in-quiet">{t.suppressed}</p>
  {/if}
{/if}
