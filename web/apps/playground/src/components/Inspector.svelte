<script lang="ts">
  /*
    The inspector: the word under the caret, with its keys, and four views of what the engine
    answered for it. The learned words' controls close the panel at the bottom.
  */
  import type { PlaygroundContent } from '../copy';
  import { client, engine } from '../lib/engine';
  import { fill } from '../lib/format';
  import { TABS, view, type Tab } from '../lib/view';
  import { inspection, literalOf, refused, selection } from '../lib/writing';
  import Candidates from './Candidates.svelte';
  import NextWords from './NextWords.svelte';
  import Timings from './Timings.svelte';
  import Raw from './Raw.svelte';
  import Store from './Store.svelte';
  import Icon from './Icon.svelte';
  import '../styles/inspector.css';

  let { copy, onclose }: { copy: PlaygroundContent; onclose: () => void } = $props();
  const t = $derived(copy.inspector);

  const ranking = $derived(
    $selection.kind === 'open' ? $selection.open.ranking : $selection.kind === 'record' ? $selection.record.ranking : null,
  );
  const word = $derived(
    $selection.kind === 'open' ? $selection.open.literal : $selection.kind === 'record' ? $selection.record.word : null,
  );
  const keys = $derived(
    $selection.kind === 'open' ? $selection.open.keys : $selection.kind === 'record' ? $selection.record.keys : null,
  );
  const how = $derived(
    $selection.kind === 'open' ? t.typing : $selection.kind === 'record' ? t.committedBy[$selection.record.by] : '',
  );
  const literal = $derived(literalOf($selection, $client));

  const tabs: HTMLButtonElement[] = [];

  function choose(tab: Tab, focus = false) {
    view.showTab(tab);
    if (focus) tabs[TABS.indexOf(tab)]?.focus();
  }

  // The tablist pattern: arrows move between tabs, Home and End go to the ends.
  function keydown(event: KeyboardEvent, index: number) {
    const last = TABS.length - 1;
    const to =
      event.key === 'ArrowRight' ? (index === last ? 0 : index + 1)
      : event.key === 'ArrowLeft' ? (index === 0 ? last : index - 1)
      : event.key === 'Home' ? 0
      : event.key === 'End' ? last
      : -1;
    if (to < 0) return;
    event.preventDefault();
    choose(TABS[to], true);
  }
</script>

<section class="inspector in" aria-label={t.label}>
  <header class="in-head">
    <div class="in-tabs" role="tablist" aria-label={t.label}>
      {#each TABS as tab, index (tab)}
        <button
          bind:this={tabs[index]}
          id={`pg-tab-${tab}`}
          type="button"
          role="tab"
          aria-selected={$view.tab === tab}
          aria-controls="pg-panel"
          tabindex={$view.tab === tab ? 0 : -1}
          onclick={() => choose(tab)}
          onkeydown={(e) => keydown(e, index)}
        >
          {t.tabs[tab]}
        </button>
      {/each}
    </div>
    <button class="in-close" type="button" title={t.close} aria-label={t.close} onclick={onclose}><Icon name="close" /></button>
  </header>

  {#if word !== null}
    <div class="in-word">
      <p class="in-word__text" lang="bn">{word}</p>
      <p class="in-word__meta">
        {#if keys}<kbd class="keys" aria-label={t.keys}>{keys}</kbd>{/if}
        {#if how}<span>{how}</span>{/if}
      </p>
    </div>
  {:else if $selection.kind === 'untracked'}
    <div class="in-word"><p class="in-word__meta">{t.untracked}</p></div>
  {/if}

  {#if $refused}<p class="in-refused" role="status">{fill(t.refused, { name: $refused })}</p>{/if}

  <div class="in-panel" id="pg-panel" role="tabpanel" aria-labelledby={`pg-tab-${$view.tab}`} tabindex="0">
    {#if $view.tab === 'candidates'}
      <Candidates
        {copy}
        {ranking}
        {literal}
        tier={$engine.tier}
        waiting={$selection.kind === 'open'}
        empty={$selection.kind === 'none'}
        literalFrequency={$inspection && $inspection.literal === literal ? $inspection.literalFrequency : null}
      />
    {:else if $view.tab === 'next'}
      <NextWords {copy} selection={$selection} {word} inspection={$inspection} tier={$engine.tier} />
    {:else if $view.tab === 'timings'}
      <Timings {copy} selection={$selection} />
    {:else}
      <Raw {copy} {ranking} selection={$selection} inspection={$inspection} />
    {/if}
  </div>

  <Store {copy} />
</section>
