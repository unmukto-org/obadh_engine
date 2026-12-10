<script lang="ts">
  /* Find, and replace on request, in a row under the toolbar. Both fields type as the editor does. */
  import { onMount } from 'svelte';
  import type { PlaygroundContent } from '../copy';
  import { closeFind, find, findStep, matches, replaceCurrent, replaceEvery } from '../lib/editor';
  import { mountFindField } from '../lib/writing';
  import { fill } from '../lib/format';
  import Icon from './Icon.svelte';

  let { copy }: { copy: PlaygroundContent } = $props();
  const t = $derived(copy.find);

  let query: HTMLInputElement;
  let replacing = $state(false);

  onMount(() => {
    query.focus();
    query.select();
    findStep(1, true);
  });

  /** Bangla typing in a find field while the editor types Bangla. */
  function bangla(el: HTMLInputElement) {
    return { destroy: mountFindField(el) };
  }

  const count = $derived(
    !$find.query ? '' : $matches.length === 0 ? t.none : fill(t.count, { at: Math.min($find.at, $matches.length - 1) + 1, total: $matches.length }),
  );

  function keydown(e: KeyboardEvent) {
    if (e.isComposing) return;
    if (e.key === 'Enter') {
      e.preventDefault();
      findStep(e.shiftKey ? -1 : 1);
    } else if (e.key === 'Escape') {
      e.preventDefault();
      closeFind();
    }
  }
</script>

<div class="ed-find" role="search">
  <div class="ed-find__row">
    <span class="ed-find__field">
      <Icon name="find" />
      <input
        bind:this={query}
        use:bangla
        type="text"
        lang="bn"
        aria-label={t.field}
        autocomplete="off"
        spellcheck="false"
        value={$find.query}
        oninput={(e) => find.update((f) => ({ ...f, query: e.currentTarget.value, at: 0 }))}
        onkeydown={keydown}
      />
    </span>
    <span class="ed-find__count" aria-live="polite">{count}</span>
    <button class="ed-tool" type="button" title={t.previous} aria-label={t.previous} disabled={$matches.length === 0} onclick={() => findStep(-1)}><Icon name="up" /></button>
    <button class="ed-tool" type="button" title={t.next} aria-label={t.next} disabled={$matches.length === 0} onclick={() => findStep(1)}><Icon name="down" /></button>
    <button
      class="ed-tool ed-find__toggle"
      type="button"
      title={t.showReplace}
      aria-label={t.showReplace}
      aria-expanded={replacing}
      onclick={() => (replacing = !replacing)}
    ><Icon name="right" /></button>
    <span class="ed-gap"></span>
    <button class="ed-tool" type="button" title={t.close} aria-label={t.close} onclick={closeFind}><Icon name="close" /></button>
  </div>
  {#if replacing}
    <div class="ed-find__row">
      <span class="ed-find__field">
        <input
          use:bangla
          type="text"
          lang="bn"
          aria-label={t.replaceField}
          autocomplete="off"
          spellcheck="false"
          value={$find.replacement}
          oninput={(e) => find.update((f) => ({ ...f, replacement: e.currentTarget.value }))}
          onkeydown={(e) => {
            if (e.key === 'Enter' && !e.isComposing) {
              e.preventDefault();
              replaceCurrent();
            } else if (e.key === 'Escape') {
              e.preventDefault();
              closeFind();
            }
          }}
        />
      </span>
      <button class="ed-button" type="button" disabled={$matches.length === 0} onclick={replaceCurrent}>{t.replace}</button>
      <button class="ed-button" type="button" disabled={$matches.length === 0} onclick={replaceEvery}>{t.replaceAll}</button>
    </div>
  {/if}
</div>
