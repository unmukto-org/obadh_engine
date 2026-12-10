<script lang="ts">
  /*
    The editor island. It renders stores and sends intents; the engine, the field, the document
    and the learned words are driven from src/scripts/playground/, through the obadh package alone.
  */
  import { onMount, tick } from 'svelte';
  import type { PlaygroundContent } from '../copy';
  import { engine, startEngine } from '../lib/engine';
  import { counts, find, name, redo, saveFile, size, toggleLanguage, undo } from '../lib/editor';
  import { count, fill } from '../lib/format';
  import { view } from '../lib/view';
  import Controls from './Controls.svelte';
  import Notice from './Notice.svelte';
  import Find from './Find.svelte';
  import Writer from './Writer.svelte';
  import Inspector from './Inspector.svelte';

  let { copy }: { copy: PlaygroundContent } = $props();
  const t = $derived(copy.editor);

  let field = $state<HTMLTextAreaElement>();
  let picker = $state<HTMLInputElement>();
  let scroller = $state<HTMLElement>();
  let opener: HTMLElement | null = null;
  /** Set while keys go into the text, so the controls step back; any pointer movement brings them back. */
  let typing = $state(false);

  onMount(() => startEngine());

  function openFind() {
    if ($find.open) {
      document.querySelector<HTMLInputElement>('.ed-find input')?.select();
      return;
    }
    const selected = field && field.selectionStart !== field.selectionEnd ? field.value.slice(field.selectionStart, field.selectionEnd) : '';
    find.update((f) => ({ ...f, open: true, query: selected && !selected.includes('\n') ? selected : f.query, at: 0 }));
  }

  async function toggleInspector(open = !$view.open) {
    if (open) opener = document.activeElement as HTMLElement | null;
    view.toggle(open);
    if (!open) {
      await tick();
      (opener && document.contains(opener) ? opener : field)?.focus();
    }
  }

  const mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);

  function keydown(e: KeyboardEvent) {
    if (e.isComposing || e.defaultPrevented) return;
    const mod = mac ? e.metaKey && !e.ctrlKey : e.ctrlKey && !e.metaKey;
    const plain = !e.altKey && !e.shiftKey;
    const key = e.key.toLowerCase();
    const inField = e.target === field;
    let done = true;
    if (e.ctrlKey && !e.metaKey && plain && e.key === '.') toggleLanguage();
    else if (e.ctrlKey && !e.metaKey && plain && key === 'i') void toggleInspector();
    else if (mod && plain && key === 's') saveFile();
    else if (mod && plain && key === 'o') picker?.click();
    else if (mod && plain && key === 'f') openFind();
    else if (inField && mod && !e.altKey && key === 'z') e.shiftKey ? redo() : undo();
    else if (inField && !mac && e.ctrlKey && plain && key === 'y') redo();
    else if (e.key === 'Escape' && $view.open && (e.target as Element)?.closest?.('#ed-inspector')) void toggleInspector(false);
    else done = false;
    if (done) {
      e.preventDefault();
      e.stopPropagation();
    } else if (inField && !e.metaKey && !e.ctrlKey && e.key.length === 1) {
      typing = true;
    }
  }

  /** A click in the margins or below the text puts the caret at the end, as on a page. */
  function pageClick(e: MouseEvent) {
    const target = e.target as Element;
    if (!field || target.closest('textarea, input, button, obadh-bar, .ed-title')) return;
    if (window.getSelection()?.toString()) return;
    field.focus();
    if (target === scroller || target.classList.contains('ed-column')) {
      field.setSelectionRange(field.value.length, field.value.length);
    }
  }

  /** How far the models have come, over every tier still on its way; null when none is. */
  const progress = $derived.by(() => {
    const moving = $engine.tiers.filter((x) => x.phase === 'downloading' || x.phase === 'opening' || x.phase === 'queued');
    if (moving.length === 0) return null;
    const all = $engine.tiers.filter((x) => x.phase !== 'held' && x.phase !== 'failed' && x.phase !== 'cancelled');
    const total = all.reduce((n, x) => n + x.total, 0);
    const loaded = all.reduce((n, x) => n + (x.phase === 'ready' ? x.total : x.loaded), 0);
    return total > 0 ? loaded / total : 0;
  });

  const lineHeight = $derived(Math.round($size * 1.72));
</script>

<svelte:window onkeydowncapture={keydown} onpointermove={() => (typing = false)} />

<!-- The state as attributes too, for scripts/check-playground.mjs to wait on. -->
<div
  class="ed pg-frame"
  data-island
  data-open={$view.open ? '' : undefined}
  data-typing={typing ? '' : undefined}
  data-phase={$engine.phase}
  data-tier={$engine.tier}
  data-tiers={$engine.tiers.map((x) => `${x.id}:${x.phase}`).join(' ')}
  style:--doc-size={`${$size}px`}
  style:--doc-line={`${lineHeight}px`}
>
  {#if progress !== null}<div class="ed-progress" style:--p={progress} aria-hidden="true"></div>{/if}

  <!-- A click in the margin puts the caret in the text; the keyboard reaches the text directly. -->
  <!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions -->
  <main class="ed-scroll" bind:this={scroller} onclick={pageClick}>
    <div class="ed-column">
      <input
        class="ed-title"
        type="text"
        aria-label={t.name}
        placeholder={t.untitled}
        spellcheck="false"
        autocomplete="off"
        bind:value={$name}
        onkeydown={(e) => {
          if (e.key === 'Enter' || (e.key === 'ArrowDown' && !e.isComposing)) {
            e.preventDefault();
            field?.focus();
            field?.setSelectionRange(0, 0);
          }
        }}
      />
      <Writer {copy} {scroller} bind:field />
    </div>
  </main>

  <Controls {copy} onfind={openFind} oninspect={() => toggleInspector()} bind:picker />
  <Notice {copy} />
  {#if $find.open}<Find {copy} />{/if}

  {#if $counts.words > 0}
    <p class="ed-count" aria-live="off">
      <span>{$counts.words === 1 ? t.wordsOne : fill(t.words, { count: count($counts.words) })}</span>
      <span>{$counts.characters === 1 ? t.charactersOne : fill(t.characters, { count: count($counts.characters) })}</span>
    </p>
  {/if}

  <aside id="ed-inspector" class="ed-inspector" inert={!$view.open} aria-hidden={!$view.open}>
    {#if $view.open}<Inspector {copy} onclose={() => toggleInspector(false)} />{/if}
  </aside>
</div>
