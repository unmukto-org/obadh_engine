<script lang="ts">
  /*
    The few controls the page keeps in view: the typing language, a menu for everything about the
    file and the text, and the inspector. They float over the page and fade while you type.
  */
  import type { PlaygroundContent } from '../copy';
  import {
    canRedo,
    canUndo,
    copyAll,
    language,
    newDocument,
    openFile,
    redo,
    saveFile,
    size,
    SIZES,
    stepSize,
    undo,
  } from '../lib/editor';
  import { view } from '../lib/view';
  import { fill } from '../lib/format';
  import Icon, { type IconName } from './Icon.svelte';

  let {
    copy,
    onfind,
    oninspect,
    picker = $bindable(),
  }: { copy: PlaygroundContent; onfind: () => void; oninspect: () => void; picker?: HTMLInputElement } = $props();
  const t = $derived(copy.editor);

  const mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  const mod = mac ? '⌘' : 'Ctrl+';
  const ctrl = mac ? '⌃' : 'Ctrl+';

  let open = $state(false);
  let copied = $state(false);
  let problem = $state('');
  let menu = $state<HTMLElement>();
  let trigger: HTMLButtonElement;

  async function picked(event: Event & { currentTarget: HTMLInputElement }) {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = '';
    if (!file) return;
    try {
      problem = '';
      await openFile(file);
    } catch {
      problem = fill(t.openFailed, { name: file.name });
      setTimeout(() => (problem = ''), 4000);
    }
  }

  interface Item {
    icon: IconName;
    label: string;
    keys?: string;
    run: () => void;
    disabled?: boolean;
  }

  const groups: Item[][] = $derived([
    [
      { icon: 'new', label: t.new, run: newDocument },
      { icon: 'open', label: t.open, keys: `${mod}O`, run: () => picker?.click() },
      { icon: 'save', label: t.save, keys: `${mod}S`, run: saveFile },
    ],
    [
      { icon: 'find', label: t.find, keys: `${mod}F`, run: onfind },
      {
        icon: 'copy',
        label: t.copy,
        run: async () => {
          if (await copyAll()) {
            copied = true;
            setTimeout(() => (copied = false), 1400);
          }
        },
      },
      { icon: 'undo', label: t.undo, keys: `${mod}Z`, run: undo, disabled: !$canUndo },
      { icon: 'redo', label: t.redo, keys: mac ? '⇧⌘Z' : 'Ctrl+Y', run: redo, disabled: !$canRedo },
    ],
  ]);

  function close(refocus = false) {
    open = false;
    if (refocus) trigger?.focus();
  }

  function menuKeys(e: KeyboardEvent) {
    const items = [...(menu?.querySelectorAll<HTMLButtonElement>('[role=menuitem]:not(:disabled)') ?? [])];
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === 'Escape') {
      e.preventDefault();
      close(true);
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      const step = e.key === 'ArrowDown' ? 1 : -1;
      items[(at + step + items.length) % items.length]?.focus();
    }
  }

  $effect(() => {
    if (open) menu?.querySelector<HTMLButtonElement>('[role=menuitem]:not(:disabled)')?.focus();
  });
</script>

<svelte:window onpointerdown={(e) => open && !(e.target as Element).closest('.ed-menu-wrap') && close()} />

<div class="ed-controls">
  {#if problem}<p class="ed-controls__problem" role="status">{problem}</p>{/if}

  <div class="ed-lang" role="group" aria-label={t.language} title={`${t.bangla} / ${t.english} (${ctrl}.)`}>
    <button type="button" aria-pressed={$language === 'bn'} aria-label={t.bangla} onclick={() => language.set('bn')}>{t.bn}</button>
    <button type="button" aria-pressed={$language === 'en'} aria-label={t.english} onclick={() => language.set('en')}>{t.en}</button>
  </div>

  <div class="ed-menu-wrap">
    <button
      bind:this={trigger}
      class="ed-tool"
      type="button"
      title={t.more}
      aria-label={t.more}
      aria-haspopup="menu"
      aria-expanded={open}
      onclick={() => (open = !open)}
    >
      <Icon name={copied ? 'check' : 'more'} />
    </button>
    {#if open}
      <div class="ed-menu" role="menu" tabindex="-1" bind:this={menu} onkeydown={menuKeys}>
        {#each groups as group, g (g)}
          {#if g > 0}<hr />{/if}
          {#each group as item (item.label)}
            <button
              class="ed-menu__item"
              type="button"
              role="menuitem"
              disabled={item.disabled}
              onclick={() => {
                close(item.icon !== 'find');
                item.run();
              }}
            >
              <Icon name={item.icon} /><span>{item.label}</span>{#if item.keys}<kbd>{item.keys}</kbd>{/if}
            </button>
          {/each}
        {/each}
        <hr />
        <div class="ed-menu__size">
          <span>{t.textSize}</span>
          <button class="ed-tool" type="button" role="menuitem" aria-label={t.smaller} title={t.smaller} disabled={$size === SIZES[0]} onclick={() => stepSize(-1)}>
            <Icon name="minus" />
          </button>
          <output>{$size}</output>
          <button class="ed-tool" type="button" role="menuitem" aria-label={t.larger} title={t.larger} disabled={$size === SIZES.at(-1)} onclick={() => stepSize(1)}>
            <Icon name="plus" />
          </button>
        </div>
      </div>
    {/if}
  </div>

  <button
    class="ed-tool"
    type="button"
    title={`${t.inspector} (${ctrl}I)`}
    aria-label={t.inspector}
    aria-pressed={$view.open}
    aria-controls="ed-inspector"
    onclick={oninspect}
  >
    <Icon name="inspector" />
  </button>

  <input bind:this={picker} class="ed-hidden" type="file" accept=".txt,.text,.md,text/plain" tabindex="-1" aria-hidden="true" onchange={picked} />
</div>
