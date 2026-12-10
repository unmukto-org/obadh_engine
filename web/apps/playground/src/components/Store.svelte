<script lang="ts">
  /* The learned words: their size, and export, import and forget; replacing what the store holds asks first. */
  import type { PlaygroundContent } from '../copy';
  import { client } from '../lib/engine';
  import { bytes, fill } from '../lib/format';
  import {
    askToForget,
    chooseImport,
    exportStore,
    forgetStore,
    importStore,
    keepStore,
    personal,
    type Notice,
  } from '../lib/personal';

  let { copy }: { copy: PlaygroundContent } = $props();
  const t = $derived(copy.store);
  let picker: HTMLInputElement;

  function notice(n: Notice | null): string {
    if (!n) return '';
    switch (n.kind) {
      case 'imported':
        return t.imported;
      case 'importFailed':
        return fill(t.importFailed, { status: n.status });
      case 'forgotten':
        return t.forgotten;
      case 'forgottenElsewhere':
        return t.forgottenElsewhere;
      case 'saveFailed':
        return fill(t.saveFailed, { reason: n.reason });
      case 'storageFull':
        return t.storageFull;
    }
  }

  const load = $derived.by(() => {
    const l = $personal.load;
    if (!l) return '';
    if (l.storageError) return t.storageError;
    if (l.keptAside) return fill(t.keptAside, { status: l.keptAside });
    return '';
  });

  function picked(event: Event & { currentTarget: HTMLInputElement }) {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = '';
    if (file) chooseImport(file);
  }

  const idle = $derived(!$client || $personal.busy);
</script>

<footer class="store in-store" role="group" aria-labelledby="in-store">
  <div class="in-store__row">
    {#if $personal.confirming}
      <span id="in-store" class="in-store__question">
        {$personal.confirming === 'forget' ? t.confirmForget : fill(t.confirmImport, { name: $personal.file?.name ?? '' })}
      </span>
      <button class="in-btn" type="button" onclick={keepStore}>{t.keep}</button>
      <button class="in-btn in-btn--strong" type="button" onclick={$personal.confirming === 'forget' ? forgetStore : importStore}>
        {$personal.confirming === 'forget' ? t.confirm : t.replace}
      </button>
    {:else}
      <span id="in-store" class="in-store__label">{t.heading}</span>
      {#if $personal.size !== null}<span class="in-store__size">{bytes($personal.size)}</span>{/if}
      <span class="in-gap"></span>
      <button class="in-btn" type="button" disabled={idle} onclick={exportStore}>{t.export}</button>
      <button class="in-btn" type="button" disabled={idle} onclick={() => picker.click()}>{t.import}</button>
      <button class="in-btn" type="button" disabled={idle} onclick={askToForget}>{t.forget}</button>
    {/if}
  </div>
  <input bind:this={picker} class="in-hidden" type="file" tabindex="-1" aria-hidden="true" onchange={picked} />
  {#if load}<p class="in-store__note">{load}</p>{/if}
  <p class="notice in-store__note" role="status">{notice($personal.notice)}</p>
</footer>
