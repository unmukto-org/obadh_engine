<script lang="ts">
  /* The engine's answers for the word under the caret, exactly as the library returned them, as trees. */
  import type { RankAnswer } from 'obadh-engine';
  import type { PlaygroundContent } from '../copy';
  import { json } from '../lib/format';
  import type { Inspection, Selection } from '../lib/writing';
  import JsonTree from './JsonTree.svelte';
  import Icon from './Icon.svelte';

  let {
    copy,
    ranking,
    selection,
    inspection,
  }: {
    copy: PlaygroundContent;
    ranking: RankAnswer | null;
    selection: Selection;
    inspection: Inspection | null;
  } = $props();

  const t = $derived(copy.inspector);
  const next = $derived(
    inspection && inspection.context === selection.context && Array.isArray(inspection.next) ? inspection.next : null,
  );
  const docs = $derived([
    ...(ranking ? [{ name: 'rank', value: ranking as unknown }] : []),
    ...(next ? [{ name: 'suggest', value: next as unknown }] : []),
  ]);

  let copied = $state<string | null>(null);
  async function copyDoc(name: string, value: unknown) {
    try {
      await navigator.clipboard.writeText(json(value));
      copied = name;
      setTimeout(() => copied === name && (copied = null), 1400);
    } catch {
      copied = null;
    }
  }
</script>

{#each docs as d (d.name)}
  <section class="in-json" aria-label={d.name}>
    <header class="in-json__head">
      <span class="in-json__name">{d.name}</span>
      <button class="in-json__copy" type="button" onclick={() => copyDoc(d.name, d.value)}>
        <Icon name={copied === d.name ? 'check' : 'copy'} />{copied === d.name ? t.copied : t.copy}
      </button>
    </header>
    <div class="in-json__body">
      <JsonTree value={d.value} {copy} />
    </div>
  </section>
{:else}
  <p class="in-quiet">{t.rawNone}</p>
{/each}
