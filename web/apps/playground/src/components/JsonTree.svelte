<script lang="ts">
  /*
    One JSON value as a tree: objects and arrays fold, with their size when folded and a glimpse
    of their first fields; strings, numbers, booleans and null each in their own ink. Values are
    shown exactly as the library returned them; 64-bit integers keep every digit.
  */
  import type { PlaygroundContent } from '../copy';
  import { fill } from '../lib/format';
  import JsonTree from './JsonTree.svelte';

  let {
    value,
    name = null,
    depth = 0,
    copy,
    last = true,
  }: { value: unknown; name?: string | number | null; depth?: number; copy: PlaygroundContent; last?: boolean } = $props();

  const t = $derived(copy.inspector);
  const isArray = $derived(Array.isArray(value));
  const isObject = $derived(value !== null && typeof value === 'object');
  const entries = $derived(
    isObject ? (isArray ? (value as unknown[]).map((v, i) => [i, v] as const) : Object.entries(value as object)) : [],
  );
  // Open at first down to the items of a top-level list; deeper levels start folded. Read once:
  // a node keeps the state the reader gave it.
  // svelte-ignore state_referenced_locally
  let open = $state(depth < 2);

  function kind(v: unknown): string {
    if (v === null) return 'null';
    if (typeof v === 'bigint') return 'number';
    return typeof v;
  }

  function literal(v: unknown): string {
    if (typeof v === 'string') return JSON.stringify(v);
    if (typeof v === 'bigint') return v.toString();
    return String(v);
  }

  function size(): string {
    const n = entries.length;
    return isArray ? (n === 1 ? t.itemsOne : fill(t.items, { count: n })) : n === 1 ? t.fieldsOne : fill(t.fields, { count: n });
  }

  /** The first few plain fields of a folded object, to tell its siblings apart. */
  function glimpse(): string {
    if (isArray) return '';
    const first = ['text', 'probability', 'score', 'source', 'logProbability'];
    const rank = (k: string) => (first.includes(k) ? first.indexOf(k) : first.length);
    return Object.entries(value as object)
      .filter(([, v]) => v === null || typeof v !== 'object')
      .sort(([a], [b]) => rank(a) - rank(b))
      .slice(0, 2)
      .map(([k, v]) => `${k}: ${literal(v)}`)
      .join(', ');
  }
</script>

<div class="in-json__line" class:root={depth === 0}>
  {#if isObject}
    <button class="in-json__toggle" type="button" aria-expanded={open} onclick={() => (open = !open)}>
      <span class="in-json__caret" aria-hidden="true"></span>
      {#if name !== null}<span class="in-json__key" class:index={typeof name === 'number'}>{name}</span>{/if}
      {#if !open}
        <span class="in-json__fold">
          {isArray ? '[' : '{'}{#if glimpse()}<span class="in-json__glimpse" lang="bn">{glimpse()}</span>{/if}{isArray ? ']' : '}'}
        </span>
        <span class="in-json__size">{size()}</span>
      {:else}
        <span class="in-json__punct">{isArray ? '[' : '{'}</span>
      {/if}
    </button>
  {:else}
    {#if name !== null}<span class="in-json__key" class:index={typeof name === 'number'}>{name}</span>{/if}
    <span class="in-json__value in-json__value--{kind(value)}" lang={typeof value === 'string' ? 'bn' : undefined}>{literal(value)}</span>
  {/if}
</div>
{#if isObject && open}
  <div class="in-json__children">
    {#each entries as [k, v], i (k)}
      <JsonTree value={v} name={k} depth={depth + 1} {copy} last={i === entries.length - 1} />
    {/each}
  </div>
  <div class="in-json__line in-json__close"><span class="in-json__punct">{isArray ? ']' : '}'}</span></div>
{/if}
