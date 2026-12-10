<script lang="ts">
  /*
    What is wrong, if anything, in one line under the toolbar, with what can be done about it.
    Loading that goes well says nothing: the toolbar's line shows it.
  */
  import type { PlaygroundContent } from '../copy';
  import { engine, loadLanguageModel, restart, type EngineState, type Problem } from '../lib/engine';
  import { fill, megabytes } from '../lib/format';

  let { copy }: { copy: PlaygroundContent } = $props();
  const s = $derived(copy.status);

  let dismissed = $state('');

  function problem(p: Problem | null): string {
    if (!p) return '';
    const t = copy.problems;
    switch (p.kind) {
      case 'http':
        return fill(t.http, { file: p.file, status: p.status });
      case 'network':
        return fill(t.network, { file: p.file });
      case 'integrity':
        return fill(t.integrity, { file: p.file });
      case 'part':
        return fill(t.part, { file: p.file, status: p.status });
      case 'other':
        return fill(t.other, { message: p.message });
    }
  }

  type Action = 'retry' | 'restart' | 'download' | null;

  function notice(e: EngineState): { text: string; action: Action; total?: string } | null {
    if (e.phase === 'unsupported') return { text: s.unsupported, action: null };
    if (e.phase === 'startFailed') return { text: fill(s.startFailed, { reason: e.reason ?? '' }), action: 'restart' };
    if (e.phase === 'stopped') return { text: fill(s.stopped, { reason: e.reason ?? '' }), action: 'restart' };
    if (e.source.kind === 'none') {
      const source = e.source;
      if (source.why === 'manifest') {
        return { text: fill(s.manifestFailed, { url: source.url, reason: source.reason }), action: 'retry' };
      }
      return { text: source.why === 'unpublished' ? s.noModels : s.insecure, action: null };
    }
    const down = e.tiers.find((t) => t.phase === 'failed' || t.phase === 'cancelled');
    if (down) {
      const text = fill(down.id === 1 ? s.lexiconFailed : s.modelFailed, { reason: problem(down.problem) }).replace(/:\s*$/, '.');
      return { text: e.offline ? `${s.offline} ${text}` : text, action: 'retry' };
    }
    const held = e.tiers.find((t) => t.phase === 'held');
    if (held) return { text: s.held, action: 'download', total: megabytes(held.total) };
    if (e.offline && e.tiers.some((t) => t.phase !== 'ready')) return { text: s.offline, action: null };
    if (e.storageShort) return { text: s.storageShort, action: null };
    return null;
  }

  const shown = $derived(notice($engine));
</script>

{#if shown && shown.text !== dismissed}
  <div class="pg-status ed-notice" role="status">
    <p class="line">{shown.text}</p>
    {#if shown.action === 'retry'}
      <button class="ed-button" type="button" onclick={restart}>{s.retry}</button>
    {:else if shown.action === 'restart'}
      <button class="ed-button" type="button" onclick={restart}>{s.restart}</button>
    {:else if shown.action === 'download'}
      <button class="ed-button" type="button" onclick={loadLanguageModel}>{fill(s.download, { total: shown.total ?? '' })}</button>
    {/if}
    <button class="ed-button ed-button--quiet" type="button" onclick={() => (dismissed = shown.text)}>{s.dismiss}</button>
  </div>
{/if}
