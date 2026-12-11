<script lang="ts">
  /*
    The writing surface: the text area, the candidate window anchored under the word being
    written, and a layer under the text area that repeats its text with the same metrics. The
    layer is in the page's flow and gives the surface its height, so the page scrolls as one
    document; it also marks the composing word and the find matches, and says where the caret is.
  */
  import { onMount, tick } from 'svelte';
  import type { PlaygroundContent } from '../copy';
  import { doc, mountWriter, type Doc } from '../lib/writing';
  import { find, language, matches, mountEditor, savedText } from '../lib/editor';

  let {
    copy,
    field = $bindable(),
    scroller,
  }: { copy: PlaygroundContent; field?: HTMLTextAreaElement; scroller: HTMLElement | undefined } = $props();

  let surface: HTMLElement;
  let bar: HTMLElement;
  let mirror: HTMLElement;
  let fontsReady = $state(0);
  /** What the bar holds: corrections with no open word are alternatives for the word before the caret. */
  let barKind = $state<string | null>(null);
  /** The bar's entries, read back from it. */
  let items = $state<{ text: string; kind: string }[]>([]);
  /** Which next word the ghost shows; Shift+Tab steps through them. */
  let ghostAt = $state(0);
  /** The entry the arrows made active in the bar, or -1. */
  let activeAt = $state(-1);
  /** Escape puts the ghost away until the bar changes. */
  let dismissed = $state(false);
  let focused = $state(false);
  let ghostEl = $state<HTMLElement>();

  onMount(() => {
    if (!field) return;
    field.value = savedText();
    field.setSelectionRange(field.value.length, field.value.length);
    const stopEditor = mountEditor(field, surface);
    const stopWriter = mountWriter(field, bar, surface);
    const resize = new ResizeObserver(() => place());
    resize.observe(surface);
    const watch = new MutationObserver((records) => {
      barKind = bar.querySelector<HTMLElement>('[role=option]')?.dataset.kind ?? null;
      activeAt = [...bar.querySelectorAll<HTMLElement>('[role=option]')].findIndex(
        (o) => o.getAttribute('aria-selected') === 'true',
      );
      if (records.some((r) => r.type === 'childList')) {
        items = [...bar.querySelectorAll<HTMLElement>('[role=option]')].map((el) => ({
          text: el.textContent ?? '',
          kind: el.dataset.kind ?? '',
        }));
        ghostAt = 0;
        dismissed = false;
      }
      place();
    });
    watch.observe(bar, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-selected'] });
    void document.fonts?.ready.then(() => fontsReady++);
    field.focus({ preventScroll: true });
    return () => {
      watch.disconnect();
      resize.disconnect();
      stopWriter();
      stopEditor();
    };
  });

  interface Mark {
    start: number;
    end: number;
    kind: 'open' | 'match' | 'current' | 'caret' | 'word';
  }

  function marks(d: Doc, found: [number, number][], at: number, kind: string | null): Mark[] {
    const out: Mark[] = found.map(([start, end], i) => ({ start, end, kind: i === at ? 'current' : 'match' }));
    let anchored = false;
    if (d.open && d.open.literal) {
      const start = d.caret - d.open.literal.length;
      if (start >= 0 && d.text.slice(start, d.caret) === d.open.literal) {
        out.push({ start, end: d.caret, kind: 'open' });
        anchored = true;
      }
    }
    if (!anchored && kind === 'correction') {
      const word = /\S+$/.exec(d.text.slice(0, d.caret));
      if (word) {
        out.push({ start: d.caret - word[0].length, end: d.caret, kind: 'word' });
        anchored = true;
      }
    }
    if (!anchored) out.push({ start: d.caret, end: d.caret, kind: 'caret' });
    return out.sort((a, b) => a.start - b.start || (a.kind === 'caret' ? -1 : 1));
  }

  // Built as nodes rather than markup: the layer is white-space: pre-wrap, so a template's own
  // spacing would move every word after it.
  function render(target: HTMLElement, d: Doc, list: Mark[]) {
    const nodes: Node[] = [];
    let at = 0;
    for (const m of list) {
      if (m.start < at) continue;
      if (m.start > at) nodes.push(document.createTextNode(d.text.slice(at, m.start)));
      const span = document.createElement('span');
      span.className = `ed-m ed-m--${m.kind}`;
      span.textContent = d.text.slice(m.start, m.end);
      if (m.kind === 'open' || m.kind === 'caret' || m.kind === 'word') span.dataset.anchor = '';
      nodes.push(span);
      at = m.end;
    }
    // A final newline needs a character after it to take up its line.
    nodes.push(document.createTextNode(d.text.slice(at) + '​'));
    target.replaceChildren(...nodes);
  }

  /**
   * Hangs the candidate window under the anchor, its first word's text under the word's start,
   * kept inside the window and flipped above the line when there is no room below.
   */
  function place() {
    if (!bar || !mirror || !surface || !field) return;
    const anchor = mirror.querySelector<HTMLElement>('[data-anchor]');
    if (!anchor || bar.childElementCount === 0) return;
    const box = surface.getBoundingClientRect();
    const word = anchor.getBoundingClientRect();
    const line = parseFloat(getComputedStyle(field).lineHeight) || word.height;
    const lineTop = word.top - box.top - (line - word.height) / 2;
    const height = bar.offsetHeight;
    const view = scroller?.getBoundingClientRect() ?? { top: 0, bottom: innerHeight };
    const below = lineTop + line + 2;
    const above = lineTop - height - 2;
    const roomBelow = box.top + below + height <= view.bottom - 12;
    const roomAbove = box.top + above >= view.top + 12;
    const top = roomBelow || !roomAbove ? below : above;
    const inset = (bar.firstElementChild as HTMLElement | null)?.offsetLeft ?? 4;
    const want = word.left - box.left - inset - 1 - 10;
    const left = Math.max(12 - box.left, Math.min(want, innerWidth - 12 - box.left - bar.offsetWidth));
    bar.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  /**
   * Next words show as the ghost of the next word at the caret, not as a window: the caret has to
   * sit at the end of a line, with no word open, typing Bangla.
   */
  const ghost = $derived.by(() => {
    if (!focused || dismissed || $doc.open || $language !== 'bn') return null;
    // Beside the next words the bar may hold the word's emoji and, first, the dot a dari came
    // from; those are a click away and never the ghost.
    const next = items.flatMap((i, index) => (i.kind === 'next' ? [{ ...i, index }] : []));
    const beside = (i: { text: string; kind: string }, index: number) =>
      i.kind === 'next' || i.kind === 'emoji' || (index === 0 && i.kind === 'literal' && i.text === '.');
    if (next.length === 0 || !items.every(beside)) return null;
    // With an entry active in the bar the ghost shows it, or nothing when it is not a next word.
    const pick = activeAt >= 0 ? next.findIndex((n) => n.index === activeAt) : Math.min(ghostAt, next.length - 1);
    if (pick < 0) return null;
    const after = $doc.text[$doc.caret];
    if (after !== undefined && after !== '\n') return null;
    const before = $doc.text[$doc.caret - 1];
    const at = pick;
    return {
      text: next[at].text,
      at,
      index: next[at].index,
      count: next.length,
      space: before !== undefined && !/\s/.test(before),
    };
  });

  function placeGhost() {
    if (!ghostEl || !mirror || !surface) return;
    const anchor = mirror.querySelector<HTMLElement>('[data-anchor]');
    if (!anchor) return;
    const box = surface.getBoundingClientRect();
    const r = anchor.getBoundingClientRect();
    ghostEl.style.transform = `translate(${Math.round(r.left - box.left)}px, ${Math.round(r.top - box.top)}px)`;
    // The same font at the same size: a line as tall as the anchor's box sets the text where it is.
    ghostEl.style.lineHeight = `${r.height}px`;
  }

  $effect(() => {
    void ghost;
    void tick().then(placeGhost);
  });

  /** The entry Tab writes while a word is open: the one the arrows made active, else the top correction. */
  function tabTarget(): number {
    const options = [...bar.querySelectorAll<HTMLElement>('[role=option]')];
    const active = options.findIndex((o) => o.getAttribute('aria-selected') === 'true');
    return active >= 0 ? active : options.findIndex((o) => o.dataset.kind === 'correction');
  }

  function keydown(e: KeyboardEvent) {
    if (e.isComposing || e.altKey || e.ctrlKey || e.metaKey) return;
    if (e.key === 'Tab' && !e.shiftKey && activeAt >= 0) {
      // Tab takes what the arrows made active, as Return does.
      e.preventDefault();
      (bar as unknown as { choose(i: number): void }).choose(activeAt);
      return;
    }
    if (e.key === 'Tab' && !e.shiftKey && $doc.open && $language === 'bn') {
      // Mid-word, Tab never leaves the field: it writes a correction, or does nothing.
      e.preventDefault();
      const at = tabTarget();
      if (at >= 0) (bar as unknown as { choose(i: number): void }).choose(at);
      return;
    }
    if (!ghost) return;
    if (e.key === 'Tab' && !e.shiftKey) {
      e.preventDefault();
      (bar as unknown as { choose(i: number): void }).choose(ghost.index);
    } else if (e.key === 'Tab') {
      e.preventDefault();
      ghostAt = (ghost.at + 1) % ghost.count;
    } else if (e.key === 'Escape') {
      e.preventDefault();
      dismissed = true;
    }
  }

  $effect(() => {
    void fontsReady;
    if (!mirror) return;
    render(mirror, $doc, marks($doc, $matches, $find.at, barKind));
    // The text area never scrolls itself: the layer grows with the text and the page scrolls.
    if (field) field.scrollTop = 0;
    void tick().then(place);
  });

  $effect(() => {
    if (!scroller) return;
    const onScroll = () => place();
    scroller.addEventListener('scroll', onScroll, { passive: true });
    return () => scroller.removeEventListener('scroll', onScroll);
  });

  // The current match, scrolled into view.
  $effect(() => {
    const m = $matches[$find.at];
    if (!m || !mirror || !scroller) return;
    void tick().then(() => {
      const el = mirror.querySelector<HTMLElement>('.ed-m--current');
      if (!el) return;
      const r = el.getBoundingClientRect();
      const v = scroller.getBoundingClientRect();
      if (r.top < v.top + 80 || r.bottom > v.bottom - 80) el.scrollIntoView({ block: 'center' });
    });
  });
</script>

<div class="ed-surface" bind:this={surface}>
  <div class="ed-mirror ed-text" lang="bn" aria-hidden="true" bind:this={mirror}></div>
  <textarea
    bind:this={field}
    class="pg-field ed-text"
    lang={$language === 'bn' ? 'bn' : 'en'}
    aria-label={copy.editor.label}
    spellcheck={$language === 'en'}
    onscroll={() => field && (field.scrollTop = 0)}
    onkeydown={keydown}
    onfocus={() => (focused = true)}
    onblur={() => (focused = false)}
  ></textarea>
  {#if ghost}
    <span class="ed-ghost" bind:this={ghostEl} aria-hidden="true">
      <span class="ed-ghost__word" lang="bn">{ghost.space ? ' ' : ''}{ghost.text}</span>
      <span class="ed-ghost__hint">
        <kbd>tab</kbd>
        {#if ghost.count > 1}
          <span class="ed-ghost__dots">{#each Array(ghost.count) as _, i (i)}<i class:on={i === ghost.at}></i>{/each}</span>
        {/if}
      </span>
    </span>
  {/if}
  <obadh-bar
    bind:this={bar}
    class="ed-candidates"
    aria-label={copy.editor.bar}
  ></obadh-bar>
</div>
