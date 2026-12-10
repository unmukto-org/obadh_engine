<script lang="ts" module>
  /* 16 px line icons, 1.5 px strokes in the text colour. Each is a list of path data. */
  const PATHS = {
    new: ['M9.5 1.75H4.25a.5.5 0 0 0-.5.5v11.5a.5.5 0 0 0 .5.5h7.5a.5.5 0 0 0 .5-.5V4.5z', 'M9.5 1.75V4.5h2.75', 'M8 7.25v4.5M5.75 9.5h4.5'],
    open: ['M1.75 4.25v8.5a.5.5 0 0 0 .5.5h11.5a.5.5 0 0 0 .5-.5v-7a.5.5 0 0 0-.5-.5H7.5L6 3.75H2.25a.5.5 0 0 0-.5.5z'],
    save: ['M8 2v8', 'M4.75 6.75 8 10l3.25-3.25', 'M2.75 10.75v2.5h10.5v-2.5'],
    find: ['M10.25 10.25 14 14', 'M11.25 7A4.25 4.25 0 1 1 2.75 7a4.25 4.25 0 0 1 8.5 0z'],
    copy: ['M5.75 5.25h7.5a.5.5 0 0 1 .5.5v7.5a.5.5 0 0 1-.5.5h-7.5a.5.5 0 0 1-.5-.5v-7.5a.5.5 0 0 1 .5-.5z', 'M10.75 5.25v-2.5a.5.5 0 0 0-.5-.5h-7.5a.5.5 0 0 0-.5.5v7.5a.5.5 0 0 0 .5.5h2.5'],
    check: ['M3 8.5 6.25 11.75 13 4.75'],
    smaller: ['M1.75 12.5 4.75 4.5l3 8', 'M2.85 9.75h3.8', 'M10 8.5h4.25'],
    larger: ['M1.75 12.5 4.75 4.5l3 8', 'M2.85 9.75h3.8', 'M10 8.5h4.25M12.125 6.375v4.25'],
    inspector: ['M2.25 2.75h11.5a.5.5 0 0 1 .5.5v9.5a.5.5 0 0 1-.5.5H2.25a.5.5 0 0 1-.5-.5v-9.5a.5.5 0 0 1 .5-.5z', 'M10 2.75v10.5'],
    close: ['M4 4l8 8M12 4l-8 8'],
    up: ['M4 10l4-4 4 4'],
    down: ['M4 6l4 4 4-4'],
    right: ['M6 4l4 4-4 4'],
    undo: ['M5.5 3.25 2.75 6l2.75 2.75', 'M3 6h6.25a3.5 3.5 0 0 1 0 7H7'],
    redo: ['M10.5 3.25 13.25 6l-2.75 2.75', 'M13 6H6.75a3.5 3.5 0 0 0 0 7H9'],
    more: ['M3.5 8h.01M8 8h.01M12.5 8h.01'],
    minus: ['M3.5 8h9'],
    plus: ['M3.5 8h9M8 3.5v9'],
  } as const;
  export type IconName = keyof typeof PATHS;
</script>

<script lang="ts">
  let { name }: { name: IconName } = $props();
</script>

<svg
  class="ed-icon"
  class:dots={name === 'more'}
  viewBox="0 0 16 16"
  width="16"
  height="16"
  aria-hidden="true"
  focusable="false"
>
  {#each PATHS[name] as d (d)}<path {d} />{/each}
</svg>

<style>
  .ed-icon {
    flex: none;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.5;
    stroke-linecap: round;
    stroke-linejoin: round;
  }

  .dots {
    stroke-width: 2.5;
  }
</style>
