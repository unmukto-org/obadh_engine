/**
 * Small formatting helpers for the playground's numbers and templates.
 */

/** Fills `{name}` slots in a copy template. A slot with no value stays as written. */
export function fill(template: string, values: Record<string, string | number | bigint>): string {
  return template.replace(/\{(\w+)\}/g, (slot, name: string) =>
    name in values ? String(values[name]) : slot,
  );
}

const counts = new Intl.NumberFormat('en');

/** A count with thousands separators. */
export function count(value: number | bigint): string {
  return counts.format(value);
}

/** Megabytes of a million bytes, to one decimal: the unit the model files are listed in. */
export function megabytes(bytes: number): string {
  return (bytes / 1e6).toFixed(1);
}

/** A byte count for the personal store, which is small. */
export function bytes(value: number): string {
  if (value < 1000) return `${value} bytes`;
  if (value < 1e6) return `${(value / 1e3).toFixed(1)} KB`;
  return `${megabytes(value)} MB`;
}

/** A natural-log score, with a true minus sign. */
export function score(value: number): string {
  return value.toFixed(2).replace('-', '−');
}

/** A probability as a percentage, with as many decimals as a small one needs to be read. */
export function percent(p: number): string {
  const v = p * 100;
  if (v >= 10) return `${v.toFixed(0)}%`;
  if (v >= 1) return `${v.toFixed(1)}%`;
  if (v >= 0.1) return `${v.toFixed(2)}%`;
  return '<0.1%';
}

/** Confidence in thousandths, as the engine reports it, as a fraction. */
export function confidence(thousandths: number): string {
  return (thousandths / 1000).toFixed(3);
}

/** A SHA-256 shortened for a table cell; the whole value is in the title. */
export function shortHash(hex: string): string {
  return `${hex.slice(0, 12)}…`;
}

/** A 64-bit fingerprint as hex. */
export function hex64(value: bigint): string {
  return `0x${value.toString(16).padStart(16, '0')}`;
}

/** JSON with 64-bit integers written as strings, for the raw response. */
export function json(value: unknown): string {
  return JSON.stringify(value, (_, v: unknown) => (typeof v === 'bigint' ? v.toString() : v), 2);
}

/**
 * A duration in milliseconds, to the clock's measured step: 0.1 ms steps give one decimal,
 * 1 ms steps none. Seconds past ten thousand milliseconds.
 */
export function duration(ms: number, step: number): string {
  if (ms >= 10_000) return `${(ms / 1000).toFixed(1)} s`;
  const decimals = Math.max(0, Math.min(3, Math.ceil(-Math.log10(step) - 1e-9)));
  return `${ms.toFixed(decimals)} ms`;
}

/** The clock's step itself, as a duration. */
export function stepText(step: number): string {
  return duration(step, step);
}
