/** The engine's files, by their fixed names. */
export type FileName =
  | 'bn.fst'
  | 'en_bn_loanwords.fst'
  | 'translit.bin'
  | 'obadh-lm.obnlm'
  | 'ranker.obrank'
  | 'bn_emoji.bin';

export const FILE_NAMES: readonly FileName[] = [
  'bn.fst',
  'en_bn_loanwords.fst',
  'translit.bin',
  'obadh-lm.obnlm',
  'ranker.obrank',
  'bn_emoji.bin',
];

/** One file of a model set. */
export interface ManifestFile {
  name: FileName;
  url: string;
  /** Its exact size in bytes. */
  size: number;
  /** Its SHA-256, 64 lowercase hex digits. */
  sha256: string;
  /**
   * 1: the generator's files (corrections in the generator's order). 2: obadh-lm and the ranker
   * trained on it (learned ranking, next words, scores). Tier 2 activates only with all of its
   * files and every tier 1 file.
   */
  tier: 1 | 2;
}

/** A pinned model set: every file the engine reads, where it comes from and what it must hash to. */
export interface Manifest {
  files: ManifestFile[];
}

/** The part of `Model.parts()` each optional file fills. */
export const PART_OF: Readonly<Record<Exclude<FileName, 'bn.fst'>, string>> = {
  'en_bn_loanwords.fst': 'loanwords',
  'translit.bin': 'transliteration',
  'obadh-lm.obnlm': 'languageModel',
  'ranker.obrank': 'ranker',
  'bn_emoji.bin': 'wordEmoji',
};

/** Checks a manifest's shape: known unique names, a `bn.fst` in tier 1, sizes and hashes. */
export function checkManifest(manifest: Manifest): void {
  const seen = new Set<string>();
  for (const f of manifest.files) {
    const where = `manifest file ${JSON.stringify(f.name)}`;
    if (!FILE_NAMES.includes(f.name)) throw new TypeError(`${where}: not an engine file name`);
    if (seen.has(f.name)) throw new TypeError(`${where}: listed twice`);
    seen.add(f.name);
    if (!/^[0-9a-f]{64}$/.test(f.sha256)) throw new TypeError(`${where}: sha256 is not 64 hex digits`);
    if (!Number.isSafeInteger(f.size) || f.size <= 0) throw new TypeError(`${where}: size is not a positive integer`);
    if (f.tier !== 1 && f.tier !== 2) throw new TypeError(`${where}: tier is not 1 or 2`);
    if (typeof f.url !== 'string' || f.url === '') throw new TypeError(`${where}: no URL`);
  }
  const lexicon = manifest.files.find((f) => f.name === 'bn.fst');
  if (!lexicon || lexicon.tier !== 1) throw new TypeError('the manifest has no tier 1 bn.fst');
}

/** The same set served from another place: every file at `baseUrl` + its name. */
export function withBaseUrl(manifest: Manifest, baseUrl: string | URL): Manifest {
  const base = new URL(baseUrl, globalThis.location?.href);
  if (!base.pathname.endsWith('/')) base.pathname += '/';
  return { files: manifest.files.map((f) => ({ ...f, url: new URL(f.name, base).href })) };
}

/** The set's identity: the SHA-256 of its names and hashes in name order, as hex. */
export async function manifestId(manifest: Manifest): Promise<string> {
  const text = [...manifest.files]
    .sort((a, b) => (a.name < b.name ? -1 : 1))
    .map((f) => `${f.name} ${f.sha256}\n`)
    .join('');
  return hex(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)));
}

export function hex(buffer: ArrayBuffer): string {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, '0')).join('');
}
