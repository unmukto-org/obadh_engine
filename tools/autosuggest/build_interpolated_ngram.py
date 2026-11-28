#!/usr/bin/env python3
"""Build the interpolated (V4) next-word n-gram artifact.

The V3 builder ranks every row by raw count and the runtime takes the longest
matching row first, so a rare context with a few name fragments outranks
sensible shorter contexts. This builder estimates interpolated modified
Kneser-Ney probabilities instead and stores, per candidate, a quantized cost
(-ln P scaled by COST_SCALE) and, per context row, the cost of backing off from
that row. The runtime adds the backoff costs of the rows it passes, so all
orders compete on one probability scale. When the vocab extends the base vocab,
the header lists the base as a legacy prefix so personal snapshots stamped
with the base vocab fingerprint still import.

Inputs are the sentence files under --corpus-dir/sentences, one file per
source, with integer source weights (--source-weight news=1 banglatlit=10).
Counts are capped per pseudo-document (--doc-cap occurrences per document
window of --doc-window sentences) so one article repeating a name cannot
dominate a row. Sentences that share a 5-gram with --exclude-hashes (benchmark
dev/test text, see build_benchmark_exclusions.py) are dropped before counting.
Words on the suggestion safety list (data/safety) are never stored as
candidates.

Needs numpy. A full build over the shipped corpus takes about ten minutes and
under 16 GB of memory.

Example:

    python3 -m tools.autosuggest.build_interpolated_ngram \\
        --corpus-dir data/autosuggest/corpus \\
        --base-vocab data/autosuggest/models/ngram/vocab.tsv \\
        --exclude-hashes data/autosuggest/corpus/benchmark-exclusions.txt \\
        --source-weight banglatlit=10 --source-weight tatoeba=10 \\
        --source-weight youtube=10 \\
        --output data/autosuggest/models/ngram/autosuggest-ngram-c64.bin
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

from tools.autosuggest.build_ngram_lm import artifact_fingerprint_file, vocab_fingerprint
from tools.autosuggest.common import BOS_ID, PAD_ID, UNK_ID

MAGIC_V4 = b"OBAUTOSUGLM_V4\0\0"
VERSION_V4 = 4
COST_SCALE = 2048.0
MAX_COST = 0xFFFF
MAX_VOCAB = 1 << 16
EXCLUSION_NGRAM = 5
MASK16 = np.uint64(0xFFFF)
HASH_PRIME = np.uint64(0x100000001B3)
SAFETY_DIR = Path(__file__).resolve().parents[2] / "data" / "safety"

_t0 = time.time()


def log(*parts: object) -> None:
    print(f"[{time.time() - _t0:7.1f}s]", *parts, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- inputs


def token_hash(token: str) -> int:
    """Stable 64-bit token hash shared with build_benchmark_exclusions.py."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "little")


BOS_HASH = token_hash("<bos>")
END_HASH = token_hash("</s>")


def combine_hashes(hashes: list[int]) -> int:
    value = 0
    for h in hashes:
        value = (value * int(HASH_PRIME) + h) & 0xFFFFFFFFFFFFFFFF
    return value


def load_safety() -> tuple[set[str], set[tuple[str, str]]]:
    words = set()
    for line in (SAFETY_DIR / "suppression.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            words.add(line.split("\t")[0])
    pairs = set()
    for line in (SAFETY_DIR / "suppression-bigrams.tsv").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            context, nxt = line.split("\t")[:2]
            pairs.add((context, nxt))
    return words, pairs


def load_vocab_words(path: Path) -> list[str]:
    words = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["id"]) != len(words):
                raise ValueError(f"{path}: ids must be dense and ordered")
            words.append(row["token"])
    return words


class Corpus:
    """All sentences as one int32 token stream over a growable full dictionary.

    Each sentence starts with BOS. Full ids below len(base vocab) equal the base
    vocab ids, so extending the vocab never renumbers existing tokens.
    """

    def __init__(self, base_words: list[str]) -> None:
        self.words = list(base_words)
        self.ids = {w: i for i, w in enumerate(self.words)}
        self.chunks: list[np.ndarray] = []
        self.buf: list[int] = []
        self.starts: list[int] = []
        self.docs: list[int] = []
        self.sources: list[int] = []
        self.pos = 0
        self.doc_ids: dict[str, int] = {}

    def add(self, source: int, document: str, tokens: list[str]) -> None:
        self.starts.append(self.pos)
        self.docs.append(self.doc_ids.setdefault(document, len(self.doc_ids)))
        self.sources.append(source)
        self.buf.append(BOS_ID)
        for token in tokens:
            i = self.ids.get(token)
            if i is None:
                i = self.ids[token] = len(self.words)
                self.words.append(token)
            self.buf.append(i)
        self.pos += len(tokens) + 1
        if len(self.buf) > 20_000_000:
            self.chunks.append(np.array(self.buf, dtype=np.int32))
            self.buf = []

    def finish(self) -> None:
        self.chunks.append(np.array(self.buf, dtype=np.int32))
        self.tokens = np.concatenate(self.chunks)
        self.chunks, self.buf = [], []
        self.starts_np = np.array(self.starts, dtype=np.int64)
        self.docs_np = np.array(self.docs, dtype=np.int64)
        self.sources_np = np.array(self.sources, dtype=np.int16)
        self.lens = np.diff(np.append(self.starts_np, len(self.tokens)))


def read_corpus(corpus_dir: Path, sources: list[str], base_words: list[str]) -> Corpus:
    corpus = Corpus(base_words)
    for index, source in enumerate(sources):
        path = corpus_dir / "sentences" / f"{source}.tsv.gz"
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            header = next(handle).rstrip("\n").split("\t")
            if header[:5] != ["source", "document_id", "sentence_id", "token_count", "tokens"]:
                raise ValueError(f"{path}: unexpected header {header}")
            for line in handle:
                parts = line.rstrip("\n").split("\t")
                corpus.add(index, parts[1], parts[4].split(" "))
        log("read", source, "sentences", len(corpus.starts))
    corpus.finish()
    return corpus


def excluded_sentences(corpus: Corpus, hash_path: Path | None) -> np.ndarray:
    """Flag sentences sharing a 5-gram (or, if shorter, the whole text) with the exclusions."""
    flags = np.zeros(len(corpus.starts_np), dtype=bool)
    if hash_path is None:
        return flags
    wanted = np.array(
        sorted({int(line, 16) for line in hash_path.read_text().split() if line}), dtype=np.uint64
    )
    type_hash = np.array([token_hash(w) for w in corpus.words], dtype=np.uint64)
    type_hash[BOS_ID] = np.uint64(BOS_HASH)
    T = type_hash[corpus.tokens]
    n = len(T) - EXCLUSION_NGRAM + 1
    with np.errstate(over="ignore"):
        h = np.zeros(n, dtype=np.uint64)
        bos_inside = np.zeros(n, dtype=bool)
        for k in range(EXCLUSION_NGRAM):
            h = h * HASH_PRIME + T[k : k + n]
            if k:
                bos_inside |= corpus.tokens[k : k + n] == BOS_ID
        hit = np.nonzero(np.isin(h, wanted) & ~bos_inside)[0]
        flags[np.searchsorted(corpus.starts_np, hit, side="right") - 1] = True
        for length in range(2, EXCLUSION_NGRAM):  # BOS + fewer than 4 words
            idx = np.nonzero(corpus.lens == length)[0]
            hh = np.zeros(len(idx), dtype=np.uint64)
            for k in range(length):
                hh = hh * HASH_PRIME + T[corpus.starts_np[idx] + k]
            hh = hh * HASH_PRIME + np.uint64(END_HASH)
            flags[idx[np.isin(hh, wanted)]] = True
    return flags


# ---------------------------------------------------------------- counting


def count_ngrams(M: np.ndarray, weights: np.ndarray, pdoc: np.ndarray, cap: int) -> dict:
    """Per order: unique keys (16 bits per id, right aligned), weighted raw and
    per-document-capped counts, pseudo-document spread, continuation counts."""
    out: dict[str, np.ndarray] = {}
    previous_keys = None
    for n in (4, 3, 2, 1):
        i = np.arange(n - 1, len(M))
        ok = M[i] > UNK_ID
        for k in range(1, n):
            c = M[i - k]
            ok &= (c != PAD_ID) & (c != UNK_ID)
            if k < n - 1:
                ok &= c != BOS_ID  # BOS only as the oldest context word
        pos = i[ok]
        del i, ok
        key = np.zeros(len(pos), dtype=np.uint64)
        for k in range(n - 1, -1, -1):
            key = (key << np.uint64(16)) | M[pos - k].astype(np.uint64)
        order = np.argsort(key, kind="stable")  # documents stay ascending within a key
        ks, ds, ws = key[order], pdoc[pos][order], weights[pos][order]
        del key, order, pos
        new_kd = np.ones(len(ks), dtype=bool)
        new_kd[1:] = (ks[1:] != ks[:-1]) | (ds[1:] != ds[:-1])
        kd_start = np.nonzero(new_kd)[0]
        kd_count = np.diff(np.append(kd_start, len(ks)))
        kd_weight, kd_key = ws[kd_start], ks[kd_start]
        del ks, ds, ws, new_kd
        new_k = np.ones(len(kd_key), dtype=bool)
        new_k[1:] = kd_key[1:] != kd_key[:-1]
        k_start = np.nonzero(new_k)[0]
        keys = kd_key[k_start]
        out[f"keys{n}"] = keys
        out[f"raw{n}"] = np.add.reduceat(kd_count * kd_weight, k_start)
        out[f"capped{n}"] = np.add.reduceat(np.minimum(kd_count, cap) * kd_weight, k_start)
        if previous_keys is not None:
            suffixes, distinct = np.unique(
                previous_keys & np.uint64((1 << (16 * n)) - 1), return_counts=True
            )
            cont = np.zeros(len(keys), dtype=np.int64)
            cont[np.searchsorted(keys, suffixes)] = distinct
            out[f"cont{n}"] = cont
        previous_keys = keys
        log("order", n, "ngrams", len(keys))
    return out


# ---------------------------------------------------------------- estimation


def modified_discounts(counts: np.ndarray) -> tuple[float, float, float]:
    n1, n2, n3, n4 = (int(np.sum(counts == i)) for i in range(1, 5))
    if not (n1 and n2 and n3 and n4):
        return (0.5, 1.0, 1.5)
    y = n1 / (n1 + 2 * n2)
    return (
        min(max(1 - 2 * y * n2 / n1, 0.05), 1.0),
        min(max(2 - 3 * y * n3 / n2, 0.05), 2.0),
        min(max(3 - 4 * y * n4 / n3, 0.05), 3.0),
    )


def estimate(C: dict, args, blocked_ids: set[int], blocked_pairs: set[tuple[int, int]]) -> dict:
    """Interpolated modified Kneser-Ney. The highest order uses capped counts,
    lower orders continuation counts (raw counts for BOS-initial n-grams, which
    have no left context), and the unigram distribution raw frequency."""
    probs = {}
    rows = {}
    blocked = np.array(sorted(blocked_ids), dtype=np.int64)
    for n in (1, 2, 3, 4):
        keys = C[f"keys{n}"]
        capped = C[f"capped{n}"].astype(np.float64)
        word = (keys & MASK16).astype(np.int64)
        if n == 1:
            P = 0.999 * capped / capped.sum() + 0.001 / MAX_VOCAB
            probs[1] = (keys, P)
            ok = ~np.isin(word, blocked)
            order = np.nonzero(ok)[0][np.argsort(-P[ok], kind="stable")][: args.unigram_size]
            rows[1] = (word[order], P[order], C["raw1"][order])
            continue
        if n == 4:
            a = capped
        else:
            first = (keys >> np.uint64(16 * (n - 1))) & MASK16
            cont = C[f"cont{n}"].astype(np.float64)
            a = np.where(first == BOS_ID, capped, np.maximum(cont, 1.0))
        D = modified_discounts(np.round(a).astype(np.int64))
        ctx = keys >> np.uint64(16)
        new_ctx = np.ones(len(keys), dtype=bool)
        new_ctx[1:] = ctx[1:] != ctx[:-1]
        group_start = np.nonzero(new_ctx)[0]
        group = np.cumsum(new_ctx) - 1
        disc = np.minimum(np.where(a >= 3, D[2], np.where(a >= 2, D[1], D[0])), a)
        total = np.add.reduceat(a, group_start)
        mass = np.add.reduceat(disc, group_start)
        lam = np.clip(mass / total, 1e-6, 1.0)
        lower_keys, lower_p = probs[n - 1]
        suffix = keys & np.uint64((1 << (16 * (n - 1))) - 1)
        lower = lower_p[np.searchsorted(lower_keys, suffix)]
        P = (a - disc) / total[group] + lam[group] * lower
        probs[n] = (keys, P)

        min_count = args.min_count[n - 2]
        ok = C[f"capped{n}"] >= min_count
        ok &= ~np.isin(word, blocked)
        if n == 2 and blocked_pairs:
            pair_keys = np.array(sorted((c << 16) | w for c, w in blocked_pairs), dtype=np.uint64)
            ok &= ~np.isin(keys, pair_keys)
        sel = np.nonzero(ok)[0]
        sel = sel[np.lexsort((word[sel], -P[sel], ctx[sel]))]
        sc = ctx[sel]
        first_of_ctx = np.ones(len(sel), dtype=bool)
        first_of_ctx[1:] = sc[1:] != sc[:-1]
        starts = np.nonzero(first_of_ctx)[0]
        rank = np.arange(len(sel)) - np.repeat(starts, np.diff(np.append(starts, len(sel))))
        sel = sel[rank < args.max_candidates_per_prefix]
        sc = ctx[sel]
        first_of_ctx = np.ones(len(sel), dtype=bool)
        first_of_ctx[1:] = sc[1:] != sc[:-1]
        starts = np.nonzero(first_of_ctx)[0]
        rows[n] = {
            "contexts": sc[starts],
            "starts": starts,
            "lens": np.diff(np.append(starts, len(sel))),
            "backoff": lam[group[sel[starts]]],
            "words": word[sel],
            "probs": P[sel],
            "counts": C[f"raw{n}"][sel],
        }
        log(f"order {n}: discounts {tuple(round(d, 3) for d in D)}, rows {len(starts)}, candidates {len(sel)}")
    return rows


def costs(probabilities: np.ndarray) -> np.ndarray:
    return np.clip(np.round(-np.log(probabilities) * COST_SCALE), 0, MAX_COST).astype(np.uint32)


# ---------------------------------------------------------------- writing


def write_artifact(path: Path, words: list[str], rows: dict, legacy_prefix_lens: list[int]) -> dict:
    """Write V4. `legacy_prefix_lens` lists vocab prefixes that earlier artifacts
    used as their whole vocab; personal snapshots stamped with one of those
    fingerprints stay importable because the prefix IDs are unchanged."""
    if len(words) > MAX_VOCAB:
        raise ValueError(f"V4 stores u16 token ids; vocab has {len(words)} tokens")
    token_bytes = bytearray()
    id_records = []
    for word in words:
        encoded = word.encode("utf-8")
        id_records.append((len(token_bytes), len(encoded)))
        token_bytes.extend(encoded)
    index = sorted(range(len(words)), key=lambda i: words[i].encode("utf-8"))

    def records(word_ids, probabilities, counts) -> bytes:
        rec = np.zeros(len(word_ids), dtype=[("w", "<u2"), ("c", "<u2"), ("n", "<u4")])
        rec["w"] = word_ids
        rec["c"] = costs(probabilities)
        rec["n"] = np.minimum(counts, 0xFFFFFFFF)
        return rec.tobytes()

    uni_words, uni_p, uni_n = rows[1]
    candidate_parts, row_parts, offset = [], {}, 0
    for n in (2, 3, 4):
        r = rows[n]
        candidate_parts.append(records(r["words"], r["probs"], r["counts"]))
        lens = r["lens"].astype(np.uint32)
        if lens.max(initial=0) > 0xFFFF:
            raise ValueError("V4 rows hold at most 65535 candidates")
        packed_len = lens | (costs(r["backoff"]) << np.uint32(16))
        fields = [(f"p{k}", "<u4") for k in range(n - 1)] + [("start", "<u4"), ("len", "<u4")]
        table = np.zeros(len(lens), dtype=fields)
        for k in range(n - 1):
            table[f"p{k}"] = (r["contexts"] >> np.uint64(16 * (n - 2 - k))) & MASK16
        table["start"] = r["starts"] + offset
        table["len"] = packed_len
        row_parts[n] = table.tobytes()
        offset += len(r["words"])

    header = MAGIC_V4 + struct.pack(
        "<12I",
        VERSION_V4,
        len(words),
        len(words),
        len(uni_words),
        len(rows[2]["lens"]),
        len(rows[3]["lens"]),
        len(rows[4]["lens"]),
        offset,
        len(token_bytes),
        vocab_fingerprint(words),
        8,
        len(legacy_prefix_lens),
    )
    legacy = [(n, vocab_fingerprint(words[:n])) for n in legacy_prefix_lens]
    with path.open("wb") as handle:
        handle.write(header)
        handle.write(b"".join(struct.pack("<II", n, fp) for n, fp in legacy))
        handle.write(b"".join(struct.pack("<II", o, l) for o, l in id_records))
        handle.write(b"".join(struct.pack("<III", *id_records[i], i) for i in index))
        handle.write(records(uni_words, uni_p, uni_n))
        for n in (2, 3, 4):
            handle.write(row_parts[n])
        for part in candidate_parts:
            handle.write(part)
        handle.write(token_bytes)
    return {
        "vocab_size": len(words),
        "vocab_fingerprint": vocab_fingerprint(words),
        "unigram_count": len(uni_words),
        "bigram_rows": len(rows[2]["lens"]),
        "trigram_rows": len(rows[3]["lens"]),
        "fourgram_rows": len(rows[4]["lens"]),
        "candidate_rows": offset,
        "legacy_vocab_prefixes": [{"tokens": n, "vocab_fingerprint": fp} for n, fp in legacy],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/autosuggest/corpus"))
    parser.add_argument("--base-vocab", type=Path, default=Path("data/autosuggest/models/ngram/vocab.tsv"))
    parser.add_argument("--source", action="append", dest="sources", help="default: every sentences/*.tsv.gz")
    parser.add_argument("--source-weight", action="append", default=[], help="source=integer weight (default 1)")
    parser.add_argument("--exclude-hashes", type=Path)
    parser.add_argument("--vocab-extension-sources", default="", help="comma-separated sources whose new words extend the vocab")
    parser.add_argument("--vocab-extension-min-count", type=int, default=3)
    parser.add_argument("--doc-cap", type=int, default=2)
    parser.add_argument("--doc-window", type=int, default=100)
    parser.add_argument("--min-count", type=int, nargs=3, default=(8, 8, 14), metavar=("BIGRAM", "TRIGRAM", "FOURGRAM"))
    parser.add_argument("--max-candidates-per-prefix", type=int, default=32)
    parser.add_argument("--unigram-size", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sources = args.sources or sorted(p.name[: -len(".tsv.gz")] for p in (args.corpus_dir / "sentences").glob("*.tsv.gz"))
    weights = {s: 1 for s in sources}
    for entry in args.source_weight:
        name, value = entry.split("=", 1)
        if name not in weights:
            raise SystemExit(f"--source-weight names unknown source {name}")
        weights[name] = int(value)
    safety_words, safety_pairs = load_safety()

    base_words = load_vocab_words(args.base_vocab)
    corpus = read_corpus(args.corpus_dir, sources, base_words)
    flags = excluded_sentences(corpus, args.exclude_hashes)
    log("excluded sentences", int(flags.sum()), {s: int(flags[corpus.sources_np == i].sum()) for i, s in enumerate(sources)})
    keep = np.repeat(~flags, corpus.lens)

    # Vocabulary: the base vocab plus frequent new words from the named sources.
    ext_sources = [s for s in args.vocab_extension_sources.split(",") if s]
    in_ext = np.isin(np.repeat(corpus.sources_np, corpus.lens), [sources.index(s) for s in ext_sources])
    counts = np.bincount(corpus.tokens[keep & in_ext], minlength=len(corpus.words))
    added = [
        i for i in np.nonzero(counts >= args.vocab_extension_min_count)[0].tolist()
        if i >= len(base_words) and corpus.words[i] not in safety_words
    ]
    added.sort(key=lambda i: (-counts[i], corpus.words[i]))
    words = base_words + [corpus.words[i] for i in added]
    lut = np.full(len(corpus.words), UNK_ID, dtype=np.int64)
    lut[: len(base_words)] = np.arange(len(base_words))
    lut[added] = np.arange(len(base_words), len(words))
    log("vocab", len(base_words), "+", len(added))

    M = lut[corpus.tokens][keep]
    W = np.array([weights[s] for s in sources], dtype=np.int64)[np.repeat(corpus.sources_np, corpus.lens)][keep]
    sentence_in_doc = np.arange(len(corpus.docs_np)) - np.searchsorted(corpus.docs_np, corpus.docs_np)
    pdoc = corpus.docs_np * 1_000_000 + sentence_in_doc // args.doc_window
    D = np.repeat(pdoc, corpus.lens)[keep]
    observed_tokens = {s: int(((corpus.sources_np == i) & ~flags).astype(np.int64) @ (corpus.lens - 1)) for i, s in enumerate(sources)}
    del corpus, keep, in_ext

    C = count_ngrams(M, W, D, args.doc_cap)
    del M, W, D
    word_ids = {w: i for i, w in enumerate(words)}
    blocked_ids = {word_ids[w] for w in safety_words if w in word_ids}
    blocked_pairs = {(word_ids[c], word_ids[n]) for c, n in safety_pairs if c in word_ids and n in word_ids}
    rows = estimate(C, args, blocked_ids, blocked_pairs)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Snapshots learned on the base vocab alone keep working: it is a prefix.
    legacy = [len(base_words)] if len(words) > len(base_words) else []
    info = write_artifact(args.output, words, rows, legacy)
    vocab_path = args.output.with_suffix(".vocab.tsv")
    frequency = np.zeros(len(words), dtype=np.int64)
    frequency[C["keys1"].astype(np.int64)] = C["raw1"]
    with vocab_path.open("w", encoding="utf-8") as handle:
        handle.write("id\ttoken\tfrequency\n")
        for i, w in enumerate(words):
            handle.write(f"{i}\t{w}\t{frequency[i]}\n")
    manifest = {
        "artifact": "obadh-autosuggest-ngram",
        "version": VERSION_V4,
        "format": "interpolated fourgram/trigram/bigram/unigram binary, u16 token + u16 cost + u32 count records, per-row backoff cost",
        "score": "interpolated_modified_kneser_ney_cost",
        "cost_scale": COST_SCALE,
        "corpus_dir": str(args.corpus_dir),
        "base_vocab": str(args.base_vocab),
        "vocab_path": str(vocab_path),
        "sources": sources,
        "source_weights": weights,
        "observed_tokens": observed_tokens,
        "exclude_hashes": str(args.exclude_hashes) if args.exclude_hashes else None,
        "excluded_sentences": int(flags.sum()),
        "vocab_extension_sources": ext_sources,
        "vocab_extension_min_count": args.vocab_extension_min_count,
        "vocab_extension_tokens": len(added),
        "doc_cap": args.doc_cap,
        "doc_window_sentences": args.doc_window,
        "min_count": {"bigram": args.min_count[0], "trigram": args.min_count[1], "fourgram": args.min_count[2]},
        "max_candidates_per_prefix": args.max_candidates_per_prefix,
        "max_context_order": 3,
        "candidate_record_len": 8,
        "safety_filtered": "data/safety/suppression.tsv, data/safety/suppression-bigrams.tsv",
        **info,
        "artifact_bytes": args.output.stat().st_size,
        "artifact_fingerprint": artifact_fingerprint_file(args.output),
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("wrote", args.output, manifest["artifact_bytes"], "bytes", manifest["artifact_fingerprint"])


if __name__ == "__main__":
    main()
