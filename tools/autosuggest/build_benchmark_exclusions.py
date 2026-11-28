#!/usr/bin/env python3
"""Hash benchmark dev/test sentences so n-gram builds can leave them out.

The romanization benchmark (tools/eval/romanization) scores next-word
prediction on Dakshina sentences, which come from Bangla Wikipedia, and on
BanglaTLit comments. Training on those sentences inflates the scores, so
build_interpolated_ngram.py drops every corpus sentence that shares a 5-gram
(counting a leading <bos>) with any dev or test sentence, or that equals a
shorter one. Only hashes are written, never benchmark text.

    python3 -m tools.autosuggest.build_benchmark_exclusions \\
        --data-root ~/Dev/obadh-romanization-data \\
        --output data/autosuggest/corpus/benchmark-exclusions.txt
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tools.autosuggest.build_interpolated_ngram import (
    BOS_HASH,
    END_HASH,
    EXCLUSION_NGRAM,
    combine_hashes,
    token_hash,
)
from tools.autosuggest.build_sentence_dataset import bangla_tokens, sentence_spans


def benchmark_sentences(root: Path) -> list[list[str]]:
    out = []
    romanized = root / "dakshina" / "dakshina_dataset_v1.0" / "bn" / "romanized"
    for split in ("dev", "test"):
        for line in (romanized / f"bn.romanized.rejoined.{split}.native.txt").open(encoding="utf-8"):
            out.extend(t for t in (bangla_tokens(s) for s in sentence_spans(line)) if t)
    for name in ("BanglaTLiT_val.csv", "BanglaTLiT_test.csv"):
        with (root / "banglatlit" / name).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                out.extend(t for t in (bangla_tokens(s) for s in sentence_spans(row["text_bengali"])) if t)
                # The benchmark keeps a comment whole, across sentence punctuation.
                whole = bangla_tokens(row["text_bengali"])
                if whole:
                    out.append(whole)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hashes = set()
    sentences = benchmark_sentences(args.data_root.expanduser())
    for tokens in sentences:
        seq = [BOS_HASH] + [token_hash(t) for t in tokens]
        if len(seq) < EXCLUSION_NGRAM:
            hashes.add(combine_hashes(seq + [END_HASH]))
            continue
        for i in range(len(seq) - EXCLUSION_NGRAM + 1):
            hashes.add(combine_hashes(seq[i : i + EXCLUSION_NGRAM]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(f"{h:016x}\n" for h in sorted(hashes)))
    print(f"{len(sentences)} sentences, {len(hashes)} hashes -> {args.output}")


if __name__ == "__main__":
    main()
