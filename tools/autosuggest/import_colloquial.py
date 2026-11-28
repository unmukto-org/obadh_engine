#!/usr/bin/env python3
"""Import openly licensed colloquial Bangla into the autosuggest corpus layout.

Writes sentences/<source>.tsv.gz next to the formal sources, tokenized exactly
like build_sentence_dataset.py (NFC, Bangla tokens only, sentence spans of at
least two tokens, exact duplicates dropped). Each input record (a comment or a
Tatoeba sentence) is its own document. Benchmark overlap is removed at build
time by build_interpolated_ngram.py, not here.

Supported --kind values:
  banglatlit  BanglaTLit CSV (column text_bengali); use the train split only
  tatoeba     Tatoeba per-language export (ben_sentences.tsv.bz2)
  lines       plain UTF-8 text, one record per line

    python3 -m tools.autosuggest.import_colloquial --kind banglatlit \\
        --input BanglaTLit_train.csv --source banglatlit \\
        --corpus-dir data/autosuggest/corpus
"""

from __future__ import annotations

import argparse
import bz2
import csv
import gzip
from pathlib import Path
from typing import Iterator

from tools.autosuggest.build_sentence_dataset import bangla_tokens, sentence_spans, stable_id


def records(kind: str, paths: list[Path]) -> Iterator[tuple[str, str]]:
    for path in paths:
        if kind == "banglatlit":
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    yield row["id"], row["text_bengali"]
        elif kind == "tatoeba":
            with bz2.open(path, "rt", encoding="utf-8") as handle:
                for line in handle:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) == 3 and parts[1] == "ben":
                        yield parts[0], parts[2]
        else:
            with path.open(encoding="utf-8") as handle:
                for number, line in enumerate(handle):
                    yield f"{path.name}:{number}", line


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=("banglatlit", "tatoeba", "lines"), required=True)
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/autosuggest/corpus"))
    parser.add_argument("--min-tokens", type=int, default=2)
    args = parser.parse_args()

    output = args.corpus_dir / "sentences" / f"{args.source}.tsv.gz"
    output.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, ...]] = set()
    documents = sentences = tokens = duplicates = 0
    with gzip.open(output, "wt", encoding="utf-8", newline="", compresslevel=9) as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["source", "document_id", "sentence_id", "token_count", "tokens"])
        for ref, text in records(args.kind, args.input):
            document = stable_id(args.source, ref)
            sentence_id = 0
            for span in sentence_spans(text):
                words = bangla_tokens(span)
                if len(words) < args.min_tokens:
                    continue
                key = tuple(words)
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                sentence_id += 1
                writer.writerow([args.source, document, sentence_id, len(words), " ".join(words)])
                sentences += 1
                tokens += len(words)
            documents += sentence_id > 0
    print(f"{args.source}: {documents} documents, {sentences} sentences, {tokens} tokens, {duplicates} duplicates -> {output}")


if __name__ == "__main__":
    main()
