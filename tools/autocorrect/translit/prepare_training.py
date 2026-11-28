"""Build the transliteration-channel training pairs.

Writes `roman<TAB>bangla<TAB>count` (lowercased Roman, decomposed nukta as in
bn.fst) plus a provenance manifest. Sources and why each is allowed:

- AI4Bharat Aksharantar `ben` train (CC BY 4.0 manual data, CC0 mined data),
  minus its `Dakshina` rows, which carry CC BY-SA 4.0.
- BanglaTLit train (MIT), word pairs aligned within sentences that have a
  Bangla side, minus any sentence that also appears in its val or test files.

Dakshina is never read here: it is evaluation-only. Nothing from any prepared
dev or test file of the romanization benchmark is used.
"""

import argparse
import collections
import csv
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "eval", "romanization"))
from prepare import align_tokens, norm_bn, strip_edges  # noqa: E402

csv.field_size_limit(10**9)
ROMAN_OK = set("abcdefghijklmnopqrstuvwxyz")


def bangla_ok(word):
    return word and all("ঀ" <= ch <= "৿" or ch in "‌‍" for ch in word)


def roman_ok(word):
    return word and len(word) <= 24 and all(ch in ROMAN_OK for ch in word)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def heldout_pairs(prepared):
    """Every (roman, gold) pair of the word-list benchmark sets.

    The word lists (dakshina-lex, aksharantar-freq) measure unseen word types, so
    their pairs are removed from training. The sentence sets measure running text,
    where common words recur by nature; they are held out by sentence instead.
    """
    held = set()
    for name in os.listdir(prepared):
        if name.startswith(("dakshina-lex.", "aksharantar-freq.")) and name.endswith((".dev.tsv", ".test.tsv")):
            with open(os.path.join(prepared, name), encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        held.add((parts[1].lower(), norm_bn(parts[2])))
    return held


def aksharantar(root, counts, stats, held):
    path = os.path.join(root, "aksharantar", "extracted", "ben_train.json")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["source"] == "Dakshina":
                stats["aksharantar.skipped_dakshina"] += 1
                continue
            roman, bangla = rec["english word"].lower(), norm_bn(rec["native word"])
            if not (roman_ok(roman) and bangla_ok(bangla)) or (roman, bangla) in held:
                stats["aksharantar.skipped_other"] += 1
                continue
            counts[(roman, bangla)] += 1
            stats["aksharantar.kept." + rec["source"]] += 1
    return path


def banglatlit(root, counts, stats, held):
    base = os.path.join(root, "banglatlit")
    excluded = set()
    for name in ("BanglaTLiT_val.csv", "BanglaTLiT_test.csv"):
        with open(os.path.join(base, name), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                excluded.add(row["id"])
                excluded.add(row["text_transliterated"].strip().lower())
    path = os.path.join(base, "BanglaTLit_train.csv")
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            bn_text = (row.get("text_bengali") or "").strip()
            if not bn_text:
                continue
            if row["id"] in excluded or row["text_transliterated"].strip().lower() in excluded:
                stats["banglatlit.skipped_heldout_sentence"] += 1
                continue
            rom = [strip_edges(t).lower() for t in row["text_transliterated"].split()]
            bn = [strip_edges(norm_bn(t)) for t in bn_text.split()]
            rom = [t for t in rom if t]
            bn = [t for t in bn if t]
            for a, b in align_tokens(rom, bn):
                roman, bangla = rom[a], bn[b]
                if bangla == "ইউজার":
                    continue
                if not (roman_ok(roman) and bangla_ok(bangla)) or (roman, bangla) in held:
                    stats["banglatlit.skipped_pair"] += 1
                    continue
                counts[(roman, bangla)] += 1
                stats["banglatlit.kept_pairs"] += 1
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=os.path.expanduser("~/Dev/obadh-romanization-data"))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    held = heldout_pairs(os.path.join(args.data_root, "prepared"))
    stats = collections.Counter()
    counts_a, counts_b = collections.Counter(), collections.Counter()
    path_a = aksharantar(args.data_root, counts_a, stats, held)
    path_b = banglatlit(args.data_root, counts_b, stats, held)
    os.makedirs(args.out, exist_ok=True)
    for name, counts in (("aksharantar", counts_a), ("banglatlit", counts_b)):
        with open(os.path.join(args.out, f"pairs.{name}.tsv"), "w", encoding="utf-8") as f:
            for (roman, bangla), n in sorted(counts.items()):
                f.write(f"{roman}\t{bangla}\t{n}\n")
        stats[f"{name}.unique_pairs"] = len(counts)
    manifest = {
        "sources": [
            {"name": "AI4Bharat Aksharantar (ben, train)", "license": "CC BY 4.0 (manual), CC0 (mined)",
             "url": "https://huggingface.co/datasets/ai4bharat/Aksharantar", "file": os.path.basename(path_a),
             "sha256": sha256(path_a), "excluded": "rows with source == Dakshina (CC BY-SA 4.0)"},
            {"name": "BanglaTLit (train)", "license": "MIT",
             "url": "https://github.com/farhanishmam/BanglaTLit", "commit": "f780fcdd5176ddfe6364ffe7948acb6a1c2ea58e",
             "file": os.path.basename(path_b), "sha256": sha256(path_b),
             "excluded": "sentences also present in its val or test files"},
        ],
        "heldout_pairs_excluded": len(held),
        "stats": dict(sorted(stats.items())),
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    json.dump(manifest["stats"], sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
