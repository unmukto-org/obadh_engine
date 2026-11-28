#!/usr/bin/env python3
"""Turn downloaded romanization datasets into harness input TSVs.

Reads raw files from DATA_ROOT (default ~/Dev/obadh-romanization-data) and
writes DATA_ROOT/prepared/<set>.<split>.tsv for the active-word harness and
DATA_ROOT/prepared/<set>-next.<split>.tsv for the next-word harness.

Active-word rows: id, roman, gold, weight, meta-json.
Next-word rows:   id, context, gold, meta-json.

Normalization, applied to every gold and context string:
- Unicode NFC. NFC decomposes the nukta letters (U+09DC/09DD/09DF become
  base + U+09BC), which is also the form the engine emits and bn.fst stores.
- ZWJ/ZWNJ removed, since annotators insert them inconsistently.
Roman input is lowercased: casual typists do not use Obadh's case-sensitive
letters (T, D, N, S, R, ...), and phone auto-capitalization adds noise.

BanglaTLit sentences are aligned token by token with a monotonic alignment
over loose consonant skeletons (romankey.py), keeping one-to-one pairs only.

Splits are the datasets' own published dev/test splits where they exist
(Dakshina, BanglaTLit). Aksharantar's manually annotated AK-Freq subset only
appears in its test file, so it is split 50/50 by native word with a seeded
hash. Test splits are for reporting; tune only on dev.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from romankey import skeleton_similarity  # noqa: E402

SEED = "obadh-romanization-eval-v1"

BANGLA_WORD = re.compile(r"^[\u0980-\u09FF]+$")
ROMAN_WORD = re.compile(r"^[a-z]+$")


def norm_bn(text):
    text = unicodedata.normalize("NFC", text)
    return text.replace("\u200c", "").replace("\u200d", "")


def _is_edge_punct(ch):
    # Punctuation, symbols and separators (danda is Po). Not \W: Python counts
    # Bangla vowel signs and hasant (Mn/Mc) as non-word characters.
    return unicodedata.category(ch)[0] in "PSZ"


def strip_edges(token):
    start, end = 0, len(token)
    while start < end and _is_edge_punct(token[start]):
        start += 1
    while end > start and _is_edge_punct(token[end - 1]):
        end -= 1
    return token[start:end]


def seeded_split(key):
    digest = hashlib.sha256((SEED + "\0" + key).encode("utf-8")).digest()
    return "dev" if digest[0] % 2 == 0 else "test"


class Writer:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.handles = {}
        self.counts = {}

    def write(self, name, fields):
        if name not in self.handles:
            self.handles[name] = open(os.path.join(self.out_dir, name), "w", encoding="utf-8")
            self.counts[name] = 0
        for f in fields:
            assert "\t" not in f and "\n" not in f, f
        self.handles[name].write("\t".join(fields) + "\n")
        self.counts[name] += 1

    def close(self):
        for h in self.handles.values():
            h.close()


def active_row(writer, set_name, split, idx, roman, gold, weight=1, **meta):
    roman = roman.lower()
    gold = norm_bn(gold)
    if not ROMAN_WORD.match(roman) or not BANGLA_WORD.match(gold):
        return False
    writer.write(
        f"{set_name}.{split}.tsv",
        [f"{set_name}:{split}:{idx}", roman, gold, str(weight), json.dumps(meta, ensure_ascii=False)],
    )
    return True


def next_rows(writer, set_name, split, sent_id, tokens):
    """One row per position >= 1: the client shows no next-word bar on empty context."""
    for i in range(1, len(tokens)):
        gold = tokens[i]
        if not BANGLA_WORD.match(gold):
            continue
        context = " ".join(tokens[:i])
        writer.write(
            f"{set_name}-next.{split}.tsv",
            [f"{set_name}-next:{split}:{sent_id}:{i}", context, gold, json.dumps({"pos": i})],
        )


def prepare_dakshina_lexicon(root, writer):
    base = os.path.join(root, "dakshina", "dakshina_dataset_v1.0", "bn", "lexicons")
    for split in ("dev", "test"):
        path = os.path.join(base, f"bn.translit.sampled.{split}.tsv")
        with open(path, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                native, roman, count = line.rstrip("\n").split("\t")
                active_row(writer, "dakshina-lex", split, idx, roman, native, int(count))


def prepare_dakshina_sentences(root, writer):
    base = os.path.join(root, "dakshina", "dakshina_dataset_v1.0", "bn", "romanized")
    split_of = {}
    for split in ("dev", "test"):
        with open(os.path.join(base, f"bn.romanized.rejoined.{split}.native.txt"), encoding="utf-8") as f:
            for line in f:
                split_of.setdefault(line.rstrip("\n"), split)
    with open(os.path.join(base, "bn.romanized.rejoined.tsv"), encoding="utf-8") as f:
        natives = [line.rstrip("\n").split("\t")[0] for line in f]

    sentences, current = [], []
    with open(os.path.join(base, "bn.romanized.rejoined.aligned.cased_nopunct.tsv"), encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts[0] == "</s>":
                sentences.append(current)
                current = []
            else:
                current.append(parts if len(parts) == 2 else [parts[0], ""])
    assert len(sentences) == len(natives), (len(sentences), len(natives))

    for sent_id, (native, pairs) in enumerate(zip(natives, sentences)):
        split = split_of.get(native)
        if split is None:
            continue
        # Row ids carry the Bangla token index, which is also the next-word row's
        # position, so the two layers can be joined per word.
        bn_index = 0
        for bn, rom in pairs:
            width = len([t for t in bn.split(" ") if t])
            # Lines that hold several tokens are non 1-1 alignments; skip them.
            if width == 1 and " " not in rom:
                active_row(writer, "dakshina-sent", split, f"{sent_id}:{bn_index}", rom, bn, pos=bn_index)
            bn_index += width
        tokens = [norm_bn(bn) for bn, _ in pairs for bn in bn.split(" ") if bn]
        next_rows(writer, "dakshina-sent", split, sent_id, tokens)


def align_tokens(rom, bn):
    """Monotonic token alignment for sentence pairs whose tokenization differs.

    Moves: one-to-one (cost 1 - skeleton similarity), one-to-two and two-to-one
    merges, and skips. Returns the one-to-one pairs to keep: those with
    similarity >= 0.5, plus weaker ones whose path neighbours are confident
    one-to-one pairs (so a hard spelling inside a well-aligned sentence stays).
    """
    n, m = len(rom), len(bn)
    inf = float("inf")
    cost = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    sim_cache = {}

    def sim(i, j):
        if (i, j) not in sim_cache:
            sim_cache[(i, j)] = skeleton_similarity(rom[i], bn[j])
        return sim_cache[(i, j)]

    for i in range(n + 1):
        for j in range(m + 1):
            c = cost[i][j]
            if c == inf:
                continue
            moves = []
            if i < n and j < m:
                moves.append((i + 1, j + 1, 1.0 - sim(i, j), "1:1"))
            if i < n and j + 1 < m:
                moves.append((i + 1, j + 2, 1.1 - skeleton_similarity(rom[i], bn[j] + bn[j + 1]), "1:2"))
            if i + 1 < n and j < m:
                moves.append((i + 2, j + 1, 1.1 - skeleton_similarity(rom[i] + rom[i + 1], bn[j]), "2:1"))
            if i < n:
                moves.append((i + 1, j, 0.8, "skip"))
            if j < m:
                moves.append((i, j + 1, 0.8, "skip"))
            for ni, nj, mc, kind in moves:
                if c + mc < cost[ni][nj]:
                    cost[ni][nj] = c + mc
                    back[ni][nj] = (i, j, kind)
    path, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj, kind = back[i][j]
        path.append((kind, pi, pj))
        i, j = pi, pj
    path.reverse()

    def confident(k):
        if k < 0 or k >= len(path):
            return True
        kind, a, b = path[k]
        return kind == "1:1" and sim(a, b) >= 0.5

    keep = []
    for k, (kind, a, b) in enumerate(path):
        if kind != "1:1":
            continue
        if sim(a, b) >= 0.5 or (sim(a, b) > 0 and confident(k - 1) and confident(k + 1)):
            keep.append((a, b))
    return keep


def prepare_banglatlit(root, writer, stats):
    base = os.path.join(root, "banglatlit")
    for split, name in (("dev", "BanglaTLiT_val.csv"), ("test", "BanglaTLiT_test.csv")):
        tokens = kept = 0
        with open(os.path.join(base, name), encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sent_id = row["id"]
                rom = [strip_edges(t) for t in row["text_transliterated"].split()]
                bn = [strip_edges(norm_bn(t)) for t in row["text_bengali"].split()]
                rom = [t.lower() for t in rom if t]
                bn = [t for t in bn if t]
                next_rows(writer, "banglatlit", split, sent_id, bn)
                tokens += len(rom)
                for a, b in align_tokens(rom, bn):
                    # Annotators replaced usernames with ইউজার ("user").
                    if bn[b] == "\u0987\u0989\u099c\u09be\u09b0" and not rom[a].startswith(("us", "iu", "yu")):
                        continue
                    kept += int(active_row(writer, "banglatlit", split, f"{sent_id}:{b}", rom[a], bn[b], pos=b))
        stats[f"banglatlit.{split}.roman_tokens"] = tokens
        stats[f"banglatlit.{split}.aligned_word_pairs_kept"] = kept


def prepare_aksharantar(root, writer):
    path = os.path.join(root, "aksharantar", "extracted", "ben_test.json")
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # The Dakshina rows duplicate the Dakshina test lexicon; the named-entity
            # subsets are not typical typing. AK-Freq is manually romanized frequent words.
            if rec["source"] != "AK-Freq":
                continue
            native = rec["native word"]
            split = seeded_split(norm_bn(native))
            active_row(writer, "aksharantar-freq", split, rec["unique_identifier"], rec["english word"], native)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default=os.path.expanduser("~/Dev/obadh-romanization-data"))
    args = parser.parse_args()
    out_dir = os.path.join(args.data_root, "prepared")
    os.makedirs(out_dir, exist_ok=True)
    writer = Writer(out_dir)
    stats = {}
    prepare_dakshina_lexicon(args.data_root, writer)
    prepare_dakshina_sentences(args.data_root, writer)
    prepare_banglatlit(args.data_root, writer, stats)
    prepare_aksharantar(args.data_root, writer)
    writer.close()
    stats.update({f"rows.{k}": v for k, v in sorted(writer.counts.items())})
    with open(os.path.join(out_dir, "prepare-stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, sort_keys=True)
    json.dump(stats, sys.stdout, indent=2, sort_keys=True)
    print()


if __name__ == "__main__":
    main()
