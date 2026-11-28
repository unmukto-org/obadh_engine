#!/usr/bin/env python3
"""Probe: how far does loose lexicon retrieval plus frequency ranking get?

This is a measurement probe, not a proposed implementation. It asks whether
the gold word is reachable from the roman input through bn.fst alone when the
roman-to-Bangla mapping is deliberately loose, and how well a naive ranking
(vowel-pattern distance, then frequency) orders what it reaches.

Both sides are reduced to the consonant-class skeleton in romankey.py, which
merges the distinctions casual typists do not make and drops vowels, glides,
hasant and nasal marks. Candidates share the skeleton; they are ordered by a
weighted distance between coarse vowel sequences, then by frequency.

With next-word output for the same set, it also reranks the probe's
candidates by whether the n-gram model predicts them from the gold left
context, a rough upper bound on what context can add to the active word.

Inputs: harness JSONL from run.sh (for the baseline and current bar) and
the lexicon dump (`obadh_romanization_eval dump`). Tune --vowel-weight on dev.
"""

import argparse
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from romankey import bangla_keys, roman_keys  # noqa: E402
from score import client_bar, norm  # noqa: E402

# Substitution costs between coarse vowels: casual romanization uses a for এ
# (Bangladeshi) or for the inherent vowel (Kolkata), o for the inherent vowel
# and for ো, and e/i, o/u interchangeably.
CHEAP = {("a", "e"): 0.4, ("o", "u"): 0.5, ("e", "i"): 0.5, ("a", "o"): 0.6, ("ou", "o"): 0.4,
         ("oi", "i"): 0.5, ("oi", "e"): 0.5}


def sub_cost(a, b):
    if a == b:
        return 0.0
    return CHEAP.get((a, b), CHEAP.get((b, a), 1.0))


def vowel_distance(roman_v, bangla_v):
    """Edit distance where a roman o or a may stand for an unwritten inherent vowel."""
    n, m = len(roman_v), len(bangla_v)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + del_cost(roman_v[i - 1])
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + 1.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + del_cost(roman_v[i - 1]),
                           dp[i][j - 1] + 1.0,
                           dp[i - 1][j - 1] + sub_cost(roman_v[i - 1], bangla_v[j - 1]))
    return dp[n][m]


def del_cost(v):
    return 0.2 if v == "o" else 0.5 if v == "a" else 1.0


def load_lexicon(path):
    index = collections.defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, freq = line.rstrip("\n").split("\t")
            skel, vowels = bangla_keys(word)
            if skel:
                index[skel].append((word, int(freq), vowels))
    return index


def probe_candidates(index, roman, weight, limit=8):
    skel, vowels = roman_keys(roman)
    pool = index.get(skel, [])
    scored = sorted(pool, key=lambda e: weight * vowel_distance(vowels, e[2]) - math.log10(e[1] + 1))
    return [norm(w) for w, _, _ in scored[:limit]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--sets", default="dakshina-sent,banglatlit,dakshina-lex,aksharantar-freq")
    p.add_argument("--vowel-weight", type=float, default=2.0)
    p.add_argument("--context-boost", type=float, default=3.0,
                   help="rank positions a probe candidate gains when the next-word model "
                        "also predicts it from the gold left context")
    args = p.parse_args()

    index = load_lexicon(args.lexicon)
    results = {}
    for name in args.sets.split(","):
        path = os.path.join(args.run, f"{name}.active.jsonl")
        if not os.path.exists(path):
            continue
        c = collections.Counter()
        # Next-word predictions for the same position, when this set has them.
        context = {}
        next_path = os.path.join(args.run, f"{name}.next.jsonl")
        if os.path.exists(next_path):
            with open(next_path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    _, split, rest = r["id"].split(":", 2)
                    context[f"{name}:{split}:{rest}"] = {norm(x) for x in r["candidates"]}
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                gold = norm(row["gold"])
                bar, _, _ = client_bar(row)
                bar = [norm(t) for t in bar]
                skel_r, _ = roman_keys(row["roman"])
                skel_g, _ = bangla_keys(gold)
                probe = probe_candidates(index, row["roman"], args.vowel_weight)
                baseline = norm(row["baseline"])
                # Hybrid: keep a lexicon-word baseline in slot 0, else lead with the probe.
                if row["baseline_freq"] > 0:
                    hybrid = [baseline] + [w for w in probe if w != baseline]
                else:
                    hybrid = probe[:1] + [baseline] + [w for w in probe[1:] if w != baseline]
                current_plus = bar[:2] + [w for w in probe if w not in bar[:2]]
                c["n"] += 1
                c["gold_in_lexicon"] += int(row["gold_freq"] > 0)
                c["skeleton_match"] += int(skel_r == skel_g)
                for k in (1, 3):
                    c[f"current_top{k}"] += int(gold in bar[:k])
                    c[f"probe_top{k}"] += int(gold in probe[:k])
                    c[f"hybrid_top{k}"] += int(gold in hybrid[:k])
                    c[f"current2_plus_probe_top{k}"] += int(gold in current_plus[:k])
                predicted = context.get(row["id"])
                if predicted is not None:
                    ctx = sorted(probe, key=lambda w: probe.index(w) - (args.context_boost if w in predicted else 0))
                    c["with_context_n"] += 1
                    for k in (1, 3):
                        c[f"ctx_probe_top{k}"] += int(gold in ctx[:k])
                        c[f"ctx_base_probe_top{k}"] += int(gold in probe[:k])
                c["probe_top8"] += int(gold in probe)
                c["union_current8_probe8"] += int(gold in bar or gold in probe)
        n = c["n"]
        cn = c.pop("with_context_n", 0)
        res = {k: (v if k == "n" else round(100.0 * v / n, 1)) for k, v in c.items() if not k.startswith("ctx_")}
        if cn:
            res["context_rows"] = cn
            res.update({k: round(100.0 * v / cn, 1) for k, v in c.items() if k.startswith("ctx_")})
        results[name] = res
    print(json.dumps({"vowel_weight": args.vowel_weight, "results": results}, indent=1))


if __name__ == "__main__":
    main()
