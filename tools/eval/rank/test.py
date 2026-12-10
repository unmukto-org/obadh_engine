#!/usr/bin/env python3
"""Measure a trained correction ranker on the test split, once, with train.py's metric code.

The inputs are built from the test runs exactly as the dev inputs were (build.py; variants
clean, c6, s6, s9; sets banglatlit and dakshina-sent; contexts auto and gold, and literal for
clean; the augmented pool, so obadh-lm proposes words). The ranker and its calibration are read
as train.py --final saved them; nothing is fitted or chosen here.

For each set, variant and context, the ranker's order is compared with the client bar (the apps'
order over the generator's list) on the same words:
  bar k     the literal is always shown, plus the first k-1 alternatives (bar 1 is the literal
            alone, the same for both orders)
  top k     the literal ranked like any other item
  pool      the intended word is among the items
Values and paired differences (ranker minus client) carry 95% intervals from a bootstrap over
sentences (train.paired_ci). The release probabilities, "none of these" included, are checked
with train.calibration_report.

  test.py --feat DIR --ranker DIR [--tool obadh-rank-features] [--out report.json]
          [--misses N --misses-out FILE.tsv]
"""
import argparse, collections, json, os, random, sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import train  # noqa: E402
from train import (SETS, VARIANTS, calibration_report, client, load, outcome, paired_ci,  # noqa: E402
                   predict, probs_linear_none, ranked_by, summarize)

train.KS = (1, 2, 3, 5)  # train.py's bars, with bar 1 (the literal alone) added
METRICS = ["bar1", "bar2", "bar3", "bar5", "top1", "top2", "top5", "pool"]
CONTEXTS = ["auto", "gold", "literal"]


def cell(words, client_outs, ranker_outs):
    """Values with intervals for both orders, and the paired difference."""
    zero = [dict.fromkeys(METRICS, 0)] * len(words)
    out = {}
    for k in METRICS:
        out[k] = {"client": paired_ci(words, zero, client_outs, k),
                  "ranker": paired_ci(words, zero, ranker_outs, k),
                  "diff": paired_ci(words, client_outs, ranker_outs, k)}
    out["rescued_bar2"] = sum(r["bar2"] and not c["bar2"] for c, r in zip(client_outs, ranker_outs))
    out["displaced_bar2"] = sum(c["bar2"] and not r["bar2"] for c, r in zip(client_outs, ranker_outs))
    return out


def ci(t):
    return f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


def dci(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True); ap.add_argument("--ranker", required=True)
    ap.add_argument("--tool", default=os.path.join(here, "..", "..", "..", "target", "release", "obadh-rank-features"))
    ap.add_argument("--out"); ap.add_argument("--misses", type=int, default=0); ap.add_argument("--misses-out")
    a = ap.parse_args()
    import lightgbm as lgb
    names = json.load(open(os.path.join(a.ranker, "names.json")))
    tool_names = json.loads(os.popen(f"{a.tool} --names").read())
    assert names == tool_names, "the ranker's inputs differ from the tool's"
    model = lgb.Booster(model_file=os.path.join(a.ranker, "ranker.txt"))
    assert model.num_feature() == len(names)
    cal = json.load(open(os.path.join(a.ranker, "calibration.json")))
    full = np.ones(len(names), dtype=np.float32)
    col = {n: i for i, n in enumerate(names)}
    train.QUERY_COL = col

    report, kept = {}, {}
    for c in CONTEXTS:
        print(f"\n## context {c}")
        for s in SETS:
            for v in VARIANTS:
                path = os.path.join(a.feat, f"{v}.{s}.{c}.aug.jsonl.gz")
                if not os.path.exists(path):
                    continue
                words = load(a.feat, v, s, c, "aug")
                assert all(w["x"].shape == (len(w["texts"]), len(names)) for w in words)
                scores = predict(model, full, words)
                client_outs = [outcome(w, r) for w, r in zip(words, client(words))]
                ranker_outs = [outcome(w, r) for w, r in zip(words, ranked_by(words, scores))]
                r = cell(words, client_outs, ranker_outs)
                sents = len({w["sid"] for w in words})
                fix = sum(w["literal"] != w["gold"] for w in words)
                pc = sum(w["prefix_correct"] for w in words) / max(1, sum(w["ctx_words"] for w in words))
                r.update({"n": len(words), "sentences": sents, "needing_fix": fix, "earlier_correct": 100 * pc,
                          "summary_client": summarize(words, client_outs),
                          "summary_ranker": summarize(words, ranker_outs)})
                report[f"{s}|{v}|{c}"] = r
                kept[(s, v, c)] = (words, scores, client_outs, ranker_outs)
                print(f"\n### {s} {v}, context {c} ({len(words):,} words, {sents:,} sentences; literal wrong"
                      f" {100 * fix / len(words):.1f}%; earlier words correct {100 * pc:.1f}%)")
                print("| metric | client bar | release ranker | ranker minus client |")
                print("|---|---|---|---|")
                for k in METRICS:
                    print(f"| {k} | {ci(r[k]['client'])} | {ci(r[k]['ranker'])} | {dci(r[k]['diff'])} |")
                print(f"\nbar 2, ranker vs client: rescued {r['rescued_bar2']}, displaced {r['displaced_bar2']}"
                      f"; over words needing a fix, bar 2 {r['summary_client']['bar2_fix']:.2f} ->"
                      f" {r['summary_ranker']['bar2_fix']:.2f}, bar 5 {r['summary_client']['bar5_fix']:.2f} ->"
                      f" {r['summary_ranker']['bar5_fix']:.2f}", flush=True)

    print("\n## calibration of the release probabilities (linear none, as the engine computes them)")
    f = {"release": lambda w, s: probs_linear_none(cal, w, s)}
    report["calibration"] = {}
    for c in ["auto", "gold"]:
        rows = [(s, v, w, sc) for (s, v, cc), (ws, scs, _, _) in kept.items() if cc == c for w, sc in zip(ws, scs)]
        slices = {"all": lambda s, v, w: True, "clean": lambda s, v, w: v == "clean",
                  "noisy": lambda s, v, w: v != "clean",
                  "banglatlit": lambda s, v, w: s == "banglatlit", "dakshina-sent": lambda s, v, w: s == "dakshina-sent",
                  "literal not in lexicon": lambda s, v, w: w["x"][0, col["literal_in_lexicon"]] == 0,
                  "pool <= 4": lambda s, v, w: len(w["texts"]) <= 4, "pool > 8": lambda s, v, w: len(w["texts"]) > 8}
        print(f"\ncontext {c}")
        print("| slice | n | NLL | Brier | top ECE | none ECE | none happened | none predicted |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, pred in slices.items():
            sel = [(w, sc) for s, v, w, sc in rows if pred(s, v, w)]
            if not sel:
                continue
            x = calibration_report([w for w, _ in sel], [sc for _, sc in sel], f)["release"]
            report["calibration"][f"{c}|{name}"] = {"n": len(sel), **x}
            print(f"| {name} | {len(sel):,} | {x['nll']:.3f} | {x['brier']:.3f} | {x['top_ece']:.3f} |"
                  f" {x['none_ece']:.3f} | {100 * x['none_rate']:.1f}% | {100 * x['none_mean_p']:.1f}% |", flush=True)

    if a.misses and a.misses_out:
        rng = random.Random(7)
        with open(a.misses_out, "w", encoding="utf-8") as g:
            g.write("set\tid\tliteral\tgold\tranker_first_alternative\tclient_first_alternative\tgold_in_pool\n")
            for s in SETS:
                words, scores, _, ranker_outs = kept[(s, "clean", "auto")]
                order = ranked_by(words, scores)
                miss = [i for i, o in enumerate(ranker_outs) if not o["bar2"]]
                for i in sorted(rng.sample(miss, min(a.misses, len(miss)))):
                    w = words[i]
                    alt = lambda ranked: next((t for t in ranked if t != w["literal"]), "")
                    g.write(f"{s}\t{w['id']}\t{w['literal']}\t{w['gold']}\t{alt(order[i])}\t{alt(w['current_bar'])}"
                            f"\t{ranker_outs[i]['pool']}\n")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
