#!/usr/bin/env python3
"""Train and compare correction rankers on engine-computed inputs (see build.py).

Dev is split by sentence (the same split for every noise variant of a sentence): 60% train,
20% select (choosing between rankers, all numbers below), 20% calibrate. Test is not read here.

Each comparison changes one thing:
  base pool (the generator's candidates; proposals off before any input is computed):
    evidence only | + typing match (channel) | + obadh-lm | + both
  augmented pool (obadh-lm proposals added): with vs without obadh-lm inputs (conditioned on
    the model's retrieval)
  end to end: today's bar vs the best base ranker vs the best augmented ranker

Metrics: the literal is always shown, so "bar k" is the literal plus the first k-1 alternatives
(k=2 iPhone with an emoji slot, 3 iPhone, 5 desktop and iPad); raw top-k ranks the literal like
any other item; an intended word missing from the items is a miss. Paired differences against
today come with 95% intervals from a bootstrap over sentences.

  train.py --feat DIR [--out DIR]
"""
import argparse, collections, gzip, hashlib, json, os
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
VARIANTS = ["clean", "c6", "s6", "s9"]
SETS = ["banglatlit", "dakshina-sent"]
CTX_BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 10**9, "8+")]
KS = (2, 3, 5)
LM_INPUTS = {"model", "known", "lp", "lift", "d_lp_literal", "d_lp_best", "lp_rank", "nc", "nc_rel", "ctx_unk_lp"}
CHANNEL_INPUTS = {"has_channel", "channel_lp", "channel_rel", "channel_rank", "nc", "nc_rel"}


def part(set_name, word_id):
    sid = word_id.split(":")[2]
    b = hashlib.sha256(f"{set_name}:{sid}".encode()).digest()[0] % 10
    return "train" if b < 6 else ("select" if b < 8 else "calib")


def load(feat_dir, variant, set_name, ctx, pool):
    path = os.path.join(feat_dir, f"{variant}.{set_name}.{ctx}.{pool}.jsonl.gz")
    out = []
    for line in gzip.open(path, "rt", encoding="utf-8"):
        d = json.loads(line)
        texts = [i["t"] for i in d["items"]]
        out.append({
            "id": d["id"], "sid": f"{set_name}:{d['id'].split(':')[2]}", "part": part(set_name, d["id"]),
            "texts": texts, "gold": d["gold"], "literal": texts[0],
            "label": np.array([t == d["gold"] for t in texts], dtype=np.int8),
            "x": np.array(d["x"], dtype=np.float32), "ctx_words": d["ctx_words"],
            "prefix_correct": d["prefix_correct"], "current_bar": d["current_bar"],
        })
    return out


def bucket(n):
    return next(name for lo, hi, name in CTX_BUCKETS if lo <= n <= hi)


def outcome(w, ranked):
    """Per-word hits for a ranked list of texts (the literal is pinned for the bar metrics)."""
    g, lit = w["gold"], w["literal"]
    pos = ranked.index(g) if g in ranked else None
    alts = [t for t in ranked if t != lit]
    apos = alts.index(g) if g in alts else None
    o = {f"top{k}": pos is not None and pos < k for k in (1, 2, 5)}
    o.update({f"bar{k}": lit == g or (apos is not None and apos < k - 1) for k in KS})
    o["pool"] = pos is not None
    o["mrr"] = 0.0 if pos is None else 1.0 / (pos + 1)
    return o


def ranked_by(words, scores):
    return [[w["texts"][i] for i in np.argsort(-s, kind="stable")] for w, s in zip(words, scores)]


def today(words):
    return [w["current_bar"] for w in words]


def summarize(words, outs):
    n = len(words)
    fix = [o for w, o in zip(words, outs) if w["literal"] != w["gold"]]
    r = {k: 100 * sum(o[k] for o in outs) / n for k in ["top1", "top2", "top5", "mrr", "pool"] + [f"bar{k}" for k in KS]}
    r.update({f"{k}_fix": 100 * sum(o[k] for o in fix) / max(1, len(fix)) for k in [f"bar{k}" for k in KS] + ["pool"]})
    by = collections.defaultdict(list)
    for w, o in zip(words, outs):
        by[bucket(w["ctx_words"])].append((w, o))
    r["ctx"] = {name: {"n": len(by[name]), **{f"bar{k}": 100 * sum(o[f"bar{k}"] for _, o in by[name]) / max(1, len(by[name])) for k in KS},
                       "fix_n": sum(w["literal"] != w["gold"] for w, _ in by[name]),
                       **{f"fix{k}": 100 * sum(o[f"bar{k}"] for w, o in by[name] if w["literal"] != w["gold"]) / max(1, sum(w["literal"] != w["gold"] for w, _ in by[name])) for k in KS}}
                for _, _, name in CTX_BUCKETS}
    r["n"] = n
    return r


def paired_ci(words, a, b, key, reps=1000, seed=7):
    """Mean difference b - a of a per-word 0/1 outcome, in points, with a 95% interval from a
    bootstrap over sentences."""
    per = collections.defaultdict(lambda: [0.0, 0])
    for w, x, y in zip(words, a, b):
        per[w["sid"]][0] += float(y[key]) - float(x[key]); per[w["sid"]][1] += 1
    d = np.array([v[0] for v in per.values()]); c = np.array([v[1] for v in per.values()])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(reps, len(d)))
    boots = d[idx].sum(1) / c[idx].sum(1)
    return 100 * d.sum() / c.sum(), 100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)


def stack(words):
    X = np.concatenate([w["x"] for w in words]); y = np.concatenate([w["label"] for w in words])
    return X, y, np.array([len(w["texts"]) for w in words])


def split_flat(words, flat):
    out, k = [], 0
    for w in words:
        n = len(w["texts"]); out.append(flat[k:k + n]); k += n
    return out


def lgb_params():
    return dict(objective="lambdarank", learning_rate=0.05, num_leaves=15, min_data_in_leaf=50,
                feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                num_threads=12, seed=7, lambdarank_truncation_level=4)


def fit(train, mask, rounds=300):
    import lightgbm as lgb
    X, y, g = stack([w for w in train if w["label"].any()])
    return lgb.train(lgb_params(), lgb.Dataset(X * mask, y, group=g), rounds)


def predict(model, mask, words, rounds=None):
    X = np.concatenate([w["x"] for w in words]) * mask
    return split_flat(words, model.predict(X, num_iteration=rounds))


def table(title, rows):
    cols = ["bar2", "bar3", "bar5", "top1", "top2", "top5", "pool", "bar2_fix", "bar5_fix", "pool_fix"]
    print(f"\n## {title}")
    print(f"{'':34}" + "".join(f"{c:>9}" for c in cols))
    for name, r in rows:
        print(f"{name:34}" + "".join(f"{r[c]:9.2f}" for c in cols))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--feat", required=True)
    ap.add_argument("--out"); a = ap.parse_args()
    names = json.loads(os.popen(os.path.join(here, "..", "..", "..", "target", "release",
                                             "obadh-rank-features") + " --names").read())

    def mask(drop):
        return np.array([0 if n in drop else 1 for n in names], dtype=np.float32)
    full = mask(set())
    data = {}
    for v in VARIANTS:
        for s in SETS:
            for c in ["auto", "gold"] + (["literal"] if v == "clean" else []):
                for p in ["base", "aug"]:
                    data[(v, s, c, p)] = load(a.feat, v, s, c, p)
    train = {p: [w for (v, s, c, pp), ws in data.items() if pp == p and c in ("auto", "gold")
                 for w in ws if w["part"] == "train"] for p in ["base", "aug"]}
    print(f"train words: base {len(train['base'])}, aug {len(train['aug'])} (auto + gold contexts); inputs {len(names)}", flush=True)

    specs = {  # name: (pool, mask)
        "base: evidence only": ("base", mask(LM_INPUTS | CHANNEL_INPUTS)),
        "base: + typing match": ("base", mask(LM_INPUTS)),
        "base: + obadh-lm": ("base", mask(CHANNEL_INPUTS)),
        "base: + both": ("base", full),
        "aug: without obadh-lm inputs": ("aug", mask(LM_INPUTS)),
        "aug: + both": ("aug", full),
    }
    models = {}
    for name, (pool, m) in specs.items():
        models[name] = fit(train[pool], m)
        print(f"trained {name}", flush=True)

    report, outcomes = {}, {}
    for c in ["auto", "gold", "literal"]:
        for s in SETS:
            for v in VARIANTS:
                if (v, s, c, "base") not in data:
                    continue
                base = [w for w in data[(v, s, c, "base")] if w["part"] == "select"]
                aug = [w for w in data[(v, s, c, "aug")] if w["part"] == "select"]
                assert [w["id"] for w in base] == [w["id"] for w in aug]
                outs = {"today": [outcome(w, r) for w, r in zip(base, today(base))]}
                for name, (pool, m) in specs.items():
                    ws = base if pool == "base" else aug
                    outs[name] = [outcome(w, r) for w, r in zip(ws, ranked_by(ws, predict(models[name], m, ws)))]
                key = f"{s}|{v}|{c}"
                rows = [(name, summarize(base, o)) for name, o in outs.items()]
                report[key] = {"systems": dict(rows)}
                pc = sum(w["prefix_correct"] for w in base) / max(1, sum(w["ctx_words"] for w in base))
                table(f"{s} {v}, context {c} (select n={len(base)}; earlier words correct {100 * pc:.1f}%)", rows)
                deltas = {}
                for name in ["base: + both", "aug: + both"]:
                    for k in ("bar2", "bar5"):
                        deltas[f"{name}|{k}"] = paired_ci(base, outs["today"], outs[name], k)
                for name, k in [("base: + both", "bar2"), ("aug: + both", "bar2")]:
                    deltas[f"{name} vs base: + typing match|{k}"] = paired_ci(base, outs["base: + typing match"], outs[name], k)
                report[key]["deltas"] = deltas
                print("paired vs today (points, 95% CI by sentence): " + "; ".join(
                    f"{n} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for n, (d, lo, hi) in deltas.items()))
                b, g = outs["base: + both"], outs["aug: + both"]
                rescued = sum((not x["bar2"]) and y["bar2"] for x, y in zip(b, g))
                displaced = sum(x["bar2"] and not y["bar2"] for x, y in zip(b, g))
                print(f"proposals end to end (bar2): rescued {rescued}, displaced {displaced}")
                report[key]["rescued_bar2"], report[key]["displaced_bar2"] = rescued, displaced
                outcomes[key] = (base, outs)

    for c in ["auto", "gold"]:
        for v in ["clean", "s6"]:
            print(f"\n## by words before, context {c}, {v}: bar2 / bar5 over words needing a fix (all words in brackets)")
            for s in SETS:
                r = report[f"{s}|{v}|{c}"]["systems"]
                for name in ["today", "base: + typing match", "base: + both", "aug: + both"]:
                    print(f"{s:14} {name:24} " + "  ".join(
                        f"{k}: {x['fix2']:5.1f}/{x['fix5']:5.1f} ({x['bar2']:5.1f})" for k, x in r[name]["ctx"].items()))
                print(f"{'':14} {'n (needing a fix)':24} " + "  ".join(f"{k}: {x['n']} ({x['fix_n']})" for k, x in r["today"]["ctx"].items()))
            for s in SETS:
                base, outs = outcomes[f"{s}|{v}|{c}"]
                line = []
                for _, _, name in CTX_BUCKETS:
                    sel = [i for i, w in enumerate(base) if bucket(w["ctx_words"]) == name]
                    ws = [base[i] for i in sel]
                    d, lo, hi = paired_ci(ws, [outs["base: + typing match"][i] for i in sel], [outs["base: + both"][i] for i in sel], "bar2")
                    line.append(f"{name}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
                print(f"{s:14} obadh-lm's own gain (both vs typing match), bar2: " + "  ".join(line))

    print("\n## tree count (aug: + both, clean auto): bar2 / bar5")
    m = models["aug: + both"]
    for s in SETS:
        ws = [w for w in data[("clean", s, "auto", "aug")] if w["part"] == "select"]
        cells = []
        for rounds in (50, 100, 200, 300):
            o = [outcome(w, r) for w, r in zip(ws, ranked_by(ws, predict(m, full, ws, rounds)))]
            cells.append(f"{rounds}: {100 * np.mean([x['bar2'] for x in o]):.2f}/{100 * np.mean([x['bar5'] for x in o]):.2f}")
        print(f"{s:14} " + "  ".join(cells))
    imp = m.feature_importance("gain"); tot = imp.sum()
    print("\n## aug: + both, gain share: " + ", ".join(f"{names[i]} {100 * imp[i] / tot:.1f}" for i in np.argsort(-imp)[:18]))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1, default=float)
        for name, model in models.items():
            model.save_model(os.path.join(a.out, name.replace(": ", "-").replace(" ", "_").replace("+", "plus") + ".txt"))


if __name__ == "__main__":
    main()
