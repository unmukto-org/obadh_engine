#!/usr/bin/env python3
"""Train and compare correction rankers on engine-computed inputs (see build.py).

Dev is split by sentence (the same split for every noise variant of a sentence): 60% train,
20% select (choosing between rankers, all numbers below), 20% calibrate. Test is not read here.

Each comparison changes one thing:
  base pool (the generator's candidates; proposals off before any input is computed):
    evidence only | + typing match (channel) | + obadh-lm | + both
  augmented pool (obadh-lm proposals added): with vs without obadh-lm inputs (conditioned on
    the model's retrieval)
  end to end: the client bar (the apps' order over the generator's list) vs the best base
    ranker vs the best augmented ranker

Metrics: the literal is always shown, so "bar k" is the literal plus the first k-1 alternatives
(k=2 iPhone with an emoji slot, 3 iPhone, 5 desktop and iPad); raw top-k ranks the literal like
any other item; an intended word missing from the items is a miss. Paired differences against
the client bar come with 95% intervals from a bootstrap over sentences.

  train.py --feat DIR [--out DIR]
  train.py --feat DIR --final ROUNDS --out DIR   # the release ranker: augmented pool, every
                                                 # input, trained on train + select; calibrated
                                                 # (linear none) on calib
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


def client(words):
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


def fit(train, mask, names, rounds=300):
    import lightgbm as lgb
    X, y, g = stack([w for w in train if w["label"].any()])
    return lgb.train(lgb_params(), lgb.Dataset(X * mask, y, group=g, feature_name=names), rounds)


# Calibration: turn one query's scores into probabilities for each item and for "none of these".
QUERY_INPUTS = ["n_items", "roman_len", "literal_in_lexicon", "ctx_words", "ctx_unk_lp"]
QUERY_COL = {}


def query_features(w, s, col):
    top = np.sort(s)[::-1]
    x = w["x"]
    return np.array([1.0, top[0], top[0] - top[1] if len(top) > 1 else 0.0, np.log(len(s)),
                     x[:, col["has_channel"]].mean(), x[:, col["known"]].mean()]
                    + [x[0, col[n]] for n in QUERY_INPUTS], dtype=np.float64)


def target(w):
    hits = np.flatnonzero(w["label"])
    return int(hits[0]) if len(hits) else len(w["texts"])


def probs_constant(params, s):
    t, b = params
    z = np.append(s / t, b); z -= z.max(); e = np.exp(z)
    return e / e.sum()


def probs_two_part(params, s, q):
    t, w = params[0], params[1:]
    p_in = 1 / (1 + np.exp(-np.clip(q @ w, -30, 30)))
    z = s / t; z -= z.max(); e = np.exp(z)
    return np.append(p_in * e / e.sum(), 1 - p_in)


def fit_linear_none(words, scores, col):
    """The release calibration: a temperature, and a score for "none of these" linear in the
    query inputs (QUERY_INPUTS, read from the first item, as the engine does). Fitted in
    standardized inputs and returned in raw ones: {"temperature", "none", "none_terms"}."""
    from scipy.optimize import minimize
    width = max(len(s) for s in scores)
    S = np.full((len(words), width), -np.inf)
    for i, s in enumerate(scores):
        S[i, :len(s)] = s
    t = np.array([target(w) if target(w) < len(w["texts"]) else width for w in words])
    qc = [col[k] for k in QUERY_INPUTS]
    assert all((w["x"][:, qc] == w["x"][0, qc]).all() for w in words), "query inputs differ by item"
    Q = np.array([w["x"][0, qc] for w in words], dtype=np.float64)
    mu, sd = Q.mean(0), Q.std(0); sd[sd == 0] = 1
    Z = (Q - mu) / sd

    def nll(p):
        z = np.concatenate([S / p[0], (p[1] + Z @ p[2:])[:, None]], 1)
        m = z.max(1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(z - m).sum(1))
        return -np.mean(z[np.arange(len(t)), t] - lse)
    p = minimize(nll, [1.0, 0.0] + [0.0] * len(QUERY_INPUTS), method="L-BFGS-B",
                 bounds=[(0.05, 20.0)] + [(None, None)] * (1 + len(QUERY_INPUTS))).x
    w = p[2:] / sd
    return {"temperature": float(p[0]), "none": float(p[1] - w @ mu),
            "none_terms": {k: float(v) for k, v in zip(QUERY_INPUTS, w)}}


def probs_linear_none(cal, w, s):
    none = cal["none"] + sum(v * float(w["x"][0, QUERY_COL[k]]) for k, v in cal["none_terms"].items())
    z = np.append(s / cal["temperature"], none); z -= z.max(); e = np.exp(z)
    return e / e.sum()


def fit_calibrators(words, scores, col):
    """The release calibration (linear none) and two to compare it with: a constant score for
    none, and a two-part gate (a logistic "in the list" over query features, then a softmax)."""
    from scipy.optimize import minimize
    global QUERY_COL
    QUERY_COL = col
    ts = [target(w) for w in words]
    qs = [query_features(w, s, col) for w, s in zip(words, scores)]
    mu = np.mean(qs, 0); sd = np.std(qs, 0); mu[0], sd[0] = 0, 1; sd[sd == 0] = 1
    qs = [(q - mu) / sd for q in qs]

    def nll_constant(p):
        if p[0] <= 0.01:
            return 1e9
        return -np.mean([np.log(max(probs_constant(p, s)[t], 1e-12)) for s, t in zip(scores, ts)])
    const = minimize(nll_constant, [1.0, 0.0], method="Nelder-Mead").x

    def nll_two(p):
        if p[0] <= 0.01:
            return 1e9
        return -np.mean([np.log(max(probs_two_part(p, s, q)[t], 1e-12)) for s, q, t in zip(scores, qs, ts)])
    two = minimize(nll_two, np.concatenate([[1.0], np.zeros(len(qs[0]))]), method="L-BFGS-B").x
    linear = fit_linear_none(words, scores, col)
    return {"linear none": lambda w, s: probs_linear_none(linear, w, s),
            "constant": lambda w, s: probs_constant(const, s),
            "two-part": lambda w, s: probs_two_part(two, s, (query_features(w, s, col) - mu) / sd)}, \
        {"linear none": linear, "constant": [float(v) for v in const], "two-part": [float(v) for v in two]}


def calibration_report(words, scores, calibrators):
    """NLL, Brier, and reliability of the top item and of "none", per calibrator."""
    out = {}
    for name, f in calibrators.items():
        nll, brier, top, none = [], [], [], []
        for w, s in zip(words, scores):
            p = f(w, s); t = target(w)
            onehot = np.zeros(len(p)); onehot[t] = 1
            nll.append(-np.log(max(p[t], 1e-12))); brier.append(((p - onehot) ** 2).sum())
            i = int(np.argmax(p[:-1])); top.append((p[i], i == t)); none.append((p[-1], t == len(p) - 1))

        def ece(pairs, bins=10):
            pairs = np.array(pairs, dtype=np.float64); e = 0.0; rows = []
            for k in range(bins):
                m = (pairs[:, 0] >= k / bins) & (pairs[:, 0] < (k + 1) / bins + (k == bins - 1))
                if m.any():
                    conf, acc = pairs[m, 0].mean(), pairs[m, 1].mean()
                    e += m.mean() * abs(conf - acc); rows.append((k, int(m.sum()), conf, acc))
            return e, rows
        out[name] = {"nll": float(np.mean(nll)), "brier": float(np.mean(brier)),
                     "top_ece": ece(top)[0], "none_ece": ece(none)[0], "top_bins": ece(top)[1], "none_bins": ece(none)[1],
                     "none_rate": float(np.mean([x[1] for x in none])), "none_mean_p": float(np.mean([x[0] for x in none]))}
    return out


def predict(model, mask, words, rounds=None):
    X = np.concatenate([w["x"] for w in words]) * mask
    return split_flat(words, model.predict(X, num_iteration=rounds))


def table(title, rows):
    cols = ["bar2", "bar3", "bar5", "top1", "top2", "top5", "pool", "bar2_fix", "bar5_fix", "pool_fix"]
    print(f"\n## {title}")
    print(f"{'':34}" + "".join(f"{c:>9}" for c in cols))
    for name, r in rows:
        print(f"{name:34}" + "".join(f"{r[c]:9.2f}" for c in cols))


def final(a, data, names, full):
    """Train the release ranker (augmented pool, every input) on train + select, calibrate it on
    the calibration part, and save the model and its calibration."""
    fit_on = [w for (v, s, c, p), ws in data.items() if p == "aug" and c in ("auto", "gold")
              for w in ws if w["part"] in ("train", "select")]
    model = fit(fit_on, full, names, a.final)
    col = {n: i for i, n in enumerate(names)}
    calib = [w for (v, s, c, p), ws in data.items() if p == "aug" and c == "auto" for w in ws if w["part"] == "calib"]
    cal = fit_linear_none(calib, predict(model, full, calib), col)
    os.makedirs(a.out, exist_ok=True)
    model.save_model(os.path.join(a.out, "ranker.txt"))
    json.dump(names, open(os.path.join(a.out, "names.json"), "w"))
    json.dump({"rounds": a.final, "trained_on": len(fit_on), "calibrated_on": len(calib), **cal},
              open(os.path.join(a.out, "calibration.json"), "w"), indent=1)
    print(f"final: {a.final} trees on {len(fit_on)} words; calibration {json.dumps(cal)}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--feat", required=True)
    ap.add_argument("--out"); ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--final", type=int, metavar="ROUNDS")
    a = ap.parse_args()
    variants = a.variants.split(",")
    names = json.loads(os.popen(os.path.join(here, "..", "..", "..", "target", "release",
                                             "obadh-rank-features") + " --names").read())

    def mask(drop):
        return np.array([0 if n in drop else 1 for n in names], dtype=np.float32)
    full = mask(set())
    data = {}
    for v in variants:
        for s in SETS:
            for c in ["auto", "gold"] + (["literal"] if v == "clean" else []):
                for p in ["base", "aug"]:
                    data[(v, s, c, p)] = load(a.feat, v, s, c, p)
    if a.final:
        return final(a, data, names, full)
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
        models[name] = fit(train[pool], m, names)
        print(f"trained {name}", flush=True)

    report, outcomes = {}, {}
    for c in ["auto", "gold", "literal"]:
        for s in SETS:
            for v in variants:
                if (v, s, c, "base") not in data:
                    continue
                base = [w for w in data[(v, s, c, "base")] if w["part"] == "select"]
                aug = [w for w in data[(v, s, c, "aug")] if w["part"] == "select"]
                assert [w["id"] for w in base] == [w["id"] for w in aug]
                outs = {"client": [outcome(w, r) for w, r in zip(base, client(base))]}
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
                        deltas[f"{name}|{k}"] = paired_ci(base, outs["client"], outs[name], k)
                for name, k in [("base: + both", "bar2"), ("aug: + both", "bar2")]:
                    deltas[f"{name} vs base: + typing match|{k}"] = paired_ci(base, outs["base: + typing match"], outs[name], k)
                report[key]["deltas"] = deltas
                print("paired vs the client bar (points, 95% CI by sentence): " + "; ".join(
                    f"{n} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]" for n, (d, lo, hi) in deltas.items()))
                b, g = outs["base: + both"], outs["aug: + both"]
                rescued = sum((not x["bar2"]) and y["bar2"] for x, y in zip(b, g))
                displaced = sum(x["bar2"] and not y["bar2"] for x, y in zip(b, g))
                print(f"proposals end to end (bar2): rescued {rescued}, displaced {displaced}")
                report[key]["rescued_bar2"], report[key]["displaced_bar2"] = rescued, displaced
                outcomes[key] = (base, outs)

    for c in ["auto", "gold"]:
        for v in [x for x in ("clean", "s6") if x in variants]:
            print(f"\n## by words before, context {c}, {v}: bar2 / bar5 over words needing a fix (all words in brackets)")
            for s in SETS:
                r = report[f"{s}|{v}|{c}"]["systems"]
                for name in ["client", "base: + typing match", "base: + both", "aug: + both"]:
                    print(f"{s:14} {name:24} " + "  ".join(
                        f"{k}: {x['fix2']:5.1f}/{x['fix5']:5.1f} ({x['bar2']:5.1f})" for k, x in r[name]["ctx"].items()))
                print(f"{'':14} {'n (needing a fix)':24} " + "  ".join(f"{k}: {x['n']} ({x['fix_n']})" for k, x in r["client"]["ctx"].items()))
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
    print("\n## calibration of aug: + both (fitted on the calibration part, auto contexts, every variant;"
          " reported on the select part)")
    col = {n: i for i, n in enumerate(names)}
    calib = [w for (v, s, c, p), ws in data.items() if p == "aug" and c == "auto" for w in ws if w["part"] == "calib"]
    cal_s = predict(m, full, calib)
    cals, params = fit_calibrators(calib, cal_s, col)
    print(f"linear none: {json.dumps(params['linear none'])}; constant: T {params['constant'][0]:.3f},"
          f" none {params['constant'][1]:.3f}; two-part: T {params['two-part'][0]:.3f}")
    report["calibration"] = {"params": params}
    slices = {"all": lambda v, w: True, "clean": lambda v, w: v == "clean", "noisy": lambda v, w: v != "clean",
              "literal not in lexicon": lambda v, w: w["x"][0, col["literal_in_lexicon"]] == 0,
              "pool <= 4": lambda v, w: len(w["texts"]) <= 4, "pool > 8": lambda v, w: len(w["texts"]) > 8}
    sel_all = [(v, w) for (v, s, c, p), ws in data.items() if p == "aug" and c == "auto" for w in ws if w["part"] == "select"]
    sel_scores = predict(m, full, [w for _, w in sel_all])
    for sname, pred in slices.items():
        idx = [i for i, (v, w) in enumerate(sel_all) if pred(v, w)]
        if not idx:
            continue
        r = calibration_report([sel_all[i][1] for i in idx], [sel_scores[i] for i in idx], cals)
        report["calibration"][sname] = r
        print(f"{sname:24} n={len(idx):6}  " + "  ".join(
            f"{k}: nll {x['nll']:.3f} brier {x['brier']:.3f} top-ece {x['top_ece']:.3f} none-ece {x['none_ece']:.3f}"
            f" (none {100 * x['none_rate']:.1f}% vs p {100 * x['none_mean_p']:.1f}%)" for k, x in r.items()))
    imp = m.feature_importance("gain"); tot = imp.sum()
    print("\n## aug: + both, gain share: " + ", ".join(f"{names[i]} {100 * imp[i] / tot:.1f}" for i in np.argsort(-imp)[:18]))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1, default=float)
        for name, model in models.items():
            model.save_model(os.path.join(a.out, name.replace(": ", "-").replace(" ", "_").replace("+", "plus") + ".txt"))


if __name__ == "__main__":
    main()
