#!/usr/bin/env python3
"""Train and compare correction rankers on engine-computed inputs (see build.py).

Dev is split by sentence (the same split for every noise variant of a sentence): 60% train,
20% select (choosing between models), 20% calibrate. The test split is not read here.

Reported for each ordering, on the select part:
  raw      the literal competes once; top-1, top-2, top-5, MRR over the eligible items; an
           intended word missing from the items is a miss; the pool ceiling beside them
  bar k    the literal is always shown, plus the first k-1 alternatives: k=2 is the iPhone bar
           with an emoji slot, k=3 the iPhone bar without, k=5 desktop and iPad
  split    words whose literal is already right / words that need a correction
  context  bar results by the number of words committed before the word in its sentence

  train.py --feat DIR [--out DIR]
"""
import argparse, collections, gzip, hashlib, json, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "romanization"))
from score import client_bar, norm  # noqa: E402

VARIANTS = ["clean", "c6", "s6", "s9"]
SETS = ["banglatlit", "dakshina-sent"]
CTX_BUCKETS = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 10**9, "8+")]


def part(set_name, word_id):
    sid = word_id.split(":")[2]
    b = hashlib.sha256(f"{set_name}:{sid}".encode()).digest()[0] % 10
    return "train" if b < 6 else ("select" if b < 8 else "calib")


def load(feat_dir, variant, set_name, ctx):
    path = os.path.join(feat_dir, f"{variant}.{set_name}.{ctx}.jsonl.gz")
    words = []
    for line in gzip.open(path, "rt", encoding="utf-8"):
        d = json.loads(line)
        texts = [norm(i["t"]) for i in d["items"]]
        words.append({
            "id": d["id"], "set": set_name, "variant": variant, "ctx": ctx,
            "part": part(set_name, d["id"]), "texts": texts,
            "label": np.array([t == d["gold"] for t in texts], dtype=np.int8),
            "prop": np.array([bool(i.get("p")) for i in d["items"]]),
            "x": np.array(d["x"], dtype=np.float32), "gold": d["gold"],
            "ctx_words": d["ctx_words"], "current_alt": d["current_alt"],
        })
    return words


def evaluate(words, scores):
    """scores: one array per word (higher is better)."""
    m = collections.Counter()
    by_ctx = collections.Counter()
    for w, s in zip(words, scores):
        order = np.argsort(-s, kind="stable")
        ranked = [w["texts"][i] for i in order]
        g = w["gold"]
        pos = ranked.index(g) if g in ranked else None
        lit_ok = w["texts"][0] == g
        alts = [t for t in ranked if t != w["texts"][0]]
        apos = alts.index(g) if g in alts else None
        key = "ok" if lit_ok else "fix"
        m["n"] += 1; m["n_" + key] += 1
        for k in (1, 2, 5):
            m[f"top{k}"] += pos is not None and pos < k
        m["mrr"] += 0 if pos is None else 1 / (pos + 1)
        m["pool"] += pos is not None
        m["pool_" + key] += pos is not None
        bar = {k: lit_ok or (apos is not None and apos < k - 1) for k in (2, 3, 5)}
        for k, hit in bar.items():
            m[f"bar{k}"] += hit; m[f"bar{k}_{key}"] += hit
        for lo, hi, name in CTX_BUCKETS:
            if lo <= w["ctx_words"] <= hi:
                by_ctx["n_" + name] += 1; by_ctx["fixn_" + name] += not lit_ok
                for k, hit in bar.items():
                    by_ctx[f"bar{k}_" + name] += hit
                    by_ctx[f"fix{k}_" + name] += (not lit_ok) and hit
    n = m["n"]
    out = {k: 100 * m[k] / n for k in ["top1", "top2", "top5", "mrr", "pool", "bar2", "bar3", "bar5"]}
    for k in (2, 3, 5):
        out[f"bar{k}_fix"] = 100 * m[f"bar{k}_fix"] / max(1, m["n_fix"])
    out["pool_fix"] = 100 * m["pool_fix"] / max(1, m["n_fix"])
    out["ctx"] = {name: {"n": by_ctx["n_" + name], "n_fix": by_ctx["fixn_" + name],
                         **{f"bar{k}": 100 * by_ctx[f"bar{k}_" + name] / max(1, by_ctx["n_" + name]) for k in (2, 3, 5)},
                         **{f"fix{k}": 100 * by_ctx[f"fix{k}_" + name] / max(1, by_ctx["fixn_" + name]) for k in (2, 3, 5)}}
                  for _, _, name in CTX_BUCKETS}
    out["n"] = n
    return out


def current_scores(words):
    """Today's bar order: the first alternative is the client's, then the generator's order."""
    out = []
    for w in words:
        s = -np.arange(len(w["texts"]), dtype=np.float32)
        s[0] = 1.0  # literal first, as pinned in today's bar
        if w["current_alt"] in w["texts"]:
            s[w["texts"].index(w["current_alt"])] = 0.5
        out.append(s)
    return out


def stack(words):
    X = np.concatenate([w["x"] for w in words]); y = np.concatenate([w["label"] for w in words])
    groups = np.array([len(w["texts"]) for w in words])
    return X, y, groups


def split_scores(words, flat):
    out, k = [], 0
    for w in words:
        n = len(w["texts"]); out.append(flat[k:k + n]); k += n
    return out


def fit_lgb(train, objective, **kw):
    import lightgbm as lgb
    X, y, g = stack([w for w in train if w["label"].any()])
    params = dict(objective=objective, learning_rate=0.05, num_leaves=kw.get("leaves", 15),
                  min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, verbose=-1, num_threads=12, seed=7)
    if objective == "lambdarank":
        params.update(lambdarank_truncation_level=4, eval_at=[1, 2])
    ds = lgb.Dataset(X, y, group=g if objective == "lambdarank" else None)
    return lgb.train(params, ds, num_boost_round=kw.get("rounds", 300))


def fit_linear(train, mask=None):
    """Listwise softmax (conditional logit) over each word's items, L2-regularized."""
    from scipy.optimize import minimize
    ws = [w for w in train if w["label"].any()]
    X, y, g = stack(ws)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    if mask is not None:
        Z = Z * mask
    starts = np.concatenate([[0], np.cumsum(g)[:-1]])
    gid = np.repeat(np.arange(len(g)), g)

    pos = y == 1
    lam = 1e-3

    def f(theta):
        s = Z @ theta
        mx = np.maximum.reduceat(s, starts)
        e = np.exp(s - mx[gid])
        den = np.add.reduceat(e, starts)
        ep = np.where(pos, e, 0.0)
        den_pos = np.add.reduceat(ep, starts)
        loss = -(np.log(den_pos) - np.log(den)).mean() + lam * theta @ theta
        # d/ds_i of -(log sum_pos e^s - log sum e^s) = p_i - q_i, q_i the share among positives
        coef = e / den[gid] - ep / den_pos[gid]
        grad = (coef @ Z) / len(g) + 2 * lam * theta
        return loss, grad
    r = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return lambda X: ((X - mu) / sd * (1 if mask is None else mask)) @ r.x


def table(rows):
    cols = ["top1", "top2", "top5", "mrr", "pool", "bar2", "bar3", "bar5", "bar2_fix", "bar3_fix", "bar5_fix", "pool_fix"]
    print(f"{'':30}" + "".join(f"{c:>9}" for c in cols))
    for name, r in rows:
        print(f"{name:30}" + "".join(f"{r[c]:9.2f}" for c in cols))


MODEL_INPUTS = {"model", "known", "lp", "lift", "d_lp_literal", "d_lp_best", "lp_rank", "nc", "nc_rel"}
CHANNEL_INPUTS = {"has_channel", "channel_lp", "channel_rel", "channel_rank", "nc", "nc_rel"}
V1_INPUTS_END = "ctx_words"  # inputs after this one arrived in version 2


def drop_proposed(words):
    out = []
    for w in words:
        keep = ~w["prop"]
        if keep.all():
            out.append(w); continue
        out.append({**w, "texts": [t for t, k in zip(w["texts"], keep) if k], "label": w["label"][keep],
                    "x": w["x"][keep], "prop": w["prop"][keep]})
    return out


def lgb_params():
    return dict(objective="lambdarank", learning_rate=0.05, num_leaves=15, min_data_in_leaf=50,
                feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1,
                num_threads=12, seed=7, lambdarank_truncation_level=4)


def main():
    import lightgbm as lgb
    ap = argparse.ArgumentParser(); ap.add_argument("--feat", required=True)
    ap.add_argument("--out"); a = ap.parse_args()
    names = json.loads(os.popen(os.path.join(here, "..", "..", "..", "target", "release",
                                             "obadh-rank-features") + " --names").read())
    data = {(v, s, c): load(a.feat, v, s, c) for v in VARIANTS for s in SETS for c in ["default", "gold"]}
    train = [w for ws in data.values() for w in ws if w["part"] == "train"]
    print(f"train words {len(train)} (both contexts), inputs {len(names)}", flush=True)

    def mask(drop):
        return np.array([0 if n in drop else 1 for n in names], dtype=np.float32)
    v1 = names.index(V1_INPUTS_END) + 1
    m_v1 = np.array([1] * v1 + [0] * (len(names) - v1), dtype=np.float32)
    # (name, input mask, drop the model's proposals, kind)
    specs = [
        ("full ranker", None, False, "gbt"),
        ("without obadh-lm", mask(MODEL_INPUTS), True, "gbt"),
        ("without typing-match scores", mask(CHANNEL_INPUTS), False, "gbt"),
        ("earlier version (v1 inputs)", m_v1, True, "gbt"),
        ("weighted sum, everything", None, False, "linear"),
    ]
    models = {}
    for name, m, drop, kind in specs:
        tr = drop_proposed(train) if drop else train
        if kind == "gbt":
            X, y, g = stack([w for w in tr if w["label"].any()])
            booster = lgb.train(lgb_params(), lgb.Dataset(X if m is None else X * m, y, group=g), 300)
            models[name] = (booster, m, drop)
        else:
            models[name] = (fit_linear(tr, m), m, drop)
        print(f"trained {name}", flush=True)
    i_lp, i_known = names.index("lp"), names.index("known")

    def scores_of(name, words):
        if name == "today":
            ws = drop_proposed(words)
            return ws, current_scores(ws)
        if name == "obadh-lm alone":
            ws = drop_proposed(words)
            return ws, [np.where(w["x"][:, i_known] > 0, w["x"][:, i_lp], -100.0) for w in ws]
        model, m, drop = models[name]
        ws = drop_proposed(words) if drop else words
        X = np.concatenate([w["x"] for w in ws])
        if m is not None:
            X = X * m
        flat = model.predict(X) if hasattr(model, "predict") else model(X)
        return ws, split_scores(ws, flat)

    order = ["today", "obadh-lm alone"] + [n for n, *_ in specs]
    report = {}
    for ctx in ["default", "gold"]:
        for s in SETS:
            for v in VARIANTS:
                ws = [w for w in data[(v, s, ctx)] if w["part"] == "select"]
                print(f"\n## {s} {v}, context {ctx} (select part, n={len(ws)})")
                rows = []
                for name in order:
                    sub, sc = scores_of(name, ws)
                    rows.append((name, evaluate(sub, sc)))
                table(rows)
                report[f"{s}|{v}|{ctx}"] = dict(rows)
    for v in ["clean", "s6"]:
        for ctx in ["default", "gold"]:
            print(f"\n## by words before, context {ctx}, {v}: bar2 / bar3 / bar5 over words needing a fix")
            for s in SETS:
                r = report[f"{s}|{v}|{ctx}"]
                for name in ["today", "without obadh-lm", "full ranker"]:
                    print(f"{s:14} {name:28} " + "  ".join(
                        f"{k}: {c['fix2']:5.1f}/{c['fix3']:5.1f}/{c['fix5']:5.1f}" for k, c in r[name]["ctx"].items()))
                print(f"{'':14} {'n needing a fix':28} " + "  ".join(f"{k}: {c['n_fix']}" for k, c in r["today"]["ctx"].items()))
    full = models["full ranker"][0]
    imp = full.feature_importance("gain"); tot = imp.sum()
    print("\n## full ranker gain share")
    print(", ".join(f"{names[i]} {100 * imp[i] / tot:.1f}" for i in np.argsort(-imp)[:18]))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1)
        full.save_model(os.path.join(a.out, "full-ranker.txt"))


if __name__ == "__main__":
    main()
