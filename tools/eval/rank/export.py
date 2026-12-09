#!/usr/bin/env python3
"""Export a trained LightGBM ranker for obadh-rank-pack, with golden scores to check it against.

  export.py --lgb MODEL.txt --names NAMES.json --feature-version 3 --out trees.json
            [--trees N] [--golden FEAT.jsonl.gz --golden-out golden.jsonl
             [--calibration calibration.json]]

Every number is written as the bits of a double, since JSON numbers do not carry doubles
exactly. Only what the engine evaluates is accepted: numerical "<=" splits, no categorical
splits, and no split that treats zero as missing (the inputs never hold NaN, so the NaN branch
direction never matters). With a calibration, each golden query also carries the probability of
"none of these", computed as the engine does: in double precision from the single-precision
parameters the artifact stores.
"""
import argparse, gzip, json, struct

import numpy as np


def bits(v):
    return struct.unpack("<Q", struct.pack("<d", float(v)))[0]


def flatten(node, out):
    i = len(out)
    out.append(None)
    if "leaf_value" in node:
        out[i] = {"v": bits(node["leaf_value"])}
        return i
    if node["decision_type"] != "<=" or node.get("missing_type") == "Zero":
        raise SystemExit(f"unsupported split: {node['decision_type']} missing {node.get('missing_type')}")
    left = flatten(node["left_child"], out)
    right = flatten(node["right_child"], out)
    out[i] = {"f": node["split_feature"], "t": bits(node["threshold"]), "l": left, "r": right}
    return i


def none_probability(cal, names, x, s):
    f32 = lambda v: float(np.float32(v))
    t = f32(cal["temperature"])
    none = f32(cal["none"])
    for k in sorted(cal.get("none_terms", {}), key=names.index):
        none += f32(cal["none_terms"][k]) * float(x[0, names.index(k)])
    z = np.append(np.asarray(s, dtype=np.float64) / t, none)
    top = z.max()
    e = np.exp(z - top)
    return float(e[-1] / e.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lgb", required=True); ap.add_argument("--names", required=True)
    ap.add_argument("--feature-version", type=int, required=True)
    ap.add_argument("--trees", type=int, help="keep the first N trees")
    ap.add_argument("--out", required=True)
    ap.add_argument("--golden"); ap.add_argument("--golden-out"); ap.add_argument("--golden-limit", type=int, default=2000)
    ap.add_argument("--calibration")
    a = ap.parse_args()
    import lightgbm as lgb
    booster = lgb.Booster(model_file=a.lgb)
    dump = booster.dump_model(num_iteration=a.trees)
    names = json.load(open(a.names))
    if dump["num_class"] != 1 or dump.get("average_output"):
        raise SystemExit("not a single-output ranker")
    if dump["max_feature_idx"] != len(names) - 1:
        raise SystemExit("input count differs")
    trees = []
    for t in dump["tree_info"]:
        if t.get("num_cat", 0):
            raise SystemExit("categorical splits are not supported")
        nodes = []
        flatten(t["tree_structure"], nodes)
        trees.append(nodes)
    json.dump({"feature_version": a.feature_version, "features": names, "trees": trees}, open(a.out, "w"))
    print(f"{a.out}: {len(trees)} trees, {sum(map(len, trees))} nodes")
    cal = json.load(open(a.calibration)) if a.calibration else None
    if a.golden:
        n = 0
        with open(a.golden_out, "w") as f:
            for line in gzip.open(a.golden, "rt", encoding="utf-8"):
                d = json.loads(line)
                x = np.array(d["x"], dtype=np.float32)
                s = booster.predict(x, num_iteration=a.trees)
                line = {"x": [[float(v) for v in row] for row in x], "s": [bits(v) for v in s]}
                if cal:
                    line["none"] = none_probability(cal, names, x, s)
                f.write(json.dumps(line) + "\n")
                n += 1
                if n >= a.golden_limit:
                    break
        print(f"{a.golden_out}: {n} queries")


if __name__ == "__main__":
    main()
