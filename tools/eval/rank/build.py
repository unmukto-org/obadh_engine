#!/usr/bin/env python3
"""Ranking inputs for every word of a romanization run, computed by the engine.

For each word, the committed text before it is rebuilt from the same sentence under one of two
policies, and the engine's `obadh-rank-features` scores every candidate in that context:

  default  the user never taps: each earlier word is what the app commits by default (the exact
           loanword when the generator has one, else the literal). The realistic floor.
  gold     every earlier word is the intended word: the user fixed everything. The ceiling.

  build.py --run DIR --set NAME --ctx default|gold --model obadh-lm.obnlm --out FILE.jsonl.gz
"""
import argparse, collections, gzip, json, os, subprocess, sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "romanization"))
from score import client_bar, norm  # noqa: E402

repo = os.path.abspath(os.path.join(here, "..", "..", ".."))


def sentences(path):
    sents = collections.defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        _, _, sid, pos = r["id"].split(":")
        r["detailed"] = [c for c in r["detailed"] if c["source"] >= 0]  # engine channels only
        sents[sid][int(pos)] = r
    return [[d[p] for p in sorted(d)] for _, d in sents.items()]  # file order of first appearance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--set", required=True)
    ap.add_argument("--ctx", choices=["default", "gold"], required=True)
    ap.add_argument("--model", default=os.path.join(repo, "models", "obadh-lm.obnlm"))
    ap.add_argument("--translit", default=os.path.join(repo, "data", "autocorrect", "models", "translit.bin"),
                    help="transliteration channel ('' to rank without it)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    queries, meta = [], []
    for rows in sentences(os.path.join(a.run, f"{a.set}.active.jsonl")):
        committed = []
        for r in rows:
            queries.append(json.dumps({
                "id": r["id"], "c": "".join(w + " " for w in committed), "roman": r["roman"],
                "literal": r["baseline"], "literal_frequency": r["baseline_freq"],
                "detailed": r["detailed"]}, ensure_ascii=False))
            bar, default, _ = client_bar(r)
            alts = [norm(t) for t in bar if norm(t) != norm(r["baseline"])]
            meta.append({"id": r["id"], "gold": norm(r["gold"]), "ctx_words": len(committed),
                         "current_alt": alts[0] if alts else None})
            committed.append(default if a.ctx == "default" else r["gold"])
    bin_ = os.path.join(repo, "target", "release", "obadh-rank-features")
    cmd = [bin_, "--model", a.model] + (["--translit", a.translit] if a.translit else [])
    out = subprocess.run(cmd, input="\n".join(queries) + "\n",
                         capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == len(meta)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for m, line in zip(meta, out):
            d = json.loads(line)
            assert d["id"] == m["id"]
            d.update(m)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{a.set} {os.path.basename(a.run)} {a.ctx}: {len(meta)} words", flush=True)


if __name__ == "__main__":
    main()
