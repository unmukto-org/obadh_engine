#!/usr/bin/env python3
"""Ranking inputs for every word of a romanization run, computed by the engine.

For each word, the committed text before it is rebuilt from the same sentence under one of three
policies, and the engine's `obadh-rank-features` scores every candidate in that context:

  auto     the app's default: Auto-Insert on (the iOS default), each earlier word is what the
           client gate commits (score.py's offline copy of the iOS gate, an approximation), and
           the user taps nothing.
  literal  Auto-Insert off and no taps: the exact loanword or the literal. A stress floor.
  gold     every earlier word is the intended word: the user fixed everything. The ceiling.

Pools: "aug" lets obadh-lm propose words; "base" switches proposals off before any input is
computed. With --diag, the intended word goes to the tool for the proposal trace only (where it
stands with the model and the channel); the inputs never see it.

  build.py --run DIR --set NAME --ctx auto|literal|gold --pool base|aug --out FILE.jsonl.gz
"""
import argparse, collections, gzip, hashlib, json, os, subprocess, sys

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
    ap.add_argument("--ctx", choices=["auto", "literal", "gold"], required=True)
    ap.add_argument("--pool", choices=["base", "aug"], required=True)
    ap.add_argument("--draw", type=int, help="model words searched per query (aug; engine default if unset)")
    ap.add_argument("--keep", type=int, help="proposals kept per query (aug; engine default if unset)")
    ap.add_argument("--limit-sentences", type=int, help="first N sentences of the select part only (sweeps)")
    ap.add_argument("--diag", action="store_true", help="trace where the intended word stands (slower)")
    ap.add_argument("--tool", help="obadh-rank-features binary (default: this checkout's release build)")
    ap.add_argument("--model", default=os.path.join(repo, "models", "obadh-lm.obnlm"))
    ap.add_argument("--translit", default=os.path.join(repo, "data", "autocorrect", "models", "translit.bin"),
                    help="transliteration channel ('' to rank without it)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    queries, meta = [], []
    sents = sentences(os.path.join(a.run, f"{a.set}.active.jsonl"))
    if a.limit_sentences:  # the select part, as train.py splits it
        sel = lambda rows: hashlib.sha256(f"{a.set}:{rows[0]['id'].split(':')[2]}".encode()).digest()[0] % 10 in (6, 7)
        sents = [rows for rows in sents if sel(rows)][:a.limit_sentences]
    for rows in sents:
        committed, correct = [], 0
        for r in rows:
            q = {"id": r["id"], "c": "".join(w + " " for w in committed), "roman": r["roman"],
                 "literal": r["baseline"], "literal_frequency": r["baseline_freq"],
                 "detailed": r["detailed"]}
            if a.diag:
                q["gold"] = r["gold"]
            queries.append(json.dumps(q, ensure_ascii=False))
            bar, literal_commit, auto_commit = client_bar(r)
            alts = [norm(t) for t in bar if norm(t) != norm(r["baseline"])]
            meta.append({"id": r["id"], "gold": norm(r["gold"]), "ctx_words": len(committed),
                         "prefix_correct": correct, "current_alt": alts[0] if alts else None,
                         "current_bar": [norm(t) for t in bar]})
            word = {"auto": auto_commit, "literal": literal_commit, "gold": r["gold"]}[a.ctx]
            committed.append(word)
            correct += norm(word) == norm(r["gold"])
    bin_ = a.tool or os.path.join(repo, "target", "release", "obadh-rank-features")
    cmd = [bin_, "--model", a.model] + (["--translit", a.translit] if a.translit else [])
    if a.pool == "base":
        cmd.append("--no-proposals")
    for flag, v in (("--draw", a.draw), ("--keep", a.keep)):
        if v is not None:
            cmd += [flag, str(v)]
    out = subprocess.run(cmd, input="\n".join(queries) + "\n",
                         capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == len(meta)
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        for m, line in zip(meta, out):
            d = json.loads(line)
            assert d["id"] == m["id"]
            d.update(m)
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{a.set} {os.path.basename(a.run)} {a.ctx} {a.pool}: {len(meta)} words", flush=True)


if __name__ == "__main__":
    main()
