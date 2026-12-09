"""Freeze the query fixture from the pipeline the ranker was trained and measured on.

    python3 make.py --harness BIN --features BIN --data DATA --model obadh-lm.obnlm > harness.jsonl

BIN are `obadh_romanization_eval` (tools/eval/romanization/harness) and `obadh-rank-features`,
built from the engine before the shared query builder existed (7500895^); DATA holds bn.fst,
en_bn_loanwords.fst and translit.bin. The first line records the artifacts' fingerprints; each
other line is one query: raw keys, committed text, the literal and its frequency, the generator's
corrections with provenance, and the ranked items, each with the first 16 hex digits of the
SHA-256 of its inputs as little-endian f32 bytes ("xh").
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess

here = os.path.dirname(os.path.abspath(__file__))


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    fst, loan, tr = (os.path.join(a.data, n) for n in ("bn.fst", "en_bn_loanwords.fst", "translit.bin"))
    keys = [l.rstrip("\n") for l in open(os.path.join(here, "inputs.tsv"), encoding="utf-8")
            if l.strip() and not l.startswith("#")]
    contexts = json.load(open(os.path.join(here, "contexts.json"), encoding="utf-8"))
    rows = "".join(f"{i}\t{k}\t-\n" for i, k in enumerate(keys))
    active = subprocess.run([a.harness, "active", "--fst", fst, "--loanwords", loan, "--translit", tr],
                            input=rows, capture_output=True, text=True, check=True).stdout
    gen = {r["id"]: r for r in map(json.loads, active.splitlines())}
    queries = []
    for c in contexts:
        for i, k in enumerate(keys):
            r = gen[str(i)]
            queries.append({"id": len(queries), "c": c, "roman": k, "literal": r["baseline"],
                            "literal_frequency": r["baseline_freq"],
                            "detailed": [d for d in r["detailed"] if d["source"] >= 0]})
    ranked = subprocess.run([a.features, "--model", a.model, "--translit", tr, "--threads", "1"],
                            input="".join(json.dumps(q, ensure_ascii=False) + "\n" for q in queries),
                            capture_output=True, text=True, check=True).stdout
    print(json.dumps({"bn.fst": sha(fst), "en_bn_loanwords.fst": sha(loan), "translit.bin": sha(tr),
                      "obadh-lm.obnlm": sha(a.model)}))
    for q, line in zip(queries, ranked.splitlines()):
        r = json.loads(line)
        assert r["id"] == q["id"]
        q["items"] = r["items"]
        q["xh"] = [hashlib.sha256(struct.pack(f"<{len(row)}f", *row)).hexdigest()[:16] for row in r["x"]]
        print(json.dumps(q, ensure_ascii=False))


main()
