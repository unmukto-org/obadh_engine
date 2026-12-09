#!/usr/bin/env python3
"""Summarize obadh-typing-oracle output: per letters typed, how often each candidate source holds
the intended word, how big their union is, and top-2 / top-5 for the generator's bar against obadh-lm
alone within the union.

  oracle_summary.py out.jsonl [--cap 64] [--indices dlex,aks,aksnd]
"""
import argparse, collections, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--indices", default="dlex,aks,aksnd")
    a = ap.parse_args()
    idx = a.indices.split(",")
    rows = collections.defaultdict(list)
    for line in open(a.path):
        r = json.loads(line)
        key = "whole" if r["whole"] else (str(r["p"]) if r["p"] < 5 else "5+")
        rows[key].append(r)
    within = lambda v, k: v is not None and v < k
    head = (f"{'typed':>6} {'n':>7} {'known':>6} | {'bar@2':>6} {'bar@5':>6} {'bar':>5} | "
            + " ".join(f"{i + '@' + str(a.cap):>10}" for i in idx)
            + f" {'bpre@' + str(a.cap):>9} | {'union':>6} {'size':>5} | {'lm@2':>6} {'lm@5':>6}")
    print(head)
    for key in ["1", "2", "3", "4", "5+", "whole"]:
        rs = rows.get(key, [])
        if not rs:
            continue
        n = len(rs)
        pct = lambda f: 100 * sum(1 for r in rs if f(r)) / n
        def in_union(r):
            return (r["bar"] is not None or any(within(r.get(i), a.cap) for i in idx)
                    or within(r["bpre"], a.cap))
        size = sum(r["u"] for r in rs) / n
        print(f"{key:>6} {n:7d} {pct(lambda r: r['known']):6.1f} | {pct(lambda r: within(r['bar'], 2)):6.1f} "
              f"{pct(lambda r: within(r['bar'], 5)):6.1f} {pct(lambda r: r['bar'] is not None):5.1f} | "
              + " ".join(f"{pct(lambda r, i=i: within(r.get(i), a.cap)):10.1f}" for i in idx)
              + f" {pct(lambda r: within(r['bpre'], a.cap)):9.1f} | {pct(in_union):6.1f} {size:5.0f} | "
              f"{pct(lambda r: within(r['lm'], 2)):6.1f} {pct(lambda r: within(r['lm'], 5)):6.1f}")
    print("(% of words at that many letters typed; bar = the generator's bar: the literal, then the generator; "
          "source@cap = among that source's first cap; union = any source; lm = obadh-lm alone within "
          "the union, with the gold words before as context)")


if __name__ == "__main__":
    main()
