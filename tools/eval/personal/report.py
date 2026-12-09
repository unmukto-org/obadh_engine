#!/usr/bin/env python3
"""Summarize obadh-personal-replay counts: per configuration, next-word hit rates by slice, and the
paired difference from cold with a 95% interval from a bootstrap over writers.

  report.py counts.jsonl [--slices all,unknown_repeat,ctx0,...] [--top 20] [--sort bar2]
"""
import argparse, collections, json
import numpy as np

KS = {"bar1": 1, "bar2": 2, "bar3": 3, "bar5": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("counts")
    ap.add_argument("--slices", default="all,repeat,unknown_repeat,known_repeat,first,ctx0,ctx1,ctx3+")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--sort", default="bar2", choices=sorted(KS))
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()

    rows = collections.defaultdict(dict)  # config -> group -> summed counts
    for line in open(a.counts):
        d = json.loads(line)
        g = rows[d["config"]].setdefault(d["group"], collections.defaultdict(lambda: np.zeros(5)))
        for s, c in d["slices"].items():
            g[s] = g[s] + np.array(c, dtype=float)
        for k in ("rescued", "displaced", "new_slots", "new_hits", "stale_slots", "oracle"):
            g[k] = g[k] + np.pad(np.array(d[k], dtype=float), (0, 5 - len(d[k])))
    groups = sorted(rows["cold"])
    rng = np.random.default_rng(7)
    boot = rng.integers(0, len(groups), size=(a.reps, len(groups)))

    def table(config, key):
        return np.array([rows[config][g][key] for g in groups])

    def rate(config, s, k):
        t = table(config, s)
        return 100 * t[:, KS[k]].sum() / max(t[:, 0].sum(), 1)

    def paired(config, s, k):
        t, c = table(config, s), table("cold", s)
        d, n = t[:, KS[k]] - c[:, KS[k]], c[:, 0]
        b = d[boot].sum(1) / np.maximum(n[boot].sum(1), 1)
        return 100 * d.sum() / max(n.sum(), 1), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)

    slices = a.slices.split(",")
    configs = sorted((c for c in rows if c != "cold"), key=lambda c: -rate(c, "all", a.sort))
    n_all = table("cold", "all")[:, 0].sum()
    print(f"{len(groups)} writers, {int(n_all)} positions")
    print("cold:", "  ".join(f"{s} {rate('cold', s, 'bar2'):.2f}/{rate('cold', s, 'bar5'):.2f} "
                              f"(n={int(table('cold', s)[:, 0].sum())})" for s in slices))
    for c in configs[: a.top]:
        d2, d5 = paired(c, "all", "bar2"), paired(c, "all", "bar5")
        res, dis = table(c, "rescued").sum(0), table(c, "displaced").sum(0)
        new, hit, stale = table(c, "new_slots").sum(0), table(c, "new_hits").sum(0), table(c, "stale_slots").sum(0)
        orc = table(c, "oracle").sum(0)
        print(f"\n{c}: bar2 {rate(c, 'all', 'bar2'):.2f} ({d2[0]:+.2f} [{d2[1]:+.2f},{d2[2]:+.2f}]) "
              f"bar5 {rate(c, 'all', 'bar5'):.2f} ({d5[0]:+.2f} [{d5[1]:+.2f},{d5[2]:+.2f}])")
        print(f"  at 2: rescued {100 * res[0] / n_all:.2f}% displaced {100 * dis[0] / n_all:.2f}% "
              f"new slots {100 * new[0] / n_all:.1f}% of positions, {100 * hit[0] / max(new[0], 1):.1f}% hit, "
              f"{100 * stale[0] / max(new[0], 1):.1f}% stale")
        print(f"  at 5: rescued {100 * res[1] / n_all:.2f}% displaced {100 * dis[1] / n_all:.2f}% "
              f"new slots {100 * new[1] / n_all:.1f}%, {100 * hit[1] / max(new[1], 1):.1f}% hit, "
              f"{100 * stale[1] / max(new[1], 1):.1f}% stale")
        if orc[0]:
            print(f"  exact reference: {int(orc[0])} sampled, top-5 differs {100 * orc[1] / orc[0]:.2f}%, "
                  f"next word lost at 2 {int(orc[2])}, at 5 {int(orc[3])}")
        print("  " + "  ".join(f"{s} {rate(c, s, 'bar2'):.2f} ({paired(c, s, 'bar2')[0]:+.2f})" for s in slices
                               if table(c, s)[:, 0].sum() > 0))


if __name__ == "__main__":
    main()
