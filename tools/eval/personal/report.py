#!/usr/bin/env python3
"""Summarize obadh-personal-replay counts, and select a configuration by the rule fixed in design
5.2 before any evaluation run.

  report.py counts.jsonl [--top 15] [--sort bar2]          one schedule, best configurations
  report.py --select steady.jsonl daily.jsonl weekly.jsonl  the selection rule over schedules

Deltas are against cold over the same positions, token-weighted (every position counts once) and
writer-weighted (every writer counts once), with 95% intervals from a bootstrap over writers.
"""
import argparse, collections, copy, json
import numpy as np

KS = {"bar1": 1, "bar2": 2, "bar3": 3, "bar5": 4}
GUARDS = ["known", "known_repeat", "unknown_repeat", "early", "after_gap", "after_topic"]
WHERE = ["all", "early", "after_gap", "after_topic", "first", "repeat", "known", "unknown", "ctx0", "ctx1",
         "ctx2", "ctx3+"]
# The selection rule (design 5.2), fixed before evaluation.
MARGIN = 0.10      # known words: the lower 95% bound of the bar2 and bar5 change >= -MARGIN points
CEILING = 0.50     # displaced at 2 and at 5, % of positions, at most
REPS = 2000


class Run:
    def __init__(self, path):
        self.rows = collections.defaultdict(dict)  # config -> group -> key -> counts
        self.kind = {}
        for line in open(path):
            d = json.loads(line)
            g = self.rows[d["config"]].setdefault(d["group"], collections.defaultdict(lambda: np.zeros(5)))
            self.kind[d["group"]] = d.get("kind", "")
            for s, c in d["slices"].items():
                g[s] = g[s] + np.array(c, dtype=float)
            for k in ("rescued", "displaced", "new_slots", "new_hits", "stale_slots", "new_positions",
                      "topic_stale", "oracle"):
                v = np.array(d.get(k, []), dtype=float)
                g[k] = g[k] + np.pad(v, (0, 5 - len(v)))
            g["stale_first"] = g["stale_first"] + np.array([d.get("stale_first", 0), 0, 0, 0, 0], dtype=float)
            for s, m in d.get("moves", {}).items():  # [rescued at 2, displaced at 2, at 5, at 5]
                g["moves:" + s] = g["moves:" + s] + np.pad(np.array(m, dtype=float), (0, 1))
        self.configs = [c for c in self.rows if c != "cold"]
        self.use(sorted(self.rows["cold"]))

    def use(self, groups):
        self.groups = groups
        rng = np.random.default_rng(7)
        self.boot = rng.integers(0, len(self.groups), size=(REPS, len(self.groups)))

    def only(self, kind):
        """The same run restricted to one kind of writer (author, document)."""
        r = copy.copy(self)
        r.use([g for g in self.groups if self.kind[g] == kind])
        return r

    def t(self, config, key):
        return np.array([self.rows[config][g][key] for g in self.groups])

    def n(self, s="all"):
        return self.t("cold", s)[:, 0].sum()

    def rate(self, config, s, k):
        t = self.t(config, s)
        return 100 * t[:, KS[k]].sum() / max(t[:, 0].sum(), 1)

    def delta(self, config, s, k, writers=False):
        """Change from cold in points: (estimate, low, high)."""
        t, c = self.t(config, s), self.t("cold", s)
        d, n = t[:, KS[k]] - c[:, KS[k]], c[:, 0]
        if writers:
            m = n > 0
            per = np.where(m, d / np.maximum(n, 1), 0.0)
            b = (per[self.boot] * m[self.boot]).sum(1) / np.maximum(m[self.boot].sum(1), 1)
            return 100 * per[m].mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
        b = d[self.boot].sum(1) / np.maximum(n[self.boot].sum(1), 1)
        return 100 * d.sum() / max(n.sum(), 1), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)

    def pct(self, config, key, i):
        return 100 * self.t(config, key)[:, i].sum() / max(self.n(), 1)

    def passes(self, config):
        if config == "cold":
            return True
        known = all(self.delta(config, "known", k)[1] >= -MARGIN for k in ("bar2", "bar5"))
        gross = all(self.pct(config, "displaced", i) <= CEILING for i in (0, 1))
        return known and gross


def fmt(d):
    return f"{d[0]:+.2f} [{d[1]:+.2f},{d[2]:+.2f}]"


def describe(r, c):
    n = r.n()
    print(f"\n{c}: bar2 {r.rate(c, 'all', 'bar2'):.2f} ({fmt(r.delta(c, 'all', 'bar2'))}; per writer "
          f"{fmt(r.delta(c, 'all', 'bar2', True))})  bar5 {r.rate(c, 'all', 'bar5'):.2f} "
          f"({fmt(r.delta(c, 'all', 'bar5'))})  guardrails {'pass' if r.passes(c) else 'FAIL'}")
    for i, k in enumerate((2, 5)):
        new, hit = r.t(c, "new_slots")[:, i].sum(), r.t(c, "new_hits")[:, i].sum()
        stale = r.t(c, "stale_slots")[:, i].sum()
        print(f"  at {k}: rescued {r.pct(c, 'rescued', i):.2f}% displaced {r.pct(c, 'displaced', i):.2f}% of "
              f"positions; {100 * new / max(n, 1):.1f} new slots per 100 positions "
              f"({r.pct(c, 'new_positions', i):.1f}% of positions have one), {100 * hit / max(new, 1):.1f}% of "
              f"them hit, {100 * stale / max(new, 1):.1f}% stale")
    nt = r.n("after_topic")
    print(f"  stale first slot {r.pct(c, 'stale_first', 0):.2f} per 100 positions; after a topic change "
          f"{100 * r.t(c, 'topic_stale')[:, 0].sum() / max(nt, 1):.2f} stale slots at 2 per 100 positions "
          f"(n={int(nt)})")
    o = r.t(c, "oracle").sum(0)
    if o[0]:
        print(f"  exact reference ({int(o[0])} sampled): top-5 order differs {100 * o[1] / o[0]:.2f}%, set "
              f"differs {100 * o[2] / o[0]:.2f}%, next word lost at 2: {int(o[3])}, at 5: {int(o[4])}")
    for s in GUARDS:
        t = r.t("cold", s)
        if t[:, 0].sum():
            w = int((t[:, 0] > 0).sum())
            print(f"  {s:15} n={int(t[:, 0].sum()):7} writers={w:4}  bar2 {fmt(r.delta(c, s, 'bar2'))}  "
                  f"bar5 {fmt(r.delta(c, s, 'bar5'))}")
    if r.t(c, "moves:all").sum():
        total = r.t(c, "moves:all").sum(0)
        print("  where it rescues and loses, per 1,000 positions of the slice "
              "(rescued/lost at 2, at 5; share of all losses at 2)")
        for s in WHERE:
            ns, m = r.n(s), r.t(c, "moves:" + s).sum(0)
            if ns:
                print(f"    {s:12} n={int(ns):7}  {1000 * m[0] / ns:5.1f}/{1000 * m[1] / ns:5.1f}  "
                      f"{1000 * m[2] / ns:5.1f}/{1000 * m[3] / ns:5.1f}  {100 * m[1] / max(total[1], 1):5.1f}%")
    kinds = sorted({r.kind[g] for g in r.groups})
    if len(kinds) > 1:
        print("  by kind of writer (author: the heading names one; document: a proxy)")
        for kind in kinds:
            k = r.only(kind)
            print(f"    {kind:9} writers={len(k.groups):4} n={int(k.n()):7}  bar2 {fmt(k.delta(c, 'all', 'bar2'))}  "
                  f"bar5 {fmt(k.delta(c, 'all', 'bar5'))}  displaced at 2 {k.pct(c, 'displaced', 0):.2f}% "
                  f"at 5 {k.pct(c, 'displaced', 1):.2f}%")


def frontier(runs):
    """Every configuration on every schedule: gain, and what it rescues and loses at both widths,
    per 1,000 positions and per 100 positions the cold bar got right."""
    print("\nconfig                   sched   bar2 change            per 1,000 positions: rescued/lost at 2, at 5   "
          "lost per 100 cold hits at 2, at 5   pass")
    for c in sorted(runs[0].configs, key=lambda c: -min(r.delta(c, "all", "bar2")[0] for r in runs)):
        for i, r in enumerate(runs):
            cold = r.t("cold", "all")
            hits2, hits5 = cold[:, 2].sum(), cold[:, 4].sum()
            res, dis = r.t(c, "rescued").sum(0), r.t(c, "displaced").sum(0)
            n = r.n()
            print(f"{c if i == 0 else '':24} {i:5}   {fmt(r.delta(c, 'all', 'bar2')):22} "
                  f"{1000 * res[0] / n:5.1f}/{1000 * dis[0] / n:5.1f}  {1000 * res[1] / n:5.1f}/{1000 * dis[1] / n:5.1f}"
                  f"                     {100 * dis[0] / max(hits2, 1):5.2f}  {100 * dis[1] / max(hits5, 1):5.2f}"
                  f"                   {'yes' if r.passes(c) else 'no'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("counts", nargs="+")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--sort", default="bar2", choices=sorted(KS))
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--frontier", action="store_true", help="with --select: every configuration's trade-off")
    a = ap.parse_args()
    runs = [Run(p) for p in a.counts]
    for p, r in zip(a.counts, runs):
        kinds = collections.Counter(r.kind[g] for g in r.groups)
        print(f"{p}: {len(r.groups)} writers ({dict(kinds)}), {int(r.n())} positions; cold bar2 "
              f"{r.rate('cold', 'all', 'bar2'):.2f} bar5 {r.rate('cold', 'all', 'bar5'):.2f}")
    if not a.select:
        r = runs[0]
        for c in sorted(r.configs, key=lambda c: -r.rate(c, "all", a.sort))[: a.top]:
            describe(r, c)
        return
    if a.frontier:
        frontier(runs)
    # Selection: pass the guardrails on every schedule; among those, the highest worst-schedule
    # bar2 change. If its gain is not resolved on every schedule (interval reaching 0), cold. Then,
    # among passing configurations whose own gain is resolved on every schedule and that are not
    # resolved worse than the best on any schedule, the one with the fewest new slots at 2.
    configs = [c for c in runs[0].configs if all(r.passes(c) for r in runs)]
    print(f"\n{len(configs)} of {len(runs[0].configs)} configurations pass the guardrails on every schedule")
    if not configs:
        print("selected: cold")
        return
    worst = {c: min(r.delta(c, "all", "bar2")[0] for r in runs) for c in configs}
    best = max(configs, key=worst.get)

    def gain(c):
        return all(r.delta(c, "all", "bar2")[1] > 0 for r in runs)

    print(f"best worst-schedule bar2 change: {best} {worst[best]:+.2f}; resolved on every schedule: {gain(best)}")
    if not gain(best):
        print("selected: cold")
        return

    def not_worse(c):
        for r in runs:
            t, u = r.t(c, "all"), r.t(best, "all")
            d = t[:, 2] - u[:, 2]
            b = d[r.boot].sum(1) / np.maximum(u[:, 0][r.boot].sum(1), 1)
            if 100 * np.percentile(b, 97.5) < 0:
                return False
        return True

    ties = [c for c in configs if gain(c) and not_worse(c)]
    pick = min(ties, key=lambda c: sum(r.t(c, "new_slots")[:, 0].sum() for r in runs))
    print(f"{len(ties)} not resolved worse than the best; selected (fewest new slots at 2): {pick}")
    for r in runs:
        describe(r, pick)


if __name__ == "__main__":
    main()
