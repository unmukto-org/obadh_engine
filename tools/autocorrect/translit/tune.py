"""Score the transliteration channel offline from `harness channel` output.

Ranks each row's channel words by `lp + lam * ln(freq) + beta * [word == baseline]`
and reports top-k with the deterministic baseline kept in slot 0 (the client
strip) and with the channel's best word in slot 0 (what auto-insert would give).
"""
import argparse, json, math, statistics, sys, unicodedata


def norm(t):
    return unicodedata.normalize("NFC", t).replace("‌", "").replace("‍", "")


def rank(row, lam, beta):
    out = []
    for c in row["channel"]:
        s = c["lp"] + lam * math.log(c["f"] + 1) + (beta if c["text"] == row["baseline"] else 0.0)
        out.append((s, c["text"]))
    out.sort(reverse=True)
    return out


def score(rows, lam, beta):
    n = len(rows)
    hit = {"strip3": 0, "strip5": 0, "chan1": 0, "chan3": 0, "chan5": 0, "base": 0, "oracle16": 0}
    for r in rows:
        gold = norm(r["gold"])
        ranked = [norm(t) for _, t in rank(r, lam, beta)]
        base = norm(r["baseline"])
        strip = [base] + [t for t in ranked if t != base]
        hit["base"] += base == gold
        hit["strip3"] += gold in strip[:3]
        hit["strip5"] += gold in strip[:5]
        hit["chan1"] += ranked[:1] == [gold]
        hit["chan3"] += gold in ranked[:3]
        hit["chan5"] += gold in ranked[:5]
        hit["oracle16"] += gold in ranked
    return {k: round(100 * v / n, 1) for k, v in hit.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--lam", type=float, nargs="*", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    p.add_argument("--beta", type=float, nargs="*", default=[0.0, 1.0, 2.0])
    p.add_argument("--policy", action="store_true")
    p.add_argument("--temp", type=float, nargs="*", default=[1.0])
    p.add_argument("--theta", type=float, nargs="*", default=[0.5, 0.7, 0.8, 0.9, 0.95])
    a = p.parse_args()
    if a.policy:
        policy(a.files, a.lam[0], a.beta[0], a.temp, a.theta)
        return
    for f in a.files:
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        us = sorted(r["us"] for r in rows[50:])
        print(f"{f}: n={len(rows)} us p50={us[len(us)//2]:.0f} p99={us[int(len(us)*.99)]:.0f} max={us[-1]:.0f}")
        for lam in a.lam:
            for beta in a.beta:
                print(f"  lam={lam} beta={beta} {score(rows, lam, beta)}")



def posterior(row, lam, beta, temp):
    ranked = rank(row, lam, beta)
    if not ranked:
        return None, 0.0
    top = ranked[0][0]
    z = sum(math.exp((s - top) / temp) for s, _ in ranked)
    return ranked[0][1], 1.0 / z


def policy(files, lam, beta, temps, thetas):
    """Auto-insert: replace the baseline with the channel's top word when its
    posterior is at least theta. Reports fixed / broke / wrong-to-wrong (%)."""
    sets = [[json.loads(l) for l in open(f, encoding="utf-8")] for f in files]
    for temp in temps:
        for theta in thetas:
            parts = []
            for f, rows in zip(files, sets):
                fixed = broke = ww = 0
                for r in rows:
                    gold, base = norm(r["gold"]), norm(r["baseline"])
                    top, p = posterior(r, lam, beta, temp)
                    if top is None or norm(top) == base or p < theta:
                        continue
                    if norm(top) == gold:
                        fixed += 1
                    elif base == gold:
                        broke += 1
                    else:
                        ww += 1
                n = len(rows)
                parts.append(f"{f.split('-')[-1][:-6]}:+{100*fixed/n:.1f}/-{100*broke/n:.2f}/~{100*ww/n:.1f}")
            print(f"T={temp} theta={theta} " + " ".join(parts))


if __name__ == "__main__":
    main()
