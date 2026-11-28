#!/usr/bin/env python3
"""Score harness output and write report.json, report.md and failures.tsv.

The candidate bar is rebuilt exactly as the iOS client builds it
(KeyboardComposer + KeyboardViewController):
- slot 0 is the deterministic baseline, followed by `suggest_detailed` texts,
  deduplicated;
- an exact English loanword (source 9, roman repair cost 0) that differs from
  the baseline is promoted to slot 0, with the baseline second;
- space commits the promoted loanword if any, else the baseline. With the
  opt-in auto-insert setting, AutoInsertGate may commit the top correction.
top-k means the gold word is among the first k bar slots (iPhone shows 3).
"""

import argparse
import collections
import hashlib
import json
import os
import statistics
import unicodedata

SRC_EDIT, SRC_DIACRITIC, SRC_VOWEL_LEN, SRC_CONFUSION = 1, 2, 3, 7
SRC_REPAIR, SRC_LOAN_EXACT = 8, 9
SOURCE_NAMES = {
    0: "exact", 1: "edit_distance", 2: "diacritic_edit", 3: "vowel_length_edit",
    4: "prefix_completion", 5: "stem_suffix_completion", 6: "skeleton_vowel_drop",
    7: "consonant_confusion", 8: "roman_repair_exact", 9: "loanword_exact",
    10: "loanword_fuzzy", 11: "emoticon_exact", 12: "transliteration",
}
SRC_TRANSLIT = 12
# Client gate for the transliteration channel: auto-insert its top word when
# its calibrated confidence (thousandths) reaches this.
TRANSLIT_THETA = int(os.environ.get("OBADH_TRANSLIT_THETA", "900"))
CONFIDENT = {SRC_EDIT, SRC_DIACRITIC, SRC_VOWEL_LEN, SRC_CONFUSION, SRC_REPAIR, SRC_LOAN_EXACT}

SETS = ["dakshina-sent", "banglatlit", "dakshina-lex", "aksharantar-freq"]
NEXT_SETS = ["dakshina-sent", "banglatlit"]
SET_NOTES = {
    "dakshina-sent": "Dakshina romanized Wikipedia sentences, token-aligned (running-text frequency)",
    "banglatlit": "BanglaTLit social-media comments, token-aligned (casual typing)",
    "dakshina-lex": "Dakshina romanization lexicon, one row per (word, romanization) pair",
    "aksharantar-freq": "Aksharantar AK-Freq frequent words, manual romanization",
}


def norm(text):
    text = unicodedata.normalize("NFC", text)
    return text.replace("‌", "").replace("‍", "")


# ------------------------------------------------------------ client model


def auto_insert(baseline_freq, c):
    if c["source"] == SRC_TRANSLIT:
        return (c.get("confidence") or 0) >= TRANSLIT_THETA
    if c["source"] not in CONFIDENT:
        return False
    max_cost = 3 if c["source"] == SRC_CONFUSION else 1
    if c["edit_cost"] > max_cost or (c["roman_repair_cost"] or 0) > 1 or c["frequency"] < 40:
        return False
    return baseline_freq == 0 or c["frequency"] >= 50.0 * baseline_freq


def client_bar(row):
    baseline = row["baseline"]
    detailed = row["detailed"]
    bar, seen = [], set()

    def push(text):
        if text and text not in seen:
            seen.add(text)
            bar.append(text)

    loan = next(
        (c["text"] for c in detailed
         if c["source"] == SRC_LOAN_EXACT and c["roman_repair_cost"] == 0 and c["text"]),
        None,
    )
    if loan is not None and loan != baseline:
        push(loan)
    push(baseline)
    for c in detailed:
        push(c["text"])
    commit_default = loan if loan else baseline
    commit_auto = commit_default
    # Any exact loanword ends the client's resolution before the opt-in gate.
    if loan is None:
        top = next((c for c in detailed if c["text"] != baseline), None)
        if top is not None and auto_insert(row["baseline_freq"], top):
            commit_auto = top["text"]
    return bar, commit_default, commit_auto


# ------------------------------------------------------- failure classes
#
# A miss is explained by aligning the baseline with the gold word over
# orthographic units (a consonant with its nukta, a phola, a vowel sign, a
# hasant) using a weighted edit distance that prefers known confusions, then
# naming each edit. A word can carry several classes.

PAIR_CLASSES = [
    ("dental_vs_retroflex", [("ত", "ট"), ("থ", "ঠ"), ("দ", "ড"), ("ধ", "ঢ"), ("ন", "ণ")]),
    ("sibilant_s_sh_ss", [("স", "শ"), ("স", "ষ"), ("শ", "ষ")]),
    ("aspiration", [("ক", "খ"), ("গ", "ঘ"), ("চ", "ছ"), ("জ", "ঝ"), ("ত", "থ"), ("দ", "ধ"),
                    ("প", "ফ"), ("ব", "ভ"), ("ট", "ঠ"), ("ড", "ঢ")]),
    ("c_vs_s_k", [("চ", "স"), ("চ", "ক"), ("ছ", "স")]),
    ("j_vs_z_ya", [("জ", "য")]),
    ("r_vs_flap_rr", [("র", "ড়"), ("র", "ঢ়"), ("ড", "ড়"), ("দ", "ড়"), ("ঢ", "ঢ়")]),
    ("vowel_length_i_u", [("ি", "ী"), ("ু", "ূ"), ("ই", "ঈ"), ("উ", "ঊ")]),
    ("a_vs_e", [("া", "ে"), ("আ", "এ"), ("আ", "অ্যা")]),
    ("a_vs_inherent_or_o", [("আ", "অ"), ("া", "ো"), ("আ", "ও")]),
    ("ou_diphthong", [("ৌ", "ো"), ("ৌ", "ও"), ("ঔ", "ও"), ("ৌ", "ু"), ("উ", "ৌ")]),
    ("o_vs_u", [("ও", "উ"), ("ো", "ু")]),
    ("e_vs_i", [("ে", "ি"), ("এ", "ই"), ("ে", "ী"), ("ৈ", "ই")]),
    ("ng_anusvara", [("ং", "ঙ"), ("ন", "ং"), ("ন", "ঙ"), ("ম", "ং")]),
    ("dependent_vs_independent_vowel", [("আ", "া"), ("ই", "ি"), ("উ", "ু"), ("এ", "ে"), ("ও", "ো"),
                                        ("ঈ", "ী"), ("ঊ", "ূ"), ("ঐ", "ৈ"), ("ঔ", "ৌ"), ("অ", "")]),
    ("ri_vs_ri_kar", [("রি", "ৃ"), ("রি", "ঋ")]),
    ("khanda_ta", [("ত", "ৎ")]),
    ("ya_glide", [("য়", "ও"), ("ই", "য়")]),
]
PAIR_LOOKUP = {}
for _name, _pairs in PAIR_CLASSES:
    for _a, _b in _pairs:
        PAIR_LOOKUP.setdefault((_a, _b), _name)
        PAIR_LOOKUP.setdefault((_b, _a), _name)

VOWEL_SIGNS = set("ািীুূৃেৈোৌ")
INDEPENDENT_VOWELS = set("অআইঈউঊঋএঐওঔ")
VOWELS = VOWEL_SIGNS | INDEPENDENT_VOWELS


def units(word):
    """Split into orthographic units: C+nukta, hasant+ya/ra/ba (phola), single codepoints."""
    out, i = [], 0
    while i < len(word):
        ch = word[i]
        nxt = word[i + 1] if i + 1 < len(word) else ""
        if nxt == "়":
            out.append(ch + nxt)
            i += 2
        elif ch == "্" and nxt in ("য", "র", "ব") and word[i + 2:i + 3] != "়":
            out.append(ch + nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return out


def indel_cost(u):
    return 0.5 if u in ("্", "া", "ো", "ঁ", "য়", "্য", "্ব", "অ") else 1.0


def sub_cost(a, b):
    if (a, b) in PAIR_LOOKUP:
        return 0.4
    av, bv = a in VOWELS, b in VOWELS
    if av and bv:
        return 0.7
    if av or bv:
        return 1.6
    return 0.9


def align(b_units, g_units):
    n, m = len(b_units), len(g_units)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + indel_cost(b_units[i - 1])
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + indel_cost(g_units[j - 1])
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = b_units[i - 1] == g_units[j - 1]
            dp[i][j] = min(
                dp[i - 1][j - 1] + (0.0 if same else sub_cost(b_units[i - 1], g_units[j - 1])),
                dp[i - 1][j] + indel_cost(b_units[i - 1]),
                dp[i][j - 1] + indel_cost(g_units[j - 1]),
            )
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = b_units[i - 1] == g_units[j - 1]
            c = 0.0 if same else sub_cost(b_units[i - 1], g_units[j - 1])
            if abs(dp[i][j] - (dp[i - 1][j - 1] + c)) < 1e-9:
                if not same:
                    ops.append((b_units[i - 1], g_units[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and abs(dp[i][j] - (dp[i - 1][j] + indel_cost(b_units[i - 1]))) < 1e-9:
            ops.append((b_units[i - 1], ""))
            i -= 1
        else:
            ops.append(("", g_units[j - 1]))
            j -= 1
    return ops[::-1]


def classify_op(b, g):
    """Name one unit edit from baseline unit b to gold unit g ("" = absent)."""
    if (b, g) in PAIR_LOOKUP:
        return PAIR_LOOKUP[(b, g)]
    if b and g:
        if b in VOWELS and g in VOWELS:
            return "vowel_other"
        if b in VOWELS or g in VOWELS:
            return "vowel_consonant_swap"
        return "consonant_other"
    seg, extra = (b, "extra") if b else (g, "missing")
    if seg == "্":
        # Extra hasant: the baseline joined a conjunct where gold keeps the inherent vowel.
        return "hasant_" + extra
    if seg == "া":
        return "aa_kar_" + extra
    if seg == "ো":
        return "o_kar_" + extra
    if seg in ("ঁ", "ং", "ঃ"):
        return "nasal_or_visarga_" + extra
    if seg in ("্য", "্ব", "্র"):
        return "phola_" + extra
    if seg == "য়":
        return "ya_glide"
    if seg in INDEPENDENT_VOWELS:
        # e.g. "saale": the second a starts a new independent vowel (সাআলে).
        return "independent_vowel_" + extra
    if seg in VOWEL_SIGNS:
        return "vowel_sign_" + extra
    return "consonant_" + extra


def classify_miss(baseline, gold):
    ops = align(units(baseline), units(gold))
    return {classify_op(b, g) for b, g in ops} or {"identical_after_normalization"}


ENGLISH_WORDS = set()
try:
    with open("/usr/share/dict/words", encoding="utf-8") as _f:
        ENGLISH_WORDS = {w.strip().lower() for w in _f if len(w.strip()) >= 3}
except OSError:
    pass


def roman_shape(roman):
    """Coarse roman-side tags for a miss: acronyms and English spellings."""
    tags = set()
    if len(roman) <= 4 and not any(v in roman for v in "aeiou"):
        tags.add("acronym_like")
    if roman in ENGLISH_WORDS:
        tags.add("english_dictionary_spelling")
    return tags


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


ROMAN_FEATURES = {
    "aa": lambda r: "aa" in r,
    "ee/oo/ii/uu": lambda r: any(x in r for x in ("ee", "oo", "ii", "uu")),
    "ou/au": lambda r: "ou" in r or "au" in r,
    "final o": lambda r: r.endswith("o"),
    "final a": lambda r: r.endswith("a"),
    "chch/cch": lambda r: "chch" in r or "cch" in r,
    "doubled consonant": lambda r: any(r[i] == r[i + 1] and r[i] not in "aeiou" for i in range(len(r) - 1)),
    "w": lambda r: "w" in r,
    "z": lambda r: "z" in r,
    "v": lambda r: "v" in r,
    "f/ph": lambda r: "f" in r or "ph" in r,
    "sh": lambda r: "sh" in r,
    "y": lambda r: "y" in r,
    "x/q": lambda r: "x" in r or "q" in r,
}


# ------------------------------------------------------------------ scoring


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def band_of(freq, thresholds):
    if freq == 0:
        return "not in bn.fst"
    prev = "1"
    for t in thresholds:
        if freq >= t["min_frequency"]:
            return f"rank {prev}-{t['rank']}"
        prev = str(t["rank"])
    return f"rank >{prev}"


def pct(n, d):
    return round(100.0 * n / d, 1) if d else None


def quantiles(values):
    if not values:
        return {}
    v = sorted(values)

    def q(p):
        return round(v[min(len(v) - 1, int(p * len(v)))], 1)

    return {"p50": q(0.50), "p90": q(0.90), "p99": q(0.99), "max": round(v[-1], 1),
            "mean": round(statistics.fmean(v), 1)}


def score_active(rows, bands):
    thresholds = [t for t in bands["thresholds"] if t["rank"] in (1000, 10000, 100000)]
    tot = collections.Counter()
    by_band = collections.defaultdict(collections.Counter)
    feat = collections.defaultdict(collections.Counter)
    miss_class = collections.Counter()
    sole_class = collections.Counter()
    shape = collections.Counter()
    missed_pairs = collections.Counter()
    class_examples = collections.defaultdict(list)
    cause = collections.Counter()
    miss_dist = collections.Counter()
    hit_source = collections.Counter()
    lat_detailed, lat_translit, lat_freq = [], [], []
    failures = []
    types = set()
    # Visit rows in a fixed pseudo-random order so failure examples are not
    # all drawn from the alphabetically first words of a sorted lexicon.
    rows = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode("utf-8")).digest())

    for row in rows:
        gold = norm(row["gold"])
        baseline = norm(row["baseline"])
        bar, commit_default, commit_auto = client_bar(row)
        bar = [norm(t) for t in bar]
        rank = bar.index(gold) + 1 if gold in bar else None
        in_lex = row["gold_freq"] > 0
        band = band_of(row["gold_freq"], thresholds)
        types.add((row["roman"], gold))

        flags = {
            "n": 1,
            "det_exact": baseline == gold,
            "top1": rank == 1,
            "top3": rank is not None and rank <= 3,
            "top5": rank is not None and rank <= 5,
            "top8": rank is not None,
            "commit_default": norm(commit_default) == gold,
            "commit_autoinsert": norm(commit_auto) == gold,
            "autoinsert_fixed": baseline != gold and norm(commit_auto) == gold,
            "autoinsert_broke": baseline == gold and norm(commit_auto) != gold,
            "gold_in_lexicon": in_lex,
            "baseline_in_lexicon": row["baseline_freq"] > 0,
        }
        for k, v in flags.items():
            tot[k] += int(v)
            by_band[band][k] += int(v)
        for name, test in ROMAN_FEATURES.items():
            if test(row["roman"]):
                feat[name]["n"] += 1
                feat[name]["top3"] += int(flags["top3"])
                feat[name]["det_exact"] += int(flags["det_exact"])
        lat_detailed.append(row["us"]["detailed"])
        lat_translit.append(row["us"]["translit"])
        lat_freq.append(row["us"]["word_frequency"])

        if rank is not None and rank > 1:
            src = next((c["source"] for c in row["detailed"] if norm(c["text"]) == gold), None)
            hit_source[SOURCE_NAMES.get(src, str(src))] += 1

        if not flags["top3"]:
            if not in_lex:
                c = "gold not in bn.fst"
            elif rank is None:
                c = "in bn.fst, not retrieved (not in top 8)"
            else:
                c = "retrieved, ranked 4-8"
            cause[c] += 1
            d = levenshtein(baseline, gold)
            miss_dist["0" if d == 0 else "1" if d == 1 else "2" if d == 2 else "3" if d == 3 else "4+"] += 1
            classes = classify_miss(baseline, gold)
            for k in classes:
                miss_class[k] += 1
                if len(class_examples[k]) < 6 and in_lex:
                    class_examples[k].append(
                        {"roman": row["roman"], "baseline": baseline, "gold": gold, "bar": bar[:3]})
            if len(classes) == 1:
                sole_class[next(iter(classes))] += 1
            missed_pairs[(row["roman"], gold, baseline)] += 1
            for tag in roman_shape(row["roman"]):
                shape[tag] += 1
            failures.append([row["id"], row["roman"], baseline, gold, str(row["gold_freq"]),
                             c, ",".join(sorted(classes)), " ".join(bar[:5])])

    n = tot["n"]
    summary = {k: pct(v, n) for k, v in tot.items() if k != "n"}
    summary["n"] = n
    summary["distinct_pairs"] = len(types)
    in_lex_n = tot["gold_in_lexicon"]
    bands_out = {}
    for band, c in sorted(by_band.items(), key=lambda kv: band_sort_key(kv[0])):
        bands_out[band] = {"n": c["n"], "share": pct(c["n"], n), "det_exact": pct(c["det_exact"], c["n"]),
                           "top1": pct(c["top1"], c["n"]), "top3": pct(c["top3"], c["n"]),
                           "top5": pct(c["top5"], c["n"])}
    misses = n - tot["top3"]
    return {
        "summary": summary,
        "in_lexicon_only": {"n": in_lex_n},
        "bands": bands_out,
        "roman_features": {k: {"n": v["n"], "det_exact": pct(v["det_exact"], v["n"]), "top3": pct(v["top3"], v["n"])}
                           for k, v in sorted(feat.items(), key=lambda kv: -kv[1]["n"])},
        "top3_miss_cause": {k: {"n": v, "share_of_misses": pct(v, misses)} for k, v in cause.most_common()},
        "top3_miss_baseline_distance": {k: {"n": v, "share_of_misses": pct(v, misses)}
                                        for k, v in sorted(miss_dist.items())},
        "most_frequent_top3_misses": [{"roman": r, "gold": g, "baseline": b, "count": n}
                                      for (r, g, b), n in missed_pairs.most_common(25)],
        "top3_miss_roman_shape": {k: {"n": v, "share_of_misses": pct(v, misses)} for k, v in shape.most_common()},
        "top3_miss_classes": {k: {"misses_with_class": v, "share_of_misses": pct(v, misses),
                                  "sole_class": sole_class.get(k, 0), "examples": class_examples[k]}
                              for k, v in miss_class.most_common()},
        "gold_source_when_not_slot0": dict(hit_source.most_common()),
        "latency_us": {"suggest_detailed": quantiles(lat_detailed), "transliterate": quantiles(lat_translit),
                       "word_frequency": quantiles(lat_freq)},
    }, failures


def band_sort_key(band):
    if band.startswith("not"):
        return 10**9
    tail = band.split("-")[-1].split(">")[-1]
    return int(tail) + (1 if ">" in band else 0)


def score_next(rows):
    c = collections.Counter()
    lat = []
    for row in rows:
        gold = norm(row["gold"])
        cands = [norm(x) for x in row["candidates"] if x]
        c["n"] += 1
        c["empty"] += int(not cands)
        if gold in cands[:1]:
            c["top1"] += 1
        if gold in cands[:3]:
            c["top3"] += 1
        if gold in cands[:6]:
            c["top6"] += 1
        lat.append(row["us"])
    n = c["n"]
    return {"n": n, "top1": pct(c["top1"], n), "top3": pct(c["top3"], n), "top6": pct(c["top6"], n),
            "empty": pct(c["empty"], n), "latency_us": quantiles(lat)}


# ------------------------------------------------------------------- report


def render(report):
    out = []
    w = out.append
    w(f"# Romanization benchmark ({report['split']} split)\n")
    w(f"Engine commit `{report['commit']}`; bn.fst has {report['bands']['entries']:,} entries.\n")
    w("## Active word\n")
    w("Slot 0 is what space commits with auto-insert off (the default). "
      "top-3 is what an iPhone strip shows.\n")
    w("| set | n | det-exact | top-1 | top-3 | top-5 | commit (auto-insert on) | gold in bn.fst |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, r in report["active"].items():
        s = r["summary"]
        w(f"| {name} | {s['n']:,} | {s['det_exact']} | {s['top1']} | {s['top3']} | {s['top5']} | "
          f"{s['commit_autoinsert']} | {s['gold_in_lexicon']} |")
    w("")
    for name, r in report["active"].items():
        w(f"### {name}\n")
        w(SET_NOTES[name] + ".\n")
        w("| gold frequency band | share | det-exact | top-1 | top-3 | top-5 |")
        w("|---|---:|---:|---:|---:|---:|")
        for band, b in r["bands"].items():
            w(f"| {band} | {b['share']} | {b['det_exact']} | {b['top1']} | {b['top3']} | {b['top5']} |")
        w("")
        w("Why top-3 missed: " + "; ".join(f"{k} {v['share_of_misses']}%" for k, v in r["top3_miss_cause"].items()) + ".\n")
        w("Baseline-to-gold edit distance on misses (codepoints): "
          + "; ".join(f"{k}: {v['share_of_misses']}%" for k, v in r["top3_miss_baseline_distance"].items()) + ".\n")
        if r["top3_miss_roman_shape"]:
            w("Roman shape of misses: " + "; ".join(f"{k} {v['share_of_misses']}%" for k, v in r["top3_miss_roman_shape"].items()) + ".\n")
        s = r["summary"]
        w(f"Opt-in auto-insert fixes {s['autoinsert_fixed']}% of rows and breaks {s['autoinsert_broke']}% (baseline was right).\n")
        w("| miss class | share of misses | sole cause | example (roman: baseline → gold) |")
        w("|---|---:|---:|---|")
        for k, v in list(r["top3_miss_classes"].items())[:16]:
            ex = "; ".join(f"{e['roman']}: {e['baseline']} → {e['gold']}" for e in v["examples"][:3])
            w(f"| {k} | {v['share_of_misses']} | {v['sole_class']} | {ex} |")
        w("")
        w("Most frequent misses: " + "; ".join(
            f"{m['roman']} → {m['gold']} (got {m['baseline']}, {m['count']}x)" for m in r["most_frequent_top3_misses"][:15]) + ".\n")
        lat = r["latency_us"]["suggest_detailed"]
        w(f"suggest_detailed latency (µs, this machine): p50 {lat['p50']}, p90 {lat['p90']}, "
          f"p99 {lat['p99']}, max {lat['max']}.\n")
    w("## Roman features (top-3 by presence, dakshina-sent and banglatlit)\n")
    w("| feature | dakshina-sent n | top-3 | banglatlit n | top-3 |")
    w("|---|---:|---:|---:|---:|")
    ds = report["active"].get("dakshina-sent", {}).get("roman_features", {})
    bt = report["active"].get("banglatlit", {}).get("roman_features", {})
    for k in ROMAN_FEATURES:
        a, b = ds.get(k, {}), bt.get(k, {})
        w(f"| {k} | {a.get('n', 0):,} | {a.get('top3')} | {b.get('n', 0):,} | {b.get('top3')} |")
    w("")
    if report.get("next"):
        w("## Next word\n")
        w("Model-only `suggest_for_context` over the committed gold prefix; no personal overlay.\n")
        w("| set | n | top-1 | top-3 | top-6 | empty | p50 µs | p99 µs |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, r in report["next"].items():
            w(f"| {name} | {r['n']:,} | {r['top1']} | {r['top3']} | {r['top6']} | {r['empty']} | "
              f"{r['latency_us']['p50']} | {r['latency_us']['p99']} |")
        w("")
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="directory written by run.sh")
    p.add_argument("--prepared", required=True)
    p.add_argument("--split", default="test")
    args = p.parse_args()

    with open(os.path.join(args.run, "bands.json"), encoding="utf-8") as f:
        bands = json.load(f)
    report = {"split": args.split, "commit": os.path.basename(os.path.normpath(args.run)).rsplit("-", 1)[0],
              "bands": bands, "active": {}, "next": {}}
    all_failures = []
    for name in SETS:
        path = os.path.join(args.run, f"{name}.active.jsonl")
        if os.path.exists(path):
            report["active"][name], failures = score_active(load_jsonl(path), bands)
            all_failures += failures
    for name in NEXT_SETS:
        path = os.path.join(args.run, f"{name}.next.jsonl")
        if os.path.exists(path):
            report["next"][name] = score_next(load_jsonl(path))

    with open(os.path.join(args.run, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.run, "failures.tsv"), "w", encoding="utf-8") as f:
        f.write("id\troman\tbaseline\tgold\tgold_freq\tcause\tclasses\tbar\n")
        for row in all_failures:
            f.write("\t".join(row) + "\n")
    md = render(report)
    with open(os.path.join(args.run, "report.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
