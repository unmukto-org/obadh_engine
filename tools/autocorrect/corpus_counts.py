#!/usr/bin/env python3
"""Word counts for the lexicon from the language model's training text.

Runs where the text is (the private corpus host); only counts leave it. Reads the tokenized
sentence files (source, document_id, sentence_id, token_count, tokens) and writes, for every
Bangla word seen at least --min-count times, its count and the number of documents it appears in,
per source group:

  word  ebl  news  wiki  coll  ebl_docs  news_docs  wiki_docs  coll_docs

Groups: ebl (the book corpus, training documents only), news, wiki, coll (BanglaTLit, Tatoeba,
YouTube: colloquial text). The public epub file repeats books that ebl holds and ebl-dialogue is
drawn from ebl, so both are skipped. Like the model's text (prep_lm_text.py), a sentence that
shares a 5-gram (or, if shorter, all its words) with a benchmark dev or test sentence is dropped.

--clean SRC[,SRC] sanitizes those sources mechanically (no language rules): it drops fragments of
fewer than --clean-min-tokens tokens (list items, headings, captions), lines repeated in
--clean-max-docs or more documents (templates), and lines where fewer than --clean-bangla of the
tokens are Bangla words (tables, references, numbers). --sources limits the run to some sources.

  corpus_counts.py --sentences DIR --documents documents.json --prepared DIR --out counts.tsv
"""
import argparse, collections, glob, gzip, json, os, sys, unicodedata
from multiprocessing import Pool

GROUPS = {"ebl": "ebl", "news": "news", "wiki": "wiki", "banglatlit": "coll", "tatoeba": "coll",
          "youtube": "coll"}
ORDER = ["ebl", "news", "wiki", "coll"]
N = 5
JOINERS = {"‌", "‍"}


def bangla(c):
    return "ঀ" <= c <= "৿"


def word_of(tok):
    """The token without surrounding punctuation, if it is a Bangla word (letters of the Bengali
    block and joiners, at least one letter that is not a digit)."""
    tok = unicodedata.normalize("NFC", tok)
    i, j = 0, len(tok)
    while i < j and not bangla(tok[i]):
        i += 1
    while j > i and not bangla(tok[j - 1]):
        j -= 1
    w = tok[i:j]
    if not w or any(not (bangla(c) or c in JOINERS) for c in w):
        return None
    if all("০" <= c <= "৯" or c in JOINERS for c in w):
        return None
    return w


def filter_form(w):
    return unicodedata.normalize("NFC", w).replace("‌", "").replace("‍", "")


def grams(toks):
    if len(toks) < N:
        return {tuple(toks)}
    return {tuple(toks[i:i + N]) for i in range(len(toks) - N + 1)}


def banned_grams(prepared):
    sents = {}
    for path in glob.glob(f"{prepared}/*-sent.*.tsv") + glob.glob(f"{prepared}/banglatlit.*.tsv"):
        for line in open(path, encoding="utf-8"):
            f = line.rstrip("\n").split("\t")
            if len(f) < 3:
                continue
            sid, pos = f[0].rsplit(":", 1)
            sents.setdefault(sid, {})[int(pos)] = filter_form(f[2])
    banned = set()
    for d in sents.values():
        banned |= grams([w for _, w in sorted(d.items())])
    return banned


def repeated_lines(path, max_docs):
    """Hashes of the lines that occur in max_docs or more documents."""
    seen = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            h = hash(p[4])
            docs = seen.get(h)
            if docs is None:
                seen[h] = {p[1]}
            elif len(docs) < max_docs:
                docs.add(p[1])
    return {h for h, d in seen.items() if len(d) >= max_docs}


def count(job):
    path, train_docs, banned, clean = job
    counts, docs, last = collections.Counter(), collections.Counter(), {}
    kept = dropped = cleaned = 0
    repeated = repeated_lines(path, clean["max_docs"]) if clean else set()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 5:
                continue
            doc = p[1]
            if train_docs is not None and doc not in train_docs:
                continue
            toks = p[4].split()
            if grams([filter_form(t) for t in toks]) & banned:
                dropped += 1
                continue
            words = [word_of(t) for t in toks]
            if clean and (len(toks) < clean["min_tokens"] or hash(p[4]) in repeated
                          or sum(w is not None for w in words) < clean["bangla"] * len(toks)):
                cleaned += 1
                continue
            kept += 1
            for w in words:
                if w is None:
                    continue
                counts[w] += 1
                if last.get(w) != doc:
                    last[w] = doc
                    docs[w] += 1
    return os.path.basename(path).split(".")[0], counts, docs, kept, dropped, cleaned


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--documents", required=True)
    ap.add_argument("--prepared", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--sources", default="", help="only these sources (comma-separated)")
    ap.add_argument("--clean", default="", help="sanitize these sources (comma-separated)")
    ap.add_argument("--clean-min-tokens", type=int, default=4)
    ap.add_argument("--clean-max-docs", type=int, default=3)
    ap.add_argument("--clean-bangla", type=float, default=0.8)
    a = ap.parse_args()
    meta = json.load(open(a.documents))
    train = {k for k, v in meta.items() if v.get("split") == "train"}
    banned = banned_grams(a.prepared)
    print(f"train documents {len(train)}, banned grams {len(banned)}", file=sys.stderr)
    only = set(filter(None, a.sources.split(",")))
    to_clean = set(filter(None, a.clean.split(",")))
    clean = {"min_tokens": a.clean_min_tokens, "max_docs": a.clean_max_docs, "bangla": a.clean_bangla}
    jobs = []
    for src in GROUPS:
        path = os.path.join(a.sentences, f"{src}.tsv.gz")
        if os.path.exists(path) and (not only or src in only):
            jobs.append((path, train if src == "ebl" else None, banned,
                         clean if src in to_clean else None))
    total = {g: collections.Counter() for g in ORDER}
    ndocs = {g: collections.Counter() for g in ORDER}
    with Pool(len(jobs)) as pool:
        for src, c, d, kept, dropped, cleaned in pool.imap_unordered(count, jobs):
            print(f"{src}: kept {kept} sentences, dropped {dropped} (benchmark), {cleaned} (clean), "
                  f"{len(c)} words", file=sys.stderr)
            total[GROUPS[src]].update(c)
            ndocs[GROUPS[src]].update(d)
    words = set().union(*total.values())
    n = 0
    with open(a.out, "w", encoding="utf-8") as out:
        out.write("word\t" + "\t".join(ORDER) + "\t" + "\t".join(g + "_docs" for g in ORDER) + "\n")
        for w in sorted(words):
            if sum(total[g][w] for g in ORDER) < a.min_count:
                continue
            out.write(w + "\t" + "\t".join(str(total[g][w]) for g in ORDER) + "\t"
                      + "\t".join(str(ndocs[g][w]) for g in ORDER) + "\n")
            n += 1
    print(f"wrote {n} words", file=sys.stderr)


if __name__ == "__main__":
    main()
