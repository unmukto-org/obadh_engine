#!/usr/bin/env python3
"""Episodes for the personal-learning replay (design 5.2), from a held-out split of a corpus whose
documents carry a writer: one episode per writer, their documents in corpus order, each sentence a
field typed into a fresh text field, on a timing schedule.

  episodes.py --split ebl.dev.tsv.gz --documents documents.json --schedule daily
      [--max-words-per-document 20000] --out DIR

Writes DIR/fit.jsonl and DIR/eval.jsonl (writers split by a hash of their name, so no writer is in
both) in obadh-personal-replay's input format, and DIR/summary.json with counts only. Never reads
a test split: the caller passes the development split.

Schedules (the replay commits word i of a field at its time + 2i; a field starts 30 s after the
previous one ends):
  steady  one session
  daily   sessions of 40 fields, each starting a day after the previous session's start
  weekly  sessions of 40 fields, each starting a week after the previous session's start
A session that would start before the previous one ends starts 30 s after it.
"""
import argparse, collections, gzip, hashlib, json, os

T0 = 1_765_000_000
SCHEDULES = {"steady": (10**9, 0), "daily": (40, 86_400), "weekly": (40, 7 * 86_400)}


def writer(heading):
    # "title – author"; documents without an author are their own writer.
    parts = heading.rsplit(" – ", 1)
    return parts[1].strip() if len(parts) == 2 and parts[1].strip() else None


def times(lengths, per, gap):
    """Field start times for fields of the given word counts."""
    out, t, session_start, end = [], T0, T0, T0
    for n, words in enumerate(lengths):
        if n and n % per == 0:
            session_start = max(session_start + gap, end + 30)
            t = session_start
        elif n:
            t = end + 30
        out.append(t)
        end = t + 2 * words
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--documents", required=True)
    ap.add_argument("--schedule", choices=sorted(SCHEDULES), required=True)
    ap.add_argument("--max-words-per-document", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert "test" not in os.path.basename(a.split), "the replay never reads a test split"
    meta = json.load(open(a.documents, encoding="utf-8"))

    docs = collections.OrderedDict()
    for line in gzip.open(a.split, "rt", encoding="utf-8"):
        source, doc, _, _, tokens = line.rstrip("\n").split("\t", 4)
        if source == "source":
            continue
        docs.setdefault(doc, []).append(tokens)

    by_writer = collections.OrderedDict()
    for doc, sentences in docs.items():
        key = doc.split(":", 1)[1] if doc not in meta else doc
        heading = (meta.get(doc) or meta.get(key) or {}).get("heading", "")
        w = writer(heading) or f"doc:{doc}"
        kept, n = [], 0
        for s in sentences:
            words = s.split()
            if n + len(words) > a.max_words_per_document:
                break
            kept.append(s)
            n += len(words)
        if kept:
            by_writer.setdefault(w, []).append(kept)

    per, gap = SCHEDULES[a.schedule]
    os.makedirs(a.out, exist_ok=True)
    out = {p: open(os.path.join(a.out, f"{p}.jsonl"), "w", encoding="utf-8") for p in ("fit", "eval")}
    summary = {p: {"writers": 0, "authors": 0, "documents": 0, "fields": 0, "words": 0,
                   "words_by_authors": 0} for p in out}
    for w, documents in by_writer.items():
        part = "fit" if hashlib.sha256(w.encode()).digest()[0] % 2 == 0 else "eval"
        kind = "document" if w.startswith("doc:") else "author"
        flat = [(d, s) for d, sentences in enumerate(documents) for s in sentences]
        starts = times([len(s.split()) for _, s in flat], per, gap)
        fields = [[t, d, s] for t, (d, s) in zip(starts, flat)]
        gid = hashlib.sha256(w.encode()).hexdigest()[:12]  # no names in the output
        out[part].write(json.dumps({"id": f"w{gid}", "group": gid, "kind": kind, "fields": fields},
                                   ensure_ascii=False) + "\n")
        s = summary[part]
        words = sum(len(f[2].split()) for f in fields)
        s["writers"] += 1; s["authors"] += kind == "author"; s["documents"] += len(documents)
        s["fields"] += len(fields); s["words"] += words
        s["words_by_authors"] += words if kind == "author" else 0
    for f in out.values():
        f.close()
    summary["schedule"] = a.schedule
    summary["max_words_per_document"] = a.max_words_per_document
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
