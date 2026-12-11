#!/usr/bin/env python3
"""Write the parity script: a deterministic list of calls that both transports run.

    python3 tools/parity/generate.py [--seed N] [--typing N] > ops.json

Every call names its handles (models m*, stores p*, sessions s*) and its arguments. Text is
well-formed Unicode only, because the C ABI takes UTF-8 bytes and the web build takes UTF-16
strings: malformed text is a different input on each side and is tested by each transport's own
tests. The script covers typing (every prefix of every word, with the text committed so far),
next words, scores, learning and its receipts, the personal store's export, import and clear, and
every refusal both transports share.
"""

import argparse
import json
import os
import random
import sys

# Romanized words and phrases a person types, with the casual spellings people use.
ROMAN = """
ami tumi apni amra tomra apnara se tara ke ki keno kothay kokhon kemon kibhabe
bhalo valo kharap shundor sundor boro choto notun puran onek kom shob kichu kichui
bangla banglades bangladesh dhaka kolkata chittagong shilpo shahitto kobita golpo
bhalobashi valobashi bhalobasha prem bondhu bondhura baba ma bhai bon chele meye
khabo khai khacchi kheyechi jabo jai jacchi gechi ashbo ashi asho eso bosho dekho
korbo kori korchi korechi bolbo boli bolchi bolechi porbo pori porchi likhbo likhi
ajke aj kal porshu shokal bikel shondha raat din shoptaho mash bochor
bazare bajar dokan ghor bari school kolej office rasta gari bus train
karon tai kintu ebong o ba jodi tobe tokhon ekhon ekhane okhane shekhane
dhonnobad shubho shuvo noboborsho eid puja biye jonmodin
computer keyboard server license internet mobile phone message
khub beshi ektu ekdom thik achha accha hmm haha
amar tomar tar tader amader tomader apnar
""".split()

SENTENCES_BN = [
    "",
    "আমি",
    "আমি ",
    "আমি তোমাকে ভালোবাসি ",
    "আজকে আমরা বাজারে যাব। ",
    "তুমি কেমন আছ? ",
    "বাংলাদেশ আমার দেশ, ",
    "সে বলল, \"আমি আসব\" ",
    "ধন্যবাদ! ",
    "কাল সকালে অফিসে যেতে হবে ",
    "আমার নাম ",
    "এটা খুব সুন্দর ",
    "hello আমি ",
    "১২৩ টাকা ",
    "ভালো 🙂 ",
    "\n\nনতুন অনুচ্ছেদ ",
    "আমি\tতুমি ",
]

# Keys that test the edges: escapes, digits, punctuation, other scripts, the bounds.
EDGE_KEYS = [
    "",
    " ",
    "a",
    "A",
    "kSh",
    "rrk",
    "ut``pol",
    "utqpol",
    "123",
    "bhalo?",
    "ki!",
    "o.k",
    "ami,",
    "x" * 64,
    "x" * 65,
    "আ" * 64,
    "আ" * 86,
    "ক",
    "café",
    "naïve",
    "🙂",
    "a🙂b",
    "\u0000",
    "‍",
    "ﬁ",
    "ẞ",
]


def random_keys(rng: random.Random) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789`.,?!'-_ "
    n = rng.randint(1, 14)
    return "".join(rng.choice(alphabet) for _ in range(n))


def long_committed(rng: random.Random) -> str:
    words = [s.strip() for s in SENTENCES_BN if s.strip()]
    out = []
    while sum(len(w.encode()) + 1 for w in out) < 4200:
        out.append(rng.choice(words))
    return " ".join(out) + " "


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--typing", type=int, default=120, help="words typed key by key")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    ops: list[dict] = []

    def op(name: str, **kw) -> int:
        ops.append({"op": name, **kw})
        return len(ops) - 1

    # Models: the full set, the lexicon alone, and a damaged optional part.
    op("open", model="m0", files="all")
    op("open", model="m1", files=["bn.fst"])
    op("open", model="m2", files=["bn.fst", "ranker.obrank"])
    op("open", model="m3", files="all", junk=["obadh-lm.obnlm"])
    op("open", model="m4", files="all", junk=["bn_emoji.bin"])
    op("open", model="mx", files=[])
    for m in ["m0", "m1", "m2", "m3", "m4"]:
        op("parts", model=m)
        op("fingerprint", model=m)

    op("personal", p="p0")
    op("personal", p="p1")
    op("session", s="s0", model="m0", p="p0")
    op("session", s="s1", model="m0", p=None)
    op("session", s="s2", model="m1", p=None)
    op("session", s="s3", model="m3", p="p1")

    # Free functions.
    for text in ROMAN[:40] + EDGE_KEYS + [s for s in SENTENCES_BN]:
        op("transliterate", text=text)
        op("transliterate_lenient", text=text)
        op("transliterate_keys", keys=text)

    # Smileys: every alias and every proper prefix, in both modes and with Bangla digits, then
    # tokens that are none and a mode the engine does not know.
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    groups = json.load(open(os.path.join(root, "data", "emoticons", "emoticons.json"), encoding="utf-8"))
    aliases = sorted({a for g in groups for a in g["emoticons"]})
    bangla = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
    probes = sorted({a[:k] for a in aliases for k in range(1, len(a) + 1)})
    for keys in probes:
        op("smiley", keys=keys, mode=0)
        if keys.translate(bangla) != keys:
            op("smiley", keys=keys.translate(bangla), mode=1)
            op("smiley", keys=keys.translate(bangla), mode=0)
    for keys in ["", " :)", ":) ", "hi:)", ":):)", "😃", "বাংলা", "৩", "x" * 300]:
        op("smiley", keys=keys, mode=1)
    op("smiley", keys=":)", mode=2)

    # Typing: every prefix of each word after the text committed so far, then next words. Text
    # arguments are either a string or {"var": name}; "commit" appends the literal of its keys and a
    # space to "typing", keeping the text before it in "before" and the literal in "literal", so
    # each runner builds the committed text with its own transport.
    typing, before, literal = {"var": "typing"}, {"var": "before"}, {"var": "literal"}
    receipts = []
    for i in range(args.typing):
        word = rng.choice(ROMAN)
        session = rng.choice(["s0", "s0", "s1", "s2", "s3"])
        for k in range(1, len(word) + 1):
            op("rank", s=session, committed=typing, keys=word[:k],
               mode=1 if rng.random() < 0.5 else 0, gate=rng.choice([1, 3, 8]))
        op("commit", keys=word)
        op("word_emoji", model=rng.choice(["m0", "m1", "m4"]), text=literal)
        op("word_emoji", model="m0", text=typing)
        op("suggest", s=session, committed=typing, keys="", limit=rng.choice([0, 1, 5, 8, 20]),
           now=1_000 + i)
        if rng.random() < 0.6:
            receipts.append(op("learn", p="p0", model=rng.choice(["m0", None]), committed=before,
                               word=literal, event=rng.choice([0, 1, 2, 3, 4]), now=1_000 + i))
        if receipts and rng.random() < 0.15:
            op("unlearn", p="p0", receipt_of=rng.choice(receipts))
        if rng.random() < 0.2:
            op("sync", s=session, committed=typing)

    # Next words with personal evidence after the context (design 5.2): words used often enough
    # after one context, a word the model does not know, two spellings of one word, a sentence
    # start, then the lists at several widths.
    for k in range(40):
        for committed, word in [("আমি ", "ভালো"), ("আমি ", "মিতুলরানি"), ("", "আমি"),
                                ("আমি ভালো। ", "তুমি"), ("তুমি ", "র\u200dযাব" if k % 2 else "রযাব")]:
            op("learn", p="p0", model="m0", committed=committed, word=word, event=k % 3,
               now=40_000 + k)
    for committed in ["আমি ", "", "আমি ভালো। ", "তুমি ", "আমি ভালো আমি "]:
        for limit in [2, 3, 5, 8]:
            op("suggest", s="s0", committed=committed, keys="", limit=limit, now=40_100)

    # Fixed contexts: ranks, next words and scores, including the window cut.
    contexts = SENTENCES_BN + [long_committed(rng), long_committed(rng)]
    for ctx in contexts:
        for s in ["s0", "s1", "s2", "s3"]:
            op("suggest", s=s, committed=ctx, keys="", limit=8, now=50_000)
            op("score", s=s, committed=ctx,
               words=["ভালো", "আমি", "তুমি", "বাংলা", "xyz", "", "🙂", "আমার"])
        for keys in rng.sample(ROMAN, 5) + rng.sample(EDGE_KEYS, 4) + [random_keys(rng)]:
            op("rank", s="s0", committed=ctx, keys=keys, mode=1, gate=8)
    for _ in range(80):
        op("rank", s=rng.choice(["s0", "s1"]), committed=rng.choice(contexts),
           keys=random_keys(rng), mode=rng.choice([0, 1]), gate=rng.choice([0, 1, 5, 8, 100]))

    # Refusals both transports share.
    op("rank", s="s0", committed="", keys="bhalo", mode=2, gate=1)
    op("rank", s="s0", committed="", keys="x" * 65, mode=1, gate=1)
    op("suggest", s="s0", committed="আমি ", keys="b", limit=5, now=1)
    op("score", s="s0", committed="", words=["a"] * 65)
    op("score", s="s0", committed="", words=["a" * 257])
    op("score", s="s0", committed="", words=["অ" * 85] * 64)
    op("score", s="s0", committed="", words=["a" * 256] * 64)
    op("score", s="s2", committed="", words=["ভালো"])
    op("learn", p="p0", model="m0", committed="", word="ভালো", event=9, now=1)
    op("sync", s="s2", committed="আমি ")

    # Model calls.
    for keys in ROMAN[:60] + EDGE_KEYS:
        op("detailed", model=rng.choice(["m0", "m1"]), keys=keys, limit=rng.choice([0, 1, 4, 8, 50]))
    for word in ["বাংলা", "আমি", "ভালো", "বাংলাদেশ", "xyz", "", "ক", "আ" * 86]:
        op("alternatives", model="m0", word=word, limit=4)
        op("frequency", model="m0", word=word)
        op("word_emoji", model="m0", text=word)
    for word in [" বাংলা\n", "আ\u200dমি", "\u200c", "ভালে\u09be"]:
        op("word_emoji", model="m0", text=word)
    # Phrases: the longest key of the last three words. Horizontal white space joins them; a line
    # break, punctuation, a symbol or a run that is not a Bangla word ends the phrase; the last
    # 4,096 bytes are read and a word the window cuts is not.
    for text in ["শুভ কামনা", "আজ শুভ জন্মদিন", "শুভ", "শুভ। জন্মদিন", "শুভ জন্মদিন।",
                 "৩ শুভ কামনা", "এক দুই তিন চার শুভ কামনা", "শুভ  কামনা ", "শুভ \u200c কামনা",
                 "শু\u200dভ জন্মদিন", "হ্যাঁ,শুভ কামনা", "❤️শুভ কামনা", "1️⃣শুভ", "শুভ,কামনা", "শুভ কামনা!", "শুভ১ কামনা",
                 "শুভ ৩", "শুভ\tকামনা", "শুভ\nকামনা", "শুভ\r\nকামনা", "শুভ\u2028কামনা",
                 "শুভ কামনা\n", "শুভ কামনা \r\n", "শুভ কামনা🍀", "abcশুভ",
                 "আমি " * 408 + "শুভ", "আমি " * 410 + "শুভ", "আমি " * 2000 + "শুভ কামনা",
                 "ক" * 10 + "শুভ" + " " * 4087]:
        for m in ["m0", "m1", "m4"]:
            op("word_emoji", model=m, text=text)

    # The personal store: protection, export, import, clear, receipts across a clear.
    for w in ["ভালো", "আমি", "কম্পিউটার", "xyz"]:
        op("is_protected", p="p0", word=w, now=10_000)
    op("restore", p="p0", word="কম্পিউটার", score=2.5, updated=9_000, now=10_000)
    op("restore", p="p0", word="", score=2.5, updated=9_000, now=10_000)
    op("restore", p="p0", word="ভালো", score=-1.0, updated=9_000, now=10_000)
    op("is_protected", p="p0", word="কম্পিউটার", now=10_000)
    op("generation", p="p0")
    op("export", p="p0")
    op("import", p="p1", source="p0", marker="generation:p0", now=20_000)
    op("export", p="p1")
    op("import", p="p1", source="junk", marker="0", now=20_000)
    op("clear", p="p0", generation="40000")
    op("generation", p="p0")
    late = op("learn", p="p0", model="m0", committed="আমি ", word="ভালো", event=2, now=30_000)
    op("unlearn", p="p0", receipt_of=late)
    op("unlearn", p="p0", receipt_of=late)
    op("unlearn", p="p0", receipt="12345")
    op("import", p="p1", source="p0", marker="0", now=30_000)
    op("clear", p="p1", generation="18446744073709551615")
    op("generation", p="p1")
    op("export", p="p0")

    json.dump({"seed": args.seed, "ops": ops}, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
