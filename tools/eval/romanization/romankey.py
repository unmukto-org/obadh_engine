"""Loose consonant-skeleton keys for roman and Bangla words.

Both sides reduce to consonant classes that merge the distinctions casual
typists do not make (dental/retroflex, aspiration, s/sh/ss, j/z/ya, b/v/bh,
p/ph/f, doubled letters), with vowels returned separately in coarse form.
prepare.py uses it to align sentence tokens and probe_lexicon_key.py to search
bn.fst. It is independent of the engine's rules.
"""

import unicodedata


NUKTA = "\u09bc"
HASANT = "\u09cd"
CONS = {
    "ক": "k", "খ": "k", "গ": "g", "ঘ": "g", "ঙ": "N", "চ": "c", "ছ": "c", "জ": "j", "ঝ": "j",
    "ঞ": "n", "ট": "t", "ঠ": "t", "ড": "d", "ঢ": "d", "ণ": "n", "ত": "t", "থ": "t", "দ": "d",
    "ধ": "d", "ন": "n", "প": "p", "ফ": "p", "ব": "b", "ভ": "b", "ম": "m", "য": "j", "র": "r",
    "ল": "l", "শ": "s", "ষ": "s", "স": "s", "হ": "h", "ৎ": "t", "ং": "N",
}
VOWEL = {
    "অ": "o", "আ": "a", "া": "a", "ই": "i", "ঈ": "i", "ি": "i", "ী": "i", "উ": "u", "ঊ": "u",
    "ু": "u", "ূ": "u", "ঋ": "ri", "ৃ": "ri", "এ": "e", "ে": "e", "ঐ": "oi", "ৈ": "oi",
    "ও": "o", "ো": "o", "ঔ": "ou", "ৌ": "ou",
}


def bangla_keys(word):
    """(consonant skeleton, coarse vowel sequence) for a Bangla word."""
    word = unicodedata.normalize("NFC", word)
    word = word.replace("ক্ষ", "k").replace("জ্ঞ", "g")
    skel, vowels = [], []
    chars = list(word)
    i = 0
    while i < len(chars):
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if ch in ("k", "g"):
            skel.append(ch)
        elif nxt == NUKTA:
            if ch in ("ড", "ঢ"):
                skel.append("r")
            # য় is a glide; drop it like roman y/w.
            i += 1
        elif ch == HASANT:
            # ya-phola and ba-phola after a consonant are not typed as consonants.
            if nxt in ("য", "ব") and (i + 2 >= len(chars) or chars[i + 2] != NUKTA):
                if nxt == "য" and i + 2 < len(chars) and chars[i + 2] == "া":
                    vowels.append("e")
                    i += 1
                i += 1
        elif ch in ("\u098b", "\u09c3"):
            # ঋ / ৃ is typed "ri": a consonant r plus an i.
            skel.append("r")
            vowels.append("i")
        elif ch in CONS:
            skel.append(CONS[ch])
        elif ch in VOWEL:
            vowels.append(VOWEL[ch])
        i += 1
    return collapse(skel), vowels


ROMAN_DIGRAPHS = [
    ("chh", "c"), ("kh", "k"), ("gh", "g"), ("ng", "N"), ("ch", "c"), ("jh", "j"), ("th", "t"),
    ("dh", "d"), ("rh", "r"), ("ph", "p"), ("bh", "b"), ("sh", "s"),
]
ROMAN_SINGLE = {
    "k": "k", "q": "k", "c": "c", "g": "g", "j": "j", "z": "j", "t": "t", "d": "d", "n": "n",
    "p": "p", "f": "p", "b": "b", "v": "b", "m": "m", "r": "r", "l": "l", "s": "s", "h": "h",
    "x": "ks",
}
ROMAN_VOWELS = [("ou", "ou"), ("au", "ou"), ("oi", "oi"), ("ai", "oi"), ("aa", "a"), ("ee", "i"),
                ("ii", "i"), ("oo", "u"), ("uu", "u"), ("ri", None), ("a", "a"), ("e", "e"),
                ("i", "i"), ("o", "o"), ("u", "u")]


def roman_keys(roman):
    skel, vowels = [], []
    i = 0
    while i < len(roman):
        for dg, key in ROMAN_DIGRAPHS:
            if roman.startswith(dg, i):
                skel.append(key)
                i += len(dg)
                break
        else:
            for v, key in ROMAN_VOWELS:
                if key is not None and roman.startswith(v, i):
                    vowels.append(key)
                    i += len(v)
                    break
            else:
                ch = roman[i]
                if ch in ROMAN_SINGLE:
                    skel.extend(ROMAN_SINGLE[ch])
                i += 1
    return collapse(skel), vowels


def collapse(seq):
    out = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return "".join(out)


def skeleton_similarity(roman, bangla):
    """1 - normalized edit distance between the two consonant skeletons."""
    a, b = roman_keys(roman)[0], bangla_keys(bangla)[0]
    if not a and not b:
        return 1.0
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i]
        for j in range(1, m + 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1])))
        prev = cur
    return 1.0 - prev[m] / max(n, m)
