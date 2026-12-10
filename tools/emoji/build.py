#!/usr/bin/env python3
"""Build the inline Bangla word and phrase to emoji index (bn_emoji.bin, layout OBEMOJIBN1).

A Bangla word, or a phrase of two or three words, maps to up to three emoji, best first. The
file is built from the reviewed map, data/emoji/map.tsv, checked key by key against the pinned
emoji list. The candidate pipeline proposes entries for the next review: a curated colloquial
map (data/emoji/curated.tsv) and CLDR's base Bengali annotations, with Unicode's emoji frequency
order breaking the remaining ties. Every input is pinned in data/emoji/inputs.json: a download
that fails or does not match its SHA-256 stops the build. The output is byte-deterministic.

    python3 tools/emoji/build.py                          # writes target/emoji/bn_emoji.bin
    python3 tools/emoji/build.py --check FILE             # rebuilds and compares with FILE
    python3 tools/emoji/build.py --candidates FILE.tsv    # the candidate map against the reviewed one
    python3 tools/emoji/build.py --candidates FILE.tsv --evidence EVIDENCE.tsv

Python standard library only. Downloads are cached under target/emoji/cache.
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import html
import json
import re
import struct
import sys
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "data/emoji/inputs.json"
CACHE = ROOT / "target/emoji/cache"
DEFAULT_OUT = ROOT / "target/emoji/bn_emoji.bin"
REVIEWED = ROOT / "data/emoji/map.tsv"
USER_AGENT = "obadh-emoji-builder"

MAGIC = b"OBEMOJIBN1"
LAYOUT_VERSION = 1
SEPARATOR = "\x1f"
MAX_EMOJI_PER_WORD = 3
MAX_KEY_WORDS = 3

# A word earns CLDR emoji only when some name of at most SHORT_NAME_WORDS words contains it,
# or at most FEW_EMOJI emoji carry it at all.
SHORT_NAME_WORDS = 3
FEW_EMOJI = 3
UNRANKED = 10_000

VS16 = "\ufe0f"
ZWJ = "\u200d"
ZWNJ = "\u200c"
SKIN_TONES = ("\U0001F3FB", "\U0001F3FC", "\U0001F3FD", "\U0001F3FE", "\U0001F3FF")
GENDER_SIGNS = (ZWJ + "\u2640", ZWJ + "\u2642")
# Man, woman and person: a role sequence starts with one of them and names no other person.
ROLE_HOLDERS = ("\U0001F468", "\U0001F469", "\U0001F9D1")
PEOPLE = ROLE_HOLDERS + ("\U0001F466", "\U0001F467", "\U0001F9D2")
# A Bangla word in a CLDR phrase: a run of Bengali-block characters (letters, signs, digits),
# with the joiners that normalization removes.
WORD_RUN = re.compile("[\u0980-\u09ff\u200c\u200d]+")

# Evidence classes, strongest first.
CURATED = 0
WHOLE_NAME = 1
TWO_WORD_NAME = 2
WHOLE_KEYWORD = 3
LONGER_NAME = 4
IN_KEYWORD = 5
CLASS_LABELS = {
    CURATED: "curated",
    WHOLE_NAME: "whole name",
    TWO_WORD_NAME: "two-word name",
    WHOLE_KEYWORD: "whole keyword",
    LONGER_NAME: "longer name",
    IN_KEYWORD: "inside a keyword",
}
NO_NAME = 99


def fail(message: str) -> None:
    raise SystemExit(f"build.py: {message}")


# ---------------------------------------------------------------------------------------------
# Text and emoji forms


def normalize_word(text: str) -> str:
    """The key form shared with the apps' readers: NFC, no ZWJ or ZWNJ, trimmed."""
    composed = unicodedata.normalize("NFC", text.strip())
    return composed.replace(ZWNJ, "").replace(ZWJ, "").strip()


def words_of(phrase: str) -> list[str]:
    words = []
    for run in WORD_RUN.findall(phrase):
        word = normalize_word(run)
        if len(word) >= 2:
            words.append(word)
    return words


def is_variant(emoji: str) -> bool:
    """Skin-tone and gender-sign variants; the index offers the neutral emoji only."""
    return any(tone in emoji for tone in SKIN_TONES) or any(sign in emoji for sign in GENDER_SIGNS)


def bare(emoji: str) -> str:
    """The emoji without the presentation selector, the form CLDR and the frequency page key on."""
    return emoji.replace(VS16, "")


def canonical(emoji: str) -> str:
    """Emoji with one canonical form count once; a word lists only the first of them. The form
    drops the presentation selector and skin tones, and the man, woman and person forms of one
    role (man teacher, woman teacher, teacher) share it."""
    form = bare(emoji)
    for tone in SKIN_TONES:
        form = form.replace(tone, "")
    if form[:1] in ROLE_HOLDERS and form[1:2] == ZWJ and not any(person in form[2:] for person in PEOPLE):
        form = ROLE_HOLDERS[2] + form[1:]
    return form


# ---------------------------------------------------------------------------------------------
# Inputs


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except Exception as error:  # noqa: BLE001
        fail(f"cannot download {url}: {error}")
    return b""


def fetch(name: str, entry: dict, offline: bool) -> bytes:
    """A pinned download, from the cache when its bytes match the lock."""
    expected = entry["sha256"]
    cached = CACHE / f"{name}-{expected[:16]}"
    if cached.exists():
        data = cached.read_bytes()
        if sha256(data) == expected:
            return data
    if offline:
        fail(f"{name} is not in {CACHE} and --offline forbids the download")
    data = download(entry["url"])
    actual = sha256(data)
    if actual != expected:
        fail(f"{name}: {entry['url']} has SHA-256 {actual}, the lock pins {expected}")
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(data)
    return data


def committed(entry: dict) -> Path:
    """A committed input, checked against the lock."""
    path = ROOT / entry["path"]
    if not path.exists():
        fail(f"missing {path}")
    actual = sha256(path.read_bytes())
    if actual != entry["sha256"]:
        fail(f"{entry['path']} has SHA-256 {actual}, the lock pins {entry['sha256']}")
    return path


def tsv_rows(path: Path, header: list[str]) -> list[list[str]]:
    """Rows of a data TSV: '#' lines are comments, the first other line is the header."""
    rows: list[list[str]] = []
    seen_header = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.startswith("#"):
            continue
        cells = line.split("\t")
        if not seen_header:
            if cells != header:
                fail(f"{path}:{number}: header is {cells}, expected {header}")
            seen_header = True
            continue
        if len(cells) != len(header):
            fail(f"{path}:{number}: {len(cells)} columns, expected {len(header)}")
        rows.append(cells)
    return rows


@dataclass(frozen=True)
class EmojiEntry:
    emoji: str
    order: int
    name: str


def parse_emoji_test(text: str) -> tuple[str, list[EmojiEntry]]:
    """Fully-qualified emoji in file order, without the Component group."""
    version = ""
    group = ""
    entries: list[EmojiEntry] = []
    seen: set[str] = set()
    for line in text.splitlines():
        if line.startswith("# Version:"):
            version = line.split(":", 1)[1].strip()
        elif line.startswith("# group:"):
            group = line.split(":", 1)[1].strip()
        elif line and not line.startswith("#") and group != "Component":
            codes, rest = line.split(";", 1)
            status, comment = rest.split("#", 1)
            if status.strip() != "fully-qualified":
                continue
            emoji = "".join(chr(int(code, 16)) for code in codes.split())
            if emoji in seen:
                continue
            seen.add(emoji)
            name = comment.strip().split(" ", 2)[2]
            entries.append(EmojiEntry(emoji, len(entries), name))
    if not version:
        fail("emoji-test.txt has no '# Version:' line")
    return version, entries


def parse_cldr(data: bytes) -> dict[str, tuple[list[str], list[str]]]:
    annotations = json.loads(data.decode("utf-8"))["annotations"]["annotations"]
    return {key: (value.get("tts", []), value.get("default", [])) for key, value in annotations.items()}


def load_frequency(path: Path) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for rank, emoji, _group in tsv_rows(path, ["rank", "emoji", "group"]):
        if int(rank) != len(ranks) + 1:
            fail(f"{path}: rank {rank} out of sequence")
        if bare(emoji) in ranks:
            fail(f"{path}: {emoji} listed twice")
        ranks[bare(emoji)] = int(rank)
    return ranks


def load_curated() -> dict[str, str]:
    path = ROOT / "data/emoji/curated.tsv"
    curated: dict[str, str] = {}
    for word, emoji in tsv_rows(path, ["word", "emoji"]):
        key = normalize_word(word)
        if key in curated:
            fail(f"{path}: {word} listed twice")
        curated[key] = emoji
    return curated


def load_generic() -> set[str]:
    path = ROOT / "data/emoji/generic.tsv"
    return {normalize_word(word) for (word,) in tsv_rows(path, ["word"])}


@dataclass
class Inputs:
    emoji_version: str
    emoji: list[EmojiEntry]
    cldr: dict[str, tuple[list[str], list[str]]]
    frequency: dict[str, int]
    curated: dict[str, str]
    generic: set[str]


def load_inputs(offline: bool) -> Inputs:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    sources = lock["inputs"]
    version, emoji = parse_emoji_test(fetch("emoji-test", sources["emoji_test"], offline).decode("utf-8"))
    if version != lock["emoji_version"]:
        fail(f"emoji-test.txt is version {version}, the lock says {lock['emoji_version']}")
    return Inputs(
        emoji_version=version,
        emoji=emoji,
        cldr=parse_cldr(fetch("cldr-bn", sources["cldr_annotations_bn"], offline)),
        frequency=load_frequency(committed(sources["frequency"])),
        curated=load_curated(),
        generic=load_generic(),
    )


# ---------------------------------------------------------------------------------------------
# The map


@dataclass
class Evidence:
    names: list[tuple[str, int]] = field(default_factory=list)
    keywords: list[tuple[str, int]] = field(default_factory=list)

    @property
    def whole_name(self) -> bool:
        return any(count == 1 for _, count in self.names)

    @property
    def whole_keyword(self) -> bool:
        return any(count == 1 for _, count in self.keywords)

    @property
    def name_words(self) -> int:
        return min((count for _, count in self.names), default=NO_NAME)


def collect(inputs: Inputs) -> dict[str, dict[str, Evidence]]:
    """word -> emoji -> the CLDR names and keywords of that emoji that contain the word."""
    index: dict[str, dict[str, Evidence]] = {}
    for entry in inputs.emoji:
        if is_variant(entry.emoji):
            continue
        annotation = inputs.cldr.get(bare(entry.emoji))
        if annotation is None:
            continue
        names, keywords = annotation
        for phrase in names:
            words = words_of(phrase)
            for word in dict.fromkeys(words):
                index.setdefault(word, {}).setdefault(entry.emoji, Evidence()).names.append((phrase, len(words)))
        for phrase in keywords:
            words = words_of(phrase)
            for word in dict.fromkeys(words):
                index.setdefault(word, {}).setdefault(entry.emoji, Evidence()).keywords.append((phrase, len(words)))
    return index


def admitted(owners: dict[str, Evidence]) -> bool:
    """A word earns CLDR emoji when some emoji has it as its whole name or as a whole keyword,
    and some short name contains it or few emoji carry it."""
    direct = any(evidence.whole_name or evidence.whole_keyword for evidence in owners.values())
    short = any(evidence.name_words <= SHORT_NAME_WORDS for evidence in owners.values())
    return direct and (short or len(owners) <= FEW_EMOJI)


def evidence_class(evidence: Evidence) -> int:
    if evidence.whole_name:
        return WHOLE_NAME
    if evidence.name_words == 2:
        return TWO_WORD_NAME
    if evidence.whole_keyword:
        return WHOLE_KEYWORD
    if evidence.names:
        return LONGER_NAME
    return IN_KEYWORD


@dataclass
class Candidate:
    emoji: str
    key: tuple[int, int, int, int]
    evidence: Evidence | None


def build_map(inputs: Inputs) -> tuple[dict[str, list[str]], dict[str, list[Candidate]], dict]:
    order = {entry.emoji: entry.order for entry in inputs.emoji}

    def usage(emoji: str) -> tuple[int, int]:
        return inputs.frequency.get(bare(emoji), UNRANKED), order.get(emoji, UNRANKED)

    index = collect(inputs)
    candidates: dict[str, dict[str, Candidate]] = {}
    for word, owners in index.items():
        if word in inputs.generic or not admitted(owners):
            continue
        for emoji, evidence in owners.items():
            key = (evidence_class(evidence), evidence.name_words) + usage(emoji)
            candidates.setdefault(word, {})[emoji] = Candidate(emoji, key, evidence)
    for word, emoji in inputs.curated.items():
        evidence = index.get(word, {}).get(emoji)
        candidates.setdefault(word, {})[emoji] = Candidate(emoji, (CURATED, 0, 0, 0), evidence)

    mapping: dict[str, list[str]] = {}
    ranked: dict[str, list[Candidate]] = {}
    for word, by_emoji in candidates.items():
        ordered = sorted(by_emoji.values(), key=lambda candidate: candidate.key)
        chosen: list[str] = []
        forms: set[str] = set()
        for candidate in ordered:
            form = canonical(candidate.emoji)
            if form in forms:
                continue
            forms.add(form)
            chosen.append(candidate.emoji)
            if len(chosen) == MAX_EMOJI_PER_WORD:
                break
        mapping[word] = chosen
        ranked[word] = ordered
    return mapping, ranked, index


# ---------------------------------------------------------------------------------------------
# The file


def is_bangla_letter(c: str) -> bool:
    return "\u0980" <= c <= "\u09ff" and unicodedata.category(c).startswith("L")


def is_bangla_mark(c: str) -> bool:
    return "\u0980" <= c <= "\u09ff" and unicodedata.category(c).startswith("M")


def key_problem(key: str) -> str | None:
    """Why a reviewed key cannot be stored, or None: NFC with no joiners, one to three Bangla
    words (a Bangla letter, then Bangla letters and combining marks), single spaces between them.
    The engine checks the same when it opens the file and reads text the same way."""
    if key != normalize_word(key) or unicodedata.normalize("NFC", key) != key:
        return "not normalized (NFC, no ZWJ or ZWNJ, no outer space)"
    words = key.split(" ")
    if len(words) > MAX_KEY_WORDS:
        return f"more than {MAX_KEY_WORDS} words"
    for word in words:
        if not word:
            return "a double space"
        if not is_bangla_letter(word[0]):
            return f"{word!r} does not start with a Bangla letter"
        if not all(is_bangla_letter(c) or is_bangla_mark(c) for c in word):
            return f"{word!r} has a character that is not a Bangla letter or mark"
    return None


def load_reviewed(inputs: Inputs) -> dict[str, list[str]]:
    """The reviewed map, every key and emoji checked; any problem stops the build."""
    known = {entry.emoji for entry in inputs.emoji}
    mapping: dict[str, list[str]] = {}
    problems = []
    for key, value, _note in tsv_rows(REVIEWED, ["key", "emoji", "note"]):
        emoji = value.split(" ")
        problem = key_problem(key)
        if problem is None and key in mapping:
            problem = "listed twice"
        if problem is None and not 1 <= len(emoji) <= MAX_EMOJI_PER_WORD:
            problem = f"{len(emoji)} emoji, expected 1 to {MAX_EMOJI_PER_WORD}"
        if problem is None and len(set(emoji)) != len(emoji):
            problem = "an emoji listed twice"
        if problem is None:
            unknown = [e for e in emoji if e not in known]
            if unknown:
                problem = f"not fully-qualified Emoji {inputs.emoji_version}: {' '.join(unknown)}"
        if problem:
            problems.append(f"  {key}\t{problem}")
            continue
        mapping[key] = emoji
    if problems:
        fail(f"{REVIEWED.relative_to(ROOT)}: {len(problems)} entries cannot be stored\n" + "\n".join(problems))
    return mapping


def write_candidates(path: Path, candidates: dict[str, list[str]], reviewed: dict[str, list[str]]) -> None:
    """Every key whose candidate list differs from the reviewed one: the input of the next review."""
    rows = ["key\treviewed\tcandidate\tchange"]
    for key in sorted(set(candidates) | set(reviewed), key=lambda word: word.encode("utf-8")):
        mine, theirs = reviewed.get(key), candidates.get(key)
        if mine == theirs:
            continue
        if not mine:
            change = "candidate only"
        elif not theirs:
            change = "reviewed only"
        else:
            change = "reordered" if sorted(mine) == sorted(theirs) else "different"
        rows.append(f"{key}\t{' '.join(mine or ['-'])}\t{' '.join(theirs or ['-'])}\t{change}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"{path}: {len(rows) - 1} keys where the candidates differ from the reviewed map")


def encode(mapping: dict[str, list[str]], emoji_version: str) -> bytes:
    major, _, minor = emoji_version.partition(".")
    version_code = int(major) * 100 + int(minor or 0)
    blob = bytearray()
    offsets: dict[str, int] = {}

    def intern(value: str) -> int:
        if value not in offsets:
            offsets[value] = len(blob)
            blob.extend(value.encode("utf-8"))
            blob.append(0)
        return offsets[value]

    records = []
    for key in sorted(mapping, key=lambda word: word.encode("utf-8")):
        records.append((intern(key), intern(SEPARATOR.join(mapping[key]))))
    header_size = 30
    blob_offset = header_size + len(records) * 8
    out = bytearray(
        struct.pack(
            "<10sHHIIII", MAGIC, LAYOUT_VERSION, version_code, len(records), header_size, blob_offset, len(blob)
        )
    )
    for key_offset, value_offset in records:
        out.extend(struct.pack("<II", key_offset, value_offset))
    out.extend(blob)
    return bytes(out)


def decode(data: bytes) -> dict[str, list[str]]:
    magic, layout, _version, count, records, blob, size = struct.unpack_from("<10sHHIIII", data, 0)
    if magic != MAGIC or layout != LAYOUT_VERSION:
        fail("not an OBEMOJIBN1 file")

    def text(offset: int) -> str:
        start = blob + offset
        return data[start:data.index(0, start)].decode("utf-8")

    result = {}
    for number in range(count):
        key_offset, value_offset = struct.unpack_from("<II", data, records + number * 8)
        result[text(key_offset)] = text(value_offset).split(SEPARATOR)
    return result


def describe_differences(built: dict[str, list[str]], other: dict[str, list[str]], limit: int = 40) -> list[str]:
    lines = []
    for word in sorted(set(built) | set(other), key=lambda key: key.encode("utf-8")):
        mine, theirs = built.get(word), other.get(word)
        if mine != theirs:
            lines.append(f"  {word}\tbuilt {' '.join(mine or ['-'])}\tfile {' '.join(theirs or ['-'])}")
    if len(lines) > limit:
        lines = lines[:limit] + [f"  ... and {len(lines) - limit} more"]
    return lines


# ---------------------------------------------------------------------------------------------
# Evidence export


def reason(ordered: list[Candidate], position: int) -> str:
    """What puts a candidate ahead of the next one."""
    current = ordered[position]
    if current.key[0] == CURATED:
        return "curated"
    if position + 1 >= len(ordered):
        return "only candidate" if position == 0 else "last candidate"
    following = ordered[position + 1].key
    labels = ("evidence class", "shorter name", "frequency", "Unicode order")
    for label, mine, theirs in zip(labels, current.key, following):
        if mine != theirs:
            return label
    return "Unicode order"


def write_evidence(path: Path, inputs: Inputs, mapping: dict, ranked: dict) -> None:
    names = {entry.emoji: entry.name for entry in inputs.emoji}
    order = {entry.emoji: entry.order for entry in inputs.emoji}
    columns = [
        "word", "position", "emoji", "unicode_name", "class", "rank_reason", "curated",
        "cldr_name", "name_has_word", "name_words", "keywords_with_word", "whole_keyword",
        "frequency_rank", "unicode_order",
    ]
    lines = ["\t".join(columns)]
    for word in sorted(mapping, key=lambda key: key.encode("utf-8")):
        ordered = ranked[word]
        position_of = {candidate.emoji: number for number, candidate in enumerate(ordered)}
        for slot, emoji in enumerate(mapping[word], start=1):
            candidate = ordered[position_of[emoji]]
            evidence = candidate.evidence or Evidence()
            annotation = inputs.cldr.get(bare(emoji), ([], []))
            frequency = inputs.frequency.get(bare(emoji))
            row = [
                word,
                str(slot),
                emoji,
                names.get(emoji, ""),
                CLASS_LABELS[candidate.key[0]] if candidate.key[0] == CURATED else CLASS_LABELS[evidence_class(evidence)],
                reason(ordered, position_of[emoji]),
                "yes" if inputs.curated.get(word) == emoji else "no",
                " | ".join(annotation[0]),
                "yes" if evidence.names else "no",
                str(evidence.name_words) if evidence.names else "-",
                " | ".join(phrase for phrase, _ in evidence.keywords),
                "yes" if evidence.whole_keyword else "no",
                str(frequency) if frequency else "-",
                str(order[emoji]) if emoji in order else "-",
            ]
            lines.append("\t".join(cell.replace("\t", " ") for cell in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------
# Updating the pins


def relock(offline: bool) -> None:
    """Download every URL input of the lock again and record its SHA-256 and size."""
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    for name, entry in lock["inputs"].items():
        if "url" not in entry:
            continue
        if offline:
            fail("--relock needs the network")
        data = download(entry["url"])
        if entry.get("sha256") != sha256(data):
            print(f"{name}: {entry.get('sha256')} -> {sha256(data)}")
        entry["sha256"] = sha256(data)
        entry["bytes"] = len(data)
    LOCK.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def snapshot_frequency(source: str, source_url: str, capture_url: str) -> None:
    """Parse the ranked table of Unicode's emoji frequency page into data/emoji/frequency.tsv."""
    if source.startswith(("http://", "https://")):
        page = download(source)
    else:
        page = Path(source).read_bytes()
    if page[:2] == b"\x1f\x8b":
        page = gzip.decompress(page)
    document = page.decode("utf-8")
    heading = document.find("Ranked Order by Median Frequency")
    if heading < 0:
        fail("the page has no 'Ranked Order by Median Frequency' table")
    start = document.find("<table", heading)
    end = document.find("</table>", start)
    cells = re.findall(r"<tr>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>\s*</tr>", document[start:end], re.S)
    rows = ["rank\temoji\tgroup"]
    seen: set[str] = set()
    for group, cell in cells:
        for item in html.unescape(re.sub(r"<[^>]+>", "", cell)).split():
            emoji = item.rstrip("\u2026")
            if not emoji or bare(emoji) in seen:
                continue
            seen.add(bare(emoji))
            rows.append(f"{len(rows)}\t{emoji}\t{html.unescape(group).strip()}")
    path = ROOT / "data/emoji/frequency.tsv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    lock["inputs"]["frequency"] = {
        "path": "data/emoji/frequency.tsv",
        "sha256": sha256(path.read_bytes()),
        "source_url": source_url,
        "capture_url": capture_url,
        "capture_sha256": sha256(page),
        "retrieved": datetime.date.today().isoformat(),
        "table": "2019 Ranked Order by Median Frequency",
    }
    LOCK.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path}: {len(rows) - 1} emoji")


# ---------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where to write the file")
    parser.add_argument("--check", type=Path, metavar="FILE", help="rebuild and compare with FILE; write nothing")
    parser.add_argument(
        "--candidates", type=Path, metavar="FILE", help="write the candidate map's differences from the reviewed map"
    )
    parser.add_argument("--evidence", type=Path, metavar="FILE", help="with --candidates: the per-word evidence as TSV")
    parser.add_argument("--offline", action="store_true", help="use cached downloads only")
    parser.add_argument("--relock", action="store_true", help="download the URL inputs again and rewrite their hashes")
    parser.add_argument(
        "--snapshot-frequency",
        nargs=3,
        metavar=("SOURCE", "SOURCE_URL", "CAPTURE_URL"),
        help="parse a saved or fetched frequency page into data/emoji/frequency.tsv",
    )
    args = parser.parse_args()

    if args.relock:
        relock(args.offline)
        return
    if args.snapshot_frequency:
        snapshot_frequency(*args.snapshot_frequency)
        return

    inputs = load_inputs(args.offline)
    mapping = load_reviewed(inputs)
    if args.evidence and not args.candidates:
        parser.error("--evidence describes the candidates: pass --candidates too")
    if args.candidates:
        candidates, ranked, _ = build_map(inputs)
        write_candidates(args.candidates, candidates, mapping)
        if args.evidence:
            write_evidence(args.evidence, inputs, candidates, ranked)
        return
    data = encode(mapping, inputs.emoji_version)
    if args.check:
        other = args.check.read_bytes()
        if other == data:
            print(f"{args.check}: identical ({len(mapping)} keys, SHA-256 {sha256(data)})")
            return
        lines = describe_differences(mapping, decode(other))
        print(f"{args.check}: differs from the build (file {sha256(other)}, build {sha256(data)})")
        print("\n".join(lines) if lines else "  same words and emoji, different bytes")
        raise SystemExit(1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    phrases = sum(1 for key in mapping if " " in key)
    print(f"{args.out}: {len(mapping)} keys ({phrases} phrases), {len(data)} bytes, SHA-256 {sha256(data)}")


if __name__ == "__main__":
    main()
