# Inline emoji index

`build.py` builds `bn_emoji.bin`, the inline index of the model set: a normalized Bangla word
maps to up to three emoji, best first, in the `OBEMOJIBN1` layout the apps read
(docs/design/emoji-1.0.md, section 3). The emoji panel's files are app assets and are not built
here.

## Build and check

```bash
python3 tools/emoji/build.py                          # writes target/emoji/bn_emoji.bin
python3 tools/emoji/build.py --check FILE             # rebuilds in memory and compares with FILE
python3 tools/emoji/build.py --evidence FILE.tsv      # also writes the evidence for every word
python3 tools/emoji/build.py --offline                # uses the download cache only
```

Python 3.10 or later, standard library only. Downloads are cached under `target/emoji/cache`.
The same inputs give the same bytes. `--check` prints the words that differ and exits with 1
when the files are not identical.

The evidence file has one row per word and emoji: the slot, the evidence class, what puts the
emoji ahead of the next candidate (`rank_reason`), whether it is curated, the emoji's CLDR name
and how many words it has, the CLDR keywords that contain the word, whether one of them is the
word alone, and the emoji's frequency rank and Unicode order.

## Inputs

Every input is pinned in `data/emoji/inputs.json`. A URL input is downloaded and must match its
SHA-256; a download that fails or does not match stops the build, with no fallback.

| Input | Where | Pin |
| --- | --- | --- |
| Emoji list | `emoji-test.txt`, Emoji 17.0 | URL and SHA-256 |
| CLDR base Bengali annotations | cldr-json release 48.2.3 | URL and SHA-256 |
| CLDR base English annotations | cldr-json release 48.2.3 | URL and SHA-256 (read by the apps' panel builders only) |
| Frequency order | `data/emoji/frequency.tsv` | SHA-256, source URL, archived capture and its SHA-256, retrieval date |
| Curated colloquial map | `data/emoji/curated.tsv` | committed |
| Generic words | `data/emoji/generic.tsv` | committed |

`frequency.tsv` is the "2019 Ranked Order by Median Frequency" table of Unicode's emoji
frequency page (rank, emoji, frequency group). The page is not versioned, so the table is a
committed snapshot of an archived capture.

`curated.tsv` and `generic.tsv` are product data the owner reviews like copy. A curated row puts
its emoji first for its word. A generic word maps to no CLDR emoji.

## How a word gets its emoji

1. The emoji are the fully-qualified entries of `emoji-test.txt` outside the Component group.
   Skin-tone and gender-sign variants stay out: the index offers neutral emoji.
2. Each emoji's CLDR names and keywords are found under the emoji without its presentation
   selector (U+FE0F), the form CLDR keys on. A word in a name or keyword is a run of Bangla
   letters, signs and digits, normalized like the apps' keys (NFC, no ZWJ or ZWNJ, trimmed),
   at least two characters long.
3. A word earns CLDR emoji when some emoji has it as its whole name or as a whole keyword, and
   either some name of at most three words contains it or at most three emoji carry it. A generic
   word earns none.
4. The candidates are ordered by evidence: curated; the word is the whole name; it is one of the
   two words of the name; it is a whole keyword; it is part of a longer name; it is only inside a
   keyword phrase. Then by the shorter name, then by the frequency rank (matched without the
   presentation selector), then by Unicode order.
5. Emoji that differ only by the presentation selector or a skin tone count once, and so do the
   man, woman and person forms of one role (man teacher, woman teacher, teacher). The form that
   ranks first stays. A word keeps its first three.

The file stores keys sorted by their UTF-8 bytes; each value is up to three emoji joined by
U+001F. The header records the Unicode emoji version (1700 for 17.0).

## Updating an input

- CLDR or the emoji list: change the URL in `inputs.json` (and `emoji_version` for the emoji
  list), then run `python3 tools/emoji/build.py --relock`, which downloads every URL input and
  records its SHA-256 and size. Rebuild and compare with the previous file before committing.
- Frequency: save or fetch the page, then run
  `python3 tools/emoji/build.py --snapshot-frequency SOURCE SOURCE_URL CAPTURE_URL`. SOURCE is the
  page as a URL or a saved file; the command writes `frequency.tsv` and its lock entry, with the
  page's SHA-256 and the date.
- Curated or generic words: edit the TSV, rebuild, and review the words that change with
  `--check` against the previous file.
