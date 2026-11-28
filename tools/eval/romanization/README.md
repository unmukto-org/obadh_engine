# Romanization benchmark

Measures how often Obadh offers the word a person meant when they type Bangla
in their own romanization. It uses open data written by people, not
romanizations generated from Obadh's own rules, and it runs the engine through
the C ABI that the iOS keyboard calls.

This directory only measures. Nothing here changes engine behavior or artifacts.

## Datasets

None of these files are committed. Download them into a directory outside every
repository (default `~/Dev/obadh-romanization-data`) and treat them as untrusted
input: run Python with `-I` and keep scripts out of the data directory.

| set | source | license | romanization | gold Bangla |
|---|---|---|---|---|
| `dakshina-sent` | [Google Dakshina v1.0](https://github.com/google-research-datasets/dakshina), `bn/romanized` | CC BY-SA 4.0 | native speakers romanized Wikipedia sentences | the original Wikipedia text |
| `dakshina-lex` | Dakshina, `bn/lexicons` | CC BY-SA 4.0 | several annotators per word, out of context | the prompted word |
| `banglatlit` | [BanglaTLit](https://github.com/farhanishmam/BanglaTLit) (EMNLP 2024 Findings) | MIT (repository); comments scraped from TrickBD and other social sites | real user comments | hired annotators back-transliterated with a Google-transliterate-assisted tool; experts checked a sample |
| `aksharantar-freq` | [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar), `ben_test.json`, source `AK-Freq` | CC BY (manually collected subset) | annotators, Indian transliteration style | the prompted word |

```bash
root=~/Dev/obadh-romanization-data
mkdir -p $root/dakshina $root/aksharantar $root/banglatlit
curl -L -o $root/dakshina/dakshina_dataset_v1.0.tar \
  https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar   # 2.0 GB
tar -xf $root/dakshina/dakshina_dataset_v1.0.tar -C $root/dakshina \
  dakshina_dataset_v1.0/bn dakshina_dataset_v1.0/README.md
curl -L -o $root/aksharantar/ben.zip \
  https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/ben.zip    # 33 MB
unzip -q $root/aksharantar/ben.zip -d $root/aksharantar/extracted
for f in BanglaTLiT_test.csv BanglaTLiT_val.csv BanglaTLit_train.csv; do
  curl -L -o $root/banglatlit/$f \
    https://raw.githubusercontent.com/farhanishmam/BanglaTLit/f780fcdd5176ddfe6364ffe7948acb6a1c2ea58e/data/$f
done
```

## Running

```bash
tools/eval/romanization/run.sh test      # report numbers from this split
tools/eval/romanization/run.sh dev       # tune against this split only
```

`run.sh` prepares the TSVs, builds the harness, runs every set and writes
`report.md`, `report.json` and `failures.tsv` to
`$OBADH_EVAL_DATA/runs/<commit>-<split>/`. It reads `bn.fst`,
`en_bn_loanwords.fst`, `translit.bin` and `autosuggest-ngram-c64.bin` from this
checkout's `data/`. Set `OBADH_DATA` to use another checkout's resolved data,
and `OBADH_TRANSLIT=` (empty) to measure without the transliteration channel.
A full test run takes about five minutes on an M-series Mac.

## What is measured

Each row is a (roman, gold) word pair. The harness lowercases the roman word,
applies the client's khanda-ta rewrite, and calls `obadh_transliterate`,
`obadh_autocorrect_suggest_detailed` and `obadh_autocorrect_word_frequency`.
`score.py` then builds the strip the way `KeyboardComposer` does: the
deterministic baseline first, then the corrections, with an exact English
loanword moved to the front.

- `det-exact`: the baseline equals the gold word.
- `top-k`: the gold word is in the first k strip slots. top-1 is what space
  commits with the default settings; an iPhone shows 3 slots.
- `commit (auto-insert on)`: what space commits with the opt-in
  `AutoInsertGate` policy.
- `gold in bn.fst`: lexicon coverage, which bounds what any lexicon channel can
  return.
- Frequency bands rank the gold word within bn.fst.
- Misses are classified by aligning baseline and gold over orthographic units
  (`score.py`, `classify_miss`). A miss can carry several classes.
- Next word: `obadh_autosuggest_suggest_for_context` on the gold prefix of each
  sentence, model only, from the second word on.

Both sides are compared after NFC with ZWJ and ZWNJ removed. NFC decomposes
ড় ঢ় য় into base plus nukta, which matches what the engine emits and bn.fst
stores.

## Baseline

Engine 0.11.0 (`bn.fst` fingerprint `e38a2b18aab9c595`, `translit.bin`
`5a2ee5ad2b64f3a6`, n-gram `952995078c1319ca`), test split:

| set | n | det-exact | top-1 | top-3 | top-5 | commit (auto-insert on) | gold in bn.fst |
|---|---:|---:|---:|---:|---:|---:|---:|
| dakshina-sent | 56,957 | 40.4 | 42.9 | 95.2 | 96.4 | 83.2 | 98.5 |
| banglatlit | 21,507 | 38.5 | 47.8 | 93.0 | 94.7 | 75.5 | 96.4 |
| dakshina-lex | 9,228 | 11.8 | 12.5 | 83.8 | 88.8 | 57.5 | 100.0 |
| aksharantar-freq | 1,136 | 2.7 | 2.6 | 57.7 | 59.6 | 45.5 | 62.3 |

Next word, top-1/top-3: dakshina-sent 10.9/18.5, banglatlit 9.0/16.2.

Engine 0.10.0 without the transliteration channel (`OBADH_TRANSLIT=`) had
top-3 of 67.6, 59.4, 43.7 and 29.4.

## Caveats

- Dakshina text comes from Wikipedia, which is also one source of bn.fst and
  the n-gram corpus. Its coverage and next-word numbers are likely optimistic.
- BanglaTLit sentences whose token counts differ between the two sides are
  skipped (about a third). The remaining sentences favor one-to-one spellings.
- BanglaTLit gold spellings were produced with a Google-assisted tool, so they
  lean toward that tool's choices for English loanwords.
- Latency is measured on the development machine, not a phone.

`probe_lexicon_key.py` (run it after `run.sh`, on a lexicon written by
`obadh_romanization_eval dump --fst bn.fst`) is a measurement probe, not a design: it reports how many
gold words a deliberately loose consonant-skeleton lookup into bn.fst can reach
and how a naive frequency ranking orders them.
