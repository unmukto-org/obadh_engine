---
license: mit
language:
  - bn
tags:
  - bangla
  - transliteration
  - keyboard
  - emoji
---

# Obadh engine model files

The files the [Obadh](https://github.com/unmukto-org/obadh_engine) engine reads to type Bangla on
Roman keys. The engine opens them as one set; obadh-lm, its language model, is in
[unmukto/obadh-lm](https://huggingface.co/unmukto/obadh-lm).

| File | What it is |
|---|---|
| `bn.fst` | The Bangla lexicon: 845,461 words with corpus frequencies. |
| `en_bn_loanwords.fst` | English loanwords in Bangla: 1,891 pairs under 1,852 English keys. |
| `translit.bin` | The learned Roman to Bangla transliteration channel. |
| `ranker.obrank` | The correction ranker, bound to the exact files of this set and the pinned obadh-lm. |
| `bn_emoji.bin` | Emoji for Bangla words and phrases: 3,075 entries, 323 of them phrases of two or three words, with up to three emoji each, best first. |

`manifest.json` lists every file's size and SHA-256, what built it from which inputs, and the
obadh-lm the ranker was trained with. The engine repository's `models.lock` pins one commit of
this repository and of obadh-lm; the Obadh apps and the `obadh-engine` npm library download exactly
those files and check every SHA-256.

## How they are built

- `bn.fst` and `en_bn_loanwords.fst` are built by the engine's `obadh-autocorrect` tool from the
  word lists of the Obadh autocorrect dataset, and rebuild byte for byte from them.
- `translit.bin` is trained by `tools/autocorrect/translit/train.sh` on AI4Bharat Aksharantar
  (Bangla, train, without its Dakshina rows) and BanglaTLit (train, without sentences in its
  validation or test files).
- `ranker.obrank` is trained by `tools/eval/rank` on the train and select parts of the engine's
  romanization benchmark and calibrated on its calib part. The benchmark's test part is used only
  to measure.
- `bn_emoji.bin` is built by `tools/emoji/build.py` from the engine's reviewed word and phrase
  map (`data/emoji/map.tsv`), and rebuilds byte for byte from it. Every emoji is checked against
  the Unicode Emoji 17.0 list. The map's candidates come from the Bengali annotations of Unicode
  CLDR 48.2.3, and every entry was reviewed against everyday Bangladeshi Bangla.

## Measured results

The ranker is measured on the benchmark's test part, which nothing is trained, tuned or chosen
on: 21,507 words of chat messages (BanglaTLit test, 2,481 messages) and 56,957 words of
Wikipedia sentences (Dakshina test sentences, 4,973 sentences), romanized by people. Each
earlier word of a sentence is the word an app commits with its default settings.

- **Bar 2** is what a phone's suggestion bar shows: the typed word's transliteration and one
  alternative. **Bar 5** is a tablet's or a computer's: the transliteration and four
  alternatives. A word counts when the intended word is on the bar.
- **Without the ranker** the apps order the generator's list by its own scores.
- **Slips** re-type every letter as a tap scattered 9 pt around its key, plus 0.4% stray taps;
  11 to 16% of words come out mistyped.
- Brackets give 95% intervals from a bootstrap over sentences.

| Test set | Typing | Bar 2 without | Bar 2 with ranker | Gain | Bar 5 without | Bar 5 with ranker | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| Chat | as written | 88.24% | 89.27% | +1.03 [0.78, 1.28] | 94.69% | 95.22% | +0.53 [0.40, 0.65] |
| Chat | slips | 81.24% | 84.14% | +2.90 [2.60, 3.19] | 88.27% | 90.77% | +2.50 [2.29, 2.70] |
| Wikipedia | as written | 91.43% | 92.60% | +1.17 [1.04, 1.31] | 96.35% | 96.74% | +0.39 [0.32, 0.47] |
| Wikipedia | slips | 81.89% | 86.10% | +4.21 [4.00, 4.41] | 87.87% | 91.23% | +3.36 [3.20, 3.52] |

The gain is above zero in every set, typing variant and context measured. The ranker's
probability that none of the shown words is right matches what happens (5.0% predicted, 4.8%
observed over 313,856 words). On chat its confidence in its first choice runs high in the middle
of the scale: at 65% it is right about 56% of the time.

## Licence and credits

The files are released under the MIT licence. Their sources keep their own licences:

- `bn.fst`: word counts over Bangla books, Wikipedia (CC BY-SA 4.0) and news text, from the
  [Obadh autocorrect dataset](https://github.com/unmukto-org/obadh_autocorrect_dataset).
- `en_bn_loanwords.fst`: reviewed English to Bangla pairs from the same dataset; the evidence for
  each pair (published usage, Chromium's Bangla translations) is in its audit file.
- `translit.bin`: [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar)
  (CC BY 4.0 for the manually collected part, CC0 for the mined part) and
  [BanglaTLit](https://github.com/farhanishmam/BanglaTLit) (MIT).
- `ranker.obrank`: [Google Dakshina](https://github.com/google-research-datasets/dakshina) v1.0
  (CC BY-SA 4.0) and BanglaTLit (MIT), through the engine's romanization benchmark.
- `bn_emoji.bin`: candidates from the [Unicode CLDR](https://cldr.unicode.org) annotations and
  the Unicode emoji data, under the [Unicode License v3](https://www.unicode.org/license.txt).
