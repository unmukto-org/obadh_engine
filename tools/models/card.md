---
license: mit
language:
  - bn
tags:
  - bangla
  - transliteration
  - keyboard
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

`manifest.json` lists every file's size and SHA-256, what built it from which inputs, and the
obadh-lm the ranker was trained with. The engine repository's `models.lock` pins one commit of
this repository and of obadh-lm; the Obadh apps and the `obadh` npm library download exactly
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

## Measured results

[pending: the ranker on the benchmark's frozen test part: top 1, top 2 and top 5, against the
generator's own order]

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
