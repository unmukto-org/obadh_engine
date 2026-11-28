# Suggestion safety list

Words Obadh never offers on its own: not as a completion, a correction or a
next word. Typing one still works; the deterministic output is never filtered.

- `suppression.tsv`: word, tier, sources. Tier `a_never_suggest` covers slurs and
  sexual vulgarity; `b_exact_match_only` covers milder profanity. The runtime
  treats both the same today: a listed word appears only when it is exactly what
  the user typed.
- `suppression-bigrams.tsv`: an ordinary next word that is offensive only after
  the context word (`কুত্তার বাচ্চা`).

The list limits what is offered, never what can be typed. A listed word the
user types keeps its lexicon frequency, is ranked and measured like any other
word, and is learned by the personal overlay, so the context after it still
works. It is only withheld from the suggestions themselves.

Matching is exact on whole words, after NFC (ড় ঢ় য় as letter plus nukta, ো and
ৌ as one sign) and ignoring ZWNJ and ZWJ. Prefix matching would hit চোদ্দ (fourteen),
গুদাম (warehouse) and names, so it is never used. Ordinary words with a vulgar
second sense (বাড়া, মাল, শালা), place and personal names, and clinical, legal and
identity terms are deliberately left out.

`tools/safety/generate_table.py` compiles both files into
`src/safety/table.rs`. Edit the TSV files, regenerate, and commit both.

## Sources

Entries are derived in part from:

- Bengali Hate Speech Dataset, Md. Rezaul Karim et al., MIT License,
  Copyright (c) 2020 Md. Rezaul Karim,
  https://github.com/rezacsedu/Bengali-Hate-Speech-Dataset (`rezacsedu-lex`,
  `rezacsedu-hate`)
- deshi-slang, amirulsizan and contributors, CC BY 4.0,
  https://github.com/amirulsizan/deshi-slang (`deshi`)
- Vulgar Lexicon of Chittagonian Dialect of Bangla, T. Mahmud, M. Ptaszynski,
  F. Masui, Apache License 2.0,
  https://huggingface.co/datasets/kit-nlp/Vulgar_Lexicon_of_Chittagonian_Dialect_of_Bangla_or_Bengali
  (`ctg`)
- ToxLex_bn, Mamun Or Rashid, CC BY 4.0, doi:10.17632/9pz8ssmc49.2 (`toxlex`)
- Bengali Abusive Language Based on Feminism, M. M. Rahman, M. S. Hosen,
  Z. B. Sajid, F. F. Sifat, CC0 1.0, https://data.mendeley.com/datasets/nxnbwwc7bn/4
  (`fem-abusive`)

`obadh-curation` and `obadh-paradigm` entries are the project's own: hand-checked
words and generated inflections of listed roots. Changes from the sources: tokens
were extracted, Unicode-normalized, filtered by hand, tiered and extended with
inflections. No CC BY-SA source is used.
