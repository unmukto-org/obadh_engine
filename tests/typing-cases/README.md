# Typing cases

These cases state, as data, what the Obadh iOS keyboard does with a sequence of input events in a
text field: the text the field holds, the word that is open, what the bar offers, what commits, and
which learn and unlearn calls follow. Any input layer can run them: the web's `obadh-engine/input` and the
iOS keyboard itself. Each case carries its own engine answers, so running a case needs no model,
and a model update does not change the expected results.

| file | what it holds |
|---|---|
| `cases.json` | the cases, a JSON array |
| `gate.json` | the automatic replacement rule, every threshold and constant, with source lines |
| `SOURCES.md` | for every case id, the iOS code and tests it is derived from |

Every expectation is derived from the iOS code and tests named in `SOURCES.md`, with the owner's
emoji decisions applied: a smiley stays as typed, and a Bangla digit that continues a smiley stays
as typed too (`<৩`, with ❤️ offered; see "Platform differences and assumptions"). What the
cases assume about the host app's text handling is listed in that section, and the descriptions of
the cases that depend on it most say so too.

## Running a case

1. Make a field of the kind named by `field`, with the host options in `fieldOptions`, holding
   `start.text` with the cursor at `start.cursor`.
2. Configure the input layer with `settings`.
3. Give it a stub engine that answers from `engine` (see "The stub engine" below).
4. For each entry of `steps`: apply `event`, let every engine query the event started be answered
   (unless the event says otherwise, see below), then compare the input layer's state with
   `expect`. Every comparison is exact equality of strings, numbers, arrays and objects.

A case whose `appliesTo` does not name the consumer's platform is skipped.

Timing. An `insert` event types the characters of its `text` one key at a time, faster than the
engine answers: no answer arrives between two keys of one event. A commit inside the event (a mark,
or a letter that ends a smiley) therefore happens before any answer for that word, and follows the
"commit before the answer" rule in `gate.json`. After the event's last key the answer for the open
word arrives, unless the event has `"answer": "pending"`; then it has not arrived when the next
event happens, and an answer for keys other than the open word's current keys is dropped.

## The stub engine

The stub answers only from the case's `engine` object.

| query | answer |
|---|---|
| literal of keys | `engine.literals[keys]`. Every keys prefix the case types is present. The keys are raw: the khanda-ta escape (`t` or `T` followed by a single `q`) is the engine's job, and the fixture already reflects it. |
| answer for keys | `engine.answers[keys]`, an object `{literalFrequency, gate, display}`. `literalFrequency` is the literal's lexicon frequency as a decimal string (0 when the literal is not a lexicon word). `gate` is the generator's ordered list of Corrections, at most `slots + 1` long. `display`, present only in one constructed case, is the list of texts the bar merges when it differs from the gate texts; when it is absent the bar uses the gate texts. |
| alternatives for a committed word | `engine.alternatives[word]`, as the engine returns them: the word itself may come first, and the input layer drops it. A word that is absent has none. |
| next words | `engine.nextWords[contextBefore]`, keyed by the whole text before the cursor. A context that is absent has none. |
| word emoji for a text | `engine.wordEmoji[text]`, an object `{words, emoji}`, keyed by the text the input layer asks about (the text before the cursor, or before a committed word's end). `words` is how many words the match covers. A text that is absent, or a case without `wordEmoji`, has none: `{words: 0, emoji: []}`. The answers were read from the reviewed word emoji map (`data/emoji/map.tsv`). |
| smiley lookup | `engine.smileys[keys]`, an object `{emoji, prefix}`: `emoji` is the smiley's emoji or null, `prefix` says whether some smiley starts with these keys (a smiley is a prefix of itself). Keys that are absent are no smiley and no prefix. |
| is a word protected | true when the word is in `engine.protected`, or was learned earlier in the same case with event 3 (`keptLiteral`) or 4 (`undo`). Engine design 5.3 also protects a word absent from the lexicon after three close typed commits; no case reaches that. |
| learn | returns a receipt. Cases name receipts `r1`, `r2`, and so on, in the order learn is called within the case; the consumer maps each label to the receipt its call returned. |

`engine.answersFrom` is `"engine"` when the answers were read from the real engine and models, and
`"constructed"` when a case carries a hand-made gate list placed exactly at or just past a
threshold. Literals, alternatives and smileys always come from the real engine (smileys from its
probe in mode 1, where a Bangla digit matches the ASCII digit in its place), and the one next-word
list (in `tap-next-word`) is hand-picked. The web harness checks every literal and smiley a case
gives against the engine as the input layer asks for it.

### Correction

Every gate record has the wasm camelCase shape:

| field | type | meaning |
|---|---|---|
| `text` | string | the Bangla word |
| `source` | integer | provenance code: 0 exact, 1 editDistance, 2 diacriticEdit, 3 orthographicVowelLength, 4 prefixCompletion, 5 stemSuffixCompletion, 6 skeletonVowelDrop, 7 consonantConfusion, 8 romanRepairExact, 9 englishLoanwordExact, 10 englishLoanwordFuzzy, 12 transliteration; 11 is not assigned, and any other code is unknown |
| `editCost` | integer | the generator's Bangla edit cost |
| `romanRepairCost` | integer or null | the roman-side repair cost; null when the record reports none |
| `frequency` | string | lexicon frequency, a u64 as a decimal string |
| `confidence` | integer or null | calibrated confidence in thousandths (0 to 1000) from channels that report one |

## Case fields

| field | meaning |
|---|---|
| `id` | unique, stable name |
| `category` | `commit`, `khandaTa`, `deletion`, `loanword`, `smiley`, `emoji`, `gate`, `undo`, `protected`, `tap`, `field`, `literalMode` or `composition` |
| `description` | one line saying what the case checks and any assumption it makes |
| `appliesTo` | platforms the case holds for: `ios`, `web` |
| `field` | the field kind (see "Field kinds") |
| `fieldOptions` | host opt-outs; an absent option is the host default. `autocorrection: false` (iOS `autocorrectionType = .no`), `spellCheck: false` (`spellCheckingType = .no`), `smartQuotes: false`, `smartDashes: false`, `smartSpacing: false` (`smartInsertDeleteType = .no`) |
| `settings.slots` | how many text entries the bar shows: 3 on iPhone, up to 6 on iPad |
| `settings.autoReplace` | the user's automatic replacement setting |
| `start` | `{text, cursor}`: the field before the first event |
| `engine` | the stub engine's fixtures (see above) |
| `steps` | a list of `{event, expect}` |

Cursor positions are offsets in UTF-16 code units from the start of the text.

### Events

| event | meaning |
|---|---|
| `{"type": "insert", "text": s}` | the keys that produce the characters of `s` are pressed in order. Letters a to z and A to Z are letter keys; every other character is the key that types it. The characters are what the keys produce in that field. |
| `{"type": "insert", "text": s, "answer": "pending"}` | as above, and the engine's answer for the open word and its word emoji do not arrive |
| `{"type": "space"}` | the space key |
| `{"type": "space", "quick": true}` | the space key within 0.35 s of a previous space key press |
| `{"type": "enter"}` | the Return key; the host inserts a newline (a textarea; a single-line field whose Return submits differs) |
| `{"type": "tab"}` | the iPad Tab key |
| `{"type": "deleteBackward"}` | backspace, one character unit |
| `{"type": "deleteBackward", "unit": "word"}` | the word unit of a held backspace (iOS), or a delete-word command |
| `{"type": "tap", "index": i}` | a tap on entry `i` of the previous step's `expect.offered` |
| `{"type": "moveCursor", "cursor": n}` | the user moves the cursor to offset `n` |
| `{"type": "externalEdit", "text": s, "cursor": n}` | the text changes outside the input layer (a paste, a script, another input) to `s` with the cursor at `n` |

Commit triggers are ordinary events: space, Return, Tab, and the insert of a mark. Undo is not an
event of its own: it is the first backspace right after an automatic replacement, and `expect.undo`
says when it happens.

### Expectations

| field | meaning |
|---|---|
| `text` | the whole text of the field |
| `cursor` | the cursor offset |
| `open` | null, or the open word: `{keys, literal, replacement, protection}` |
| `open.keys` | the raw keys of the open word |
| `open.literal` | what the field shows for the open word: the engine's literal, the keys as typed for a smiley or literal-mode token, or a smart opening quote for an apostrophe at a word boundary |
| `open.replacement` | what a commit inserts instead of the literal (an exact loanword or the gate's replacement), or null |
| `open.protection` | null until an answer has been applied to the open word; then `{literal, top}`: whether the literal is protected, and whether the first gate record that differs from the literal is protected (null when there is no such record) |
| `offered` | the entries of the bar, in order: the text entries, then any word emoji (at most three), which take the last text slot while two text entries always stay. A tap's index counts across both. |
| `quoted` | the entry the bar shows in quotes as "keep my spelling", or null |
| `committed` | null, or `{word, by}` for a commit that happened during the event |
| `undo` | null, or `{removed, restored}` when the event undid an automatic replacement |
| `learn` | the learn calls the event caused, in order: `{receipt, event, eventName, committed, word}` |
| `unlearn` | the receipt labels the event unlearned |

`committed.by` is one of:

| value | meaning |
|---|---|
| `literal` | a commit trigger committed the literal (or a smiley or literal-mode token as typed) |
| `gate` | a commit trigger committed the gate's replacement |
| `loanword` | a commit trigger committed an exact loanword |
| `tap` | a tap committed an offered entry that is not the literal |
| `tapLiteral` | a tap committed the literal |
| `alternative` | a tap replaced the committed word at the cursor |
| `nextWord` | a tap inserted a next word |
| `emoji` | a tap took a word emoji: in place of the open word, after a phrase, or at the cursor after a commit |

A learn entry's `committed` is the text before the word, from the start of the field. `event` is
the engine's event code and `eventName` the wasm name:

| code | name | when |
|---|---|---|
| 0 | `typed` | a commit trigger committed the literal |
| 1 | `autoKept` | a commit trigger committed a gate replacement or an exact loanword |
| 2 | `tapped` | a tap committed an entry that is not the literal, a cursor-word alternative or a next word |
| 3 | `keptLiteral` | a tap committed the literal |
| 4 | `undo` | an undo restored the literal; the same step unlearns the replacement's receipt, once |

Smileys, literal-mode tokens and fields that do not learn produce no learn calls.

The bar is described this way. While a word is open, the literal comes first, then the gate texts in
order, without duplicates, cut to `slots` entries. An exact loanword moves to the front with the
literal second. A smiley with an emoji shows exactly two entries: the emoji, then the smiley as
typed. `quoted` is the literal when a smiley has an emoji, when an exact loanword is the
replacement, or when an applied answer has `literalFrequency` 0. With no open word and the cursor
right after a word, the bar offers that word's alternatives (at most `slots`); after a boundary it
offers next words. Fields that do not allow corrections offer only the literal; fields that do not
compose Bangla offer nothing, except the smiley entries where smileys are tokens.

## Field kinds

| `field` | iOS traits | web equivalent | composes Bangla | replaces | learns | smiley tokens | smart punctuation | double-space dari |
|---|---|---|---|---|---|---|---|---|
| `text` | default text field | `textarea`, `input type=text` | yes | yes | yes | yes | yes | yes |
| `search` | keyboard type web search | `input type=search` | yes | yes | yes | yes | yes | no |
| `ascii` | keyboard type ASCII capable | none in web 1.0 | no, letters insert as typed | no | no | yes | yes | yes, with `.` |
| `personName` | name content types | `autocomplete=name` and its parts | yes | no | no | no | yes | yes |
| `password` | secure text entry | `input type=password` | no | no | no | no | no | no |
| `email` | email keyboard or content type | `input type=email` | no | no | no | no | no | no |
| `url` | URL keyboard or content type | `input type=url` | no | no | no | no | no | no |
| `number` | number, decimal or phone pad | numeric `inputmode` or `type=number` | no, digits only | no | no | no | no | no |
| `oneTimeCode` | one-time-code content type | `autocomplete=one-time-code` | no | no | no | no | no | no |

In a `number` field only digit keys and backspace exist; a letter or space key press does
nothing. In fields that do not compose Bangla the symbol keys type ASCII (dari types `.`, taka
types `$`, Bangla digits type ASCII digits). Smart punctuation is curly quotes and `--` to an em
dash, each of which the host can turn off, and a third `.` to an ellipsis, which search fields do
not apply.

## App policy and engine output

The engine's output reaches the cases only through the fixtures: the literal (transliteration,
including the khanda-ta escape, chandrabindu and bisarga), the gate list with its order and
provenance, the literal's frequency, a committed word's alternatives, next words, the smiley table
(which keys are smileys, which are prefixes, and their emoji; the engine is its one data source
under emoji decision A, and these fixtures were read from the iOS table), protection, and receipts.

Everything the cases check is app policy, applied by the input layer to those answers:

- when a word opens, what joins it (letters; a colon inside a word, which is how bisarga is typed;
  a smiley's own marks) and what ends it;
- the commit triggers: space, Return, Tab, the sentence terminators `।`, `?` and `!`, and every
  other mark key;
- what commits: the automatic replacement rule in `gate.json`, the exact loanword default, and a
  smiley staying as typed;
- the bar's order, its quoted entry, and what a tap commits;
- deletion units inside the open word: one key, except that a trailing pair of `q` keys (the
  chandrabindu unit) deletes as one; an odd trailing `q` deletes alone;
- undo of an automatic replacement and when the chance to undo ends;
- which learn and unlearn calls follow each action, and their context;
- the field policy above and smart punctuation.

## Platform differences and assumptions

- Smileys follow the owner's emoji decision B (2026-12-09): a recognised smiley stays as typed and
  its emoji is offered for a tap. The iOS keyboard as released (1.1) swaps a smiley for its emoji
  at space, Return and sentence punctuation; on that code these cases fail until it follows the
  decision.
- A Bangla digit after a smiley's start stays as typed (owner decision, 2026-12-10): `<৩` is the
  smiley `<৩`. The iOS keyboard as released enters the ASCII digit (`<3`), so
  `smiley-bangla-digit-stays-typed` fails there until it follows the decision.
- An exact loanword commits by default even with `autoReplace` off, as on iOS. The web design
  describes auto-replace off as offers only; the cases follow iOS.
- A commit before the engine answers: iOS asks the engine synchronously and applies an exact
  loanword; the web commits the literal. `loanword-before-answer` is therefore iOS only. Both
  commit the literal for every other word (`gate-refuse-before-answer`).
- Tab belongs to iOS only; on the web Tab moves focus.
- Word emoji cases are web only until the iOS keyboard takes word emoji from the engine. They
  follow iOS where iOS has an answer (a word's emoji replace it; after a commit they stay offered
  until the next letter; a tap ends the offer) and two decisions iOS has no code for: an emoji for
  a phrase follows the phrase (owner decision, 2026-12-10), and the offer after a commit belongs to
  the word that committed, so a replacement is looked up again (iOS keeps the typed word's).
- iOS learns through its own store and has no receipts. The event codes above are the engine's
  (design 5.1). Unlearning a replacement's receipt on undo comes from the engine and web designs.
- Host deletion: a backspace on committed text removes one Unicode scalar in the iOS test host,
  while real UIKit hosts remove a grapheme cluster. Every case that deletes committed text deletes
  a character that is a single scalar, so both readings agree.
- The host reports the whole text before and after the cursor, as the iOS test host does. Real
  iOS hosts may report only part of it; the cases do not cover that.

Not covered: emoji skin tones, swipe typing, the long-press letter choices, iPad flick
secondaries, cursor dragging on the space bar, voice typing, and a held backspace deleting whole
words of committed text.

## Provenance

The `"engine"` fixtures were read from the engine in this repository (C ABI 4) with the models in
`models/`, as `models.lock` pins them (model fingerprint `0xb540f19efc4ac4fb`):

| file | SHA-256 |
|---|---|
| `bn.fst` | `8d38937763ed96ea8ed291fa6097899a324620f58bd89625d1f6609f1b634766` |
| `en_bn_loanwords.fst` | `2d92cda223dfa405ff9f1e8e3f72051cf99be510b94fee5702395f0dfd20bf4a` |
| `translit.bin` | `f6eedb2621cc65946474e45c4497d0a3a092bacd879a95c614529beb09723a9f` |

The expectations come from a reference model of the iOS input code (obadh-ios commit 9d529f9),
compared with the iOS tests named in `SOURCES.md`.
