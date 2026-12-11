# Sources of the typing cases

Each case in `cases.json` is derived from the iOS code and tests listed under its id. Paths are relative to the obadh-ios repository at commit 9d529f9 (branch `feature/neural-lm`). That commit differs from `origin/main` (818e9fa) only by a DEBUG probe, which adds 53 lines to `KeyboardViewController.swift` after line 355; every other cited line is the same on both. A path followed by a test name is an XCTest method in that file. Entries that name `obadh_engine` are paths in this repository. Entries that name owner decision B refer to the emoji decision recorded with the owner on 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap.

Engine fixture answers marked `"answersFrom": "engine"` were read from the engine built from this repository with the bundled models; cases marked `"constructed"` carry hand-made gate lists that sit exactly at or just past a threshold.

## commit

### commit-space-literal

- ObadhKeyboard/Sources/KeyboardViewController.swift:2783-2807 (handleSpaceKey)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:1813-1858 (answer: merge, OOV quote, resolve)
- Shared/Sources/Engine/KeyboardComposer.swift:313-335 (mergeAutocorrectCandidates)
- Shared/Sources/Engine/KeyboardComposer.swift:120-138 (activeSuggestions, quotedLiteral)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testActiveInputRendersAsTextAndCommitsOnce
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testCommitWithTrailingSpaceKeepsTheWord

### commit-enter-literal

- ObadhKeyboard/Sources/KeyboardViewController.swift:2141-2155 (Return)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testReturnCommitsBanglaThenSendsAStandaloneHostAction

### commit-tab

- ObadhKeyboard/Sources/KeyboardViewController.swift:2199-2206 (Tab)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- obadh_engine docs/design/web-1.0.md section 2.6
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-dari

- Shared/Sources/Keyboard/KeyboardLayout.swift:81-88 (terminator role)
- Shared/Sources/Keyboard/KeyboardLayout.swift:697-700 (phonePunctuation)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2134-2135
- ObadhKeyboard/Sources/KeyboardViewController.swift:2719-2729 (insertSentenceTerminator)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testCommitSentencePunctuationKeepsTheWord

### commit-question-mark

- Shared/Sources/Keyboard/KeyboardLayout.swift:81-88 (terminator role)
- Shared/Sources/Keyboard/KeyboardLayout.swift:697-700 (phonePunctuation)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2134-2135
- ObadhKeyboard/Sources/KeyboardViewController.swift:2719-2729 (insertSentenceTerminator)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testCommitSentencePunctuationKeepsTheWord

### commit-exclamation-mark

- Shared/Sources/Keyboard/KeyboardLayout.swift:81-88 (terminator role)
- Shared/Sources/Keyboard/KeyboardLayout.swift:697-700 (phonePunctuation)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2134-2135
- ObadhKeyboard/Sources/KeyboardViewController.swift:2719-2729 (insertSentenceTerminator)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testCommitSentencePunctuationKeepsTheWord

### commit-symbol-period

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-comma

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardCoreTests/SmartPunctuationTests.swift testTakaAndOtherSymbolsPassThrough

### commit-symbol-hyphen

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-slash

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-semicolon

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-left-parenthesis

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-right-parenthesis

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-taka

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardCoreTests/SmartPunctuationTests.swift testTakaAndOtherSymbolsPassThrough

### commit-symbol-apostrophe

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardCoreTests/SmartPunctuationTests.swift testCurlySingleQuotesByContext

### commit-symbol-at-sign

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-quotation-mark

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)
- Tests/ObadhKeyboardCoreTests/SmartPunctuationTests.swift testCurlyDoubleQuotesByContext

### commit-symbol-left-bracket

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-right-bracket

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-left-brace

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-right-brace

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-number-sign

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-percent

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-caret

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-asterisk

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-plus

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-equals

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-underscore

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-backslash

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-vertical-bar

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-tilde

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-less-than

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-greater-than

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-ampersand

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-dollar

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-euro

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-pound

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-grave-accent

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-ellipsis

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-section-sign

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-symbol-bangla-digit

- Shared/Sources/Keyboard/KeyboardLayout.swift:697-731 (phone pages)
- Shared/Sources/Keyboard/KeyboardLayout.swift:608-641 (iPad pages)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2136-2137
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (insertLiteralSymbol)
- Shared/Sources/Engine/SmartPunctuation.swift:30-45 (literalSubstitution)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-colon-joins-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:2126-2131 (colon joins)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2742 (compositionJoiningSymbols)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testColonJoinsTheCompositionSoBisargaRenders
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceDoesNotDisturbBisargaNumeralsOrSmartOpeningQuote
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### commit-double-space-dari

- ObadhKeyboard/Sources/KeyboardViewController.swift:2783-2807 (handleSpaceKey)
- ObadhKeyboard/Sources/KeyboardViewController.swift:191 (dariDoubleSpaceWindow 0.35)
- Shared/Sources/Engine/SmartPunctuation.swift:50-55 (doubleSpaceSubstitution)
- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:182 (allowsDoubleSpacePeriod)
- Tests/ObadhKeyboardCoreTests/SmartPunctuationTests.swift testDoubleSpaceAfterWordBecomesDari
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## khandaTa

### khanda-ta-per-key

- Shared/Sources/Engine/KeyboardComposer.swift:84-108 (engineInput)
- Tests/ObadhKeyboardLifecycleTests/KeyboardEngineShortcutTests.swift testTqAndTqqTransitionInBothDirections
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testIOSShortcutNormalizationPreservesOtherEngineSignals
- obadh_engine src/generator.rs:294-323 (engine_keys)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### khanda-ta-words

- Tests/ObadhKeyboardLifecycleTests/KeyboardEngineShortcutTests.swift testIOSKhandaTaShortcutRendersWholeWords
- Shared/Sources/Engine/KeyboardComposer.swift:84-108 (engineInput)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### khanda-ta-tqq-is-chandrabindu

- Tests/ObadhKeyboardLifecycleTests/KeyboardEngineShortcutTests.swift testTqAndTqqTransitionInBothDirections
- Shared/Sources/Engine/KeyboardComposer.swift:221-234 (deleteBackward)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testTqAndTqqDeleteTheirWholeModifier

### khanda-ta-delete

- Tests/ObadhKeyboardLifecycleTests/KeyboardEngineShortcutTests.swift testDeletionRespectsQPairsWithoutSwallowingAdjacentInput
- Shared/Sources/Engine/KeyboardComposer.swift:221-234 (deleteBackward)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### khanda-ta-before-la

- Tests/ObadhKeyboardLifecycleTests/KeyboardEngineShortcutTests.swift testEngine094KeepsExplicitKhandaTaBeforeLaReachableOnIOS
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## deletion

### delete-open-word-recomputes-gate

- Shared/Sources/Engine/KeyboardComposer.swift:221-234 (deleteBackward)
- Shared/Sources/Engine/KeyboardComposer.swift:279-290 (refreshDeterministic clears the target)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testTargetClearsWhenTheBufferChanges
- ObadhKeyboard/Sources/KeyboardViewController.swift:2589-2595
- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### delete-chandrabindu-pair

- Tests/ObadhKeyboardLifecycleTests/KeyboardEngineShortcutTests.swift testBackspaceRemovesChandrabinduAsOneInputUnit
- Shared/Sources/Engine/KeyboardComposer.swift:221-234 (deleteBackward)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testDoubleQPreservesRawInputButDeletesAsOneUnit
- ObadhKeyboard/Sources/KeyboardViewController.swift:2638-2642 (no text, no delete)

### delete-odd-q-run

- Shared/Sources/Engine/KeyboardComposer.swift:221-234 (deleteBackward)
- Tests/ObadhKeyboardLifecycleTests/KeyboardEngineShortcutTests.swift testDeletionRespectsQPairsWithoutSwallowingAdjacentInput

### delete-word-unit-clears-open-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:2596-2601
- Shared/Sources/Engine/BackspaceRepeatPolicy.swift:16-37
- Shared/Sources/Engine/TextCompositionController.swift:146-148 (clearComposition)

### delete-into-committed-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:2644-2653 (host delete)
- ObadhKeyboard/Sources/KeyboardViewController.swift:1874-1903 (cursor word alternatives)
- Shared/Sources/Engine/CursorWordDetector.swift:21-39
- Shared/Sources/Engine/TextCompositionController.swift:11-24 (ordinary text, no marked region)
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testCompositionAfterCursorMoveStartsFresh
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## loanword

### loanword-computer

- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- Tests/ObadhKeyboardLifecycleTests/KeyboardLoanwordTests.swift testExactLoanwordDefaultsInEveryCaseAndWithEitherSetting
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-bus-lexicon-literal

- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- Tests/ObadhKeyboardLifecycleTests/KeyboardLoanwordTests.swift testQuotedLiteralIsSecondSelectableRibbonEntry
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-autoreplace-off

- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- Tests/ObadhKeyboardLifecycleTests/KeyboardLoanwordTests.swift testControllerFetchesAndPresentsLoanwordWithAutoInsertOff
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testExactLoanwordBypassesToggleCostsFrequencyAndProtection
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-ignores-protection

- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testExactLoanwordBypassesToggleCostsFrequencyAndProtection
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-mixed-case

- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- Tests/ObadhKeyboardLifecycleTests/KeyboardLoanwordTests.swift testImmediateCommitBeforeAsyncResultsStillUsesExactLoanword
- Tests/ObadhKeyboardLifecycleTests/KeyboardLoanwordTests.swift testExactLoanwordDefaultsInEveryCaseAndWithEitherSetting
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-correction-off-field

- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testHostCorrectionOptOutPreventsEvenRapidExactLoanwordCommit
- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:167-169
- ObadhKeyboard/Sources/KeyboardViewController.swift:1820 (no query without corrections)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testHostCorrectionOptOutNeverRunsTheRapidCommitFallbackQuery
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-undo

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-undo-does-not-block-loanword

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- Shared/Sources/Engine/KeyboardComposer.swift:162-168 (loanword returns before the protection check)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-before-answer

- Shared/Sources/Engine/KeyboardComposer.swift:236-248 (rapid commit resolves loanwords only)
- Tests/ObadhKeyboardLifecycleTests/KeyboardLoanwordTests.swift testImmediateCommitBeforeAsyncResultsStillUsesExactLoanword
- obadh_engine docs/design/web-1.0.md section 2.6
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-tap-literal

- Shared/Sources/Engine/KeyboardComposer.swift:146-168 (exact loanword)
- Shared/Sources/Engine/KeyboardComposer.swift:120-132 (loanword leads the bar)
- ObadhKeyboard/Sources/KeyboardViewController.swift:3948-3968 (tap while composing)
- Tests/ObadhKeyboardLifecycleTests/KeyboardLoanwordTests.swift testQuotedLiteralIsSecondSelectableRibbonEntry
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-equal-to-literal

- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testIdenticalLoanwordAndLiteralAreNotDuplicated
- Shared/Sources/Engine/KeyboardComposer.swift:162-168
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-fuzzy-not-default

- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testFuzzyUnknownAndRepairedLoanwordsDoNotBypassToggle
- Shared/Sources/Engine/KeyboardComposer.swift:162-164
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### loanword-repaired-not-default

- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testFuzzyUnknownAndRepairedLoanwordsDoNotBypassToggle
- Shared/Sources/Engine/KeyboardComposer.swift:162-164
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## smiley

### smiley-space-stays-typed

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- ObadhKeyboard/Sources/KeyboardViewController.swift:2744-2761 (prepareComposerInput)
- Shared/Sources/Engine/KeyboardComposer.swift:40-64 (beginInput, canAppendEmoticon, isEmoticonInput)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testBothSmileSpellingsShowEmojiAndQuotedLiteralBeforeAnyBoundary
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testEmoticonsCanBeKeptLiteralAndIncompletePrefixesNeverGuess

### smiley-tap-emoji

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- ObadhKeyboard/Sources/KeyboardViewController.swift:3948-3968 (tap while composing; no learning for smileys)

### smiley-tap-literal

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testQuotedFaceCanBeKeptAndRemovedBeforeCommit
- ObadhKeyboard/Sources/KeyboardViewController.swift:3948-3968

### smiley-longest-alias

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceWaitsForLongestAliasAndBackspaceRestoresLiteralWithoutRepeating

### smiley-enter-and-terminator

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceReplacesBeforeReturnAndSentencePunctuation
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2767
- Shared/Sources/Engine/EmoticonRules.swift:355-357 (isCommitBoundary)

### smiley-delete-key

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testQuotedFaceCanBeKeptAndRemovedBeforeCommit

### smiley-letter-ends-token

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- ObadhKeyboard/Sources/KeyboardViewController.swift:2744-2761 (prepareComposerInput)
- Shared/Sources/Engine/KeyboardComposer.swift:40-64 (beginInput, canAppendEmoticon, isEmoticonInput)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2085-2089 (a letter is not a boundary)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### smiley-bangla-digit-stays-typed

- obadh_engine src/autocorrect/emoticon.rs (smiley, mode 1: a Bangla digit matches the ASCII digit in its place)
- obadh_engine docs/design/emoji-1.0.md sections 0 and 2
- owner decision, 2026-12-10: `<৩` stays `<৩` in the field, with ❤️ offered
- Shared/Sources/Engine/KeyboardComposer.swift:40-64 (beginInput, canAppendEmoticon: a Bangla digit never starts a smiley)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)

### smiley-not-inside-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:2126-2131
- ObadhKeyboard/Sources/KeyboardViewController.swift:2744-2761 (smileys only at a boundary)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### smiley-correction-off-field

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:175-177 (allowsEmoticonReplacement)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceDoesNotReplaceInAddressCodeOrUncorrectedFields

## gate

### gate-accept-confidence

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:93 (transliterationConfidenceFloor)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testConfidentCorrectionCommitsByDefaultAndBackspaceRestoresTheTypedWord
- ObadhKeyboard/Sources/KeyboardViewController.swift:1813-1858 (answer: merge, OOV quote, resolve)
- Shared/Sources/Engine/KeyboardComposer.swift:313-335 (mergeAutocorrectCandidates)
- Shared/Sources/Engine/KeyboardComposer.swift:120-138 (activeSuggestions, quotedLiteral)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-accept-ratio

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:117-126
- Shared/Sources/Engine/AutoInsertGate.swift:88-96
- ObadhKeyboard/Sources/KeyboardViewController.swift:1813-1858 (answer: merge, OOV quote, resolve)
- Shared/Sources/Engine/KeyboardComposer.swift:313-335 (mergeAutocorrectCandidates)
- Shared/Sources/Engine/KeyboardComposer.swift:120-138 (activeSuggestions, quotedLiteral)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-accept-unknown-literal

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- ObadhKeyboard/Sources/KeyboardViewController.swift:1813-1858 (answer: merge, OOV quote, resolve)
- Shared/Sources/Engine/KeyboardComposer.swift:313-335 (mergeAutocorrectCandidates)
- Shared/Sources/Engine/KeyboardComposer.swift:120-138 (activeSuggestions, quotedLiteral)
- ObadhKeyboard/Sources/KeyboardViewController.swift:1848 (OOV quote)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-refuse-ratio

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:117-126
- ObadhKeyboard/Sources/KeyboardViewController.swift:1813-1858 (answer: merge, OOV quote, resolve)
- Shared/Sources/Engine/KeyboardComposer.swift:313-335 (mergeAutocorrectCandidates)
- Shared/Sources/Engine/KeyboardComposer.swift:120-138 (activeSuggestions, quotedLiteral)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-refuse-two-keys

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:98-109 (minimumTypedLength)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testShortInputsAreNeverAutoCorrected
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-accept-three-keys

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:98-109 (minimumTypedLength)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testShortInputsAreNeverAutoCorrected
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-refuse-capital

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:104-109
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testShortInputsAreNeverAutoCorrected
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-refuse-before-answer

- Shared/Sources/Engine/KeyboardComposer.swift:236-248 (rapid commit resolves with auto-replace off)
- ObadhKeyboard/Sources/KeyboardViewController.swift:1820-1858
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-literal-stays-first

- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testDeterministicOutputStaysDefaultCommitWhenAutocorrectRanksFirst
- Shared/Sources/Engine/KeyboardComposer.swift:313-335
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-translit-confidence-at-floor

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:93
- Shared/Sources/Engine/AutoInsertGate.swift:117-119
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-translit-confidence-below-floor

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:117-126
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-translit-confidence-missing

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:118
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-translit-ratio-at-threshold

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:96
- Shared/Sources/Engine/AutoInsertGate.swift:122-125
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-translit-ratio-below-threshold

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:122-125
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-translit-ratio-confidence-below-floor

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:96
- Shared/Sources/Engine/AutoInsertGate.swift:122
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-1-accepts

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:127-133
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-2-accepts

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:127-133
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-3-accepts

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:127-133
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-7-accepts

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:127-133
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-8-accepts

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:127-133
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-9-accepts

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:127-133
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-0-refuses

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:127
- Shared/Sources/Engine/AutoInsertGate.swift:6-7 (unknown codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-4-refuses

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:127
- Shared/Sources/Engine/AutoInsertGate.swift:6-7 (unknown codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-5-refuses

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:127
- Shared/Sources/Engine/AutoInsertGate.swift:6-7 (unknown codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-6-refuses

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:127
- Shared/Sources/Engine/AutoInsertGate.swift:6-7 (unknown codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-10-refuses

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:127
- Shared/Sources/Engine/AutoInsertGate.swift:6-7 (unknown codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-11-refuses

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:127
- Shared/Sources/Engine/AutoInsertGate.swift:6-7 (unknown codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-source-255-refuses

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:57-64 (confidentSources)
- Shared/Sources/Engine/AutoInsertGate.swift:127
- Shared/Sources/Engine/AutoInsertGate.swift:6-7 (unknown codes)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-edit-cost-above-ceiling

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:128
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-consonant-confusion-cost-above-ceiling

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:79-86
- Shared/Sources/Engine/AutoInsertGate.swift:128
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-repair-cost-above-ceiling

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:129
- Shared/Sources/Engine/AutoInsertGate.swift:46-48
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-frequency-at-floor

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:66-67
- Shared/Sources/Engine/AutoInsertGate.swift:130-133
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-frequency-below-floor

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:66-67
- Shared/Sources/Engine/AutoInsertGate.swift:130
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-ratio-at-threshold

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:69-72
- Shared/Sources/Engine/AutoInsertGate.swift:134
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testTargetOverridesALexiconWordThatIsFarRarer
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-ratio-below-threshold

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/AutoInsertGate.swift:69-72
- Shared/Sources/Engine/AutoInsertGate.swift:134
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testNoTargetWhenShownWordIsACommonLexiconWord
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-literal-protected

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:171
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testNoTargetWhenShownWordIsProtected
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-correction-protected

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:176
- Shared/Sources/Engine/AutoInsertGate.swift:116
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-autoreplace-off

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:169
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testNoAutocorrectTargetWhenFeatureOff
- Shared/Sources/Settings/KeyboardPreferences.swift:83-88 (on unless turned off)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-skips-record-equal-to-literal

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:172
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-reads-only-the-top-correction

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:172-177
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-no-correction

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:172
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### gate-correction-not-offered

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:178-180
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testNoTargetWhenTheCorrectionIsNotOffered
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## undo

### undo-automatic-replacement

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testConfidentCorrectionCommitsByDefaultAndBackspaceRestoresTheTypedWord
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-protects-restored-literal

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testConfidentCorrectionCommitsByDefaultAndBackspaceRestoresTheTypedWord
- Tests/ObadhKeyboardCoreTests/LearnedWordStoreTests.swift testExplicitKeepProtectsImmediately
- obadh_engine docs/design/engine-1.0.md section 5.3
- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-after-sentence-terminator

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2719-2729
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceReplacesBeforeReturnAndSentencePunctuation
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-not-after-literal-symbol

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2763-2781 (mark inserted after the commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-not-after-enter

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2148-2154 (newline inserted after the commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-lost-after-another-key

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2058-2061 (a key clears the undo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-lost-after-cursor-move

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- ObadhKeyboard/Sources/KeyboardViewController.swift:1327-1356 (selection change)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2843-2860 (resetCompositionBookkeeping)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-lost-after-external-edit

- ObadhKeyboard/Sources/KeyboardViewController.swift:31-42 (CommitUndo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2706-2710 (undo record)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2622-2635 (undo on backspace)
- obadh_engine docs/design/web-1.0.md section 2.6 (undo learns undo and unlearns the receipt once)
- ObadhKeyboard/Sources/KeyboardViewController.swift:1286-1295 (textWillChange)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testPendingFaceAndUndoAreDiscardedAcrossFieldChangesAndHostEdits
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### undo-not-after-tap

- ObadhKeyboard/Sources/KeyboardViewController.swift:3938 (a tap clears the undo)
- ObadhKeyboard/Sources/KeyboardViewController.swift:3948-3968
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## protected

### protected-literal-never-replaced

- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- Shared/Sources/Engine/KeyboardComposer.swift:171
- ObadhKeyboard/Sources/KeyboardViewController.swift:1854 (isProtected)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### protected-after-explicit-keep

- ObadhKeyboard/Sources/KeyboardViewController.swift:3953-3967 (tap on the literal keeps it)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2945-2946 (explicit keep)
- Tests/ObadhKeyboardCoreTests/LearnedWordStoreTests.swift testExplicitKeepProtectsImmediately
- obadh_engine docs/design/engine-1.0.md section 5.3
- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## tap

### tap-correction

- ObadhKeyboard/Sources/KeyboardViewController.swift:3948-3968
- Shared/Sources/Engine/TextCompositionController.swift:121-125 (commitSuggestion)
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testTappedSuggestionReplacesTheWordWithoutTrailingSpace
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### tap-no-smart-spacing

- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testSuggestionSpacingOptOutCommitsOnlyTheExplicitlyChosenWord
- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:181
- ObadhKeyboard/Sources/KeyboardViewController.swift:3958-3965
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### tap-cursor-word-alternative

- ObadhKeyboard/Sources/KeyboardViewController.swift:1874-1903
- ObadhKeyboard/Sources/KeyboardViewController.swift:3969-3972
- ObadhKeyboard/Sources/KeyboardViewController.swift:3986-3994 (replaceCursorWord)
- Shared/Sources/Engine/CursorWordDetector.swift:21-39
- Tests/ObadhKeyboardCoreTests/CursorWordDetectorTests.swift testCursorAtEndOfWord
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### tap-next-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:1905-1946 (next words)
- ObadhKeyboard/Sources/KeyboardViewController.swift:3973-3979
- Shared/Sources/Engine/TextCompositionController.swift:127-134 (commitNextWordSuggestion)
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testNextWordSuggestionDoesNotDoubleLeadingSpace
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## field

### field-password

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Tests/ObadhKeyboardCoreTests/KeyboardFieldPolicyTests.swift testEmailURLAndIdentifiersNeverUseLanguageTransformsOrLearning
- ObadhKeyboard/Sources/KeyboardViewController.swift:2090-2099

### field-email

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testEmailIsLiteralAcrossLettersDigitsAndPunctuation
- Tests/ObadhKeyboardCoreTests/KeyboardFieldPolicyTests.swift testEmailURLAndIdentifiersNeverUseLanguageTransformsOrLearning

### field-url

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testURLKeepsSyntaxAndDigitPageLiteral
- Tests/ObadhKeyboardCoreTests/KeyboardFieldPolicyTests.swift testEmailURLAndIdentifiersNeverUseLanguageTransformsOrLearning

### field-number

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testNumericPadCannotInsertLettersSpaceOrEmojiAndCanDelete
- ObadhKeyboard/Sources/KeyboardViewController.swift:1268-1284 (keyIsEnabled)
- Shared/Sources/Keyboard/KeyboardFieldLayout.swift:79-104 (numericRows)

### field-one-time-code

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceDoesNotReplaceInAddressCodeOrUncorrectedFields
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testExplicitAppearanceAndSemanticHintsFromDefaultFields

### field-person-name

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Tests/ObadhKeyboardCoreTests/KeyboardFieldPolicyTests.swift testNamesKeepBanglaButNeverAutoReplaceOrLearn
- ObadhKeyboard/Sources/KeyboardViewController.swift:1820

### field-correction-off

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Tests/ObadhKeyboardCoreTests/KeyboardFieldPolicyTests.swift testHostOptOutsAreIndependentAndDoNotDisableExplicitInput
- ObadhKeyboard/Sources/KeyboardViewController.swift:1820
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### field-search-no-double-space-dari

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:182
- ObadhKeyboard/Sources/KeyboardViewController.swift:2794-2803
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## literalMode

### literal-mode-latin-letters

- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:115-187 (KeyboardFieldPolicy)
- ObadhKeyboard/Sources/KeyboardFieldTraits+UIKit.swift:16-83 (UIKit traits)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2090-2099
- Tests/ObadhKeyboardCoreTests/KeyboardFieldPolicyTests.swift testLiteralLatinCapitalizationAndUnknownContext

### literal-mode-smiley-prefix

- ObadhKeyboard/Sources/KeyboardViewController.swift:2744-2761 (prepareComposerInput)
- Shared/Sources/Engine/KeyboardComposer.swift:40-64 (beginInput, canAppendEmoticon, isEmoticonInput)
- Shared/Sources/Engine/KeyboardComposer.swift:296 (literal preview)
- Tests/ObadhKeyboardCoreTests/KeyboardComposerTests.swift testEmoticonsCanBeKeptLiteralAndIncompletePrefixesNeverGuess

### literal-mode-smiley

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testBothSmileSpellingsShowEmojiAndQuotedLiteralBeforeAnyBoundary

### literal-mode-smiley-inside-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:2744-2761 (prepareComposerInput)
- Shared/Sources/Engine/KeyboardComposer.swift:40-64 (beginInput, canAppendEmoticon, isEmoticonInput)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceNeverMatchesInsideAWordURLOrUnfinishedAlias

### literal-mode-letter-ends-smiley

- Shared/Sources/Engine/KeyboardComposer.swift:47-64 (smiley tokens)
- Shared/Sources/Engine/KeyboardComposer.swift:120-124 (emoji offered first)
- Shared/Sources/Engine/KeyboardComposer.swift:249-252 (commit as typed)
- Shared/Sources/Engine/EmoticonRules.swift:333-358
- owner decision B, 2026-12-09: a recognised smiley stays as typed and its emoji is offered for a tap
- ObadhKeyboard/Sources/KeyboardViewController.swift:2085-2089
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceNeverMatchesInsideAWordURLOrUnfinishedAlias

## composition

### cursor-move-abandons-open-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:1327-1356
- ObadhKeyboard/Sources/KeyboardViewController.swift:2843-2860
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testResetHostStateKeepsTextAndTouchesNothing
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testCompositionAfterCursorMoveStartsFresh
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### external-edit-abandons-open-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:1286-1295
- ObadhKeyboard/Sources/KeyboardViewController.swift:2843-2860
- Tests/ObadhKeyboardCoreTests/TextCompositionControllerTests.swift testStaleTrackingDoesNotDeleteForeignText
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### smart-opening-quote-then-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:2744-2761 (prepareComposerInput)
- Shared/Sources/Engine/KeyboardComposer.swift:40-64 (beginInput, canAppendEmoticon, isEmoticonInput)
- Shared/Sources/Engine/KeyboardComposer.swift:293-294 (singleQuotePreview)
- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testFaceDoesNotDisturbBisargaNumeralsOrSmartOpeningQuote
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

### smart-punctuation-off

- Tests/ObadhKeyboardLifecycleTests/KeyboardFieldContextTests.swift testHostSmartPunctuationOptOutPreservesStraightQuotesAndDashes
- Shared/Sources/Keyboard/KeyboardFieldPolicy.swift:179-180
- Shared/Sources/Engine/SmartPunctuation.swift:30-45

### slots-six

- Shared/Sources/Engine/KeyboardComposer.swift:17-20 (compositionSuggestionLimit)
- Shared/Sources/Engine/KeyboardComposer.swift:110-114 (autocorrectFetchLimit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:27-29
- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- Shared/Sources/Engine/AutoInsertGate.swift:106-135 (allowsCorrection, shouldAutoInsert)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2685-2714 (commitActiveInputIfNeeded)
- Shared/Sources/Engine/KeyboardComposer.swift:236-263 (commitActiveInput)
- Shared/Sources/Engine/TextCompositionController.swift:107-117 (commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2711 (learn after commit)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2916-2955 (observeCommittedToken)
- obadh_engine docs/design/engine-1.0.md section 5.1 (learn events, receipts)
- obadh_engine src/personal.rs:40-54 (Event codes)

## emoji

### emoji-word-replaces-open-word

- ObadhKeyboard/Sources/KeyboardViewController.swift:3996-4020 (acceptEmojiSuggestion)
- Shared/Sources/Keyboard/SuggestionBarView.swift:87-94 (three emoji, textSlotCount)
- Shared/Sources/Engine/KeyboardComposer.swift:306 (emoji for the literal; none for a smiley or literal input)
- obadh_engine docs/design/emoji-1.0.md section 3 (word emoji lookup); data/emoji/map.tsv

### emoji-phrase-keeps-words

- ObadhKeyboard/Sources/KeyboardViewController.swift:3996-4020 (acceptEmojiSuggestion)
- owner decision 2026-12-10: an emoji for a phrase follows the phrase
- obadh_engine docs/design/emoji-1.0.md section 3 (word emoji lookup); data/emoji/map.tsv

### emoji-carry-after-space

- ObadhKeyboard/Sources/KeyboardViewController.swift:2690-2693 (commitActiveInputIfNeeded, carriedEmojis)
- Shared/Sources/Keyboard/SuggestionBarView.swift:87-94 (three emoji, textSlotCount)
- ObadhKeyboard/Sources/KeyboardViewController.swift:4013-4015 (taking the offer ends it)
- obadh_engine docs/design/emoji-1.0.md section 3 (word emoji lookup); data/emoji/map.tsv

### emoji-carry-ends-at-next-letter

- ObadhKeyboard/Sources/KeyboardViewController.swift:2690-2693 (commitActiveInputIfNeeded, carriedEmojis)
- ObadhKeyboard/Sources/KeyboardViewController.swift:2073-2075 (the next letter clears carriedEmojis)

### emoji-carry-after-punctuation

- ObadhKeyboard/Sources/KeyboardViewController.swift:2690-2693 (commitActiveInputIfNeeded, carriedEmojis)
- ObadhKeyboard/Sources/KeyboardViewController.swift:3904-3908 (didSelectEmoji inserts at the cursor)

### emoji-carry-ends-at-cursor-move

- ObadhKeyboard/Sources/KeyboardViewController.swift:2690-2693 (commitActiveInputIfNeeded, carriedEmojis)
- obadh_engine docs/design/web-1.0.md section 2.6 (word emoji: any change the composer did not make ends the offer)

### emoji-whole-word-only

- Shared/Sources/Engine/KeyboardComposer.swift:306 (emoji for the literal; none for a smiley or literal input)
- obadh_engine docs/design/emoji-1.0.md section 3 (the caller passes text that ends where a word ends)

### emoji-carry-follows-replacement

- ObadhKeyboard/Sources/KeyboardViewController.swift:2690-2693 (commitActiveInputIfNeeded, carriedEmojis)
- Shared/Sources/Engine/KeyboardComposer.swift:150-182 (resolveAutocorrectTarget)
- obadh_engine docs/design/web-1.0.md section 2.6 (the offer after a commit is looked up for the word that committed)

## Web cases

The cases below apply to the web only. A browser types with a computer keyboard or a phone's system
keyboard, where `.`, digits, `$` and `^` sit on the main keys, so the web takes these keys as the
macOS input method does (the engine writes them) and offers what was typed in the bar, as iOS
offers alternatives there (owner, 2026-12-10). The three `commit-symbol-*` cases for `.`, `^` and
`$` describe the iOS symbols pages and apply to iOS only. Paths below are in the obadh-macos
repository at commit 9c4f952.

### web-period-dari

- Sources/InputMethod/ObadhInputController.swift:249-268 (every key but white space feeds the engine)
- the engine's transliteration: `.` is ।
- tests/typing-cases commit-dari (the dari commits the open word and learns it as typed)
- owner, 2026-12-10: the dot is offered in the bar right after it becomes a dari

### web-period-twice

- the engine's transliteration: `..` stays `..`
- obadh_engine web/packages/obadh/src/input/composer.ts substitute (three dots to an ellipsis)

### web-period-ends-offer

- obadh_engine docs/design/web-1.0.md section 2.6 (the dot offer lasts one event)

### web-digits

- Sources/InputMethod/ObadhInputController.swift:249-268 (digits are input, not a selection)
- Sources/InputMethod/CompositionSession.swift:156 (romanAlternative: the typed form beside a token the engine changed)
- Sources/InputMethod/CompositionSession.swift:103 (isLearnable: a token without letters is never learned)
- the engine's transliteration: a colon or a dot between digits stays (১০:৩০, ৩.৫)

### web-digits-as-typed

- Sources/InputMethod/CompositionSession.swift:156 (romanAlternative)
- Sources/InputMethod/CompositionSession.swift:103 (isLearnable)

### web-numbered-list

- the engine's transliteration: `1.` is ১।

### web-caret-dollar

- Sources/InputMethod/ObadhInputController.swift:249-268 (`^` and `$` feed the engine)
- the engine's transliteration: `^` is the chandrabindu, `$` the taka sign
