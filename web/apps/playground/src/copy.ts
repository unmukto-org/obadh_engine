/**
 * The playground's words: the tool's labels. Lines with `{name}` in them are templates the views
 * fill in; the names inside the braces are the contract and are not translated.
 */
export interface PlaygroundContent {
  /** Shown where the editor would be when scripting is off. */
  noscript: string;

  editor: {
    /** The text area's accessible name. */
    label: string;
    /** The candidate window's accessible name. */
    bar: string;
    untitled: string;
    /** The file name field's accessible name. */
    name: string;
    new: string;
    open: string;
    save: string;
    find: string;
    copy: string;
    copied: string;
    undo: string;
    redo: string;
    textSize: string;
    smaller: string;
    larger: string;
    more: string;
    /** The BN / EN switch: its accessible name, its two labels and their full names. */
    language: string;
    bn: string;
    en: string;
    bangla: string;
    english: string;
    inspector: string;
    openFailed: string;
    words: string;
    wordsOne: string;
    characters: string;
    charactersOne: string;
  };

  find: {
    field: string;
    replaceField: string;
    /** `{at}` of `{total}`. */
    count: string;
    none: string;
    previous: string;
    next: string;
    showReplace: string;
    replace: string;
    replaceAll: string;
    close: string;
  };

  /** Said only when something is wrong; loading shows as a line, without words. */
  status: {
    lexiconFailed: string;
    modelFailed: string;
    held: string;
    download: string;
    offline: string;
    storageShort: string;
    noModels: string;
    manifestFailed: string;
    insecure: string;
    unsupported: string;
    startFailed: string;
    stopped: string;
    retry: string;
    restart: string;
    dismiss: string;
  };

  problems: {
    http: string;
    network: string;
    integrity: string;
    part: string;
    other: string;
  };

  inspector: {
    label: string;
    close: string;
    tabs: Record<'candidates' | 'next' | 'timings' | 'raw', string>;
    untracked: string;
    typing: string;
    committedBy: Record<'literal' | 'gate' | 'loanword' | 'tap' | 'tapLiteral' | 'alternative' | 'nextWord' | 'emoji' | 'left', string>;
    keys: string;
    waiting: string;
    needsLexicon: string;
    ranked: string;
    generator: string;
    noneOfThese: string;
    noModel: string;
    noRanker: string;
    rankerBoundElsewhere: string;
    noCorrections: string;
    /** Tags for entries the generator did not offer. */
    asTyped: string;
    proposed: string;
    /** The mark on the generator's list where automatic replacement stops reading. */
    gateCut: string;
    /** The detail area's labels. */
    source: string;
    place: string;
    probability: string;
    edit: string;
    keyRepair: string;
    frequency: string;
    confidence: string;
    notOffered: string;
    literalNotInLexicon: string;
    sources: Record<number, string>;
    unknownSource: string;
    nextHere: string;
    nextCaret: string;
    nextNeedsModel: string;
    nextNone: string;
    thisWordHere: string;
    notInVocabulary: string;
    suppressed: string;
    /** The next-word chart's legend. */
    learned: string;
    taken: string;
    keyToField: string;
    keyToCandidates: string;
    commitToNextWords: string;
    inspectorCall: string;
    lastKey: string;
    median: string;
    slowest: string;
    /** The mark for the selected word's own samples on the timing plots. */
    sample: string;
    thisWordSample: string;
    start: string;
    engineReady: string;
    lexiconInUse: string;
    languageModelInUse: string;
    clock: string;
    under: string;
    notMeasured: string;
    rawNone: string;
    /** The JSON viewer. */
    copy: string;
    copied: string;
    items: string;
    itemsOne: string;
    fields: string;
    fieldsOne: string;
    refused: string;
  };

  store: {
    heading: string;
    keptAside: string;
    storageError: string;
    export: string;
    import: string;
    forget: string;
    confirmForget: string;
    confirmImport: string;
    confirm: string;
    replace: string;
    keep: string;
    imported: string;
    importFailed: string;
    forgotten: string;
    forgottenElsewhere: string;
    saveFailed: string;
    storageFull: string;
  };
}

/*
  Sizes are in megabytes of a million bytes, the unit the model files are listed in.
*/
export const playground: PlaygroundContent = {
  noscript: 'The editor needs JavaScript.',

  editor: {
    label: 'Text',
    bar: 'Suggestions',
    untitled: 'Untitled',
    name: 'File name',
    new: 'New',
    open: 'Open',
    save: 'Save',
    find: 'Find',
    copy: 'Copy all',
    copied: 'Copied',
    undo: 'Undo',
    redo: 'Redo',
    textSize: 'Text size',
    smaller: 'Smaller text',
    larger: 'Larger text',
    more: 'More',
    language: 'Typing language',
    bn: 'BN',
    en: 'EN',
    bangla: 'Bangla',
    english: 'English',
    inspector: 'Inspector',
    openFailed: 'Couldn’t open {name}.',
    words: '{count} words',
    wordsOne: '1 word',
    characters: '{count} characters',
    charactersOne: '1 character',
  },

  find: {
    field: 'Find',
    replaceField: 'Replace with',
    count: '{at} of {total}',
    none: 'No matches',
    previous: 'Previous match',
    next: 'Next match',
    showReplace: 'Replace',
    replace: 'Replace',
    replaceAll: 'Replace all',
    close: 'Close',
  },

  status: {
    lexiconFailed: 'Couldn’t load corrections: {reason}',
    modelFailed: 'Couldn’t load word suggestions: {reason}',
    held: 'Word suggestions wait because this browser asked to save data.',
    download: 'Download {total} MB',
    offline: 'Offline.',
    storageShort: 'This browser has no room to keep the models, so they download again next time.',
    noModels: 'This build has no models, so there are no suggestions.',
    manifestFailed: 'Couldn’t load the model list ({reason}), so there are no suggestions.',
    insecure: 'Models need https or localhost, so there are no suggestions.',
    unsupported: 'This browser can’t run Obadh: it needs WebAssembly SIMD.',
    startFailed: 'The engine didn’t start: {reason}',
    stopped: 'The engine stopped: {reason}',
    retry: 'Retry',
    restart: 'Restart',
    dismiss: 'Dismiss',
  },

  problems: {
    http: '{file} answered {status}.',
    network: 'the network failed for {file}.',
    integrity: '{file} failed its checksum.',
    part: '{file} didn’t open ({status}).',
    other: '{message}',
  },

  inspector: {
    label: 'Inspector',
    close: 'Close',
    tabs: {
      candidates: 'Candidates',
      next: 'Next words',
      timings: 'Timings',
      raw: 'Raw',
    },
    untracked: 'Not typed here',
    typing: 'Typing',
    committedBy: {
      literal: 'Typed',
      gate: 'Auto-replaced',
      loanword: 'Loanword',
      tap: 'Picked',
      tapLiteral: 'Kept as typed',
      alternative: 'Swapped',
      nextWord: 'Next word',
      emoji: 'Emoji',
      left: 'Left open',
    },
    keys: 'Keys',
    waiting: 'Waiting',
    needsLexicon: 'Needs the lexicon',
    ranked: 'Ranked',
    generator: 'Generator',
    noneOfThese: 'None of these',
    noModel: 'No language model',
    noRanker: 'No ranker',
    rankerBoundElsewhere: 'Ranker trained on other files',
    noCorrections: 'Only the typed word',
    asTyped: 'typed',
    proposed: 'lm',
    gateCut: 'auto-replace',
    source: 'Source',
    place: 'Generator place',
    probability: 'Probability',
    edit: 'Edit cost',
    keyRepair: 'Key repair',
    frequency: 'Frequency',
    confidence: 'Confidence',
    notOffered: 'Not offered',
    literalNotInLexicon: 'Not in the lexicon',
    sources: {
      0: 'Exact word',
      1: 'Spelling edit',
      2: 'Vowel sign edit',
      3: 'Vowel length',
      4: 'Word completion',
      5: 'Stem and suffix',
      6: 'Dropped vowels',
      7: 'Consonant swap',
      8: 'Key repair',
      9: 'Loanword',
      10: 'Near loanword',
      12: 'Transliteration',
    },
    unknownSource: 'Source {code}',
    nextHere: 'In this word’s place',
    nextCaret: 'At the caret',
    nextNeedsModel: 'Needs the language model',
    nextNone: 'None',
    thisWordHere: 'This word',
    notInVocabulary: 'not in the vocabulary',
    suppressed: 'hidden by the safety list',
    learned: 'Learned',
    taken: 'written here',
    keyToField: 'Key to text',
    keyToCandidates: 'Key to candidates',
    commitToNextWords: 'Commit to next words',
    inspectorCall: 'Inspector call',
    lastKey: 'last',
    median: 'median',
    slowest: 'max',
    sample: 'Sample',
    thisWordSample: 'This word',
    start: 'Start',
    engineReady: 'Engine',
    lexiconInUse: 'Lexicon',
    languageModelInUse: 'Language model',
    clock: 'Clock step {step}',
    under: '< {step}',
    notMeasured: '–',
    rawNone: 'No answer recorded',
    copy: 'Copy',
    copied: 'Copied',
    items: '{count} items',
    itemsOne: '1 item',
    fields: '{count} fields',
    fieldsOne: '1 field',
    refused: 'The engine refused {name}.',
  },

  store: {
    heading: 'Learned words',
    keptAside: 'The saved words didn’t open ({status}), so this starts empty.',
    storageError: 'Browser storage is unavailable, so nothing is kept.',
    export: 'Export',
    import: 'Import',
    forget: 'Forget',
    confirmForget: 'Forget all learned words?',
    confirmImport: 'Replace learned words with {name}?',
    confirm: 'Forget',
    replace: 'Replace',
    keep: 'Cancel',
    imported: 'Imported.',
    importFailed: 'Import failed ({status}).',
    forgotten: 'Forgotten.',
    forgottenElsewhere: 'Forgotten in another tab.',
    saveFailed: 'Not saved: {reason}',
    storageFull: 'Storage is full, so this wasn’t saved.',
  },
};
