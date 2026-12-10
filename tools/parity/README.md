# The C-vs-web parity check

`run.sh` runs one script of calls through the C ABI (`run_c.py`, ctypes over the native
library) and through the web build (`run_wasm.mjs`, Node over the wasm-pack output), and
`compare.py` requires the two results to be equal exactly.

```
tools/parity/run.sh               # the test bundle (tests/support/bundle.rs), as CI runs it
tools/parity/run.sh <model dir>   # a directory with the fixed file names, e.g. the release set
```

Needs Python 3, Node and wasm-pack.

## The script

`generate.py` writes it, deterministically from a seed. Each call names its handles (models
`m*`, stores `p*`, sessions `s*`) and its arguments. A text argument is a string or
`{"var": name}`: `commit` appends the literal of its keys and a space to `typing`, keeping the
text before it in `before` and the literal in `literal`, so each runner builds the committed
text with its own transport. Text is well-formed Unicode only; malformed text is a different
input on each side and is tested by each transport's own tests.

## The normal form

Both runners print one JSON line per call, `{"i", "op", "result"}`, in the web build's schema:

- a refusal is `{"error": "<status name>"}`;
- 64-bit values (receipts, generations, frequencies, fingerprints) are decimal strings;
- floats are their IEEE 754 binary32 bit patterns as 8 hex digits, so equality is to the bit;
- a C sentinel is `null`; flag bits are named booleans;
- an exported store is its length and SHA-256.

The C ABI answers some calls without a status (`transliterate`, `alternatives`, `frequency`,
`isProtected`, `generation`, `export`); where the web build throws for those, the runner
records the C empty value instead.
