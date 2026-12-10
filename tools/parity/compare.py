#!/usr/bin/env python3
"""Compare two runs of the parity script; exit 1 on any difference.

    python3 tools/parity/compare.py c.jsonl wasm.jsonl
"""

import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    if len(a) != len(b):
        print(f"different lengths: {len(a)} and {len(b)} results")
    diffs = [(x, y) for x, y in zip(a, b) if x != y]
    for x, y in diffs[:10]:
        print(f"call {x['i']} ({x['op']}):")
        print("  C:   ", json.dumps(x["result"], ensure_ascii=False)[:600])
        print("  wasm:", json.dumps(y["result"], ensure_ascii=False)[:600])
    ops = {}
    for x in a:
        ops[x["op"]] = ops.get(x["op"], 0) + 1
    errors = sum(1 for x in a if isinstance(x["result"], dict) and "error" in x["result"])
    print(f"{len(a)} calls ({errors} refusals), {len(diffs)} differences; "
          + ", ".join(f"{k} {v}" for k, v in sorted(ops.items())))
    sys.exit(1 if diffs or len(a) != len(b) else 0)


if __name__ == "__main__":
    main()
