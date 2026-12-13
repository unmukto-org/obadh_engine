#!/usr/bin/env python3
"""Publishes the engine's model files to Hugging Face (docs/design/web-1.0.md, 4.1).

  tools/models/publish.py stage           check the set and write the repository's content
  tools/models/publish.py upload --yes    upload it to unmukto/obadh_engine and pin it in models.lock
  tools/models/publish.py verify          download every pinned file again and compare it

`stage` reads the files in models/ that models.lock names, requires each to match its SHA-256,
opens them as one bundle with every part loaded and the ranker bound (tests/bundle_artifacts.rs),
runs the C-vs-web parity check on them (tools/parity), and writes target/models-release/: the
engine files, manifest.json (sizes, SHA-256, tools/models/provenance.json, and the obadh-lm the
ranker was trained with) and README.md (tools/models/card.md).

`upload` needs obadh-lm already published and pinned in models.lock (it is published first, from
the obadh-lm repository), a card without `[owner:` or `[pending:` notes, and `hf auth login`. It
records the commit in models.lock; run `verify` after it, and commit models.lock.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOCK = os.path.join(ROOT, "models.lock")
MODELS = os.path.join(ROOT, "models")
STAGE = os.path.join(ROOT, "target", "models-release")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "unmukto/obadh_engine"
LM_REPO = "unmukto/obadh-lm"
ENGINE_FILES = ["bn.fst", "en_bn_loanwords.fst", "translit.bin", "ranker.obrank", "bn_emoji.bin"]
LM_FILE = "obadh-lm.obnlm"
SOURCE = re.compile(r"^hf:([^@]+)@([0-9a-f]{40})/(.+)$")


def fail(msg):
    sys.exit(f"publish: {msg}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_lock():
    entries = {}
    with open(LOCK, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            name, source, digest, size = parts
            entries[name] = {"source": source, "sha256": digest, "bytes": int(size)}
    missing = set(ENGINE_FILES + [LM_FILE]) - set(entries)
    if missing:
        fail(f"models.lock does not name {', '.join(sorted(missing))}")
    return entries


def write_lock_sources(sources):
    """Replaces the source column of the named files, keeping everything else as it is."""
    out = []
    with open(LOCK, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if parts and not parts[0].startswith("#") and parts[0] in sources:
                name, _, digest, size = parts
                line = f"{name:<20} {sources[name]:<7} {digest}  {size}\n"
            out.append(line)
    with open(LOCK, "w", encoding="utf-8") as f:
        f.writelines(out)


def run(argv, env=None):
    print("$", " ".join(argv), flush=True)
    subprocess.run(argv, cwd=ROOT, check=True, env={**os.environ, **(env or {})})


def stage(_args):
    lock = read_lock()
    for name in ENGINE_FILES + [LM_FILE]:
        path = os.path.join(MODELS, name)
        if not os.path.exists(path):
            fail(f"models/{name} is missing (tools/fetch-models.sh)")
        if sha256(path) != lock[name]["sha256"] or os.path.getsize(path) != lock[name]["bytes"]:
            fail(f"models/{name} does not match models.lock")
    run(["cargo", "test", "--locked", "--release", "--all-features", "--test", "bundle_artifacts"],
        env={"OBADH_REQUIRE_ARTIFACTS": "1"})
    run(["tools/parity/run.sh", MODELS])

    provenance = json.load(open(os.path.join(HERE, "provenance.json"), encoding="utf-8"))
    lm = lock[LM_FILE]
    m = SOURCE.match(lm["source"])
    manifest = {
        "repository": REPO,
        "files": [
            {
                "name": name,
                "bytes": lock[name]["bytes"],
                "sha256": lock[name]["sha256"],
                **provenance["files"][name],
            }
            for name in ENGINE_FILES
        ],
        "obadh_lm": {
            "repository": m.group(1) if m else LM_REPO,
            "commit": m.group(2) if m else None,
            "file": m.group(3) if m else LM_FILE,
            "bytes": lm["bytes"],
            "sha256": lm["sha256"],
            **provenance.get("obadh_lm", {}),
        },
    }
    shutil.rmtree(STAGE, ignore_errors=True)
    os.makedirs(STAGE)
    for name in ENGINE_FILES:
        shutil.copyfile(os.path.join(MODELS, name), os.path.join(STAGE, name))
    with open(os.path.join(STAGE, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    shutil.copyfile(os.path.join(HERE, "card.md"), os.path.join(STAGE, "README.md"))
    print(f"staged {REPO} in {os.path.relpath(STAGE, ROOT)}")


def upload(args):
    if not args.yes:
        fail("upload publishes the files; pass --yes")
    if not os.path.exists(os.path.join(STAGE, "manifest.json")):
        fail("run stage first")
    manifest = json.load(open(os.path.join(STAGE, "manifest.json"), encoding="utf-8"))
    if not manifest["obadh_lm"]["commit"]:
        fail(f"{LM_FILE} is not pinned in models.lock: publish obadh-lm first and record its source")
    card = open(os.path.join(STAGE, "README.md"), encoding="utf-8").read()
    if "[owner:" in card or "[pending:" in card:
        fail("the card still holds [owner: or [pending: notes")
    lock = read_lock()
    for name in ENGINE_FILES:
        if sha256(os.path.join(STAGE, name)) != lock[name]["sha256"]:
            fail(f"the staged {name} does not match models.lock: stage again")
    run(["hf", "upload", REPO, STAGE, ".", "--commit-message", "The engine's model files"])
    out = subprocess.run(["git", "ls-remote", f"https://huggingface.co/{REPO}", "refs/heads/main"],
                         check=True, capture_output=True, text=True).stdout.split()
    if not out or not re.fullmatch(r"[0-9a-f]{40}", out[0]):
        fail("could not read the uploaded commit")
    commit = out[0]
    write_lock_sources({name: f"hf:{REPO}@{commit}/{name}" for name in ENGINE_FILES})
    print(f"pinned {REPO}@{commit} in models.lock; run verify, then commit models.lock")


def verify(_args):
    lock = read_lock()
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        for name, entry in lock.items():
            m = SOURCE.match(entry["source"])
            if not m:
                print(f"not published  {name}")
                failed = True
                continue
            url = f"https://huggingface.co/{m.group(1)}/resolve/{m.group(2)}/{m.group(3)}"
            path = os.path.join(tmp, name)
            with urllib.request.urlopen(url) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f)
            ok = sha256(path) == entry["sha256"] and os.path.getsize(path) == entry["bytes"]
            print(f"{'ok' if ok else 'MISMATCH':<14} {name}")
            failed |= not ok
    if failed:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("stage").set_defaults(f=stage)
    u = sub.add_parser("upload")
    u.add_argument("--yes", action="store_true", help="publish")
    u.set_defaults(f=upload)
    sub.add_parser("verify").set_defaults(f=verify)
    args = p.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
