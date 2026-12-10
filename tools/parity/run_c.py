#!/usr/bin/env python3
"""Run the parity script through the C ABI and print one normalized result per call (JSON lines).

    python3 tools/parity/run_c.py <libobadh_engine.dylib|.so> <model dir> ops.json > c.jsonl

The normal form is the web build's schema (tools/parity/README.md): status names for failures,
null for C sentinels, decimal strings for 64-bit values, float32 bit patterns as hex.
"""

import ctypes as C
import hashlib
import json
import os
import struct
import sys
import tempfile

STATUS = [
    "Ok", "NullHandle", "InvalidArgument", "InvalidUtf8", "MalformedInput", "InputTooLong",
    "UnsupportedMode", "NoModel", "UnreadableFile", "InvalidArtifact", "BoundToOtherFiles",
    "PersonalStoreNewer", "PersonalStoreCorrupt", "PersonalStoreBeforeClear",
    "PersonalStoreTooLarge", "UnknownEvent", "UnknownReceipt", "NotSupplied",
]
NAMES = ["bn.fst", "en_bn_loanwords.fst", "translit.bin", "obadh-lm.obnlm", "ranker.obrank",
         "bn_emoji.bin"]

lib = C.CDLL(sys.argv[1])
P, U8P, SZ, U32, U64 = C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint32, C.c_uint64
U32P = C.POINTER(C.c_uint32)


def sig(name, restype, *argtypes):
    f = getattr(lib, name)
    f.restype, f.argtypes = restype, list(argtypes)
    return f


engine_new = sig("obadh_engine_new", P)
transliterate = sig("obadh_transliterate", SZ, P, U8P, SZ, C.c_void_p, SZ)
transliterate_lenient = sig("obadh_transliterate_lenient", SZ, P, U8P, SZ, C.c_void_p, SZ)
transliterate_keys = sig("obadh_transliterate_keys", SZ, U8P, SZ, C.c_void_p, SZ, U32P)
model_open = sig("obadh_model_open", P, U8P, SZ, U32P, U32P)
model_fingerprint = sig("obadh_model_fingerprint", U64, P)
model_part_status = sig("obadh_model_part_status", U32, P, U32)
model_detailed = sig("obadh_model_detailed", SZ, P, U8P, SZ, U32, C.c_void_p, SZ, U32P)
model_alternatives = sig("obadh_model_alternatives", SZ, P, U8P, SZ, U32, C.c_void_p, SZ)
model_frequency = sig("obadh_model_frequency", U64, P, U8P, SZ)
model_word_emoji = sig("obadh_model_word_emoji", SZ, P, U8P, SZ, C.c_void_p, SZ, U32P)
smiley = sig("obadh_smiley", SZ, U8P, SZ, U32, C.c_void_p, SZ, U32P)
personal_new = sig("obadh_personal_new", P)
personal_import = sig("obadh_personal_import", U32, P, U8P, SZ, U64, U64)
personal_export = sig("obadh_personal_export", SZ, P, C.c_void_p, SZ)
personal_generation = sig("obadh_personal_generation", U64, P)
personal_clear = sig("obadh_personal_clear", None, P, U64)
personal_learn = sig("obadh_personal_learn", U64, P, P, U8P, SZ, U8P, SZ, U32, U64, U32P)
personal_unlearn = sig("obadh_personal_unlearn", U32, P, U64)
personal_restore = sig("obadh_personal_restore_protection", U32, P, U8P, SZ, C.c_double, U64, U64)
personal_is_protected = sig("obadh_personal_is_protected", U32, P, U8P, SZ, U64)
session_new = sig("obadh_session_new", P, P, P)
session_sync = sig("obadh_session_sync", U32, P, U8P, SZ)
session_suggest = sig("obadh_session_suggest", SZ, P, U8P, SZ, U8P, SZ, U32, U64, C.c_void_p, SZ, U32P)
session_score = sig("obadh_session_score", SZ, P, U8P, SZ, U8P, SZ, C.c_void_p, SZ, U32P)
session_rank = sig("obadh_session_rank", SZ, P, U8P, SZ, U8P, SZ, U64, U32, U32, C.c_void_p, SZ, U32P)


def call(f, *args, status=True):
    """An snprintf-style call: size it, then fill it. Returns (bytes, status name)."""
    st = C.c_uint32(0xFFFFFFFF)
    extra = (C.byref(st),) if status else ()
    need = f(*args, None, 0, *extra)
    buf = C.create_string_buffer(max(need, 1))
    got = f(*args, buf, need, *extra)
    assert got == need, (f, got, need)
    return buf.raw[:need], (STATUS[st.value] if status else "Ok")


def utf8(s):
    b = s.encode("utf-8")
    return b, len(b)


class Reader:
    def __init__(self, b):
        self.b, self.at = b, 0

    def take(self, fmt):
        v = struct.unpack_from("<" + fmt, self.b, self.at)
        self.at += struct.calcsize("<" + fmt)
        return v[0] if len(v) == 1 else v

    def str(self):
        n = self.take("I")
        s = self.b[self.at:self.at + n].decode("utf-8")
        self.at += n
        return s

    def f32(self):
        bits = self.take("I")
        return f"{bits:08x}"

    def end(self):
        assert self.at == len(self.b), (self.at, len(self.b))


def correction(r, text=None):
    out = {"text": r.str() if text is None else text}
    out["source"] = r.take("B")
    out["editCost"] = r.take("H")
    repair = r.take("H")
    out["romanRepairCost"] = None if repair == 0xFFFF else repair
    out["frequency"] = str(r.take("Q"))
    conf = r.take("H")
    out["confidence"] = None if conf == 0xFFFF else conf
    return out


def corrections(r):
    return [correction(r) for _ in range(r.take("I"))]


def ranking(b, gate_mode):
    r = Reader(b)
    count, flags, none = r.take("I"), r.take("I"), r.f32()
    probabilities = bool(flags & 1)
    items = []
    for _ in range(count):
        text = r.str()
        iflags = r.take("B")
        index = r.take("I")
        offer = correction(r, text="")
        prob = r.f32()
        del offer["text"]
        items.append({
            "text": text,
            "literal": bool(iflags & 1),
            "proposed": bool(iflags & 2),
            "generator": None if index == 0xFFFFFFFF else {"index": index, **offer},
            "probability": prob if probabilities else None,
        })
    gate = corrections(r) if gate_mode else None
    r.end()
    return {
        "items": items,
        "none": none if probabilities else None,
        "probabilities": probabilities,
        "rankerBoundElsewhere": bool(flags & 2),
        "noRanker": bool(flags & 4),
        "noModel": bool(flags & 8),
        "gate": gate,
    }


def main():
    model_dir, ops = sys.argv[2], json.load(open(sys.argv[3]))["ops"]
    engine = engine_new()
    models, stores, sessions, results = {}, {}, {}, []
    var = {"typing": "", "before": "", "literal": ""}
    tmp = tempfile.TemporaryDirectory()

    def text(v):
        return var[v["var"]] if isinstance(v, dict) else v

    for i, o in enumerate(ops):
        op = o["op"]
        res = None
        if op == "open":
            d = os.path.join(tmp.name, f"m{i}")
            os.makedirs(d)
            names = NAMES if o["files"] == "all" else o["files"]
            for n in names:
                src = os.path.join(model_dir, n)
                if os.path.exists(src):
                    if n in o.get("junk", []):
                        open(os.path.join(d, n), "wb").write(b"junk")
                    else:
                        os.symlink(os.path.abspath(src), os.path.join(d, n))
            st = C.c_uint32(0)
            b, n = utf8(d)
            h = model_open(b, n, C.byref(st), None)
            models[o["model"]] = h
            res = {"ok": True} if h else {"error": STATUS[st.value]}
        elif op == "parts":
            m = models[o["model"]]
            keys = ["loanwords", "transliteration", "languageModel", "ranker", "wordEmoji"]
            res = {k: STATUS[model_part_status(m, j)] for j, k in enumerate(keys)}
        elif op == "fingerprint":
            res = str(model_fingerprint(models[o["model"]]))
        elif op == "personal":
            stores[o["p"]] = personal_new()
            res = {"ok": True}
        elif op == "session":
            sessions[o["s"]] = session_new(models[o["model"]], stores.get(o["p"]) if o["p"] else None)
            res = {"ok": True}
        elif op in ("transliterate", "transliterate_lenient"):
            f = transliterate if op == "transliterate" else transliterate_lenient
            b, _ = call(f, engine, *utf8(o["text"]), status=False)
            res = b.decode("utf-8")
        elif op in ("transliterate_keys", "commit"):
            b, st = call(transliterate_keys, *utf8(o["keys"]))
            res = b.decode("utf-8") if st == "Ok" else {"error": st}
            if op == "commit" and isinstance(res, str):
                var["before"], var["literal"] = var["typing"], res
                var["typing"] += res + " "
        elif op == "rank":
            b, st = call(session_rank, sessions[o["s"]], *utf8(text(o["committed"])),
                         *utf8(o["keys"]), 0, o["mode"], o["gate"])
            res = ranking(b, o["mode"] & 1) if st == "Ok" else {"error": st}
        elif op == "suggest":
            b, st = call(session_suggest, sessions[o["s"]], *utf8(text(o["committed"])),
                         *utf8(o["keys"]), o["limit"], o["now"])
            if st == "Ok":
                r = Reader(b)
                res = []
                for _ in range(r.take("I")):
                    t, f, sc = r.str(), r.take("B"), r.f32()
                    res.append({"text": t, "score": sc, "personalEvidence": bool(f & 1),
                                "offeredByModel": bool(f & 2)})
                r.end()
            else:
                res = {"error": st}
        elif op == "score":
            packed = struct.pack("<I", len(o["words"]))
            for w in o["words"]:
                wb = w.encode()
                packed += struct.pack("<I", len(wb)) + wb
            b, st = call(session_score, sessions[o["s"]], *utf8(text(o["committed"])),
                         packed, len(packed))
            if st == "Ok":
                r = Reader(b)
                res = []
                for _ in range(r.take("I")):
                    lp, f = r.f32(), r.take("B")
                    res.append({"logProbability": lp, "known": bool(f & 1), "suppressed": bool(f & 2)})
                r.end()
            else:
                res = {"error": st}
        elif op == "sync":
            st = STATUS[session_sync(sessions[o["s"]], *utf8(text(o["committed"])))]
            res = {"Ok": True, "NoModel": False}.get(st, {"error": st})
        elif op == "learn":
            st = C.c_uint32(0xFFFFFFFF)
            m = models[o["model"]] if o["model"] else None
            receipt = personal_learn(stores[o["p"]], m, *utf8(text(o["committed"])),
                                     *utf8(text(o["word"])), o["event"], o["now"], C.byref(st))
            res = str(receipt) if STATUS[st.value] == "Ok" else {"error": STATUS[st.value]}
        elif op == "unlearn":
            prior = o.get("receipt") or results[o["receipt_of"]]
            receipt = int(prior) if isinstance(prior, str) else 0  # a failed learn has none
            st = STATUS[personal_unlearn(stores[o["p"]], receipt)]
            res = {"Ok": True, "UnknownReceipt": False}.get(st, {"error": st})
        elif op == "detailed":
            b, st = call(model_detailed, models[o["model"]], *utf8(o["keys"]), o["limit"])
            res = corrections(Reader(b)) if st == "Ok" else {"error": st}
        elif op == "alternatives":
            b, _ = call(model_alternatives, models[o["model"]], *utf8(o["word"]), o["limit"],
                        status=False)
            r = Reader(b)
            res = [r.str() for _ in range(r.take("I"))]
            r.end()
        elif op == "frequency":
            res = str(model_frequency(models[o["model"]], *utf8(o["word"])))
        elif op == "word_emoji":
            b, st = call(model_word_emoji, models[o["model"]], *utf8(text(o["text"])))
            if st == "Ok":
                r = Reader(b)
                res = {"words": r.take("B"), "emoji": []}
                for _ in range(r.take("B")):
                    n = r.take("B")
                    res["emoji"].append(b[r.at:r.at + n].decode("utf-8"))
                    r.at += n
                r.end()
            else:
                res = {"error": st}
        elif op == "smiley":
            b, st = call(smiley, *utf8(o["keys"]), o["mode"])
            if st == "Ok":
                r = Reader(b)
                flags, n = r.take("B"), r.take("B")
                emoji = b[r.at:r.at + n].decode("utf-8")
                r.at += n
                r.end()
                res = {"emoji": emoji if flags & 1 else None, "longer": bool(flags & 2)}
            else:
                res = {"error": st}
        elif op == "is_protected":
            res = bool(personal_is_protected(stores[o["p"]], *utf8(o["word"]), o["now"]))
        elif op == "restore":
            st = STATUS[personal_restore(stores[o["p"]], *utf8(o["word"]), o["score"], o["updated"],
                                         o["now"])]
            res = {"ok": True} if st == "Ok" else {"error": st}
        elif op == "generation":
            res = str(personal_generation(stores[o["p"]]))
        elif op == "export":
            b, _ = call(personal_export, stores[o["p"]], status=False)
            res = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
        elif op == "import":
            if o["source"] == "junk":
                data = b"junk"
            else:
                data, _ = call(personal_export, stores[o["source"]], status=False)
            marker = o["marker"]
            marker = personal_generation(stores[marker.split(":")[1]]) if marker.startswith(
                "generation:") else int(marker)
            st = STATUS[personal_import(stores[o["p"]], data, len(data), marker, o["now"])]
            res = {"ok": True} if st == "Ok" else {"error": st}
        elif op == "clear":
            personal_clear(stores[o["p"]], int(o["generation"]))
            res = {"ok": True}
        else:
            raise SystemExit(f"unknown op {op}")
        results.append(res)
        print(json.dumps({"i": i, "op": op, "result": res}, ensure_ascii=False))


if __name__ == "__main__":
    main()
