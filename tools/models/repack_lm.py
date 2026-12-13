#!/usr/bin/env python3
"""Pack a language model's rare-word tensor and bind its ranker to the packed file."""
import argparse
import struct
from pathlib import Path

MODEL_MAGIC = b"OBNEURALLM_V1\0\0\0"
TABLE = 112
TENSOR_ENTRY = 56
F16 = 2
F16_TILED = 3
ROWS_PER_TILE = 8
RANKER_MAGIC = b"OBRANK01"
MODEL_BINDING = 32


def fingerprint(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value or 1


def transpose(data, rows, cols):
    packed = bytearray(data)
    width = 2 * cols
    for base in range(0, rows // ROWS_PER_TILE * width * ROWS_PER_TILE, width * ROWS_PER_TILE):
        for col in range(cols):
            for row in range(ROWS_PER_TILE):
                old = base + row * width + col * 2
                new = base + (col * ROWS_PER_TILE + row) * 2
                packed[new:new + 2] = data[old:old + 2]
    return packed


def pack_model(data):
    if len(data) < TABLE or data[:16] != MODEL_MAGIC or struct.unpack_from("<I", data, 16)[0] != 1:
        raise ValueError("expected an OBNEURALLM_V1 model")
    bands, = struct.unpack_from("<I", data, 48)
    count, = struct.unpack_from("<I", data, 92)
    if not 1 <= bands <= 4 or TABLE + count * TENSOR_ENTRY > len(data):
        raise ValueError("invalid band or tensor table")
    name = f"emb.{bands - 1}".encode()
    entries = [
        at for at in range(TABLE, TABLE + count * TENSOR_ENTRY, TENSOR_ENTRY)
        if data[at:at + 32].partition(b"\0")[0] == name
    ]
    if len(entries) != 1:
        raise ValueError("expected exactly one rare-word tensor")
    entry, = entries
    kind, rows, cols = struct.unpack_from("<III", data, entry + 32)
    offset, = struct.unpack_from("<Q", data, entry + 48)
    end = offset + 2 * rows * cols
    if kind != F16 or rows < ROWS_PER_TILE or cols == 0 or offset < TABLE + count * TENSOR_ENTRY or end > len(data):
        raise ValueError("expected a complete row-major binary16 rare-word tensor")

    old = data[offset:end]
    new = transpose(old, rows, cols)
    restored = bytearray(new)
    complete = rows // ROWS_PER_TILE * ROWS_PER_TILE
    for row in range(complete):
        tile, lane = divmod(row, ROWS_PER_TILE)
        for col in range(cols):
            src = 2 * ((tile * cols + col) * ROWS_PER_TILE + lane)
            dst = 2 * (row * cols + col)
            restored[dst:dst + 2] = new[src:src + 2]
    if restored != old:
        raise ValueError("packing changed a weight")
    model = bytearray(data)
    struct.pack_into("<I", model, entry + 32, F16_TILED)
    model[offset:end] = new
    return model


def rebind(ranker, source, packed):
    if len(ranker) < 80 or ranker[:8] != RANKER_MAGIC or struct.unpack_from("<I", ranker, 8)[0] != 1:
        raise ValueError("expected an OBRANK01 ranker")
    checksum, = struct.unpack_from("<Q", ranker, len(ranker) - 8)
    if checksum != fingerprint(ranker[:-8]):
        raise ValueError("invalid ranker checksum")
    model, = struct.unpack_from("<Q", ranker, MODEL_BINDING)
    if model != fingerprint(source):
        raise ValueError("ranker is not bound to the input model")
    result = bytearray(ranker)
    struct.pack_into("<Q", result, MODEL_BINDING, fingerprint(packed))
    struct.pack_into("<Q", result, len(result) - 8, fingerprint(result[:-8]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("ranker", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model_out = args.output / "obadh-lm.obnlm"
    ranker_out = args.output / "ranker.obrank"
    if model_out.resolve() == args.model.resolve() or ranker_out.resolve() == args.ranker.resolve():
        parser.error("use a separate output directory")
    try:
        source = args.model.read_bytes()
        packed = pack_model(source)
        ranker = rebind(args.ranker.read_bytes(), source, packed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    model_out.write_bytes(packed)
    ranker_out.write_bytes(ranker)


if __name__ == "__main__":
    main()
