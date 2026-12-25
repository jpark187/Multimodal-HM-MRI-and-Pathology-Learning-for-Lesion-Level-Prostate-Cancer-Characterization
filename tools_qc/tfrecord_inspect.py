"""
tfrecord_inspect.py  -  read TFRecord files of tf.train.Example records
without TensorFlow (pure Python + numpy + OpenCV).

As a script: print the fields in the first records and save sample tiles.
  python tfrecord_inspect.py <file.tfrecords> [--n 3] [--save_dir <dir>]

As a module (used by the feature extraction script):
  from tfrecord_inspect import iter_examples, decode_image
  for ex in iter_examples(path):
      img = decode_image(ex["image"][0])     # field names depend on the writer
"""
import gzip
import struct
import sys
import argparse
from pathlib import Path


# ── TFRecord container: [uint64 length][uint32 crc][data][uint32 crc] ─────────
def iter_records(path):
    opener = open
    with open(path, "rb") as f:
        if f.read(2) == b"\x1f\x8b":          # GZIP-compressed TFRecord
            opener = gzip.open
    with opener(path, "rb") as f:
        while True:
            head = f.read(8)
            if not head:
                return
            if len(head) < 8:
                raise IOError("Truncated TFRecord (incomplete length field)")
            (length,) = struct.unpack("<Q", head)
            f.read(4)                          # length CRC (not verified)
            data = f.read(length)
            if len(data) < length:
                raise IOError("Truncated TFRecord (incomplete record)")
            f.read(4)                          # data CRC (not verified)
            yield data


# ── Minimal protobuf decoding for tf.train.Example ────────────────────────────
def _varint(buf, i):
    shift = result = 0
    while True:
        b = buf[i]; i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _fields(buf):
    """Yield (field_number, wire_type, value) for a protobuf message."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v = buf[i:i + 8]; i += 8
        elif wt == 2:
            ln, i = _varint(buf, i); v = buf[i:i + ln]; i += ln
        elif wt == 5:
            v = buf[i:i + 4]; i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wt}")
        yield num, wt, v


def _decode_feature(buf):
    """Feature = oneof { BytesList=1, FloatList=2, Int64List=3 } -> (kind, list)."""
    for num, _, inner in _fields(buf):
        vals = []
        for vnum, vwt, v in _fields(inner):
            if vnum != 1:
                continue
            if num == 1:                                   # bytes
                vals.append(bytes(v))
            elif num == 2:                                 # floats (packed or not)
                if vwt == 2:
                    vals.extend(struct.unpack(f"<{len(v) // 4}f", v))
                else:
                    vals.append(struct.unpack("<f", v)[0])
            elif num == 3:                                 # int64 (packed or not)
                if vwt == 2:
                    j = 0
                    while j < len(v):
                        x, j = _varint(v, j)
                        vals.append(x - (1 << 64) if x >= 1 << 63 else x)
                else:
                    vals.append(v - (1 << 64) if v >= 1 << 63 else v)
        return {1: "bytes", 2: "float", 3: "int64"}.get(num, "?"), vals
    return "empty", []


def parse_example(data):
    """tf.train.Example -> {name: list of values}."""
    out, kinds = {}, {}
    for num, _, features in _fields(data):                # Example.features = 1
        if num != 1:
            continue
        for fnum, _, entry in _fields(features):          # Features.feature = 1 (map)
            if fnum != 1:
                continue
            key, val = None, None
            for enum, _, v in _fields(entry):             # map entry: key=1, value=2
                if enum == 1:
                    key = bytes(v).decode("utf-8", "replace")
                elif enum == 2:
                    val = v
            if key is not None:
                kinds[key], out[key] = _decode_feature(val) if val is not None else ("empty", [])
    return out, kinds


def iter_examples(path):
    for rec in iter_records(path):
        yield parse_example(rec)[0]


def image_kind(b):
    if b[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def decode_image(b):
    """Encoded JPEG/PNG bytes -> HxWx3 RGB uint8 array."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--n", type=int, default=3, help="records to describe")
    p.add_argument("--save_dir", default=None, help="save the first n tiles here")
    p.add_argument("--count", action="store_true", help="also count all records")
    a = p.parse_args()

    for i, rec in enumerate(iter_records(a.path)):
        if i >= a.n:
            break
        ex, kinds = parse_example(rec)
        print(f"\n--- record {i} ({len(rec):,} bytes) ---")
        for k in sorted(ex):
            v = ex[k]
            if kinds[k] == "bytes":
                b = v[0] if v else b""
                kind = image_kind(b)
                if kind:
                    desc = f"{kind} image, {len(b):,} bytes"
                    if a.save_dir:
                        import cv2
                        Path(a.save_dir).mkdir(parents=True, exist_ok=True)
                        img = decode_image(b)
                        out = Path(a.save_dir) / f"record{i}_{k}.png"
                        cv2.imwrite(str(out), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                        desc += f", {img.shape[1]}x{img.shape[0]} -> {out}"
                else:
                    desc = repr(b[:80]) + ("..." if len(b) > 80 else "")
            else:
                desc = str(v[:8]) + (" ..." if len(v) > 8 else "")
            print(f"  {k:24s} {kinds[k]:6s} n={len(v):<4d} {desc}")

    if a.count:
        n = sum(1 for _ in iter_records(a.path))
        print(f"\nTotal records: {n:,}")


if __name__ == "__main__":
    main()
