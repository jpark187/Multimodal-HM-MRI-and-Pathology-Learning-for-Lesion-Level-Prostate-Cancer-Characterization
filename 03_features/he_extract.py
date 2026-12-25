"""
he_extract.py  -  HistoEncoder feature extraction for v6 TFRecord tiles.

Reads the per-slide summaries and TFRecords written by process_slides v6,
runs HistoEncoder on every tile, and saves one feature file per slide:

  <out_dir>/<tile_label>/<patient>/<slide>.npz    features + tile coordinates
  <out_dir>/<tile_label>/<patient>/<slide>.json   settings + status (written last)

Preprocessing matches HistoEncoder's own CLI: resize to 224 px, scale to [0,1],
normalise with this slide's channel mean/std (from up to 1,000 random tiles).

Work-queue design: run as many workers as you like (any teammate, any time).
Each worker claims one slide at a time with a lock, skips finished slides,
and stops when nothing is left.

Usage:
  # once, on the login node (compute nodes may have no internet):
  python he_extract.py --download_only --weights_dir <shared dir>

  # on a GPU node (via he_worker.sh):
  python he_extract.py --summaries_dir .../path_v6/summaries --out_dir .../features \
                       --weights_dir <shared dir>

  # quick check without a GPU or model (reads tiles, coordinates, mean/std):
  python he_extract.py ... --check_only --slides SXX-XXXXX_C10-1_01
"""
import argparse
import json
import os
import random
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfrecord_inspect import parse_example, decode_image  # noqa: E402

VERSION = "he-1.0"


# ── TFRecord index: byte offset of every record, so workers read tiles on demand ──
def index_tfrecord(path):
    """Return (offsets, lengths, loc_x, loc_y, slide_names) for every record."""
    offsets, lengths, lx, ly, names = [], [], [], [], set()
    with open(path, "rb") as f:
        if f.read(2) == b"\x1f\x8b":
            raise ValueError("GZIP TFRecords are not seekable; please write uncompressed")
        f.seek(0)
        pos = 0
        while True:
            head = f.read(8)
            if not head:
                break
            (n,) = struct.unpack("<Q", head)
            f.read(4)
            data = f.read(n)
            f.read(4)
            ex, _ = parse_example(data)
            offsets.append(pos + 12)
            lengths.append(n)
            lx.append(ex.get("loc_x", [-1])[0])
            ly.append(ex.get("loc_y", [-1])[0])
            if "slide" in ex:
                names.add(ex["slide"][0].decode("utf-8", "replace"))
            pos += 8 + 4 + n + 4
    return (np.array(offsets, np.int64), np.array(lengths, np.int64),
            np.array(lx, np.int64), np.array(ly, np.int64), names)


def read_image(path, offset, length, fh=None):
    close = fh is None
    fh = fh or open(path, "rb")
    try:
        fh.seek(offset)
        ex, _ = parse_example(fh.read(length))
    finally:
        if close:
            fh.close()
    return decode_image(ex["image_raw"][0])


def loc_convention(loc_x, loc_y, size0):
    """Detect whether loc_x/loc_y are tile centres or top-left corners."""
    if size0 <= 0 or len(loc_x) == 0:
        return "unknown"
    half = size0 / 2.0
    on_grid = np.mean((loc_x % size0 == 0) & (loc_y % size0 == 0))
    centred = np.mean((np.abs((loc_x % size0) - half) <= 1) & (np.abs((loc_y % size0) - half) <= 1))
    if centred > 0.95:
        return "center"
    if on_grid > 0.95:
        return "top-left"
    return "unknown"


def slide_mean_std(path, offsets, lengths, n_samples, seed=0):
    """Per-slide channel mean/std in [0,1], computed like HistoPrep (mean of per-tile values)."""
    idx = list(range(len(offsets)))
    random.Random(seed).shuffle(idx)
    idx = idx[:n_samples]
    means, stds = [], []
    with open(path, "rb") as fh:
        for i in sorted(idx):
            img = read_image(path, offsets[i], lengths[i], fh).astype(np.float64)
            means.append(img.reshape(-1, 3).mean(0) / 255.0)
            stds.append(img.reshape(-1, 3).std(0) / 255.0)
    return np.mean(means, 0).tolist(), np.mean(stds, 0).tolist(), len(idx)


# ── Slide discovery, locking, done-check ──────────────────────────────────────
def find_slides(summaries_dir, patients=None, slides=None):
    out = []
    for js in sorted(Path(summaries_dir).glob("*/*.json")):
        try:
            s = json.loads(js.read_text())
        except Exception:
            continue
        if s.get("status") != "OK" or not s.get("tfrecords_ok", False):
            continue
        if patients and s["patient_id"] not in patients:
            continue
        if slides and s["slide_name"] not in slides:
            continue
        out.append(s)
    return out


def settings_key(a):
    return {"model": a.model, "num_blocks": a.num_blocks, "avg_pool": a.avg_pool,
            "input_size": a.input_size, "norm_samples": a.norm_samples,
            "extractor_version": VERSION}


def is_done(meta_path, key, n_expected):
    if not meta_path.exists():
        return False
    try:
        m = json.loads(meta_path.read_text())
    except Exception:
        return False
    return (m.get("status") == "OK" and m.get("n_tiles") == n_expected
            and all(m.get(k) == v for k, v in key.items()))


def claim(lock_dir, name, stale_hours):
    lock = lock_dir / name
    try:
        os.mkdir(lock)
    except FileExistsError:
        age_h = (time.time() - lock.stat().st_mtime) / 3600
        if age_h < stale_hours:
            return None
        import shutil
        shutil.rmtree(lock, ignore_errors=True)       # stale: previous worker died
        try:
            os.mkdir(lock)
        except FileExistsError:
            return None
    (lock / "owner").write_text(
        f"{os.environ.get('USER', '?')} job {os.environ.get('SLURM_JOB_ID', '-')} "
        f"on {socket.gethostname()} since {time.strftime('%F %T')}\n")
    return lock


# ── Model + dataset (torch imported lazily so --check_only needs no torch) ────
def build_encoder(a):
    os.environ["TORCH_HOME"] = a.weights_dir
    import torch
    import histoencoder.functional as F
    enc = F.create_encoder(a.model)
    dev = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    return enc.to(dev).eval(), dev


def make_loader(path, offsets, lengths, mean, std, a):
    import torch
    import torchvision.transforms as T
    from PIL import Image

    tf = T.Compose([T.Resize(a.input_size), T.ToTensor(), T.Normalize(mean, std)])

    class TileSet(torch.utils.data.Dataset):
        def __init__(self):
            self.fh = None

        def __len__(self):
            return len(offsets)

        def __getitem__(self, i):
            if self.fh is None:                       # one file handle per worker
                self.fh = open(path, "rb")
            img = read_image(path, int(offsets[i]), int(lengths[i]), self.fh)
            return tf(Image.fromarray(img)), i

    return torch.utils.data.DataLoader(
        TileSet(), batch_size=a.batch_size, num_workers=a.num_workers,
        pin_memory=True, shuffle=False, persistent_workers=False)


def extract_slide(encoder, device, path, offsets, lengths, mean, std, a):
    import torch
    import histoencoder.functional as F
    loader = make_loader(path, offsets, lengths, mean, std, a)
    feats, order = None, []
    t0, done = time.time(), 0
    with torch.inference_mode():
        for images, idx in loader:
            images = images.to(device, non_blocking=True)
            f = F.extract_features(encoder, images, num_blocks=a.num_blocks,
                                   avg_pool=a.avg_pool).float().cpu().numpy()
            if feats is None:
                feats = np.empty((len(offsets), f.shape[1]), np.float32)
            feats[idx.numpy()] = f
            order.append(idx.numpy())
            done += len(idx)
            if time.time() - t0 > 0 and done % (a.batch_size * 40) < a.batch_size:
                print(f"    {done}/{len(offsets)} tiles | {done / (time.time() - t0):.0f} tiles/s",
                      flush=True)
    seen = np.concatenate(order) if order else np.array([], np.int64)
    if len(np.unique(seen)) != len(offsets):
        raise RuntimeError(f"extracted {len(np.unique(seen))} of {len(offsets)} tiles")
    return feats


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="HistoEncoder features for v6 TFRecords")
    p.add_argument("--summaries_dir", help="path_v6/summaries")
    p.add_argument("--out_dir", help="where features are written")
    p.add_argument("--weights_dir", required=True, help="shared TORCH_HOME for model weights")
    p.add_argument("--tfrecord_label", default=None,
                   help="use path_v6/tfrecords/<label>/ instead of the path in each summary "
                        "(e.g. 256px_256um once that set exists)")
    p.add_argument("--patients", nargs="+", default=None)
    p.add_argument("--slides", nargs="+", default=None)
    p.add_argument("--model", default="prostate_small", choices=["prostate_small", "prostate_medium"])
    p.add_argument("--num_blocks", type=int, default=2)
    p.add_argument("--avg_pool", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--input_size", type=int, default=224)
    p.add_argument("--norm_samples", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int,
                   default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", 4)) - 1))
    p.add_argument("--float16", action="store_true", help="store features as float16 (half the size)")
    p.add_argument("--stale_hours", type=float, default=6)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--download_only", action="store_true")
    p.add_argument("--check_only", action="store_true",
                   help="read tiles, coordinates and mean/std, but run no model")
    a = p.parse_args()

    if a.download_only:
        Path(a.weights_dir).mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = a.weights_dir
        import histoencoder.functional as F
        for m in ("prostate_small", "prostate_medium"):
            F.create_encoder(m)
            print(f"Downloaded {m} -> {a.weights_dir}")
        return
    if not a.summaries_dir or not a.out_dir:
        p.error("--summaries_dir and --out_dir are required")

    os.umask(0o002)
    slides = find_slides(a.summaries_dir, a.patients, a.slides)
    print(f"{VERSION} | {len(slides)} slide(s) with OK tiles | model {a.model} "
          f"num_blocks={a.num_blocks} avg_pool={a.avg_pool} input={a.input_size}")
    key = settings_key(a)
    lock_dir = Path(a.out_dir) / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)

    encoder = device = None
    n_done = n_skip = n_fail = 0
    for s in slides:
        patient, slide = s["patient_id"], s["slide_name"]
        label = a.tfrecord_label or s.get("tile_label", "tiles")
        tfr = (Path(s["tfrecord"]).parents[1] / label / f"{slide}.tfrecords"
               if a.tfrecord_label else Path(s["tfrecord"]))
        out = Path(a.out_dir) / label / patient
        npz, meta = out / f"{slide}.npz", out / f"{slide}.json"
        n_expected = s.get("tfrecord_tiles") if not a.tfrecord_label else None

        if not a.overwrite and not a.check_only and n_expected is not None \
                and is_done(meta, key, n_expected):
            n_skip += 1
            continue
        lock = None if a.check_only else claim(lock_dir, f"{label}__{patient}__{slide}", a.stale_hours)
        if lock is None and not a.check_only:
            print(f"  {slide}: being processed by another worker, skipping")
            n_skip += 1
            continue
        try:
            t0 = time.time()
            print(f"\n  {patient} / {slide}  ({tfr})", flush=True)
            if not tfr.exists():
                raise FileNotFoundError(tfr)
            offsets, lengths, lx, ly, names = index_tfrecord(tfr)
            n = len(offsets)
            if n_expected is not None and n != n_expected:
                raise RuntimeError(f"TFRecord has {n} tiles, summary says {n_expected}")
            if names and names != {slide}:
                raise RuntimeError(f"TFRecord slide field {names} does not match {slide}")
            size0 = int(s.get("tile_size_level0_px", 0))
            conv = loc_convention(lx, ly, size0)
            if conv == "center":
                x0, y0 = lx - size0 // 2, ly - size0 // 2
            elif conv == "top-left":
                x0, y0 = lx, ly
            else:
                x0 = y0 = np.full(n, -1, np.int64)
            mean, std, ns = slide_mean_std(tfr, offsets, lengths, a.norm_samples)
            print(f"    {n} tiles | loc = {conv} | mean {np.round(mean, 3).tolist()} "
                  f"std {np.round(std, 3).tolist()} (from {ns} tiles) | index {time.time() - t0:.0f}s")
            if a.check_only:
                print(f"    first tiles: loc {list(zip(lx[:3].tolist(), ly[:3].tolist()))} "
                      f"-> top-left {list(zip(x0[:3].tolist(), y0[:3].tolist()))}")
                continue

            if encoder is None:
                encoder, device = build_encoder(a)
                print(f"  Encoder {a.model} on {device}")
            feats = extract_slide(encoder, device, tfr, offsets, lengths, mean, std, a)
            if a.float16:
                feats = feats.astype(np.float16)

            out.mkdir(parents=True, exist_ok=True)
            tmp = out / f".{slide}.tmp.npz"
            np.savez(tmp, features=feats, record_index=np.arange(n), loc_x=lx, loc_y=ly,
                     x0=x0, y0=y0)
            os.replace(tmp, npz)
            m = {**key, "status": "OK", "patient_id": patient, "slide_name": slide,
                 "tile_label": label, "tfrecord": str(tfr), "n_tiles": n,
                 "feature_dim": int(feats.shape[1]), "dtype": str(feats.dtype),
                 "mean": mean, "std": std, "loc_convention": conv,
                 "tile_size_level0_px": size0, "mpp": s.get("mpp"),
                 "tile_um": s.get("tile_um"), "tiling_version": s.get("version"),
                 "seconds": round(time.time() - t0, 1),
                 "worker": f"{os.environ.get('USER', '?')}@{socket.gethostname()}"}
            meta.write_text(json.dumps(m, indent=2))
            n_done += 1
            print(f"    saved {feats.shape} -> {npz} ({time.time() - t0:.0f}s)", flush=True)
        except Exception as e:
            n_fail += 1
            print(f"    ERROR: {e}", flush=True)
        finally:
            if lock is not None:
                import shutil
                shutil.rmtree(lock, ignore_errors=True)

    print(f"\nDone: {n_done} extracted, {n_skip} skipped, {n_fail} failed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
