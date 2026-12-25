#!/usr/bin/env python
"""
process_slides_v7.py  -  shared pathology preprocessing (HM-MRI capstone)

Reads Olympus .vsi whole-slide images directly with Bio-Formats (no TIFF
conversion) and produces, per slide:

  coords/<patient>/<slide>.json          tile LOCATIONS + QC values (small)
  tfrecords/<px>px_<um>um/<slide>.tfrecords   Slideflow-ready tiles (JPEG)
                                         (default 256px_256um = 1 um/px, matched to HistoEncoder)
  tfrecords/<px>px_<um>um/<slide>.index.npz   Slideflow index
  debug/<patient>/<slide>/overlay.jpg    low-res QC picture
  summaries/<patient>/<slide>.json       counts + settings (written last = done)

No individual tile image files are written.

Per slide:
  1. Read a STORED low-resolution pyramid level (~32x smaller, seconds).
  2. Low-res masks: tissue (grey glass = background via colour saturation),
     pen strokes (specks removed, dotted outlines joined + filled),
     surgical MARGIN ink (black/brown dye along the tissue edge).
  3. Tile grid defined in microns (--tile_um) so tiles have the same physical
     size on every slide; read at the finest pyramid level needed, resized to
     --tile_px. Background tiles are skipped without being read.
  4. Per tile QC -> status:
        ok | low_tissue | too_much_ink (dark ink/debris) | too_much_pen
           | margin_ink
     Only "ok" tiles go into the tfrecord. Small leftover ink is inpainted;
     background is kept as-is (white/light grey) - never blacked out.

Modes:
  --mode both       (default) QC + coords JSON + tfrecords in one read
  --mode coords     QC + coords JSON only (fast check of settings)
  --mode tfrecords  build tfrecords from an existing coords JSON

Example:
  python process_slides_v7.py \
      --slide_dir  .../Histopathology_data/<case_id> \
      --output_dir <LAB_DIR>/<you>/path_v7 \
      --patient_id <case_id> --slides <accession>_C9-1_01 --mpp 0.345
"""

import argparse
import json
import math
import os
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    sys.exit("ERROR: opencv not installed (conda install -c conda-forge opencv)")
try:
    from scipy import ndimage
except ImportError:
    sys.exit("ERROR: scipy not installed (conda install -c conda-forge scipy)")

VERSION = "7.0"

# ── Fixed detection settings (part of the shared version — don't edit per person) ──
BLUE_HUE = (0.50, 0.75)      # HSV on 0-1 scale
BLUE_SAT_MIN = 0.30
GREEN_HUE = (0.25, 0.42)
GREEN_SAT_MIN = 0.25
BLACK_VAL_MAX = 0.35         # dark + unsaturated = black ink / debris
BLACK_SAT_MAX = 0.35
VERY_DARK_VAL = 0.20         # anything this dark = ink, whatever the colour
BROWN_HUE = (0.03, 0.14)     # brown/orange margin dye (eosin pink is ~0.9-1.0)
BROWN_SAT_MIN = 0.35
BROWN_VAL_MAX = 0.70
DARK_PADDING_MAX = 15        # low-res pixels darker than this = scanner padding

STATUS = ["ok", "low_tissue", "too_much_ink", "too_much_pen", "margin_ink"]


# ═════════════════════════════════════════════════════════════════════════════
# Image helpers (pure numpy/OpenCV, no Java)
# ═════════════════════════════════════════════════════════════════════════════
def to_uint8_rgb(img):
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] > 3:
        img = img[:, :, :3]
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif np.issubdtype(img.dtype, np.floating):
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.max() <= 1.0 \
            else np.clip(img, 0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def hsv01(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)          # H 0-179, S/V 0-255
    return (hsv[..., 0].astype(np.float32) / 180.0,
            hsv[..., 1].astype(np.float32) / 255.0,
            hsv[..., 2].astype(np.float32) / 255.0)


def ink_masks(rgb):
    """Return (pen, dark, brown).
    pen   = blue/green marker (same colour range as hematoxylin -> only trusted near strokes)
    dark  = black ink / debris
    brown = brown/orange dye (surgical margin ink)"""
    h, s, v = hsv01(rgb)
    pen = (((h >= BLUE_HUE[0]) & (h <= BLUE_HUE[1]) & (s >= BLUE_SAT_MIN)) |
           ((h >= GREEN_HUE[0]) & (h <= GREEN_HUE[1]) & (s >= GREEN_SAT_MIN)))
    dark = ((v <= BLACK_VAL_MAX) & (s <= BLACK_SAT_MAX)) | (v <= VERY_DARK_VAL)
    brown = (h >= BROWN_HUE[0]) & (h <= BROWN_HUE[1]) & (s >= BROWN_SAT_MIN) & (v <= BROWN_VAL_MAX)
    return pen & ~dark, dark, brown & ~dark


def background_mask(rgb, thr):
    return (rgb[..., 0] > thr) & (rgb[..., 1] > thr) & (rgb[..., 2] > thr)


def ellipse(r):
    r = max(int(r), 0)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def remove_small(mask, min_area):
    mask = mask.astype(bool)
    if min_area <= 1 or not mask.any():
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def otsu01(values):
    if values.size < 100:
        return 0.0
    v8 = np.clip(values * 255, 0, 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t) / 255.0


def link_dots(strokes, link_dist, thickness=3, max_dots=5000):
    """Join nearby ink blobs so dotted pen outlines become closed curves."""
    n, _, _, cents = cv2.connectedComponentsWithStats(strokes.astype(np.uint8), connectivity=8)
    pts = cents[1:]
    info = {"ink_dots": int(len(pts)), "ink_links": 0}
    if len(pts) < 2 or link_dist <= 0 or len(pts) > max_dots:
        return strokes.copy(), info
    from scipy.spatial import cKDTree
    pairs = cKDTree(pts).query_pairs(link_dist)
    canvas = strokes.astype(np.uint8).copy()
    for i, j in pairs:
        cv2.line(canvas, (int(round(pts[i][0])), int(round(pts[i][1]))),
                 (int(round(pts[j][0])), int(round(pts[j][1]))), 1, thickness=thickness)
    info["ink_links"] = len(pairs)
    return canvas.astype(bool), info


def glass_mask(rgb, args, s_thr):
    """Background glass = near-white, or bright + unsaturated. Dark pixels are never glass."""
    bg = background_mask(rgb, args.background_threshold)
    if s_thr > 0:
        _, s, v = hsv01(rgb)
        bg |= (s < s_thr) & (v >= args.glass_min_value)
    return bg


def lowres_masks(lr, args, lr_downsample, lr_mpp):
    """Low-res masks. Pixel-size settings are defined for a 32x image and rescaled."""
    k = 32.0 / lr_downsample
    min_ink_area = max(1, int(args.min_ink_area * k * k))
    min_tissue_area = max(1, int(args.min_tissue_area * k * k))
    close_r = int(round(args.ink_close_radius * k))
    link = args.ink_link_dist / lr_downsample

    padding = lr.max(axis=2) < DARK_PADDING_MAX
    pen, dark, brown = ink_masks(lr)
    pen &= ~padding; dark &= ~padding; brown &= ~padding
    ink = pen | dark

    s_thr = 0.0
    if args.tissue_method == "saturation":
        _, s, _ = hsv01(lr)
        s_thr = otsu01(s[~padding & ~ink & ~brown])
        s_thr = min(max(s_thr, args.sat_min), args.sat_max)
    bg = glass_mask(lr, args, s_thr)

    tissue = ~bg & ~padding & ~ink & ~brown
    tissue = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, ellipse(1)).astype(bool)
    tissue = remove_small(tissue, min_tissue_area)

    # tissue section outline (incl. ink sitting on it) -> edge band for margin ink
    section = cv2.morphologyEx((tissue | ink | brown).astype(np.uint8), cv2.MORPH_CLOSE, ellipse(3))
    section = remove_small(ndimage.binary_fill_holes(section), min_tissue_area)
    band = max(1, int(round(args.margin_band_um / lr_mpp)))
    inner = cv2.erode(section.astype(np.uint8), ellipse(band)).astype(bool)
    edge_zone = section & ~inner
    margin = remove_small((dark | brown) & ~bg & edge_zone, max(2, int(4 * k * k)))
    margin_dil = cv2.dilate(margin.astype(np.uint8), ellipse(2)).astype(bool) if margin.any() else margin

    # pen strokes = marker ink that is NOT margin dye
    strokes = remove_small(ink & ~margin_dil, min_ink_area)
    linked, info = link_dots(strokes, link)
    if close_r > 0 and linked.any():
        linked = cv2.morphologyEx(linked.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(close_r)).astype(bool)
    regions = ndimage.binary_fill_holes(linked)

    edge_dist_um = cv2.distanceTransform(section.astype(np.uint8), cv2.DIST_L2, 5) * lr_mpp
    info.update({"sat_threshold": round(s_thr, 3),
                 "margin_band_px_lowres": band})
    return {"tissue": tissue, "strokes": strokes, "regions": regions,
            "margin": margin_dil, "section": section, "edge_dist_um": edge_dist_um,
            "s_thr": s_thr, "info": info}


def grid_fraction(mask_lr, nx, ny, sx, sy, ts):
    """Fraction of each tile footprint covered by mask_lr (ny x nx float)."""
    w = max(1, min(mask_lr.shape[1], int(round(nx * ts * sx))))
    h = max(1, min(mask_lr.shape[0], int(round(ny * ts * sy))))
    crop = mask_lr[:h, :w].astype(np.float32)
    return cv2.resize(crop, (nx, ny), interpolation=cv2.INTER_AREA)


def select_tiles(m, nx, ny, sx, sy, ts, args):
    g = {
        "tissue_lr": grid_fraction(m["tissue"], nx, ny, sx, sy, ts),
        "in_ink_region": grid_fraction(m["regions"], nx, ny, sx, sy, ts) > 0,
        "margin": grid_fraction(m["margin"], nx, ny, sx, sy, ts) > 0,
        "edge_dist_um": grid_fraction(m["edge_dist_um"], nx, ny, sx, sy, ts),
    }
    sd = cv2.dilate(m["strokes"].astype(np.uint8), ellipse(3)) if m["strokes"].any() \
        else m["strokes"].astype(np.uint8)
    m["stroke_zone"] = sd.astype(bool)
    g["near_stroke"] = grid_fraction(sd, nx, ny, sx, sy, ts) > 0

    has_tissue = g["tissue_lr"] >= args.lowres_min_tissue
    note = ""
    if args.region == "full":
        cand = np.ones((ny, nx), dtype=bool)
    elif args.region == "ink":
        if g["in_ink_region"].any():
            b = max(0, args.buffer_tiles)
            near = cv2.dilate(g["in_ink_region"].astype(np.uint8),
                              np.ones((2 * b + 1, 2 * b + 1), np.uint8)) > 0
            cand = has_tissue & near
        else:
            cand = has_tissue
            note = "no ink regions found - fell back to --region tissue"
    else:
        cand = has_tissue
    g["candidate"] = cand
    return g, note


def zone_for_tile(mask_lr, ix, iy, ts, sx, sy, out_px):
    """Upsample a low-res mask to one tile (out_px x out_px). None if empty."""
    x0, x1 = ix * ts * sx, (ix + 1) * ts * sx
    y0, y1 = iy * ts * sy, (iy + 1) * ts * sy
    a, b = int(math.floor(x0)), int(math.ceil(x1))
    c, d = int(math.floor(y0)), int(math.ceil(y1))
    crop = mask_lr[c:d, a:b]
    if crop.size == 0 or not crop.any():
        return None
    up = cv2.resize(crop.astype(np.uint8), ((b - a) * 64, (d - c) * 64), interpolation=cv2.INTER_NEAREST)
    ox, oy = int(round((x0 - a) * 64)), int(round((y0 - c) * 64))
    w, h = max(1, int(round((x1 - x0) * 64))), max(1, int(round((y1 - y0) * 64)))
    up = up[oy:oy + h, ox:ox + w]
    return cv2.resize(up, (out_px, out_px), interpolation=cv2.INTER_NEAREST).astype(bool)


def tile_qc(tile, pen_zone, near_margin, args, s_thr):
    """QC one (already resized) tile. Returns (status, info, ink_mask, bg)."""
    bg = glass_mask(tile, args, s_thr)
    pen_c, dark, brown = ink_masks(tile)
    dark &= ~bg
    pen = pen_c & ~bg & pen_zone if pen_zone is not None else np.zeros(bg.shape, bool)
    margin = (dark | (brown & ~bg)) if near_margin else np.zeros(bg.shape, bool)
    ink = dark | pen | margin

    tissue_frac = 1.0 - float((bg | ink).mean())
    info = {"tissue": round(tissue_frac, 3), "dark": round(float(dark.mean()), 4),
            "pen": round(float(pen.mean()), 4), "margin": round(float(margin.mean()), 4)}
    if near_margin and info["margin"] > args.max_margin:
        status = "margin_ink"
    elif info["pen"] > args.max_pen:
        status = "too_much_pen"
    elif info["dark"] > args.max_ink:
        status = "too_much_ink"
    elif tissue_frac < args.min_tissue:
        status = "low_tissue"
    else:
        status = "ok"
    return status, info, ink, bg


def clean_tile(tile, ink, bg, args):
    """Inpaint small leftover ink; keep background as-is (or force white)."""
    out = tile
    if args.inpaint_radius > 0 and ink.mean() > 0.001:
        m = cv2.dilate(ink.astype(np.uint8) * 255, ellipse(args.ink_dilation))
        m[bg] = 0
        out = cv2.inpaint(np.ascontiguousarray(tile), m, args.inpaint_radius, cv2.INPAINT_TELEA)
    if args.background == "white":
        out = out.copy() if out is tile else out
        out[bg] = 255
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Slideflow-compatible TFRecord writer (no TensorFlow / protobuf needed)
#   record fields: slide (bytes), image_raw (JPEG bytes), loc_x, loc_y (int64,
#   tile CENTRE in full-resolution pixels) - same as Slideflow 3.x.
# ═════════════════════════════════════════════════════════════════════════════
def _crc32c_fn():
    try:
        import crc32c
        return getattr(crc32c, "crc32c", None) or crc32c.crc32
    except ImportError:
        pass
    try:
        import google_crc32c
        return lambda b: google_crc32c.value(bytes(b))
    except ImportError:
        pass
    print("WARNING: 'crc32c' not installed - using slow pure-Python CRC (pip install crc32c)")
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if c & 1 else c >> 1
        table.append(c)

    def slow(b):
        c = 0xFFFFFFFF
        for x in bytes(b):
            c = table[(c ^ x) & 0xFF] ^ (c >> 8)
        return c ^ 0xFFFFFFFF
    return slow


_CRC = None


def _masked_crc(data):
    global _CRC
    if _CRC is None:
        _CRC = _crc32c_fn()
    crc = _CRC(data) & 0xFFFFFFFF
    return struct.pack("<I", (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF)


def _varint(n):
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _ld(field, payload):               # length-delimited protobuf field
    return _varint((field << 3) | 2) + _varint(len(payload)) + payload


def serialize_example(slide_name, image_bytes, loc_x, loc_y):
    """tf.train.Example{features{feature: slide, image_raw, loc_x, loc_y}}."""
    def bytes_feat(b):
        return _ld(1, _ld(1, b))                         # Feature.bytes_list.value
    def int_feat(v):
        return _ld(3, _ld(1, _varint(int(v))))           # Feature.int64_list.value (packed)
    feats = [("slide", bytes_feat(slide_name.encode())), ("image_raw", bytes_feat(image_bytes)),
             ("loc_x", int_feat(loc_x)), ("loc_y", int_feat(loc_y))]
    features = b"".join(_ld(1, _ld(1, k.encode()) + _ld(2, v)) for k, v in feats)
    return _ld(1, features)


class TFRecordWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.tmp = self.path.with_suffix(".tfrecords.tmp")
        self.f = open(self.tmp, "wb")
        self.index, self.locs = [], []

    def write(self, slide_name, image_bytes, loc_x, loc_y):
        rec = serialize_example(slide_name, image_bytes, loc_x, loc_y)
        start = self.f.tell()
        length = struct.pack("<Q", len(rec))
        self.f.write(length); self.f.write(_masked_crc(length))
        self.f.write(rec); self.f.write(_masked_crc(rec))
        self.index.append([start, self.f.tell() - start])
        self.locs.append([int(loc_x), int(loc_y)])

    def close(self):
        self.f.close()
        os.replace(self.tmp, self.path)
        idx = str(self.path)[:-len(".tfrecords")] + ".index"
        np.savez(idx, arr_0=np.array(self.index, dtype=np.int64).reshape(-1, 2),
                 locations=np.array(self.locs, dtype=np.int64).reshape(-1, 2))
        return len(self.index)

    def abort(self):
        try:
            self.f.close(); os.remove(self.tmp)
        except Exception:
            pass


# ═════════════════════════════════════════════════════════════════════════════
# Bio-Formats slide reader
# ═════════════════════════════════════════════════════════════════════════════
class BioformatsSlide:
    def __init__(self, path):
        import bioformats
        self.path = str(path)
        self.r = bioformats.ImageReader(self.path)
        self.levels = self._find_levels()

    def _find_levels(self):
        rdr = self.r.rdr
        rdr.setSeries(0)
        w0, h0 = rdr.getSizeX(), rdr.getSizeY()
        levels = {0: (0, w0, h0)}
        for i in range(1, rdr.getSeriesCount()):
            rdr.setSeries(i)
            w, h = rdr.getSizeX(), rdr.getSizeY()
            if w <= 0 or h <= 0:
                continue
            ratio = w0 / w
            k = int(round(math.log2(ratio))) if ratio > 1 else 0
            if k < 1 or k in levels:
                continue
            if abs(ratio - 2 ** k) / 2 ** k > 0.01 or abs(h0 / h - 2 ** k) / 2 ** k > 0.02:
                continue                      # label / macro image
            levels[k] = (i, w, h)
        rdr.setSeries(0)
        return dict(sorted(levels.items()))

    def size(self, level):
        _, w, h = self.levels[level]
        return w, h

    def read(self, level, x, y, w, h):
        img = self.r.read(series=self.levels[level][0], rescale=False,
                          XYWH=(int(x), int(y), int(w), int(h)))
        return to_uint8_rgb(img)

    def mpp(self):
        """Microns per pixel of the full-resolution image from metadata (or None)."""
        try:
            import bioformats
            md = bioformats.OMEXML(bioformats.get_omexml_metadata(self.path))
            v = md.image(0).Pixels.PhysicalSizeX
            return float(v) if v and float(v) > 0 else None
        except Exception:
            return None

    def close(self):
        try:
            self.r.close()
        except Exception:
            pass


# ═════════════════════════════════════════════════════════════════════════════
# One slide
# ═════════════════════════════════════════════════════════════════════════════
COLUMNS = ["ix", "iy", "x0", "y0", "cx", "cy", "status", "tissue", "dark", "pen", "margin",
           "in_ink_region", "near_stroke", "near_margin", "edge_dist_um"]


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def tile_label(args):
    return f"{args.tile_px}px_{args.tile_um}um"


def out_paths(output_dir, patient, slide, args):
    root = Path(output_dir)
    return {
        "coords": root / "coords" / patient / f"{slide}.json",
        "summary": root / "summaries" / patient / f"{slide}.json",
        "debug": root / "debug" / patient / slide,
        "tfrecord": root / "tfrecords" / tile_label(args) / f"{slide}.tfrecords",
    }


def save_debug(debug_dir, lr, m, cand, ts, sx, sy):
    debug_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(lr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(debug_dir / "lowres.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(debug_dir / "tissue_mask.png"), m["tissue"].astype(np.uint8) * 255)
    ov = bgr.copy()
    ny, nx = cand.shape
    cw, ch = max(1, int(round(nx * ts * sx))), max(1, int(round(ny * ts * sy)))
    up = cv2.resize(cand.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST).astype(bool)
    full = np.zeros(ov.shape[:2], bool)
    hh, ww = min(ch, full.shape[0]), min(cw, full.shape[1])
    full[:hh, :ww] = up[:hh, :ww]
    ov[full] = (0.6 * ov[full] + 0.4 * np.array([0, 200, 0])).astype(np.uint8)     # green = tiles read
    ov[m["strokes"]] = (0, 0, 255)                                                # red = pen strokes
    ov[m["margin"]] = (255, 0, 255)                                               # magenta = margin ink
    edges = cv2.morphologyEx(m["regions"].astype(np.uint8), cv2.MORPH_GRADIENT, ellipse(1)) > 0
    ov[edges] = (0, 255, 255)                                                     # yellow = ink region
    cv2.imwrite(str(debug_dir / "overlay.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])


def process_slide(slide, slide_name, patient_id, args):
    t_start = time.time()
    P = out_paths(args.output_dir, patient_id, slide_name, args)
    for p in (P["coords"], P["summary"], P["tfrecord"]):
        p.parent.mkdir(parents=True, exist_ok=True)

    # ── microns per pixel -> read level + tile extent ──
    mpp0 = args.mpp or slide.mpp()
    if not mpp0:
        raise RuntimeError("pixel size not in slide metadata - set MPP in config.sh (e.g. --mpp 0.345)")
    mpp_target = args.tile_um / args.tile_px
    if args.read_level is not None:
        level = args.read_level
    else:
        ok_levels = [k for k in slide.levels if mpp0 * 2 ** k <= mpp_target * 1.001]
        level = max(ok_levels) if ok_levels else 0
    if level not in slide.levels:
        raise RuntimeError(f"read level {level} not available (have {list(slide.levels)})")
    mpp_level = mpp0 * 2 ** level
    ts = int(round(args.tile_um / mpp_level))          # tile size in read-level pixels
    wt, ht = slide.size(level)
    nx, ny = wt // ts, ht // ts
    down = 2 ** level
    print(f"  Levels: " + ", ".join(f"L{k}={w}x{h}" for k, (_, w, h) in slide.levels.items()))
    print(f"  Pixel size {mpp0:.4f} um ({'config' if args.mpp else 'metadata'}) | tile {args.tile_um} um "
          f"= {ts}px at L{level} -> resized to {args.tile_px}px | grid {nx}x{ny}")

    # ── low-res masks ──
    want = math.log2(max(args.lowres_downsample, 1))
    lr_level = min([k for k in slide.levels if k >= level], key=lambda k: (abs(k - want), -k))
    lw, lh = slide.size(lr_level)
    lr = slide.read(lr_level, 0, 0, lw, lh)
    m = lowres_masks(lr, args, 2 ** lr_level, mpp0 * 2 ** lr_level)
    sx, sy = lw / wt, lh / ht
    g, note = select_tiles(m, nx, ny, sx, sy, ts, args)
    s_thr = m["s_thr"]
    print(f"  Low-res L{lr_level}: tissue {m['tissue'].mean():.1%} (sat cutoff {s_thr:.3f}) | "
          f"pen {m['strokes'].mean():.2%} | margin ink {m['margin'].mean():.2%} | "
          f"ink regions {m['regions'].mean():.1%}")
    if note:
        print(f"  NOTE: {note}")

    # ── which tiles to read ──
    if args.mode == "tfrecords":
        prev = json.loads(P["coords"].read_text())
        if prev.get("tile_label") != tile_label(args) or prev.get("read_level") != level:
            raise RuntimeError("coords JSON was made with different tile settings - rerun --mode both")
        col = {c: i for i, c in enumerate(prev["columns"])}
        cand = np.zeros((ny, nx), bool)
        for r in prev["tiles"]:
            if r[col["status"]] == "ok":
                cand[r[col["iy"]], r[col["ix"]]] = True
    else:
        cand = g["candidate"]
    n_cand = int(cand.sum())
    print(f"  Mode '{args.mode}', region '{args.region}': {n_cand} tiles to read")
    if not args.no_debug:
        save_debug(P["debug"], lr, m, cand, ts, sx, sy)

    writer = TFRecordWriter(P["tfrecord"]) if args.mode in ("both", "tfrecords") else None
    counts = {s: 0 for s in STATUS}
    counts["read_error"] = 0
    rows = []
    done = 0
    t2 = t_last = time.time()

    def handle(tile, iy, ix):
        nonlocal done
        done += 1
        iy, ix = int(iy), int(ix)
        if ts != args.tile_px:
            tile = cv2.resize(tile, (args.tile_px, args.tile_px), interpolation=cv2.INTER_AREA)
        near_s = bool(g["near_stroke"][iy, ix])
        near_m = bool(g["margin"][iy, ix])
        zone = zone_for_tile(m["stroke_zone"], ix, iy, ts, sx, sy, args.tile_px) if near_s else None
        status, info, ink, bg = tile_qc(tile, zone, near_m, args, s_thr)
        counts[status] += 1
        x0, y0 = ix * ts * down, iy * ts * down
        half = ts * down // 2
        rows.append([ix, iy, x0, y0, x0 + half, y0 + half, status, info["tissue"], info["dark"], info["pen"], info["margin"],
                     int(g["in_ink_region"][iy, ix]), int(near_s), int(near_m),
                     int(round(float(g["edge_dist_um"][iy, ix])))])
        if writer is not None and status == "ok":
            img = clean_tile(tile, ink, bg, args)
            okk, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                                    [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
            writer.write(slide_name, jpg.tobytes(), x0 + half, y0 + half)

    B = max(1, args.block_tiles)
    try:
        for by in range(0, ny, B):
            for bx in range(0, nx, B):
                sub = cand[by:by + B, bx:bx + B]
                n = int(sub.sum())
                if n == 0:
                    continue
                idx = np.argwhere(sub)
                if n >= 0.25 * sub.size:
                    try:
                        block = slide.read(level, bx * ts, by * ts, sub.shape[1] * ts, sub.shape[0] * ts)
                    except Exception as e:
                        print(f"  WARNING: block read failed at ({bx},{by}): {e}")
                        counts["read_error"] += n; done += n
                        continue
                    for j, i in idx:
                        handle(block[j * ts:(j + 1) * ts, i * ts:(i + 1) * ts], by + j, bx + i)
                else:
                    for j, i in idx:
                        iy, ix = by + j, bx + i
                        try:
                            tile = slide.read(level, ix * ts, iy * ts, ts, ts)
                        except Exception:
                            counts["read_error"] += 1; done += 1
                            continue
                        handle(tile, iy, ix)
                now = time.time()
                if now - t_last >= args.progress_every:
                    t_last = now
                    rate = done / max(now - t2, 1e-6) * 60
                    print(f"  Progress: {done}/{n_cand} ({100 * done // max(n_cand, 1)}%) ok={counts['ok']} "
                          f"| {rate:.0f} tiles/min | ETA {fmt_time((n_cand - done) / max(rate, 1e-6) * 60)}",
                          flush=True)
        n_written = writer.close() if writer is not None else None
    except BaseException:
        if writer is not None:
            writer.abort()
        raise

    settings = {k: v for k, v in vars(args).items()
                if k not in ("slide_dir", "output_dir", "patient_id", "slides", "slide_list", "overwrite")}
    meta = {"version": VERSION, "patient_id": patient_id, "slide_name": slide_name,
            "slide_path": slide.path, "mpp": mpp0, "read_level": level, "downsample": down,
            "tile_px": args.tile_px, "tile_um": args.tile_um, "tile_label": tile_label(args),
            "tile_size_level0_px": ts * down,
            "coords_are": "full-resolution pixels; x0,y0 = tile top-left; cx,cy = tile centre",
            "tfrecord_loc_are": "tile centre (= cx,cy), Slideflow convention",
            "settings": settings}

    if args.mode in ("both", "coords"):
        coords = dict(meta, columns=COLUMNS, status_counts=counts, tiles=rows)
        tmp = P["coords"].with_suffix(".json.tmp")
        tmp.write_text(json.dumps(coords, separators=(",", ":")))
        os.replace(tmp, P["coords"])

    prev_sum = {}
    if P["summary"].exists():
        try:
            prev_sum = json.loads(P["summary"].read_text())
        except Exception:
            prev_sum = {}
    summary = dict(prev_sum, **meta)
    summary.update({"status": "OK", "mode": args.mode, "tiles_read": n_cand, "counts": counts,
                    "low_res": m["info"], "note": note, "seconds": round(time.time() - t_start, 1)})
    if args.mode in ("both", "coords"):
        summary["coords_ok"] = True
        summary["tiles_ok"] = counts["ok"]
    if n_written is not None:
        summary["tfrecords_ok"] = True
        summary["tfrecord_tiles"] = n_written
        summary["tfrecord"] = str(P["tfrecord"])
    P["summary"].write_text(json.dumps(summary, indent=2))

    print(f"  ok {counts['ok']} | low tissue {counts['low_tissue']} | dark ink {counts['too_much_ink']} | "
          f"pen {counts['too_much_pen']} | margin ink {counts['margin_ink']} | read errors {counts['read_error']}"
          + (f" | tfrecord {n_written} tiles" if n_written is not None else "") + f" | {fmt_time(time.time() - t_start)}")
    return summary


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════
def clean_name(s):
    s = s.replace("﻿", "").replace("\r", "").strip()
    return s[:-4] if s.lower().endswith(".vsi") else s


def norm(s):
    return clean_name(s).replace(" ", "_")


def silence_bioformats_logging():
    import javabridge
    try:
        root = javabridge.static_call("org/slf4j/LoggerFactory", "getLogger",
                                      "(Ljava/lang/String;)Lorg/slf4j/Logger;", "ROOT")
        lvl = javabridge.get_static_field("ch/qos/logback/classic/Level", "WARN",
                                          "Lch/qos/logback/classic/Level;")
        javabridge.call(root, "setLevel", "(Lch/qos/logback/classic/Level;)V", lvl)
    except Exception as e:
        print(f"(could not silence Bio-Formats logging: {e})")


def build_parser():
    p = argparse.ArgumentParser(description="VSI -> tile coords JSON + Slideflow tfrecords (v7).",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--slide_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--patient_id", required=True)
    p.add_argument("--slides", nargs="+", default=None)
    p.add_argument("--slide_list", default=None, help="text file of allowed slide names (QC list)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--mode", choices=["both", "coords", "tfrecords"], default="both")

    g = p.add_argument_group("tile size (must match the feature extractor)")
    g.add_argument("--tile_px", type=int, default=256, help="output tile size in pixels")
    g.add_argument("--tile_um", type=int, default=256,
                   help="tile width in microns (256um/256px = 1 um/px; HistoEncoder resizes to 224 -> ~1.14 um/px)")
    g.add_argument("--mpp", type=float, default=None, help="full-res microns/pixel if not in metadata")
    g.add_argument("--read_level", type=int, default=None, help="force pyramid level (default: auto)")

    g = p.add_argument_group("tile selection / QC")
    g.add_argument("--region", choices=["tissue", "ink", "full"], default="tissue")
    g.add_argument("--buffer_tiles", type=int, default=2)
    g.add_argument("--min_tissue", type=float, default=0.25)
    g.add_argument("--max_ink", type=float, default=0.10, help="max dark ink/debris fraction")
    g.add_argument("--max_pen", type=float, default=0.10, help="max blue/green pen fraction")
    g.add_argument("--max_margin", type=float, default=0.02, help="max margin dye fraction in edge tiles")
    g.add_argument("--margin_band_um", type=float, default=1000, help="width of tissue-edge band checked for margin ink")
    g.add_argument("--background_threshold", type=int, default=220)
    g.add_argument("--tissue_method", choices=["saturation", "white"], default="saturation")
    g.add_argument("--glass_min_value", type=float, default=0.60)
    g.add_argument("--sat_min", type=float, default=0.03)
    g.add_argument("--sat_max", type=float, default=0.08, help="lower = keeps more pale stroma")

    g = p.add_argument_group("tile cleaning")
    g.add_argument("--background", choices=["keep", "white"], default="keep",
                   help="keep = original light background; white = force glass pixels to 255")
    g.add_argument("--inpaint_radius", type=int, default=5, help="0 = no inpainting")
    g.add_argument("--ink_dilation", type=int, default=2)
    g.add_argument("--jpeg_quality", type=int, default=90)

    g = p.add_argument_group("low-res detection")
    g.add_argument("--lowres_downsample", type=int, default=32)
    g.add_argument("--lowres_min_tissue", type=float, default=0.02)
    g.add_argument("--min_ink_area", type=int, default=200)
    g.add_argument("--ink_close_radius", type=int, default=5)
    g.add_argument("--ink_link_dist", type=int, default=6400)
    g.add_argument("--min_tissue_area", type=int, default=50)

    g = p.add_argument_group("performance")
    g.add_argument("--block_tiles", type=int, default=8)
    g.add_argument("--java_heap", default="4G")
    g.add_argument("--progress_every", type=int, default=60)
    g.add_argument("--no_debug", action="store_true")
    return p


def already_done(args, patient, slide):
    s = out_paths(args.output_dir, patient, slide, args)["summary"]
    if args.overwrite or not s.exists():
        return False
    try:
        d = json.loads(s.read_text())
    except Exception:
        return False
    if d.get("version") != VERSION or d.get("tile_label") != tile_label(args):
        return False
    need = {"both": ("coords_ok", "tfrecords_ok"), "coords": ("coords_ok",), "tfrecords": ("tfrecords_ok",)}
    return all(d.get(k) for k in need[args.mode])


def main(argv=None):
    args = build_parser().parse_args(argv)
    slide_dir = Path(args.slide_dir)
    if not slide_dir.is_dir():
        sys.exit(f"ERROR: slide directory not found: {slide_dir!r}")
    vsi = sorted(f for f in slide_dir.glob("*.vsi") if "_Overview" not in f.name)
    if args.slide_list:
        allowed = {norm(l) for l in Path(args.slide_list).read_text(errors="ignore").splitlines()
                   if clean_name(l) and not l.lstrip().startswith("#")}
        vsi = [f for f in vsi if norm(f.stem) in allowed]
    if args.slides:
        wanted = {norm(s) for s in args.slides}
        vsi = [f for f in vsi if norm(f.stem) in wanted]
    if not vsi:
        sys.exit(f"ERROR: no matching .vsi files in {slide_dir}")

    print(f"process_slides v{VERSION} | patient {args.patient_id} | {len(vsi)} slide(s) | mode={args.mode} "
          f"| {tile_label(args)} | region={args.region}")
    import javabridge
    import bioformats
    javabridge.start_vm(class_path=bioformats.JARS, max_heap_size=args.java_heap, run_headless=True)
    silence_bioformats_logging()

    results = []
    try:
        for f in vsi:
            name = norm(f.stem)
            if already_done(args, args.patient_id, name):
                print(f"\n  {name}: already done (use --overwrite to redo)")
                results.append({"slide_name": name, "status": "SKIPPED"})
                continue
            print(f"\n  Processing: {name}")
            slide = None
            try:
                slide = BioformatsSlide(f)
                results.append(process_slide(slide, name, args.patient_id, args))
            except Exception as e:
                print(f"  ERROR on {name}: {e}")
                traceback.print_exc()
                results.append({"slide_name": name, "status": f"ERROR: {e}"})
            finally:
                if slide is not None:
                    slide.close()
    finally:
        javabridge.kill_vm()

    failed = [r for r in results if r["status"].startswith("ERROR")]
    print("\n" + "=" * 60)
    print(f"DONE patient {args.patient_id}: {len(results) - len(failed)} ok, {len(failed)} failed")
    for r in failed:
        print(f"  FAILED {r['slide_name']}: {r['status']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
