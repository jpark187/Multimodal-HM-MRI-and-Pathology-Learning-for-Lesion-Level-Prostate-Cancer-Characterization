# Pathology preprocessing kit — v7

Same pipeline as v6 (read `.vsi` in place → coords JSON + Slideflow tfrecords, no tile
images), with tiles sized for **HistoEncoder** and a HistoEncoder feature step.

```
.vsi ──Stage 2: process_slides_v7.py──> coords JSON + tfrecords (256px_256um)    CPU, 1 job/slide
     ──Stage 3: extract_features_v7.py─> HistoEncoder features, one .pt per slide GPU
```

## What changed vs v6

| | v6 | v7 | Why |
|---|---|---|---|
| Tile area | 128 µm | **256 µm** | HistoEncoder resizes every tile to 224 px. 256 µm → ~1.14 µm/px at the model, inside the range it saw in pre-training (640-px tiles at 20x/10x/5x); 128 µm → ~0.57 µm/px, finer than its training crops. Larger tiles also show gland arrangement (Gleason patterns) |
| Stored size | 256 px | 256 px (1 µm/px) | model only uses 224 px; 256 leaves a margin |
| Read level | full res (L0) | L1 (half res) | ~3x fewer pixels read |
| Tiles / storage / time | — | **~4x fewer tiles, ~3x less storage, ~3x faster** | measured on a test slide |
| Coords JSON | x0,y0 (top-left) | adds **cx, cy** (centre) | tfrecord `loc_x/loc_y` are centres (Slideflow convention); both now explicit |
| Features | Slideflow / CTransPath | **HistoEncoder** (`prostate_small`) | the encoder in our proposal |

Already in v6 and unchanged: every tile read is in the coords JSON with `tissue`,
`dark`, `pen`, `margin`, `edge_dist_um` and `status`, so filters can be tightened
later without re-tiling. Thresholds are fractions of a tile, so they carry over;
bigger tiles mean somewhat more tiles dropped near pen outlines (check the numbers
on the test slide).

## Files

| File | What it does | Edit? |
|---|---|---|
| `config.sh` | Output folder, tile size, environments | **Yes (once)** |
| `process_slides_v7.py` | QC + tile coords + tfrecords for one patient | No |
| `extract_features_v7.py` | HistoEncoder features from the tfrecords | No |
| `make_slide_list.sh` | Builds the slide list (QC list optional) | No |
| `submit_v7.sh` / `run_slide_v7.sh` | Stage 2 Slurm jobs, one per slide | No |
| `run_features_v7.sh` | Stage 3 Slurm job on a GPU node | No |
| `status_v7.sh` | Running / finished / failed slides, feature counts | No |
| `setup_env.sh` | One-time environments (`wsi`, `he`) | No |

## Output (in `OUT_DIR`, default `path_v7`)

```
coords/<patient>/<slide>.json                       every tile read: x0,y0, cx,cy, status, QC fractions
tfrecords/256px_256um/<slide>.tfrecords (+.index.npz)   "ok" tiles (JPEG), loc = tile centre
features/histoencoder_prostate_small_256px_256um/
    <slide>.pt          float32 [n_tiles, 1152]   (num_blocks=2 + avg_pool, as in the HistoEncoder README)
    <slide>.index.npz   arr_0 = tile centres, same order as the .pt rows
    normalization.json  dataset mean/std used (estimated once, reused)
    bags_config.json    feature settings
debug/<patient>/<slide>/overlay.jpg                 QC picture
summaries/<patient>/<slide>.json                    counts, timing, settings
```
The `.pt` + `.index.npz` pair is Slideflow's feature-bag format, so Slideflow MIL can use it.

## Run

```bash
# Stage 2 test
bash make_slide_list.sh slides_test.txt <case_id>
bash submit_v7.sh slides_test.txt
bash status_v7.sh
# all slides
bash make_slide_list.sh slides_all.txt --all
bash submit_v7.sh slides_all.txt 20

# Stage 3 (after: bash setup_env.sh he <miniconda prefix>, once, on the login node)
bash run_features_v7.sh
```

QC list: `config.sh` uses `qc_slides.txt` in this folder if present (copy of Jacob's
list); without it every slide with data is used.
