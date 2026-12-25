# config.sh — the ONLY file each person edits.

# Where outputs go: coords/ tfrecords/ features/ debug/ summaries/
OUT_DIR=<TILING_DIR>/path_v7

# Shared data + QC list. qc_slides.txt = your copy of Jacob's list, kept in this folder.
# If the file is missing (or QC_LIST=""), every slide with data is used.
DATA_DIR=<DATA_DIR>/Histopathology_data
QC_LIST=qc_slides.txt
EXCLUDE_PATIENTS="<case_id>"

# ── Team decisions (everyone must use the same values) ──
TILE_PX=256          # stored tile size in pixels (HistoEncoder resizes to 224)
TILE_UM=256          # tile width in microns -> 1 um/px, matched to HistoEncoder
MPP=""               # full-res microns/pixel; empty = read from slide metadata (0.3456 on our scans)
EXTRA_ARGS=""        # e.g. "--max_pen 0.05"

# Stage 2 (tiling): Bio-Formats + OpenCV environment, CPU nodes
CONDA_BASE=<TILING_DIR>/miniconda3
CONDA_ENV=wsi
PARTITION=tier2q
TIME_LIMIT=02:00:00  # slides take ~5-20 min; keep short so jobs fit around maintenance
MEM=16G
CPUS=2

# Stage 3 (features): HistoEncoder environment, GPU node
HE_CONDA_ENV=he
HE_MODEL=prostate_small       # or prostate_medium
GPU_PARTITION=gpuq            # check: sinfo -o "%P %G" | grep -i gpu
GPU_TIME=04:00:00
