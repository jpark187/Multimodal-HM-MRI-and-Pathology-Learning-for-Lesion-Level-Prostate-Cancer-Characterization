#!/bin/bash
# submit_v7.sh — one Slurm array task per slide.
#
#   bash submit_v7.sh slides_test.txt              # mode both, up to 20 at once
#   bash submit_v7.sh slides_all.txt 20 coords     # coords JSON only (quick QC check)
#   bash submit_v7.sh slides_all.txt 20 tfrecords  # tfrecords from existing coords
cd "$(dirname "$0")" || exit 1
KIT_DIR=$(pwd)
source ./config.sh

TABLE="$1"; MAXP="${2:-20}"; MODE="${3:-both}"
[ -f "$TABLE" ] || { echo "Usage: bash submit_v7.sh <slide_table> [max_parallel] [both|coords|tfrecords]"; exit 1; }
TABLE=$(readlink -f "$TABLE")
[[ "$OUT_DIR" == *CHANGE_ME* ]] && { echo "ERROR: edit OUT_DIR in config.sh first."; exit 1; }
[[ "$MODE" =~ ^(both|coords|tfrecords)$ ]] || { echo "ERROR: mode must be both, coords or tfrecords"; exit 1; }
if LC_ALL=C grep -q $'[^\t -~]' "$TABLE"; then
  echo "ERROR: $TABLE contains hidden characters. Rebuild it with make_slide_list.sh."; exit 1
fi
N=$(grep -c . "$TABLE")
[ "$N" -gt 0 ] || { echo "ERROR: $TABLE is empty"; exit 1; }

mkdir -p logs "$OUT_DIR"
echo "Submitting $N slide(s), mode=$MODE, ${TILE_PX}px/${TILE_UM}um, max $MAXP at once -> $OUT_DIR"
SLIDE_TABLE="$TABLE" KIT_DIR="$KIT_DIR" MODE="$MODE" sbatch \
  --array=0-$((N - 1))%"$MAXP" \
  --partition="$PARTITION" --time="$TIME_LIMIT" --mem="$MEM" --cpus-per-task="$CPUS" \
  --export=ALL run_slide_v7.sh
