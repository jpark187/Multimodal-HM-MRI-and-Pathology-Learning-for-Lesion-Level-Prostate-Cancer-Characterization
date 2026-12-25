#!/usr/bin/env bash
# Copy the code from this PC to the project folder on the cluster. Run in Git Bash from the project root.
#   bash randi/copy_to_randi.sh            code only (every file git tracks or would track)
#   bash randi/copy_to_randi.sh --inputs   code plus the reduced label inputs and the frozen splits
# The inputs are written by `prepare_data.py --step inputs`; they hold study IDs, grades, locations and sizes only.
set -euo pipefail
HOST=${RANDI_HOST:<cluster_host>}
ROOT=${RANDI_ROOT:-<PCGRADE_DIR>}

git ls-files -co --exclude-standard | tar -cf - -T - | ssh -q "$HOST" "mkdir -p $ROOT && tar -xf - -C $ROOT"
echo "code -> $HOST:$ROOT"

if [ "${1:-}" = "--inputs" ]; then
  tar -cf - data/inputs/label_sheet.xlsx data/inputs/gold_labels.csv data/splits/cv5_r10.json \
    | ssh -q "$HOST" "cd $ROOT && tar -xf -"
  echo "label inputs and frozen splits -> $HOST:$ROOT/data"
fi
