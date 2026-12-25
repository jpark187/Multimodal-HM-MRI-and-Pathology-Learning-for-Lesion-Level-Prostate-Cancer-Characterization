#!/bin/bash
# run_slide_v7.sh — one Slurm array task = one slide. Use submit_v7.sh, not sbatch directly.
#SBATCH --job-name=tiles_v7
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

KIT_DIR="${KIT_DIR:-$SLURM_SUBMIT_DIR}"
source "$KIT_DIR/config.sh"

TABLE="${SLIDE_TABLE:?SLIDE_TABLE not set}"
MODE="${MODE:-both}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TABLE" | tr -d '\r')
[ -z "$LINE" ] && { echo "No line $SLURM_ARRAY_TASK_ID in $TABLE"; exit 0; }
PATIENT=$(cut -f1 <<< "$LINE")
SLIDE=$(cut -f2 <<< "$LINE")
PID=$(cut -f3 <<< "$LINE"); PID=${PID:-$PATIENT}
echo "Task $SLURM_ARRAY_TASK_ID -> $PATIENT / $SLIDE on $(hostname) at $(date)"
[ -d "$DATA_DIR/$PATIENT" ] || { echo "ERROR: cannot see $DATA_DIR/$PATIENT from $(hostname)"; exit 2; }

unset PYTHONPATH
source "$CONDA_BASE/bin/activate"
conda activate "$CONDA_ENV" || { echo "ERROR: could not activate $CONDA_ENV"; exit 3; }
export JAVA_HOME="$CONDA_PREFIX/lib/jvm"
export TMPDIR="/scratch/$USER/tmp"; mkdir -p "$TMPDIR"

python -u "$KIT_DIR/process_slides_v7.py" \
  --slide_dir "$DATA_DIR/$PATIENT" --output_dir "$OUT_DIR" --patient_id "$PID" \
  --slides "$SLIDE" --mode "$MODE" --tile_px "$TILE_PX" --tile_um "$TILE_UM" \
  ${MPP:+--mpp "$MPP"} $EXTRA_ARGS
STATUS=$?
echo "Finished at $(date) with exit code $STATUS"
exit $STATUS
