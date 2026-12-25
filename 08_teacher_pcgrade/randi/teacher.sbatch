#!/bin/bash
# Slurm job for one step of the teacher chain; submit the whole chain with `bash randi/run_teacher.sh`.
#   bags     rebuild the pathology tumour bags from the team tile table and HistoEncoder features
#   targets  (array task per CV repeat) nested teacher targets of that repeat
#   merge    join the targets, write the teacher's out-of-fold predictions, score every model and
#            package outputs/student_inputs/ (group read-only)
#SBATCH --job-name=teacher
#SBATCH --partition=tier1q
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 027
export PCGRADE_MACHINE=randi PYTHONUNBUFFERED=1 PYTHONPATH="$PWD/src"
PY=${PY:-.venv/bin/python}

case "$1" in
  bags) "$PY" scripts/prepare_data.py --step pathology ;;
  targets) "$PY" scripts/train_models.py --model pathology_mri_teacher --repeat "$SLURM_ARRAY_TASK_ID" ;;
  merge)
    "$PY" scripts/train_models.py --model pathology_mri_teacher --merge
    "$PY" scripts/evaluate_models.py
    "$PY" scripts/prepare_data.py --step student
    chmod -R u=rwX,g=rX,o= outputs/student_inputs ;;
  *) echo "usage: sbatch randi/teacher.sbatch bags|targets|merge" >&2; exit 2 ;;
esac
