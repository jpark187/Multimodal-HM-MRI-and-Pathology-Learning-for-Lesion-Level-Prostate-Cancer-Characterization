#!/bin/bash
# he_worker.sh - one GPU worker for HistoEncoder feature extraction.
# Processes slides until none are left; any number of workers can run at once
# (from any teammate). Finished slides and slides another worker holds are skipped.
#
#   sbatch he_worker.sh                      all slides
#   sbatch he_worker.sh --patients <case_id>
#
# Edit PARTITION and the paths below once.
#SBATCH --job-name=he_features
#SBATCH --partition=gpuq
#SBATCH --gres=gpu:nvidia_a100-pcie-40gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=<WORK_DIR>/logs/%x_%u_%j.out

ENV=<WORK_DIR>/envs/histoencoder
CODE=<SHARED_DIR>/code
SUMMARIES=<TILING_DIR>/path_v7/summaries
OUT=<SHARED_DIR>/features
WEIGHTS=<SHARED_DIR>/weights

umask 002
unset PYTHONPATH
echo "Worker $SLURM_JOB_ID ($USER) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$ENV/bin/python" -u "$CODE/he_extract.py" \
  --summaries_dir "$SUMMARIES" --out_dir "$OUT" --weights_dir "$WEIGHTS" "$@"
echo "Finished at $(date) with exit code $?"
