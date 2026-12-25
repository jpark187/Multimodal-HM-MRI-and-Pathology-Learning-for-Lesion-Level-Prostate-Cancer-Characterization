#!/bin/bash
# Slurm job: rebuild the MRI cache, labels, lesion-to-tumor matches and MRI features on the cluster from its copy of the
# .mat files, then rerun the MRI models. Submit from the project root:  sbatch randi/prepare_mri.sbatch
#SBATCH --job-name=prepare_mri
#SBATCH --partition=tier1q
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
umask 027
export PCGRADE_MACHINE=randi PYTHONUNBUFFERED=1
PY=.venv/bin/python

"$PY" scripts/prepare_data.py --step cases
"$PY" scripts/prepare_data.py --step cache
"$PY" scripts/prepare_data.py --step tumors lesions matches features splits
"$PY" scripts/train_models.py --model mpmri_radiomics hmmri_proxy_encoder lesion_size_only
