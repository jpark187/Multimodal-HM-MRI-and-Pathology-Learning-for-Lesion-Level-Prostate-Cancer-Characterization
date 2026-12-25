#!/bin/bash
# Create the project environment on the cluster, once, from the project root:
#   sbatch randi/setup_env.sh
# Python 3.12 from micromamba in .venv, CPU torch (the models are small; no GPU needed), the package in editable mode.
# Run it as a job: pip on the shared login node is throttled and took over 30 minutes.
#SBATCH --job-name=setup_env
#SBATCH --partition=express
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export TMPDIR=/tmp
umask 027

if [ ! -x .tools/micromamba ]; then
  mkdir -p .tools
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C .tools --strip-components=1 bin/micromamba
  chmod u+x .tools/micromamba
fi
export MAMBA_ROOT_PREFIX="$PWD/.tools/mamba"
[ -x .venv/bin/python ] || .tools/micromamba create -y -q -p "$PWD/.venv" -c conda-forge python=3.12

PY=.venv/bin/python
"$PY" -m pip install -q --upgrade pip wheel setuptools
"$PY" -m pip install -q --no-compile torch torchvision --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install -q --no-compile -r requirements/mri.txt -r requirements/dev.txt
"$PY" -m pip install -q -e .

mkdir -p data/cache data/interim data/labels data/splits data/inputs outputs logs
PCGRADE_MACHINE=randi "$PY" scripts/check_env.py
