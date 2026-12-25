#!/bin/bash
#SBATCH -J student
#SBATCH -p tier1q
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -o logs/student_%j.out
# Usage, from the folder holding train_student.py:  mkdir -p logs && sbatch run_student.sbatch
set -euo pipefail
T=<TEACHER_RUN>
S=$T/outputs/student_inputs
OUT=${OUT:-<WORK_DIR>/student_runs}
export PYTHONPATH=$T/src
PY=$T/.venv/bin/python
# 0) check: lam = 0 must reproduce baselines/hmmri_proxy_encoder.csv (max difference ~1e-15)
$PY train_student.py --inputs $S --out $OUT/lam0_check --lam 0 --tau 1
# 1) primary: distil the full teacher (w = 0.5), lam and tau tuned in the inner CV
$PY train_student.py --inputs $S --out $OUT/teacher_w05 --source teacher --w 0.5
# 2) pre-specified sensitivity: distil the pathology expert alone
$PY train_student.py --inputs $S --out $OUT/path_only --source path
# 3) pre-specified secondary: fixed lam = 0.5, tau = 2 (no selection noise)
$PY train_student.py --inputs $S --out $OUT/teacher_fixed --lam 0.5 --tau 2
