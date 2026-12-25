#!/bin/bash
#SBATCH -J s_l1t1
#SBATCH -p express,tier1q
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
# Student with fixed distillation settings, lam = 1 and tau = 1 (no tuning in the inner CV).
# Originally submitted with sbatch --wrap; saved as a script for the handoff.
# Usage, from the folder holding train_student.py:  mkdir -p logs && sbatch run_student_l1t1.sbatch
set -euo pipefail
J=<WORK_DIR>; T=$J/teacher_run
export PYTHONPATH=$T/src; PY=$T/.venv/bin/python
$PY train_student.py --inputs $T/outputs/student_inputs --out $J/student_runs/teacher_l1_t1 --lam 1 --tau 1
