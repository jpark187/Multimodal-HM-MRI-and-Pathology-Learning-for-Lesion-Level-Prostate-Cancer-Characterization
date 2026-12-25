#!/bin/bash
#SBATCH -J student_novol
#SBATCH -p tier1q
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o logs/student_novol_%j.out
set -euo pipefail
J=<WORK_DIR>; T=$J/teacher_run
NV=$J/student_inputs_novol; OUT=$J/student_runs
export PYTHONPATH=$T/src; PY=$T/.venv/bin/python
$PY train_student.py --inputs $NV --out $OUT/novol_lam0 --lam 0 --tau 1
$PY train_student.py --inputs $NV --out $OUT/novol_teacher_w05 --source teacher --w 0.5
