#!/bin/bash
#SBATCH -J student_cgrid
#SBATCH -p tier1q
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -o logs/student_cgrid_%j.out
set -euo pipefail
J=<WORK_DIR>; T=$J/teacher_run
export PYTHONPATH=$T/src; PY=$T/.venv/bin/python
$PY train_student.py --inputs $T/outputs/student_inputs --out $J/student_runs/teacher_w05_cgrid --source teacher --w 0.5
