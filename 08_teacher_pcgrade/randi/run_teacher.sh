#!/bin/bash
# Rerun the teacher after a new pathology batch, from the project root on the the cluster login node:
#   bash randi/run_teacher.sh
# Submits three dependent jobs (randi/teacher.sbatch): tumour bags, nested teacher targets (one array task per CV
# repeat), then merge + scoring + outputs/student_inputs/. About 1.5 hours when the queue is free.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
n=$(python3 -c "import json; print(len(json.load(open('data/splits/cv5_r10.json'))['repeats']))")
bags=$(sbatch --parsable randi/teacher.sbatch bags)
targets=$(sbatch --parsable --dependency=afterok:$bags --array=0-$((n - 1)) randi/teacher.sbatch targets)
merge=$(sbatch --parsable --dependency=afterok:$targets randi/teacher.sbatch merge)
echo "submitted: bags $bags -> targets $targets (array 0-$((n - 1))) -> merge $merge; logs in logs/"
