#!/bin/bash
#SBATCH --job-name=blur
#SBATCH --output=<WORK_DIR>/logs/%x_%j.out
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
B=<SHARED_DIR>
PY=<WORK_DIR>/envs/pathology310/bin/python
$PY $B/code/blur_score.py --summaries <TILING_DIR>/path_v7/summaries --out_dir $B/labels/sharpness --workers 8
