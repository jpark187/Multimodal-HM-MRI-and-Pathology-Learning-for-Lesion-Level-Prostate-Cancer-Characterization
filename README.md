> **Paths and identifiers.** Site-specific paths, usernames and study identifiers are shown as
> placeholders, and data files are not included. `<DATA_DIR>` raw MRI and slide data; `<WORK_DIR>`
> main working folder; `<SHARED_DIR>` shared pathology working folder; `<TEACHER_RUN>` pcgrade project
> root used for the reported run; `<PIPELINE_DIR>` this pipeline folder; `<TILING_DIR>` tiling and
> tile-labelling folder; `<PCGRADE_DIR>` original pcgrade project; `<LAB_DIR>` lab storage;
> `<MRI_SHARE>` / `<LOCAL_PATH>` lab file share and lab PC; `<cluster_host>`, `<user>` login details;
> `<protocol>`, `<case_id>`, `<patient_id>`, `<lesion_id>`, `<tumor_id>`, `<cohort>`, `<accession>`,
> `<name>` study identifiers.

# HM-MRI + pathology Gleason grading pipeline

Handoff documentation for the MSADS 2026 capstone. This README is the main documentation: it says
what was run, in which order, with which settings, and where every input and output lives. This
repository holds code, configuration and documentation only. **No patient data is stored here.**
Every slide, scan, outline, label table, embedding and prediction stays on the cluster; the
[Data locations](#data-locations) section gives the path of each, and `DATA_MANIFEST.csv` lists their
sizes, file counts and dates.

Authors: Yining Mao (slide tiling, tile labelling), Jacob Park (blur scores,
HistoEncoder features, manual tumor outlines, outline matching, tumor pooling and analyses, student),
Lam Tran (`pcgrade` package: MRI preparation, lesion matching, MRI models, teacher, evaluation).

## Project breakdown

The goal is to estimate the Gleason grade of prostate lesions seen on MRI, using whole-mount
pathology only during training. Primary endpoint: Gleason ≥ 4+3 vs ≤ 3+4 (lesion level).

The final models use 111 MRI lesions from 53 patients; 98 of them (45 patients) have pathology features.

1. **Slides to tiles.** Each whole-mount H&E slide is reviewed for quality, cut into 256 µm tiles
   with glass, ink and pen removed, scored for sharpness, and turned into 1,152-number HistoEncoder
   embeddings.
2. **Reports and outlines.** The pathologist's review forms were transcribed by hand (grades and
   which tumors appear on which section). Automatic outline drafts from the ink failed on large
   tumors, so every tumor was traced or corrected by hand in QuPath and named with its tumor ID.
   Each tile is then labelled from those outlines.
3. **MRI.** For each radiologist-marked lesion: 24 mpMRI features, 28 HM-MRI features from a small
   voxel-level encoder, and lesion volume.
4. **Linking MRI and pathology.** Both sides are matched to the tumor list in the report: MRI
   lesions by location, size, side and size rank (`pcgrade.labels.lesion_matching`), pathology
   outlines by location on the slide (`outline_matching.py`, a cross-check). Only confident
   matches are used. Two report typos are corrected (see [Gleason corrections](#gleason-corrections)).
5. **Teacher.** Two experts are trained separately inside each training fold, then fused:
   - *Pathology expert* (pathology-only): the tumor's tile embeddings, centred on each section's
     outside-tumor tiles, are described two ways, `TissuePrototypes` (share of tiles in 16 k-means
     tissue clusters) and `GleasonPatternMIL` (a small tile network estimating each tile's
     probability of Gleason pattern ≥ 4). Each feeds an ordinal logistic head together with the
     log tile count, and the two heads' logits are averaged. It is trained on every graded tumor of
     the training patients, including tumors without an MRI lesion.
   - *HM-MRI expert* (MRI-only): the `hmmri_proxy_encoder` model, trained on every labelled lesion
     of the training patients.
   - *Fusion*: the teacher is the average of the two experts' ordinal logits
     (`PATHOLOGY_WEIGHT = 0.5`), for each lesion whose matched tumor has tiles.
6. **Student.** An MRI-only model (HM-MRI features + lesion volume, 29 inputs) with the same form as
   the HM-MRI baseline, trained on soft targets that blend the true grade with the teacher's
   out-of-fold prediction (knowledge distillation): target = (1 − λ)·y + λ·q̃, where λ (`lam`) is the
   distillation weight and q̃ is the teacher's probability softened by the temperature τ (`tau`).
   Lesions without pathology keep their true labels.

Gleason targets (columns `gs_*` in the label tables): `gs_class` 0 = ≤3+3, 1 = 3+4, 2 = 4+3,
3 = ≥8; `gs_ge7` (≥7); `gs_ge4p3` (≥4+3); `gg_derived` (Grade Group 1–5).

## Run order

Shorthand used below, as set by `source 00_env/project_env.sh`:

- `$B` = `<SHARED_DIR>`
- `$T` = `<TILING_DIR>/path_v7` (v7 tiling output). Note: inside the
  teacher and student scripts, `T` instead means `<TEACHER_RUN>`.
- `$PY` = `<WORK_DIR>/envs/pathology310/bin/python`
- `$HE` = `<WORK_DIR>/envs/histoencoder/bin/python`

Python environments:

- **Pathology steps (2, 4, 6b, 9, analysis):** `<WORK_DIR>/envs/pathology310`, run as `$PY`; packages in
  `00_env/pathology310_requirements.txt`.
- **HistoEncoder feature extraction (3):** `<WORK_DIR>/envs/histoencoder`, run as `$HE`; packages in
  `00_env/histoencoder_requirements.txt`.
- **MRI, matching, teacher, evaluation and student (6a, 7, 8, 10):** `<TEACHER_RUN>/.venv`, run as
  `<TEACHER_RUN>/.venv/bin/python` with
  `PYTHONPATH=<TEACHER_RUN>/src`. Built by `randi/setup_env.sh`;
  packages in `00_env/teacher_venv_requirements.txt`.
- **Tiling (1):** conda environment `wsi` (Bio-Formats, Java, OpenCV) in Yining's miniconda, built by
  `01_tile_extraction/setup_env.sh`.
- **Tile labelling (5):** Yining's environment; not recorded.

| Step | Folder | What it does | Main output |
|---|---|---|---|
| 0a | manual | Slide quality review: 321 of 415 whole-mount scans kept (excluded: unreadable or corrupted, duplicate, severe damage or artifacts, vignetting, oversaturated staining) | QC list of slides to use (`qc_slides.txt`), read by step 1 |
| 0b | manual | Pathology review forms transcribed into *Tumor Matching Pathology Report.xlsx* | sheets `lesions` (one row per tumor with its Gleason grade) and `slides_regions` (which tumors appear on which section) |
| 1 | `01_tile_extraction` | v7 tiling: `submit_v7.sh` runs one Slurm task per slide (`run_slide_v7.sh` → `process_slides_v7.py`), see [Tiling](#tiling) | `<TILING_DIR>/path_v7/` (`coords/`, `tfrecords/`, `summaries/`, `debug/`) |
| 2 | `02_blur_scores` | Sharpness score per tile (`run_blur.sh` → `blur_score.py`) | `$B/labels/sharpness/` |
| 3 | `03_features` | HistoEncoder embeddings per slide (`he_worker.sh` → `he_extract.py`), see [Feature extraction](#feature-extraction) | `$B/features/256px_256um/` |
| 4a | manual | Tumor / Uncertain outlines traced in QuPath, named with tumor IDs, exported as GeoJSON | `$B/annotations/reviewed/` |
| 4b | `04_outline_labels` | `prepare_reviewed.py`: rename the QuPath exports to slide names (matched with `slide_names.slide_key`) and check them | `$B/annotations/reviewed_check.csv` |
| 5 | `05_tile_table` | `label_tiles.py` (Yining): label every tile from the outlines, apply the fixes file, attach tumor IDs and grades, see [Tile labels](#tile-labels) | `<TILING_DIR>/labels/lesion_tiles.csv` (+ `lesion_summary.csv`, `checks.txt`) |
| 6a | `08_teacher_pcgrade` | MRI side: `randi/prepare_mri.sbatch` runs `prepare_data.py` steps `cases`, `cache`, `tumors`, `lesions`, `matches`, `features`, `splits`, then the three MRI models, see [MRI](#mri) | `data/…` (project root), `outputs/predictions/` |
| 6b | `06_matching` | `outline_matching.py`: pathology outline → report tumor; `validate_matching.py` cross-checks it against the MRI matching | `$B/labels/outline_tumor_matches.csv`, `$B/reports/` |
| 7 | `08_teacher_pcgrade/configs/labels.yaml` | Two report typos corrected inside step 6a (`overrides`), see [Gleason corrections](#gleason-corrections) | `tumors.csv` |
| 8 | `08_teacher_pcgrade` | Teacher chain `randi/run_teacher.sh`: tumor tile bags (blur filter on) → teacher per CV repeat → merge, `evaluate_models.py`, student inputs | `teacher_run/outputs/` |
| 9 | `09_tumor_pooling` | `tumor_features.py`: mean-pool each tumor's tile embeddings and join to MRI lesions (input to the analyses, not to the teacher) | `$B/labels/tumor_features/` |
| 9b | `11_pathology_baseline` | `build_mri_path_table.py` → `path_baseline.py`: exploratory pathology-only baseline, see [Models and results](#models-and-results) | `<TILING_DIR>/labels/path_model/` |
| 10 | `10_student` | `train_student.py` (`run_student*.sbatch`), see [Student runs](#student-runs) | `<WORK_DIR>/student_runs/<run>/` |

`analysis/` (`grade_probe.py` with `paired_auc.py`, `embed_eda.py`, `pipeline_summary.py`) and
`tools_qc/` (tile, stain and TFRecord checks) read the same tables but are not needed to produce
the models. Only the data upload (`prepare_data.py --step inputs`) ran on the lab PC; everything
else ran on the cluster.

## Tiling

Code: `01_tile_extraction` (Yining's v7 kit; `README_v7_kit.md` is the kit's own notes). All
settings are in `config.sh`; the reported run used the script defaults (no `EXTRA_ARGS`).

```bash
cd 01_tile_extraction                                    # edit config.sh first (see below)
bash make_slide_list.sh slides_all.txt --all             # patient<TAB>slide table, QC-list slides only
bash submit_v7.sh slides_all.txt 20                      # one Slurm task per slide, 20 at a time
bash status_v7.sh                                        # running / finished / failed slides
```

**Before running, edit `config.sh`:** `OUT_DIR` points to the original output folder
(`<TILING_DIR>/path_v7`) and `CONDA_BASE` to Yining's miniconda; a run with the file unchanged would
overwrite the tiles the pipeline used. `config.sh` also sets the QC list (`QC_LIST=qc_slides.txt`,
copied into the kit folder; without it every slide with data is tiled) and excludes one patient
(`EXCLUDE_PATIENTS`). A later batch's slide table was built with `make_batch_table.py`, which adds a
patient-ID column that `run_slide_v7.sh` passes on.

What `process_slides_v7.py` does per slide:

- Reads the Olympus `.vsi` scan directly with Bio-Formats; microns per pixel from the slide
  metadata (about 0.3456 µm/px at full resolution).
- Finds tissue (by colour saturation), blue/green pen and surgical margin ink on a stored
  low-resolution level about 32× smaller.
- Lays a grid of 256 × 256 µm squares over the tissue (plus 2 tiles of buffer), reads each at the
  finest pyramid level needed (normally half resolution) and saves it as a 256 × 256 px JPEG
  (1 µm/px, quality 90). Background is kept as is; small leftover ink is painted over.
- Gives every square a status; only `ok` tiles go into the TFRecord:

| Status | Rule (square dropped if …) |
|---|---|
| `low_tissue` | tissue fraction below 0.25 |
| `too_much_ink` | dark ink or debris above 0.10 |
| `too_much_pen` | blue or green pen above 0.10 (removes tiles along the pathologist's outlines) |
| `margin_ink` | margin dye above 0.02, within 1 mm of the tissue edge |
| `read_error` | tile could not be read |

Output per slide (in `OUT_DIR`): `coords/<patient>/<slide>.json` (every square read, with its
centre and corner, status and QC fractions, so filters can be changed without re-reading the
slide); `tfrecords/256px_256um/<slide>.tfrecords` + `.index.npz` (the `ok` tiles; `loc_x`, `loc_y`
= tile centre in full-resolution pixels); `summaries/<patient>/<slide>.json` (counts and settings,
written last, so its presence means the slide finished); `debug/<patient>/<slide>/overlay.jpg`
(QC picture). `--mode coords` writes only the coordinates (a quick check of settings);
`--mode tfrecords` builds TFRecords from existing coordinates.

## Feature extraction

- Settings: each kept tile is read from its slide's TFRecord, resized to
  224 × 224 px and colour-normalised per slide (channel mean and SD from up to 1,000 random tiles,
  as in HistoEncoder's own tool); features are taken with `num_blocks = 2` and average pooling,
  giving 1,152 numbers per tile, stored in TFRecord order so tiles, labels and features join exactly.
- Model: HistoEncoder `prostate_small` (the `he_extract.py` default; `--model` was not overridden in
  any submission). Output per slide: `features` (n_tiles × 1,152), `record_index`, `loc_x`, `loc_y`,
  `x0`, `y0`. The model name is not stored in the files.
- Why `prostate_small`: both HistoEncoder models were pre-trained on the same ~48 million prostate
  tiles (`prostate_small` = XCiT-S12, `prostate_medium` = XCiT-M24) and performed similarly in the
  HistoEncoder paper's prostate tissue classification benchmark (Pohjonen et al., 2024,
  arXiv:2411.11458). The small model is faster and needs less GPU memory (feature jobs already peaked
  at 30.5 of 32 GB), it is the repository's default, and with 53 patients the limit is the number of
  labelled cases rather than the encoder's capacity.
- Possible follow-up: `prostate_medium` has not been tested on this data. A larger encoder might
  separate finer patterns (e.g. 3+4 vs 4+3). Its weights are already in `$B/weights/hub`; a comparison
  means rerunning step 3 with `--model prostate_medium` (expect more GPU memory and time), rebuilding
  the teacher inputs, and comparing AUCs on the same `cv5_r10` folds.
- Weights: HistoEncoder's public pretrained weights (not trained on this data), cached in
  `$B/weights/hub` (PyTorch `TORCH_HOME`; holds `prostate_small` and `prostate_medium`). To download
  them again: `python he_extract.py --download_only --weights_dir <dir>`.
- Submission: four parallel workers over a slide list, e.g.
  `for i in 1 2 3 4; do sbatch he_worker.sh --slides $(cat <list>.txt); done`. The slide lists
  are text files in `$B/code/` on the cluster; they contain slide names,
  so they are not in this repository.

## Tile labels

`05_tile_table/label_tiles.py` (Yining) labels every `ok` tile of every slide with a reviewed
outline file, testing the tile's centre and four corners against the outlines:

| Label | Rule | Used |
|---|---|---|
| `tumor` | centre and all 4 corners inside one numbered Tumor outline | yes (tumor ID and grade attached) |
| `boundary` | centre inside a Tumor outline, a corner outside (on the ink line) | no |
| `unassigned` | inside a "Tumor ?" outline, or an outline excluded after review | no (never benign) |
| `uncertain` / `overlap` | inside an Uncertain area / inside two tumors | no |
| `benign` | outside every outline | benign candidate only |

Final tile counts in `lesion_tiles.csv` (all labelled sections): 517,558 tumor, 28,476 boundary,
8,492 unassigned, 4,164,125 benign. After the blur filter, 487,035 tumor tiles feed the features.

```bash
python label_tiles.py \
    --coords   <TILING_DIR>/path_v7/coords \
    --outlines <SHARED_DIR>/annotations/reviewed \
    --lesions  "<TILING_DIR>/Tumor Matching Pathology Report.xlsx" \
    --fixes    <TILING_DIR>/fixes.csv \
    --out_dir  <TILING_DIR>/labels
```

- Inputs: the v7 coordinates, the reviewed outlines (Tumor outlines named `<patient_id>_t<Ca#>`,
  plus Uncertain areas), and the report spreadsheet's `lesions` sheet for the Gleason grades.
- Fixes: the reviewed outline files were never edited; every correction is one row of the fixes
  CSV (`slide, outline_name, tumor_id`), applied at labelling time. The run writes
  `unassigned_outlines.csv` as a template, and the reason for each fix is in
  `<TILING_DIR>/labels/outline_decisions.md`. A "Tumor ?" outline is assigned only where the section map,
  the number of sections and the position agree; otherwise it is excluded. The fixes file is `<TILING_DIR>/fixes.csv`.
- Grades come from the forms via the `lesions` sheet; the tile table's grades already carry the two
  corrections described under [Gleason corrections](#gleason-corrections).
- Superseded: Jacob's earlier labelling (`archive/jacob/run_labels.sh` → `archive/jacob/label_tiles.py`,
  area-fraction rule, output `$B/labels/v7/`) is not used by the teacher, pooling or analyses.

## MRI

Code: `pcgrade` (`08_teacher_pcgrade`), run by `randi/prepare_mri.sbatch` from the project root.
Inputs: the `.mat` case files (MRI series, HM-MRI signals and the radiologist's region masks) in
`HM-MRI_data`, the label sheet and the gold (hand-confirmed) matches.

| `prepare_data.py` step | What it does | Output (under `data/`) |
|---|---|---|
| `cases` | list the `.mat` files | `interim/inventory_<source>.csv` |
| `cache` | read each `.mat` once into a compact cache | `cache/<patient_id>.npz/.json`, `interim/case_manifest.csv` |
| `tumors` | tumor table from the label sheet, with overrides, checked against the gold labels | `labels/tumors.csv` |
| `lesions` | MRI lesion location and size | `labels/lesions.csv` |
| `matches` | lesion → tumor matching, see [Settings used](#settings-used) | `labels/lesion_tumor_matches.csv` |
| `features` | mpMRI radiomics and the HM-MRI voxel table | `features/mpmri_radiomics.parquet`, `hmmri_voxels.npz` |
| `splits` | frozen CV splits, only if the file does not exist yet | `splits/cv5_r10.json` |

- **mpMRI (24 features):** inside each lesion, mean, SD and 10th/50th/90th percentiles of ADC,
  high-b DWI and T2 (high-b and T2 divided by the prostate median), four GLCM texture properties of
  ADC and T2, and volume; computed on each series' native grid.
- **HM-MRI (28 features):** 16 raw signals and 3 tissue fractions per voxel, normalised to the
  patient's median prostate values, feed a small network (32-unit hidden layer, 8-unit embedding)
  trained voxel by voxel to separate cancer from benign regions; it never sees grades and is fitted
  inside each training fold. Lesion features: mean, SD, 90th percentile and fraction above 0.5.
- **Lesion size only:** lesion volume alone, as a baseline.

The `inputs` step (PC only) wrote the reduced label sheet and gold labels used on the cluster.

## Compute resources

Requested resources come from each script's `#SBATCH` lines; peak RAM and run time are the largest
values Slurm recorded over completed runs (Oct–Dec 2026). Only feature extraction needs a GPU. `job_usage_summary.py` rebuilds the peak-RAM and run-time columns from the Slurm job history.

| Step | Slurm job | Partition | GPU | CPUs | RAM requested | Peak RAM used | Longest run |
|---|---|---|---|---|---|---|---|
| 1 Tile extraction | `tiles_v7` via `submit_v7.sh` (one task per slide, 330 runs) | `tier2q` | none | 2 | 16 GB | 4.0 GB | 15 min (limit 2 h) |
| 2 Blur scores | `run_blur.sh` | default | none | 8 | 16 GB | 0.2 GB | 19 min |
| 3 HistoEncoder features | `he_worker.sh` | `gpuq` | 1 × A100 40 GB | 8 | 32 GB | **30.5 GB** | 33 min |
| 6a MRI preparation + MRI models | `randi/prepare_mri.sbatch` | `tier1q` | none | 8 | 24 GB | 0.7 GB | 8 min |
| 8 Teacher | `randi/teacher.sbatch` | `tier1q` | none | 8 | 24 GB | 4.9 GB | 61 min |
| 8 Student inputs | `student_inputs` | – | none | – | 24 GB | 4.9 GB | 30 min |
| 10 Student | `run_student*.sbatch` | default | none | – | 16 GB (8 GB for `l1t1`) | 1.2 GB | 8 min |
| Analysis | `run_eda.sh`, `run_probe.sh` | default | none | 4 | 24 GB | 1.8 GB | 6 min |
| Environment setup | `randi/setup_env.sh` | `express` | none | 4 | 16 GB | 0.7 GB | 47 min |

Notes: feature extraction peaks within 2 GB of its 32 GB request, so keep at least 32 GB. Steps
4b, 5, 6b and 9 have no Slurm usage record (run interactively or not recorded). Time limits in the
scripts (up to 12 h) are generous upper bounds. The `teacher_exp` jobs (300 runs, 8 GB, ≤ 6 min
each) belong to the archived teacher experiments. "–" = not set in the script (cluster default).

## Models and results

No model files are saved anywhere in the pipeline; every model is evaluated by cross-validation and
saved as out-of-fold predictions. Summary tables from `evaluate_models.py`:
`<TEACHER_RUN>/outputs/results/` (`results.csv`, `results.md`, `results_paired.csv` for paired
comparisons between models).

| Model | Type | Code | Out-of-fold predictions | CV |
|---|---|---|---|---|
| `lesion_size_only` | MRI-only baseline (lesion size) | `train_models.py` | `teacher_run/outputs/predictions/lesion_size_only.csv` | `cv5_r10`, 53 patients |
| `mpmri_radiomics` | MRI-only (mpMRI radiomics) | `train_models.py` | `teacher_run/outputs/predictions/mpmri_radiomics.csv` | `cv5_r10` |
| `hmmri_proxy_encoder` | MRI-only (HM-MRI encoder); the student's `lam = 0` baseline | `train_models.py` | `teacher_run/outputs/predictions/hmmri_proxy_encoder.csv` | `cv5_r10` |
| Pathology expert | **Pathology-only model used in the fusion** (`pcgrade/models/pathology_experts.py`) | `train_models.py` (teacher) | `teacher_run/outputs/distillation/teacher_targets.csv`, columns `path_p_gt*` | `cv5_r10` |
| `pathology_mri_teacher` | Fusion teacher: average of the pathology and HM-MRI experts' ordinal logits | `train_models.py` | `teacher_run/outputs/predictions/pathology_mri_teacher.csv`; also `teacher_p_gt*` in `teacher_targets.csv` | `cv5_r10` |
| Exploratory pathology baseline | Separate earlier study, not part of the fusion: do tumor-mean HistoEncoder features predict grade beyond tumor size? (tumor level, subset of patients) | `11_pathology_baseline/path_baseline.py` | `<TILING_DIR>/labels/path_model/oof_predictions.csv` (+ `results.csv`, `delta_vs_size.csv`) | **own split**, 20 patients |
| Students | MRI-only, distilled from the teacher | `10_student/train_student.py` | `student_runs/<run>/student.csv` | `cv5_r10` |

**Reading `teacher_targets.csv`:** one row per lesion, repeat and fold. `role == "test"` rows are
out-of-fold predictions; `role == "train"` rows are the student's soft targets, from an inner CV over
that fold's training patients (`inner_fold`). Each expert has three columns, `<expert>_p_gt0/1/2` =
probability that `gs_class` is above 0, 1, 2, i.e. P(≥ 3+4), P(≥ 4+3), P(≥ 8), for
`path` (pathology expert), `hmmri` (HM-MRI expert) and `teacher` (fusion);
`path_pattern4_share` is the pathology expert's estimated share of pattern-4 tiles. Pathology and
teacher values exist only for lesions whose matched tumor has tiles.

`train_models.py` usage: `--model <MRI models>` (default: all three); the teacher runs one Slurm task
per repeat (`--model pathology_mri_teacher --repeat r`), then `--merge`. The merge writes the student
inputs to `teacher_run/outputs/distillation/` (per-repeat `teacher_targets_r*.csv` and
`hmmri_encoder_features_r*.npz`, plus merged files); the student reads
`teacher_run/outputs/student_inputs/`.

**Comparability:** the exploratory pathology baseline used its own single 5-fold split
(`path_model/folds.csv`) on 20 patients, which does not match `cv5_r10`. Its AUCs are not directly
comparable with the other models. Its `handoff_oof.csv` was not used by the teacher.

## Student runs

`train_student.py` reads `student_inputs/hmmri_encoder_features.npz` and the teacher's out-of-fold
predictions, and runs inside the outer CV. **It saves no model file**: every run writes
`student.csv` (out-of-fold predictions for every lesion, repeat and fold), `fold_choices.csv`
(the `lam` and `tau` chosen in each outer fold) and `results.md` (summary). There is therefore no
single final model; applying the student to new patients would need a refit on all patients.

All runs are in `<WORK_DIR>/student_runs/`:

| Run | Script | Settings | Role |
|---|---|---|---|
| `teacher_w05` | `run_student.sbatch` | `--source teacher --w 0.5`, `lam`/`tau` tuned | **Primary analysis** |
| `lam0_check` | `run_student.sbatch` | `--lam 0 --tau 1` | Check: must reproduce the HM-MRI baseline (`paired_comparisons.py` reports the max difference: 9.8 × 10⁻⁹ on the repeat-averaged predictions) |
| `path_only` | `run_student.sbatch` | `--source path` | Pre-specified sensitivity: distil the pathology expert alone |
| `teacher_fixed` | `run_student.sbatch` | `--lam 0.5 --tau 2` | Pre-specified secondary: no hyperparameter selection |
| `teacher_w05_cgrid` | `run_student_cgrid.sbatch` | as primary | Variant of the primary run |
| `novol_lam0`, `novol_teacher_w05` | `make_inputs_novol.sh`, then `run_student_novol.sbatch` | inputs `<WORK_DIR>/student_inputs_novol` (`volume_ml` = 1.0 for every lesion) | Lesion volume removed as information |
| `teacher_l1_t1` | `run_student_l1t1.sbatch` | `--lam 1 --tau 1` (source teacher, `w` 0.5) | Fixed `lam` = 1, `tau` = 1 (no selection) |

The no-volume runs read `<WORK_DIR>/student_inputs_novol`, built by `10_student/make_inputs_novol.sh`:
a linked copy of the student inputs in which two files are replaced, `lesions.csv` and
`hmmri_encoder_features.npz`, with `volume_ml` set to 1.0 for every lesion in both. Both are needed,
because the student reads lesion volume from the encoder features.

## Cross-validation

Saved splits: `teacher_run/data/splits/cv5_r10.json`. Two tables describe them:

- `folds.csv`: which patients are in each fold (one row per patient per repeat: `repeat`, `seed`,
  `patient_id`, `test_fold`). Made by `make_folds_csv.py` from the JSON. It lists patient IDs, so it
  is kept on the cluster only.
- `fold_composition.csv`: what each test fold contains (one row per repeat and fold: patients,
  lesions, lesions per Gleason class `le_3+3` / `3+4` / `4+3` / `ge_8`, and lesions with pathology).
  Counts only. Made by `fold_composition.py` from the teacher's `role == "test"` rows, i.e. the
  lesions actually scored in each fold:

  ```bash
  python3 fold_composition.py \
    --targets <TEACHER_RUN>/outputs/distillation/teacher_targets.csv \
    --out fold_composition.csv
  ```

  Result: every repeat tests each of the 111 lesions exactly once (98 with pathology). Each test fold
  has 9–12 patients, 17–30 lesions and 4–7 lesions at ≥ 4+3 (25 in total); the ≤ 3+3 count varies
  more (3–11) because a patient's lesions stay together. With so few high-grade lesions per fold,
  per-fold AUCs would be unstable, which is why models are scored once on the pooled, repeat-averaged
  out-of-fold predictions (see [How the metrics are computed](#how-the-metrics-are-computed)).

- Outer CV: `StratifiedGroupKFold`, 5 folds × 10 repeats, grouped by `patient_id` (all of a
  patient's lesions are in the same fold) and stratified by `gs_class`. Repeat *r* uses seed *r*
  (0–9). Built by `pcgrade.eval.splits.make_splits`.
- Inner-CV scores are slightly optimistic: the teacher targets for inner-training lesions come from
  experts that may have seen the inner held-out patients. They are used only to choose `lam` and
  `tau`; the reported results are outer-fold.
- Teacher and student use the same outer folds. The student trains only on the teacher's
  out-of-fold predictions for the outer training patients (`role == "train"`).
- Student hyperparameters (distillation weight `lam`, temperature `tau`) are chosen per outer fold by an inner patient-grouped CV
  (`GroupKFold`, `--n-inner 5`) on the outer training patients, scored by AUC on the true labels.

## Reproducing the results

The commands below regenerate the reported numbers from the existing intermediate outputs (tile
table, features, outlines). Rerunning **overwrites** `teacher_run/data/`, `teacher_run/outputs/`
and `student_runs/`, so copy those folders first, or point the students elsewhere with `OUT=<dir>`.

**1. MRI side and MRI-only models** (from the project root, `<TEACHER_RUN>`):

```bash
cd <TEACHER_RUN> && mkdir -p logs
sbatch randi/prepare_mri.sbatch      # cases, cache, tumors, lesions, matches, features, splits, MRI models
```

The `splits` step keeps the existing `data/splits/cv5_r10.json`; do not delete it.

**2. Teacher and evaluation:**

```bash
bash randi/run_teacher.sh            # ~1.5 h when the queue is free
```

`run_teacher.sh` submits three dependent jobs of `randi/teacher.sbatch`:
`bags` (`prepare_data.py --step pathology`: tumor tile bags with the blur filter) →
`targets` (array 0–9, one per CV repeat: `train_models.py --model pathology_mri_teacher --repeat r`) →
`merge` (`train_models.py --merge`, then `evaluate_models.py`, then `prepare_data.py --step student`,
which packages `outputs/student_inputs/`). The scores land in `outputs/results/`.

**3. Students** (from the folder holding `train_student.py`):

```bash
cd <PIPELINE_DIR>/10_student && mkdir -p logs
sbatch run_student.sbatch          # lam0_check, teacher_w05 (primary), path_only, teacher_fixed
sbatch run_student_cgrid.sbatch    # teacher_w05_cgrid
sbatch run_student_l1t1.sbatch     # teacher_l1_t1
sbatch run_student_novol.sbatch    # novol runs; needs student_inputs_novol (see Student runs)
```

Each run writes `student_runs/<run>/results.md` with the student's metrics, the same metrics for
the MRI baselines on the same lesions, and the paired student − HM-MRI differences. Then the
remaining comparisons (teacher environment, from `<TEACHER_RUN>`):

```bash
cd <TEACHER_RUN>
PYTHONPATH=src .venv/bin/python <PIPELINE_DIR>/analysis/paired_comparisons.py \
    --predictions outputs/predictions --student_runs <WORK_DIR>/student_runs \
    --out <WORK_DIR>/student_runs/paired_comparisons.md
```

If its `lam = 0` check is not near zero, the inputs have changed. After the no-volume runs, the
volume analyses:

```bash
PYTHONPATH=src .venv/bin/python <PIPELINE_DIR>/analysis/volume_analysis.py \
    --teacher_run . --student_runs <WORK_DIR>/student_runs \
    --out <WORK_DIR>/student_runs/volume_analysis.md
```

The volume regression uses the repeat-0 / fold-0 HM-MRI encoder features and patient-grouped
5-fold CV of a ridge regression on log volume; "border" is 3+4 vs 4+3 or higher among the lesions
graded 3+4 or higher.

**4. Tumor-level pathology analyses** (from `analysis/`): `sbatch run_probe.sh` (`grade_probe.py
--checks`, which also runs `paired_auc.py`) and `sbatch run_eda.sh` (`embed_eda.py`).

**5. Exploratory pathology baseline** (separate split; see Models and results): `python path_baseline.py`
from Yining's project root (`<TILING_DIR>/`), writing `labels/path_model/`.

### How the metrics are computed

- Out-of-fold probabilities are **averaged over the 10 CV repeats** for each lesion
  (`pcgrade.eval.cv.average_repeats`), then scored once.
- Endpoints: **AUC for ≥ 4+3 vs ≤ 3+4 (primary)**, AUC for GS ≥ 7 vs 6, and quadratic-weighted kappa
  (QWK) of the 4-class Gleason score; student reports also give the mean absolute error of the class.
- **95 % CIs: patient-level bootstrap**, 2,000 resamples, percentile intervals, seed 0
  (`pcgrade.eval.metrics.bootstrap_ci`): patients are resampled with replacement, keeping all of a
  patient's lesions together.
- **Model comparisons: paired patient-level bootstrap** of the difference (AUC or QWK) on the same
  lesions, with a 95 % CI and a one-sided bootstrap p-value for "model ≤ reference"
  (`paired_auc_difference`, `paired_qwk_difference`). The reference in `evaluate_models.py` is
  `mpmri_radiomics`.
- `evaluate_models.py` scores every model in `outputs/predictions/` on all lesions, and again on only
  the lesions that have pathology (the teacher's lesions), so all models are compared on the same set.
- Fixed seeds: CV repeats 0–9, bootstrap seed 0, `runtime.seed: 0` and `num_threads: 8` in
  `configs/paths.yaml`.

### Where each reported result comes from

| Result | Source on the cluster | Produced by |
|---|---|---|
| MRI baselines and teacher AUCs, both lesion sets | `<TEACHER_RUN>/outputs/results/results.md`, `results.csv` | `evaluate_models.py` |
| Results table: AUCs, weighted kappa and MAE with CIs for every model, both lesion sets | `<WORK_DIR>/student_runs/paired_comparisons.md` | `analysis/paired_comparisons.py` |
| Teacher − mpMRI paired differences | `<TEACHER_RUN>/outputs/results/results_paired.csv` | `evaluate_models.py` |
| Student and HM-MRI baseline metrics with CIs, per run | `<WORK_DIR>/student_runs/<run>/results.md` | `train_student.py` |
| Student − HM-MRI paired differences, all lesions and lesions with pathology | `<WORK_DIR>/student_runs/teacher_w05/results.md` | `train_student.py` |
| Student − size, teacher − HM-MRI and other paired differences | `<WORK_DIR>/student_runs/paired_comparisons.md` | `analysis/paired_comparisons.py` |
| Share of the teacher's gain recovered by the student | `<WORK_DIR>/student_runs/paired_comparisons.md` | `analysis/paired_comparisons.py` |
| λ / τ chosen per fold | `<WORK_DIR>/student_runs/teacher_w05/fold_choices.csv`; counts in `paired_comparisons.md` | `train_student.py`, `analysis/paired_comparisons.py` |
| Volume analyses: size carried by the HM-MRI features, AUCs incl. 3+4 vs 4+3, removing-volume differences | `<WORK_DIR>/student_runs/volume_analysis.md` (runs in `student_runs/novol_*`) | `make_inputs_novol.sh`, `run_student_novol.sbatch`, `analysis/volume_analysis.py` |
| Pathology vs tumor size, 140 tumors, leave-one-patient-out | `$B/reports/grade_probe_checks/` (`--out_dir` in `analysis/run_probe.sh`) | `grade_probe.py --checks`, `paired_auc.py` |
| Embedding UMAP and nearest-neighbour checks | `--out_dir` set in `analysis/run_eda.sh` | `embed_eda.py` |
| Fold counts | `fold_composition.csv` (this repository) | `fold_composition.py` |
| Lesion, slide and grade counts | `teacher_run/outputs/distillation/teacher_targets.csv`; QC records | – |

## Data locations

All on the cluster unless noted. Sizes and file counts: `DATA_MANIFEST.csv`
(`build_data_manifest.py` regenerates it). These contain patient data: do not copy them off the cluster
or into this repository.

| Step | What | Path |
|---|---|---|
| raw | MRI case files (.mat: MRI, HM-MRI signals, radiologist masks) | `<DATA_DIR>/HM-MRI_data` |
| raw | H&E whole-slide scans (.vsi) | `<DATA_DIR>/Histopathology_data` |
| raw | Label sheet: inventory of the prostatectomy image data (patients, tumors, Gleason, locations); input to `prepare_data.py` | `<PCGRADE_DIR>/data/inputs/label_sheet.xlsx` |
| 0a | Slide QC list (`qc_slides.txt`; identical copy in Yining's kit) and other QC records | `<WORK_DIR>/qc_slides.txt`, `<TILING_DIR>/labels/qc/` |
| 0b | Transcribed review forms (sheets `lesions`, `slides_regions`), with a backup copy | `<TILING_DIR>/Tumor Matching Pathology Report.xlsx`, `Tumor Matching Pathology Report.backup.xlsx` |
| 1 | v7 tiles: coordinates, summaries, debug images, TFRecords | `<TILING_DIR>/path_v7/` |
| 1 | Slides tiled and then set aside (10) | `<TILING_DIR>/path_v7_excluded/` |
| 1 | Slide tables given to the tiling jobs (text files) | `<TILING_DIR>/pathology_kit_v7/` |
| 2 | Tile sharpness scores | `$B/labels/sharpness/` |
| 3 | HistoEncoder embeddings, `<patient>/<slide>.npz` | `$B/features/256px_256um/` |
| 3 | HistoEncoder pretrained weights (public) | `$B/weights/hub/` |
| 3 | Slide lists given to the feature jobs (text files) | `$B/code/` |
| 4a | Manual QuPath outlines (GeoJSON), used by the pipeline | `$B/annotations/reviewed/` |
| 4a | One outline never finished; not used (slide not labelled) | `$B/annotations/reviewed_pending/` |
| – | Automatic outline drafts (abandoned approach; not used) | `$B/annotations/drafts/` |
| 4a | Slides confirmed tumor-free | `$B/annotations/no_tumor_slides.csv` |
| 4b | Outline check results | `$B/annotations/reviewed_check.csv` |
| 5 | Tile table (teacher input), per-tumor tile counts, label checks | `<TILING_DIR>/labels/{lesion_tiles.csv,lesion_summary.csv,checks.txt}` |
| 5 | Outline fixes applied at labelling time | `<TILING_DIR>/fixes.csv` |
| 5 | Outline decisions log, unassigned-outline template | `<TILING_DIR>/labels/{outline_decisions.md,unassigned_outlines.csv}` |
| – | Superseded per-slide tile labels (not used) | `$B/labels/v7/` |
| 6a | MRI cache, lesion table, MRI features | `data/` under the project root where `prepare_mri.sbatch` ran (Lam's run: `<PCGRADE_DIR>/data/`) |
| 6a | Tumor table and lesion → tumor matches used by the teacher; CV splits | `<TEACHER_RUN>/data/` |
| 6a, 6b | Copies used by the pathology-side scripts: lesions, tumors, matches, outline matches, slide orientation | `$B/labels/{lesions,tumors,lesion_tumor_matches,outline_tumor_matches,orientation_by_patient}.csv` |
| 7 | Corrections record (tumor IDs and reason), pre-correction backups | `$B/labels/gleason_corrections.csv`, `*.bak_20261114` |
| 8 | MRI-only and teacher out-of-fold predictions | `<TEACHER_RUN>/outputs/predictions/` |
| 8 | Model comparison tables | `<TEACHER_RUN>/outputs/results/` |
| 8 | Teacher targets and MRI encoder features per repeat | `<TEACHER_RUN>/outputs/distillation/` |
| 8 | Student inputs | `<TEACHER_RUN>/outputs/student_inputs/` |
| 9 | Pooled tumor features, lesion table | `$B/labels/tumor_features/` |
| 9b | Exploratory pathology baseline inputs and results (with its own folds) | `<TILING_DIR>/labels/{mri_path,path_model}/` |
| 10 | Student inputs without volume | `<WORK_DIR>/student_inputs_novol/` (made by `10_student/make_inputs_novol.sh`) |
| 10 | Student runs (predictions, fold choices, results; no model files) | `<WORK_DIR>/student_runs/` |
| analysis | Reports and figures | `$B/reports/` |
| logs | Slurm logs | `<WORK_DIR>/logs/`, `$B/code/logs/` |

## Settings used

- **Tile labels:** centre-and-corners rule of `05_tile_table/label_tiles.py` (see [Tile labels](#tile-labels));
  only `ok` tiles.
- **Lesions with pathology:** a lesion has pathology when its matched tumor has in-focus tumor tiles;
  the teacher code applies no minimum tile count.
- **Blur filter:** tiles with sharpness below 668 are left out of the tumor bags and pooled features
  (`configs/paths.yaml`: `pathology_min_sharpness: 668`).
- **Lesion matching** (`configs/matching.yaml`, frozen on 2026-10-18 after a perturbation simulation
  with leave-one-patient-out selection; that script is in Lam's repository, not here): cost weights
  ring 3, size 2, side 1, rank 1; confirmed (gold) matches fixed first, the rest paired by the
  Hungarian algorithm, lesions may stay unmatched; final tiers by cost margin, *high* ≥ 1.25,
  *likely* ≥ 0.5, otherwise *ambiguous*; training uses *gold*, *high* and *likely*. Result: 111 of
  115 MRI lesions matched.
- **Teacher on the cluster** (`configs/paths.yaml`, run with `PCGRADE_MACHINE=randi`): tile table
  `<TILING_DIR>/labels/lesion_tiles.csv`; sharpness `$B/labels/sharpness`; embeddings
  `$B/features/256px_256um`.
- `08_teacher_pcgrade` is Lam's `pcgrade` as run from `<TEACHER_RUN>`: identical to
  `<PCGRADE_DIR>/src` except the blur filter (`features/blur_filter.py`, `features/pathology_tiles.py`,
  one line in `scripts/prepare_data.py`).
- **Seeds:** CV repeats 0–9, bootstrap seed 0, `runtime.seed: 0`, `num_threads: 8`.

## Gleason corrections

Two tumors are recorded as 3+4 in the label sheet but are 4+3 on the slides and in the tile table
(transcription errors). Both are corrected to 4+3 automatically: `configs/labels.yaml` lists them
under `overrides`, and `prepare_data.py`'s `tumors` step (`pcgrade.labels.tumor_sheet.apply_overrides`)
replaces `gleason_score` for those tumors while keeping the sheet's value in `gleason_score_sheet`.
Rerunning `prepare_data.py` therefore reproduces the corrected labels; the label sheet itself is left
unchanged. To correct another tumor, add its tumor ID to `overrides` (the step stops if an ID is not
in the sheet).

The record of the two corrections (tumor IDs and reason) is kept on the cluster in
`$B/labels/gleason_corrections.csv`. The same fix was also applied by hand on 2026-11-14 to the
copies in `$B/labels/` used by the pathology-side scripts (`outline_matching.py`,
`tumor_features.py`); `archive/jacob/apply_gleason_corrections.py` reproduces that one-off step and
is not needed for the pipeline.

## Not part of the current pipeline

- `archive/jacob`: v5 tile extraction and patches, automatic outline drafts, the one-off blur patch,
  the superseded labelling run (`run_labels.sh`, `label_tiles.py`), and `apply_gleason_corrections.py`.
- `archive/yining`: v5 tiling kit, outline drafts and checks, an earlier student (`train_student.py`,
  `check_student.py`), `compare_with_report.py`, and the v7 kit's own HistoEncoder step
  (`features_v7/`: run on test slides only; the pipeline's embeddings come from step 3).
- `archive/lam_teacher_experiments`: earlier teacher experiments (archived 2026-11-12).
