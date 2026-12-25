#!/bin/bash
# make_inputs_novol.sh - build student_inputs_novol: the student inputs with lesion volume removed.
#
# Makes a linked copy of the teacher run's student_inputs (every file is a link to the original, so it
# takes almost no space) and replaces lesions.csv with a version where volume_ml = 1.0 for every
# lesion, so lesion size carries no information. run_student_novol.sbatch then trains on it.
#
# Usage on the cluster:  bash make_inputs_novol.sh
#
# Two files are replaced (the rest stay links to the original):
#   lesions.csv                  volume_ml = 1.0 for every lesion
#   hmmri_encoder_features.npz   the volume_ml column of every feature array set to 1.0
# Both are needed: the student reads lesion volume from the encoder features, so changing
# lesions.csv alone does not remove it. This matches the commands run on 2026-11-28.
set -euo pipefail
T=${T:-<TEACHER_RUN>}
S=${S:-$T/outputs/student_inputs}
NV=${NV:-<WORK_DIR>/student_inputs_novol}
PY=${PY:-$T/.venv/bin/python}

[ -f "$S/lesions.csv" ] || { echo "Student inputs not found: $S"; exit 1; }
case "$NV" in */student_inputs_novol) ;; *) echo "Refusing to delete unexpected path: $NV"; exit 1;; esac

rm -rf "$NV"
cp -as "$S" "$NV"          # linked copy of the whole folder
rm "$NV/lesions.csv"       # removes only the link; the original stays untouched

"$PY" - "$S/lesions.csv" "$NV/lesions.csv" << 'EOF'
import sys
import pandas as pd
src, dst = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
print("lesions:", len(d), "| volume_ml before:", d.volume_ml.describe()[["min", "50%", "max"]].round(3).to_dict())
d["volume_ml"] = 1.0
d.to_csv(dst, index=False)
print("written with volume_ml = 1.0 for every lesion ->", dst)
EOF

rm "$NV/hmmri_encoder_features.npz"   # removes only the link
"$PY" - "$S/hmmri_encoder_features.npz" "$NV/hmmri_encoder_features.npz" << 'EOF'
import sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]
z = dict(np.load(src, allow_pickle=True))
names_key = next((k for k, v in z.items() if getattr(v, "ndim", 0) == 1 and v.dtype.kind in "OU"
                  and "volume_ml" in list(v)), None)
if names_key is None:
    sys.exit("No array of column names containing 'volume_ml' in " + src)
names = list(z[names_key]); j = names.index("volume_ml")
changed = []
for k, v in z.items():
    if getattr(v, "dtype", None) is not None and v.dtype.kind == "f" and v.ndim >= 2 and v.shape[-1] == len(names):
        v = v.copy(); v[..., j] = 1.0; z[k] = v; changed.append(k)
if not changed:
    sys.exit("No feature array with one column per name; nothing written.")
np.savez(dst, **z)
print(f"volume_ml (column {j} of {len(names)}) set to 1.0 in {changed} ->", dst)
EOF
