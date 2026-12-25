#!/bin/bash
# setup_env.sh — one-time environment setup (run on the the cluster LOGIN node: needs internet)
#
#   bash setup_env.sh wsi <prefix>   # Stage 2 (tiling):   Bio-Formats + OpenCV + crc32c
#   bash setup_env.sh he  <prefix>   # Stage 3 (features): HistoEncoder + PyTorch (GPU)
#
# <prefix> = Miniconda location, e.g. <TILING_DIR>/miniconda3
# Already have 'wsi' from v5/v6?  Only needed:  conda activate wsi && pip install crc32c
set -e
WHICH="$1"; PREFIX="$2"
[ -n "$WHICH" ] && [ -n "$PREFIX" ] || { sed -n '2,9p' "$0"; exit 1; }

unset PYTHONPATH
export TMPDIR="$(dirname "$PREFIX")/tmp"; mkdir -p "$TMPDIR"     # /tmp is not executable on the cluster
if [ ! -x "$PREFIX/bin/conda" ]; then
  wget -q -O "$TMPDIR/miniconda.sh" https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
  bash "$TMPDIR/miniconda.sh" -b -p "$PREFIX"
fi
source "$PREFIX/bin/activate"

if [ "$WHICH" == "wsi" ]; then
  conda create -y -n wsi --override-channels -c conda-forge \
    python=3.9 openjdk=11 "numpy<2" cython pillow scikit-image scipy opencv pip
  conda activate wsi
  export JAVA_HOME="$CONDA_PREFIX/lib/jvm"
  pip install --no-build-isolation python-javabridge
  pip install python-bioformats crc32c
  python -c "import javabridge, bioformats, cv2, scipy, crc32c; print('wsi environment OK')"

elif [ "$WHICH" == "he" ]; then
  # HistoEncoder needs torch 2.x + torchvision 0.15.x + timm <0.6 (installed by pip below)
  conda create -y -n he --override-channels -c conda-forge python=3.10 pip
  conda activate he
  pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
  pip install "numpy<2" histoencoder opencv-python-headless
  # downloads the model weights once (~100-300 MB) into ~/.cache/torch so GPU nodes don't need internet
  python -c "import histoencoder.functional as F; F.create_encoder('prostate_small'); print('HistoEncoder OK')"
else
  echo "first argument must be wsi or he"; exit 1
fi
