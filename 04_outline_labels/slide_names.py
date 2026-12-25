"""
slide_names.py - one standard form for slide names.

QuPath exports and the tiling summaries name the same slide differently
('SXX-XXXXX C9-1_01.vsi - 20x.geojson' vs 'SXX-XXXXX_C9-1_01'). slide_key turns both into the same
key so they can be matched. Used by prepare_reviewed.py.

Moved unchanged from the earlier labelling script (archive/jacob/label_tiles.py).
"""
import re
from pathlib import Path


def slide_key(name):
    """Normalise QuPath / file names: 'SXX-XXXXX C9-1_01.vsi - 20x' -> 'sxx-xxxxx_c9-1_01'."""
    s = Path(str(name)).name
    s = re.sub(r"\.geojson$", "", s, flags=re.I)
    s = re.sub(r"(\.vsi)?[\s_]*-[\s_]*\d+x$", "", s, flags=re.I)
    s = re.sub(r"_vsi$|\.vsi$", "", s, flags=re.I)
    return re.sub(r"\s+", "_", s).lower()
