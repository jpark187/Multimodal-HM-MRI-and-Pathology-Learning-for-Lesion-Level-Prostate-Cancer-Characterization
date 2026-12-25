"""Gleason score targets: parse patterns, build the ordinal score class and the binary endpoints.

The model target is the Gleason score as an ordered pattern pair, high scores merged (small cohort):
    0: <=6 (3+3)   1: 3+4   2: 4+3   3: >=8 (4+4, 3+5, 5+3, 9, 10)
3+4 and 4+3 are kept apart (same sum, different prognosis). The tertiary pattern is recorded but not
used in the target. ISUP grade group is derived only for comparison with the literature.
"""
from __future__ import annotations

import math
import re

import pandas as pd

SCORE_CLASSES = ["<=6", "3+4", "4+3", ">=8"]
NUM_SCORE_CLASSES = len(SCORE_CLASSES)

_PAIR = re.compile(r"^\s*([1-5])\s*\+\s*([1-5])")


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() in ("", "nan", "unset")


def parse_pair(value) -> tuple[int, int] | None:
    """'3+4', '3 + 4 = 7', '3+4=7 (tertiary 5)' -> (3, 4). A bare sum ('7') is ambiguous -> None."""
    if _is_missing(value):
        return None
    m = _PAIR.match(str(value))
    return (int(m.group(1)), int(m.group(2))) if m else None


def patterns(primary, secondary, score=None) -> tuple[int, int] | None:
    """Primary/secondary from separate columns, else from a 'p+s' score string. Checks the sum if given."""
    if not (_is_missing(primary) or _is_missing(secondary)):
        pair = (int(float(primary)), int(float(secondary)))
    else:
        pair = parse_pair(score)
    if pair is None:
        return None
    if not all(1 <= p <= 5 for p in pair):
        raise ValueError(f"Gleason pattern out of range: {pair}")
    if not _is_missing(score) and parse_pair(score) is None:
        total = int(float(score))
        if total != sum(pair):
            raise ValueError(f"Gleason sum {total} != {pair[0]}+{pair[1]}")
    return pair


def score_class(primary: int, secondary: int) -> int:
    """Ordinal class index 0..3 (see SCORE_CLASSES)."""
    s = primary + secondary
    if s <= 6:
        return 0
    if s == 7:
        return 1 if primary <= 3 else 2
    return 3


def grade_group(primary: int, secondary: int) -> int:
    """ISUP 2014 grade group (derived, comparison only)."""
    s = primary + secondary
    if s <= 6:
        return 1
    if s == 7:
        return 2 if primary <= 3 else 3
    return 4 if s == 8 else 5


def add_targets(df: pd.DataFrame, primary_col: str = "gleason_primary",
                secondary_col: str = "gleason_secondary", score_col: str = "gleason_score") -> pd.DataFrame:
    """Adds gs_primary, gs_secondary, gs_sum, gs_pair, gs_class, gs_ge7, gs_ge4p3, gg_derived.
    Rows without a usable pattern pair get NaN targets (kept, never guessed)."""
    out = df.copy()
    rows = []
    for _, r in out.iterrows():
        pair = patterns(r.get(primary_col), r.get(secondary_col), r.get(score_col))
        if pair is None:
            rows.append(dict.fromkeys(["gs_primary", "gs_secondary", "gs_sum", "gs_pair", "gs_class",
                                       "gs_ge7", "gs_ge4p3", "gg_derived"]))
            continue
        p, s = pair
        c = score_class(p, s)
        rows.append({"gs_primary": p, "gs_secondary": s, "gs_sum": p + s, "gs_pair": f"{p}+{s}",
                     "gs_class": c, "gs_ge7": int(p + s >= 7), "gs_ge4p3": int(c >= 2),
                     "gg_derived": grade_group(p, s)})
    t = pd.DataFrame(rows, index=out.index)
    for col in ["gs_primary", "gs_secondary", "gs_sum", "gs_class", "gs_ge7", "gs_ge4p3", "gg_derived"]:
        t[col] = t[col].astype("Int64")
    return pd.concat([out, t], axis=1)
