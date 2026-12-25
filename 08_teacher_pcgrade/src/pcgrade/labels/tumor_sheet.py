"""Read the pathology tumor sheet into a clean tumor table with Gleason score targets."""
from __future__ import annotations

import pandas as pd

from pcgrade.labels.gleason import add_targets


def patient_id_from_case_id(case_id: str, prefixes: dict[str, str]) -> str:
    """'<case_id>' -> '<patient_id>' using the configured protocol prefixes."""
    head, _, num = str(case_id).strip().rpartition("-")
    if head not in prefixes:
        raise ValueError(f"unknown case id prefix in {case_id!r}")
    return f"{prefixes[head]}_<patient>{int(num):03d}"


def apply_overrides(df: pd.DataFrame, overrides: dict[str, str]) -> pd.DataFrame:
    """Replace `gleason_score` for the listed path_tumor_ids; the sheet value is kept in `gleason_score_sheet`.
    An id that is not in the table is an error."""
    missing = sorted(set(overrides) - set(df.path_tumor_id))
    if missing:
        raise ValueError(f"label override for unknown tumors {missing}")
    out = df.copy()
    out["gleason_score_sheet"] = out.gleason_score
    replace = out.path_tumor_id.isin(overrides)
    out.loc[replace, "gleason_score"] = out.loc[replace, "path_tumor_id"].map(overrides)
    return out


def read_tumor_sheet(cfg: dict, path) -> pd.DataFrame:
    """One row per pathology tumor of the sheet at `path`: patient_id, path_tumor_no, path_tumor_id, stage, dominant, gs_* targets.
    Pattern pairs listed under `overrides` in the label config replace the sheet value."""
    c = cfg["columns"]
    raw = pd.read_excel(path, sheet_name=cfg["sheet"], dtype=str)
    raw.columns = [str(x).strip() for x in raw.columns]
    raw = raw.dropna(subset=[c["case_id"], c["gleason_pair"]])
    df = pd.DataFrame({
        "patient_id": [patient_id_from_case_id(x, cfg["case_id_prefix"]) for x in raw[c["case_id"]]],
        "path_tumor_no": raw[c["tumor_no"]].astype(int).values,
        "gleason_score": raw[c["gleason_pair"]].str.strip().values,
        "gleason_sum": raw[c["gleason_sum"]].astype(int).values,
        "stage": raw[c["stage"]].values,
        "dominant": raw[c["dominant"]].str.strip().str.lower().eq("true").values,
    })
    if c.get("location") in raw.columns:
        df["path_location"] = raw[c["location"]].fillna("").str.strip().values
    if c.get("dim") in raw.columns:
        dims = raw[c["dim"]].fillna("").str.findall(r"\d+(?:\.\d+)?").map(lambda v: sorted(map(float, v), reverse=True))
        df["dim_cm"] = raw[c["dim"]].fillna("").str.strip().values
        df["dim_max_cm"] = [d[0] if d else float("nan") for d in dims]
        df["dim_min_cm"] = [d[-1] if d else float("nan") for d in dims]
    df["path_tumor_id"] = df.patient_id + "_t" + df.path_tumor_no.astype(str)
    df = apply_overrides(df, cfg.get("overrides") or {})
    df = add_targets(df, primary_col="_none", secondary_col="_none", score_col="gleason_score")
    bad = df.gs_sum.astype(float) != df.gleason_sum
    if bad.any():
        raise ValueError(f"pattern pair and total disagree for {df.loc[bad, 'path_tumor_id'].tolist()}")
    return df.sort_values(["patient_id", "path_tumor_no"]).reset_index(drop=True)


def compare_with_gold(tumors: pd.DataFrame, gold: pd.DataFrame) -> pd.DataFrame:
    """Rows where the gold labels and the sheet disagree on the pattern pair (empty = consistent)."""
    g = add_targets(gold.rename(columns={"patient": "patient_id"}))
    g["path_tumor_no"] = g.path_tumor_no.astype(int)
    m = g.merge(tumors, on=["patient_id", "path_tumor_no"], how="left", suffixes=("_gold", ""))
    return m.loc[m.gs_pair_gold != m.gs_pair, ["patient_id", "path_tumor_no", "gs_pair_gold", "gs_pair"]]

