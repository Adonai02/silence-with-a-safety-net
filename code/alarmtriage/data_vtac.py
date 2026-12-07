"""VTaC v1.1 event table: labels + official benchmark split."""
from __future__ import annotations

import pandas as pd

from . import config as C


def events() -> pd.DataFrame:
    lab = pd.read_csv(C.RAW_VTAC / "event_labels.csv")
    spl = pd.read_csv(C.RAW_VTAC / "benchmark_data_split.csv")
    df = spl.merge(lab, on=["record", "event"], how="inner", validate="one_to_one")
    df["y"] = df["decision"].astype(str).str.lower().eq("true").astype(int)
    df["path"] = [str(C.RAW_VTAC / "annotated_waveforms" / r / e) for r, e in zip(df.record, df.event)]
    return df[["record", "event", "split", "y", "path"]].reset_index(drop=True)


def per_annotator() -> pd.DataFrame | None:
    f = C.RAW_VTAC / "event_label_per_annotator.csv"
    if not f.exists():
        return None
    return pd.read_csv(f)
