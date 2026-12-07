"""PhysioNet/CinC Challenge 2015 VT alarms (external 'new hospital' set).

Labels: the ALARMS file (record, alarm type, 1 = true alarm); cross-checked with the
'#True alarm' / '#False alarm' comment in each .hea header.
"""
from __future__ import annotations

import pandas as pd
import wfdb

from . import config as C


def events(check_headers: bool = True) -> pd.DataFrame:
    al = pd.read_csv(C.RAW_CINC / "ALARMS", header=None, names=["record", "alarm", "y"])
    al = al[al.record.str.startswith("v")].reset_index(drop=True)
    al["path"] = [str(C.RAW_CINC / r) for r in al.record]
    if check_headers:
        for r, y, p in zip(al.record, al.y, al.path):
            com = " ".join(wfdb.rdheader(p).comments).lower()
            hdr_y = 1 if "true alarm" in com else 0 if "false alarm" in com else None
            if hdr_y is not None and hdr_y != y:
                raise ValueError(f"label mismatch for {r}: ALARMS={y} header={hdr_y}")
    al["event"] = al["record"]
    al["split"] = "external"
    return al[["record", "event", "split", "y", "path"]]
