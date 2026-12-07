"""Download VTaC v1.1 (labelled events only) and Challenge 2015 VT records.

Usage:  uv run python scripts/00_download.py [--only vtac|cinc]
Resumable; re-run until it reports 0 failures.
"""
from __future__ import annotations

import argparse
import sys

from alarmtriage import config as C
from alarmtriage.download import download, get_text, parse_manifest

VTAC_EXTRA = {"event_labels.csv", "event_label_per_annotator.csv", "benchmark_data_split.csv", "RECORDS", "LICENSE.txt"}


def vtac() -> int:
    man = parse_manifest(get_text(C.VTAC_URL + "SHA256SUMS.txt"))
    keep = [(s, p) for s, p in man if p.startswith("annotated_waveforms/") or p in VTAC_EXTRA]
    n_hea = sum(p.endswith(".hea") for _, p in keep)
    print(f"VTaC manifest: {len(keep)} files to fetch ({n_hea} labelled event records)", flush=True)
    failed = download(C.VTAC_URL, keep, C.RAW_VTAC, workers=16, printer=lambda s: print(s, flush=True))
    return len(failed)


def cinc() -> int:
    man = parse_manifest(get_text(C.CINC_URL + "SHA256SUMS"))
    keep = [(s, p) for s, p in man if p.startswith("v") or p in {"RECORDS", "ALARMS"}]
    print(f"Challenge 2015 manifest: {len(keep)} files (VT records only)", flush=True)
    failed = download(C.CINC_URL, keep, C.RAW_CINC, workers=8, progress_every=100, printer=lambda s: print(s, flush=True))
    return len(failed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["vtac", "cinc"])
    a = ap.parse_args()
    nfail = 0
    if a.only in (None, "cinc"):
        nfail += cinc()
    if a.only in (None, "vtac"):
        nfail += vtac()
    print(f"DONE: {nfail} failed files" + ("" if nfail == 0 else " -> re-run to resume"), flush=True)
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
