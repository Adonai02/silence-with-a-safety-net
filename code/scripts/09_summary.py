"""Regenerate all figures from saved predictions/metrics and write summary.json + numbers.tex.

  uv run python scripts/09_summary.py                  # draft (numbers.tex macros print TBD)
  uv run python scripts/09_summary.py --freeze v1      # RESULTS FROZEN v1 (real values in numbers.tex)
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from alarmtriage import config as C
from alarmtriage import figures as F
from alarmtriage import pipeline as PL
from alarmtriage.summary import write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", default=None, help="version label, e.g. v1")
    ap.add_argument("--force", action="store_true", help="allow overwriting a frozen summary.json with a draft")
    a = ap.parse_args()
    prev = C.RESULTS / "summary.json"
    if prev.exists() and not a.freeze and not a.force:
        old = PL.load_json(prev)
        if old.get("frozen_at"):
            raise SystemExit(f"results/summary.json is FROZEN ({old.get('version')}, {old['frozen_at']}); a draft run "
                             "would overwrite it. Use --freeze <version> for a new frozen version, or --force.")
    vis_f = C.METRICS / "vision_llm.json"
    if a.freeze and vis_f.exists():
        vis = PL.load_json(vis_f)
        if vis.get("n_missing") or vis.get("n_events") != (PL.load_json(C.METRICS / "data_counts.json")
                                                           .get("vtac", {}).get("split", {}).get("test")):
            raise SystemExit(f"metrics/vision_llm.json is partial (n_missing={vis.get('n_missing')}, "
                             f"n_events={vis.get('n_events')}); finish `10_vision_llm.py run` and `score` before freezing.")
    cs = PL.load_json(C.METRICS / "certify_summary.json")
    model, rep = cs["model"], cs["representative_seed"]
    cert = pd.read_csv(C.METRICS / "certified.csv")
    F.fig_roc(model, rep)
    F.fig_tradeoff(model, rep, cert)
    F.fig_certify_alpha(cert)
    if (C.METRICS / "samplesize.csv").exists():
        F.fig_samplesize(pd.read_csv(C.METRICS / "samplesize.csv"))
    F.fig_validity(PL.load_json(C.METRICS / "validity.json"))
    if (C.METRICS / "external.csv").exists():
        es = PL.load_json(C.METRICS / "external_summary.json")
        F.fig_external(pd.read_csv(C.METRICS / "external.csv"), cert, model, rep, es["alpha_used"])
    if (C.METRICS / "explain.json").exists():
        F.fig_channel_attribution(PL.load_json(C.METRICS / "explain.json"))
    if vis_f.exists():
        from alarmtriage import vision_score
        vision_score.figure(PL.load_json(vis_f))
    s = write(version=a.freeze or "draft", frozen=bool(a.freeze))
    print(json.dumps(s["hypotheses"], indent=1, default=str))
    print(f"summary.json written (version {s['version']})")


if __name__ == "__main__":
    main()
