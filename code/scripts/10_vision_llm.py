"""Stretch (plan/code/PLAN.md §11, H4): a general open vision-language model reads each VTaC test strip.

    uv run python scripts/10_vision_llm.py run [--limit N]   # render + query (local Ollama, cached, resumable)
    uv run python scripts/10_vision_llm.py score             # metrics + fig_vision_llm + E6 quotes
    uv run python scripts/10_vision_llm.py figure            # redraw fig_vision_llm only (09_summary.py does this too)

Outputs: results/vision_llm/{strips,responses}/, results/vision_llm/meta.json,
         results/metrics/vision_llm.json, results/figures/{pdf,png}/fig_vision_llm.*
Neither step touches the frozen v1 outputs; 09_summary.py picks up metrics/vision_llm.json (FROZEN v2).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alarmtriage import vision_llm as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "score", "figure"])
    ap.add_argument("--limit", type=int, default=None, help="query only the first N alarms of the fixed random order")
    ap.add_argument("--allow-partial", action="store_true", help="score even if some replies are missing (never for a freeze)")
    a = ap.parse_args()
    if a.step == "run":
        V.run(limit=a.limit, log=lambda s: print(s, flush=True))
    elif a.step == "score":
        from alarmtriage import vision_score
        vision_score.score(allow_partial=a.allow_partial)
    else:   # redraw fig_vision_llm from the frozen numbers (no re-query, no re-timing)
        from alarmtriage import vision_score
        vision_score.figure()


if __name__ == "__main__":
    main()
