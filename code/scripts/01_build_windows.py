"""Build 10 s / 11 s model windows (+ story strips for test/external) and verify data counts.

Outputs (data/processed/):
  vtac.npz        X11 (N,4,2750) filtered physical, X10raw (N,4,2500), mask, y, split, record, event, names, units
  vtac_story.npz  story (n_test,4,7500) filtered physical, event, names, units   (test split only; plots only)
  cinc15_vt.npz   same fields as vtac.npz (split = 'external') + story
results/metrics/data_counts.json, results/figures/png/qa_random6.png
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from alarmtriage import config as C
from alarmtriage import pipeline as PL
from alarmtriage import data_cinc15, data_vtac
from alarmtriage.preprocess import process_record


def _job(args):
    path, story = args
    try:
        return process_record(path, story=story), None
    except Exception as e:  # noqa: BLE001
        return None, f"{path}: {e!r}"


def build(df, story_mask, workers=10):
    jobs = list(zip(df.path, story_mask))
    with ProcessPoolExecutor(workers) as ex:
        outs = list(ex.map(_job, jobs, chunksize=16))
    errs = [e for _, e in outs if e]
    if errs:
        print(f"{len(errs)} records failed, e.g. {errs[:3]}", flush=True)
        raise SystemExit(1)
    recs = [o for o, _ in outs]
    arrays = {
        "X11": np.stack([r["X11"] for r in recs]),
        "X10raw": np.stack([r["X10raw"] for r in recs]),
        "mask": np.stack([r["mask"] for r in recs]),
        "long_gap": np.stack([r["long_gap"] for r in recs]),
        "names": np.array([r["names"] for r in recs], dtype="U8"),
        "units": np.array([r["units"] for r in recs], dtype="U8"),
        "y": df.y.to_numpy(np.int8),
        "split": df.split.to_numpy("U8"),
        "record": df.record.to_numpy("U16"),
        "event": df.event.to_numpy("U24"),
    }
    story = [r.get("story") for r in recs]
    return arrays, story


def qa_plot(arr, story_arr, story_idx, out):
    rng = np.random.default_rng(0)
    pick = rng.choice(len(story_idx), 6, replace=False)
    fig, axes = plt.subplots(6, 1, figsize=(11, 12), sharex=True)
    t = np.arange(-C.STORY_PRE, C.STORY_POST) / C.FS
    for ax, k in zip(axes, pick):
        i = story_idx[k]
        st = story_arr[k]
        for c, col in zip(range(4), (C.COL_ECG, "gray", C.COL_ABP, C.COL_PPG)):
            if arr["mask"][i, c] == 0:
                continue
            s = st[c]
            s = (s - np.nanmean(s)) / (np.nanstd(s) + 1e-6)
            ax.plot(t, s - 4 * c, color=col, lw=0.5)
        ax.axvline(0, color="red", lw=1)
        ax.axvspan(-10, 0, color="0.9", zorder=-1)
        ax.set_yticks([])
        ax.set_title(f"{arr['event'][i]}  label={'TRUE' if arr['y'][i] else 'FALSE'}  "
                     f"ch={'/'.join(n for n in arr['names'][i] if n)}", fontsize=8, loc="left")
    axes[-1].set_xlabel("seconds from monitor VT alarm (red line); gray = 10 s model input")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    PL.guard_frozen(__file__)
    counts = {}
    # ---------------- VTaC
    df = data_vtac.events()
    sp = df.split.value_counts().to_dict()
    counts["vtac"] = {
        "n_events": len(df), "n_records": int(df.record.nunique()),
        "split": {k: int(v) for k, v in sp.items()},
        "n_true": int(df.y.sum()),
        "n_true_by_split": {k: int(v) for k, v in df.groupby("split").y.sum().items()},
        "records_in_multiple_splits": int((df.groupby("record").split.nunique() > 1).sum()),
    }
    print(json.dumps(counts["vtac"], indent=1), flush=True)
    ok = (len(df) == 5037 and sp.get("train") == 4060 and sp.get("val") == 495 and sp.get("test") == 482
          and df.y.sum() == 1441 and counts["vtac"]["n_true_by_split"].get("test") == 137
          and counts["vtac"]["records_in_multiple_splits"] == 0)
    if not ok:
        print("VTaC COUNT CHECK FAILED", flush=True)
        sys.exit(1)
    story_mask = (df.split == "test").to_numpy()
    arr, story = build(df, story_mask)
    np.savez_compressed(C.PROC / "vtac.npz", **arr)
    sidx = np.flatnonzero(story_mask)
    st = np.stack([story[i] for i in sidx]).astype(np.float32)
    np.savez_compressed(C.PROC / "vtac_story.npz", story=st, event=arr["event"][sidx],
                        idx=sidx, names=arr["names"][sidx], units=arr["units"][sidx])
    counts["vtac"]["channel_presence"] = dict(zip(C.CHANNELS, arr["mask"].mean(0).round(3).tolist()))
    qa_plot(arr, st, sidx, C.FIG_PNG / "qa_random6.png")
    print("VTaC windows saved", arr["X11"].shape, flush=True)

    # ---------------- Challenge 2015 VT
    dc = data_cinc15.events()
    arr2, story2 = build(dc, np.ones(len(dc), bool))
    arr2["story"] = np.stack(story2).astype(np.float32)
    np.savez_compressed(C.PROC / "cinc15_vt.npz", **arr2)
    counts["cinc15_vt"] = {"n": len(dc), "n_true": int(dc.y.sum()),
                           "channel_presence": dict(zip(C.CHANNELS, arr2["mask"].mean(0).round(3).tolist()))}
    qa_plot(arr2, arr2["story"], np.arange(len(dc)), C.FIG_PNG / "qa_random6_cinc15.png")
    print("Challenge 2015 windows saved", arr2["X11"].shape, flush=True)
    (C.METRICS / "data_counts.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
