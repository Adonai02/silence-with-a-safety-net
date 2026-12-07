"""H3: Integrated Gradients on the best network (representative seed), deletion test, channel shares,
one-line reasons for every test + external alarm.

Outputs: results/models/ig_test.npz (attributions, float16), results/metrics/explain.json,
         results/metrics/reasons.csv (event, split, decision, p, reason)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from alarmtriage import config as C
from alarmtriage import pipeline as PL
from alarmtriage.certify import tiers
from alarmtriage.explain import channel_share, deletion_test, integrated_gradients, load_net, one_line_reason
from alarmtriage.preprocess import model_input
from alarmtriage.sqi import FEATURES
from alarmtriage.train import SQIScaler


def decisions_for(model, seed, alpha_pref=(0.05, 0.10)):
    cert = pd.read_csv(C.METRICS / "certified.csv")
    for a in alpha_pref:
        c = cert[(cert.seed == seed) & (cert.alpha == a)].iloc[0]
        if bool(c.certified):
            return a, float(c["lambda"]), float(c.t_star)
    c = cert[(cert.seed == seed) & (cert.alpha == alpha_pref[-1])].iloc[0]
    return alpha_pref[-1], None, float(c.t_star)


def main():
    PL.guard_frozen(__file__)
    cs = PL.load_json(C.METRICS / "certify_summary.json")
    model, rep = cs["model"], cs["representative_seed"]
    net_model = model if model != "gbm_sqi" else "fcn_sqi"     # IG needs a network
    net_seed = rep if net_model == model else PL.representative_seed(net_model)
    dev = C.device()
    net, ck = load_net(C.MODELS / f"{net_model}_s{net_seed}.pt", dev)
    scaler = SQIScaler.from_state(ck["scaler"])
    v = np.load(C.PROC / "vtac.npz")
    fv = pd.read_parquet(C.PROC / "features_vtac.parquet")
    te = np.flatnonzero(v["split"] == "test")
    x8 = model_input(v["X11"][te], v["mask"][te])
    sqi = scaler.transform(fv.iloc[te]) if net_model == "fcn_sqi" else None
    print(f"IG on {net_model} seed {net_seed}: {len(te)} test alarms", flush=True)
    attr = integrated_gradients(net, x8, sqi, dev, n_steps=50)
    np.savez_compressed(C.MODELS / "ig_test.npz", attr=attr.astype(np.float16), event=v["event"][te],
                        model=net_model, seed=net_seed)
    d_top, d_rand = deletion_test(net, x8, sqi, attr, dev)
    w = wilcoxon(d_top, d_rand, alternative="greater")
    share = channel_share(attr)

    # decisions of the best model (rep seed) on test
    a_used, lam, ts = decisions_for(model, rep)
    g = PL.seed_frame(model, rep).set_index("event")
    p_te = g.loc[v["event"][te], "p"].values
    dec = tiers(p_te, lam, ts)
    y_te = v["y"][te]
    qf = (dec == "QUIET") & (y_te == 0)
    st = (dec == "SOUND") & (y_te == 1)
    pulse_share = share[:, 2:].sum(1)
    exp = {
        "net_model": net_model, "net_seed": int(net_seed), "alpha_used": a_used,
        "deletion_drop_top10": float(np.mean(d_top)), "deletion_drop_random10": float(np.mean(d_rand)),
        "deletion_wilcoxon_p": float(w.pvalue), "deletion_frac_top_gt_random": float(np.mean(d_top > d_rand)),
        "pulse_attr_share_quieted_false": float(pulse_share[qf].mean()) if qf.any() else None,
        "pulse_attr_share_sounded_true": float(pulse_share[st].mean()) if st.any() else None,
        "n_quieted_false": int(qf.sum()), "n_sounded_true": int(st.sum()),
        "channel_share_quieted_false": share[qf].mean(0).tolist() if qf.any() else None,
        "channel_share_sounded_true": share[st].mean(0).tolist() if st.any() else None,
        "channels": list(C.CHANNELS),
    }
    # pulse share among alarms where a pulse channel exists (fairer comparison)
    has_pulse = v["mask"][te][:, 2:].sum(1) > 0
    for nm, sel in (("quieted_false", qf), ("sounded_true", st)):
        s2 = sel & has_pulse
        exp[f"pulse_attr_share_{nm}_pulse_present"] = float(pulse_share[s2].mean()) if s2.any() else None
    print({k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in exp.items()}, flush=True)
    PL.save_json(exp, C.METRICS / "explain.json")

    # one-line reasons for test + external alarms (SHAP from B1 seed 0)
    sh = pd.read_parquet(C.MODELS / "shap_gbm_seed0.parquet")
    fe = pd.read_parquet(C.PROC / "features_cinc15.parquet")
    e = np.load(C.PROC / "cinc15_vt.npz")
    rows = []
    gall = PL.seed_frame(model, rep)
    for split, feats, names_arr, events in (("test", fv, v["names"], v["event"]), ("external", fe, e["names"], e["event"])):
        idx = np.flatnonzero(np.isin(feats.split.values, [split]))
        shs = sh[sh.split == split].set_index("event")
        gp = gall[gall.split == split].set_index("event")
        p = gp.loc[events[idx], "p"].values
        d = tiers(p, lam, ts)
        for j, i in enumerate(idx):
            ev = events[i]
            fr = feats.iloc[i][FEATURES].to_dict()
            sr = shs.loc[ev, FEATURES].to_dict()
            rows.append({"event": ev, "split": split, "p": float(p[j]), "decision": d[j],
                         "reason": one_line_reason(fr, sr, list(names_arr[i]), d[j])})
    rs = pd.DataFrame(rows)
    rs.to_csv(C.METRICS / "reasons.csv", index=False)
    print(rs.groupby("decision").head(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
