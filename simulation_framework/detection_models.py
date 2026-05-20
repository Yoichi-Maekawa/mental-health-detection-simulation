"""Detection model implementations."""

import numpy as np
import pandas as pd


def run_ma(df, dfp, sens, ppv, check_days, seed=999):
    """Stress-check model."""
    rng = np.random.default_rng(seed)
    rows = []
    fired = set()
    for check_day in check_days:
        ill = df[(df.day == check_day) & df.ph.isin(["active", "severe"])]["wid"].unique()
        detected = [w for w in ill if rng.random() < sens and w not in fired]
        n_false_positive = (
            max(0, int(round(len(detected) / ppv)) - len(detected))
            if ppv > 0 and detected
            else 0
        )
        healthy = [w for w in dfp.wid if w not in ill and w not in fired]
        false_positive = (
            list(rng.choice(healthy, size=min(n_false_positive, len(healthy)), replace=False))
            if n_false_positive > 0
            else []
        )
        for wid in detected:
            if wid not in fired:
                rows.append({"wid": wid, "dd": check_day, "tp": True, "d2o": np.nan})
                fired.add(wid)
        for wid in false_positive:
            if wid not in fired:
                rows.append({"wid": wid, "dd": check_day, "tp": False, "d2o": np.nan})
                fired.add(wid)
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["wid", "dd", "tp", "d2o"])


def run_mb(df, dfp, consec=7):
    """Inaction-only model."""
    onset_map = dfp.set_index("wid")["ho"].to_dict()
    rows = []
    for wid, g in df.groupby("wid"):
        g2 = g.sort_values("day")
        streak = 0
        fired = False
        for _, row in g2.iterrows():
            streak = streak + 1 if row["inact"] else 0
            if streak >= consec and not fired:
                tp = bool(onset_map.get(wid, False)) and row["ph"] in ["active", "severe", "recovery"]
                rows.append({"wid": wid, "dd": row["day"], "tp": tp, "d2o": row["d2o"]})
                fired = True
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["wid", "dd", "tp", "d2o"])


def _run_mc_with_flag(df, dfp, sf_col, sfd=7, ct=0.45, ci=5):
    onset_map = dfp.set_index("wid")["ho"].to_dict()
    rows = []
    for wid, g in df.groupby("wid"):
        g2 = g.sort_values("day").reset_index(drop=True)
        sf = g2[sf_col].values
        comp = g2["comp"].values
        inact = g2["inact"].values
        phase = g2["ph"].values
        d2o = g2["d2o"].values
        days = g2["day"].values
        l1 = False
        l2 = False
        step_streak = 0
        inact_streak = 0
        for i in range(len(sf)):
            step_streak = step_streak + 1 if sf[i] == 1 else 0
            above_comp = (not np.isnan(comp[i])) and comp[i] >= ct
            if (step_streak >= sfd or above_comp) and not l1:
                rows.append(
                    {
                        "wid": wid,
                        "dd": days[i],
                        "tp": bool(onset_map.get(wid, False)),
                        "lv": 1,
                        "d2o": d2o[i],
                        "ph_fire": phase[i],
                    }
                )
                l1 = True

            if l1 and not l2:
                inact_streak = inact_streak + 1 if inact[i] else 0
                if inact_streak >= ci:
                    tp_l2 = bool(onset_map.get(wid, False)) and phase[i] in [
                        "active",
                        "severe",
                        "recovery",
                    ]
                    rows.append(
                        {
                            "wid": wid,
                            "dd": days[i],
                            "tp": tp_l2,
                            "lv": 2,
                            "d2o": d2o[i],
                            "ph_fire": phase[i],
                        }
                    )
                    l2 = True
    cols = ["wid", "dd", "tp", "lv", "d2o", "ph_fire"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def run_mc(df, dfp, sfd=7, ct=0.45, ci=5):
    """Composite model using personal-baseline step flags."""
    return _run_mc_with_flag(df, dfp, "sf", sfd=sfd, ct=ct, ci=ci)


def run_mc_v5(df, dfp, sfd=7, ct=0.45, ci=5):
    """Composite model using the two-layer merged step flag when available."""
    sf_col = "sf_merged" if "sf_merged" in df.columns else "sf"
    return _run_mc_with_flag(df, dfp, sf_col, sfd=sfd, ct=ct, ci=ci)
