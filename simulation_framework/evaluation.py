"""Evaluation metrics."""

from config import STRESS_CHECK_DAY


def calc(alt, n_onset, lv=None):
    """Calculate sensitivity, PPV, F1, alert count, and lead-time metrics."""
    empty = dict(
        s=0,
        pv=0,
        f=0,
        ntp=0,
        na=0,
        lead_annual=None,
        lead_inaction=None,
        pct_before_inaction=None,
    )
    if len(alt) == 0:
        return empty

    d = alt.copy()
    if lv is not None and "lv" in d.columns:
        d = d[d.lv == lv]
    if len(d) == 0:
        return empty

    d = d.sort_values("dd").groupby("wid").first().reset_index()
    n_alerts = len(d)
    n_true_positive = int(d.tp.sum())
    sensitivity = n_true_positive / n_onset if n_onset > 0 else 0
    ppv = n_true_positive / n_alerts if n_alerts > 0 else 0
    f1 = 2 * sensitivity * ppv / (sensitivity + ppv) if sensitivity + ppv > 0 else 0

    tp_df = d[d.tp == True]
    lead_annual = float((STRESS_CHECK_DAY - tp_df.dd).mean()) if len(tp_df) > 0 else None
    lead_inaction = None
    pct_before_inaction = None
    if "d2o" in d.columns and len(tp_df) > 0:
        d2o = tp_df.d2o.dropna()
        if len(d2o) > 0:
            lead_inaction = float(d2o.mean())
            pct_before_inaction = float((d2o > 0).mean())

    return dict(
        s=sensitivity,
        pv=ppv,
        f=f1,
        ntp=n_true_positive,
        na=n_alerts,
        lead_annual=lead_annual,
        lead_inaction=lead_inaction,
        pct_before_inaction=pct_before_inaction,
    )

