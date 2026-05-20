"""Notebook Cell 4: main v4/v5 comparison execution."""

import time
import warnings

import pandas as pd

from config import (
    CL1_CT,
    CL1_SFD,
    CL2_CONSEC,
    INDUSTRY_PARAMS,
    MONTHLY_DAYS,
    N,
    SEED,
    STRESS_CHECK_DAY,
    STEP_RATIO_PRIMARY,
    INACT_PROB_PRIMARY,
    WEEKLY_DAYS,
)
from simulation_framework.synthetic_population import gen_cohort
from simulation_framework.feature_extraction import feats_v4, feats_v5
from simulation_framework.group_norms import build_group_norms
from simulation_framework.detection_models import run_ma, run_mb, run_mc, run_mc_v5
from simulation_framework.evaluation import calc

warnings.filterwarnings("ignore")

results = []
noise_rows = []
t0 = time.time()

for industry, p in INDUSTRY_PARAMS.items():
    print(f"[{industry}] Processing...", flush=True)
    t1 = time.time()

    df, dfp = gen_cohort(
        p,
        N,
        SEED,
        step_ratio=STEP_RATIO_PRIMARY,
        inact_prob=INACT_PROB_PRIMARY,
    )
    n_onset = int(dfp.ho.sum())
    group_norm = build_group_norms(df)

    healthy = df[df.ph == "normal"]
    noise_rows.append(
        {
            "Industry": industry,
            "Healthy-worker noise inact rate (%)": round(healthy["noise"].mean() * 100, 1),
            "Consecutive cluster rate (%)": round(healthy["cluster"].mean() * 100, 1),
            "Step reduction during noise (%)": round(
                (
                    1
                    - healthy[healthy["noise"]]["ts"].mean()
                    / max(1, healthy[~healthy["noise"]]["ts"].mean())
                )
                * 100,
                1,
            ),
            "Group norm step median": round(group_norm["median"], 0),
        }
    )
    print(f"  Cohort: {time.time() - t1:.1f}s  Incident cases: {n_onset}", flush=True)

    dff_v4 = feats_v4(df)
    dff_v5 = feats_v5(df, group_norm)

    for label, model_metrics in [
        ("A1:Annual", calc(run_ma(df, dfp, p["sc_s"], p["sc_p"], [STRESS_CHECK_DAY]), n_onset)),
        ("A2:Monthly", calc(run_ma(df, dfp, p["sc_s"], p["sc_p"], MONTHLY_DAYS), n_onset)),
        ("A3:Weekly", calc(run_ma(df, dfp, p["sc_s"], p["sc_p"], WEEKLY_DAYS), n_onset)),
        ("B:Inaction-only", calc(run_mb(df, dfp), n_onset)),
    ]:
        results.append({"industry": industry, "model": label, "n_onset": n_onset, "n_workers": N, **model_metrics})

    c_v4 = run_mc(dff_v4, dfp, sfd=CL1_SFD, ct=CL1_CT, ci=CL2_CONSEC)
    c_v5 = run_mc_v5(dff_v5, dfp, sfd=CL1_SFD, ct=CL1_CT, ci=CL2_CONSEC)
    for level in (1, 2):
        results.append(
            {
                "industry": industry,
                "model": f"C-L{level}b[v4]",
                "n_onset": n_onset,
                "n_workers": N,
                **calc(c_v4, n_onset, level),
            }
        )
        results.append(
            {
                "industry": industry,
                "model": f"C-L{level}b[v5]",
                "n_onset": n_onset,
                "n_workers": N,
                **calc(c_v5, n_onset, level),
            }
        )

    print(f"  [{industry}] done  elapsed: {time.time() - t0:.0f}s", flush=True)

rdf_v5 = pd.DataFrame(results)
df_noise_v5 = pd.DataFrame(noise_rows)
print(f"All industries complete. Total runtime: {time.time() - t0:.0f}s")

