"""Virtual cohort generation."""

import numpy as np
import pandas as pd

from config import (
    ACTIVE_DURATION_MEAN,
    ACTIVE_DURATION_MIN,
    ACTIVE_DURATION_SD,
    BUSY_AFFECT_PROB,
    BUSY_DURATION_MAX,
    BUSY_DURATION_MIN,
    CLUSTER_LENGTH_MAX,
    CLUSTER_LENGTH_MIN,
    CLUSTER_PER_YEAR_MAX,
    CLUSTER_PER_YEAR_MIN,
    INACT_PROB_PRIMARY,
    N_BUSY_SEASONS,
    NOISE_APP,
    NOISE_BIZ,
    NOISE_DEVICE,
    NOISE_WFH,
    ONSET_DAY_MAX,
    ONSET_DAY_MIN,
    PHASES,
    STEP_RATIO_PRIMARY,
)


def gen_cohort(
    p: dict,
    n: int,
    seed: int = 42,
    step_ratio=STEP_RATIO_PRIMARY,
    inact_prob=INACT_PROB_PRIMARY,
):
    """Generate one industry cohort and daily observations."""
    rng = np.random.default_rng(seed)
    days = 365
    step_ratio = np.asarray(step_ratio)
    inact_prob = np.asarray(inact_prob)

    personal_mean = np.maximum(1000, rng.normal(p["sm"], p["ss"], n))
    personal_sd = personal_mean * p["cv"]
    personal_mean = np.where(rng.random(n) < p["rr"], personal_mean * p["rs"], personal_mean)

    has_onset = rng.random(n) < p["onset"]
    onset_day = np.where(
        has_onset,
        rng.integers(ONSET_DAY_MIN, ONSET_DAY_MAX, n),
        -9999,
    ).astype(float)
    active_duration = np.maximum(
        ACTIVE_DURATION_MIN,
        rng.normal(ACTIVE_DURATION_MEAN, ACTIVE_DURATION_SD, n),
    ).astype(int)

    blocks = []
    for wid in range(n):
        d = np.arange(days)
        ov = onset_day[wid]
        av = active_duration[wid]

        if ov == -9999:
            phase_index = np.zeros(days, int)
            days_to_onset = np.full(days, np.nan)
        else:
            days_to_onset = (ov - d).astype(float)
            phase_index = np.where(
                days_to_onset > 14,
                0,
                np.where(
                    days_to_onset > 7,
                    1,
                    np.where(
                        days_to_onset > 0,
                        2,
                        np.where(
                            days_to_onset >= -av,
                            3,
                            np.where(days_to_onset >= -(av + 60), 4, 5),
                        ),
                    ),
                ),
            )

        total_steps = np.maximum(
            200,
            rng.normal(
                personal_mean[wid] * step_ratio[phase_index],
                personal_sd[wid] * step_ratio[phase_index],
            ),
        )

        natural_absence = rng.random(days) < 0.03
        business_trip = rng.random(days) < NOISE_BIZ
        device_failure = rng.random(days) < NOISE_DEVICE
        app_fatigue = rng.random(days) < NOISE_APP
        wfh = rng.random(days) < NOISE_WFH

        busy = np.zeros(days, bool)
        for _ in range(N_BUSY_SEASONS):
            start = int(rng.integers(0, 300))
            length = int(rng.integers(BUSY_DURATION_MIN, BUSY_DURATION_MAX))
            end = min(start + length, days)
            busy[start:end] = rng.random(end - start) < BUSY_AFFECT_PROB

        cluster = np.zeros(days, bool)
        n_clusters = int(rng.integers(CLUSTER_PER_YEAR_MIN, CLUSTER_PER_YEAR_MAX + 1))
        for _ in range(n_clusters):
            start = int(rng.integers(0, 355))
            length = int(rng.integers(CLUSTER_LENGTH_MIN, CLUSTER_LENGTH_MAX + 1))
            cluster[start : min(start + length, days)] = True

        step_multiplier = np.ones(days)
        if business_trip.sum() > 0:
            step_multiplier[business_trip] *= rng.uniform(0.4, 0.7, business_trip.sum())
        if wfh.sum() > 0:
            step_multiplier[wfh] *= rng.uniform(0.5, 0.7, wfh.sum())
        if busy.sum() > 0:
            step_multiplier[busy] *= rng.uniform(0.6, 0.9, busy.sum())
        total_steps = np.maximum(200, total_steps * step_multiplier)

        noise_inact = business_trip | device_failure | app_fatigue | cluster
        u = rng.random(days)
        v = rng.random(days)
        risk_phase = (phase_index >= 2) & (phase_index <= 4)
        corr = np.where(risk_phase, 0.6, 0.3)
        paired_u = corr * u + np.sqrt(1 - corr**2) * v

        clicked_start = (~natural_absence) & (~noise_inact) & (u > inact_prob[phase_index])
        clicked_end = (~natural_absence) & (~noise_inact) & (paired_u > inact_prob[phase_index] * 0.8)
        observed_steps = np.where(clicked_start & clicked_end, np.round(total_steps), np.nan)
        start_time = np.where(
            clicked_start,
            np.clip(rng.normal(8.5, np.where(risk_phase, 0.8, 0.3)), 6, 12),
            np.nan,
        )
        end_time = np.where(
            clicked_end,
            np.clip(rng.normal(17.5, np.where(risk_phase, 1.2, 0.5)), 14, 23),
            np.nan,
        )

        blocks.append(
            pd.DataFrame(
                {
                    "wid": wid,
                    "day": d,
                    "ph": np.array(PHASES)[phase_index],
                    "d2o": days_to_onset,
                    "ts": np.round(total_steps).astype(int),
                    "so": observed_steps,
                    "st": start_time,
                    "et": end_time,
                    "inact": (~clicked_start) & (~clicked_end) & (~natural_absence),
                    "noise": noise_inact,
                    "cluster": cluster,
                }
            )
        )

    df = pd.concat(blocks, ignore_index=True)
    dfp = pd.DataFrame(
        {"wid": np.arange(n), "ho": has_onset, "od": onset_day, "ad": active_duration}
    )
    return df, dfp


gen_v4 = gen_cohort

