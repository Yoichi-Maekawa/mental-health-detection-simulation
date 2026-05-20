"""Group norm utilities."""

import pandas as pd


def build_group_norms(df: pd.DataFrame) -> dict:
    """Return step-count summary statistics from normal-phase observations."""
    normal_steps = df.loc[df["ph"] == "normal", "ts"]
    if len(normal_steps) < 10:
        return {"median": 5000.0, "p25": 3500.0, "p75": 7000.0}
    return {
        "median": float(normal_steps.median()),
        "p25": float(normal_steps.quantile(0.25)),
        "p75": float(normal_steps.quantile(0.75)),
    }

