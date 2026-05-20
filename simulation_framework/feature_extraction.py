"""Feature extraction for personal and two-layer baselines."""

import numpy as np
import pandas as pd

from config import (
    B28_MIN_OBS,
    B28_WINDOW,
    COMP_W_DECLINE,
    COMP_W_END_SD,
    COMP_W_SLOPE,
    COMP_W_START,
    DECLINE_THRESH_14D,
    DECLINE_THRESH_7D,
    GROUP_NORM_THRESH,
    MA14_MIN_OBS,
    MA14_WINDOW,
    MA7_MIN_OBS,
    MA7_WINDOW,
    SLOPE_THRESH,
)


def _base_features(df: pd.DataFrame, include_b28_days: bool = False) -> pd.DataFrame:
    df = df.sort_values(["wid", "day"]).copy()
    gso = df.groupby("wid")["so"]
    shifted = gso.transform(lambda x: x.shift(1))

    df["b28"] = gso.transform(lambda x: x.shift(1).rolling(B28_WINDOW, min_periods=B28_MIN_OBS).mean())
    if include_b28_days:
        df["b28_days"] = gso.transform(lambda x: x.shift(1).rolling(B28_WINDOW, min_periods=1).count())
    df["ma7"] = gso.transform(lambda x: x.shift(1).rolling(MA7_WINDOW, min_periods=MA7_MIN_OBS).mean())
    df["ma14"] = gso.transform(lambda x: x.shift(1).rolling(MA14_WINDOW, min_periods=MA14_MIN_OBS).mean())
    df["d7"] = (df["b28"] - df["ma7"]) / df["b28"].clip(lower=1)
    df["d14"] = (df["b28"] - df["ma14"]) / df["b28"].clip(lower=1)
    df["sf7"] = (df["d7"] >= DECLINE_THRESH_7D).astype(int)
    df["sf14"] = (df["d14"] >= DECLINE_THRESH_14D).astype(int)
    df["sf"] = np.maximum(df["sf7"], df["sf14"])
    df["sdiff7"] = shifted.groupby(df["wid"]).diff(MA7_WINDOW)
    df["sflag"] = (df["sdiff7"] < SLOPE_THRESH).astype(int)
    median_start = df.groupby("wid")["st"].transform("median")
    df["sdl"] = ((df["st"] - median_start) * 60).clip(lower=0)
    df["esd"] = df.groupby("wid")["et"].transform(
        lambda x: x.shift(1).rolling(MA7_WINDOW, min_periods=MA7_MIN_OBS).std() * 60
    )
    df["comp"] = (
        COMP_W_DECLINE * df["d7"].clip(0, 1).fillna(0)
        + COMP_W_SLOPE * df["sflag"].fillna(0)
        + COMP_W_END_SD * (df["esd"] / 60).clip(0, 1).fillna(0)
        + COMP_W_START * (df["sdl"] / 120).clip(0, 1).fillna(0)
    )
    return df


def feats_v4(df: pd.DataFrame) -> pd.DataFrame:
    """Personal-baseline features."""
    return _base_features(df, include_b28_days=False)


def feats_v5(df: pd.DataFrame, group_norm: dict) -> pd.DataFrame:
    """Two-layer baseline features with group norm support before b28 is reliable."""
    df = _base_features(df, include_b28_days=True)
    df["b28_reliable"] = (df["b28_days"] >= B28_MIN_OBS) & (~df["b28"].isna())
    df["sf_group"] = (df["ts"] < group_norm["median"] * GROUP_NORM_THRESH).astype(int)
    df["sf_merged"] = np.where(df["b28_reliable"], df["sf"], df["sf_group"])
    return df

