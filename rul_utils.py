"""Shared data loading + feature engineering for the NASA C-MAPSS (FD001) RUL project."""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
RUL_CAP = 125  # piece-wise linear target: early in life the engine is "healthy" (standard practice)

COLS = (["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)])
# Sensors/settings that are constant in FD001 carry no information
DROP_COLS = ["op3", "s1", "s5", "s10", "s16", "s18", "s19"]
SENSORS = [c for c in COLS[5:] if c not in DROP_COLS]
BASE_FEATURES = ["op1", "op2"] + SENSORS


def _read(name):
    return pd.read_csv(DATA_DIR / name, sep=r"\s+", header=None, names=COLS)


def load_train():
    df = _read("train_FD001.txt")
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = (max_cycle - df["cycle"]).clip(upper=RUL_CAP)
    return df


def load_test():
    """Returns (test dataframe, true RUL at the last cycle of each test engine)."""
    df = _read("test_FD001.txt")
    true_rul = pd.read_csv(DATA_DIR / "RUL_FD001.txt", header=None, names=["RUL"])["RUL"].values
    return df, true_rul


def add_features(df, windows=(5, 15)):
    """Per-engine rolling mean/std of each sensor -> smooths noise and captures degradation trend."""
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")
    feats = {}
    for w in windows:
        roll = g[SENSORS].rolling(w, min_periods=1)
        mean = roll.mean().reset_index(level=0, drop=True)
        std = roll.std().reset_index(level=0, drop=True).fillna(0)
        for s in SENSORS:
            feats[f"{s}_mean{w}"] = mean[s]
            feats[f"{s}_std{w}"] = std[s]
    df = pd.concat([df, pd.DataFrame(feats, index=df.index)], axis=1)
    return df


def feature_columns(df):
    return [c for c in df.columns if c not in ("unit", "cycle", "RUL")]


def nasa_score(y_true, y_pred):
    """Asymmetric scoring function from the PHM08 challenge: late predictions are penalised more."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def health_status(rul):
    if rul <= 30:
        return "Critical"
    if rul <= 60:
        return "Warning"
    return "Healthy"
