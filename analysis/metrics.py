import numpy as np
import pandas as pd


def far_frr(genuine, impostor, t):
    """Cocok jika distance < t. FAR: impostor diterima. FRR: genuine ditolak."""
    far = float(np.mean(impostor < t)) if len(impostor) else np.nan
    frr = float(np.mean(genuine >= t)) if len(genuine) else np.nan
    return far, frr


def sweep(genuine, impostor, thresholds):
    g, i = np.sort(genuine), np.sort(impostor)
    ts = np.asarray(thresholds, dtype=float)
    far = np.searchsorted(i, ts, "left") / len(i) if len(i) else np.full(len(ts), np.nan)
    frr = 1 - np.searchsorted(g, ts, "left") / len(g) if len(g) else np.full(len(ts), np.nan)
    return pd.DataFrame({"threshold": np.round(ts, 4), "FAR": far, "FRR": frr})


def cari_eer(df):
    """Titik FAR ~ FRR terdekat pada hasil sweep."""
    idx = (df["FAR"] - df["FRR"]).abs().idxmin()
    r = df.loc[idx]
    return float(r["threshold"]), float((r["FAR"] + r["FRR"]) / 2)
