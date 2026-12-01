"""Anomaly detection: unusual traffic at chokepoints.

For each chokepoint the 7-day average of daily transits is compared with its own
trailing 90-day median. The gap is scaled by the median absolute deviation (a
robust z-score), and days beyond the threshold are flagged.
"""
import numpy as np
import pandas as pd

from . import data


def _mad(a: np.ndarray) -> float:
    return float(np.median(np.abs(a - np.median(a))))


def detect(chokepoints: list | None = None, threshold: float = 3.5, window: int = 90) -> pd.DataFrame:
    """Return daily rows with n_total, smoothed, expected, z and an `anomaly` flag."""
    df = data.load_chokepoints()
    if chokepoints:
        df = df[df.chokepoint.isin(chokepoints)]
    out = []
    for name, g in df.sort_values("date").groupby("chokepoint"):
        g = g.set_index("date")
        s = g.n_total.asfreq("D")
        sm = s.rolling(7, min_periods=4).mean()
        base = sm.shift(1).rolling(window, min_periods=window // 2)
        med = base.median()
        mad = base.apply(_mad, raw=True)
        scale = (1.4826 * mad).clip(lower=0.5)  # floor avoids huge z on very flat series
        z = (sm - med) / scale
        res = pd.DataFrame({"chokepoint": name, "n_total": s, "smoothed": sm, "expected": med, "z": z})
        res["anomaly"] = res.z.abs() > threshold
        out.append(res.dropna(subset=["z"]).reset_index(names="date"))
    return pd.concat(out, ignore_index=True)


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    """Anomaly days per chokepoint with the direction of the biggest swing."""
    g = res.groupby("chokepoint")
    s = pd.DataFrame({
        "anomaly_days": g.anomaly.sum(),
        "share_of_days_%": g.anomaly.mean() * 100,
        "max_abs_z": g.z.apply(lambda z: z.abs().max()),
    })
    return s.sort_values("anomaly_days", ascending=False)
