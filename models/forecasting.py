"""Forecasting: annual seaborne trade (loaded goods, million tonnes) to 2030.

Three simple methods are compared with a rolling-origin test and the best one
(lowest error) is used per series: naive, drift, and damped drift.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data

CARGOS = ["Total goods", "Dry cargo", "Crude oil", "Other tanker trade"]
H, START = 3, 15  # test horizon (years) and size of the first training window


def f_naive(y, h):
    return np.repeat(y[-1], h)


def f_drift(y, h):
    return y[-1] + (y[-1] - y[0]) / (len(y) - 1) * np.arange(1, h + 1)


def f_damped(y, h, phi: float = 0.8, window: int = 5):
    slope = np.diff(y[-(window + 1):]).mean()
    return y[-1] + slope * np.cumsum(phi ** np.arange(1, h + 1))


METHODS = {"Naive": f_naive, "Drift": f_drift, "Damped drift": f_damped}


def series_table() -> dict:
    sb = data.load_seaborne()
    sb = sb[(sb.flow == "loaded") & sb.cargo.isin(CARGOS)]
    out = {}
    for (region, cargo), g in sb.groupby(["Economy", "cargo"]):
        s = g.set_index("Year").Mt.sort_index()
        if len(s) >= START + 3 and s.notna().all() and len(s) == s.index.max() - s.index.min() + 1:
            out[(region, cargo)] = s
    return out


@dataclass
class ForecastResult:
    history: pd.DataFrame   # region, cargo, Year, Mt
    forecast: pd.DataFrame  # region, cargo, year, forecast_Mt, lo80, hi80, method
    errors: pd.DataFrame    # method-level error summary


def run_forecast(end_year: int = 2030) -> ForecastResult:
    ser = series_table()
    recs = []
    for key, s in ser.items():
        y, yrs = s.values, s.index.values
        for t in range(START, len(y)):
            hm = min(H, len(y) - t)
            for name, f in METHODS.items():
                fc = f(y[:t], hm)
                for h in range(1, hm + 1):
                    recs.append((key[0], key[1], name, h, y[t + h - 1] - fc[h - 1]))
    ev = pd.DataFrame(recs, columns=["region", "cargo", "method", "h", "err"])
    ev["abs"] = ev.err.abs()
    errors = ev.groupby("method").agg(MAE=("abs", "mean"), RMSE=("err", lambda e: np.sqrt((e ** 2).mean()))).loc[list(METHODS)]

    mae = ev.groupby(["region", "cargo", "method"])["abs"].mean().unstack()
    best = mae.idxmin(axis=1)
    rmse_h = ev.groupby(["region", "cargo", "method", "h"]).err.apply(lambda e: np.sqrt((e ** 2).mean()))

    rows, hist = [], []
    for (region, cargo), s in ser.items():
        hist += [(region, cargo, yr, v) for yr, v in s.items()]
        method = best[(region, cargo)]
        n = end_year - int(s.index.max())
        yhat = METHODS[method](s.values, n)
        for h in range(1, n + 1):
            hh = min(h, H)
            sig = rmse_h[(region, cargo, method, hh)] * np.sqrt(h / hh)
            rows.append((region, cargo, int(s.index.max()) + h, yhat[h - 1],
                         max(yhat[h - 1] - 1.28 * sig, 0.0), yhat[h - 1] + 1.28 * sig, method))
    return ForecastResult(
        history=pd.DataFrame(hist, columns=["region", "cargo", "Year", "Mt"]),
        forecast=pd.DataFrame(rows, columns=["region", "cargo", "year", "forecast_Mt", "lo80", "hi80", "method"]),
        errors=errors,
    )
