"""Model 5: Isolation Forest on monthly port activity.

Each port-month is compared with the same port's previous 12 months (relative change in average
daily calls). The forest is trained on months before 2025 and flags unusually large changes in
later months (above the 98th percentile of training scores). A simple rule (change above 30%) is
kept as a baseline. There are no labelled anomalies, so a flag is a lead to investigate, not proof.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import data


@dataclass
class AnomalyResult:
    monthly: pd.DataFrame    # every port-month with Calls, Expected, Change
    test: pd.DataFrame       # checked months with Score, Anomaly, Baseline
    flagged: pd.DataFrame    # months flagged by the forest, highest score first
    n_checked: int
    n_flagged: int
    n_baseline: int
    cutoff: float            # score above which a month is flagged
    train_end: str


def run_anomalies(pw: pd.DataFrame | None = None, train_end: str = "2025-01-01", percentile: float = 98,
                  baseline_change: float = 0.30) -> AnomalyResult:
    pw = data.load_portwatch() if pw is None else pw.copy()
    pw["date"] = pd.to_datetime(pw["date"])
    pw["Month"] = pw.date.dt.to_period("M").dt.to_timestamp()
    monthly = pw.groupby(["portid", "portname", "Month"], as_index=False, observed=True).agg(
        Calls=("portcalls", "mean"), Days=("date", "nunique"))
    monthly = monthly[monthly.Days == monthly.Month.dt.days_in_month].copy()  # complete months only
    monthly = monthly.sort_values(["portid", "Month"])
    monthly["Expected"] = monthly.groupby("portid").Calls.transform(lambda x: x.shift(1).rolling(12).mean())
    monthly["Change"] = (monthly.Calls - monthly.Expected) / monthly.Expected.replace(0, np.nan)
    monthly = monthly.dropna(subset=["Change"]).reset_index(drop=True)

    train = monthly[monthly.Month < train_end]
    test = monthly[monthly.Month >= train_end].copy()
    iso = IsolationForest(n_estimators=100, random_state=42).fit(train[["Change"]])
    cutoff = float(np.percentile(-iso.score_samples(train[["Change"]]), percentile))
    test["Score"] = -iso.score_samples(test[["Change"]])
    test["Anomaly"] = test.Score > cutoff
    test["Baseline"] = test.Change.abs() > baseline_change
    flagged = test[test.Anomaly].sort_values("Score", ascending=False)
    return AnomalyResult(monthly, test, flagged, len(test), len(flagged), int(test.Baseline.sum()), cutoff, train_end)
