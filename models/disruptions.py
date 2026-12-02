"""Disruption and recovery at chokepoints.

For each route the 30-day average traffic is compared with the 90 days before the analysis date.
Recovery means staying at or above 90% of normal for 30 consecutive days. The Cape route is a
possible diversion indicator, not a recovery event. December 2023 and March 2026 are monthly
analysis anchors from the EDA, not verified exact event dates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data

ROUTES = {"Suez Canal": "2023-12-01", "Bab el-Mandeb Strait": "2023-12-01",
          "Cape of Good Hope": "2023-12-01", "Strait of Hormuz": "2026-03-01"}
DIVERSION = "Cape of Good Hope"


@dataclass
class DisruptionResult:
    table: pd.DataFrame  # Route, Normal, Extreme, Change %, Status, Days from start
    series: dict         # route -> {"start", "normal", "smooth"} for plotting
    notes: list


def run_disruptions(ck: pd.DataFrame | None = None, routes: dict = ROUTES) -> DisruptionResult:
    ck = data.load_chokepoints() if ck is None else ck
    rows, series, notes = [], {}, []
    for route, date in routes.items():
        start = pd.Timestamp(date)
        d = ck[ck.chokepoint == route].copy()
        d["date"] = pd.to_datetime(d["date"])
        traffic = d.set_index("date").n_total.sort_index().asfreq("D")
        before = traffic.loc[start - pd.Timedelta(days=90):start - pd.Timedelta(days=1)]
        if before.count() != 90 or before.mean() <= 0:
            notes.append(f"Missing reference data: {route}")
            continue
        normal = before.mean()
        smooth = traffic.rolling(30).mean()
        after = traffic.loc[start:].rolling(30).mean()
        impact = after.loc[:start + pd.Timedelta(days=179)].dropna()
        if impact.empty:
            continue
        if route == DIVERSION:
            extreme = impact.max()
            status, days = "Possible diversion", np.nan
        else:
            extreme = impact.min()
            sustained = after.loc[impact.idxmin():].ge(normal * 0.9).rolling(30).sum()
            recovered = sustained[sustained == 30]
            status, days = "Not recovered in data", np.nan
            if extreme >= normal * 0.9:
                status = "No qualifying decline"
            elif not recovered.empty:
                status = "Recovered"
                days = (recovered.index[0] - start).days
        rows.append([route, normal, extreme, 100 * (extreme / normal - 1), status, days])
        series[route] = {"start": start, "normal": normal, "smooth": smooth.loc[start - pd.Timedelta(days=90):]}
    table = pd.DataFrame(rows, columns=["Route", "Normal", "Extreme", "Change %", "Status", "Days from start"])
    return DisruptionResult(table, series, notes)
