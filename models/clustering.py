"""Model 4: K-Means port groups.

Individual ports are grouped by their average daily vessel calls (log) and the share of calls by
vessel type, using IMF PortWatch data for one year. K is chosen by silhouette score, avoiding
clusters with a single port when possible. The sample is exploratory.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import data

SHIP_COLS = ["portcalls_container", "portcalls_dry_bulk", "portcalls_general_cargo", "portcalls_tanker", "portcalls_roro"]
SHIP_NAMES = {"portcalls_container": "container", "portcalls_dry_bulk": "dry bulk",
              "portcalls_general_cargo": "general cargo", "portcalls_tanker": "tanker", "portcalls_roro": "ro-ro"}


def build_features(pw: pd.DataFrame | None = None, year: int = 2025, min_days: int = 330) -> pd.DataFrame:
    """One row per port: average daily calls and the share of each vessel type."""
    pw = data.load_portwatch() if pw is None else pw.copy()
    pw["date"] = pd.to_datetime(pw["date"])
    pw = pw[pw.date.dt.year == year]
    f = pw.groupby(["portid", "portname"], as_index=False, observed=True)[["portcalls"] + SHIP_COLS].mean()
    days = pw.groupby("portid").date.nunique()
    f = f[f.portid.map(days).ge(min_days)]  # ports with nearly a full year of data
    f = f[f.portcalls > 0].copy()
    for c in SHIP_COLS:
        f[c] = f[c] / f.portcalls
    return f.reset_index(drop=True)


@dataclass
class ClusterResult:
    ports: pd.DataFrame      # one row per port with Cluster, Label and 2-D PCA coordinates
    profiles: pd.DataFrame   # mean calls and vessel shares per cluster, with the port count
    scores: pd.DataFrame     # K, Silhouette, Smallest cluster
    best_k: int              # K chosen by silhouette
    k: int                   # K actually used
    year: int


def run_clustering(pw: pd.DataFrame | None = None, year: int = 2025, k: int | None = None) -> ClusterResult:
    pf = build_features(pw, year)
    X = pf[["portcalls"] + SHIP_COLS].copy()
    X["portcalls"] = np.log1p(X.portcalls)
    X_scaled = StandardScaler().fit_transform(X)

    rows = []
    for kk in range(2, min(6, len(pf))):
        labels = KMeans(n_clusters=kk, n_init=10, random_state=42).fit_predict(X_scaled)
        if len(set(labels)) < 2:
            continue
        rows.append([kk, silhouette_score(X_scaled, labels), int(pd.Series(labels).value_counts().min())])
    scores = pd.DataFrame(rows, columns=["K", "Silhouette", "Smallest cluster"])
    valid = scores[scores["Smallest cluster"] >= 2]
    if valid.empty:
        valid = scores
    best_k = int(valid.sort_values("Silhouette").iloc[-1].K)
    k = best_k if k is None else int(k)

    pf["Cluster"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
    xy = PCA(2, random_state=42).fit_transform(X_scaled)
    pf["pc1"], pf["pc2"] = xy[:, 0], xy[:, 1]

    profiles = pf.groupby("Cluster")[["portcalls"] + SHIP_COLS].mean()
    profiles.insert(0, "ports", pf.groupby("Cluster").size())
    busiest = profiles.portcalls.idxmax()
    names = {}
    for c, row in profiles.iterrows():
        dominant = SHIP_NAMES[row[SHIP_COLS].astype(float).idxmax()]
        names[c] = f"Cluster {c}: {dominant}-heavy" + (", busiest" if c == busiest else "")
    pf["Label"] = pf.Cluster.map(names)
    profiles.insert(0, "label", pd.Series(names))
    return ClusterResult(pf, profiles, scores, best_k, k, year)
