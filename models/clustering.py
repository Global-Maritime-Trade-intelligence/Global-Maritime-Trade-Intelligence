"""Clustering: what kinds of ports are there?

Ports are described by their Container Port Performance Index (CPPI) history and
indices, then grouped with K-Means. (The notebook clusters PortWatch traffic data;
this version uses the CPPI table, which needs no extra libraries.)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import data

YEARS = [f"CPPI {y}" for y in range(2020, 2026)]
FEATURES = ["cppi_mean", "cppi_latest", "cppi_trend", "cppi_spread", "Berth_share", "Statistical_index",
            "Administrative_index", "ln_calls"]


def build_features() -> pd.DataFrame:
    df = data.load_cppi().copy()
    cp = df[YEARS]
    df["cppi_mean"] = cp.mean(axis=1)
    df["cppi_latest"] = df["CPPI 2025"].fillna(cp.ffill(axis=1).iloc[:, -1])
    df["cppi_spread"] = cp.std(axis=1).fillna(0.0)
    # average yearly rank movement is noisy, so use first-to-last change per available year
    first = cp.bfill(axis=1).iloc[:, 0]
    last = cp.ffill(axis=1).iloc[:, -1]
    df["cppi_trend"] = ((last - first) / (df.years_available - 1).clip(lower=1)).fillna(0.0)
    df["ln_calls"] = np.log1p(df.Calls_in_sample)
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def score_k(X: np.ndarray, ks=range(2, 9)) -> pd.DataFrame:
    rows = []
    for k in ks:
        lab = KMeans(k, n_init=20, random_state=42).fit_predict(X)
        rows.append((k, silhouette_score(X, lab), davies_bouldin_score(X, lab), calinski_harabasz_score(X, lab),
                     int(np.bincount(lab).min())))
    return pd.DataFrame(rows, columns=["k", "silhouette", "davies_bouldin", "calinski_harabasz", "smallest_cluster"])


@dataclass
class ClusterResult:
    ports: pd.DataFrame     # one row per port with cluster, label and 2-D PCA coordinates
    profile: pd.DataFrame   # mean feature values per cluster
    k_scores: pd.DataFrame
    k: int


def run_clustering(k: int = 4) -> ClusterResult:
    df = build_features()
    X = StandardScaler().fit_transform(df[FEATURES])
    km = KMeans(k, n_init=20, random_state=42).fit(X)
    df["cluster"] = km.labels_
    xy = PCA(2, random_state=42).fit_transform(X)
    df["pc1"], df["pc2"] = xy[:, 0], xy[:, 1]

    profile = df.groupby("cluster")[FEATURES + ["CPPI 2025"]].mean()
    profile.insert(0, "ports", df.groupby("cluster").size())
    # name clusters from best to weakest average CPPI
    order = profile.cppi_mean.sort_values(ascending=False).index
    names = {c: f"Tier {i + 1}" for i, c in enumerate(order)}
    df["label"] = df.cluster.map(names)
    profile.index = profile.index.map(names)
    profile = profile.sort_index()
    return ClusterResult(df, profile, score_k(X), k)
