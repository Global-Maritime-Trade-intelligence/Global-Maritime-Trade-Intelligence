"""Plain-language findings, written from the actual model outputs (as in the notebook's last cell)."""
from __future__ import annotations

from .anomalies import AnomalyResult
from .clustering import ClusterResult
from .disruptions import DisruptionResult
from .forecasting import ForecastResult
import pandas as pd


def key_findings(reg_scores: pd.DataFrame, fc: ForecastResult | None, cl: ClusterResult | None,
                 an: AnomalyResult | None, dr: DisruptionResult | None) -> list:
    out = []
    best = reg_scores.sort_values("MAE").iloc[0]
    out.append(f"**Container throughput:** {best.Model} has the lowest test MAE ({best.MAE:,.0f} TEU).")
    if fc is not None:
        for cargo, g in fc.scores.groupby("Cargo"):
            b = g.sort_values("MAE").iloc[0]
            out.append(f"**{cargo}:** {b.Model} has the lowest test MAE ({b.MAE:,.0f} thousand tonnes).")
    if cl is not None:
        out.append(f"**Clustering:** {len(cl.ports):,} ports grouped into {cl.best_k} clusters (K chosen by silhouette).")
    if an is not None:
        out.append(f"**Anomalies:** {an.n_flagged:,} of {an.n_checked:,} port-months flagged by the Isolation Forest.")
    if dr is not None:
        for _, r in dr.table.iterrows():
            out.append(f"**{r.Route}:** {r['Change %']:+.1f}% change; {r.Status.lower()}.")
    return out


INTERPRETATION = {
    "Container throughput": "Port calls and liner shipping connectivity are used to estimate container throughput. "
                            "The model with the lowest test MAE has the smallest average error. If the previous-year "
                            "baseline performs better, the more complex models have not improved on a simple estimate. "
                            "These relationships do not prove causation.",
    "Seaborne trade forecasting": "ARIMA uses historical trade to estimate future volumes. Read the forecasts alongside "
                                  "the naive and drift baselines. If ARIMA has a higher MAE, its forecasts should not be "
                                  "preferred. Trade can change unexpectedly during major disruptions.",
    "Port clustering": "K-Means groups ports with similar activity and vessel mix. The cluster profiles show which vessel "
                       "types are most common in each group. The results are exploratory.",
    "Anomaly detection": "Isolation Forest identifies months that differ from normal port activity. Flagged months need "
                         "further investigation; they are not proof of a disruption. There are no labelled anomalies to "
                         "measure detection accuracy.",
    "Disruption and recovery": "A negative change means reduced traffic relative to the reference period. A positive change "
                               "around the Cape may suggest diversion, but does not establish that ships changed routes. "
                               "Recovery depends on the stated threshold and the available observation period.",
    "Overall": "The models give different ways of understanding maritime activity and can support monitoring, planning and "
               "further investigation. Small samples, short annual time series and previously inspected test periods limit "
               "confidence in the findings.",
}
