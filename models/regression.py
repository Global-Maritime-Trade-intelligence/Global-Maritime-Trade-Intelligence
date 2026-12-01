"""Regression: what explains how much container cargo a country handles?

Mirrors the notebook: target is ln(TEU) per country and year; predictors are
connectivity (LSCI), total fleet capacity, container share of the fleet and a
year trend. Trained on 2010-2018, tested on 2019 onwards.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import data

FEATURES = ["ln_LSCI", "ln_fleet_DWT_k", "container_share", "year_trend"]
SPLIT_YEAR = 2018  # train <= this year, test after


def build_panel() -> pd.DataFrame:
    """One row per country and year with TEU, LSCI and fleet columns."""
    teu = data.load_teu_country()[["Year", "ISO3", "Economy", "TEU"]]
    lsci = data.load_lsci().groupby(["ISO3", "Year"], as_index=False).LSCI.mean()
    fleet = data.load_fleet_country()
    tot = fleet[fleet.ShipType == "Total fleet"].groupby(["ISO3", "Year"], as_index=False).DWT_k.sum()
    tot = tot.rename(columns={"DWT_k": "fleet_DWT_k"})
    con = fleet[fleet.ShipType == "Container ships"].groupby(["ISO3", "Year"], as_index=False).DWT_k.sum()
    con = con.rename(columns={"DWT_k": "container_DWT_k"})

    panel = (
        teu.merge(lsci, on=["ISO3", "Year"], how="left")
        .merge(tot, on=["ISO3", "Year"], how="left")
        .merge(con, on=["ISO3", "Year"], how="left")
    )
    # a country with a fleet record but no container line has zero container ships
    has_fleet = panel.fleet_DWT_k.notna()
    panel.loc[has_fleet, "container_DWT_k"] = panel.loc[has_fleet, "container_DWT_k"].fillna(0.0)
    return panel


def prepare(panel: pd.DataFrame) -> pd.DataFrame:
    rd = panel.dropna(subset=["TEU", "LSCI", "fleet_DWT_k", "container_DWT_k"]).copy()
    rd = rd[(rd.TEU > 0) & (rd.LSCI > 0) & (rd.fleet_DWT_k > 0)]
    for c in ["TEU", "LSCI", "fleet_DWT_k"]:
        rd["ln_" + c] = np.log(rd[c])
    rd["container_share"] = rd.container_DWT_k / rd.fleet_DWT_k
    rd["year_trend"] = rd.Year - rd.Year.min()
    return rd.reset_index(drop=True)


def _models() -> dict:
    return {
        "Dummy (training average)": (DummyRegressor(strategy="mean"), FEATURES),
        "Simple linear (ln LSCI)": (LinearRegression(), ["ln_LSCI"]),
        "Multiple linear": (make_pipeline(StandardScaler(), LinearRegression()), FEATURES),
        "Polynomial (degree 2)": (
            make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LinearRegression()),
            FEATURES,
        ),
        "Random Forest": (RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1), FEATURES),
    }


@dataclass
class RegressionResult:
    metrics: pd.DataFrame      # model x (train/test) R2, MAE, RMSE
    predictions: pd.DataFrame  # test rows with actual and predicted TEU per model
    fitted: dict               # name -> (fitted model, feature list), trained on the training years
    data: pd.DataFrame         # prepared modelling table
    train_years: tuple
    test_years: tuple


def run_regression() -> RegressionResult:
    rd = prepare(build_panel())
    train, test = rd[rd.Year <= SPLIT_YEAR], rd[rd.Year > SPLIT_YEAR]
    rows, fitted = [], {}
    preds = test[["Year", "ISO3", "Economy", "TEU"]].copy()
    for name, (m, cols) in _models().items():
        m.fit(train[cols], train.ln_TEU)
        fitted[name] = (m, cols)
        for part, d in (("train", train), ("test", test)):
            p = m.predict(d[cols])
            rows.append((name, part, r2_score(d.ln_TEU, p), mean_absolute_error(d.ln_TEU, p), root_mean_squared_error(d.ln_TEU, p)))
            if part == "test":
                preds[name] = np.exp(p)
    metrics = pd.DataFrame(rows, columns=["model", "set", "R2", "MAE", "RMSE"])
    return RegressionResult(
        metrics=metrics,
        predictions=preds.reset_index(drop=True),
        fitted=fitted,
        data=rd,
        train_years=(int(train.Year.min()), int(train.Year.max())),
        test_years=(int(test.Year.min()), int(test.Year.max())),
    )


def predict_teu(result: RegressionResult, lsci: float, fleet_dwt_k: float, container_share: float, year: int,
                model: str = "Multiple linear") -> float:
    """Predicted annual TEU for a hypothetical country."""
    m, cols = result.fitted[model]
    row = pd.DataFrame({
        "ln_LSCI": [np.log(lsci)],
        "ln_fleet_DWT_k": [np.log(fleet_dwt_k)],
        "container_share": [container_share],
        "year_trend": [year - result.data.Year.min()],
    })
    return float(np.exp(m.predict(row[cols])[0]))
