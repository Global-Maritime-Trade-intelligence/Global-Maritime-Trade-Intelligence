"""Model 1: multiple linear regression for container throughput.

Follows the notebook. Country and year data are merged by ISO3; port calls (container ships)
and liner shipping connectivity (LSCI) estimate the same-year container throughput (TEU).
Earlier years train, one year tunes, and the last two years test. The model estimates
same-year throughput, not future throughput.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import data

FEATURES = ["Port_Calls", "LSCI"]
# UNCTAD uses its own numeric codes for these four; the ISO numeric codes differ
CODE_FIX = {251: "FRA", 579: "NOR", 926: "GBR", 842: "USA"}


def build_panel() -> pd.DataFrame:
    """One row per country and year with TEU, port calls, LSCI and last year's TEU."""
    teu = data.load_teu_all()
    teu = teu[teu["level"] == "country"].copy()
    for code, iso in CODE_FIX.items():
        teu.loc[teu.Code == code, "ISO3"] = iso
    teu = teu[["ISO3", "Year", "TEU"]].dropna()

    calls = data.load_portcalls()
    calls = calls[(calls.Market == "Container ships") & (calls["level"] == "country")].dropna(subset=["Port_calls"])
    calls = calls.groupby(["ISO3", "Year"], as_index=False).agg(
        Port_Calls=("Port_calls", "sum"), Halves=("Half", "nunique"))
    calls = calls[calls.Halves == 2].drop(columns="Halves")  # complete years only

    lsci = data.load_lsci().dropna(subset=["LSCI"]).groupby(["ISO3", "Year"], as_index=False).agg(
        LSCI=("LSCI", "mean"), Quarters=("Date", "nunique"))
    lsci = lsci[lsci.Quarters == 4].drop(columns="Quarters")

    previous = teu.rename(columns={"TEU": "Previous_TEU"}).copy()
    previous["Year"] += 1
    panel = teu.merge(calls, on=["ISO3", "Year"], validate="one_to_one")
    panel = panel.merge(lsci, on=["ISO3", "Year"], validate="one_to_one")
    panel = panel.merge(previous, on=["ISO3", "Year"], validate="one_to_one")
    return panel


def split_years(panel: pd.DataFrame):
    years = sorted(panel.Year.unique())
    if len(years) < 4:
        raise ValueError("Not enough years for training, validation and testing")
    train = panel[panel.Year < years[-3]]
    val = panel[panel.Year == years[-3]]
    test = panel[panel.Year >= years[-2]]
    return train, val, test, pd.concat([train, val])


def score_table(y_true, predictions: dict) -> pd.DataFrame:
    rows = [[name, mean_absolute_error(y_true, p), float(np.sqrt(mean_squared_error(y_true, p))), r2_score(y_true, p)]
            for name, p in predictions.items()]
    return pd.DataFrame(rows, columns=["Model", "MAE", "RMSE", "R2"])


@dataclass
class RegressionResult:
    panel: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    dev: pd.DataFrame           # train + validation, used for the final fit
    raw_mae: float              # validation MAE, raw TEU
    log_mae: float              # validation MAE, log TEU
    uses_log: bool
    name: str                   # "Log regression" or "Raw regression"
    model: LinearRegression
    predictions: dict           # model name -> test predictions (TEU)
    scores: pd.DataFrame        # test MAE, RMSE, R2

    @property
    def years(self) -> dict:
        return {"train": sorted(int(y) for y in self.train.Year.unique()),
                "validation": sorted(int(y) for y in self.val.Year.unique()),
                "test": sorted(int(y) for y in self.test.Year.unique())}


def run_regression() -> RegressionResult:
    panel = build_panel()
    train, val, test, dev = split_years(panel)
    X_train, y_train, X_val, y_val, X_test = train[FEATURES], train.TEU, val[FEATURES], val.TEU, test[FEATURES]

    lr = LinearRegression().fit(X_train, y_train)
    lr_log = LinearRegression().fit(np.log1p(X_train), np.log1p(y_train))
    raw_mae = mean_absolute_error(y_val, lr.predict(X_val).clip(0))
    log_mae = mean_absolute_error(y_val, np.expm1(lr_log.predict(np.log1p(X_val))).clip(0))

    uses_log = log_mae < raw_mae
    if uses_log:
        lr_log.fit(np.log1p(dev[FEATURES]), np.log1p(dev.TEU))
        pred, model, name = np.expm1(lr_log.predict(np.log1p(X_test))).clip(0), lr_log, "Log regression"
    else:
        lr.fit(dev[FEATURES], dev.TEU)
        pred, model, name = lr.predict(X_test).clip(0), lr, "Raw regression"

    base = DummyRegressor(strategy="mean").fit(dev[FEATURES], dev.TEU).predict(X_test)
    predictions = {"Mean baseline": base, "Previous year TEU": test.Previous_TEU.to_numpy(), name: pred}
    return RegressionResult(panel, train, val, test, dev, raw_mae, log_mae, uses_log, name, model, predictions,
                            score_table(test.TEU, predictions))


def predict_teu(res: RegressionResult, port_calls: float, lsci: float) -> float:
    """Estimated annual TEU for a country with these container-ship port calls and LSCI."""
    X = pd.DataFrame([[port_calls, lsci]], columns=FEATURES)
    if res.uses_log:
        return float(np.expm1(res.model.predict(np.log1p(X)))[0].clip(0))
    return float(res.model.predict(X)[0].clip(0))
