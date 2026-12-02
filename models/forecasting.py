"""Model 3: ARIMA forecasts of world seaborne trade.

World dry cargo and total goods loaded (thousand tonnes). The five years before the test period
tune the ARIMA order; ARIMA is then compared with the last known value (naive) and the average
annual change (drift) on the last five years. A future forecast is also made, but the notebook
warns to check it against the baselines before relying on it.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from . import data

CARGOS = ["Dry cargo loaded", "Total goods loaded"]
ORDERS = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 2, 0)]
HORIZON = 5


@dataclass
class ForecastResult:
    history: pd.DataFrame   # Cargo, Year, Trade_thousand_tonnes
    scores: pd.DataFrame    # Cargo, Model, MAE, RMSE (last five years)
    tuning: pd.DataFrame    # Cargo, Order, Validation MAE
    future: pd.DataFrame    # Cargo, Year, Forecast, Lower 95%, Upper 95%
    test_forecasts: pd.DataFrame  # Cargo, Model, Year, Forecast (the last-five-years comparison)
    best_orders: dict
    skipped: list


def run_forecast(cargos=CARGOS, horizon: int = HORIZON) -> ForecastResult:
    from statsmodels.tsa.arima.model import ARIMA  # imported here so the rest of the app works without it

    sb = data.load_seaborne()
    hist, scores, tuning, future, tests, best_orders, skipped = [], [], [], [], [], {}, []
    for cargo in cargos:
        trade = sb[(sb.Economy == "World") & (sb.Cargo_type == cargo)].sort_values("Year")
        y = trade.set_index("Year").Trade_thousand_tonnes.astype(float)
        if len(y) < 20 or not np.all(np.diff(y.index) == 1):
            skipped.append(f"Incomplete series: {cargo}")
            continue
        history, validation = y.iloc[:-10], y.iloc[-10:-5]
        development, actual = y.iloc[:-5], y.iloc[-5:]

        order_scores = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order in ORDERS:
                fit = ARIMA(history.values, order=order).fit()
                if (getattr(fit, "mle_retvals", None) or {}).get("converged", True):
                    order_scores[order] = mean_absolute_error(validation, fit.forecast(5))
            if not order_scores:
                skipped.append(f"No ARIMA model converged: {cargo}")
                continue
            best = min(order_scores, key=order_scores.get)
            best_orders[cargo] = best
            tuning += [[cargo, str(o), s] for o, s in order_scores.items()]

            arima_pred = ARIMA(development.values, order=best).fit().forecast(5)
            naive = np.repeat(development.iloc[-1], 5)
            drift = development.iloc[-1] + development.diff().mean() * np.arange(1, 6)
            for name, pred in [("Naive", naive), ("Drift", drift), (f"ARIMA{best}", arima_pred)]:
                scores.append([cargo, name, mean_absolute_error(actual, pred),
                               float(np.sqrt(mean_squared_error(actual, pred)))])
                tests += [[cargo, name, int(yr), float(v)] for yr, v in zip(actual.index, pred)]

            fc = ARIMA(y.values, order=best).fit().get_forecast(horizon)
            ci = np.asarray(fc.conf_int())
            years = np.arange(y.index.max() + 1, y.index.max() + 1 + horizon)
            future.append(pd.DataFrame({"Cargo": cargo, "Year": years, "Forecast": np.asarray(fc.predicted_mean),
                                        "Lower 95%": ci[:, 0], "Upper 95%": ci[:, 1]}))
        hist += [[cargo, int(yr), float(v)] for yr, v in y.items()]

    return ForecastResult(
        history=pd.DataFrame(hist, columns=["Cargo", "Year", "Trade_thousand_tonnes"]),
        scores=pd.DataFrame(scores, columns=["Cargo", "Model", "MAE", "RMSE"]),
        tuning=pd.DataFrame(tuning, columns=["Cargo", "Order", "Validation MAE"]),
        future=pd.concat(future, ignore_index=True) if future else pd.DataFrame(
            columns=["Cargo", "Year", "Forecast", "Lower 95%", "Upper 95%"]),
        test_forecasts=pd.DataFrame(tests, columns=["Cargo", "Model", "Year", "Forecast"]),
        best_orders=best_orders,
        skipped=skipped,
    )
