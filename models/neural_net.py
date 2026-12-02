"""Model 2: neural network (scikit-learn MLPRegressor) for container throughput.

Same data and split as the regression. Inputs are scaled and the target is log TEU. Three small
networks are compared on the validation year, then the best one is refit on train + validation.
It uses scikit-learn only, so it needs no extra library.
"""
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .regression import FEATURES, RegressionResult

LAYER_OPTIONS = [(8,), (16,), (16, 8)]


def _mlp(layers) -> MLPRegressor:
    return MLPRegressor(hidden_layer_sizes=layers, alpha=0.5, solver="lbfgs", max_iter=3000, random_state=42)


@dataclass
class NeuralResult:
    tuning: pd.DataFrame     # Layers, Validation MAE
    best_layers: tuple
    model: MLPRegressor
    scaler: StandardScaler
    predictions: np.ndarray  # test predictions (TEU)


def run_mlp(reg: RegressionResult) -> NeuralResult:
    train, val, test, dev = reg.train, reg.val, reg.test, reg.dev
    scaler = StandardScaler().fit(train[FEATURES])
    X_train, X_val = scaler.transform(train[FEATURES]), scaler.transform(val[FEATURES])
    results = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for layers in LAYER_OPTIONS:
            m = _mlp(layers).fit(X_train, np.log1p(train.TEU))
            pred = np.expm1(m.predict(X_val)).clip(0)
            if np.isfinite(pred).all():
                results.append([layers, mean_absolute_error(val.TEU, pred)])
        if not results:
            raise RuntimeError("No neural network produced finite predictions")
        tuning = pd.DataFrame(results, columns=["Layers", "Validation MAE"])
        best_layers = tuning.sort_values("Validation MAE").iloc[0].Layers

        # refit the chosen network on training + validation data
        scaler = StandardScaler().fit(dev[FEATURES])
        model = _mlp(best_layers).fit(scaler.transform(dev[FEATURES]), np.log1p(dev.TEU))
        pred = np.expm1(model.predict(scaler.transform(test[FEATURES]))).clip(0)
    return NeuralResult(tuning, best_layers, model, scaler, pred)


def predict_teu(nn: NeuralResult, port_calls: float, lsci: float) -> float:
    X = pd.DataFrame([[port_calls, lsci]], columns=FEATURES)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.expm1(nn.model.predict(nn.scaler.transform(X)))[0].clip(0))
