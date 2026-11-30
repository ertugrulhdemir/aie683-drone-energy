"""Models compared in the study: a fitted first-principles power model, pure ML models, and the
physics-informed residual (hybrid) model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import lsq_linear
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Inputs available before or during a flight. Battery voltage is left out on purpose: voltage sag
# follows the current instantly, so it would leak the target (power = voltage x current).
FEATURES = [
    "mass_kg",
    "height_m",
    "v_up",
    "v_hor",
    "airspeed",
    "wind_angle_sin",
    "wind_angle_cos",
    "specific_force",
    "rate_norm",
    "time",
]


def physics_terms(df: pd.DataFrame) -> np.ndarray:
    """Momentum-theory power terms for a multirotor.

    thrust T ~ m * |specific force|. Columns: constant (avionics), induced power ~ T^1.5,
    climb power ~ T * v_up (up), descent ~ T * v_up (down), parasitic/profile power ~ airspeed^3.
    """
    thrust = df["mass_kg"].to_numpy() * df["specific_force"].to_numpy()
    v_up = df["v_up"].to_numpy()
    return np.column_stack(
        [
            np.ones(len(df)),
            thrust**1.5,
            thrust * np.clip(v_up, 0, None),
            thrust * np.clip(v_up, None, 0),
            df["airspeed"].to_numpy() ** 3,
        ]
    )


class PhysicsModel:
    """First-principles model whose 5 coefficients are fitted by bounded least squares.

    All coefficients are constrained to be physically meaningful (non-negative), except that
    descending can only lower power."""

    name = "physics"

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "PhysicsModel":
        lower = [0, 0, 0, 0, 0]
        upper = [np.inf, np.inf, np.inf, np.inf, np.inf]
        res = lsq_linear(physics_terms(df), y, bounds=(lower, upper))
        self.coef_ = res.x
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return physics_terms(df) @ self.coef_


class SklearnModel:
    def __init__(self, name: str, estimator):
        self.name = name
        self.estimator = estimator

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        self.estimator.fit(df[FEATURES], y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(df[FEATURES])


class HybridModel:
    """Physics-informed residual learning: the ML model learns only what the physics model misses.

    prediction = physics(x) + g(x, physics(x)),  g trained on y - physics(x)."""

    name = "hybrid_physics_lgbm"

    def __init__(self, seed: int):
        self.physics = PhysicsModel()
        self.residual = LGBMRegressor(**lgbm_params(seed))

    def _inputs(self, df: pd.DataFrame, phys: np.ndarray) -> pd.DataFrame:
        x = df[FEATURES].copy()
        x["physics_pred"] = phys
        return x

    def fit(self, df: pd.DataFrame, y: np.ndarray):
        self.physics.fit(df, y)
        phys = self.physics.predict(df)
        self.residual.fit(self._inputs(df, phys), y - phys)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        phys = self.physics.predict(df)
        return phys + self.residual.predict(self._inputs(df, phys))


def lgbm_params(seed: int) -> dict:
    # Fixed, untuned settings for the baseline round; tuning is done later inside each split.
    return dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed,
                verbose=-1)


def make_models(seed: int) -> list:
    return [
        PhysicsModel(),
        SklearnModel("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        SklearnModel("rf", RandomForestRegressor(
            n_estimators=100, min_samples_leaf=20, max_samples=0.2, max_features=0.6,
            n_jobs=-1, random_state=seed)),
        SklearnModel("lgbm", LGBMRegressor(**lgbm_params(seed))),
        # early stopping holds out 10 % of the *training* rows only; test rows are never used
        SklearnModel("mlp", make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 64), batch_size=512, max_iter=60, early_stopping=True,
            n_iter_no_change=5, random_state=seed))),
        HybridModel(seed),
    ]
