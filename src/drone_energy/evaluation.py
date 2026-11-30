"""Validation schemes (increasingly strict) and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from .data import flight_energy


def splits(df: pd.DataFrame, scheme: str, seed: int):
    """Yield (name, train_idx, test_idx).

    random      : 5-fold over rows. Rows of the same flight land on both sides (the optimistic
                  protocol used in earlier work).
    flight      : 5-fold GroupKFold over flights. Test flights are never seen in training.
    payload_out : leave one payload level out (0/250/500 g). Tests extrapolation to an unseen mass.
    speed_out   : leave one commanded speed out (4..12 m/s).
    altitude_out: leave one commanded cruise altitude out (25..100 m).
    """
    idx = np.arange(len(df))
    if scheme == "random":
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(idx)):
            yield f"fold{k}", tr, te
    elif scheme == "flight":
        # shuffle flight ids so folds are not ordered by date
        rng = np.random.default_rng(seed)
        ids = df["flight"].unique()
        perm = dict(zip(ids, rng.permutation(len(ids))))
        groups = df["flight"].map(perm)
        for k, (tr, te) in enumerate(GroupKFold(5).split(idx, groups=groups)):
            yield f"fold{k}", tr, te
    elif scheme in ("payload_out", "speed_out", "altitude_out"):
        col = {"payload_out": "payload_g", "speed_out": "speed_cmd",
               "altitude_out": "altitude_cmd"}[scheme]
        for level in sorted(df[col].unique()):
            te = idx[df[col].to_numpy() == level]
            tr = idx[df[col].to_numpy() != level]
            yield f"{col}={level:g}", tr, te
    else:
        raise ValueError(scheme)


def metrics(test: pd.DataFrame, pred: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Per-sample power errors (W) and per-flight energy errors (the quantity a planner needs).

    Returns the aggregate metrics and one row per test flight (true and predicted energy, kJ)."""
    err = pred - test["power_w"].to_numpy()
    t = test.assign(pred_w=pred)
    e_true = flight_energy(t, "power_w")
    e_pred = flight_energy(t, "pred_w")
    ape = (e_pred - e_true).abs() / e_true
    per_flight = pd.DataFrame({"energy_true_kj": e_true, "energy_pred_kj": e_pred}).reset_index()
    return {
        "power_rmse_w": float(np.sqrt(np.mean(err**2))),
        "power_mae_w": float(np.mean(np.abs(err))),
        "energy_mape_pct": float(100 * ape.mean()),
        "energy_bias_pct": float(100 * ((e_pred - e_true) / e_true).mean()),
        "n_test_flights": int(t["flight"].nunique()),
    }, per_flight
