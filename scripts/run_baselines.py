"""Run every model under every validation scheme and log each (scheme, model, seed) to MLflow.

    uv run python scripts/run_baselines.py            # all schemes, seeds 0,1,2 (~35 min on 2 cores)
    uv run python scripts/run_baselines.py --seeds 0  # quick run

Outputs
  mlflow.db                        MLflow runs (experiment "baselines")
  results/baselines.csv            one row per run, with its MLflow run_id
  results/folds.csv                one row per (run, fold)
  results/flight_predictions.csv   true and predicted energy per (run, fold, test flight)
"""
from __future__ import annotations

import argparse
import time

import mlflow
import pandas as pd

from drone_energy.data import ROOT, build_table
from drone_energy.evaluation import metrics, splits
from drone_energy.models import FEATURES, make_models

SCHEMES = ["random", "flight", "payload_out", "speed_out", "altitude_out"]

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--schemes", nargs="+", default=SCHEMES)
args = ap.parse_args()

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment("baselines")
out = ROOT / "results"
out.mkdir(exist_ok=True)

df = build_table()
y = df["power_w"].to_numpy()
print(f"{len(df)} samples, {df.flight.nunique()} flights")
model_names = [m.name for m in make_models(0)]
runs, folds, flights = [], [], []
for scheme in args.schemes:
    for seed in args.seeds:
        for name in model_names:
            with mlflow.start_run(run_name=f"{scheme}-{name}-s{seed}") as run:
                rid = run.info.run_id
                mlflow.log_params({"scheme": scheme, "model": name, "seed": seed,
                                   "features": ",".join(FEATURES), "n_flights": df.flight.nunique()})
                fold_rows = []
                t0 = time.time()
                for step, (fold, tr, te) in enumerate(splits(df, scheme, seed)):
                    model = [m for m in make_models(seed) if m.name == name][0]
                    model.fit(df.iloc[tr], y[tr])
                    m, per_flight = metrics(df.iloc[te], model.predict(df.iloc[te]))
                    mlflow.log_metrics({f"fold_{k}": v for k, v in m.items()}, step=step)
                    key = {"run_id": rid, "scheme": scheme, "model": name, "seed": seed, "fold": fold}
                    fold_rows.append({**key, **m})
                    flights.append(per_flight.assign(**key))
                agg = pd.DataFrame(fold_rows)[list(m)].mean().to_dict()
                agg["fit_seconds"] = time.time() - t0
                mlflow.log_metrics(agg)
                folds += fold_rows
                runs.append({"scheme": scheme, "model": name, "seed": seed, "run_id": rid, **agg})
                print(f"{scheme:<12} {name:<20} s{seed}  RMSE {agg['power_rmse_w']:6.1f} W  "
                      f"energy MAPE {agg['energy_mape_pct']:5.2f}%  ({agg['fit_seconds']:.0f}s)",
                      flush=True)

pd.DataFrame(runs).to_csv(out / "baselines.csv", index=False)
pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
pd.concat(flights, ignore_index=True).to_csv(out / "flight_predictions.csv", index=False)
res = pd.DataFrame(runs)
print(res.groupby(["scheme", "model"])[["power_rmse_w", "energy_mape_pct"]]
      .agg(["mean", "std"]).round(2).to_string())
