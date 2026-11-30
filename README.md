# Will It Generalize to the Next Flight? Physics-Informed Residual Learning for Quadcopter Energy Prediction

AIE683 Machine Learning term project, Hacettepe University (Ertuğrul Halisdemir, N26122478).

## Data
CMU DJI Matrice 100 package-delivery flights (Rodrigues et al., *Scientific Data* 8:155, 2021; CC BY 4.0),
https://doi.org/10.1184/R1/12683453. Download `flights.zip` and `parameters.csv` into `data/raw/`.

Main study set: the 181 R1-route flights of the factorial design (speed 4–12 m/s × payload 0/250/500 g ×
altitude 25–100 m). Excluded: 9 hover/idle calibration recordings, 18 short-route flights (R2–R7, H),
one 750 g flight. Each flight is cut to its airborne window (first climb to last descent sample, by INS
vertical speed; GPS altitude drifts after touch-down). Target: electrical power `V·I` (W) per ~5 Hz sample;
flight energy is its time integral. Battery voltage is **not** a feature (voltage sag leaks the current).

## Validation schemes (`src/drone_energy/evaluation.py`)
| Scheme | What is held out |
|---|---|
| `random` | 20 % of rows, rows of one flight on both sides (optimistic protocol of earlier work) |
| `flight` | whole flights (GroupKFold, 5 folds) |
| `payload_out` | every flight with one payload level (0 / 250 / 500 g) |
| `speed_out` | every flight with one commanded speed (4 … 12 m/s) |
| `altitude_out` | every flight with one commanded cruise altitude (25 … 100 m) |

## Models (`src/drone_energy/models.py`)
`physics` (momentum-theory power terms, 5 coefficients fitted by bounded least squares), `ridge`,
`rf` (random forest), `lgbm` (LightGBM), `mlp` (2×64 neural network), and `hybrid_physics_lgbm`
(physics + LightGBM trained on the physics residual). All ML models use fixed, untuned settings in this round.

## Statistics (`scripts/stats.py`)
Per test flight, the energy APE is averaged over seeds; the hybrid is compared with each model on the same
flights (paired difference, 95 % bootstrap CI over flights, Wilcoxon signed-rank, Holm-corrected per scheme).

## Reproduce
```
uv sync
uv run python scripts/run_baselines.py     # ~35 min on 2 cores; seeds 0,1,2
uv run python scripts/stats.py             # paired tests -> results/stats.csv, results/summary.md
uv run python scripts/figures.py           # report figures -> results/figures/, SHAP -> results/shap_importance.csv
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Every number in `results/baselines.csv` carries its MLflow `run_id`; per-fold and per-flight numbers
(`results/folds.csv`, `results/flight_predictions.csv`) carry it too.
