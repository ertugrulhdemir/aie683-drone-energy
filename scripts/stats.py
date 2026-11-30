"""Statistical comparison of the hybrid model against every other model, per validation scheme.

    uv run python scripts/stats.py      (after run_baselines.py)

Unit of analysis: the test flight. For each flight, the absolute percentage error of the predicted
flight energy is averaged over the seeds, so each model has one error per flight. The hybrid model
is then compared with each other model on the same flights:
  * mean paired difference in energy APE (percentage points; negative = hybrid better),
  * 95 % bootstrap CI of that difference (10 000 resamples of flights),
  * two-sided Wilcoxon signed-rank test, Holm-corrected over the comparisons within a scheme.
The row-level "random" scheme is skipped: its flights are split across folds, so per-flight
energies are partial sums and not comparable.

Caveat (for the paper): flights in one fold share a training set, so per-flight errors are not
fully independent; the p-values are therefore somewhat optimistic.

Outputs: results/stats.csv, results/summary.md, and an MLflow run "stats" with both files.
"""
from __future__ import annotations

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from drone_energy.data import ROOT

REFERENCE = "hybrid_physics_lgbm"
N_BOOT = 10_000
SCHEME_ORDER = ["random", "flight", "payload_out", "speed_out", "altitude_out"]
MODEL_ORDER = ["physics", "ridge", "rf", "lgbm", "mlp", "hybrid_physics_lgbm"]


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def main() -> None:
    res = ROOT / "results"
    fp = pd.read_csv(res / "flight_predictions.csv")
    fp["ape"] = 100 * (fp.energy_pred_kj - fp.energy_true_kj).abs() / fp.energy_true_kj
    runs = pd.read_csv(res / "baselines.csv")

    rng = np.random.default_rng(0)
    rows = []
    for scheme in [s for s in SCHEME_ORDER if s != "random" and s in set(fp.scheme)]:
        ape = (fp[fp.scheme == scheme].groupby(["model", "flight"]).ape.mean().unstack("model"))
        ref = ape[REFERENCE]
        part = []
        for other in [m for m in MODEL_ORDER if m != REFERENCE and m in ape]:
            diff = (ref - ape[other]).to_numpy()
            boot = rng.choice(diff, size=(N_BOOT, len(diff)), replace=True).mean(axis=1)
            part.append({
                "scheme": scheme, "comparison": f"{REFERENCE} - {other}",
                "n_flights": len(diff),
                "mape_reference": ref.mean(), "mape_other": ape[other].mean(),
                "mean_diff_pp": diff.mean(),
                "ci95_low": np.percentile(boot, 2.5), "ci95_high": np.percentile(boot, 97.5),
                "hybrid_better_share": (diff < 0).mean(),
                "p_wilcoxon": wilcoxon(diff).pvalue,
            })
        part = pd.DataFrame(part)
        part["p_holm"] = holm(part.p_wilcoxon.to_numpy())
        rows.append(part)
    stats = pd.concat(rows, ignore_index=True)
    stats.to_csv(res / "stats.csv", index=False)

    # Markdown summary: main table (mean +- sd over seeds) and the paired tests
    agg = runs.groupby(["scheme", "model"]).energy_mape_pct.agg(["mean", "std"])
    cell = agg.apply(lambda r: f"{r['mean']:.2f} ± {r['std']:.2f}", axis=1).unstack("model")
    cell = cell.reindex(index=[s for s in SCHEME_ORDER if s in cell.index],
                        columns=[m for m in MODEL_ORDER if m in cell.columns])
    lines = ["# Flight-energy MAPE (%), mean ± sd over seeds", "", cell.to_markdown(), "",
             f"# Paired tests: {REFERENCE} vs others (per-flight energy APE, pp)", ""]
    show = stats.copy()
    show["95% CI"] = show.apply(lambda r: f"[{r.ci95_low:+.2f}, {r.ci95_high:+.2f}]", axis=1)
    show = show[["scheme", "comparison", "mean_diff_pp", "95% CI", "hybrid_better_share",
                 "p_holm"]].round({"mean_diff_pp": 2, "hybrid_better_share": 2})
    show["p_holm"] = show.p_holm.map(lambda p: f"{p:.1e}")
    lines.append(show.to_markdown(index=False))
    (res / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("baselines")
    with mlflow.start_run(run_name="stats"):
        mlflow.log_params({"reference": REFERENCE, "n_boot": N_BOOT,
                           "source_runs": len(runs)})
        mlflow.log_artifact(str(res / "stats.csv"))
        mlflow.log_artifact(str(res / "summary.md"))


if __name__ == "__main__":
    main()
