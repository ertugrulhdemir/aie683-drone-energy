"""Report figures and SHAP analysis, from the saved results (no re-run of the baselines needed).

    uv run python scripts/figures.py

Outputs results/figures/*.png and results/shap_importance.csv
  fig1_mape_heatmap.png        flight-energy MAPE, model x validation scheme
  fig2_payload_out_scatter.png true vs predicted energy when the payload level is unseen
  fig3_payload_out_bias.png    signed energy bias per held-out payload level
  fig4_random_vs_flight.png    how much the random row split flatters each model
  fig5_shap.png                mean |SHAP| (W): pure LightGBM vs the hybrid's residual model
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, LinearSegmentedColormap

from drone_energy.data import ROOT, build_table
from drone_energy.evaluation import splits
from drone_energy.models import FEATURES, HybridModel, LGBMRegressor, lgbm_params

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 7,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})

MODELS = ["physics", "ridge", "rf", "lgbm", "mlp", "hybrid_physics_lgbm"]
LABEL = {"physics": "Physics", "ridge": "Ridge", "rf": "Random forest", "lgbm": "LightGBM",
         "mlp": "MLP", "hybrid_physics_lgbm": "Hybrid (physics + LGBM)"}
SCHEMES = ["random", "flight", "speed_out", "altitude_out", "payload_out"]
SCHEME_LABEL = {"random": "Random rows", "flight": "Unseen flights", "speed_out": "Unseen speed",
                "altitude_out": "Unseen altitude", "payload_out": "Unseen payload"}


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"  -> results/figures/{name}")


base = pd.read_csv(RES / "baselines.csv")
folds = pd.read_csv(RES / "folds.csv")
fp = pd.read_csv(RES / "flight_predictions.csv")

# ---------------------------------------------------------------- fig 1: heatmap
mape = base.groupby(["model", "scheme"])["energy_mape_pct"].mean().unstack()[SCHEMES].loc[MODELS]
fig, ax = plt.subplots(figsize=(7.5, 4))
cmap = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
im = ax.imshow(mape.values, cmap=cmap, norm=LogNorm(vmin=1, vmax=40), aspect="auto")
for i in range(mape.shape[0]):
    for j in range(mape.shape[1]):
        v = mape.values[i, j]
        best = v == mape.values[:, j].min()
        ax.text(j, i, f"{v:.2f}" + (" *" if best else ""), ha="center", va="center", fontsize=9,
                color="white" if v > 6 else TEXT, fontweight="bold" if best else "normal")
ax.set_xticks(range(len(SCHEMES)), [SCHEME_LABEL[s].replace(" ", "\n", 1) for s in SCHEMES])
ax.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
ax.grid(False)
ax.set_title("Flight-energy MAPE (%) by validation scheme (* = best per column)", loc="left", color=TEXT)
fig.colorbar(im, ax=ax, fraction=0.04, label="MAPE % (log scale)")
save(fig, "fig1_mape_heatmap.png")

# ---------------------------------------------- fig 2: payload_out scatter, seed 0
d = fp[(fp.scheme == "payload_out") & (fp.seed == 0)].copy()
d["payload"] = d["fold"].str.split("=").str[1].astype(float).astype(int)
show = ["physics", "ridge", "lgbm", "hybrid_physics_lgbm"]
pal = {0: BLUE, 250: ORANGE, 500: AQUA}
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
shown = d[d.model.isin(show)]
lo, hi = shown[["energy_true_kj", "energy_pred_kj"]].min().min(), shown[["energy_true_kj", "energy_pred_kj"]].max().max()
for ax, m in zip(axes, show):
    s = d[d.model == m]
    ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--")
    for p, c in pal.items():
        q = s[s.payload == p]
        ax.scatter(q.energy_true_kj, q.energy_pred_kj, s=14, color=c, alpha=0.8,
                   edgecolor="white", linewidth=0.4, label=f"{p} g held out")
    err = (100 * (s.energy_pred_kj - s.energy_true_kj).abs() / s.energy_true_kj).mean()
    ax.set_title(f"{LABEL[m]}  (MAPE {err:.1f}%)", loc="left", color=TEXT, fontsize=10)
    ax.set_xlabel("True energy (kJ)")
axes[0].set_ylabel("Predicted energy (kJ)")
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Unseen payload: each payload level is predicted by a model that never saw it",
             x=0.01, y=1.04, ha="left", color=TEXT, fontsize=11)
save(fig, "fig2_payload_out_scatter.png")

# ------------------------------------------------ fig 3: payload_out signed bias
b = folds[folds.scheme == "payload_out"].copy()
b["payload"] = b["fold"].str.split("=").str[1].astype(float).astype(int)
bias = b.groupby(["model", "payload"])["energy_bias_pct"].mean().unstack().loc[MODELS]
fig, ax = plt.subplots(figsize=(8, 3.8))
w = 0.13
colors = [TEXT2, BLUE, AQUA, ORANGE, MAGENTA, GREEN]
x = np.arange(3)
for k, (m, c) in enumerate(zip(MODELS, colors)):
    vals = np.clip(bias.loc[m].values, -20, 20)
    ax.bar(x + (k - 2.5) * w, vals, width=w * 0.92, color=c, label=LABEL[m])
    for xi, v, raw in zip(x + (k - 2.5) * w, vals, bias.loc[m].values):
        if abs(raw) > 20:
            ax.text(xi, v + (0.8 if v > 0 else -0.8), f"{raw:+.0f}", ha="center",
                    va="bottom" if v > 0 else "top", fontsize=7, color=TEXT)
ax.axhline(0, color=TEXT, lw=0.8)
ax.set_xticks(x, ["0 g held out\n(extrapolate down)", "250 g held out\n(interpolate)",
                  "500 g held out\n(extrapolate up)"])
ax.set_ylabel("Energy bias (%)  (+ = overestimate)")
ax.set_ylim(-22, 22)
ax.grid(axis="x", visible=False)
ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
ax.set_title("Trees cannot extrapolate or interpolate mass: bias by held-out payload (clipped at ±20%)",
             loc="left", color=TEXT, fontsize=10)
save(fig, "fig3_payload_out_bias.png")

# ----------------------------------------------- fig 4: random vs flight (dumbbell)
r = mape[["random", "flight"]]
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for i, m in enumerate(MODELS):
    a, f = r.loc[m, "random"], r.loc[m, "flight"]
    ax.plot([a, f], [i, i], color=GRID, lw=3, zorder=1)
    ax.scatter(a, i, color=ORANGE, s=50, zorder=2, label="Random rows" if i == 0 else None)
    ax.scatter(f, i, color=BLUE, s=50, zorder=2, label="Unseen flights" if i == 0 else None)
    ax.text(max(a, f) + 0.05, i, f"{100 * (f - a) / a:+.0f}%", va="center", fontsize=8, color=TEXT2)
ax.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
ax.set_xlabel("Flight-energy MAPE (%)")
ax.set_title("How much the random split flatters each model", loc="left", color=TEXT)
ax.legend(loc="upper right", fontsize=8)
ax.grid(axis="y", visible=False)
save(fig, "fig4_random_vs_flight.png")

# ------------------------------------------------------------------ fig 5: SHAP
# One representative split: fold 0 of the flight scheme (seed 0). TreeSHAP via LightGBM's
# built-in pred_contrib; values are in watts and computed on the held-out flights.
print("  training models for SHAP (flight split, fold 0) ...")
df = build_table()
y = df["power_w"].to_numpy()
_, tr, te = next(splits(df, "flight", 0))
test = df.iloc[te].sample(n=min(20000, len(te)), random_state=0)

pure = LGBMRegressor(**lgbm_params(0)).fit(df.iloc[tr][FEATURES], y[tr])
shap_pure = pure.predict(test[FEATURES], pred_contrib=True)[:, :-1]

hyb = HybridModel(0).fit(df.iloc[tr], y[tr])
xin = hyb._inputs(test, hyb.physics.predict(test))
shap_res = hyb.residual.predict(xin, pred_contrib=True)[:, :-1]

imp = pd.DataFrame({
    "feature": FEATURES + ["physics_pred"],
    "lgbm_mean_abs_shap_w": list(np.abs(shap_pure).mean(0)) + [np.nan],
    "hybrid_residual_mean_abs_shap_w": np.abs(shap_res).mean(0),
})
imp.to_csv(RES / "shap_importance.csv", index=False)
print("  -> results/shap_importance.csv")
print(f"  physics coefficients (fold 0): {np.round(hyb.physics.coef_, 4).tolist()}")
print(f"  residual std on test: {np.std(y[te] - hyb.physics.predict(df.iloc[te])):.1f} W, "
      f"power std: {np.std(y[te]):.1f} W")

fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"wspace": 0.45})
for ax, col, title, color in (
        (axes[0], "lgbm_mean_abs_shap_w", "Pure LightGBM: what predicts power", BLUE),
        (axes[1], "hybrid_residual_mean_abs_shap_w", "Hybrid: what corrects the physics model", ORANGE)):
    s = imp.set_index("feature")[col].dropna().sort_values()
    ax.barh(range(len(s)), s.values, color=color, height=0.6)
    ax.set_yticks(range(len(s)), s.index)
    for i, v in enumerate(s.values):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=8, color=TEXT)
    ax.set_xlabel("Mean |SHAP| (W) on held-out flights")
    ax.set_title(title, loc="left", color=TEXT, fontsize=10)
    ax.grid(axis="y", visible=False)
save(fig, "fig5_shap.png")
