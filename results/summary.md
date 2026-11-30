# Flight-energy MAPE (%), mean ± sd over seeds

| scheme       | physics     | ridge       | rf          | lgbm        | mlp          | hybrid_physics_lgbm   |
|:-------------|:------------|:------------|:------------|:------------|:-------------|:----------------------|
| random       | 2.55 ± 0.01 | 2.10 ± 0.00 | 1.45 ± 0.01 | 1.42 ± 0.01 | 1.64 ± 0.01  | 1.43 ± 0.01           |
| flight       | 2.45 ± 0.00 | 2.04 ± 0.01 | 1.80 ± 0.01 | 1.74 ± 0.01 | 1.85 ± 0.03  | 1.73 ± 0.01           |
| payload_out  | 3.04 ± 0.00 | 2.08 ± 0.00 | 9.31 ± 0.01 | 9.46 ± 0.02 | 37.34 ± 4.28 | 2.47 ± 0.02           |
| speed_out    | 2.59 ± 0.00 | 2.05 ± 0.00 | 1.95 ± 0.01 | 1.96 ± 0.02 | 2.00 ± 0.10  | 1.84 ± 0.01           |
| altitude_out | 2.51 ± 0.00 | 2.11 ± 0.00 | 1.98 ± 0.00 | 1.98 ± 0.07 | 2.03 ± 0.10  | 2.06 ± 0.02           |

# Paired tests: hybrid_physics_lgbm vs others (per-flight energy APE, pp)

| scheme       | comparison                    |   mean_diff_pp | 95% CI           |   hybrid_better_share |   p_holm |
|:-------------|:------------------------------|---------------:|:-----------------|----------------------:|---------:|
| flight       | hybrid_physics_lgbm - physics |          -0.71 | [-0.97, -0.45]   |                  0.64 |  5.4e-06 |
| flight       | hybrid_physics_lgbm - ridge   |          -0.3  | [-0.45, -0.15]   |                  0.59 |  0.0036  |
| flight       | hybrid_physics_lgbm - rf      |          -0.07 | [-0.14, +0.01]   |                  0.55 |  0.21    |
| flight       | hybrid_physics_lgbm - lgbm    |          -0.01 | [-0.03, +0.02]   |                  0.48 |  0.95    |
| flight       | hybrid_physics_lgbm - mlp     |          -0.11 | [-0.21, -0.02]   |                  0.59 |  0.044   |
| payload_out  | hybrid_physics_lgbm - physics |          -0.56 | [-0.82, -0.30]   |                  0.61 |  0.00015 |
| payload_out  | hybrid_physics_lgbm - ridge   |           0.39 | [+0.12, +0.65]   |                  0.37 |  0.0012  |
| payload_out  | hybrid_physics_lgbm - rf      |          -6.82 | [-7.17, -6.46]   |                  0.99 |  1.1e-30 |
| payload_out  | hybrid_physics_lgbm - lgbm    |          -6.97 | [-7.21, -6.70]   |                  0.99 |  1.1e-30 |
| payload_out  | hybrid_physics_lgbm - mlp     |         -34.77 | [-37.82, -31.61] |                  0.99 |  1.1e-30 |
| speed_out    | hybrid_physics_lgbm - physics |          -0.75 | [-1.05, -0.45]   |                  0.66 |  1.1e-05 |
| speed_out    | hybrid_physics_lgbm - ridge   |          -0.21 | [-0.37, -0.05]   |                  0.58 |  0.041   |
| speed_out    | hybrid_physics_lgbm - rf      |          -0.1  | [-0.21, +0.00]   |                  0.53 |  0.096   |
| speed_out    | hybrid_physics_lgbm - lgbm    |          -0.12 | [-0.18, -0.05]   |                  0.57 |  0.0045  |
| speed_out    | hybrid_physics_lgbm - mlp     |          -0.16 | [-0.29, -0.04]   |                  0.57 |  0.072   |
| altitude_out | hybrid_physics_lgbm - physics |          -0.45 | [-0.72, -0.19]   |                  0.61 |  0.005   |
| altitude_out | hybrid_physics_lgbm - ridge   |          -0.05 | [-0.24, +0.13]   |                  0.55 |  0.79    |
| altitude_out | hybrid_physics_lgbm - rf      |           0.07 | [-0.05, +0.19]   |                  0.48 |  0.79    |
| altitude_out | hybrid_physics_lgbm - lgbm    |           0.08 | [+0.03, +0.13]   |                  0.46 |  0.15    |
| altitude_out | hybrid_physics_lgbm - mlp     |           0.03 | [-0.13, +0.19]   |                  0.55 |  0.95    |
