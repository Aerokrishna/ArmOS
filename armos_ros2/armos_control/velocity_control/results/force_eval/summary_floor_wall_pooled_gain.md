# Force nullspace objectives: evaluation

50 floor (push [0, 0, -1]) and 50 wall (push [1, 0, 0]) starts, random IK seeds, 15 cm reach to the surface, then 5 N → 60 N in 6 s. Gains (median |N z| = 0.15 rad/s at the starts): force_distribution 6.38, force_max 15.5. Runtime 11.1 min.

- **F_cap**: static force capacity along u at the start of the ramp (largest push before a joint torque limit, gravity included). Higher is better.
- **load60**: worst joint |τ|/τ_max at the 60 N hold (measured). Lower is better.
- **lost**: |F − F_target| > 5 N at some point in contact. **slip**: TCP motion across u in contact.
- **peak**: worst |τ|/τ_max anywhere after the fade-in (transients). > 1 = over a torque limit.
- Δ are paired against `none` from the same start; p = Wilcoxon signed-rank on the paired Δ.

## floor (50 starts)

| mode | done | F_cap median [N] | ΔF_cap median (IQR) [%] | F_cap +5 % / −5 % | p | load60 median | Δload60 median | load60 better / worse (>0.02) | p | lost | slip > 5 mm | f_err median [N] | peak median | peak > 1 | posture change [rad] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 50/50 | 162 | – | – | – | 0.262 | – | – | – | 0 | 0 | 1.08 | 0.51 | 0 | 0.53 |
| during_dist | 50/50 | 162 | +0.0 (-0.0, +0.0) | 0 / 0 | 0.71 | 0.273 | +0.008 | 9 / 17 | 0.2 | 0 | 0 | 1.00 | 0.47 | 0 | 0.84 |
| during_max | 50/50 | 162 | +0.0 (-0.0, +0.0) | 0 / 0 | 0.58 | 0.266 | -0.001 | 13 / 13 | 0.73 | 0 | 0 | 1.05 | 0.51 | 0 | 0.71 |
| pre_dist | 50/50 | 162 | +0.0 (-0.0, +0.0) | 0 / 0 | 0.72 | 0.258 | -0.001 | 0 / 0 | 4.4e-05 | 0 | 0 | 1.00 | 0.48 | 0 | 0.72 |
| pre_max | 50/50 | 162 | +0.0 (-0.0, +0.0) | 0 / 0 | 0.38 | 0.260 | -0.000 | 0 / 0 | 0.25 | 0 | 0 | 1.05 | 0.51 | 0 | 0.67 |

Weakest quarter of the starts (pure-DLS F_cap ≤ 161 N, 13 starts):

| mode | ΔF_cap median [%] | Δload60 median | lost |
|---|---|---|---|
| during_dist | +0.0 | -0.001 | 0 |
| during_max | +0.0 | -0.014 | 0 |
| pre_dist | +0.0 | -0.000 | 0 |
| pre_max | +0.0 | +0.000 | 0 |

Bottleneck joint at 60 N with pure DLS: j6: 50.

## wall (50 starts)

| mode | done | F_cap median [N] | ΔF_cap median (IQR) [%] | F_cap +5 % / −5 % | p | load60 median | Δload60 median | load60 better / worse (>0.02) | p | lost | slip > 5 mm | f_err median [N] | peak median | peak > 1 | posture change [rad] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 50/50 | 139 | – | – | – | 0.429 | – | – | – | 0 | 0 | 0.50 | 0.46 | 0 | 0.70 |
| during_dist | 48/50 | 149 | +0.1 (-0.3, +3.9) | 9 / 0 | 0.025 | 0.364 | -0.010 | 22 / 1 | 0.00013 | 9 | 7 | 0.49 | 0.46 | 10 | 1.03 |
| during_max | 40/50 | 155 | +1.2 (+0.3, +6.7) | 14 / 0 | 1.8e-12 | nan | +nan | 14 / 9 | 0.14 | 8 | 10 | 0.52 | 0.50 | 11 | 1.16 |
| pre_dist | 50/50 | 148 | +0.1 (-0.2, +3.0) | 6 / 0 | 0.013 | 0.387 | -0.002 | 17 / 1 | 0.0019 | 1 | 3 | 0.47 | 0.48 | 6 | 1.01 |
| pre_max | 50/50 | 154 | +1.7 (+0.4, +6.2) | 19 / 0 | 1.8e-15 | nan | +nan | 10 / 6 | 0.013 | 1 | 8 | 0.56 | 0.56 | 16 | 1.03 |

Weakest quarter of the starts (pure-DLS F_cap ≤ 121 N, 13 starts):

| mode | ΔF_cap median [%] | Δload60 median | lost |
|---|---|---|---|
| during_dist | +0.0 | -0.048 | 4 |
| during_max | +3.2 | +nan | 8 |
| pre_dist | +0.1 | -0.000 | 1 |
| pre_max | +1.3 | +nan | 1 |

Bottleneck joint at 60 N with pure DLS: j2: 6, j4: 2, j6: 42.
