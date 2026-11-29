# Force nullspace objectives: evaluation

0 floor (push [0, 0, -1]) and 50 wall (push [1, 0, 0]) starts, random IK seeds, 15 cm reach to the surface, then 5 N → 60 N in 6 s. Gains (median |N z| = 0.15 rad/s at the starts): wall/force_distribution 5.87, wall/force_max 5.05. Runtime 6.0 min.

- **F_cap**: static force capacity along u at the start of the ramp (largest push before a joint torque limit, gravity included). Higher is better.
- **load60**: worst joint |τ|/τ_max at the 60 N hold (measured). Lower is better.
- **lost**: |F − F_target| > 5 N at some point in contact. **slip**: TCP motion across u in contact.
- **peak**: worst |τ|/τ_max anywhere after the fade-in (transients). > 1 = over a torque limit.
- Δ are paired against `none` from the same start; p = Wilcoxon signed-rank on the paired Δ.

## wall (50 starts)

| mode | done | F_cap median [N] | ΔF_cap median (IQR) [%] | F_cap +5 % / −5 % | p | load60 median | Δload60 median | load60 better / worse (>0.02) | p | lost | slip > 5 mm | f_err median [N] | peak median | peak > 1 | posture change [rad] | limit guard on >1 % | pose err at contact > 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 50/50 | 139 | – | – | – | 0.429 | – | – | – | 0 | 0 | 0.50 | 0.46 | 0 | 0.70 | 0 | 0 |
| during_dist | 48/50 | 149 | +0.1 (-0.3, +3.9) | 8 / 0 | 0.023 | 0.363 | -0.010 | 22 / 0 | 0.00013 | 8 | 7 | 0.49 | 0.45 | 10 | 1.03 | 9 | 2 |
| during_max | 44/50 | 154 | +0.8 (+0.2, +5.5) | 13 / 0 | 1.1e-13 | 0.341 | -0.002 | 17 / 10 | 0.11 | 9 | 7 | 0.63 | 0.55 | 9 | 0.93 | 10 | 2 |
| pre_dist | 50/50 | 148 | +0.1 (-0.3, +3.0) | 6 / 0 | 0.016 | 0.387 | -0.002 | 16 / 1 | 0.0014 | 1 | 3 | 0.47 | 0.48 | 6 | 1.00 | 6 | 4 |
| pre_max | 50/50 | 153 | +0.9 (+0.1, +5.6) | 17 / 0 | 1.8e-15 | 0.392 | -0.003 | 18 / 4 | 3.3e-05 | 2 | 6 | 0.49 | 0.50 | 8 | 0.95 | 10 | 7 |

Weakest quarter of the starts (pure-DLS F_cap ≤ 121 N, 13 starts):

| mode | ΔF_cap median [%] | Δload60 median | lost |
|---|---|---|---|
| during_dist | +0.0 | -0.049 | 4 |
| during_max | +0.3 | +0.010 | 5 |
| pre_dist | +0.1 | -0.000 | 1 |
| pre_max | +0.3 | -0.002 | 1 |

Bottleneck joint at 60 N with pure DLS: j2: 6, j4: 2, j6: 42.
