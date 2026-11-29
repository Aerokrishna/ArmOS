# Force nullspace objectives: evaluation

10 tilt60 starts (floor / tiltNN: push [0, 0, -1], tiltNN = tool NN deg off vertical; wall: push [1, 0, 0]), random IK seeds, 15 cm reach to the surface, then 5 N → 60 N in 6 s. Gains (median |N z| = 0.15 rad/s at the starts): tilt60/force_distribution 1.92, tilt60/force_max 1.56. Runtime 0.8 min.

- **F_cap**: static force capacity along u at the start of the ramp (largest push before a joint torque limit, gravity included). Higher is better.
- **load60**: worst joint |τ|/τ_max at the 60 N hold (measured). Lower is better.
- **lost**: |F − F_target| > 5 N at some point in contact. **slip**: TCP motion across u in contact.
- **peak**: worst |τ|/τ_max anywhere after the fade-in (transients). > 1 = over a torque limit.
- Δ are paired against `none` from the same start; p = Wilcoxon signed-rank on the paired Δ.

## tilt60 (10 starts)

| mode | done | F_cap median [N] | ΔF_cap median (IQR) [%] | F_cap +5 % / −5 % | p | load60 median | Δload60 median | load60 better / worse (>0.02) | p | lost | slip > 5 mm | f_err median [N] | peak median | peak > 1 | posture change [rad] | limit guard on >1 % | pose err at contact > 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 10/10 | 94 | – | – | – | 0.604 | – | – | – | 0 | 0 | 1.13 | 0.65 | 0 | 0.45 | 0 | 0 |
| during_dist | 9/10 | 142 | +32.5 (-0.0, +44.9) | 5 / 1 | 0.074 | 0.603 | +0.005 | 2 / 3 | 0.57 | 2 | 2 | 1.06 | 0.64 | 2 | 0.90 | 2 | 2 |
| during_max | 10/10 | 140 | +27.1 (+3.1, +57.1) | 6 / 0 | 0.002 | 0.408 | -0.042 | 8 / 1 | 0.0098 | 2 | 1 | 1.10 | 0.62 | 2 | 0.99 | 2 | 2 |
| pre_dist | 10/10 | 129 | +17.9 (+0.0, +57.7) | 5 / 1 | 0.049 | 0.436 | -0.020 | 5 / 0 | 0.11 | 3 | 3 | 1.14 | 0.63 | 2 | 0.97 | 3 | 3 |
| pre_max | 10/10 | 148 | +29.1 (+2.5, +64.4) | 6 / 0 | 0.002 | 0.401 | -0.023 | 5 / 1 | 0.02 | 1 | 1 | 1.10 | 0.63 | 2 | 0.99 | 2 | 1 |

Weakest quarter of the starts (pure-DLS F_cap ≤ 90 N, 3 starts):

| mode | ΔF_cap median [%] | Δload60 median | lost |
|---|---|---|---|
| during_dist | +16.2 | -0.077 | 0 |
| during_max | +5.7 | -0.044 | 0 |
| pre_dist | +3.9 | -0.041 | 1 |
| pre_max | +5.6 | -0.035 | 0 |

Bottleneck joint at 60 N with pure DLS: j2: 1, j5: 2, j6: 6, j7: 1.
