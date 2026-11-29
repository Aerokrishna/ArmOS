# Force nullspace objectives: evaluation

10 tilt20, 10 tilt40 starts (floor / tiltNN: push [0, 0, -1], tiltNN = tool NN deg off vertical; wall: push [1, 0, 0]), random IK seeds, 15 cm reach to the surface, then 5 N → 60 N in 6 s. Gains (median |N z| = 0.15 rad/s at the starts): tilt20/force_distribution 2.25, tilt20/force_max 1.21, tilt40/force_distribution 1.65, tilt40/force_max 0.903. Runtime 2.7 min.

- **F_cap**: static force capacity along u at the start of the ramp (largest push before a joint torque limit, gravity included). Higher is better.
- **load60**: worst joint |τ|/τ_max at the 60 N hold (measured). Lower is better.
- **lost**: |F − F_target| > 5 N at some point in contact. **slip**: TCP motion across u in contact.
- **peak**: worst |τ|/τ_max anywhere after the fade-in (transients). > 1 = over a torque limit.
- Δ are paired against `none` from the same start; p = Wilcoxon signed-rank on the paired Δ.

## tilt20 (10 starts)

| mode | done | F_cap median [N] | ΔF_cap median (IQR) [%] | F_cap +5 % / −5 % | p | load60 median | Δload60 median | load60 better / worse (>0.02) | p | lost | slip > 5 mm | f_err median [N] | peak median | peak > 1 | posture change [rad] | limit guard on >1 % | pose err at contact > 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 10/10 | 193 | – | – | – | 0.220 | – | – | – | 0 | 0 | 1.62 | 0.57 | 0 | 0.48 | 0 | 0 |
| during_dist | 8/10 | 204 | +4.3 (+1.2, +25.5) | 4 / 0 | 0.055 | 0.180 | -0.007 | 3 / 0 | 0.016 | 2 | 2 | 1.91 | 0.60 | 1 | 0.95 | 2 | 1 |
| during_max | 9/10 | 258 | +12.1 (+3.5, +28.7) | 6 / 0 | 0.0039 | 0.154 | -0.043 | 6 / 0 | 0.039 | 0 | 0 | 1.66 | 0.59 | 0 | 1.02 | 0 | 0 |
| pre_dist | 10/10 | 216 | +4.1 (+0.1, +21.2) | 5 / 0 | 0.084 | 0.172 | -0.030 | 5 / 0 | 0.037 | 0 | 0 | 1.78 | 0.60 | 1 | 0.70 | 3 | 3 |
| pre_max | 10/10 | 219 | +17.9 (+3.9, +25.6) | 7 / 0 | 0.002 | 0.159 | -0.042 | 6 / 0 | 0.049 | 1 | 1 | 1.80 | 0.59 | 0 | 0.86 | 1 | 1 |

Weakest quarter of the starts (pure-DLS F_cap ≤ 147 N, 3 starts):

| mode | ΔF_cap median [%] | Δload60 median | lost |
|---|---|---|---|
| during_dist | +25.1 | -0.053 | 0 |
| during_max | +28.7 | -0.061 | 0 |
| pre_dist | +22.6 | -0.070 | 0 |
| pre_max | +24.8 | -0.076 | 0 |

Bottleneck joint at 60 N with pure DLS: j2: 3, j5: 1, j6: 6.

## tilt40 (10 starts)

| mode | done | F_cap median [N] | ΔF_cap median (IQR) [%] | F_cap +5 % / −5 % | p | load60 median | Δload60 median | load60 better / worse (>0.02) | p | lost | slip > 5 mm | f_err median [N] | peak median | peak > 1 | posture change [rad] | limit guard on >1 % | pose err at contact > 5 mm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 10/10 | 118 | – | – | – | 0.463 | – | – | – | 0 | 0 | 1.53 | 0.55 | 0 | 0.43 | 0 | 0 |
| during_dist | 10/10 | 172 | +9.3 (+0.2, +66.4) | 5 / 2 | 0.064 | 0.389 | -0.063 | 6 / 3 | 0.13 | 2 | 2 | 1.41 | 0.63 | 1 | 0.94 | 3 | 0 |
| during_max | 9/10 | 203 | +14.2 (+5.4, +94.9) | 7 / 0 | 0.0039 | 0.325 | -0.082 | 8 / 1 | 0.012 | 0 | 0 | 1.24 | 0.59 | 1 | 0.80 | 1 | 0 |
| pre_dist | 10/10 | 173 | +9.3 (+0.2, +72.4) | 5 / 1 | 0.064 | 0.373 | -0.037 | 5 / 1 | 0.064 | 0 | 0 | 1.39 | 0.60 | 0 | 0.80 | 1 | 0 |
| pre_max | 10/10 | 186 | +16.3 (+5.5, +76.3) | 7 / 0 | 0.002 | 0.353 | -0.079 | 7 / 0 | 0.002 | 0 | 0 | 1.39 | 0.59 | 1 | 0.82 | 2 | 1 |

Weakest quarter of the starts (pure-DLS F_cap ≤ 102 N, 3 starts):

| mode | ΔF_cap median [%] | Δload60 median | lost |
|---|---|---|---|
| during_dist | +0.1 | -0.147 | 1 |
| during_max | +14.2 | -0.082 | 0 |
| pre_dist | +0.1 | -0.001 | 0 |
| pre_max | +14.0 | -0.081 | 0 |

Bottleneck joint at 60 N with pure DLS: j5: 5, j6: 5.
