# Force PoC: joint torques pushing on the floor / a wall

Push along u (floor [0, 0, -1], wall [1, 0, 0]), 5 N then ramp to 60 N. Gains (median |N z| = 0.15 rad/s at the starts): force_distribution 8.89, force_max 34.7. Load = |tau_i| / tau_max_i averaged over the 60 N hold; tau_max = [87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0].

## floor

| run | mode | F hold [N] | max load (joint) | rms load | first > limit at F [N] | ‖q_end − q0‖ [rad] | TCP drift [mm] | F rms err [N] |
|---|---|---|---|---|---|---|---|---|
| floor_00 | none | 60.0 | 0.26 (j6) | 0.13 | – | 0.03 | 0.1 | 0.69 |
| floor_00 | force_distribution | 60.0 | 0.28 (j6) | 0.13 | – | 0.10 | 0.1 | 0.71 |
| floor_00 | force_max | 58.7 | 0.24 (j6) | 0.11 | 0 | 0.55 | 31.1 | 2.10 |
| floor_01 | none | 60.0 | 0.27 (j6) | 0.12 | – | 0.03 | 0.1 | 0.66 |
| floor_01 | force_distribution | 60.0 | 0.30 (j6) | 0.14 | 0 | 0.48 | 0.1 | 0.66 |
| floor_01 | force_max | 60.0 | 0.25 (j6) | 0.12 | 0 | 0.25 | 0.1 | 0.65 |
| floor_02 | none | 60.0 | 0.26 (j6) | 0.12 | – | 0.03 | 0.1 | 0.66 |
| floor_02 | force_distribution | 60.0 | 0.25 (j6) | 0.12 | – | 0.10 | 0.1 | 0.64 |
| floor_02 | force_max | 60.0 | 0.22 (j6) | 0.11 | 0 | 0.96 | 0.1 | 0.65 |
| floor_03 | none | 60.0 | 0.24 (j6) | 0.11 | – | 0.03 | 0.1 | 0.55 |
| floor_03 | force_distribution | 60.0 | 0.21 (j6) | 0.11 | – | 0.17 | 0.1 | 0.54 |
| floor_03 | force_max | 60.0 | 0.22 (j6) | 0.11 | 0 | 0.19 | 0.1 | 0.55 |
| floor_04 | none | 60.0 | 0.27 (j6) | 0.12 | – | 0.02 | 0.1 | 0.89 |
| floor_04 | force_distribution | 60.0 | 0.30 (j6) | 0.14 | 1 | 1.49 | 0.1 | 0.81 |
| floor_04 | force_max | 60.1 | 0.26 (j6) | 0.12 | – | 0.29 | 0.1 | 0.87 |
| floor_05 | none | 60.0 | 0.25 (j6) | 0.10 | – | 0.03 | 0.1 | 0.72 |
| floor_05 | force_distribution | 60.0 | 0.29 (j6) | 0.12 | – | 1.96 | 0.1 | 0.59 |
| floor_05 | force_max | 60.1 | 0.28 (j6) | 0.11 | – | 1.10 | 0.1 | 0.72 |
| floor_06 | none | 60.0 | 0.26 (j6) | 0.10 | – | 0.03 | 0.1 | 0.63 |
| floor_06 | force_distribution | 60.0 | 0.26 (j6) | 0.12 | 0 | 1.72 | 0.2 | 0.47 |
| floor_06 | force_max | 60.0 | 0.28 (j6) | 0.13 | – | 1.48 | 0.1 | 0.49 |
| floor_07 | none | 60.0 | 0.26 (j6) | 0.13 | – | 0.04 | 0.1 | 0.38 |
| floor_07 | force_distribution | 60.0 | 0.26 (j6) | 0.12 | 0 | 0.81 | 0.1 | 0.32 |
| floor_07 | force_max | 60.0 | 0.22 (j2) | 0.12 | – | 0.18 | 0.1 | 0.38 |
| floor_08 | none | 60.0 | 0.25 (j6) | 0.11 | – | 0.04 | 0.1 | 0.65 |
| floor_08 | force_distribution | 60.0 | 0.27 (j6) | 0.13 | 0 | 1.15 | 0.1 | 0.56 |
| floor_08 | force_max | 60.0 | 0.27 (j6) | 0.12 | – | 0.49 | 0.1 | 0.60 |
| floor_09 | none | 60.0 | 0.26 (j6) | 0.11 | – | 0.04 | 0.1 | 0.45 |
| floor_09 | force_distribution | 60.0 | 0.26 (j6) | 0.12 | 0 | 0.28 | 0.1 | 0.46 |
| floor_09 | force_max | 60.0 | 0.23 (j6) | 0.11 | – | 0.32 | 0.1 | 0.47 |

| mode | median max load | max load lower than pure DLS | median rms load | runs over a limit | median posture change [rad] |
|---|---|---|---|---|---|
| none | 0.26 | – | 0.12 | 0/10 | 0.03 |
| force_distribution | 0.27 | 5/10 | 0.12 | 6/10 | 0.65 |
| force_max | 0.25 | 7/10 | 0.11 | 4/10 | 0.40 |

## wall

| run | mode | F hold [N] | max load (joint) | rms load | first > limit at F [N] | ‖q_end − q0‖ [rad] | TCP drift [mm] | F rms err [N] |
|---|---|---|---|---|---|---|---|---|
| wall_00 | none | 60.0 | 0.58 (j6) | 0.30 | – | 0.05 | 0.2 | 0.38 |
| wall_00 | force_distribution | 61.4 | 0.53 (j6) | 0.29 | 0 | 1.28 | 5.1 | 1.13 |
| wall_00 | force_max | 60.9 | 0.53 (j6) | 0.29 | 0 | 1.22 | 4.1 | 0.67 |
| wall_01 | none | 60.0 | 0.32 (j4) | 0.21 | – | 0.03 | 0.1 | 0.28 |
| wall_01 | force_distribution | 60.0 | 0.32 (j6) | 0.19 | – | 1.77 | 0.2 | 0.67 |
| wall_01 | force_max | 60.0 | 0.31 (j6) | 0.19 | – | 1.13 | 0.2 | 0.28 |
| wall_02 | none | 60.0 | 0.32 (j4) | 0.19 | – | 0.04 | 0.1 | 0.27 |
| wall_02 | force_distribution | 60.0 | 0.32 (j6) | 0.21 | – | 0.99 | 0.1 | 0.25 |
| wall_02 | force_max | 60.0 | 0.32 (j4) | 0.20 | – | 1.61 | 0.1 | 0.27 |
| wall_03 | none | 60.0 | 0.38 (j6) | 0.25 | – | 0.03 | 0.1 | 0.28 |
| wall_03 | force_distribution | 60.0 | 0.42 (j2) | 0.24 | 0 | 0.91 | 0.2 | 0.30 |
| wall_03 | force_max | 81.3 | 0.51 (j2) | 0.29 | 0 | 1.96 | 9.1 | 20.81 |
| wall_04 | none | 60.0 | 0.33 (j4) | 0.20 | – | 0.03 | 0.1 | 0.25 |
| wall_04 | force_distribution | 60.0 | 0.33 (j4) | 0.20 | – | 0.09 | 0.1 | 0.25 |
| wall_04 | force_max | 60.0 | 0.33 (j4) | 0.20 | – | 0.48 | 0.1 | 0.25 |
| wall_05 | none | 60.0 | 0.36 (j6) | 0.22 | – | 0.04 | 0.1 | 0.27 |
| wall_05 | force_distribution | 60.0 | 0.33 (j4) | 0.20 | 0 | 1.61 | 0.3 | 0.25 |
| wall_05 | force_max | 60.3 | 0.33 (j4) | 0.20 | 0 | 2.07 | 0.5 | 0.27 |
| wall_06 | none | 60.0 | 0.33 (j6) | 0.20 | – | 0.04 | 0.1 | 0.28 |
| wall_06 | force_distribution | 60.0 | 0.33 (j4) | 0.21 | 0 | 1.78 | 0.2 | 0.27 |
| wall_06 | force_max | 60.0 | 0.33 (j4) | 0.20 | 0 | 2.15 | 0.3 | 0.27 |
| wall_07 | none | 60.0 | 0.31 (j4) | 0.21 | – | 0.04 | 0.1 | 0.26 |
| wall_07 | force_distribution | 60.0 | 0.31 (j6) | 0.20 | – | 0.49 | 0.1 | 0.26 |
| wall_07 | force_max | 60.0 | 0.33 (j2) | 0.21 | – | 0.46 | 0.1 | 0.26 |
| wall_08 | none | 60.0 | 0.32 (j4) | 0.19 | – | 0.04 | 0.1 | 0.24 |
| wall_08 | force_distribution | 60.0 | 0.32 (j4) | 0.18 | – | 0.49 | 0.1 | 0.25 |
| wall_08 | force_max | 60.0 | 0.32 (j4) | 0.19 | – | 0.56 | 0.1 | 0.24 |
| wall_09 | none | 60.0 | 0.59 (j6) | 0.34 | – | 0.03 | 0.3 | 0.55 |
| wall_09 | force_distribution | 55.8 | 0.47 (j6) | 0.28 | 0 | 1.74 | 15.9 | 4.59 |
| wall_09 | force_max | 40.8 | 0.37 (j3) | 0.25 | 6 | 1.83 | 61.6 | 19.41 |

| mode | median max load | max load lower than pure DLS | median rms load | runs over a limit | median posture change [rad] |
|---|---|---|---|---|---|
| none | 0.33 | – | 0.21 | 0/10 | 0.04 |
| force_distribution | 0.33 | 6/10 | 0.20 | 5/10 | 1.14 |
| force_max | 0.33 | 7/10 | 0.20 | 5/10 | 1.41 |

Check: RMS(measured actuator torque − (g(q) + J_vᵀ F_contact)) over the hold, median per joint [0.24, 0.36, 0.31, 0.05, 0.07, 0.03, 0.01] N m.
