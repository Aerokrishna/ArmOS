**Median over all 20 trajectories**

| mode | min σ ratio | min w | min limit margin | mean ‖q−q_home‖ | RMS e_pos [mm] | max e_pos [mm] | joint path [rad] | limit guard on | ‖Nz‖/‖z‖ | failed |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0491 | 0.0451 | 0.109 | 1.30 | 1.63 | 4.0 | 9.09 | 0.0% | – | 5/20 |
| joint_limits | 0.0485 | 0.0452 | 0.108 | 1.30 | 1.63 | 3.9 | 9.17 | 0.0% | 0.10 | 5/20 |
| singularity | 0.0504 | 0.0451 | 0.109 | 1.28 | 1.62 | 3.9 | 9.14 | 0.0% | 0.08 | 5/20 |
| manipulability | 0.0490 | 0.0451 | 0.109 | 1.28 | 1.62 | 3.9 | 9.15 | 0.0% | 0.08 | 5/20 |
| posture | 0.0627 | 0.0468 | 0.108 | 1.29 | 1.63 | 3.9 | 9.10 | 0.0% | 0.06 | 5/20 |

**Median over hard 10 trajectories**

| mode | min σ ratio | min w | min limit margin | mean ‖q−q_home‖ | RMS e_pos [mm] | max e_pos [mm] | joint path [rad] | limit guard on | ‖Nz‖/‖z‖ | failed |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0185 | 0.0252 | 0.120 | 1.43 | 3.51 | 14.6 | 11.65 | 0.0% | – | 4/10 |
| joint_limits | 0.0186 | 0.0250 | 0.121 | 1.44 | 3.51 | 14.6 | 11.80 | 0.0% | 0.06 | 4/10 |
| singularity | 0.0187 | 0.0251 | 0.121 | 1.41 | 3.47 | 14.4 | 11.54 | 0.0% | 0.07 | 4/10 |
| manipulability | 0.0187 | 0.0251 | 0.121 | 1.41 | 3.47 | 14.4 | 11.55 | 0.0% | 0.09 | 4/10 |
| posture | 0.0182 | 0.0240 | 0.121 | 1.42 | 3.49 | 14.5 | 11.71 | 0.0% | 0.09 | 4/10 |

**Median over easy 10 trajectories**

| mode | min σ ratio | min w | min limit margin | mean ‖q−q_home‖ | RMS e_pos [mm] | max e_pos [mm] | joint path [rad] | limit guard on | ‖Nz‖/‖z‖ | failed |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0964 | 0.0499 | 0.108 | 0.89 | 0.89 | 1.5 | 7.41 | 0.0% | – | 1/10 |
| joint_limits | 0.0927 | 0.0495 | 0.105 | 0.89 | 0.96 | 1.7 | 7.67 | 0.0% | 0.11 | 1/10 |
| singularity | 0.0989 | 0.0501 | 0.106 | 0.89 | 0.89 | 1.5 | 7.56 | 0.0% | 0.09 | 1/10 |
| manipulability | 0.0981 | 0.0505 | 0.106 | 0.89 | 0.89 | 1.5 | 7.54 | 0.0% | 0.07 | 1/10 |
| posture | 0.0925 | 0.0524 | 0.106 | 0.89 | 0.90 | 1.5 | 7.56 | 0.0% | 0.04 | 1/10 |

**Per trajectory: RMS position error [mm] (FAIL = |e_pos| > 20 mm or |e_rot| > 0.1 rad at some point)**

| traj | kind | hard | none | joint_limits | singularity | manipulability | posture |
|---|---|---|---|---|---|---|---|
| T00 | p2p-linear |  | 0.7 | 1.0 | 0.6 | 0.7 | 0.8 |
| T01 | p2p-linear | yes | 37.4 FAIL | 36.8 FAIL | 38.1 FAIL | 35.2 FAIL | 35.5 FAIL |
| T02 | p2p-linear |  | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 |
| T03 | p2p-linear | yes | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 |
| T04 | p2p-linear |  | 0.9 | 1.0 | 0.9 | 0.9 | 0.9 |
| T05 | p2p-cosine | yes | 0.8 | 0.9 | 0.7 | 0.7 | 0.8 |
| T06 | p2p-cosine |  | 0.7 | 0.8 | 0.7 | 0.7 | 0.7 |
| T07 | p2p-cosine | yes | 199.4 FAIL | 211.3 FAIL | 195.0 FAIL | 192.2 FAIL | 198.3 FAIL |
| T08 | p2p-cosine |  | 111.8 FAIL | 95.3 FAIL | 112.5 FAIL | 112.7 FAIL | 129.5 FAIL |
| T09 | p2p-cosine | yes | 37.3 FAIL | 37.4 FAIL | 37.0 FAIL | 36.2 FAIL | 36.8 FAIL |
| T10 | sine |  | 1.1 | 1.1 | 1.1 | 1.1 | 1.1 |
| T11 | sine | yes | 3.6 | 3.5 | 3.5 | 3.5 | 3.5 |
| T12 | sine |  | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 |
| T13 | sine | yes | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 |
| T14 | sine |  | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 |
| T15 | sine | yes | 20.1 FAIL | 20.1 FAIL | 20.1 FAIL | 20.1 FAIL | 20.1 FAIL |
| T16 | sine |  | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 |
| T17 | sine | yes | 3.5 | 3.5 | 3.4 | 3.4 | 3.4 |
| T18 | sine |  | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| T19 | sine | yes | 2.1 | 2.1 | 2.1 | 2.1 | 2.1 |
