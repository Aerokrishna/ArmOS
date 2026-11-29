**Median over all 20 trajectories**

| mode | min σ ratio | min w | min limit margin | mean ‖q−q_home‖ | RMS e_pos [mm] | max e_pos [mm] | joint path [rad] | limit guard on | q̇ scaled | ‖Nz‖/‖z‖ | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0491 | 0.0451 | 0.109 | 1.30 | 1.63 | 4.0 | 9.09 | 0.0% | 0.0% | – | 5/20 |
| joint_limits | 0.0482 | 0.0410 | 0.108 | 1.30 | 2.28 | 6.4 | 9.78 | 0.0% | 0.0% | 0.04 | 5/20 |
| singularity | 0.0644 | 0.0468 | 0.109 | 1.29 | 2.30 | 6.6 | 9.75 | 0.0% | 0.6% | 0.05 | 7/20 |
| manipulability | 0.0723 | 0.0468 | 0.107 | 1.30 | 2.29 | 6.6 | 9.73 | 0.0% | 0.6% | 0.04 | 7/20 |
| posture | 0.0637 | 0.0469 | 0.108 | 1.27 | 1.64 | 3.9 | 8.77 | 0.0% | 0.0% | 0.02 | 5/20 |

**Median over hard 10 trajectories**

| mode | min σ ratio | min w | min limit margin | mean ‖q−q_home‖ | RMS e_pos [mm] | max e_pos [mm] | joint path [rad] | limit guard on | q̇ scaled | ‖Nz‖/‖z‖ | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0185 | 0.0252 | 0.120 | 1.43 | 3.51 | 14.6 | 11.65 | 0.0% | 2.8% | – | 4/10 |
| joint_limits | 0.0181 | 0.0189 | 0.122 | 1.43 | 3.49 | 14.5 | 12.05 | 0.0% | 2.8% | 0.04 | 4/10 |
| singularity | 0.0202 | 0.0296 | 0.122 | 1.44 | 11.85 | 36.3 | 11.62 | 0.0% | 5.6% | 0.05 | 5/10 |
| manipulability | 0.0208 | 0.0295 | 0.122 | 1.45 | 11.85 | 36.3 | 12.14 | 0.0% | 5.6% | 0.04 | 5/10 |
| posture | 0.0177 | 0.0223 | 0.122 | 1.41 | 3.47 | 14.4 | 11.94 | 0.0% | 2.9% | 0.03 | 4/10 |

**Median over easy 10 trajectories**

| mode | min σ ratio | min w | min limit margin | mean ‖q−q_home‖ | RMS e_pos [mm] | max e_pos [mm] | joint path [rad] | limit guard on | q̇ scaled | ‖Nz‖/‖z‖ | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.0964 | 0.0499 | 0.108 | 0.89 | 0.89 | 1.5 | 7.41 | 0.0% | 0.0% | – | 1/10 |
| joint_limits | 0.0792 | 0.0467 | 0.102 | 0.91 | 1.05 | 2.2 | 9.31 | 0.0% | 0.0% | 0.04 | 1/10 |
| singularity | 0.1057 | 0.0529 | 0.086 | 1.04 | 0.90 | 1.9 | 8.09 | 0.0% | 0.0% | 0.06 | 2/10 |
| manipulability | 0.1025 | 0.0515 | 0.083 | 0.96 | 0.90 | 1.9 | 8.09 | 0.0% | 0.0% | 0.04 | 2/10 |
| posture | 0.0954 | 0.0521 | 0.105 | 0.89 | 0.92 | 1.6 | 7.68 | 0.0% | 0.0% | 0.02 | 1/10 |

**Per trajectory: RMS position error [mm] (FAIL = |e_pos| > 20 mm or |e_rot| > 0.1 rad at some point)**

| traj | kind | hard | none | joint_limits | singularity | manipulability | posture |
|---|---|---|---|---|---|---|---|
| T00 | p2p-linear |  | 0.7 | 2.9 | 0.6 | 0.6 | 0.9 |
| T01 | p2p-linear | yes | 37.4 FAIL | 33.8 FAIL | 41.4 FAIL | 21.9 FAIL | 31.2 FAIL |
| T02 | p2p-linear |  | 0.9 | 1.7 | 0.9 | 0.9 | 0.9 |
| T03 | p2p-linear | yes | 2.5 | 2.4 | 118.1 FAIL | 189.7 FAIL | 2.7 |
| T04 | p2p-linear |  | 0.9 | 1.3 | 27.0 FAIL | 41.0 FAIL | 1.0 |
| T05 | p2p-cosine | yes | 0.8 | 0.8 | 0.4 | 0.4 | 0.7 |
| T06 | p2p-cosine |  | 0.7 | 0.7 | 0.5 | 0.6 | 0.7 |
| T07 | p2p-cosine | yes | 199.4 FAIL | 242.2 FAIL | 156.4 FAIL | 133.2 FAIL | 193.7 FAIL |
| T08 | p2p-cosine |  | 111.8 FAIL | 19.3 FAIL | 116.5 FAIL | 152.6 FAIL | 174.5 FAIL |
| T09 | p2p-cosine | yes | 37.3 FAIL | 36.6 FAIL | 35.1 FAIL | 31.0 FAIL | 35.0 FAIL |
| T10 | sine |  | 1.1 | 1.1 | 1.1 | 1.1 | 1.1 |
| T11 | sine | yes | 3.6 | 3.5 | 3.5 | 3.5 | 3.5 |
| T12 | sine |  | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 |
| T13 | sine | yes | 2.5 | 2.5 | 2.5 | 2.5 | 2.5 |
| T14 | sine |  | 0.9 | 0.9 | 0.9 | 0.8 | 0.9 |
| T15 | sine | yes | 20.1 FAIL | 20.1 FAIL | 20.2 FAIL | 20.2 FAIL | 20.1 FAIL |
| T16 | sine |  | 0.9 | 0.9 | 0.9 | 0.9 | 0.9 |
| T17 | sine | yes | 3.5 | 3.4 | 3.3 | 3.3 | 3.4 |
| T18 | sine |  | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| T19 | sine | yes | 2.1 | 2.1 | 2.1 | 2.1 | 2.1 |
