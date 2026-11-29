# velocity_control: DLS IK with nullspace objectives

Joint-velocity Cartesian control for the FR3, and a MuJoCo experiment that checks whether the
gradient-based nullspace objectives in `armos_core/kinematics/dls.py` actually make the motion better.

| File | What |
|---|---|
| `dls_ik.py` | ROS 2 node (`ros2 run armos_control dls_ik`): target pose / twist → `joint_velocity_controller/commands` |
| `clik.py` | The ROS-free control step: twist law, nullspace z, joint-velocity scaling, limit guard. Shared by the node and the experiment |
| `nullspace_experiment.py` | The experiment (no ROS needed) |
| `nullspace_plots.py` | Figures and `results/summary.md` |
| `nullspace_compare.py` | Pure DLS vs DLS + each objective, one plot per trajectory (10 trajectories) → `results/compare/<objective>/T??.png` and `results/compare/summary.md`. Reads `runs.npz`, no re-simulation |
| `nullspace_replay.py` | Replays a logged run in the MuJoCo viewer: DLS + objective solid, pure DLS as a ghost, reference path drawn |
| `results/` | Figures, `summary.csv` / `summary.md`, and `runs.npz` (per-step logs, ~50 MB, not committed) |

```bash
source ~/.venvs/armos_ws/bin/activate
cd armos_ros2/armos_control
python velocity_control/nullspace_experiment.py               # 100 runs, ~10 min, writes results/
python velocity_control/nullspace_experiment.py --plot-only   # redraw from results/runs.npz
python velocity_control/nullspace_experiment.py --calibrate   # pure DLS only, prints suggested gains
python velocity_control/nullspace_compare.py                  # per-trajectory DLS vs DLS+objective plots
python velocity_control/nullspace_replay.py T03 manipulability  # watch it in the MuJoCo viewer
```

## Control law

The same step runs in the node and in the sim (`clik.py` + `dls.py`):

```
twist = clamp(v_ff + kp [e_pos, e_rot])            e_rot = rotation vector of q_des ⊗ q⁻¹
z     = gain · ∇objective(q)                       NullSpaceObjectives, |z| ≤ MAX_NULL_VEL
q̇     = Jᵀ(JJᵀ + λ²I)⁻¹ twist + (I − J⁺J) z        DampedLeastSquares.solve
q̇     → scaled as a whole vector to MAX_JOINT_VEL, then joints within 0.1 rad of a limit may not move towards it
```

The five nullspace modes. Each objective has **one constant gain** for every trajectory and every step:

| mode | z | gain |
|---|---|---|
| `none` | 0 (pure DLS) | – |
| `joint_limits` | −∇ Σ((qᵢ − q_mid,ᵢ)/(q_max,ᵢ − q_min,ᵢ))² (analytic) | 9 |
| `singularity` | +∇(σ_min/σ_max) (central difference, ε = 1e-4) | 45 |
| `manipulability` | +∇ Πσᵢ (central difference) | 50 |
| `posture` | −(q − q_ref), q_ref = home (**new**, `posture_null`) | 2.2 |

## Setup

- **Plant:** `armos_sim` FR3 + hand, position-actuated, in **JOINT_VEL** mode at 250 Hz (physics 2 ms). Each tick the DLS output is integrated into the servo setpoint. The simulator's own IK (TASK_VEL / Pink) is not used.
- **Kinematics:** FK and J of the `fr3_hand_tcp` site come from a separate MjModel/MjData, evaluated at the *measured* q. The objectives' finite differences use a third MjData. The base frame is the world frame.
- **Controller:** λ = 0.05, kp = 4 /s, |v| ≤ 0.3 m/s, |ω| ≤ 1 rad/s, |q̇ᵢ| ≤ 1 rad/s, limit margin 0.1 rad, |z| ≤ 10.
- **Trajectories:** 20 in SE(3), seed 0, all starting at home. Each has 8 s of motion followed by a 1 s hold. The feed-forward twist is a central difference of the reference.
  - 5 × **p2p-linear** and 5 × **p2p-cosine**: home → FK(random q). Position follows s(t) = t/T or (1 − cos πt/T)/2. Orientation is slerped with the same s(t).
  - 10 × **sine**: a cosine drift to a random centre, plus a per-axis sine (Lissajous) of 4–12 cm, plus a sinusoidal rotation wobble. Peak speeds are capped at 0.2 m/s and 0.6 rad/s, so the twist clamps never cause the error.
  - Every other trajectory is **hard**. For p2p, the goal is chosen from the 15% worst-conditioned random configurations or those within 5% of a limit. For sine, the centre sits at 82–88% of the TCP reach (0.95 m from the shoulder).
- **Failure criterion:** |e_pos| > 20 mm or |e_rot| > 0.1 rad at any time.

![trajectories](results/fig1_trajectories.png)

### Gains: why they are calibrated on |N z|, not |z|

The first run used gains that gave a median |z| of 0.25 rad/s (`results/summary_gains_on_z.md`). **Every objective came out within ~2% of pure DLS.**

The reason: with a 6-D task the FR3's nullspace is **one-dimensional**. N z keeps only the component of z along that single direction, and the gradients point mostly along task directions. Over the configurations visited, |N ∇f| / |∇f| has a median of **0.05–0.07**, so the actual self-motion was about 0.015 rad/s.

The final gains therefore give a median **self-motion |N z| of 0.15 rad/s** for every objective (`--calibrate`). That needs |z| of about 2.5 rad/s, which is why the z clamp is 10. `MAX_JOINT_VEL` on the final q̇ remains the speed limit.

## Results

Medians over trajectories ([`results/summary.md`](results/summary.md) also has the hard and easy subsets and every trajectory):

| mode | min σ ratio | min w | mean ‖q−q_home‖ [rad] | RMS e_pos [mm] | joint path [rad] | failed |
|---|---|---|---|---|---|---|
| none | 0.049 | 0.0451 | 1.30 | 1.63 | 9.09 | 5/20 |
| joint_limits | 0.048 | 0.0410 | 1.30 | 2.28 | 9.78 | 5/20 |
| singularity | **0.064** | 0.0468 | 1.29 | 2.30 | 9.75 | 7/20 |
| manipulability | **0.072** | 0.0468 | 1.30 | 2.29 | 9.73 | 7/20 |
| posture | 0.064 | 0.0469 | **1.27** | 1.64 | **8.77** | 5/20 |

![summary](results/fig2_summary.png)

Each objective against pure DLS, trajectory by trajectory. The top row is the objective's own metric, the bottom row is tracking:

![paired](results/fig3_paired.png)

### What each objective does

**Singularity (σ_min/σ_max) and manipulability: they work on conditioning, but can wreck tracking via joint limits.**
- They raise the minimum σ ratio on 17/20 (singularity) and 16/20 (manipulability) trajectories. The median goes from 0.049 to 0.064 (+31%) and 0.072 (+47%).
- Where there is room, the gains are large: T06 0.068 → 0.110, T03 0.038 → 0.084, T05 0.065 → 0.091.
- Tracking improves on 14/20, e.g. T05 0.8 → 0.4 mm and T01 37 → 22 mm (manipulability).
- **But they break T03 and T04**, which pure DLS tracks to 1–2 mm (now 118 / 190 mm and 27 / 41 mm). The better-conditioned direction lowers the shoulder, so q2 is driven to −1.68 rad, inside the 0.1 rad guard band of its −1.78 limit. The limit guard then freezes q2 for 44–67% of the run, the arm loses a DoF, and tracking fails while σ ratio is still healthy (0.10–0.13).
- **Neither objective knows about joint limits.** Used alone, it will happily trade a limit for conditioning.

**Joint limits: mixed.**
- It improves the min limit margin on 13/20 trajectories.
- It rescues T08 (RMS 112 → 19 mm). There pure DLS holds q6 at its guard for 53% of the run, and the objective keeps q6 clear.
- But f(q) is a *sum of squares*, so it happily moves one joint closer to its limit to centre the others. T02's minimum margin drops from 0.109 to 0.060, and in T08 q7 ends up at its limit instead.
- Mid-range is not a well-conditioned posture for the FR3. T00's minimum σ ratio drops from 0.099 to 0.024, and its tracking goes from 0.7 to 2.9 mm.
- This is the objective that most often costs tracking: RMS error is not better on 12/20 trajectories, and is clearly worse on T00, T02 and T04 (by 0.4–2.2 mm).

**Posture (hold q_ref = home): works, but has little authority with a 6-D task.**
- It reduces the mean ‖q − q_home‖ on **20/20** trajectories, by 0.12–0.16 rad on the trajectories that leave home the most (T03, T08). It also has the lowest median joint path (8.77 vs 9.09 rad); the gradient objectives add 4–6% per trajectory.
- The overall reduction is small (median 1.30 → 1.27 rad) because almost all of the joint motion away from home is *required by the task*. Only its projection onto the 1-D self-motion can be undone (‖Nz‖/‖z‖ ≈ 0.02).
- Fig 6: the deviation is spread over all joints, and the posture objective only nudges it.
- As a side effect it also improves conditioning (median min σ ratio 0.064), because home is a well-conditioned posture.

![posture](results/fig6_posture.png)

### What no objective can fix

The four trajectories that every mode fails are task-infeasible, not posture problems:

| traj | cause |
|---|---|
| T15 | The reference ends at full stretch: σ ratio → 0 at t = 8 s in every mode (a boundary singularity of the *task*). |
| T09 | The commanded hand orientation needs q7 (wrist roll) past its limit at 5.3 s. The nullspace cannot change q7 alone. |
| T07, T01 | The goals are near joint limits and badly conditioned (hard goals). The path from home runs into a limit. |

![T15](results/fig4_timeseries_T15.png)
![T09 joints](results/fig5_joints_T09.png)

## Takeaways

1. **The gradient objectives do what they claim** on their own metric. Conditioning improves on 16–17/20 trajectories by up to +60% where there is room, and posture distance drops on 20/20. They only have real authority when the gains are set for the *projected* speed |N z|. On a 6-D task that is ~10× more gain than calibrating on |z| suggests.
2. **A single objective is not safe on its own.** Singularity and manipulability drive q2 into its limit, and joint limits gives up conditioning. The obvious next step is a weighted sum such as `singularity + joint_limits`, or a joint-limit term that only acts near the limits (e.g. a barrier on the worst joint) rather than the mid-range sum of squares.
3. **For the robot node (`dls_ik`):** `max_null_vel` clamps z *before* projection. With the defaults (null_gain 10, max_null_vel 0.3), the self-motion is at most about 0.3 × 0.06 ≈ 0.02 rad/s, which is effectively off. Either raise `max_null_vel` to the |z| levels above, or clamp |N z| instead of |z|.
4. With a position-only task (m = 3) the nullspace is 4-D and these objectives would have far more freedom. That is worth repeating if orientation can be relaxed.

## Caveats

- This is a single seed with 20 trajectories. The hard/easy label is a selection heuristic (T08 is "easy" but runs into a limit).
- The sim's position servos track velocity well after the fix below, but this is not the real robot's torque-level velocity controller, and contacts/collisions are not checked.
- Manipulability Πσᵢ mixes m/s and rad/s singular values (the full 6×7 J).

## Changes outside this directory made for the experiment

- **`armos_core/kinematics/dls.py`:**
  - `solve(J, v, null_space=None)` is pure DLS when z is None, and checks z's shape.
  - The z print now sits behind `DampedLeastSquares(..., verbose=True)`.
  - New `posture_cost` and `posture_null(q, q_ref, gain, weights=None)`.
- **`armos_sim/modes/dispatcher.py` (JOINT_VEL):**
  - MuJoCo's position servo applies kp(ctrl − q) − kv·q̇, which damps towards *zero* velocity.
  - At FR3 gains (kv = 200–450 N·m·s/rad, wrist torque ±12 N·m) the wrist servos saturated at about 0.06 rad/s. The setpoint integrated away from the measured q, and CLIK wound up (q errors of up to 2.3 rad).
  - JOINT_VEL now leads the setpoint by (kv/kp)·q̇_cmd, so the servo applies kp(q_ref − q) + kv(q̇_cmd − q̇). Measured q now follows the integrated command to within about 6 mrad.
- **Known `armos_sim` bug, not fixed:** `set_mode` before the first `step()` latches q = 0, because the Pinocchio sync starts with zeros. The arm then jumps to the zero configuration, clipped to the limits. The experiment steps once before `set_mode`.
- **`dls_ik` node:**
  - Moved here; the entry point is `velocity_control.dls_ik:main`.
  - New `null_objective: posture` with a `q_ref` parameter (default home).
  - New `print_z` parameter.
