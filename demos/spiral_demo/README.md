# Spiral peg insertion demo (FR3)

Pick each peg, take it 3 cm above its hole, tare, touch down, and search for the hole with a spiral.

| File | What it is |
|---|---|
| `spiral_demo.py` | Spiral search only: the hardware-tested baseline and fallback |
| `spiral_rl_demo.py` | Spiral search, with the RL policy setting the yaw after the peg catches the hole edge |
| `forge_calibrate.py` | Records the pick / opening / place poses of each peg into `~/.ros/demo_japan_poses.yaml` |
| `rt_tune.sh` | CPU / IRQ / USB tuning against the `communication_constraints_violation` reflex (needs sudo) |

The robot side is `armos_ros2/franka/franka_custom_control`: the launch file, the crisp gains, the franka UI and
the admittance node (`bimanual/admittance_controller.py`). The demo does **not** use `armos_control`: don't start
`armos_control`'s `admittance.launch.py` / `admittance_controller` at the same time. Both nodes are called
`admittance_controller` and publish crisp's `target_pose`.

Each peg:

1. Move above the pick, settle on the pick pose (within 2 mm / 1 deg, or no grasp), grasp, lift.
2. Move to the pre-place pose 3 cm above the hole estimate, settle, re-zero the wrench there.
3. Descend pushing 3 N until the arm feels 2 N and has stopped (touchdown).
4. Spiral search around the hole estimate.
5. If the lateral force goes above 3.5 N (the peg caught the hole edge):
   - `spiral_demo.py` pushes down 5 N for 0.6 s, then resumes the spiral.
   - `spiral_rl_demo.py` turns on the RL policy for up to 6 s: the spiral keeps searching xy and the policy sets
     only the yaw. Then plain spiral again, keeping the yaw it reached.
6. When the peg drops 2 mm, push 10 N to the bottom, open the gripper, lift, next peg.

## Terminals

Every terminal uses the conda env `dqn` (rclpy + torch + sb3_contrib for the RL policy). Nothing here needs
armos's `~/.venvs/armos_ws`.

```bash
conda activate dqn
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash     # crisp_controllers, franka_bringup, libfranka, franka_hardware
source ~/armos_ws/install/setup.bash           # franka_custom_control (this one, with the demo gains)
```

The order matters: `~/armos_ws` must come after `~/franka_ros2_ws`, so its `franka_custom_control` (and its
`crisp_controllers.yaml` gains) is the one used. Check once per terminal:

```bash
ros2 pkg prefix franka_custom_control          # must print /home/krishnapranav/armos_ws/install/franka_custom_control
```

## 1. Real-time tuning (before the bringup)

With the charger plugged in. None of it survives a reboot.

```bash
sudo ~/armos_ws/demos/spiral_demo/rt_tune.sh   # before the bringup
```

It sets the performance governor, turns off deep C-states and USB autosuspend, and moves every process and IRQ
off CPUs 2, 3. Run it **again after step 2**: that pins `ros2_control_node` to CPUs 2, 3. Also close Firefox and
anything heavy, and turn WiFi off (`nmcli radio wifi off`): it is on the robot's 192.168.1.0/24 subnet.

## 2. Bring up the robot (no controller active yet)

```bash
ros2 launch franka_custom_control cartesian_control.launch.py ui:=true load_gripper:=true robot_ip:=192.168.1.11
sudo ~/armos_ws/demos/spiral_demo/rt_tune.sh   # second run, in another terminal
```

Leave `start_controller` unset: the calibration needs gravity compensation first. The launch also raises the
collision thresholds (`config/collision_behavior.yaml`).

## 3. Calibrate the poses (once, or whenever a socket or pick spot moves)

Gravity compensation ON in the Franka UI, pegs at their pick spots, sockets empty:

```bash
python ~/armos_ws/demos/spiral_demo/forge_calibrate.py --out ~/.ros/demo_japan_poses.yaml --pegs cuboid kshape hex
```

Always pass `--out` and `--pegs` (its defaults are the old FORGE file and `square`). For each peg, hand-guide the
arm and press Enter at each pose, then hold still for about 0.5 s:

1. **pick**: fingers open around the peg at grasp height (the gripper then closes)
2. **opening**: peg tip resting on the hole opening, centred, upright
3. **place**: peg pushed fully into the socket (the gripper then opens)

Afterwards, put the pegs back at their pick spots. The file is merged, not overwritten: recalibrating one peg
(`--pegs cuboid`) keeps the others. Its messages mention `forge_demo_exec.py`; ignore that, run the spiral demos.

## 4. Activate cartesian_controller, then start the admittance node

```bash
ros2 control switch_controllers --deactivate gravity_compensation --activate cartesian_controller
ros2 control list_controllers                  # cartesian_controller must be active
```

Disable the UI command publishing (the script refuses to start with more than one `target_pose` publisher). Then:

```bash
ros2 run franka_custom_control admittance_controller.py      # hands off the arm for the ~2 s tare
```

## 5. Run the demo

```bash
python ~/armos_ws/demos/spiral_demo/spiral_demo.py    --pegs cuboid kshape hex --xy-error 0.004 0.005 --yaw-error 4
python ~/armos_ws/demos/spiral_demo/spiral_rl_demo.py --pegs cuboid kshape hex --xy-error 0.004 0.005 --yaw-error 4
```

- `--stop-at-hover`: dry run (pick, pre-place, tare, stop with the peg held)
- `--pegs cuboid`: one shape only; only that peg needs to be at its pick spot, with its socket empty
- `--seed N`: repeatable injected error
- `--xy-error MIN MAX` (metres, random direction) and `--yaw-error` (degrees, random sign) are added to the
  calibrated hole pose. Keep the xy maximum below `--r-max` (6 mm).
- Each peg runs once. Whatever the result, the gripper opens where the peg is and the arm lifts; reset the pegs by
  hand before the next run.
- The insertion log prints `lag`: the TCP's lateral distance from the spiral target (should stay well under the
  0.8 mm pitch).
- RL demo: the policy was trained at a 1.5 N push; the real default is 3 N. If it struggles, try `--f-local 1.5`.
  `--rl-xy` lets the policy also move xy (spiral paused); `--push-first` brings back push + re-tare before RL.
- Ctrl+C at any time: the script holds the measured pose.

## Force cues (both scripts)

**Normal force.** The spiral starts only after touchdown: the normal force is above `--f-contact` (2 N) with the
descent slower than `--v-stall` (3 mm/s) for `--t-settle` (0.2 s). The speed check is there because Franka reads
joint friction as about 2 N of push while the arm moves in free air. If that never happens within `--t-approach` (20 s), the result is `no_contact` and the demo
goes on to the next peg.

**Lateral force (catch rule).** When the peg catches on the hole edge:

- `--catch-force` (default **3.5 N**): the lateral force |F_xy| that counts as catching the hole edge
- `--catch-steps` (default **3**): steps in a row (40 ms each) the force must stay above it

When the rule fires, the spiral pauses where it is.

- `spiral_demo.py`: the robot pushes down for 0.6 s at `--f-try` (5 N). If the peg drops `--drop-th` (2 mm), it
  goes to INSERT (push `--f-insert`, 10 N); if not, the spiral resumes.
- `spiral_rl_demo.py`: the RL policy turns on at once, for up to `--t-local` (6 s). The spiral keeps searching
  xy; the policy sets only the yaw, within +-12 deg (`--yaw-max`), pushing `--f-local` (3 N). The policy was
  trained to move xy itself, so it is shown the spiral's motion from the catch point as its own xy action
  (scaled by `--local-max`, 1.5 mm, and clipped). A drop goes to INSERT (yaw compliant); a timeout goes back to
  plain spiral, keeping the yaw it reached.
  - `--rl-xy`: the policy also moves xy (within +-1.5 mm of the catch point) and the spiral pauses.
  - `--push-first`: the old sequence (0.6 s push, RETARE, then RL).

After a push or an RL phase, the catch rule waits `--trigger-cool` (25 steps, 1 s) before watching again. `--no-catch` turns it
off (drop trigger only). Example: `--catch-force 2.5 --catch-steps 4`.

A drop of `--drop-th` at any time during the search still goes straight to INSERT.

## Re-tare (both scripts)

The admittance node's force control uses its own zero, taken once at its start-up. Franka's external-force estimate
shifts by a few N between arm poses, so that zero is wrong at the socket. Then the node thinks it is already pushing
3 N in the air, never touches down, and the run ends in `no_contact`. So the scripts re-zero the node itself (its
`/admittance_controller/tare` service) wherever they tare:

- **At the pre-place pose** (3 cm above the opening), before the approach (both scripts).
- **RETARE** (off by default): with `--touch-retare`, after the first touchdown right before the spiral starts
  (both scripts); with `--push-first`, before each RL phase (`spiral_rl_demo.py`).

RETARE takes about 3 s:

1. Lift straight up to `--tare-lift` (default **5 mm**) above the touchdown height and settle.
2. Re-zero the admittance node. It publishes no wrench for about 2 s while it does; the scripts wait, for up to
   `--tare-timeout` (8 s). Don't touch the arm then.
3. Take the residual baseline.
4. **RETOUCH**: come back down at the same xy, pushing `--f-approach`, until the normal force is above 2 N for
   0.2 s. Then the spiral (or the policy) starts.

If the arm didn't get at least half of `--tare-lift` up, there is no re-zero (never in contact), and it logs a
warning. A drop during RETOUCH goes straight to INSERT. `--tare-lift 0` turns RETARE off even with those flags;
the pre-place re-zero always runs.

## Parameters

Current values (the ones that worked on hardware). Command-line options override them per run; the gains live in
config files and need a restart.

### Controller gains

Robot impedance: crisp `cartesian_controller` in `armos_ros2/franka/franka_custom_control/config/crisp_controllers.yaml`. Changes need a relaunch of the
bringup (step 2); no rebuild.

| Axis | Stiffness | Damping | Was | Why |
|---|---|---|---|---|
| x, y | 4000 N/m | 130 Ns/m | 2500 / 100 | Spiral lag through friction < 0.5 mm |
| z | 1500 N/m | 80 Ns/m | 500 / 30 | Pick height error ~1 mm before the settle correction (was ~4 mm) |
| roll, pitch, yaw | 60 Nm/rad | 3 Nms/rad | 30 / 2 | Pick and pre-place orientation |
| Stiffness clamp (`variable_max_stiffness`) | 5000 N/m, 80 Nm/rad | | 3000, 60 | Also caps the values above |

Admittance node: `armos_ros2/franka/franka_custom_control/bimanual/admittance_controller.py` defaults. Changes need a restart of the node (step 4).

| Parameter | Value | Was | Note |
|---|---|---|---|
| `stiffness` (pose axes) | 4000 N/m, 40 Nm/rad | 1000, 10 | Filters the target only; ~6.4 Hz translation, ~2 Hz rotation |
| `damping` (pose axes) | 200 Ns/m, 6 Nms/rad | 100, 3 | Critically damped |
| `mass` | 2.5 kg, 0.25 kg m^2 | | |
| `damping_force` (force axes) | 100 Ns/m | | Free descent speed ~ force / 100 (3 N -> ~25 mm/s) |
| `limits.max_vel` | 0.05 m/s, 0.25 rad/s | | |

### Pick

| Option | Default | Meaning |
|---|---|---|
| `--pick-offset` | 0 m | Grasp height relative to the calibrated pick (was -10 mm) |
| `--pick-tol` | 2 mm | Jaw closes only within this of the pick position ... |
| `--pick-ang-tol` | 1 deg | ... and this of the pick orientation |
| `--settle-time` | 4 s | Max time to correct the end of a move |
| `--settle-gain` | 3 1/s | Integral gain of that correction (position and orientation) |
| `--max-corr` / `--max-corr-rot` | 20 mm / 5 deg | Max correction |
| `--settle-force` | 5 N | Contact while correcting stops it (an error at the pick) |
| `--grasp-force` | 20 N | |
| `--open-width` | 80 mm | |

### Pre-place and touchdown

| Option | Default | Meaning |
|---|---|---|
| `--hover` | 30 mm | Pre-place height of the peg tip above the opening; tare here |
| `--f-approach` | 3 N | Push during the descent |
| `--f-contact` | 2 N | Touchdown: normal force above this ... |
| `--v-stall` | 3 mm/s | ... with the descent slower than this ... |
| `--t-settle` | 0.2 s | ... for this long |
| `--max-approach` | 20 mm | `no_contact` if no touchdown this far below the opening |
| `--t-approach` | 20 s | `no_contact` after this long |
| `--touch-retare` | off | Re-tare `--tare-lift` (5 mm) above the touchdown before the spiral |

### Spiral search

| Option | Default | Meaning |
|---|---|---|
| `--v` | 10 mm/s | Arc speed along the spiral |
| `--pitch` | 0.8 mm | Ring spacing |
| `--r-max` | 6 mm | Search radius (keep above the max xy error) |
| `--f-search` | 3 N | Push while spiralling |
| `--t-search` | 60 s | Search budget from touchdown (`not_found`) |
| `--xy-error` | 4-5 mm | Injected hole-estimate error, random direction |
| `--yaw-error` | 0 deg | Injected yaw error, random sign |

### Catch and what follows

| Option | Default | Script | Meaning |
|---|---|---|---|
| `--catch-force` | 3.5 N | both | Lateral force that counts as catching the hole edge ... |
| `--catch-steps` | 3 (120 ms) | both | ... for this many 40 ms steps |
| `--trigger-cool` | 25 (1 s) | both | Steps after a push / RL phase before the rule watches again |
| `--f-try` | 5 N | spiral (and RL with `--push-first`) | Catch push |
| `--push-steps` | 15 (0.6 s) | spiral (and RL with `--push-first`) | Catch push length |
| `--t-local` | 6 s | RL | RL phase length (the spiral keeps going) |
| `--yaw-max` | 12 deg | RL | Yaw range the policy can command |
| `--local-max` | 1.5 mm | RL | Scale of the xy action shown to the policy (with `--rl-xy`: its xy range) |
| `--rl-xy` | off | RL | Policy also moves xy, spiral paused (default: yaw only) |
| `--f-local` | 3 N (= `--f-search`) | RL | Push in the RL phase (sim trained 1.5 N) |
| `--ema` | 0.5 | RL | Action smoothing (as trained) |
| `--push-first` | off | RL | Old sequence: push, RETARE, then RL |
| `--trigger` | off | RL | Also use the hole classifier |

### Insert and safety

| Option | Default | Meaning |
|---|---|---|
| `--drop-th` | 2 mm | TCP below the touchdown -> in the hole -> INSERT |
| `--f-insert` | 10 N | Push once dropped |
| `--success-tol` | 3 mm | Inserted when within this of the calibrated place height |
| `--t-insert` | 10 s | `jammed` after this long |
| `--max-force` | 30 N | Abort above this contact force |
| `--max-tilt` | 15 deg | Calibrated tool axis from straight down |
| `--speed` / `--slow-speed` | 40 / 15 mm/s | Transit / final approach (pick, pre-place) |
| `--safe-height` | 80 mm | Transit height above the highest calibrated pose |

## Troubleshooting

- `communication_constraints_violation` reflex: run `rt_tune.sh` before and after the bringup (step 1), charger
  plugged in, WiFi off. The real fix is a PREEMPT_RT kernel.
- `descend to pick: contact while correcting`: the pick pose is too low (or `--pick-offset` is negative). Use
  `--pick-offset 0.002` (2 mm higher) or recalibrate.
- `nobody subscribes to admittance/target_pose`: the admittance node (step 4) is not running.
- `N publishers on target_pose`: the franka UI is still publishing commands, or armos_control's admittance node is
  also running.
- `no_contact`: no 2 N touchdown within 2 cm below the opening; check the calibration (`opening`) and that the
  pre-place tare happened with nobody touching the arm.
