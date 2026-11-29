# Japan demo: spiral and spiral + RL peg insertion (FR3)

Scripts: `~/franka_ros2_ws/src/demo_japan/spiral_demo.py` (spiral only) and
`~/franka_ros2_ws/src/demo_japan/spiral_rl_demo.py` (spiral + learned local x, y, yaw policy).
Both use the same calibration file, setup and error arguments.

Both scripts run the same steps per peg:

1. Move above the pick, settle on the pick pose (within 2 mm / 1 deg, or no grasp), grasp, lift.
2. Move to the pre-place pose 3 cm above the hole estimate, settle, re-zero the wrench there.
3. Descend pushing 3 N until the arm feels 2 N and has stopped (touchdown).
4. Spiral search around the hole estimate.
5. If the lateral force goes above 3.5 N (the peg caught the hole edge):
   - `spiral_demo.py` pushes down 5 N for 0.6 s, then resumes the spiral.
   - `spiral_rl_demo.py` turns on the RL policy for up to 6 s: the spiral keeps searching xy and the policy sets
     only the yaw. Then plain spiral again, keeping the yaw it reached.
6. When the peg drops 2 mm, push 10 N to the bottom, open the gripper, lift, next peg.

`spiral_rl_demo.py` switches to RL on force only (the catch rule). The hole classifier is off by default;
`--trigger` turns it back on.

## 1. Bring up the robot (no controller active yet)

```bash
ros2 launch franka_custom_control cartesian_control.launch.py ui:=true load_gripper:=true robot_ip:=<ip>
```

Leave `start_controller` unset: the calibration needs gravity compensation first, and `cartesian_controller` comes
after it.

## 2. Calibrate the poses (both scripts use the same file)

Gravity compensation ON in the Franka UI, pegs at their pick spots, sockets empty:

```bash
python3 ~/armos_ws/forge_demo/forge_calibrate.py --out ~/.ros/demo_japan_poses.yaml --pegs cuboid kshape hex
```

Always pass `--pegs` (the default is `square`). For each peg, hand-guide the arm and press Enter at each pose, then
hold still for about 0.5 s:

1. **pick**: fingers open around the peg at grasp height (the gripper then closes)
2. **opening**: peg tip resting on the hole opening, centred, upright
3. **place**: peg pushed fully into the socket (the gripper then opens)

Afterwards, put the pegs back at their pick spots. Re-calibrate a peg whenever its socket or pick spot moves.

The file is merged, not overwritten: recalibrating one peg (`--pegs cuboid`) keeps the others' entries.

## 3. Activate cartesian_controller, then start the admittance node

The cartesian controller must be active first. Switch to it from the UI, or run:

```bash
ros2 control switch_controllers --activate cartesian_controller
```

Disable the UI command publishing. If `target_pose` has more than one publisher, the script refuses to start.

```bash
ros2 run franka_custom_control admittance_controller.py      # hands off the arm for the ~2 s tare
```

## 4. Run the demo (conda env `dqn`, from any directory)

```bash
python ~/franka_ros2_ws/src/demo_japan/spiral_demo.py    --pegs cuboid kshape hex --xy-error 0.004 0.005 --yaw-error 4
python ~/franka_ros2_ws/src/demo_japan/spiral_rl_demo.py --pegs cuboid kshape hex --xy-error 0.004 0.005 --yaw-error 4
```

The shapes are **cuboid, kshape, hex**, in that order. Always give the order with `--pegs`. Without it, pegs run
in the order they sit in the calibration file, which is the order you calibrated them, so it can differ if you
calibrated one shape at a time.

- `--stop-at-hover`: dry run (pick, pre-place, tare, stop with the peg held)
- `--pick-tol` / `--pick-ang-tol`: the jaw closes only once the TCP is within this of the pick pose (default
  **2 mm / 1 deg**). The arm corrects its target for up to `--settle-time` (4 s); if it still isn't there (or
  touches something) the run stops with an error instead of grasping.
- `--hover`: pre-place height of the peg tip above the opening (default **3 cm**). The arm stops there, re-zeros
  the wrench, then descends pushing `--f-approach` until it feels **2 N** (`--f-contact`) with the arm stopped, and
  the spiral starts.
- `--seed N`: repeatable injected error
- `--pick-offset`: grasp height relative to the calibrated pick (default **0**: exactly the calibrated pick)
- Each peg runs once. Whatever the result (inserted, timeout, no touchdown, force limit), the gripper opens where
  the peg is, the arm lifts straight up and the next peg starts; the peg is not put back. Reset the pegs by hand
  before the next run. There is no grasp-width check: a bad grasp is only visible in the log
  (`grasped at ... mm (calibration ... mm)`).
- Every gain and default is in [Parameters](#parameters) below. The insertion log prints `lag`: the TCP's
  lateral distance from the spiral target (should stay well under the 0.8 mm pitch).

### One shape at a time

`--pegs` picks which calibration entries to run, in order. Without it, every peg in the file runs. So
`--pegs cuboid` runs only the cuboid, even if the file holds the other shapes. Only that peg needs to be at its pick
spot, with its socket empty. To calibrate only one shape for now, run `forge_calibrate.py --pegs cuboid` and add the
others later.

## xy and yaw error

Both scripts take the same arguments, which add an error to the calibrated hole pose:

- `--xy-error MIN MAX`: in **metres** (default `0.004 0.005`), random direction
- `--yaw-error`: in **degrees** (default `0`), random sign, about the tool axis

Keep the xy maximum below `--r-max` (6 mm). Plain spiral can't correct yaw, so with a yaw error on the cuboid that
script can fail. That's the case where spiral + RL should do better.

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

Robot impedance: crisp `cartesian_controller` in `config/crisp_controllers.yaml`. Changes need a relaunch of the
bringup (step 1); no rebuild.

| Axis | Stiffness | Damping | Was | Why |
|---|---|---|---|---|
| x, y | 4000 N/m | 130 Ns/m | 2500 / 100 | Spiral lag through friction < 0.5 mm |
| z | 1500 N/m | 80 Ns/m | 500 / 30 | Pick height error ~1 mm before the settle correction (was ~4 mm) |
| roll, pitch, yaw | 60 Nm/rad | 3 Nms/rad | 30 / 2 | Pick and pre-place orientation |
| Stiffness clamp (`variable_max_stiffness`) | 5000 N/m, 80 Nm/rad | | 3000, 60 | Also caps the values above |

Admittance node: `bimanual/admittance_controller.py` defaults. Changes need a restart of the node (step 3).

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

## `communication_constraints_violation` reflex

This laptop runs a generic (non-RT) kernel with the CPU on `powersave`, and talks to the robot through a USB
ethernet adapter. Before each session (it doesn't survive a reboot), with the charger plugged in:

```bash
sudo ~/franka_ros2_ws/src/demo_japan/rt_tune.sh      # 1. before the bringup
# bringup, then once more:
sudo ~/franka_ros2_ws/src/demo_japan/rt_tune.sh      # 2. pins ros2_control_node
```

It sets the performance governor, turns off deep C-states and USB autosuspend, and splits the CPUs:

- **CPUs 2, 3** (P-core 1, both hyperthreads): only `ros2_control_node` (its own FIFO 99 / 50 threads) and the robot adapter's
  USB IRQ
- **CPUs 0, 1, 4-11**: every other process and IRQ (the demo script, admittance node, gripper, rviz, ...).
  Processes started after step 1 inherit this, so they stay off the RT core.

Also close Firefox and anything else heavy while the robot moves, and turn WiFi off (`nmcli radio wifi off`): it is
on the same 192.168.1.0/24 subnet as the robot link. The real fix is a PREEMPT_RT kernel.
