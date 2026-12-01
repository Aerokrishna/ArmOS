# Two FR3 arms on the Jetson Thor: setup and bimanual DLS plan

Status: plan, written 2026-11-30. Nothing below has been run on the Thor yet.

What this plan gets us: both FR3 arms driven from one Jetson AGX Thor, in this order:
1. A ROS 2 Humble Docker container on the Thor with this repo built in it.
2. Each robot moved on its own from the Thor (no namespaces yet).
3. Namespaces for two arms, then a bimanual DLS motion controller with temporal sync.

The control is rigid and kinematic: joint-velocity DLS, no force interaction, no dynamics. The
bimanual picking and handover demo is designed later on top of phase 3.

Read this whole file before starting. Every phase ends with a **Done when** check. Do not start a
phase until the previous one passes.

---

## 0. Ground rules

### Who does what

| Only the user does this | Claude on the Thor does this |
|---|---|
| Anything in Desk (unlock joints, activate FCI, set IPs, system updates) | Installing, configuring, building, writing code, running commands |
| Cabling, e-stop, clearing the workspace | Asking the user before every command that moves a robot |
| `git push`, GitHub login, `sudo` password | Committing locally when asked; giving the user the push commands |

### Hard rules
- **Never `git push`.** Never create or change remotes. Commit locally when asked, then give the
  user the push commands.
- **Ask before any motion.** Before running anything that can move a robot, say which robot will
  move, how far and how fast, and wait for the user's go-ahead.
  - "Moves a robot" means any controller activation with a motion node running, any test node, or
    gripper homing.
  - The user must have the e-stop in hand.
- **One command source per arm.** Never run two nodes that command the same arm. That includes the
  franka UI, the admittance node, a test script and the bimanual node.
- **Start small.** Go one arm at a time and slow before going two arms and fast. Every new motion
  runs at small amplitude first.

---

## 1. Known facts

| Item | Value |
|---|---|
| Robots | Two Franka Research 3 arms. One is sold under the old "Franka Emika" name; it is still an FR3. `robot_type: fr3` |
| Robot A | `192.168.1.17`, system image **5.10.0** |
| Robot B | `192.168.1.14`, system image **5.9.1** |
| libfranka | **0.20.4**, pinned in `third_party.repos`. It speaks robot protocol 10. 0.18 and newer need system ≥ 5.9.0. |
| Still unconfirmed | That both robots accept 0.20.4. Check with `echo_robot_state` in phase 2 |
| franka_ros2 | v2.7.1 (Humble), plus `armos_ros2/franka/patches/franka_ros2.patch`. Its own `dependency.repos` also pins libfranka 0.20.4 |
| crisp_controllers | v2.4.1-3, plus `crisp_controllers.patch` |
| franka_description | 2.8.1 (≥ 2.8.1 is needed for the wider 5.9+ joint limits) |
| Thor OS | JetPack 7.x on Ubuntu **24.04** (Noble), kernel 6.8, arm64 |
| ROS on the Thor | Humble only ships for 22.04, so it runs in an `ros:humble` (jammy, arm64) container on the 24.04 host |
| Thor Ethernet | 1× RJ45 at 5 GbE, plus 1× QSFP28 (4 MGBE interfaces, 10G by default, needs a breakout cable) |
| RT kernel | NVIDIA's PREEMPT_RT for Thor exists but is **developer-preview** quality |
| Lab Wi-Fi | `hirolab` is also `192.168.1.0/24`. On the wired port use `/32` routes to the robots, not a `/24` (§1.4) |

Existing code to reuse (do not rewrite):

| What | Where |
|---|---|
| Single-arm launch (franka_ros2 + crisp + `joint_velocity_controller`) | `armos_ros2/franka/franka_custom_control/launch/cartesian_control.launch.py` |
| Joint-velocity controller (accel/jerk limited, 0.5 s watchdog, EMA on input) | `franka_custom_control/src/joint_velocity_controller.cpp`, topic `<ns>/joint_velocity_controller/commands` |
| Single-arm DLS test (±10 cm / ±10°, preflight, safety stops) | `franka_custom_control/scripts/dls_franka_test.py` |
| DLS solver and null-space objectives (numpy) | `armos_core/armos_core/kinematics/dls.py` |
| Pinocchio arm model | `armos_core/armos_core/kinematics/pinocchio_arm.py` |
| Shared-phase target generator, modes `independent` / `temporal` / `spatial` | `armos_core/armos_core/control/bimanual.py` (`BimanualSync`) |
| Bimanual node architecture: design notes, written for crisp `target_pose` output | `armos_ros2/armos_control/bimanual.md` |

---

## Phase 1: the Thor host, Docker, and building the repo

Claude starts in an empty folder on a new user account.

### 1.1 Host checks
```bash
cat /etc/nv_tegra_release; lsb_release -a; uname -a      # JetPack / L4T, 24.04, kernel
nproc; free -h; df -h ~
ip -br link; ip -br addr                                   # find the RJ45 and QSFP (mgbe*) interface names
docker --version || echo "no docker"
groups                                                      # need: docker
```
- If Docker is missing, the user installs it (needs sudo). Use Docker's apt repo for Ubuntu 24.04
  arm64, or `sudo apt install docker.io`. Then `sudo usermod -aG docker $USER` and log in again.
- The NVIDIA container runtime is **not needed**. Nothing here uses the GPU.

### 1.2 Performance mode
```bash
sudo nvpmodel -q            # current power mode
sudo nvpmodel -m 0          # MAXN (check the mode number with -q / /etc/nvpmodel.conf)
sudo jetson_clocks          # lock clocks at max; repeat after each reboot (or make a systemd unit)
```

### 1.3 Real-time kernel (host)
libfranka runs a 1 kHz loop and must not miss deadlines. The container uses the host's kernel, so
the RT kernel goes on the **host**. NVIDIA's steps (JetPack 7 / r39.2; use your release in the URL):
```bash
echo "deb https://repo.download.nvidia.com/jetson/rt-kernel <r39.2 or r38.2> main" | \
    sudo tee -a /etc/apt/sources.list.d/nvidia-l4t-apt-source.list
sudo apt update
sudo apt install nvidia-l4t-rt-kernel nvidia-l4t-rt-kernel-headers nvidia-l4t-rt-kernel-oot-modules \
    nvidia-l4t-display-rt-kernel nvidia-l4t-rt-kernel-openrm
# /boot/extlinux/extlinux.conf: set "DEFAULT real-time"; remove efi=runtime from its APPEND line
sudo reboot
uname -a                    # must show PREEMPT_RT
```
NVIDIA's tuning, which the user applies:
- Add `kernel.sched_rt_runtime_us=-1` and `kernel.timer_migration=0` to `/etc/sysctl.d/99-rt.conf`.
- Optionally isolate 2–4 cores for the two `ros2_control_node`s with `isolcpus` /
  `nohz_full` / `rcu_nocbs` on the APPEND line.

Latency check:
```bash
sudo apt install rt-tests
sudo cyclictest -m -p95 -i1000 -t1 -D120     # target: max latency well under 100 µs
```
Docs: https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/Kernel/RealTimeKernel.html

**Fallback** if the RT kernel is unstable on the Thor (it is a developer preview): the generic
kernel with `jetson_clocks` can work but risks `communication_constraints_violation` reflexes. Phase
2's `communication_test` decides. Record the result in §4.

### 1.4 Network to the robots (host)
The container uses host networking, so configure this on the host.

**Physical layout. Pick one; the user decides:**

| Option | How | Notes |
|---|---|---|
| **A. Unmanaged gigabit switch on the RJ45** (start here) | Thor RJ45 → switch → both Control boxes | Simplest. The switch carries only robot traffic: no cameras, no lab LAN. |
| B. Second port | Robot A on RJ45; robot B on a QSFP→4×SFP+ breakout with an RJ45 SFP+ module that negotiates 1 Gb/s | No shared link. The breakout is not NVIDIA-validated; test it. |
| C. USB-Ethernet adapter | Like on the laptop | Last resort: adds latency/jitter at 1 kHz |

Plug into the Control box's LAN port (FCI), not the arm base.

**Addressing.** The robots stay on `.14` / `.17`. The Thor's wired port gets a `/32` address and
`/32` routes, so nothing clashes with a `192.168.1.0/24` Wi-Fi or LAN on the Thor. This is the same
setup as the laptop. Replace `<if>` with the RJ45 name from `ip -br link`:
```bash
nmcli con add type ethernet ifname <if> con-name franka \
    ipv4.method manual ipv4.addresses 192.168.1.2/32 \
    ipv4.routes "192.168.1.14/32, 192.168.1.17/32" ipv4.never-default yes ipv6.method disabled
nmcli con up franka
ip route get 192.168.1.14; ip route get 192.168.1.17        # both must say dev <if>
ping -c3 192.168.1.14; ping -c3 192.168.1.17
```
With option B, give each port its own profile with only its robot's route.

Later, cleaner option (the user decides, set in Desk): move both robots to a dedicated subnet, e.g.
`172.16.0.14` / `172.16.0.17`, with the Thor at `172.16.0.2/24`.

### 1.5 Clone the repo (host)
```bash
mkdir -p ~/armos_ws && cd ~
git clone https://github.com/Aerokrishna/ArmOS.git armos_ws     # if private: user runs `gh auth login` first
cd ~/armos_ws && git log --oneline -3
```

### 1.6 Docker image
Add these to the repo under `docker/thor/` and commit locally; the user pushes:

**`docker/thor/Dockerfile`**
- Base: `ros:humble-ros-base-jammy` (multi-arch, pulls arm64 on the Thor).
- apt: `build-essential cmake git python3-pip python3-colcon-common-extensions python3-vcstool
  python3-rosdep libpoco-dev libeigen3-dev libfmt-dev rt-tests iproute2 iputils-ping`, plus
  `ros-humble-pinocchio ros-humble-ros2-control ros-humble-ros2-controllers ros-humble-xacro
  ros-humble-robot-state-publisher ros-humble-joint-state-publisher ros-humble-rviz2`.
  `rosdep` fills in the rest in §1.7.
- No source copy in the image: the repo is bind-mounted, so code edits on the host apply directly.

**`docker/thor/compose.yaml`**, one service `armos`:
- `network_mode: host`, `ipc: host`
- `cap_add: [SYS_NICE]`
- `ulimits: rtprio 99, memlock -1`
- Volumes:
  - `~/armos_ws:/root/armos_ws`
  - `/tmp/.X11-unix:/tmp/.X11-unix` (RViz / UI)
- Environment: `DISPLAY`, `ROS_DOMAIN_ID` (pick one, e.g. 7)
- `stdin_open` + `tty` (the test nodes ask for Enter)

**`docker/thor/entrypoint.sh`** sources `/opt/ros/humble/setup.bash` and, if it exists,
`/root/armos_ws/install/setup.bash`.

```bash
cd ~/armos_ws/docker/thor && docker compose build && docker compose up -d
docker compose exec armos bash
```

### 1.7 Build inside the container
One workspace holds everything: the franka sources are restored into `armos_ros2/franka/` (they are
gitignored). There is no separate `franka_ros2_ws` on the Thor.
```bash
cd /root/armos_ws
vcs import armos_ros2/franka < third_party.repos
(cd armos_ros2/franka/libfranka && git submodule update --init --recursive)
(cd armos_ros2/franka/franka_ros2 && git apply ../patches/franka_ros2.patch)
(cd armos_ros2/franka/crisp_controllers && git apply ../patches/crisp_controllers.patch)
(cd armos_ros2/franka/libfranka && git describe --tags)       # must print 0.20.4

rosdep update && rosdep install --from-paths armos_ros2 --ignore-src -y -r
pip3 install --no-deps -r requirements-ros-venv.txt -c constraints.txt   # numpy 1.26.4 etc.; no venv in the container
pip3 install --no-deps -e armos_core
colcon build --base-paths armos_ros2 --symlink-install \
    --packages-up-to franka_custom_control armos_control \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF
source install/setup.bash
```
Notes:
- **Use the container's system Python.** There is no venv in the container, so the
  `PYTHONNOUSERSITE=` workaround from the laptop (setuptools 78 against the old system packaging) is
  not needed. Do not pip-upgrade setuptools.
- **If a franka_ros2 package fails on arm64**, check whether it is needed. If not, leave it out
  (`--packages-skip` or `COLCON_IGNORE`) rather than patching it.
- **Rebuild after `git pull`** only for new files or C++ changes. `--symlink-install` covers edits
  to existing Python files.

**Done when:**
- `ros2 pkg executables franka_custom_control` lists `dls_franka_test.py`.
- `python3 -c "import armos_core, pinocchio"` works in the container.
- This fake-hardware launch brings up `joint_velocity_controller` as active:
  ```bash
  ros2 launch franka_custom_control cartesian_control.launch.py use_fake_hardware:=true \
      robot_ip:=0.0.0.0 start_controller:=joint_velocity_controller
  ```

---

## Phase 2: each robot alone from the Thor (no namespaces)

Do this once per robot (B `.14`, then A `.17`). Only one robot is launched at a time. All commands
run inside the container.

| Step | Command / action | Done when |
|---|---|---|
| 1 | The user, in Desk at `https://<ip>/desk/`: unlock joints, activate FCI, gripper fitted or not (note it) | Desk shows FCI active |
| 2 | `armos_ros2/franka/libfranka/build/examples/echo_robot_state <ip>` (or the installed `bin/` path) | Prints state. `Incompatible library version` → stop; report the server version |
| 3 | `.../communication_test <ip>`. Ask first: it runs a short control loop | Packet loss 0 or near 0. Record max loop time and lost packets |
| 4 | `ros2 launch franka_custom_control cartesian_control.launch.py robot_ip:=<ip> load_gripper:=<true/false> start_controller:=joint_velocity_controller` | `ros2 control list_controllers` shows `joint_velocity_controller` active; no reflex in Desk |
| 5 | Ask first. Small run: `ros2 run franka_custom_control dls_franka_test.py --ros-args -p axes:="['z']" -p translation:=0.03 -p rotation_deg:=5.0 -p move_time:=6.0` | Completes. Max tracking error a few mm |
| 6 | Ask first. Full run: `ros2 run franka_custom_control dls_franka_test.py` (±10 cm xyz, ±10° rx/ry/rz, ~120 s) | Completes. No reflexes. Max error < 1 cm / 2° |
| 7 | Optional: crisp `cartesian_controller` with the control UI (`ui:=true`), to confirm crisp still works on 0.20.4 | UI moves the target; arm follows |

Write each robot's results in §4: libfranka check, communication_test numbers, DLS max errors, and
any reflexes.

If step 3 or 6 shows communication errors, check these in order:
1. The RT kernel is running (`uname -a`).
2. `jetson_clocks` is on.
3. The switch is not carrying other traffic.
4. The cable runs direct, not through extra hops.
5. Try option B, a separate port per robot.

**Done when:** both robots pass steps 2–6 from the Thor. That covers the user's "launch the main file
one by one and check that both move individually".

---

## Phase 3: two arms. Namespaces, then the bimanual DLS controller

### 3.1 Namespace edits (launch level)

**Approach chosen for now: no `arm_prefix`; one TF tree per namespace.**
- **Why not prefixes:** with `arm_prefix`, franka_description renames joints and links
  (`left_fr3_joint1`, `left_fr3_link0`, …). But the root link stays `base` for both arms, so one
  shared TF tree would still collide unless the URDFs also get calibrated `xyz`/`rpy` offsets.
- **Why TF doesn't matter here:** the bimanual node does not use TF. It builds a Pinocchio model per
  arm from each `robot_description` and uses the calibrated base transform from §3.2.
- **What we do instead:** keep the joint and link names unchanged, and remap TF into each namespace.
- **Later:** a shared RViz scene can come from `arm_prefix` plus `xyz`/`rpy` from the calibration.

Changes:
1. **`cartesian_control.launch.py`**
   - Add launch args `namespace` (overrides the robot config entry) and `robot_type`.
   - Remap `/tf` → `tf` and `/tf_static` → `tf_static` for `robot_state_publisher` and RViz, so
     each arm's TF lives under `/<ns>/tf`.
   - Everything else is already namespaced: the controller manager and spawners, the `/**`
     controller params, `set_collision_behavior`, the UI and the gripper.
2. **Robot config files** `franka_custom_control/config/robots/left.yaml` and `right.yaml`, in
   franka.config.yaml format. Each sets `namespace`, `robot_ip`, `load_gripper` and
   `robot_type: fr3`. The user decides which robot is left and which is right.
3. **`franka_custom_control/launch/dual_arm.launch.py`** includes `cartesian_control.launch.py` twice
   (`left`, `right`), both with `start_controller:=joint_velocity_controller` and `ui:=false`.
4. **Fake hardware that actually moves.** Have Humble's `mock_components/GenericSystem` integrate
   velocity commands: add `<param name="calculate_dynamics">true</param>` to the fake-hardware
   block of `franka_bringup/urdf/franka_arm.urdf.xacro`, as an addition to `franka_ros2.patch`.
   Check the exact parameter name in the Humble `mock_components` source. Today fake hardware ignores
   velocity commands, so `dls_franka_test.py` aborts at 3 cm. With this change every DLS node can be
   tested with no robot attached.
5. **CPU pinning** (only if communication_test shows jitter): run each `ros2_control_node` on its own
   isolated core with `taskset`, using a launch-prefix argument.

Checks:
- **Fake hardware:** `dual_arm.launch.py use_fake_hardware:=true`. Both `/left/...` and
  `/right/...` controller managers are up. `dls_franka_test.py --ros-args -r __ns:=/left` moves the
  fake left arm and leaves the right one alone, and the same for right.
- **Real robots:** ask first. Run `dual_arm.launch.py` with both robots, then the small DLS test on
  each namespace, one after the other.

**Done when:** both real arms run under one launch. Each moves only when commanded in its own
namespace, and neither shows communication errors while both are active.

### 3.2 Base-to-base calibration
The bimanual controller works in one world frame: **world = left `base`**. It needs `T_left_right`,
the pose of the right base in the left base.
- **Procedure:**
  1. Mount a pointer tip on each flange, or use the closed fingertips.
  2. The user hand-guides both TCPs to touch the same ≥ 4 well-spread, non-coplanar points.
  3. A small script records each TCP position in its own base, using the Pinocchio FK from the
     measured joints.
  4. Solve with Kabsch/SVD.
- **Result:** `armos_control/config/bimanual_calibration.yaml` with `xyz` + quaternion and the RMS
  residual. Accept if the RMS is under 3 mm.
- **Fallback:** measure the mount with a tape and square; good enough to start slow tests, not for
  the handover.

### 3.3 Bimanual DLS controller

**Where:** `armos_ros2/armos_control/armos_control/bimanual_dls.py`, a console script in setup.py,
plus `config/bimanual_dls.yaml` and `launch/bimanual_dls.launch.py`. The control math stays in
`armos_core` as pure numpy with unit tests, like the existing nodes.

This follows `armos_control/bimanual.md`, with one change: the output is **joint velocities** to
each arm's `joint_velocity_controller`, not crisp `target_pose`. So "one command source per arm"
means this node owns both `/<ns>/joint_velocity_controller/commands` topics.

```
 /left/franka/joint_states ──┐                                         ┌─► /left/joint_velocity_controller/commands
 /right/franka/joint_states ─┤   bimanual_dls (one process, one timer) │
 /left|right/robot_description┤  1. read both q (freshness check)      │
 calibration yaml ───────────┤  2. FK + J per arm (Pinocchio) → world  ├─► /right/joint_velocity_controller/commands
 goals (service/topic) ──────┘  3. targets: BimanualSync (shared phase)│
                                4. DLS per arm (+ null space)          │
                                5. safety → publish both, same tick ───┘
```

#### Two layers of temporal sync
1. **Data and command timing.** Both arms run on one Thor, so they share one clock; there is no
   cross-machine sync.
   - The node reads both arms' latest joint states each tick. If either state is older than 20 ms
     (`max_state_age`), or the two stamps differ by more than 10 ms, both arms stop.
   - Both commands are computed from the same tick's states and published back to back in the same
     callback.
   - Both arms use identical `joint_velocity_controller` parameters, so their command smoothing
     (EMA, accel/jerk limits) delays both arms equally and the skew between them stays near 1 ms.
   - The node logs the inter-arm stamp skew and the tick jitter.
2. **Motion: shared phase.** Use `armos_core.control.BimanualSync` in `temporal` mode.
   - Both arms follow their paths on phases tied by the coupling gain. The slower arm's limits set the
     duration, so both start and arrive together.
   - **Extension, in armos_core:**
     - **Error-aware phase rate.** Scale the shared phase rate by `g(e_L, e_R)`, e.g.
       `clip(1 - max_i(e_i / e_slow), 0, 1)` with a smooth floor. When one arm lags (blocked,
       pushed, near a limit), both slow together; past `e_stop`, both hold. This is the
       "a lagging arm slows the other" behaviour in `bimanual.md`.
     - **Feedforward twists.** `BimanualSync.step` should also return each arm's target twist
       (`phi_dot · [dp; dθ]`), so the DLS gets velocity feedforward instead of a finite difference.
   - Modes exposed: `independent` (each arm on its own timing) and `temporal`.

#### DLS per arm
- **Law:** `q̇_i = J_iᵀ (J_i J_iᵀ + λ² I)⁻¹ (ν_ff,i + K e_i)`, using
  `armos_core.kinematics.dls.DampedLeastSquares`, the same law as `dls_franka_test.py`.
  - `J_i` is rotated into the world frame with the calibrated base rotation.
  - `e_i = [p_d − p; log(R_d Rᵀ)]`.
- **Null space:** joint-limit avoidance (`NullSpaceObjectives.joint_limit_null`) and an optional
  posture pull, projected through each arm's null space.
- **Limits:** clamp the twist norm; scale `q̇` uniformly to `max_joint_vel`.

#### Rigid two-arm mode (later step, for picking one object with both hands)
This is kinematic only, with no forces: `BimanualSync`'s `spatial` idea without the admittance.
- The object frame follows a trajectory, and each arm targets `T_obj · T_obj→ee_i`. The grasp
  transforms are captured from the measured poses when the mode starts.
- **Relative-pose feedback:** add the error of the EE-to-EE relative pose to both arms
  symmetrically, half each. Tracking differences then do not squeeze or stretch the held object.
- Keep it slow. Rigid kinematic control of a closed chain has no compliance, so the internal force
  grows with any calibration or tracking error. This is why the crisp impedance / admittance path
  exists for later force work.
- **Done when:** a rigid bar held by both arms moves 10 cm without visible strain or reflexes.

#### Safety (both arms stop together on any of these)
- **Startup checks:**
  - Both `joint_velocity_controller`s are active; refuse to start otherwise.
  - Preflight: simulate the whole commanded motion on both models first, as `dls_franka_test.py`
    does. Refuse if a joint comes within its limit margin, or the arms come closer than
    `min_arm_distance`.
- **Arm-to-arm distance.** Approximate each arm with spheres on its link frames in world, and
  check the minimum distance online too. This is the main risk in a handover. Start at 15 cm,
  lowered later per task.
- **Tracking.** Error above `max_pos_error` / `max_rot_error` on either arm.
- **Robot state.** Stale joint states, a robot error or reflex on either robot, a controller leaving
  `active`, or Ctrl-C.
- **Stop action.** Send an empty command to both arms; the controller then ramps to zero.

#### Interface (minimal; the demo layer comes later)
- **Service `~/move`.** Goal poses for both arms in world, a mode, and a duration or speed scale.
  Use a new `armos_interfaces` srv, or start with a param-driven test script.
- **Service `~/stop`.**
- **Topic `~/status`.** Phase, errors, and the reason for the last stop.
- **Test script `bimanual_dls_test.py`.**
  - Mirrored ±5 cm moves.
  - A move where one arm travels 2× farther than the other: temporal sync must make them arrive
    together.
  - A slow "meet in the middle" rehearsal of the handover pose with **no object**, stopping 15 cm
    apart.

#### Test order
1. armos_core unit tests:
   - Phase coupling with the error-aware rate.
   - Feedforward twists.
   - The DLS step for a world-rotated Jacobian.
   - The calibration solver on synthetic data.
2. Fake hardware with `calculate_dynamics` (from §3.1): both arms move, temporal sync arrives
   together, and safety stops trigger (pull a namespace's joint states → both stop).
3. Ask first. Real, **one arm enabled**: the node can run with one arm masked, holding the other
   with zero commands.
4. Ask first. Real, both arms, `independent` mode, ±3 cm, far apart.
5. Ask first. Real, both arms, `temporal` mode, then the unequal-distance test.
6. Ask first. Meet-in-the-middle rehearsal, slow.
7. Later: the rigid two-arm mode with a bar.

**Phase 3 is done when** steps 1–6 pass. Write the results in §4.

---

## 4. Results log (fill in on the Thor)

| Date | Phase / step | Robot | Result | Notes |
|---|---|---|---|---|
| 2026-11-30 | 1.3 cyclictest (in container, 60 s, build load ~14) | — | max = 4 µs on isolated core 12; 23 µs on core 3 | RT kernel already installed (6.8.12-rt-tegra, PREEMPT_RT); isolcpus=12,13 |
| 2026-11-30 | 1.4 network | A .17 / B .14 | ping 0% loss; RTT avg 0.26 ms (A) / 0.79 ms (B) | A on RJ45 enP2p1s0 1 Gb/s; B on USB RTL8152 100 Mb/s: replace with a 1 Gb/s USB 3 adapter |
| 2026-11-30 | 1.7 build + fake hw | — | 13 pkgs built; joint_velocity_controller active | Added ros-humble-moveit-core/msgs (franka_example_controllers needs them, undeclared) |
| 2026-11-30 | 2.2 echo_robot_state | B .14 | OK: 0.20.4 accepted by 5.9.1 | robot_mode Idle, no errors; Franka Hand (m_ee 0.73 kg). Link: RTL8153 USB at 100 Mb/s, ping RTT 0.28 ms avg |
| 2026-11-30 | 2.3 communication_test | B .14 | success rate min/avg/max = 0.89/1.00/1.00 (10000 samples) | Some packet loss (min 0.89) on the RTL8153 USB link at 100 Mb/s; no reflex, no errors after. Fix to 1 Gb/s before phase 3 |
| 2026-11-30 | 2.2 echo_robot_state | A .17 | OK: 0.20.4 accepted by 5.10.0 | robot_mode Idle, no current/last errors; EE configured as Franka Hand (m_ee 0.73 kg, F_T_EE z 0.1034) |
| 2026-11-30 | 2.3 communication_test | A .17 | success rate min/avg/max = 1.00/1.00/1.00 (10000 samples), lost = 0 | RJ45 1 Gb/s, not CPU-pinned; no errors after; zero-torque drift j2 ~0.2° |
| 2026-11-30 | 2.6 DLS full | A .17 / B .14 | both pass; last run max err = 1.5 mm / 0.11 deg | user-run. B's first full run aborted on a joint_motion_generator_acceleration_discontinuity reflex during 3.7 ms control-loop stall bursts (100 Mb/s USB link); passed on a clean relaunch |
| 2026-11-30 | 3.1 fake hw, namespaces | /left, /right | dls_franka_test per namespace: 0.6 / 0.5 mm; other arm unchanged | calculate_dynamics in mock hw (franka_ros2.patch); per-ns TF |
| 2026-11-30 | 3.2 calibration (touch) | both | yaw fit, 3 desk points: right base [0.0225, -0.6293, 0.0026] m, yaw 0.58 deg; RMS 3.55 mm | points only 15.6 cm apart (yaw resolved to ~1 deg; translation-only RMS 3.65 mm). Redo >= 40 cm spread before spatial work with an object |
| 2026-11-30 | 3.3 fake hw, bimanual_dls_test | both | temporal 5/10 cm: arrive together (0 ms, 0.1 % progress gap); independent: 1665 ms apart; spatial z 5 cm + rz 5 deg: EE-EE pose held 0.8 mm / 0.02 deg | masked arm OK; preflight rejects clearance < 15 cm |

## 5. Open decisions (ask the user)
1. Network: option A (switch) or B (separate ports)? Keep `192.168.1.x` or move to `172.16.0.x`?
2. Which robot is `left` and which is `right` (mounting / workspace)?
3. Grippers: is a Franka Hand on both arms (`load_gripper`)?
4. Handover and picking task details: object, poses, and who gives / receives. These get their own
   plan after phase 3.
