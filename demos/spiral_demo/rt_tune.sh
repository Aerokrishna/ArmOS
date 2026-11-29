#!/bin/bash
# Reduce libfranka "communication_constraints_violation" reflexes on this laptop (generic, non-RT kernel).
# Run with sudo; none of it survives a reboot. Keep the charger plugged in (on battery the CPU throttles).
#     sudo ~/armos_ws/demos/spiral_demo/rt_tune.sh          # 1. before the bringup (moves every process, incl. your shells)
#     ... bringup ...
#     sudo ~/armos_ws/demos/spiral_demo/rt_tune.sh          # 2. after it: pins ros2_control_node to RT_CPUS
#
# CPU split (i5-1335U: CPUs 0-3 = P-cores 0 and 1 with their hyperthreads, 4-11 = E-cores):
#     RT_CPUS     2,3  (P-core 1, both hyperthreads) only ros2_control_node + the robot NIC's USB IRQ
#     OTHER_CPUS  everything else: every other process (demo script, admittance node, gripper, rviz, ...) and IRQ
# New processes inherit their parent's CPUs, so after step 1 everything you start stays off RT_CPUS.
set -u
IF=${IF:-enx00e04c63621d}           # USB ethernet adapter to the robot
RT_CPUS=${RT_CPUS:-2,3}
OTHER_CPUS=${OTHER_CPUS:-0,1,4-11}

if [ "$(id -u)" != 0 ]; then echo "run with sudo"; exit 1; fi

echo "== CPU: performance governor on every core"
cpupower frequency-set -g performance >/dev/null && cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c

echo "== CPU: disable deep idle states (C2/C3 wake up in 127+ us; keep POLL and C1)"
cpupower idle-set -D 2 >/dev/null
for s in /sys/devices/system/cpu/cpu0/cpuidle/state*; do echo "$(cat "$s/name"): disable=$(cat "$s/disable")"; done

echo "== $IF: no USB autosuspend"
net_irq=""
if [ -e "/sys/class/net/$IF/device" ]; then
    usb=$(dirname "$(readlink -f "/sys/class/net/$IF/device")")
    echo on > "$usb/power/control" && echo "$usb/power/control = $(cat "$usb/power/control")"
    pci=$(readlink -f "/sys/class/net/$IF/device" | grep -o '0000:[0-9a-f:.]*' | tail -1)
    net_irq=$(grep "$pci" /proc/interrupts | awk -F: '{gsub(/ /, "", $1); print $1}' | head -1)
else
    echo "no interface $IF (set IF=...)"
fi

echo "== IRQs: all on $OTHER_CPUS, the robot NIC's (${net_irq:-not found}) on $RT_CPUS (irqbalance stopped)"
systemctl stop irqbalance 2>/dev/null
for d in /proc/irq/[0-9]*; do
    echo "$OTHER_CPUS" > "$d/smp_affinity_list" 2>/dev/null
done
if [ -n "$net_irq" ]; then
    echo "$RT_CPUS" > "/proc/irq/$net_irq/smp_affinity_list" && echo "IRQ $net_irq -> $(cat /proc/irq/"$net_irq"/smp_affinity_list)"
fi

pid=$(pgrep -f -o ros2_control_node)
echo "== processes: everything except ros2_control_node on $OTHER_CPUS"
n=0
for p in $(ps -eo pid=); do
    [ "$p" = "${pid:-x}" ] && continue
    taskset -a -p -c "$OTHER_CPUS" "$p" >/dev/null 2>&1 && n=$((n + 1))
done
echo "moved $n processes (kernel threads bound to a CPU stay)"

echo "== ros2_control_node: FIFO threads (libfranka 99, control loop 50) on $RT_CPUS, its other threads on $OTHER_CPUS"
if [ -z "$pid" ]; then
    echo "not running: run this script again after the bringup"
else
    # Only the real-time (FIFO / RR) threads go on RT_CPUS. The normal threads (executor, DDS: they
    # publish current_pose and the wrench) would starve behind them there, and the admittance node
    # would see those topics arrive in bursts ("Pose / wrench stale").
    ps -L -o tid=,cls= -p "$pid" | while read -r tid cls; do
        case "$cls" in
            FF|RR) taskset -p -c "$RT_CPUS" "$tid" >/dev/null ;;
            *)     taskset -p -c "$OTHER_CPUS" "$tid" >/dev/null ;;
        esac
    done
    ps -L -o tid,cls,rtprio,psr,comm -p "$pid"
fi
