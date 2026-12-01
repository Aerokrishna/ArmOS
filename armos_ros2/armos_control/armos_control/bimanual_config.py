"""Load and validate config/bimanual.yaml (no ROS imports: used by the launch file and the nodes)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np
import yaml

from armos_core.control.bimanual import BimanualCfg
from armos_core.control.bimanual_dls import BimanualDlsCfg
from armos_core.control.pose_tracking import PoseTrackingCfg
from armos_core.math.se3 import make_T
from armos_core.math.so3 import rpy_to_rot

ARM_NAMES = ("left", "right")


@dataclass
class ArmCfg:
    name: str
    namespace: str
    robot_ip: str
    robot_type: str
    load_gripper: bool
    T_world_base: np.ndarray

    @property
    def joint_names(self) -> list[str]:
        return [f"{self.robot_type}_joint{i}" for i in range(1, 8)]

    @property
    def ns(self) -> str:
        """'/left' (or '' without a namespace), for building absolute topic names."""
        return f"/{self.namespace}" if self.namespace else ""


def default_config_path() -> str:
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("armos_control"), "config", "bimanual.yaml")


def load(path: str | None = None) -> dict:
    """Parsed config with `arms` turned into {name: ArmCfg}."""
    path = path or default_config_path()
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    arms = raw.get("arms") or {}
    if set(arms) != set(ARM_NAMES):
        raise ValueError(f"{path}: arms must be exactly {ARM_NAMES}, got {sorted(arms)}")
    out = dict(raw)
    out["arms"] = {}
    namespaces = set()
    for name in ARM_NAMES:
        a = arms[name]
        ns = str(a.get("namespace", name)).strip("/")
        if not ns or ns in namespaces:
            raise ValueError(f"{path}: arm '{name}' needs a unique, non-empty namespace")
        namespaces.add(ns)
        xyz = np.asarray(a.get("base_xyz", [0, 0, 0]), dtype=float).reshape(3)
        rpy = np.asarray(a.get("base_rpy", [0, 0, 0]), dtype=float).reshape(3)
        out["arms"][name] = ArmCfg(name=name, namespace=ns, robot_ip=str(a["robot_ip"]),
                                   robot_type=str(a.get("robot_type", "fr3")),
                                   load_gripper=bool(a.get("load_gripper", False)),
                                   T_world_base=make_T(xyz, rpy_to_rot(rpy)))
    out["path"] = path
    return out


def dls_cfg(cfg: dict, mode: str) -> BimanualDlsCfg:
    """BimanualDlsCfg from the config's safety / tracking / sync / spatial sections."""
    s, t, y = cfg.get("safety", {}), cfg.get("tracking", {}), dict(cfg.get("sync", {}))
    error_feedback = bool(y.pop("error_feedback", True))
    for k in ("slow_rot_error", "stop_rot_error"):
        if f"{k}_deg" in y:
            y[k] = math.radians(y.pop(f"{k}_deg"))
    sync_mode = "temporal" if mode == "temporal" else "independent"
    return BimanualDlsCfg(
        mode=mode,
        sync=BimanualCfg(mode=sync_mode, **y),
        tracking=PoseTrackingCfg(**t),
        error_feedback=error_feedback,
        relative_gain=float(cfg.get("spatial", {}).get("relative_gain", 1.0)),
        hold_time=float(cfg.get("hold_time", 1.0)),
        max_pos_error=float(s.get("max_pos_error", 0.03)),
        max_rot_error=math.radians(float(s.get("max_rot_error_deg", 8.0))),
        joint_limit_margin=float(s.get("joint_limit_margin", 0.05)),
        min_clearance=float(s.get("min_clearance", 0.15)),
        sphere_radius=float(s.get("sphere_radius", 0.08)),
    )


def clearance_frames(cfg: dict, arm: ArmCfg) -> list[str]:
    """Clearance-sphere frames for this arm (the config lists them for fr3; robot_type substituted)."""
    frames = cfg.get("safety", {}).get("clearance_frames") or [f"fr3_link{i}" for i in range(3, 9)]
    return [f.replace("fr3_", f"{arm.robot_type}_", 1) if f.startswith("fr3_") else f for f in frames]
