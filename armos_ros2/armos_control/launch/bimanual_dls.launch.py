############################################################################
# Brings up BOTH FR3 arms, each in its own namespace with joint_velocity_controller active, from
# armos_control/config/bimanual.yaml (namespaces, robot IPs, grippers).
#
#   ros2 launch armos_control bimanual_dls.launch.py                       # real robots
#   ros2 launch armos_control bimanual_dls.launch.py use_fake_hardware:=true
#   ros2 launch armos_control bimanual_dls.launch.py arms:=left            # one arm only
#   ros2 launch armos_control bimanual_dls.launch.py ui:=true start_controller:=cartesian_controller
#       (control UI per arm, e.g. to jog the TCPs for the base-to-base calibration)
#
# Per arm this includes franka_custom_control/cartesian_control.launch.py with that arm's
# namespace: ros2_control_node, robot_state_publisher (TF under /<ns>/tf), the crisp controllers
# (inactive), joint_velocity_controller (ACTIVE), gripper, set_collision_behavior (real only).
# Nothing here commands motion. Then, one at a time:
#   ros2 run franka_custom_control dls_franka_test.py --ros-args -r __ns:=/left
#   ros2 run armos_control bimanual_dls_test --ros-args -p mode:=temporal
############################################################################

import os
import tempfile

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

from armos_control import bimanual_config


def launch_setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    cfg = bimanual_config.load(arg('config_file') or None)
    wanted = [a.strip() for a in arg('arms').split(',') if a.strip()]
    bad = [a for a in wanted if a not in bimanual_config.ARM_NAMES]
    if bad or not wanted:
        raise RuntimeError(f"arms must be a comma list of {bimanual_config.ARM_NAMES}, got '{arg('arms')}'")
    fake = arg('use_fake_hardware').lower()
    cartesian = os.path.join(FindPackageShare('franka_custom_control').perform(context),
                             'launch', 'cartesian_control.launch.py')
    print(f"[bimanual_dls] config {cfg['path']}; arms {wanted}; use_fake_hardware={fake}")

    actions = []
    for name in wanted:
        arm = cfg['arms'][name]
        # one franka.config.yaml-style robot entry per arm, consumed by cartesian_control.launch.py
        entry = {'ROBOT': {
            'robot_type': arm.robot_type, 'arm_prefix': '', 'namespace': arm.namespace,
            'robot_ip': arm.robot_ip, 'load_gripper': str(arm.load_gripper).lower(),
            'use_fake_hardware': fake, 'fake_sensor_commands': 'false', 'use_rviz': 'false',
            'joint_state_rate': 100}}
        tmp = tempfile.NamedTemporaryFile('w', prefix=f'bimanual_{name}_', suffix='.yaml', delete=False)
        yaml.safe_dump(entry, tmp)
        tmp.close()
        print(f"[bimanual_dls]   {name}: /{arm.namespace}  ip {arm.robot_ip}  "
              f"gripper {arm.load_gripper}  ({tmp.name})")
        # scoped + not forwarding: each arm's launch arguments stay its own
        actions.append(GroupAction([IncludeLaunchDescription(
            PythonLaunchDescriptionSource(cartesian),
            launch_arguments={
                'robot_config_file': tmp.name,
                'start_controller': arg('start_controller') or cfg.get('controller', 'joint_velocity_controller'),
                'ui': arg('ui'),
                'rviz': arg('rviz'),
                'collision_config': arg('collision_config'),
                'joint_state_rate': '100',
                'ee_frame': 'auto',
                'mock_velocity_dynamics': arg('mock_velocity_dynamics'),
                'robot_ip': '', 'load_gripper': '', 'use_fake_hardware': '',
                'namespace': '', 'robot_type': '',
            }.items())], scoped=True, forwarding=False))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value='',
                              description='Bimanual config (default: armos_control/config/bimanual.yaml).'),
        DeclareLaunchArgument('use_fake_hardware', default_value='false',
                              description='true: mock hardware that integrates velocity commands.'),
        DeclareLaunchArgument('arms', default_value='left,right',
                              description='Which arms to bring up: left,right | left | right.'),
        DeclareLaunchArgument('rviz', default_value='false',
                              description='One RViz per arm, each on its own /<ns>/tf.'),
        DeclareLaunchArgument('ui', default_value='false',
                              description='Start franka_control_ui in each arm namespace.'),
        DeclareLaunchArgument('start_controller', default_value='',
                              description='Controller to activate per arm (default: config controller, '
                                          'joint_velocity_controller).'),
        DeclareLaunchArgument('mock_velocity_dynamics', default_value='auto',
                              description='Fake hardware only: integrate velocity commands (auto: when '
                                          'joint_velocity_controller starts). false: torque controllers '
                                          '(e.g. switching to cartesian_controller) work, nothing moves.'),
        DeclareLaunchArgument('collision_config', default_value='default',
                              description='Passed to cartesian_control (default | none | <file>).'),
        OpaqueFunction(function=launch_setup),
    ])
