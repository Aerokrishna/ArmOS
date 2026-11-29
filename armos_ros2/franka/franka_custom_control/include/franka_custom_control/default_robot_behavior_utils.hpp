#pragma once

#include <franka_msgs/srv/set_full_collision_behavior.hpp>

namespace franka_custom_control::DefaultRobotBehavior {

/**
 * @brief Provides a default collision behavior configuration request for Franka robot.
 *
 * These threshold values define nominal and acceleration torque/force limits for safety.
 * You can customize these values if needed for your specific controller.
 */
inline franka_msgs::srv::SetFullCollisionBehavior::Request::SharedPtr
getDefaultCollisionBehaviorRequest() {
  auto request = std::make_shared<franka_msgs::srv::SetFullCollisionBehavior::Request>();

  request->lower_torque_thresholds_nominal = {25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0};
  request->upper_torque_thresholds_nominal = {35.0, 35.0, 32.0, 30.0, 29.0, 27.0, 24.0};
  request->lower_torque_thresholds_acceleration = {25.0, 25.0, 22.0, 20.0, 19.0, 17.0, 14.0};
  request->upper_torque_thresholds_acceleration = {35.0, 35.0, 32.0, 30.0, 29.0, 27.0, 24.0};
  request->lower_force_thresholds_nominal = {30.0, 30.0, 30.0, 25.0, 25.0, 25.0};
  request->upper_force_thresholds_nominal = {40.0, 40.0, 40.0, 35.0, 35.0, 35.0};
  request->lower_force_thresholds_acceleration = {30.0, 30.0, 30.0, 25.0, 25.0, 25.0};
  request->upper_force_thresholds_acceleration = {40.0, 40.0, 40.0, 35.0, 35.0, 35.0};


  // request->lower_torque_thresholds_nominal = {30.0, 30.0, 26.0, 24.0, 23.0, 20.0, 17.0};
  // request->upper_torque_thresholds_nominal = {42.0, 42.0, 38.0, 36.0, 35.0, 32.0, 29.0};

  // request->lower_torque_thresholds_acceleration = {30.0, 30.0, 26.0, 24.0, 23.0, 20.0, 17.0};
  // request->upper_torque_thresholds_acceleration = {42.0, 42.0, 38.0, 36.0, 35.0, 32.0, 29.0};

  // request->lower_force_thresholds_nominal = {36.0, 36.0, 36.0, 30.0, 30.0, 30.0};
  // request->upper_force_thresholds_nominal = {48.0, 48.0, 48.0, 42.0, 42.0, 42.0};

  // request->lower_force_thresholds_acceleration = {36.0, 36.0, 36.0, 30.0, 30.0, 30.0};
  // request->upper_force_thresholds_acceleration = {48.0, 48.0, 48.0, 42.0, 42.0, 42.0};

  // request->lower_torque_thresholds_nominal = {39.0, 39.0, 34.0, 31.0, 29.0, 26.0, 22.0};
  // request->upper_torque_thresholds_nominal = {54.0, 54.0, 50.0, 47.0, 45.0, 42.0, 37.0};

  // request->lower_torque_thresholds_acceleration = {39.0, 39.0, 34.0, 31.0, 29.0, 26.0, 22.0};
  // request->upper_torque_thresholds_acceleration = {54.0, 54.0, 50.0, 47.0, 45.0, 42.0, 37.0};

  // request->lower_force_thresholds_nominal = {47.0, 47.0, 47.0, 39.0, 39.0, 39.0};
  // request->upper_force_thresholds_nominal = {62.0, 62.0, 62.0, 54.0, 54.0, 54.0};

  // request->lower_force_thresholds_acceleration = {47.0, 47.0, 47.0, 39.0, 39.0, 39.0};
  // request->upper_force_thresholds_acceleration = {62.0, 62.0, 62.0, 54.0, 54.0, 54.0};

  return request;
}

}  // namespace franka_custom_control::DefaultRobotBehavior
