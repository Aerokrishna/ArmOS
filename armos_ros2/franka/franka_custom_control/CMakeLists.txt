cmake_minimum_required(VERSION 3.8)
project(franka_custom_control)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(controller_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(realtime_tools REQUIRED)
find_package(std_msgs REQUIRED)
find_package(franka_msgs REQUIRED)

# ros2_control controller plugins
add_library(${PROJECT_NAME}_controllers SHARED
  src/joint_velocity_controller.cpp
)
target_include_directories(${PROJECT_NAME}_controllers PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(${PROJECT_NAME}_controllers
  controller_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
  realtime_tools
  std_msgs
  franka_msgs
)
pluginlib_export_plugin_description_file(controller_interface franka_custom_control_plugins.xml)

install(TARGETS ${PROJECT_NAME}_controllers
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(DIRECTORY include/
  DESTINATION include
)

# Control UI (PyQt5) python package + executable
ament_python_install_package(franka_control_ui PACKAGE_DIR ui/franka_control_ui)
install(
  PROGRAMS scripts/franka_control_ui scripts/set_collision_behavior.py scripts/dls_franka_test.py
  DESTINATION lib/${PROJECT_NAME}
)

# Bimanual / admittance nodes
install(
  PROGRAMS bimanual/admittance_controller.py bimanual/admittance_test_publisher.py
  DESTINATION lib/${PROJECT_NAME}
)

# Insertion (spiral search on top of the admittance node)
install(
  PROGRAMS insertion/spiral_search.py insertion/spiral_insertion_demo.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY launch config
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
