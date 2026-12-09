#!/bin/bash
source /opt/ros/humble/setup.bash
source /home/ubuntu/odin_latest_3.3.0_backup_20260929162032/install/setup.bash
export ROS_DOMAIN_ID=69
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_LOCALHOST_ONLY=0
exec ros2 launch odin_ros_driver_rev1 driver.launch.py start_rviz:=false
