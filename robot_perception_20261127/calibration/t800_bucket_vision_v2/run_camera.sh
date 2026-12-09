#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
source "$HOME/odin_latest/install/setup.bash"
export ROS_DOMAIN_ID=69 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp OPENBLAS_NUM_THREADS=1
# Prevent a second instance of this perception service. No motor processes touched.
exec 9>/tmp/t800_bucket_vision_v2.lock
flock -n 9 || { echo 'Bucket vision is already running' >&2; exit 1; }
if ! pgrep -f '[o]din_ros_driver_node' >/dev/null; then
  setsid nohup ros2 launch odin_ros_driver_rev1 driver.launch.py start_rviz:=false \
    > camera.log 2>&1 < /dev/null 9>&- &
fi
echo "$$" > vision.pid
exec python3 -m bucket_vision.node --assets "$PWD" --source apriltag \
  --tag-config apriltag_bucket.json "$@"
