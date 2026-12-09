#!/usr/bin/env bash
# Read-only stereo bucket annotation preview (camera1 + depth panel).
# Coexists with run_camera.sh: its own lock, its own port, no ROS publishers.
set -e
cd "$(dirname "$0")"
source /opt/ros/humble/setup.bash
source "$HOME/odin_latest/install/setup.bash"
export ROS_DOMAIN_ID=69 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp OPENBLAS_NUM_THREADS=1
# Lock against a duplicate preview; the production service keeps its own lock.
exec 9>/tmp/t800_bucket_stereo_annotate.lock
flock -n 9 || { echo 'Stereo annotation preview is already running' >&2; exit 1; }
if ! pgrep -f '[o]din_ros_driver_node' >/dev/null; then
  echo 'Odin2 camera driver is not running; start run_camera.sh first' >&2
  exit 1
fi
echo "$$" > stereo_annotate.pid
exec python3 -m bucket_vision.stereo_annotate --assets "$PWD" "$@"
