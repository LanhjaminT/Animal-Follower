#!/bin/bash
# run.sh - start a robot program with ROS 2, the right Python and the motor pins ready.
# Usage:  ./run.sh <program.py> [options]        example:  ./run.sh check_ros.py
cd "$(dirname "$0")" || exit 1
if [ -z "$1" ] || [ ! -f "$1" ]; then
  echo "Usage: ./run.sh <program.py> [options]    (run it from this folder)"
  exit 1
fi
# 1) Load ROS 2 (quietly). Programs that need ROS print a clear message if it is missing.
source ./ros_env.sh > /dev/null
# 2) Pick Python: edgeai environment first (it has OpenCV, PyTorch and Ultralytics).
PY=""
CANDIDATES=""
[ -n "$VIRTUAL_ENV" ] && CANDIDATES="$VIRTUAL_ENV/bin/python3"
CANDIDATES="$CANDIDATES $HOME/edgeai/bin/python3 /usr/bin/python3"
NEED="import cv2, numpy"
[ -n "$ROS_DISTRO" ] && NEED="import cv2, numpy, rclpy"
for c in $CANDIDATES; do
  if [ -x "$c" ] && "$c" -c "$NEED" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  for c in $CANDIDATES; do
    if [ -x "$c" ] && "$c" -c "import cv2, numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "ERROR: no Python with OpenCV found. Is the edgeai virtual environment at ~/edgeai ?"
  exit 1
fi
echo "Using Python: $PY   ROS 2: ${ROS_DISTRO:-not found}"
# 3) Motor pin setup (same lines as setup_motor_pins.sh). Safe to repeat every run.
sudo busybox devmem 0x2430068 w 0x8   # pin 29 - ENA
sudo busybox devmem 0x2430070 w 0x8   # pin 31 - IN1
sudo busybox devmem 0x243D048 w 0x5   # pin 37 - IN2
sudo busybox devmem 0x2434080 w 0x5   # pin 32 - ENB
sudo busybox devmem 0x2440020 w 0x5   # pin 15 - IN3
sudo busybox devmem 0x2434040 w 0x4   # pin 33 - IN4
# 4) Run as root (GPIO + camera) and pass the ROS 2 settings through sudo.
exec sudo env "PATH=$PATH" "PYTHONPATH=$PYTHONPATH" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" \
  "AMENT_PREFIX_PATH=$AMENT_PREFIX_PATH" "ROS_DISTRO=$ROS_DISTRO" "ROS_VERSION=$ROS_VERSION" \
  "ROS_PYTHON_VERSION=$ROS_PYTHON_VERSION" "ROS_DOMAIN_ID=$ROS_DOMAIN_ID" \
  "RCUTILS_COLORIZED_OUTPUT=1" "PYTHONUNBUFFERED=1" "$PY" "$@"
