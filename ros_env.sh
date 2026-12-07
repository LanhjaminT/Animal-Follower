# ros_env.sh - load ROS 2 into THIS terminal.   Usage:  source ./ros_env.sh
# Picks Humble (JetPack 6, Ubuntu 22.04) or Jazzy (JetPack 7, Ubuntu 24.04) automatically.
_LAB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROS_SETUP=""
for _d in humble jazzy lyrical kilted; do
  if [ -f "/opt/ros/$_d/setup.bash" ]; then ROS_SETUP="/opt/ros/$_d/setup.bash"; break; fi
done
if [ -z "$ROS_SETUP" ]; then
  echo "ROS 2 is not installed on this robot yet. Install it first (see README, needs internet)."
else
  # ROS setup scripts read unset variables; relax 'set -u' if a user has it on
  case $- in *u*) _LAB_U=1; set +u;; *) _LAB_U=0;; esac
  source "$ROS_SETUP"
  [ "$_LAB_U" = 1 ] && set -u
  export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
  export RCUTILS_COLORIZED_OUTPUT=1
  echo "ROS 2 $ROS_DISTRO loaded in this terminal (domain $ROS_DOMAIN_ID)."
fi
unset _d _LAB_U
