#!/usr/bin/env python3
"""bringup.py - start the robot's ROS 2 nodes (Terminal 1).  Leave it running.

  ./run.sh bringup.py              camera_node + motor_node + view_node
  ./run.sh bringup.py --no-motors  camera only (motors never move)

  camera_node : publishes /image_raw, offers save services
  motor_node  : listens to /cmd_vel and drives the wheels (stops by itself if commands stop)
  view_node   : shows the camera + /cmd_vel at http://192.168.50.1:8080
Ctrl+C here stops everything and the wheels.
Built on the ME/EE 5990 course robot starter code (Dr. Alireza Fath, University of Vermont).
"""
import argparse
import time

import ros_lib as R2
R2.need_ros()
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist

import robot_lib as R
from camera_node import CameraNode


class ViewNode(Node):
    "Subscribes to the camera and /cmd_vel topics and draws them on the live view page."

    def __init__(self, view):
        super().__init__("view_node")
        self.view = view
        self.cmd = None
        self.t_cmd = 0.0
        self.create_subscription(Image, "/image_raw", self.on_image, R2.sensor_qos(1))
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)

    def on_cmd(self, msg):
        self.cmd, self.t_cmd = (msg.linear.x, msg.angular.z), time.monotonic()

    def on_image(self, msg):
        img = R2.msg_to_image(msg)
        lines = ["/image_raw %dx%d" % (msg.width, msg.height)]
        if self.cmd is not None and time.monotonic() - self.t_cmd < 1.0:
            lines.append("/cmd_vel lin %.2f ang %.2f" % self.cmd)
        else:
            lines.append("/cmd_vel (none)")
        self.view.update(img, lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-motors", action="store_true", help="camera only, wheels never move")
    args = ap.parse_args()
    R2.init()
    R.stop_on_signals()
    bot = cam = view = None
    try:
        cam = R.Camera()
        nodes = [CameraNode(cam)]
        if not args.no_motors:
            bot = R.Robot()
            from motor_node import MotorNode
            nodes.append(MotorNode(bot))
        view = R.LiveView()
        nodes.append(ViewNode(view))
        print("\nRunning: %s.   Open a SECOND terminal for ros2 commands.   Ctrl+C = stop.\n"
              % ", ".join(n.get_name() for n in nodes), flush=True)
        state = {"t": time.monotonic()}

        def status():
            if time.monotonic() - state["t"] >= 2.0:
                state["t"] = time.monotonic()
                cn = nodes[0]
                msg = "  camera %.0f FPS | published %d" % (cam.fps, cn.sent)
                for n in nodes:
                    if n.get_name() == "motor_node":
                        msg += " | /cmd_vel msgs %d | wheels L %4.0f R %4.0f" % (n.count, n.last[0], n.last[1])
                print("\r" + msg + "     ", end="", flush=True)
        R2.run_nodes(nodes, loop=status)
    finally:
        if bot is not None:
            bot.close()
        if view is not None:
            view.close()
        if cam is not None:
            cam.close()
        if rclpy.ok():
            rclpy.shutdown()
        print("\nbringup stopped. Wheels off, camera closed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
