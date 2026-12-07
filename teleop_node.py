#!/usr/bin/env python3
"""teleop_node.py - drive the robot by keyboard THROUGH ROS 2 (Terminal 2, bringup.py must be running).

  ./run.sh teleop_node.py
  W / A / S / D (hold)  drive          SPACE  stop          + / -  faster / slower
  F  ask camera_node to save a FREE picture      (service call /camera_node/save_free)
  B  ask camera_node to save a BLOCKED picture   (service call /camera_node/save_blocked)
  P  save a photo                                 (service call /camera_node/save_image)
  X or Ctrl+C  quit
This node only PUBLISHES /cmd_vel and CALLS services. It never touches the motors itself -
motor_node does. That is the whole idea of ROS 2. Nothing to fill in here.
"""
import time

import ros_lib as R2
R2.need_ros()
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_srvs.srv import Trigger

import robot_lib as R

MOVES = {"w": (1.0, 0.0), "s": (-1.0, 0.0), "a": (0.0, 1.0), "d": (0.0, -1.0)}
FIRST_HOLD, REPEAT_HOLD = 0.55, 0.15     # same key-hold timing as the teleop lab
RATE = 10.0                              # /cmd_vel messages per second while a key is held


class TeleopNode(Node):
    def __init__(self, keys):
        super().__init__("teleop_node")
        self.keys = keys
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.clients_ = {k: self.create_client(Trigger, "/camera_node/" + n)
                         for k, n in (("f", "save_free"), ("b", "save_blocked"), ("p", "save_image"))}
        self.scale = 1.0
        self.cmd = (0.0, 0.0)
        self.until = 0.0
        self.last_key, self.last_time = None, 0.0
        self.t_pub = 0.0
        self.zeros_left = 0
        self.msg = ""

    def call(self, k):
        cli = self.clients_[k]
        if not cli.service_is_ready():
            self.msg = "service not ready - is bringup.py running?"
            return
        fut = cli.call_async(Trigger.Request())
        fut.add_done_callback(lambda f: setattr(self, "msg", f.result().message if f.result() else "call failed"))

    def loop(self):
        now = time.monotonic()
        for ch in self.keys.get():
            if ch in MOVES:
                hold = REPEAT_HOLD if (ch == self.last_key and now - self.last_time < FIRST_HOLD) else FIRST_HOLD
                lin, ang = MOVES[ch]
                self.cmd = (lin * self.scale, ang * self.scale)
                self.until = now + hold
                self.last_key, self.last_time = ch, now
                self.t_pub = 0.0
            elif ch == " ":
                self.until = 0.0
            elif ch in "+=":
                self.scale = min(1.5, round(self.scale + 0.1, 2))
            elif ch in "-_":
                self.scale = max(0.5, round(self.scale - 0.1, 2))
            elif ch in self.clients_:
                self.call(ch)
            elif ch == "x":
                raise SystemExit
        if now - self.t_pub >= 1.0 / RATE:
            self.t_pub = now
            t = Twist()
            if now < self.until:
                t.linear.x, t.angular.z = self.cmd
                self.zeros_left = 3
                self.pub.publish(t)
            elif self.zeros_left > 0:          # send 'stop' a few times, then go quiet
                self.zeros_left -= 1
                self.pub.publish(t)
            state = "lin %+.1f ang %+.1f" % (t.linear.x, t.angular.z)
            print("\r  /cmd_vel %s | scale %.1f | %-45s" % (state, self.scale, self.msg[:45]), end="", flush=True)

    def on_shutdown(self):
        self.pub.publish(Twist())


def main():
    R2.init()
    R.stop_on_signals()
    with R.KeyReader() as keys:
        if not keys.ok:
            print("Run this in your SSH terminal (it needs the keyboard).")
            return
        node = TeleopNode(keys)
        print(__doc__)
        R2.run_nodes([node], loop=node.loop, period=0.02)
    print("\nteleop stopped.")


if __name__ == "__main__":
    main()
