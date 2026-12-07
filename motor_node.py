#!/usr/bin/env python3
"""motor_node.py - the robot's wheels as a ROS 2 node.  (Started by bringup.py.)

  Subscribes /cmd_vel   geometry_msgs/msg/Twist   linear.x  = forward (-1..1, 1 = max_speed)
                                                  angular.z = turn    (-1..1, + = LEFT, counter-clockwise)
  Publishes  /wheels    std_msgs/msg/Float32MultiArray   [left %, right %] actually sent to the motors
  Parameters max_speed   (% power at linear.x = 1)    turn_speed (% power at angular.z = 1)
             min_speed   (smallest % that still moves) cmd_timeout (s: no new /cmd_vel -> stop)
Safety: the motors stop by themselves if no /cmd_vel arrives for cmd_timeout seconds.
Built on the ME/EE 5990 course robot starter code (Dr. Alireza Fath, University of Vermont).
"""
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray

import config as C
import ros_lib as R2


def mix(lin, ang, drive_speed, turn_speed):
    """Differential drive: turn (lin, ang) into (left %, right %).
    Spin LEFT (ang > 0) = left wheel slower/backward, right wheel faster/forward."""
    # Forward part is the same for both wheels; the turn part is subtracted on the left
    # and added on the right.   Example: lin=1, ang=0 -> (60, 60);  lin=0, ang=1 -> (-60, 60)
    left = lin * drive_speed - ang * turn_speed
    right = lin * drive_speed + ang * turn_speed
    return left, right


def raise_to_min(v, min_speed):
    "TT motors do not move below about 40 %: small non-zero commands are raised to min_speed."
    if v == 0 or abs(v) >= min_speed:
        return v
    return min_speed if v > 0 else -min_speed


class MotorNode(Node):
    def __init__(self, bot):
        super().__init__("motor_node")
        self.bot = bot
        R2.declare(self, "max_speed", float(C.DRIVE_SPEED))
        R2.declare(self, "turn_speed", float(C.TURN_SPEED))
        R2.declare(self, "min_speed", float(C.MIN_SPEED))
        R2.declare(self, "cmd_timeout", 0.5)
        R2.numbers_only(self, ("max_speed", "turn_speed", "min_speed", "cmd_timeout"))
        self.count = 0
        self.last = (0.0, 0.0)
        # Velocity commands (from follow_node, teleop_node, ...) arrive on /cmd_vel as Twist messages.
        self.sub = self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
        self.wheels_pub = self.create_publisher(Float32MultiArray, "/wheels", 10)
        self.get_logger().info("motor_node up: listening on /cmd_vel")

    def p(self, name):
        return float(self.get_parameter(name).value)

    def on_cmd_vel(self, msg):
        lin = max(-1.0, min(1.0, float(msg.linear.x)))
        ang = max(-1.0, min(1.0, float(msg.angular.z)))
        left, right = mix(lin, ang, self.p("max_speed"), self.p("turn_speed"))
        left = max(-100.0, min(100.0, raise_to_min(left, self.p("min_speed"))))
        right = max(-100.0, min(100.0, raise_to_min(right, self.p("min_speed"))))
        if self.bot is not None:
            self.bot.set_motors(left, right, hold=self.p("cmd_timeout"))
        self.count += 1
        self.last = (left, right)
        out = Float32MultiArray()
        out.data = [float(left), float(right)]
        self.wheels_pub.publish(out)

    def on_shutdown(self):
        if self.bot is not None:
            self.bot.stop()


if __name__ == "__main__":
    print("Start the motors with:  ./run.sh bringup.py   (it runs camera_node + motor_node together)")
