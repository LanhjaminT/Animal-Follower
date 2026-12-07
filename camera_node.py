#!/usr/bin/env python3
"""camera_node.py - the robot's eyes as a ROS 2 node.  (Started by bringup.py.)

  Publishes  /image_raw        sensor_msgs/msg/Image   newest camera picture, 'fps' times per second
  Services   /camera_node/save_image    std_srvs/srv/Trigger  -> saves a photo to snapshots/
             /camera_node/save_free     std_srvs/srv/Trigger  -> saves a FREE training picture
             /camera_node/save_blocked  std_srvs/srv/Trigger  -> saves a BLOCKED training picture
  Parameters fps   (default 15)   how many pictures per second to publish (1-30)
             width (default 160)  width of the published picture in pixels (80-320)
Built on the ME/EE 5990 course robot starter code (Dr. Alireza Fath, University of Vermont).
"""
import os
import time
import uuid

import cv2
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger

import robot_lib as R
import ros_lib as R2

HERE = os.path.dirname(os.path.abspath(__file__))


class CameraNode(Node):
    def __init__(self, cam):
        super().__init__("camera_node")
        self.cam = cam
        R2.declare(self, "fps", 30.0)
        R2.declare(self, "width", 160)
        R2.numbers_only(self, ("fps", "width"))
        # publisher: best-effort, keep only the newest picture (old pictures are useless to a robot)
        self.pub = self.create_publisher(Image, "/image_raw", R2.sensor_qos(depth=1))
        self.create_service(Trigger, "~/save_image", lambda req, res: self._save(res, "snapshots"))
        self.create_service(Trigger, "~/save_free", lambda req, res: self._save(res, "dataset/free"))
        self.create_service(Trigger, "~/save_blocked", lambda req, res: self._save(res, "dataset/blocked"))
        self.timer = self.create_timer(1.0 / 30.0, self._tick)    # checks 30x per second
        self.t_last = 0.0
        self.sent = 0
        self.get_logger().info("camera_node up: %s, publishing /image_raw" % cam.backend)

    def _tick(self):
        fps = min(30.0, max(1.0, float(self.get_parameter("fps").value)))
        now = time.monotonic()
        if now - self.t_last < 1.0 / fps - 0.005:
            return
        self.t_last = now
        frame = self.cam.read()
        w = int(min(320, max(80, int(self.get_parameter("width").value))))
        if w != frame.shape[1]:
            frame = cv2.resize(frame, (w, int(round(w * frame.shape[0] / frame.shape[1]))),
                               interpolation=cv2.INTER_AREA)
        self.pub.publish(R2.image_to_msg(frame, self))
        self.sent += 1

    def _save(self, response, folder):
        d = os.path.join(HERE, folder)
        os.makedirs(d, exist_ok=True)
        label = os.path.basename(folder)
        path = os.path.join(d, "%s_%s.jpg" % (label, uuid.uuid4().hex[:10]))
        ok = cv2.imwrite(path, self.cam.read())
        R.give_to_user(os.path.join(HERE, folder.split("/")[0]))
        n = len([f for f in os.listdir(d) if f.endswith(".jpg")])
        response.success = bool(ok)
        response.message = "%s picture #%d saved in %s/" % (label, n, folder)
        self.get_logger().info(response.message)
        return response


if __name__ == "__main__":
    print("Start the camera with:  ./run.sh bringup.py   (it runs camera_node + motor_node together)")
