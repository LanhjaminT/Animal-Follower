# config.py - camera and motor settings for the animal-following robot.
# Change values HERE (not in robot_lib.py). Save the file, then re-run your program.
# Built on the ME/EE 5990 course robot starter code (Dr. Alireza Fath, University of Vermont).

# ---------------- camera ----------------
CAMERA = "auto"        # "auto" = find it for me, "csi" = ribbon camera, "usb" = USB webcam (Logitech)
FLIP = 0               # 0 = image as is, 2 = rotate 180 deg (use 2 if your image is upside-down)
USB_DEVICE = None      # None = find the webcam automatically, or a number (0 means /dev/video0)
FRAME_W, FRAME_H = 320, 240   # size (pixels) the camera driver delivers
LIVE_VIEW_PORT = 8080         # live camera in your laptop browser: http://192.168.50.1:8080

# ---------------- motors ----------------
DRIVE_SPEED = 60       # % power when /cmd_vel linear.x = 1.0 (our motors need about 40 or more)
TURN_SPEED = 60        # % power when /cmd_vel angular.z = 1.0
MIN_SPEED = 40         # below this the TT motors do not turn, so small non-zero commands are raised to it
LEFT_TRIM = 1.00       # robot curves to the RIGHT on a straight line? lower this a bit (e.g. 0.93)
RIGHT_TRIM = 1.00      # robot curves to the LEFT  on a straight line? lower this a bit (e.g. 0.93)
