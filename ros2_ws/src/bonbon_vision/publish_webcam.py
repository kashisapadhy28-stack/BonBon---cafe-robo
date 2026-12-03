#!/usr/bin/env python3
"""
publish_webcam.py
=================
Publishes live webcam (or synthetic video) frames directly to ROS 2 topics:
  - /bonbon/vision/camera/color/image_raw
  - /bonbon/vision/camera/color/camera_info

Features:
  - Live OpenCV preview window (Press 'Q' to quit).
  - Clean shutdown handling.

Usage:
  python3 publish_webcam.py
  python3 publish_webcam.py --gui
  python3 publish_webcam.py --device 0 --fps 15
"""

import argparse
import sys
import time
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


class WebcamPublisherNode(Node):
    def __init__(self, device_id: int = 0, fps: float = 15.0, show_gui: bool = True):
        super().__init__("bonbon_webcam_publisher")
        self.bridge = CvBridge()
        self.show_gui = show_gui
        
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        
        self.pub_image = self.create_publisher(Image, "/bonbon/vision/camera/color/image_raw", qos)
        self.pub_info = self.create_publisher(CameraInfo, "/bonbon/vision/camera/color/camera_info", qos)
        
        self.cap = cv2.VideoCapture(device_id)
        if not self.cap.isOpened():
            self.get_logger().warn(f"Could not open /dev/video{device_id}. Generating synthetic test frames.")
            self.use_synthetic = True
        else:
            self.use_synthetic = False
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.get_logger().info(f"Webcam /dev/video{device_id} opened successfully.")
            
        period = 1.0 / max(1.0, fps)
        self.timer = self.create_timer(period, self._publish_frame)
        self.frame_count = 0
        self.get_logger().info(f"Publishing to /bonbon/vision/camera/color/image_raw @ {fps} Hz (GUI: {self.show_gui})")

    def _publish_frame(self):
        stamp = self.get_clock().now().to_msg()
        if self.use_synthetic:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.rectangle(frame, (50, 50), (590, 430), (40, 40, 40), -1)
            # Simulated person
            t = (self.frame_count % 100) / 100.0
            cx = int(200 + 240 * np.sin(t * 2 * np.pi))
            cv2.circle(frame, (cx, 160), 40, (180, 160, 240), -1)
            cv2.rectangle(frame, (cx - 45, 200), (cx + 45, 360), (220, 120, 60), -1)
            cv2.putText(frame, f"Synthetic Test Frame {self.frame_count}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                return

        self.frame_count += 1
        
        # Publish Image
        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img_msg.header.stamp = stamp
        img_msg.header.frame_id = "camera_color_optical_frame"
        self.pub_image.publish(img_msg)
        
        # Publish CameraInfo
        info_msg = CameraInfo()
        info_msg.header.stamp = stamp
        info_msg.header.frame_id = "camera_color_optical_frame"
        info_msg.height, info_msg.width = frame.shape[:2]
        info_msg.k = [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0]
        self.pub_info.publish(info_msg)

        # Show GUI window if enabled
        if self.show_gui:
            display = frame.copy()
            cv2.putText(display, f"ROS 2 Streaming: /bonbon/vision/camera/color/image_raw (Frame {self.frame_count})", 
                        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(display, "Press 'Q' to exit", (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            cv2.imshow("Webcam Live Stream -> ROS 2", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.get_logger().info("User pressed 'Q' — closing webcam stream.")
                raise KeyboardInterrupt()


def main():
    parser = argparse.ArgumentParser(description="Publish webcam frames to ROS 2 bonbon_vision")
    parser.add_argument("--device", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--fps", type=float, default=15.0, help="Publish rate in Hz (default: 15.0)")
    parser.add_argument("--headless", action="store_true", help="Disable GUI window preview")
    args = parser.parse_args()

    rclpy.init()
    node = WebcamPublisherNode(device_id=args.device, fps=args.fps, show_gui=not args.headless)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.cap and node.cap.isOpened():
            node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
