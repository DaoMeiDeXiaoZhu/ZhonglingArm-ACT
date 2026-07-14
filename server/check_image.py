#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import html
import threading
import time
from http import server
from socketserver import ThreadingMixIn

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

from common.config import apply_ros_domain, load_config, topic_config
from common.qos import qos_from_config


class FrameStore:
    def __init__(self) -> None:
        self.condition = threading.Condition()
        self.data: bytes | None = None
        self.sequence = 0

    def update(self, data: bytes) -> None:
        with self.condition:
            self.data = data
            self.sequence += 1
            self.condition.notify_all()

    def wait_next(self, previous_sequence: int, timeout: float = 2.0) -> tuple[bytes | None, int]:
        with self.condition:
            self.condition.wait_for(lambda: self.sequence != previous_sequence, timeout=timeout)
            return self.data, self.sequence


class ImageSubscriber(Node):
    def __init__(self, config: dict, store: FrameStore) -> None:
        super().__init__("zhongling_image_http_viewer")
        self.store = store
        self.first_frame = True
        image_cfg = topic_config(config, "image")
        self.topic = str(image_cfg["topic"])
        self.create_subscription(
            CompressedImage,
            self.topic,
            self.callback,
            qos_from_config(image_cfg),
        )
        self.get_logger().info(f"等待图像话题：{self.topic}")

    def callback(self, message: CompressedImage) -> None:
        data = bytes(message.data)
        if not data:
            return
        self.store.update(data)
        if self.first_frame:
            self.first_frame = False
            self.get_logger().info(f"已收到第一帧，JPEG 大小 {len(data)} 字节")


class ThreadedHTTPServer(ThreadingMixIn, server.HTTPServer):
    daemon_threads = True


class ViewerHandler(server.BaseHTTPRequestHandler):
    store: FrameStore
    topic_name: str

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            topic = html.escape(self.topic_name)
            content = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>{topic}</title></head>
<body style="font-family:sans-serif;background:#111;color:#eee;text-align:center">
<h2>ROS 2 图像话题：{topic}</h2>
<img src="/stream.mjpg" style="max-width:95vw;max-height:85vh;border:1px solid #555">
</body></html>""".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        if self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()

            sequence = -1
            try:
                while True:
                    data, sequence = self.store.wait_next(sequence)
                    if data is None:
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(f"Content-Length: {len(data)}\r\n\r\n".encode("ascii"))
                    self.wfile.write(data)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                return

        self.send_error(404)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="在浏览器中查看 /image")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    apply_ros_domain(config)
    image_cfg = topic_config(config, "image")

    rclpy.init()
    store = FrameStore()
    node = ImageSubscriber(config, store)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()

    ViewerHandler.store = store
    ViewerHandler.topic_name = str(image_cfg["topic"])
    httpd = ThreadedHTTPServer((args.host, args.port), ViewerHandler)

    print(f"浏览器打开：http://{args.host}:{args.port}")
    print("按 Ctrl+C 退出。")
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        ros_thread.join(timeout=1.0)
        time.sleep(0.05)


if __name__ == "__main__":
    main()
