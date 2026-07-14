#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
服务器本地双相机 ROS 2 节点。

相机直接通过 USB 接服务器，不经过树莓派或网络图像转发。
发布：
- /image_front
- /image_wrist
- 可选兼容话题 /image（由 camera_config.yaml 的 primary 决定）
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import rclpy
import yaml
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage

SCRIPT_VERSION = "local-dual-camera-node-v1.0.0"
CONFIG_FILENAME = "camera_config.yaml"


def load_config() -> tuple[dict, Path]:
    path = Path(__file__).resolve().parent / CONFIG_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"没有找到配置：{path}")
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("camera_config.yaml 顶层必须是字典")
    return config, path


def make_qos(value: dict) -> QoSProfile:
    reliability = (
        ReliabilityPolicy.RELIABLE
        if str(value.get("reliability", "best_effort")).lower() == "reliable"
        else ReliabilityPolicy.BEST_EFFORT
    )
    durability = (
        DurabilityPolicy.TRANSIENT_LOCAL
        if str(value.get("durability", "volatile")).lower() == "transient_local"
        else DurabilityPolicy.VOLATILE
    )
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=int(value.get("depth", 2)),
        reliability=reliability,
        durability=durability,
    )


@dataclass
class FrameSnapshot:
    frame: object | None = None
    timestamp: float = 0.0
    sequence: int = 0
    error: str = "尚未启动"
    reconnects: int = 0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    format_name: str = "-"


class CameraWorker:
    def __init__(
        self,
        name: str,
        device: str,
        width: int,
        height: int,
        fps: float,
        reconnect_delay_s: float,
    ) -> None:
        self.name = name
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self.reconnect_delay_s = reconnect_delay_s
        self.lock = threading.Lock()
        self.snapshot = FrameSnapshot()
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self.thread = threading.Thread(
            target=self._loop,
            name=f"camera_{self.name}",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)

    def latest(self) -> tuple[object | None, float, int]:
        with self.lock:
            frame = None if self.snapshot.frame is None else self.snapshot.frame.copy()
            return frame, self.snapshot.timestamp, self.snapshot.sequence

    def status(self) -> FrameSnapshot:
        with self.lock:
            return FrameSnapshot(**self.snapshot.__dict__)

    def _open(self) -> tuple[cv2.VideoCapture | None, str]:
        modes = [
            ("MJPG", "MJPG"),
            ("YUYV", "YUYV"),
            ("DEFAULT", None),
        ]
        for mode_name, fourcc in modes:
            capture = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not capture.isOpened():
                capture.release()
                capture = cv2.VideoCapture(self.device)
            if not capture.isOpened():
                capture.release()
                continue
            if fourcc is not None:
                capture.set(
                    cv2.CAP_PROP_FOURCC,
                    cv2.VideoWriter_fourcc(*fourcc),
                )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_FPS, self.fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            time.sleep(0.25)

            # 有些手机 UVC 第一帧较慢，最多尝试约 2 秒。
            for _ in range(40):
                ok, frame = capture.read()
                if ok and frame is not None:
                    with self.lock:
                        self.snapshot.frame = frame
                        self.snapshot.timestamp = time.monotonic()
                        self.snapshot.sequence += 1
                        self.snapshot.error = ""
                        self.snapshot.width = int(frame.shape[1])
                        self.snapshot.height = int(frame.shape[0])
                        self.snapshot.fps = float(capture.get(cv2.CAP_PROP_FPS))
                        self.snapshot.format_name = mode_name
                    return capture, mode_name
                time.sleep(0.05)
            capture.release()
        return None, "-"

    def _loop(self) -> None:
        capture: Optional[cv2.VideoCapture] = None
        consecutive_failures = 0

        while not self.stop_event.is_set():
            if capture is None:
                capture, _ = self._open()
                if capture is None:
                    with self.lock:
                        self.snapshot.error = f"无法读取 {self.device}，等待重连"
                        self.snapshot.reconnects += 1
                    self.stop_event.wait(self.reconnect_delay_s)
                    continue
                consecutive_failures = 0

            ok, frame = capture.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 20:
                    capture.release()
                    capture = None
                    with self.lock:
                        self.snapshot.error = "连续读取失败，正在自动重连"
                        self.snapshot.reconnects += 1
                    self.stop_event.wait(self.reconnect_delay_s)
                else:
                    time.sleep(0.02)
                continue

            consecutive_failures = 0
            with self.lock:
                self.snapshot.frame = frame
                self.snapshot.timestamp = time.monotonic()
                self.snapshot.sequence += 1
                self.snapshot.error = ""
                self.snapshot.width = int(frame.shape[1])
                self.snapshot.height = int(frame.shape[0])

        if capture is not None:
            capture.release()


class LocalDualCameraNode(Node):
    def __init__(self, config: dict, config_path: Path) -> None:
        super().__init__("local_dual_camera_node")
        capture_cfg = config["capture"]
        compatibility = config.get("compatibility", {})
        qos = make_qos(config.get("qos", {}))

        self.jpeg_quality = int(capture_cfg.get("jpeg_quality", 85))
        self.heartbeat_period_s = float(
            config.get("runtime", {}).get("heartbeat_period_s", 5.0)
        )
        self.publish_legacy = bool(
            compatibility.get("publish_legacy_image", True)
        )
        self.primary = str(compatibility.get("primary", "wrist")).lower()
        if self.primary not in {"front", "wrist"}:
            raise ValueError("compatibility.primary 只能为 front 或 wrist")

        self.workers: dict[str, CameraWorker] = {}
        self.publishers = {}
        self.last_published_sequence: dict[str, int] = {}
        self.last_publish_time: dict[str, float] = {}

        for name in ("front", "wrist"):
            camera_cfg = config[name]
            if not bool(camera_cfg.get("enabled", True)):
                continue
            worker = CameraWorker(
                name=name,
                device=str(camera_cfg["device"]),
                width=int(capture_cfg["width"]),
                height=int(capture_cfg["height"]),
                fps=float(capture_cfg["fps"]),
                reconnect_delay_s=float(
                    capture_cfg.get("reconnect_delay_s", 1.0)
                ),
            )
            self.workers[name] = worker
            self.publishers[name] = self.create_publisher(
                CompressedImage,
                str(camera_cfg["topic"]),
                qos,
            )
            self.last_published_sequence[name] = -1
            self.last_publish_time[name] = 0.0
            worker.start()

        if not self.workers:
            raise RuntimeError("front 与 wrist 至少启用一路相机")
        if self.publish_legacy and self.primary not in self.workers:
            raise RuntimeError(
                f"兼容主相机 {self.primary} 未启用，请修改 camera_config.yaml"
            )

        self.legacy_publisher = None
        self.legacy_topic = str(compatibility.get("legacy_topic", "/image"))
        if self.publish_legacy:
            self.legacy_publisher = self.create_publisher(
                CompressedImage,
                self.legacy_topic,
                qos,
            )

        publish_rate = float(capture_cfg["fps"])
        self.create_timer(1.0 / publish_rate, self._publish_latest)
        self.create_timer(self.heartbeat_period_s, self._heartbeat)

        lines = [
            "",
            "============ 服务器本地相机节点启动成功 ============",
            f"版本：{SCRIPT_VERSION}",
            f"配置：{config_path}",
        ]
        for name, worker in self.workers.items():
            lines.append(
                f"{name}: {worker.device} -> {config[name]['topic']}"
            )
        if self.publish_legacy:
            lines.append(f"兼容：{self.primary} -> {self.legacy_topic}")
        lines.append("相机数据仅在服务器本机读取，不经过树莓派")
        lines.append("====================================================")
        self.get_logger().info("\n".join(lines))

    def _message(self, name: str, frame: object) -> CompressedImage | None:
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not ok:
            return None
        message = CompressedImage()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = f"{name}_camera"
        message.format = "jpeg"
        message.data = encoded.tobytes()
        return message

    def _publish_latest(self) -> None:
        for name, worker in self.workers.items():
            frame, _, sequence = worker.latest()
            if frame is None or sequence == self.last_published_sequence[name]:
                continue
            message = self._message(name, frame)
            if message is None:
                continue
            self.publishers[name].publish(message)
            if (
                self.legacy_publisher is not None
                and name == self.primary
            ):
                self.legacy_publisher.publish(message)
            self.last_published_sequence[name] = sequence
            self.last_publish_time[name] = time.monotonic()

    def _heartbeat(self) -> None:
        now = time.monotonic()
        pieces = []
        for name, worker in self.workers.items():
            status = worker.status()
            age = (
                float("inf")
                if status.timestamp <= 0
                else now - status.timestamp
            )
            pieces.append(
                f"{name}={'正常' if age < 1.0 else '异常'} "
                f"age={age:.3f}s device={worker.device} "
                f"mode={status.format_name} "
                f"size={status.width}x{status.height} "
                f"reconnects={status.reconnects} "
                f"error={status.error or '-'}"
            )
        self.get_logger().info("[ALIVE] " + " | ".join(pieces))

    def close(self) -> None:
        for worker in self.workers.values():
            worker.stop()


def main() -> None:
    config, config_path = load_config()
    rclpy.init()
    node: Optional[LocalDualCameraNode] = None
    executor: Optional[MultiThreadedExecutor] = None
    try:
        node = LocalDualCameraNode(config, config_path)
        executor = MultiThreadedExecutor(
            num_threads=max(
                2,
                int(config.get("runtime", {}).get("executor_threads", 4)),
            )
        )
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        print(f"[FATAL] 本地双相机运行.py 失败：{exc}", file=sys.stderr)
        raise
    finally:
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=1.0)
            except Exception:
                pass
        if node is not None:
            node.close()
            try:
                node.destroy_node()
            except Exception:
                pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
