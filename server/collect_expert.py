#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import select
import shutil
import sys
import termios
import threading
import time
import tty
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, JointState

from common.config import (
    apply_ros_domain,
    load_config,
    resolve_project_path,
    topic_config,
)
from common.qos import qos_from_config
from common.ros_data import LatestRosData


SCRIPT_VERSION = "collect-expert-hotkeys-v2.0.0"


class ExpertCollector(Node):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__("zhongling_expert_collector")
        self.config = config
        self.joint_names = list(config["robot"]["joint_names"])
        self.collect_cfg = config["collector"]
        self.raw_dir = resolve_project_path(self.collect_cfg["raw_dir"])
        self.raw_dir.mkdir(parents=True, exist_ok=True)

        self.data = LatestRosData(self.joint_names)
        image_cfg = topic_config(config, "image")
        joints_cfg = topic_config(config, "joints")

        self.create_subscription(
            CompressedImage,
            str(image_cfg["topic"]),
            self.data.image_callback,
            qos_from_config(image_cfg),
        )
        self.create_subscription(
            JointState,
            str(joints_cfg["topic"]),
            self.data.joint_callback,
            qos_from_config(joints_cfg),
        )

        self._record_lock = threading.Lock()
        self._sample_lock = threading.Lock()
        self._recording = False
        self._episode_dir: Path | None = None
        self._frames_file: TextIO | None = None
        self._task = ""
        self._episode_started_monotonic = 0.0
        self._frame_count = 0
        self._skipped_count = 0
        self._last_image_sequence = -1
        self._last_heartbeat = 0.0
        self._max_duration_warned = False

        rate = float(self.collect_cfg["sample_rate_hz"])
        self.create_timer(1.0 / rate, self._sample_once)

        self.get_logger().info(
            f"采集节点已启动：版本={SCRIPT_VERSION}，图像={image_cfg['topic']}，关节={joints_cfg['topic']}，采样={rate:.1f} Hz"
        )

    def wait_for_inputs(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        max_age = float(self.collect_cfg["max_message_age_s"])
        last_reason = ""
        while time.monotonic() < deadline:
            ready, reason = self.data.readiness(max_age)
            if ready:
                image, joints = self.data.snapshot()
                assert image is not None and joints is not None
                print("输入话题已就绪。")
                print("当前 PWM：", [int(round(value)) for value in joints.pwm.tolist()])
                return
            if reason != last_reason:
                print("等待输入：", reason)
                last_reason = reason
            time.sleep(0.2)
        raise TimeoutError(f"等待 ROS 输入超时：{last_reason}")

    def begin_episode(self, task: str) -> None:
        with self._record_lock:
            if self._recording:
                raise RuntimeError("已经处于录制状态")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            episode_dir = self.raw_dir / f".recording_{timestamp}"
            images_dir = episode_dir / "images"
            images_dir.mkdir(parents=True, exist_ok=False)

            self._episode_dir = episode_dir
            self._frames_file = (episode_dir / "frames.jsonl").open("w", encoding="utf-8", buffering=1)
            self._task = task
            self._episode_started_monotonic = time.monotonic()
            self._frame_count = 0
            self._skipped_count = 0
            self._last_image_sequence = -1
            self._last_heartbeat = 0.0
            self._max_duration_warned = False
            self._recording = True

    def stop_episode(self) -> dict[str, Any]:
        # 等待可能正在执行的磁盘写入完成，再关闭 JSONL 文件。
        with self._sample_lock:
            with self._record_lock:
                self._recording = False
                if self._frames_file is not None:
                    self._frames_file.flush()
                    self._frames_file.close()
                    self._frames_file = None

                duration = max(0.0, time.monotonic() - self._episode_started_monotonic)
                result = {
                    "episode_dir": self._episode_dir,
                    "task": self._task,
                    "frame_count": self._frame_count,
                    "skipped_count": self._skipped_count,
                    "duration_s": duration,
                }
                return result

    def save_episode(self, result: dict[str, Any]) -> Path:
        episode_dir = result["episode_dir"]
        if not isinstance(episode_dir, Path) or not episode_dir.is_dir():
            raise RuntimeError("临时回合目录不存在")

        index = self._next_episode_index()
        target = self.raw_dir / f"episode_{index:06d}"
        metadata = {
            "format_version": 1,
            "episode_index": index,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "task": result["task"],
            "success": True,
            "sample_rate_hz": float(self.collect_cfg["sample_rate_hz"]),
            "action_lead_frames": int(self.collect_cfg["action_lead_frames"]),
            "frame_count": int(result["frame_count"]),
            "skipped_count": int(result["skipped_count"]),
            "duration_s": float(result["duration_s"]),
            "joint_names": self.joint_names,
            "image_topic": str(self.config["ros"]["image"]["topic"]),
            "joints_topic": str(self.config["ros"]["joints"]["topic"]),
        }
        with (episode_dir / "metadata.json").open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2)

        episode_dir.rename(target)
        self._episode_dir = None
        return target

    def discard_episode(self, result: dict[str, Any]) -> None:
        episode_dir = result["episode_dir"]
        if isinstance(episode_dir, Path) and episode_dir.exists():
            shutil.rmtree(episode_dir)
        self._episode_dir = None

    def abort_active_episode(self) -> None:
        with self._sample_lock:
            with self._record_lock:
                self._recording = False
                if self._frames_file is not None:
                    self._frames_file.close()
                    self._frames_file = None
                if self._episode_dir is not None and self._episode_dir.exists():
                    shutil.rmtree(self._episode_dir, ignore_errors=True)
                self._episode_dir = None

    def _next_episode_index(self) -> int:
        indices = []
        for path in self.raw_dir.glob("episode_*"):
            try:
                indices.append(int(path.name.split("_")[-1]))
            except ValueError:
                continue
        return max(indices, default=-1) + 1

    def _sample_once(self) -> None:
        # 与 stop_episode/abort_active_episode 互斥，避免关闭文件时仍在写入。
        with self._sample_lock:
            self._sample_once_locked()

    def _sample_once_locked(self) -> None:
        with self._record_lock:
            if not self._recording:
                return
            episode_dir = self._episode_dir
            frames_file = self._frames_file
            started = self._episode_started_monotonic

        if episode_dir is None or frames_file is None:
            return

        now = time.monotonic()
        max_duration = float(self.collect_cfg["max_episode_seconds"])
        if now - started >= max_duration:
            if not self._max_duration_warned:
                self._max_duration_warned = True
                self.get_logger().warning(
                    f"已经达到单回合最长时间 {max_duration:.1f}s，请按 Enter 保存或按 Esc 丢弃"
                )
            return

        image, joints = self.data.snapshot()
        if image is None or joints is None:
            self._skipped_count += 1
            return

        max_age = float(self.collect_cfg["max_message_age_s"])
        max_sync = float(self.collect_cfg["max_sync_delta_s"])
        image_age = now - image.received_monotonic
        joint_age = now - joints.received_monotonic
        sync_delta = abs(image.received_monotonic - joints.received_monotonic)

        if image_age > max_age or joint_age > max_age or sync_delta > max_sync:
            self._skipped_count += 1
            return
        if image.sequence == self._last_image_sequence:
            self._skipped_count += 1
            return

        frame_index = self._frame_count
        image_relative = Path("images") / f"frame_{frame_index:06d}.jpg"
        image_path = episode_dir / image_relative

        try:
            image_path.write_bytes(image.data)
            entry = {
                "frame_index": frame_index,
                "timestamp_s": now - started,
                "image": image_relative.as_posix(),
                "image_format": image.format,
                "image_stamp_ns": image.stamp_ns,
                "joints_stamp_ns": joints.stamp_ns,
                "sync_delta_s": sync_delta,
                "state_pwm": [float(value) for value in joints.pwm.tolist()],
            }
            frames_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._frame_count += 1
            self._last_image_sequence = image.sequence
        except Exception as exc:
            self._skipped_count += 1
            self.get_logger().error(f"保存采集帧失败：{exc}")
            return

        heartbeat = float(self.collect_cfg["heartbeat_period_s"])
        if now - self._last_heartbeat >= heartbeat:
            self._last_heartbeat = now
            self.get_logger().info(
                f"[RECORDING] frames={self._frame_count}, skipped={self._skipped_count}, "
                f"PWM={[int(round(v)) for v in joints.pwm.tolist()]}"
            )


def read_key(timeout_s: float = 0.1) -> str | None:
    """读取一个按键，不需要用户再按回车。"""
    readable, _, _ = select.select([sys.stdin], [], [], timeout_s)
    if not readable:
        return None
    return sys.stdin.read(1)


def countdown_with_cancel(seconds: int) -> bool:
    """
    倒计时期间按 Esc 可取消本次开始。

    返回：
        True  -> 倒计时完成，可以开始录制；
        False -> 用户按 Esc 取消。
    """
    for remaining in range(seconds, 0, -1):
        print(f"\r{remaining} ... 按 Esc 取消", end="", flush=True)
        deadline = time.monotonic() + 1.0

        while time.monotonic() < deadline:
            key = read_key(timeout_s=0.05)
            if key == "\x1b":
                print("\r已取消本次录制。          ")
                return False

    print("\r开始录制。                 ")
    return True


def print_controls(recording: bool) -> None:
    if recording:
        print("\n[正在录制] Enter=停止并保存 | Esc=停止并丢弃", flush=True)
    else:
        print("\n[等待开始] Space=开始新回合 | q=退出", flush=True)


def main() -> None:
    config = load_config()
    apply_ros_domain(config)

    if not sys.stdin.isatty():
        raise RuntimeError("当前终端不是交互式 TTY，无法读取 Space/Enter/Esc 按键")

    rclpy.init()
    node = ExpertCollector(config)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    stdin_fd = sys.stdin.fileno()
    old_terminal_settings = termios.tcgetattr(stdin_fd)
    active_result: dict[str, Any] | None = None

    try:
        node.wait_for_inputs(timeout_s=30.0)
        default_task = str(config["collector"]["default_task"])
        min_frames = int(config["collector"]["min_episode_frames"])
        countdown_s = int(config["collector"]["countdown_s"])

        print("\n专家经验采集快捷键：")
        print("  Space：开始当前回合")
        print("  Enter：结束并保存当前回合")
        print("  Esc  ：结束并丢弃当前回合")
        print("  q    ：未录制时退出程序")
        print(f"任务描述固定读取 config.yaml：{default_task}")
        print(f"有效回合至少需要 {min_frames} 帧")
        print("当前没有专家动作话题，构建数据集时使用未来关节位置生成动作。")

        # cbreak 模式可逐键读取，同时仍保留 Ctrl+C。
        tty.setcbreak(stdin_fd)
        recording = False
        print_controls(recording=False)

        while rclpy.ok():
            key = read_key(timeout_s=0.1)
            if key is None:
                continue

            if not recording:
                if key == " ":
                    if not countdown_with_cancel(countdown_s):
                        print_controls(recording=False)
                        continue

                    node.begin_episode(default_task)
                    recording = True
                    print_controls(recording=True)
                    continue

                if key.lower() == "q":
                    print("\n退出专家经验采集。")
                    break

                # 空闲状态下忽略 Enter、Esc 和其他键。
                continue

            # 以下分支仅在录制状态生效。
            if key in ("\r", "\n"):
                active_result = node.stop_episode()
                recording = False

                print(
                    "\n回合结束："
                    f"frames={active_result['frame_count']}，"
                    f"skipped={active_result['skipped_count']}，"
                    f"duration={active_result['duration_s']:.2f}s"
                )

                if int(active_result["frame_count"]) < min_frames:
                    node.discard_episode(active_result)
                    print(
                        f"有效帧少于 {min_frames}，"
                        "本回合未保存并已自动丢弃。"
                    )
                else:
                    saved = node.save_episode(active_result)
                    print(f"已保存专家经验：{saved}")

                active_result = None
                print_controls(recording=False)
                continue

            if key == "\x1b":
                active_result = node.stop_episode()
                recording = False
                node.discard_episode(active_result)
                print(
                    "\n已丢弃当前回合："
                    f"frames={active_result['frame_count']}，"
                    f"duration={active_result['duration_s']:.2f}s"
                )
                active_result = None
                print_controls(recording=False)
                continue

            # 录制中忽略 Space、q 及其他按键，防止误操作。

    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，退出采集。当前未完成回合将被丢弃。")
    finally:
        # 先恢复终端，避免程序结束后终端仍处于逐键模式。
        termios.tcsetattr(
            stdin_fd,
            termios.TCSADRAIN,
            old_terminal_settings,
        )

        node.abort_active_episode()
        executor.shutdown(timeout_sec=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()