#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import math
import threading
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy
import torch
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, JointState
from std_msgs.msg import Int32MultiArray

from common.config import (
    apply_ros_domain,
    load_config,
    resolve_project_path,
    topic_config,
)
from common.qos import qos_from_config
from common.ros_data import LatestRosData


class ACTInferenceNode(Node):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__("zhongling_act_inference")
        self.config = config
        self.joint_names = list(config["robot"]["joint_names"])
        self.pwm_min = np.asarray(config["robot"]["pwm_min"], dtype=np.float32)
        self.pwm_max = np.asarray(config["robot"]["pwm_max"], dtype=np.float32)
        self.infer_cfg = config["inference"]
        self.image_key = str(config["lerobot_dataset"]["image_key"])
        self.task = str(config["collector"]["default_task"])

        self.data = LatestRosData(self.joint_names)
        self._command_lock = threading.Lock()
        self._policy_lock = threading.Lock()
        self._armed = False
        self._desired_target: np.ndarray | None = None
        self._last_sent: np.ndarray | None = None
        self._last_model_latency_ms: float | None = None
        self._last_heartbeat = 0.0
        self._closing = False

        self.device = self._resolve_device(str(self.infer_cfg["device"]))
        self.policy, self.preprocessor, self.postprocessor, self.expected_width, self.expected_height = (
            self._load_policy()
        )

        image_cfg = topic_config(config, "image")
        joints_cfg = topic_config(config, "joints")
        command_cfg = topic_config(config, "command")

        input_group = ReentrantCallbackGroup()
        model_group = MutuallyExclusiveCallbackGroup()
        publish_group = MutuallyExclusiveCallbackGroup()

        self.create_subscription(
            CompressedImage,
            str(image_cfg["topic"]),
            self.data.image_callback,
            qos_from_config(image_cfg),
            callback_group=input_group,
        )
        self.create_subscription(
            JointState,
            str(joints_cfg["topic"]),
            self.data.joint_callback,
            qos_from_config(joints_cfg),
            callback_group=input_group,
        )
        self.command_publisher = self.create_publisher(
            Int32MultiArray,
            str(command_cfg["topic"]),
            qos_from_config(command_cfg),
        )

        model_rate = float(self.infer_cfg["model_rate_hz"])
        publish_rate = float(self.infer_cfg["publish_rate_hz"])
        self.create_timer(1.0 / model_rate, self._model_step, callback_group=model_group)
        self.create_timer(1.0 / publish_rate, self._publish_step, callback_group=publish_group)
        self.create_timer(1.0, self._heartbeat, callback_group=input_group)

        self.get_logger().info(
            "ACT 推理节点已启动（默认未解锁）。\n"
            f"模型步频：{model_rate:.1f} Hz\n"
            f"命令发布：{publish_rate:.1f} Hz\n"
            f"输入图像：{self.expected_width}x{self.expected_height}\n"
            f"控制话题：{command_cfg['topic']}"
        )

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("配置要求 CUDA，但 torch.cuda.is_available() 为 False")
        return torch.device(requested)

    def _load_policy(self):
        if version("lerobot") != "0.4.3":
            raise RuntimeError(f"要求 lerobot==0.4.3，当前为 {version('lerobot')}")

        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        checkpoint = resolve_project_path(self.infer_cfg["checkpoint"])
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"模型目录不存在：{checkpoint}")

        policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
        policy_cfg.device = str(self.device)
        policy_cfg.use_amp = bool(self.infer_cfg["use_amp"])

        if policy_cfg.type != "act":
            raise RuntimeError(f"检查点不是 ACT：type={policy_cfg.type}")
        if self.image_key not in policy_cfg.image_features:
            raise RuntimeError(
                f"模型不包含图像特征 {self.image_key}，实际为 {list(policy_cfg.image_features)}"
            )

        policy_class = get_policy_class(policy_cfg.type)
        policy = policy_class.from_pretrained(checkpoint, config=policy_cfg)
        policy.reset()

        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=str(checkpoint),
            preprocessor_overrides={
                "device_processor": {"device": str(self.device)},
                "normalizer_processor": {"device": str(self.device)},
            },
        )

        image_shape = tuple(policy_cfg.image_features[self.image_key].shape)
        if len(image_shape) != 3:
            raise RuntimeError(f"模型图像特征维度错误：{image_shape}")
        channels, height, width = image_shape
        if channels != 3:
            raise RuntimeError(f"只支持 3 通道图像，当前为：{image_shape}")

        print("模型加载成功：", checkpoint)
        print("设备：", self.device)
        print("ACT chunk_size：", policy_cfg.chunk_size)
        print("ACT n_action_steps：", policy_cfg.n_action_steps)
        return policy, preprocessor, postprocessor, int(width), int(height)

    def wait_for_inputs(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s
        last_reason = ""
        max_age = float(self.infer_cfg["input_timeout_s"])
        while time.monotonic() < deadline:
            ready, reason = self.data.readiness(max_age)
            if ready:
                _, joints = self.data.snapshot()
                assert joints is not None
                print("输入已就绪，当前 PWM：", [int(round(v)) for v in joints.pwm.tolist()])
                return
            if reason != last_reason:
                print("等待输入：", reason)
                last_reason = reason
            time.sleep(0.2)
        raise TimeoutError(f"等待输入超时：{last_reason}")

    def arm(self) -> None:
        ready, reason = self.data.readiness(float(self.infer_cfg["input_timeout_s"]))
        if not ready:
            raise RuntimeError(f"不能启动控制：{reason}")
        _, joints = self.data.snapshot()
        assert joints is not None

        with self._policy_lock:
            self.policy.reset()
        with self._command_lock:
            self._desired_target = joints.pwm.copy()
            self._last_sent = joints.pwm.copy()
            self._armed = True
        self.get_logger().warning("控制已解锁，ACT 开始发布目标 PWM")

    def disarm(self, reason: str = "用户停止") -> None:
        with self._command_lock:
            was_armed = self._armed
            self._armed = False
            self._desired_target = None
            self._last_sent = None
        with self._policy_lock:
            self.policy.reset()
        if was_armed:
            self.get_logger().warning(f"控制已停止：{reason}。停止发布后由树莓派看门狗保持当前位置。")

    def is_armed(self) -> bool:
        with self._command_lock:
            return self._armed

    def status_text(self) -> str:
        image, joints = self.data.snapshot()
        now = time.monotonic()
        image_age = math.inf if image is None else now - image.received_monotonic
        joint_age = math.inf if joints is None else now - joints.received_monotonic
        with self._command_lock:
            target = None if self._desired_target is None else [int(round(v)) for v in self._desired_target]
            sent = None if self._last_sent is None else [int(round(v)) for v in self._last_sent]
            armed = self._armed
        current = None if joints is None else [int(round(v)) for v in joints.pwm]
        return (
            f"armed={armed}, image_age={image_age:.3f}s, joints_age={joint_age:.3f}s, "
            f"current={current}, target={target}, sent={sent}, "
            f"model_latency_ms={self._last_model_latency_ms}"
        )

    def _model_step(self) -> None:
        if not self.is_armed() or self._closing:
            return

        ready, reason = self.data.readiness(float(self.infer_cfg["input_timeout_s"]))
        if not ready:
            self.disarm(f"输入失效：{reason}")
            return

        image, joints = self.data.snapshot()
        if image is None or joints is None:
            return

        encoded = np.frombuffer(image.data, dtype=np.uint8)
        frame_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            self.disarm("JPEG 解码失败")
            return
        if frame_bgr.shape[1] != self.expected_width or frame_bgr.shape[0] != self.expected_height:
            frame_bgr = cv2.resize(
                frame_bgr,
                (self.expected_width, self.expected_height),
                interpolation=cv2.INTER_AREA,
            )
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        observation = {
            "observation.state": joints.pwm.astype(np.float32, copy=True),
            self.image_key: frame_rgb,
        }

        try:
            from lerobot.utils.control_utils import predict_action

            started = time.perf_counter()
            with self._policy_lock:
                action_tensor = predict_action(
                    observation=observation,
                    policy=self.policy,
                    device=self.device,
                    preprocessor=self.preprocessor,
                    postprocessor=self.postprocessor,
                    use_amp=bool(self.infer_cfg["use_amp"]),
                    task=self.task,
                    robot_type=str(self.config["lerobot_dataset"]["robot_type"]),
                )
            self._last_model_latency_ms = (time.perf_counter() - started) * 1000.0
            action = action_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)
        except Exception as exc:
            self.get_logger().error(f"ACT 推理失败：{exc}")
            self.disarm("模型推理异常")
            return

        if action.shape != self.pwm_min.shape or not np.all(np.isfinite(action)):
            self.disarm(f"模型输出非法：shape={action.shape}, action={action.tolist()}")
            return

        action = np.clip(action, self.pwm_min, self.pwm_max)
        with self._command_lock:
            if self._armed:
                self._desired_target = action

    def _publish_step(self) -> None:
        if self._closing:
            return
        with self._command_lock:
            if not self._armed or self._desired_target is None or self._last_sent is None:
                return
            target = self._desired_target.copy()
            previous = self._last_sent.copy()

        ready, reason = self.data.readiness(float(self.infer_cfg["input_timeout_s"]))
        if not ready:
            self.disarm(f"发布前输入失效：{reason}")
            return

        max_step = float(self.infer_cfg["max_step_pwm"])
        delta = np.clip(target - previous, -max_step, max_step)
        sent = np.clip(previous + delta, self.pwm_min, self.pwm_max)
        sent_int = np.rint(sent).astype(np.int32)

        message = Int32MultiArray()
        message.data = sent_int.tolist()
        self.command_publisher.publish(message)

        with self._command_lock:
            if self._armed:
                self._last_sent = sent_int.astype(np.float32)

    def _heartbeat(self) -> None:
        now = time.monotonic()
        period = float(self.infer_cfg["heartbeat_period_s"])
        if now - self._last_heartbeat < period:
            return
        self._last_heartbeat = now
        self.get_logger().info("[ALIVE] " + self.status_text())

    def close(self) -> None:
        self._closing = True
        self.disarm("程序退出")


def main() -> None:
    config = load_config()
    apply_ros_domain(config)
    rclpy.init()
    node = ACTInferenceNode(config)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        node.wait_for_inputs(timeout_s=30.0)
        print("\n安全控制命令：")
        print("  START  开始模型控制")
        print("  STOP   停止发布，树莓派看门狗保持当前位置")
        print("  STATUS 查看当前状态")
        print("  QUIT   退出程序")

        while True:
            try:
                command = input("ACT> ").strip().upper()
            except EOFError:
                command = "QUIT"

            if command == "START":
                try:
                    node.arm()
                except Exception as exc:
                    print("启动失败：", exc)
            elif command == "STOP":
                node.disarm()
            elif command == "STATUS":
                print(node.status_text())
            elif command == "QUIT":
                break
            elif command:
                print("未知命令，只支持 START / STOP / STATUS / QUIT")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C。")
    finally:
        node.close()
        executor.shutdown(timeout_sec=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
