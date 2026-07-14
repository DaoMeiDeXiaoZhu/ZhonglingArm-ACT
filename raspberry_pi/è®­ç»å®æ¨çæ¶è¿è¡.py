#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
训练完推理时运行.py

树莓派推理执行模式：
- 发布 /get_joints_pwm；
- 订阅 /set_joints_pwm；
- 相机不在树莓派读取，front/wrist 均由服务器 USB 直接采集；
- 唯一串口线程按固定周期执行“最多一批写入 -> 等待 -> 完整回读”；
- 不追赶积压周期，避免读写把单总线压满；
- 包含命令超时、反馈超时、PWM范围、单步变化和死区保护。
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32MultiArray

from zhongling_core import (
    JOINT_NAMES,
    ServoReadTimeout,
    ZhonglingBus,
    load_config,
    make_qos,
    validate_pwm_list,
)

SCRIPT_VERSION = "arm-inference-node-v4.0.0-serial-only"


class InferenceNode(Node):
    def __init__(self, config: dict, config_path: Path) -> None:
        super().__init__("arm_inference_node")
        serial_cfg = config["serial"]
        topics_cfg = config["topics"]
        control_cfg = config["control"]
        runtime_cfg = config.get("runtime", {})

        self.servo_ids = tuple(int(v) for v in serial_cfg["servo_ids"])
        if self.servo_ids != (0, 1, 2, 3, 4, 5):
            raise ValueError("servo_ids 必须为 [0,1,2,3,4,5]")

        self.min_pwm = validate_pwm_list(control_cfg["min_pwm"], "control.min_pwm")
        self.max_pwm = validate_pwm_list(control_cfg["max_pwm"], "control.max_pwm")
        for index, (minimum, maximum) in enumerate(
            zip(self.min_pwm, self.max_pwm, strict=True)
        ):
            if minimum >= maximum:
                raise ValueError(f"第 {index} 个关节的 PWM 下限必须小于上限")

        self.move_time_ms = int(control_cfg["move_time_ms"])
        self.max_step_pwm = int(control_cfg["max_step_pwm"])
        self.command_deadband_pwm = max(
            0,
            int(control_cfg.get("command_deadband_pwm", 2)),
        )
        self.command_timeout_s = float(control_cfg["command_timeout_s"])
        self.feedback_timeout_s = float(
            control_cfg.get("feedback_timeout_s", 0.60)
        )
        self.release_on_exit = bool(control_cfg.get("release_on_exit", False))

        self.cycle_rate_hz = float(serial_cfg.get("cycle_rate_hz", 5.0))
        self.min_idle_s = max(0.0, float(serial_cfg.get("min_idle_s", 0.020)))
        self.failure_backoff_s = max(
            0.0,
            float(serial_cfg.get("read_failure_backoff_s", 0.050)),
        )
        self.heartbeat_period_s = float(
            runtime_cfg.get("heartbeat_period_s", 10.0)
        )
        if self.max_step_pwm <= 0:
            raise ValueError("control.max_step_pwm 必须大于 0")
        if self.cycle_rate_hz <= 0:
            raise ValueError("serial.cycle_rate_hz 必须大于 0")

        self.joints_topic = str(topics_cfg["joints"]["name"])
        self.command_topic = str(topics_cfg["command"]["name"])

        self.bus = ZhonglingBus(serial_cfg)
        startup_pwm, startup_read_ms = self.bus.read_all_pwm_batch(self.servo_ids)

        self.feedback_lock = threading.Lock()
        self.latest_pwm = startup_pwm.copy()
        self.last_feedback_time = time.monotonic()
        self.last_publish_time = 0.0

        self.command_lock = threading.Lock()
        self.latest_target: Optional[list[int]] = None
        self.last_command_time: Optional[float] = None

        self.state_lock = threading.Lock()
        self.last_sent = startup_pwm.copy()
        self.command_timed_out = False
        self.feedback_timed_out = False
        self.rx_cmd = 0
        self.tx_cycles = 0
        self.servo_writes = 0
        self.read_ok = 1
        self.read_fail = 0
        self.consecutive_fail = 0
        self.servo_timeout = [0] * 6
        self.last_read_ms = startup_read_ms
        self.max_read_ms = startup_read_ms
        self.last_write_ms = 0.0
        self.max_write_ms = 0.0
        self.last_cycle_ms = startup_read_ms
        self.max_cycle_ms = startup_read_ms
        self.overrun = 0
        self.cycles = 0

        self.stop_event = threading.Event()
        self.worker: Optional[threading.Thread] = None
        self.closed = False

        self.joints_publisher = self.create_publisher(
            JointState,
            self.joints_topic,
            make_qos(topics_cfg["joints"]),
        )
        command_group = MutuallyExclusiveCallbackGroup()
        self.command_subscription = self.create_subscription(
            Int32MultiArray,
            self.command_topic,
            self._command_callback,
            make_qos(topics_cfg["command"]),
            callback_group=command_group,
        )

        # 恢复力矩后再启动唯一串口工作线程。
        self.bus.restore_all(self.servo_ids)
        self._publish(startup_pwm)
        self.worker = threading.Thread(
            target=self._serial_loop,
            name="zhongling_inference_serial_worker",
            daemon=True,
        )
        self.worker.start()
        self.create_timer(self.heartbeat_period_s, self._heartbeat)

        self.get_logger().info(
            "\n"
            "============ 树莓派推理节点启动成功 ============\n"
            f"版本：{SCRIPT_VERSION}\n"
            f"配置：{config_path}\n"
            f"串口：{serial_cfg['port']} @ {serial_cfg['baudrate']}\n"
            f"串口独占：{'是' if self.bus.exclusive_enabled else '否'}\n"
            f"启动 PWM：{startup_pwm}\n"
            f"启动回读耗时：{startup_read_ms:.2f} ms\n"
            f"发布：{self.joints_topic} @ 实际约 {self.cycle_rate_hz:.1f} Hz\n"
            f"订阅：{self.command_topic}\n"
            "相机：不在树莓派读取，由服务器 USB 直接采集\n"
            f"物理串口周期：{self.cycle_rate_hz:.1f} Hz\n"
            f"写后等待：{self.bus.write_to_read_gap_s * 1000:.1f} ms\n"
            f"周期结束最小空闲：{self.min_idle_s * 1000:.1f} ms\n"
            f"命令超时：{self.command_timeout_s:.3f} s\n"
            f"反馈超时：{self.feedback_timeout_s:.3f} s\n"
            f"单步上限：{self.max_step_pwm} PWM\n"
            f"控制死区：{self.command_deadband_pwm} PWM\n"
            f"回读重试：{self.bus.read_retries} 次\n"
            "串口模式：唯一线程、固定周期分时读写、不追赶积压\n"
            "全部舵机已在当前位置恢复力矩\n"
            "================================================"
        )

    def _publish(self, values: Sequence[int]) -> None:
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "arm_base"
        message.name = list(JOINT_NAMES)
        message.position = [float(v) for v in values]
        self.joints_publisher.publish(message)
        self.last_publish_time = time.monotonic()

    def _command_callback(self, message: Int32MultiArray) -> None:
        if len(message.data) != 6:
            self.get_logger().warning(
                f"忽略非法控制指令：需要 6 个 PWM，实际为 {len(message.data)}"
            )
            return

        target: list[int] = []
        for index, raw_value in enumerate(message.data):
            value = max(
                self.min_pwm[index],
                min(self.max_pwm[index], int(raw_value)),
            )
            target.append(value)

        with self.command_lock:
            self.latest_target = target
            self.last_command_time = time.monotonic()
        with self.state_lock:
            self.rx_cmd += 1

    def _command_snapshot(self) -> tuple[Optional[list[int]], Optional[float]]:
        with self.command_lock:
            target = None if self.latest_target is None else self.latest_target.copy()
            command_time = self.last_command_time
        return target, command_time

    def _feedback_snapshot(self) -> tuple[list[int], float]:
        with self.feedback_lock:
            return self.latest_pwm.copy(), self.last_feedback_time

    def _build_write_pairs(
        self,
        target: Sequence[int],
        feedback: Sequence[int],
    ) -> list[tuple[int, int]]:
        with self.state_lock:
            last_sent = self.last_sent.copy()

        pairs: list[tuple[int, int]] = []
        for index, (actual, desired) in enumerate(
            zip(feedback, target, strict=True)
        ):
            difference = int(desired) - int(actual)
            if abs(difference) <= self.command_deadband_pwm:
                next_value = int(last_sent[index])
            elif difference > self.max_step_pwm:
                next_value = int(actual) + self.max_step_pwm
            elif difference < -self.max_step_pwm:
                next_value = int(actual) - self.max_step_pwm
            else:
                next_value = int(desired)

            next_value = max(
                self.min_pwm[index],
                min(self.max_pwm[index], next_value),
            )
            if next_value != int(last_sent[index]):
                pairs.append((self.servo_ids[index], next_value))
        return pairs

    def _stop_once(self, kind: str, message: str) -> None:
        with self.state_lock:
            already = (
                self.command_timed_out
                if kind == "command"
                else self.feedback_timed_out
            )
        if already:
            return

        self.bus.stop_all(self.servo_ids)
        with self.state_lock:
            if kind == "command":
                self.command_timed_out = True
            else:
                self.feedback_timed_out = True
        self.get_logger().warning(message)

    def _serial_loop(self) -> None:
        period = 1.0 / self.cycle_rate_hz
        next_cycle = time.monotonic()

        while not self.stop_event.is_set():
            now = time.monotonic()
            if now < next_cycle:
                self.stop_event.wait(max(0.001, next_cycle - now))
                continue

            started = time.monotonic()
            target, command_time = self._command_snapshot()
            feedback, feedback_time = self._feedback_snapshot()
            now = time.monotonic()
            command_age = None if command_time is None else now - command_time
            feedback_age = now - feedback_time

            write_pairs: list[tuple[int, int]] = []
            if (
                target is not None
                and command_age is not None
                and command_age <= self.command_timeout_s
                and feedback_age <= self.feedback_timeout_s
            ):
                with self.state_lock:
                    recovered = self.command_timed_out or self.feedback_timed_out
                    self.command_timed_out = False
                    self.feedback_timed_out = False
                if recovered:
                    self.get_logger().info("命令与反馈均恢复，继续执行最新目标")
                write_pairs = self._build_write_pairs(target, feedback)
            elif (
                target is not None
                and command_age is not None
                and command_age > self.command_timeout_s
            ):
                try:
                    self._stop_once(
                        "command",
                        f"{self.command_topic} 已超时 {command_age:.3f} s，"
                        "舵机停止并保持当前位置",
                    )
                except Exception as exc:
                    self.get_logger().error(f"命令超时停止失败：{exc}")
            elif target is not None and feedback_age > self.feedback_timeout_s:
                try:
                    self._stop_once(
                        "feedback",
                        f"本地关节反馈已过期 {feedback_age:.3f} s，"
                        "舵机停止并保持当前位置",
                    )
                except Exception as exc:
                    self.get_logger().error(f"反馈超时停止失败：{exc}")

            wrote_any = False
            if write_pairs:
                try:
                    write_ms = self.bus.write_pwm_pairs(
                        write_pairs,
                        self.move_time_ms,
                    )
                    wrote_any = True
                    with self.state_lock:
                        for servo_id, pwm in write_pairs:
                            self.last_sent[int(servo_id)] = int(pwm)
                        self.tx_cycles += 1
                        self.servo_writes += len(write_pairs)
                        self.last_write_ms = write_ms
                        self.max_write_ms = max(self.max_write_ms, write_ms)
                except Exception as exc:
                    self.get_logger().error(f"发送舵机命令失败：{exc}")

            if wrote_any and self.bus.write_to_read_gap_s > 0:
                self.stop_event.wait(self.bus.write_to_read_gap_s)

            read_failed = False
            try:
                values, read_ms = self.bus.read_all_pwm_batch(self.servo_ids)
                finished = time.monotonic()
                with self.feedback_lock:
                    self.latest_pwm = values.copy()
                    self.last_feedback_time = finished
                with self.state_lock:
                    self.read_ok += 1
                    self.consecutive_fail = 0
                    self.last_read_ms = read_ms
                    self.max_read_ms = max(self.max_read_ms, read_ms)
                self._publish(values)
            except ServoReadTimeout as exc:
                read_failed = True
                with self.state_lock:
                    self.read_fail += 1
                    self.consecutive_fail += 1
                    if 0 <= exc.servo_id < 6:
                        self.servo_timeout[exc.servo_id] += 1
                    total = self.read_fail
                    consecutive = self.consecutive_fail
                    count = (
                        self.servo_timeout[exc.servo_id]
                        if 0 <= exc.servo_id < 6
                        else -1
                    )
                self.get_logger().error(
                    f"读取关节 PWM 失败：{exc} | 总失败={total} | "
                    f"连续失败={consecutive} | 该舵机失败={count}"
                )
            except Exception as exc:
                read_failed = True
                with self.state_lock:
                    self.read_fail += 1
                    self.consecutive_fail += 1
                    total = self.read_fail
                    consecutive = self.consecutive_fail
                self.get_logger().error(
                    f"读取关节 PWM 失败：{exc} | 总失败={total} | "
                    f"连续失败={consecutive}"
                )

            cycle_ms = (time.monotonic() - started) * 1000.0
            with self.state_lock:
                self.cycles += 1
                self.last_cycle_ms = cycle_ms
                self.max_cycle_ms = max(self.max_cycle_ms, cycle_ms)
                if cycle_ms > period * 1000.0:
                    self.overrun += 1

            if read_failed and self.failure_backoff_s > 0:
                self.stop_event.wait(self.failure_backoff_s)

            elapsed = time.monotonic() - started
            idle = max(self.min_idle_s, period - elapsed)
            next_cycle = time.monotonic() + idle

    def _heartbeat(self) -> None:
        now = time.monotonic()
        target, command_time = self._command_snapshot()
        feedback, feedback_time = self._feedback_snapshot()
        command_age = None if command_time is None else now - command_time
        with self.state_lock:
            text = (
                f"[ALIVE] {self.joints_topic}="
                f"{'正常' if now - self.last_publish_time < 1.0 else '异常'} "
                f"age={now - self.last_publish_time:.3f}s | "
                f"{self.command_topic}="
                f"{'等待指令' if command_age is None else ('正常' if command_age <= self.command_timeout_s else '超时保持')} "
                f"age={'-' if command_age is None else f'{command_age:.3f}s'} | "
                f"joint_pwm={feedback} | target_pwm={target} | "
                f"last_sent={self.last_sent} | "
                f"feedback_local_age={now - feedback_time:.3f}s | "
                f"read_ms={self.last_read_ms:.2f}/max{self.max_read_ms:.2f} | "
                f"write_ms={self.last_write_ms:.2f}/max{self.max_write_ms:.2f} | "
                f"cycle_ms={self.last_cycle_ms:.2f}/max{self.max_cycle_ms:.2f} | "
                f"overrun={self.overrun} cycles={self.cycles} | "
                f"read_ok={self.read_ok} read_fail={self.read_fail} "
                f"consecutive_fail={self.consecutive_fail} | "
                f"servo_timeout={self.servo_timeout} | "
                f"rx_cmd={self.rx_cmd} tx_cycles={self.tx_cycles} "
                f"servo_writes={self.servo_writes}"
            )
        self.get_logger().info(text)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.stop_event.set()
        if self.worker is not None:
            self.worker.join(timeout=3.0)
        try:
            self.bus.stop_all(self.servo_ids)
            if self.release_on_exit:
                self.bus.release_all(self.servo_ids)
                print("[INFO] 推理程序退出：已停止并释放全部舵机", flush=True)
            else:
                print("[INFO] 推理程序退出：舵机停止并保持当前位置", flush=True)
        finally:
            self.bus.close()


def main() -> None:
    config, config_path = load_config(__file__)
    rclpy.init()
    node: Optional[InferenceNode] = None
    executor: Optional[MultiThreadedExecutor] = None
    try:
        node = InferenceNode(config, config_path)
        executor = MultiThreadedExecutor(
            num_threads=max(
                2,
                int(config.get("runtime", {}).get("executor_threads", 3)),
            )
        )
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:
        print(f"[FATAL] 训练完推理时运行.py 失败：{exc}", file=sys.stderr)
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
