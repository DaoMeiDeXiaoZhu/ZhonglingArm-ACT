#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
数据采集时运行.py

树莓派示教模式：
- 释放六个舵机力矩，允许人工拖动机械臂；
- 以固定串口周期完整回读六个舵机；
- 发布 /get_joints_pwm；
- 不读取相机，front/wrist 相机均由服务器 USB 直接采集；
- 不订阅 /set_joints_pwm，避免示教时误动作。
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Optional, Sequence

import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState

from zhongling_core import (
    JOINT_NAMES,
    ServoReadTimeout,
    ZhonglingBus,
    load_config,
    make_qos,
)

SCRIPT_VERSION = "arm-collection-node-v1.0.0"


class CollectionNode(Node):
    def __init__(self, config: dict, config_path: Path) -> None:
        super().__init__("arm_collection_node")
        serial_cfg = config["serial"]
        topics_cfg = config["topics"]
        runtime_cfg = config.get("runtime", {})

        self.servo_ids = tuple(int(v) for v in serial_cfg["servo_ids"])
        if self.servo_ids != (0, 1, 2, 3, 4, 5):
            raise ValueError("servo_ids 必须为 [0,1,2,3,4,5]")

        self.cycle_rate_hz = float(serial_cfg.get("cycle_rate_hz", 5.0))
        self.min_idle_s = max(0.0, float(serial_cfg.get("min_idle_s", 0.020)))
        self.failure_backoff_s = max(
            0.0,
            float(serial_cfg.get("read_failure_backoff_s", 0.050)),
        )
        self.heartbeat_period_s = float(
            runtime_cfg.get("heartbeat_period_s", 10.0)
        )
        if self.cycle_rate_hz <= 0:
            raise ValueError("serial.cycle_rate_hz 必须大于 0")

        self.bus = ZhonglingBus(serial_cfg)
        startup_pwm, startup_read_ms = self.bus.read_all_pwm_batch(self.servo_ids)

        self.joints_topic = str(topics_cfg["joints"]["name"])
        self.publisher = self.create_publisher(
            JointState,
            self.joints_topic,
            make_qos(topics_cfg["joints"]),
        )

        self.state_lock = threading.Lock()
        self.latest_pwm = startup_pwm.copy()
        self.last_publish_time = 0.0
        self.read_ok = 1
        self.read_fail = 0
        self.consecutive_fail = 0
        self.servo_timeout = [0] * 6
        self.last_read_ms = startup_read_ms
        self.max_read_ms = startup_read_ms
        self.last_cycle_ms = startup_read_ms
        self.max_cycle_ms = startup_read_ms
        self.overrun = 0
        self.cycles = 0

        self.stop_event = threading.Event()
        self.worker: Optional[threading.Thread] = None
        self.closed = False

        # 示教模式必须泄力；随后仍可通过 PRAD 回读磁编码位置。
        self.bus.release_all(self.servo_ids)
        self._publish(startup_pwm)

        self.worker = threading.Thread(
            target=self._serial_loop,
            name="zhongling_collection_serial_worker",
            daemon=True,
        )
        self.worker.start()
        self.create_timer(self.heartbeat_period_s, self._heartbeat)

        self.get_logger().info(
            "\n"
            "============ 树莓派示教节点启动成功 ============\n"
            f"版本：{SCRIPT_VERSION}\n"
            f"配置：{config_path}\n"
            f"串口：{serial_cfg['port']} @ {serial_cfg['baudrate']}\n"
            f"串口独占：{'是' if self.bus.exclusive_enabled else '否'}\n"
            f"启动 PWM：{startup_pwm}\n"
            f"启动回读耗时：{startup_read_ms:.2f} ms\n"
            f"发布：{self.joints_topic} @ 实际约 {self.cycle_rate_hz:.1f} Hz\n"
            "相机：不在树莓派读取，由服务器 USB 直接采集\n"
            "舵机状态：已释放力矩，可人工拖动\n"
            "串口模式：唯一线程、完整批次回读、不追赶积压\n"
            "================================================"
        )

    def _publish(self, values: Sequence[int]) -> None:
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "arm_base"
        message.name = list(JOINT_NAMES)
        message.position = [float(v) for v in values]
        self.publisher.publish(message)
        self.last_publish_time = time.monotonic()

    def _serial_loop(self) -> None:
        period = 1.0 / self.cycle_rate_hz
        next_cycle = time.monotonic()

        while not self.stop_event.is_set():
            now = time.monotonic()
            if now < next_cycle:
                self.stop_event.wait(max(0.001, next_cycle - now))
                continue

            started = time.monotonic()
            failed = False
            try:
                values, read_ms = self.bus.read_all_pwm_batch(self.servo_ids)
                with self.state_lock:
                    self.latest_pwm = values.copy()
                    self.read_ok += 1
                    self.consecutive_fail = 0
                    self.last_read_ms = read_ms
                    self.max_read_ms = max(self.max_read_ms, read_ms)
                self._publish(values)
            except ServoReadTimeout as exc:
                failed = True
                with self.state_lock:
                    self.read_fail += 1
                    self.consecutive_fail += 1
                    if 0 <= exc.servo_id < 6:
                        self.servo_timeout[exc.servo_id] += 1
                    total = self.read_fail
                    consecutive = self.consecutive_fail
                self.get_logger().error(
                    f"读取关节 PWM 失败：{exc} | "
                    f"总失败={total} | 连续失败={consecutive}"
                )
            except Exception as exc:
                failed = True
                with self.state_lock:
                    self.read_fail += 1
                    self.consecutive_fail += 1
                    total = self.read_fail
                    consecutive = self.consecutive_fail
                self.get_logger().error(
                    f"读取关节 PWM 失败：{exc} | "
                    f"总失败={total} | 连续失败={consecutive}"
                )

            cycle_ms = (time.monotonic() - started) * 1000.0
            with self.state_lock:
                self.cycles += 1
                self.last_cycle_ms = cycle_ms
                self.max_cycle_ms = max(self.max_cycle_ms, cycle_ms)
                if cycle_ms > period * 1000.0:
                    self.overrun += 1

            if failed and self.failure_backoff_s > 0:
                self.stop_event.wait(self.failure_backoff_s)

            elapsed = time.monotonic() - started
            idle = max(self.min_idle_s, period - elapsed)
            next_cycle = time.monotonic() + idle

    def _heartbeat(self) -> None:
        now = time.monotonic()
        with self.state_lock:
            pwm = self.latest_pwm.copy()
            text = (
                f"[ALIVE] {self.joints_topic}="
                f"{'正常' if now - self.last_publish_time < 1.0 else '异常'} | "
                f"age={now - self.last_publish_time:.3f}s | "
                f"joint_pwm={pwm} | "
                f"read_ms={self.last_read_ms:.2f}/max{self.max_read_ms:.2f} | "
                f"cycle_ms={self.last_cycle_ms:.2f}/max{self.max_cycle_ms:.2f} | "
                f"overrun={self.overrun} cycles={self.cycles} | "
                f"read_ok={self.read_ok} read_fail={self.read_fail} "
                f"consecutive_fail={self.consecutive_fail} | "
                f"servo_timeout={self.servo_timeout}"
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
            self.bus.release_all(self.servo_ids)
            print("[INFO] 示教程序退出：全部舵机保持泄力", flush=True)
        finally:
            self.bus.close()


def main() -> None:
    config, config_path = load_config(__file__)
    rclpy.init()
    node: Optional[CollectionNode] = None
    executor: Optional[MultiThreadedExecutor] = None
    try:
        node = CollectionNode(config, config_path)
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
        print(f"[FATAL] 数据采集时运行.py 失败：{exc}", file=sys.stderr)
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
