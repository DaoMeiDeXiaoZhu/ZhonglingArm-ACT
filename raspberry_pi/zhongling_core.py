#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""树莓派端众灵总线舵机公共模块。"""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Sequence

import serial
import yaml
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)

CONFIG_FILENAME = "best_pramas.yaml"
JOINT_NAMES = (
    "base",
    "shoulder",
    "elbow",
    "wrist_pitch",
    "wrist_roll",
    "gripper",
)
JOINT_COUNT = len(JOINT_NAMES)


class ServoReadTimeout(TimeoutError):
    def __init__(self, servo_id: int, attempts: int, received: bytes) -> None:
        self.servo_id = int(servo_id)
        self.attempts = int(attempts)
        self.received = bytes(received)
        super().__init__(
            f"舵机 {self.servo_id:03d} 回读超时，"
            f"尝试={self.attempts}，收到：{self.received!r}"
        )


def load_config(script_file: str) -> tuple[dict, Path]:
    path = Path(script_file).resolve().parent / CONFIG_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"没有找到配置文件：{path}\n"
            f"请把 {CONFIG_FILENAME} 与运行脚本放在同一目录。"
        )
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{CONFIG_FILENAME} 顶层必须是 YAML 字典")
    return config, path


def make_qos(value: dict) -> QoSProfile:
    reliability_name = str(value.get("reliability", "best_effort")).lower()
    durability_name = str(value.get("durability", "volatile")).lower()
    reliability = (
        ReliabilityPolicy.RELIABLE
        if reliability_name == "reliable"
        else ReliabilityPolicy.BEST_EFFORT
    )
    durability = (
        DurabilityPolicy.TRANSIENT_LOCAL
        if durability_name == "transient_local"
        else DurabilityPolicy.VOLATILE
    )
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=int(value.get("depth", 1)),
        reliability=reliability,
        durability=durability,
    )


def validate_pwm_list(values: Sequence[int], name: str) -> tuple[int, ...]:
    result = tuple(int(value) for value in values)
    if len(result) != JOINT_COUNT:
        raise ValueError(
            f"{name} 必须包含 {JOINT_COUNT} 个值，实际为 {len(result)} 个"
        )
    return result


class ZhonglingBus:
    """众灵 ASCII 串行总线。正常运行时只允许一个工作线程访问。"""

    def __init__(self, config: dict) -> None:
        self.port = str(config["port"])
        self.baudrate = int(config["baudrate"])
        self.timeout_s = float(config["timeout_s"])
        self.read_retries = max(0, int(config.get("read_retries", 1)))
        self.write_gap_s = max(0.0, float(config.get("write_gap_s", 0.004)))
        self.read_gap_s = max(0.0, float(config.get("read_gap_s", 0.003)))
        self.retry_gap_s = max(0.0, float(config.get("retry_gap_s", 0.015)))
        self.write_to_read_gap_s = max(
            0.0,
            float(config.get("write_to_read_gap_s", 0.020)),
        )
        self._lock = threading.Lock()
        self.exclusive_enabled = True

        kwargs = {
            "port": self.port,
            "baudrate": self.baudrate,
            "timeout": self.timeout_s,
            "write_timeout": 0.2,
        }
        try:
            self._serial = serial.Serial(**kwargs, exclusive=True)
        except TypeError:
            self.exclusive_enabled = False
            self._serial = serial.Serial(**kwargs)

        time.sleep(0.15)
        self._serial.reset_input_buffer()
        self._serial.reset_output_buffer()

    def close(self) -> None:
        with self._lock:
            if self._serial.is_open:
                self._serial.close()

    def _write_unlocked(self, command: bytes) -> None:
        self._serial.write(command)
        self._serial.flush()

    def _send_suffix(self, servo_ids: Sequence[int], suffix: str) -> None:
        with self._lock:
            for servo_id in servo_ids:
                self._write_unlocked(f"#{int(servo_id):03d}{suffix}".encode("ascii"))
                time.sleep(0.005)

    def restore_all(self, servo_ids: Sequence[int]) -> None:
        self._send_suffix(servo_ids, "PULR!")

    def stop_all(self, servo_ids: Sequence[int]) -> None:
        self._send_suffix(servo_ids, "PDST!")

    def release_all(self, servo_ids: Sequence[int]) -> None:
        self._send_suffix(servo_ids, "PULK!")

    def write_pwm_pairs(
        self,
        servo_pwm_pairs: Sequence[tuple[int, int]],
        move_time_ms: int,
    ) -> float:
        if not servo_pwm_pairs:
            return 0.0
        started = time.monotonic()
        with self._lock:
            for servo_id, pwm in servo_pwm_pairs:
                command = (
                    f"#{int(servo_id):03d}"
                    f"P{int(pwm):04d}"
                    f"T{int(move_time_ms):04d}!"
                ).encode("ascii")
                self._write_unlocked(command)
                time.sleep(self.write_gap_s)
        return (time.monotonic() - started) * 1000.0

    def _read_one_once_unlocked(self, servo_id: int) -> tuple[int, bytes]:
        pattern = re.compile(
            rb"#" + f"{servo_id:03d}".encode("ascii") + rb"P(\d{4})!"
        )
        self._write_unlocked(f"#{servo_id:03d}PRAD!".encode("ascii"))
        deadline = time.monotonic() + self.timeout_s
        received = bytearray()

        while time.monotonic() < deadline:
            waiting = self._serial.in_waiting
            chunk = self._serial.read(waiting if waiting > 0 else 1)
            if not chunk:
                continue
            received.extend(chunk)
            match = pattern.search(received)
            if match is None:
                continue
            pwm = int(match.group(1))
            if not 500 <= pwm <= 2500:
                raise ValueError(
                    f"舵机 {servo_id:03d} 返回异常 PWM={pwm}，"
                    f"原始响应={bytes(received)!r}"
                )
            return pwm, bytes(received)

        raise ServoReadTimeout(servo_id, 1, bytes(received))

    def _read_one_with_retry_unlocked(self, servo_id: int) -> int:
        attempts_total = self.read_retries + 1
        last_received = b""
        for attempt_index in range(attempts_total):
            if attempt_index > 0:
                self._serial.reset_input_buffer()
                time.sleep(self.retry_gap_s)
            try:
                value, _ = self._read_one_once_unlocked(servo_id)
                return value
            except ServoReadTimeout as exc:
                last_received = exc.received
        raise ServoReadTimeout(servo_id, attempts_total, last_received)

    def read_all_pwm_batch(
        self,
        servo_ids: Sequence[int],
    ) -> tuple[list[int], float]:
        values: list[int] = []
        started = time.monotonic()
        with self._lock:
            self._serial.reset_input_buffer()
            for index, servo_id in enumerate(servo_ids):
                values.append(self._read_one_with_retry_unlocked(int(servo_id)))
                if index + 1 < len(servo_ids):
                    time.sleep(self.read_gap_s)
        return values, (time.monotonic() - started) * 1000.0
