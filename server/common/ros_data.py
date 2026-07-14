#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import time
from dataclasses import dataclass
from threading import Lock
from typing import Sequence

import numpy as np
from sensor_msgs.msg import CompressedImage, JointState


@dataclass(frozen=True)
class ImageSnapshot:
    data: bytes
    format: str
    received_monotonic: float
    stamp_ns: int
    sequence: int


@dataclass(frozen=True)
class JointSnapshot:
    pwm: np.ndarray
    received_monotonic: float
    stamp_ns: int


def message_stamp_ns(message: CompressedImage | JointState) -> int:
    stamp = message.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def ordered_joint_pwm(message: JointState, joint_names: Sequence[str]) -> np.ndarray:
    expected = list(joint_names)
    positions = list(message.position)

    if message.name:
        mapping = {name: positions[index] for index, name in enumerate(message.name) if index < len(positions)}
        if all(name in mapping for name in expected):
            values = [mapping[name] for name in expected]
        elif len(positions) == len(expected):
            values = positions
        else:
            raise ValueError(
                f"JointState 名称与配置不匹配。收到 name={list(message.name)}，"
                f"position 长度={len(positions)}"
            )
    elif len(positions) == len(expected):
        values = positions
    else:
        raise ValueError(
            f"JointState.position 应有 {len(expected)} 个元素，实际为 {len(positions)}"
        )

    array = np.asarray(values, dtype=np.float32)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"关节数据包含 NaN 或 Inf：{array.tolist()}")
    return array


class LatestRosData:
    """线程安全地只保存最新一帧图像和最新一次关节反馈。"""

    def __init__(self, joint_names: Sequence[str]) -> None:
        self._joint_names = list(joint_names)
        self._lock = Lock()
        self._image: ImageSnapshot | None = None
        self._joints: JointSnapshot | None = None
        self._image_sequence = 0
        self.image_errors = 0
        self.joint_errors = 0

    def image_callback(self, message: CompressedImage) -> None:
        try:
            data = bytes(message.data)
            if not data:
                raise ValueError("收到空图像数据")
            now = time.monotonic()
            with self._lock:
                self._image_sequence += 1
                self._image = ImageSnapshot(
                    data=data,
                    format=str(message.format),
                    received_monotonic=now,
                    stamp_ns=message_stamp_ns(message),
                    sequence=self._image_sequence,
                )
        except Exception:
            self.image_errors += 1

    def joint_callback(self, message: JointState) -> None:
        try:
            pwm = ordered_joint_pwm(message, self._joint_names)
            snapshot = JointSnapshot(
                pwm=pwm,
                received_monotonic=time.monotonic(),
                stamp_ns=message_stamp_ns(message),
            )
            with self._lock:
                self._joints = snapshot
        except Exception:
            self.joint_errors += 1

    def snapshot(self) -> tuple[ImageSnapshot | None, JointSnapshot | None]:
        with self._lock:
            image = self._image
            joints = self._joints
        return image, joints

    def readiness(self, max_age_s: float) -> tuple[bool, str]:
        image, joints = self.snapshot()
        now = time.monotonic()
        if image is None:
            return False, "尚未收到图像"
        if joints is None:
            return False, "尚未收到关节反馈"
        image_age = now - image.received_monotonic
        joint_age = now - joints.received_monotonic
        if image_age > max_age_s:
            return False, f"图像已过期 {image_age:.3f}s"
        if joint_age > max_age_s:
            return False, f"关节反馈已过期 {joint_age:.3f}s"
        return True, "正常"
