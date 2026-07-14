#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Any

from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)


_RELIABILITY = {
    "best_effort": ReliabilityPolicy.BEST_EFFORT,
    "reliable": ReliabilityPolicy.RELIABLE,
}

_DURABILITY = {
    "volatile": DurabilityPolicy.VOLATILE,
    "transient_local": DurabilityPolicy.TRANSIENT_LOCAL,
}


def qos_from_config(value: dict[str, Any]) -> QoSProfile:
    reliability_name = str(value.get("reliability", "best_effort")).lower()
    durability_name = str(value.get("durability", "volatile")).lower()

    if reliability_name not in _RELIABILITY:
        raise ValueError(f"不支持的 reliability：{reliability_name}")
    if durability_name not in _DURABILITY:
        raise ValueError(f"不支持的 durability：{durability_name}")

    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=int(value.get("depth", 1)),
        reliability=_RELIABILITY[reliability_name],
        durability=_DURABILITY[durability_name],
    )
