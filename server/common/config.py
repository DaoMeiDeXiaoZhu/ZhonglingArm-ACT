#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class ConfigError(RuntimeError):
    """配置文件内容不合法。"""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    config_path = config_path.expanduser().resolve()

    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    if not isinstance(config, dict):
        raise ConfigError("config.yaml 顶层必须是映射结构")

    required = ["ros", "robot", "collector", "lerobot_dataset", "training", "inference"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigError(f"config.yaml 缺少字段：{missing}")

    validate_config(config)
    return config


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def apply_ros_domain(config: dict[str, Any]) -> None:
    domain_id = int(config["ros"].get("domain_id", 0))
    os.environ["ROS_DOMAIN_ID"] = str(domain_id)


def validate_config(config: dict[str, Any]) -> None:
    names = list(config["robot"]["joint_names"])
    mins = list(config["robot"]["pwm_min"])
    maxs = list(config["robot"]["pwm_max"])

    if len(names) != 6:
        raise ConfigError(f"机械臂必须配置 6 个关节，当前为 {len(names)}")
    if len(set(names)) != len(names):
        raise ConfigError("joint_names 不能重复")
    if len(mins) != len(names) or len(maxs) != len(names):
        raise ConfigError("pwm_min、pwm_max 长度必须与 joint_names 一致")
    for index, (lower, upper) in enumerate(zip(mins, maxs, strict=True)):
        if int(lower) >= int(upper):
            raise ConfigError(f"第 {index} 个关节的 PWM 下限必须小于上限")

    sample_rate = float(config["collector"]["sample_rate_hz"])
    model_rate = float(config["inference"]["model_rate_hz"])
    publish_rate = float(config["inference"]["publish_rate_hz"])
    if sample_rate <= 0 or model_rate <= 0 or publish_rate <= 0:
        raise ConfigError("所有频率必须大于 0")
    if abs(sample_rate - model_rate) > 1e-6:
        raise ConfigError(
            "collector.sample_rate_hz 必须等于 inference.model_rate_hz，"
            "否则模型动作时间尺度会错误"
        )
    if publish_rate < model_rate:
        raise ConfigError("publish_rate_hz 不应低于 model_rate_hz")

    lead = int(config["collector"]["action_lead_frames"])
    if lead < 1:
        raise ConfigError("action_lead_frames 必须至少为 1，不能用同一时刻状态充当动作")

    chunk_size = int(config["training"]["chunk_size"])
    n_action_steps = int(config["training"]["n_action_steps"])
    if chunk_size < 1 or n_action_steps < 1 or n_action_steps > chunk_size:
        raise ConfigError("必须满足 1 <= n_action_steps <= chunk_size")


def topic_config(config: dict[str, Any], key: str) -> dict[str, Any]:
    try:
        value = config["ros"][key]
    except KeyError as exc:
        raise ConfigError(f"ros.{key} 不存在") from exc
    if not isinstance(value, dict) or "topic" not in value:
        raise ConfigError(f"ros.{key} 必须包含 topic")
    return value
