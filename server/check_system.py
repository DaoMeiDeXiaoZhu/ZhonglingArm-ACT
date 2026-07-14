#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version

from common.config import apply_ros_domain, load_config


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "未安装"


def main() -> int:
    config = load_config()
    apply_ros_domain(config)

    print("================ 环境检查 ================")
    print("Python:", sys.version.replace("\n", " "))
    print("可执行文件:", sys.executable)
    print("ROS_DOMAIN_ID:", os.environ.get("ROS_DOMAIN_ID"))
    print("LeRobot:", package_version("lerobot"))
    print("PyTorch:", package_version("torch"))
    print("TorchVision:", package_version("torchvision"))
    print("PyYAML:", package_version("PyYAML"))
    print("lerobot-train:", shutil.which("lerobot-train") or "未找到")
    print("ffmpeg:", shutil.which("ffmpeg") or "未找到")

    errors: list[str] = []
    if sys.version_info[:2] != (3, 10):
        errors.append("当前项目要求 Python 3.10，以匹配 ROS 2 Humble 的 rclpy")

    try:
        import rclpy  # noqa: F401
        print("rclpy: 导入成功")
    except Exception as exc:
        errors.append(f"rclpy 导入失败：{exc}")

    try:
        import torch

        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
    except Exception as exc:
        errors.append(f"PyTorch 导入失败：{exc}")

    if package_version("lerobot") != "0.4.3":
        errors.append("LeRobot 必须安装为 0.4.3")
    if shutil.which("lerobot-train") is None:
        errors.append("没有找到 lerobot-train 命令")
    if shutil.which("ffmpeg") is None and config["lerobot_dataset"]["use_videos"]:
        errors.append("构建视频数据集需要 ffmpeg")

    print("==========================================")
    if errors:
        print("检查未通过：")
        for error in errors:
            print(" -", error)
        return 1

    print("检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
