#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.config import load_config, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="把 ROS 原始专家回合构建为 LeRobotDataset v3")
    parser.add_argument("--force", action="store_true", help="删除并重建已有 LeRobot 数据集")
    return parser.parse_args()


def load_episode(episode_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata_path = episode_dir / "metadata.json"
    frames_path = episode_dir / "frames.jsonl"
    if not metadata_path.is_file() or not frames_path.is_file():
        raise RuntimeError(f"回合文件不完整：{episode_dir}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frames: list[dict[str, Any]] = []
    with frames_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                frames.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{frames_path}:{line_number} JSON 无效") from exc
    return metadata, frames


def validate_pwm(values: np.ndarray, lower: np.ndarray, upper: np.ndarray, context: str) -> None:
    if values.shape != lower.shape:
        raise RuntimeError(f"{context} 维度错误：{values.shape}")
    if not np.all(np.isfinite(values)):
        raise RuntimeError(f"{context} 包含 NaN/Inf")
    invalid = np.where((values < lower) | (values > upper))[0]
    if invalid.size:
        raise RuntimeError(
            f"{context} 超出安全范围，关节索引={invalid.tolist()}，值={values.tolist()}"
        )


def main() -> None:
    args = parse_args()
    config = load_config()

    if version("lerobot") != "0.4.3":
        raise RuntimeError(f"本项目要求 lerobot==0.4.3，当前为 {version('lerobot')}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    collector_cfg = config["collector"]
    dataset_cfg = config["lerobot_dataset"]
    joint_names = list(config["robot"]["joint_names"])
    pwm_min = np.asarray(config["robot"]["pwm_min"], dtype=np.float32)
    pwm_max = np.asarray(config["robot"]["pwm_max"], dtype=np.float32)

    raw_dir = resolve_project_path(collector_cfg["raw_dir"])
    output_root = resolve_project_path(dataset_cfg["root"])
    episode_dirs = sorted(path for path in raw_dir.glob("episode_*") if path.is_dir())
    if not episode_dirs:
        raise RuntimeError(f"没有找到专家回合：{raw_dir}/episode_*")

    if output_root.exists():
        if not args.force:
            raise FileExistsError(
                f"数据集目录已经存在：{output_root}\n"
                "确认要重建时使用：python build_lerobot_dataset.py --force"
            )
        shutil.rmtree(output_root)

    width = int(dataset_cfg["image_width"])
    height = int(dataset_cfg["image_height"])
    image_key = str(dataset_cfg["image_key"])
    use_videos = bool(dataset_cfg["use_videos"])
    fps = int(round(float(collector_cfg["sample_rate_hz"])))

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(joint_names),),
            "names": joint_names,
        },
        image_key: {
            "dtype": "video" if use_videos else "image",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(joint_names),),
            "names": joint_names,
        },
    }

    print("创建 LeRobotDataset：")
    print("  repo_id:", dataset_cfg["repo_id"])
    print("  root:", output_root)
    print("  fps:", fps)
    print("  image:", f"{width}x{height}", "video" if use_videos else "image")

    dataset = LeRobotDataset.create(
        repo_id=str(dataset_cfg["repo_id"]),
        fps=fps,
        features=features,
        root=output_root,
        robot_type=str(dataset_cfg["robot_type"]),
        use_videos=use_videos,
        image_writer_processes=0,
        image_writer_threads=int(dataset_cfg["image_writer_threads"]),
        vcodec=str(dataset_cfg["vcodec"]),
    )

    report: dict[str, Any] = {
        "repo_id": str(dataset_cfg["repo_id"]),
        "fps": fps,
        "action_generation": "action[t] = observation.state[t + action_lead_frames]",
        "episodes": [],
        "total_frames": 0,
    }

    try:
        for episode_number, episode_dir in enumerate(episode_dirs):
            metadata, frames = load_episode(episode_dir)
            lead = int(metadata.get("action_lead_frames", collector_cfg["action_lead_frames"]))
            usable_count = len(frames) - lead
            if usable_count <= 0:
                print(f"跳过 {episode_dir.name}：帧数不足以生成未来动作")
                continue

            task = str(metadata.get("task") or collector_cfg["default_task"])
            print(
                f"[{episode_number + 1}/{len(episode_dirs)}] {episode_dir.name}: "
                f"raw={len(frames)}, usable={usable_count}, lead={lead}"
            )

            for index in range(usable_count):
                current = frames[index]
                future = frames[index + lead]
                state = np.asarray(current["state_pwm"], dtype=np.float32)
                action = np.asarray(future["state_pwm"], dtype=np.float32)
                validate_pwm(state, pwm_min, pwm_max, f"{episode_dir.name} state[{index}]")
                validate_pwm(action, pwm_min, pwm_max, f"{episode_dir.name} action[{index}]")

                image_path = episode_dir / str(current["image"])
                image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if image_bgr is None:
                    raise RuntimeError(f"无法读取图像：{image_path}")
                if image_bgr.shape[1] != width or image_bgr.shape[0] != height:
                    image_bgr = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

                dataset.add_frame(
                    {
                        "observation.state": state,
                        image_key: image_rgb,
                        "action": action,
                        "task": task,
                    }
                )

            dataset.save_episode()
            report["episodes"].append(
                {
                    "source": episode_dir.name,
                    "raw_frames": len(frames),
                    "dataset_frames": usable_count,
                    "action_lead_frames": lead,
                    "task": task,
                }
            )
            report["total_frames"] += usable_count
    finally:
        dataset.finalize()

    if not report["episodes"]:
        raise RuntimeError("没有成功写入任何回合")

    report_path = output_root / "build_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n数据集构建完成：")
    print("  episodes:", len(report["episodes"]))
    print("  frames:", report["total_frames"])
    print("  root:", output_root)
    print("  report:", report_path)


if __name__ == "__main__":
    main()
