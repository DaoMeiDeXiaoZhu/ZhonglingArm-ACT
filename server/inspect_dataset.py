#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from importlib.metadata import version

from common.config import load_config, resolve_project_path


def describe_value(value: object) -> str:
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    return f"type={type(value).__name__}, shape={shape}, dtype={dtype}"


def main() -> None:
    config = load_config()
    dataset_cfg = config["lerobot_dataset"]
    root = resolve_project_path(dataset_cfg["root"])

    if version("lerobot") != "0.4.3":
        raise RuntimeError(f"要求 lerobot==0.4.3，当前为 {version('lerobot')}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(
        str(dataset_cfg["repo_id"]),
        root=root,
        video_backend="pyav",
    )
    print("================ 数据集检查 ================")
    print("repo_id:", dataset.repo_id)
    print("root:", root)
    print("fps:", dataset.fps)
    print("episodes:", dataset.num_episodes)
    print("frames:", dataset.num_frames)
    print("features:")
    for key, feature in dataset.features.items():
        print(" ", key, "->", feature)

    if len(dataset) > 0:
        sample = dataset[0]
        print("第一条样本：")
        for key, value in sample.items():
            print(" ", key, "->", describe_value(value))

    print("stats keys:", list(dataset.meta.stats.keys()))
    print("检查完成。")


if __name__ == "__main__":
    main()
