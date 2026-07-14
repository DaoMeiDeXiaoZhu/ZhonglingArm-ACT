#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LeRobot 0.4.3 ACT：按回合划分的 K 折交叉验证训练。

流程：
1. 固定留出测试集（整个流程中不参与模型选择）。
2. 在剩余回合上执行 K 折交叉验证。
3. 每一折训练到 training.steps，并离线评估每个数值检查点。
4. 按各折平均验证集动作 PWM MAE 选择最佳训练步数。
5. 用全部非测试回合重新训练到最佳步数。
6. 只在最后对固定测试集评估一次。
7. 保存最终模型、交叉验证报告和测试集报告。

注意：这里保存的是离线动作预测误差，不等于真实机械臂任务成功率。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from common.config import load_config, resolve_project_path


SCRIPT_VERSION = "train-act-cv-v1.0.1-device-fix"
LEROBOT_VERSION = "0.4.3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LeRobot 0.4.3 ACT：回合级 K 折交叉验证、固定测试集、保存最终最佳模型"
    )
    parser.add_argument("--force", action="store_true", help="删除已有交叉验证输出并从头开始")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="继续中断的交叉验证；已完成的折会自动跳过",
    )
    parser.add_argument("--dry-run", action="store_true", help="只生成划分并打印训练命令")
    parser.add_argument("--folds", type=int, default=5, help="交叉验证折数，默认 5")
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="固定测试集回合比例，默认 0.15",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=0,
        help="离线评估批大小；0 表示使用 training.batch_size",
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=2,
        help="离线评估 DataLoader 进程数，默认 2",
    )
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        default=0,
        help="每个检查点最多评估多少批；0 表示完整评估",
    )
    return parser.parse_args()


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_arguments(args: argparse.Namespace) -> None:
    if args.folds < 2:
        raise ValueError("--folds 必须至少为 2")
    if not 0.0 < args.test_ratio < 0.5:
        raise ValueError("--test-ratio 必须位于 (0, 0.5) 范围内")
    if args.eval_batch_size < 0:
        raise ValueError("--eval-batch-size 不能小于 0")
    if args.eval_workers < 0:
        raise ValueError("--eval-workers 不能小于 0")
    if args.eval_max_batches < 0:
        raise ValueError("--eval-max-batches 不能小于 0")
    if args.force and args.resume:
        raise ValueError("--force 与 --resume 不能同时使用")


def make_episode_split(
    total_episodes: int,
    folds: int,
    test_ratio: float,
    seed: int,
) -> dict[str, Any]:
    episode_ids = list(range(total_episodes))
    rng = random.Random(seed)
    rng.shuffle(episode_ids)

    test_count = max(1, int(round(total_episodes * test_ratio)))
    development_count = total_episodes - test_count
    if development_count < folds:
        raise RuntimeError(
            f"非测试回合只有 {development_count} 个，不能执行 {folds} 折交叉验证"
        )

    test_episodes = sorted(episode_ids[:test_count])
    development_episodes = episode_ids[test_count:]

    fold_validation: list[list[int]] = [[] for _ in range(folds)]
    for offset, episode_index in enumerate(development_episodes):
        fold_validation[offset % folds].append(episode_index)

    fold_records: list[dict[str, Any]] = []
    development_set = set(development_episodes)
    for fold_index, validation in enumerate(fold_validation, start=1):
        validation = sorted(validation)
        train = sorted(development_set - set(validation))
        fold_records.append(
            {
                "fold": fold_index,
                "train_episodes": train,
                "validation_episodes": validation,
            }
        )

    return {
        "format_version": 1,
        "script_version": SCRIPT_VERSION,
        "seed": seed,
        "total_episodes": total_episodes,
        "test_ratio": test_ratio,
        "test_episodes": test_episodes,
        "development_episodes": sorted(development_episodes),
        "folds": fold_records,
    }


def episodes_cli_text(episodes: list[int]) -> str:
    return json.dumps(episodes, separators=(",", ":"))


def build_fresh_train_command(
    executable: str,
    dataset_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    dataset_root: Path,
    output_dir: Path,
    episodes: list[int],
    steps: int,
    job_name: str,
) -> list[str]:
    save_freq = min(int(train_cfg["save_freq"]), steps)
    return [
        executable,
        f"--dataset.repo_id={dataset_cfg['repo_id']}",
        f"--dataset.root={dataset_root}",
        f"--dataset.episodes={episodes_cli_text(episodes)}",
        "--dataset.video_backend=pyav",
        "--policy.type=act",
        f"--policy.device={train_cfg['device']}",
        f"--policy.use_amp={bool_text(bool(train_cfg['use_amp']))}",
        "--policy.push_to_hub=false",
        f"--policy.chunk_size={int(train_cfg['chunk_size'])}",
        f"--policy.n_action_steps={int(train_cfg['n_action_steps'])}",
        f"--output_dir={output_dir}",
        f"--job_name={job_name}",
        f"--seed={int(train_cfg['seed'])}",
        f"--batch_size={int(train_cfg['batch_size'])}",
        f"--num_workers={int(train_cfg['num_workers'])}",
        f"--steps={steps}",
        "--eval_freq=0",
        f"--log_freq={int(train_cfg['log_freq'])}",
        "--save_checkpoint=true",
        f"--save_freq={save_freq}",
        f"--wandb.enable={bool_text(bool(train_cfg['wandb_enable']))}",
    ]


def build_resume_command(executable: str, output_dir: Path, steps: int) -> list[str]:
    train_config = output_dir / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
    if not train_config.is_file():
        raise FileNotFoundError(f"找不到恢复训练配置：{train_config}")
    return [
        executable,
        f"--config_path={train_config}",
        "--resume=true",
        f"--steps={steps}",
    ]


def print_command(command: list[str]) -> None:
    print(" \\\n  ".join(command), flush=True)


def run_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n即将执行：", flush=True)
    print_command(command)
    print("日志：", log_path, flush=True)

    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("\n\n========== COMMAND ==========\n")
        log_file.write(" \\\n  ".join(command) + "\n")
        log_file.flush()

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(f"训练命令失败，退出码={return_code}，日志={log_path}")


def numeric_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    checkpoint_root = output_dir / "checkpoints"
    result: list[tuple[int, Path]] = []
    if not checkpoint_root.is_dir():
        return result

    for path in checkpoint_root.iterdir():
        if not path.is_dir() or not path.name.isdigit():
            continue
        pretrained = path / "pretrained_model"
        if pretrained.is_dir():
            result.append((int(path.name), pretrained))
    return sorted(result)


def has_final_checkpoint(output_dir: Path, steps: int) -> bool:
    return any(step == steps for step, _ in numeric_checkpoints(output_dir))


def ensure_training(
    executable: str,
    dataset_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    dataset_root: Path,
    output_dir: Path,
    episodes: list[int],
    steps: int,
    job_name: str,
    resume: bool,
    log_path: Path,
) -> None:
    if has_final_checkpoint(output_dir, steps):
        print(f"训练已完成，跳过：{output_dir}", flush=True)
        return

    if output_dir.exists():
        if not resume:
            raise FileExistsError(
                f"训练目录已经存在但未完成：{output_dir}\n"
                "继续请使用 --resume；从头开始请使用 --force"
            )
        command = build_resume_command(executable, output_dir, steps)
    else:
        command = build_fresh_train_command(
            executable=executable,
            dataset_cfg=dataset_cfg,
            train_cfg=train_cfg,
            dataset_root=dataset_root,
            output_dir=output_dir,
            episodes=episodes,
            steps=steps,
            job_name=job_name,
        )

    run_command(command, log_path)
    if not has_final_checkpoint(output_dir, steps):
        raise RuntimeError(f"训练结束后没有找到 {steps} 步检查点：{output_dir}")


def clear_torch_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def evaluate_checkpoint(
    checkpoint: Path,
    dataset_cfg: dict[str, Any],
    dataset_root: Path,
    episodes: list[int],
    device_text: str,
    use_amp: bool,
    batch_size: int,
    num_workers: int,
    max_batches: int,
    seed: int,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.constants import ACTION

    started = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(device_text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("评估配置要求 CUDA，但 torch.cuda.is_available() 为 False")

    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy_cfg.device = str(device)
    policy_cfg.use_amp = bool(use_amp)
    if policy_cfg.type != "act":
        raise RuntimeError(f"检查点不是 ACT：{checkpoint}，type={policy_cfg.type}")

    metadata = LeRobotDatasetMetadata(
        str(dataset_cfg["repo_id"]),
        root=dataset_root,
    )
    delta_timestamps = resolve_delta_timestamps(policy_cfg, metadata)
    dataset = LeRobotDataset(
        repo_id=str(dataset_cfg["repo_id"]),
        root=dataset_root,
        episodes=episodes,
        delta_timestamps=delta_timestamps,
        video_backend="pyav",
    )

    policy_class = get_policy_class(policy_cfg.type)
    policy = policy_class.from_pretrained(checkpoint, config=policy_cfg)
    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "normalizer_processor": {"device": str(device)},
        },
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    joint_names = list(dataset.meta.features[ACTION].get("names") or [])
    action_dim = int(dataset.meta.features[ACTION]["shape"][0])
    if len(joint_names) != action_dim:
        joint_names = [f"joint_{index}" for index in range(action_dim)]

    absolute_error_sum = 0.0
    squared_error_sum = 0.0
    valid_value_count = 0
    first_absolute_error_sum = 0.0
    first_valid_value_count = 0
    per_joint_absolute_sum = np.zeros(action_dim, dtype=np.float64)
    per_joint_valid_count = np.zeros(action_dim, dtype=np.int64)
    batches = 0
    frames = 0

    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(loader):
            if max_batches > 0 and batch_index >= max_batches:
                break

            raw_action = raw_batch[ACTION].detach().to(device=device, dtype=torch.float32)
            processed = preprocessor(raw_batch)
            target_normalized = processed[ACTION]
            action_is_pad = processed.get("action_is_pad")

            model_input = dict(processed)
            model_input.pop(ACTION, None)
            model_input.pop("action_is_pad", None)

            with (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda" and use_amp
                else nullcontext()
            ):
                predicted_normalized = policy.predict_action_chunk(model_input)

            steps_to_score = min(
                int(getattr(policy_cfg, "n_action_steps", predicted_normalized.shape[1])),
                predicted_normalized.shape[1],
                target_normalized.shape[1],
                raw_action.shape[1],
            )
            predicted_normalized = predicted_normalized[:, :steps_to_score]
            raw_action = raw_action[:, :steps_to_score]

            flat_prediction = predicted_normalized.reshape(-1, predicted_normalized.shape[-1])
            predicted_pwm = postprocessor(flat_prediction)
            predicted_pwm = predicted_pwm.reshape_as(predicted_normalized).to(
                device=raw_action.device,
                dtype=torch.float32,
                non_blocking=True,
            )

            if action_is_pad is None:
                valid = torch.ones(
                    predicted_pwm.shape[:2],
                    dtype=torch.bool,
                    device=predicted_pwm.device,
                )
            else:
                valid = ~action_is_pad[:, :steps_to_score].to(
                    device=predicted_pwm.device,
                    dtype=torch.bool,
                )

            error = predicted_pwm - raw_action
            expanded_valid = valid.unsqueeze(-1).expand_as(error)
            valid_error = error[expanded_valid]

            absolute_error_sum += valid_error.abs().sum().item()
            squared_error_sum += valid_error.square().sum().item()
            valid_value_count += int(valid_error.numel())

            for joint_index in range(action_dim):
                joint_values = error[:, :, joint_index][valid]
                per_joint_absolute_sum[joint_index] += joint_values.abs().sum().item()
                per_joint_valid_count[joint_index] += int(joint_values.numel())

            first_valid = valid[:, 0]
            first_error = error[:, 0, :][first_valid]
            first_absolute_error_sum += first_error.abs().sum().item()
            first_valid_value_count += int(first_error.numel())

            frames += int(raw_action.shape[0])
            batches += 1

    if valid_value_count == 0 or first_valid_value_count == 0:
        raise RuntimeError(f"评估没有获得有效动作：{checkpoint}")

    per_joint_mae = {
        name: float(per_joint_absolute_sum[index] / max(1, per_joint_valid_count[index]))
        for index, name in enumerate(joint_names)
    }

    result = {
        "checkpoint": str(checkpoint),
        "episodes": episodes,
        "episode_count": len(episodes),
        "dataset_frames": dataset.num_frames,
        "evaluated_samples": frames,
        "evaluated_batches": batches,
        "scored_action_steps": int(getattr(policy_cfg, "n_action_steps", 1)),
        "action_mae_pwm": float(absolute_error_sum / valid_value_count),
        "action_rmse_pwm": float(math.sqrt(squared_error_sum / valid_value_count)),
        "first_action_mae_pwm": float(first_absolute_error_sum / first_valid_value_count),
        "per_joint_mae_pwm": per_joint_mae,
        "evaluation_seconds": float(time.perf_counter() - started),
    }

    del loader, dataset, policy, preprocessor, postprocessor
    clear_torch_memory()
    return result


def evaluate_all_checkpoints(
    train_output: Path,
    dataset_cfg: dict[str, Any],
    dataset_root: Path,
    episodes: list[int],
    train_cfg: dict[str, Any],
    eval_batch_size: int,
    eval_workers: int,
    eval_max_batches: int,
    seed: int,
) -> dict[str, Any]:
    checkpoints = numeric_checkpoints(train_output)
    if not checkpoints:
        raise RuntimeError(f"没有找到数值检查点：{train_output / 'checkpoints'}")

    metrics: dict[str, Any] = {}
    for position, (step, checkpoint) in enumerate(checkpoints, start=1):
        print(
            f"\n评估检查点 [{position}/{len(checkpoints)}] step={step}: {checkpoint}",
            flush=True,
        )
        checkpoint_metrics = evaluate_checkpoint(
            checkpoint=checkpoint,
            dataset_cfg=dataset_cfg,
            dataset_root=dataset_root,
            episodes=episodes,
            device_text=str(train_cfg["device"]),
            use_amp=bool(train_cfg["use_amp"]),
            batch_size=eval_batch_size,
            num_workers=eval_workers,
            max_batches=eval_max_batches,
            seed=seed,
        )
        metrics[str(step)] = checkpoint_metrics
        print(
            "  action_mae_pwm="
            f"{checkpoint_metrics['action_mae_pwm']:.4f}, "
            "first_action_mae_pwm="
            f"{checkpoint_metrics['first_action_mae_pwm']:.4f}",
            flush=True,
        )

    best_step_text, best_metrics = min(
        metrics.items(),
        key=lambda item: float(item[1]["action_mae_pwm"]),
    )
    return {
        "selection_metric": "action_mae_pwm",
        "best_step": int(best_step_text),
        "best_metrics": best_metrics,
        "checkpoints": metrics,
    }


def aggregate_cv(fold_reports: list[dict[str, Any]]) -> dict[str, Any]:
    step_values: dict[int, list[float]] = defaultdict(list)
    first_step_values: dict[int, list[float]] = defaultdict(list)

    for report in fold_reports:
        for step_text, metrics in report["validation"]["checkpoints"].items():
            step = int(step_text)
            step_values[step].append(float(metrics["action_mae_pwm"]))
            first_step_values[step].append(float(metrics["first_action_mae_pwm"]))

    required_count = len(fold_reports)
    common_steps = sorted(
        step for step, values in step_values.items() if len(values) == required_count
    )
    if not common_steps:
        raise RuntimeError("各折之间没有共同的检查点步数，无法选择最佳步数")

    by_step: dict[str, Any] = {}
    for step in common_steps:
        values = np.asarray(step_values[step], dtype=np.float64)
        first_values = np.asarray(first_step_values[step], dtype=np.float64)
        by_step[str(step)] = {
            "fold_action_mae_pwm": values.tolist(),
            "mean_action_mae_pwm": float(values.mean()),
            "std_action_mae_pwm": float(values.std(ddof=0)),
            "mean_first_action_mae_pwm": float(first_values.mean()),
            "std_first_action_mae_pwm": float(first_values.std(ddof=0)),
        }

    best_step = min(
        common_steps,
        key=lambda step: float(by_step[str(step)]["mean_action_mae_pwm"]),
    )
    return {
        "selection_metric": "mean_action_mae_pwm_across_folds",
        "best_step": best_step,
        "best_step_metrics": by_step[str(best_step)],
        "by_step": by_step,
    }


def copy_best_model(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(f"最终模型目录不存在：{source}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)


def config_path_text(path: Path) -> str:
    project_root = resolve_project_path(".")
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def main() -> None:
    args = parse_args()
    validate_arguments(args)

    config = load_config()
    dataset_cfg = config["lerobot_dataset"]
    train_cfg = config["training"]

    current_version = version("lerobot")
    if current_version != LEROBOT_VERSION:
        raise RuntimeError(
            f"本项目要求 lerobot=={LEROBOT_VERSION}，当前为 {current_version}"
        )

    executable = shutil.which("lerobot-train")
    if executable is None:
        raise RuntimeError("没有找到 lerobot-train，请先执行 bash setup_env.sh")

    dataset_root = resolve_project_path(dataset_cfg["root"])
    if not (dataset_root / "meta" / "info.json").is_file():
        raise RuntimeError(
            f"LeRobot 数据集不存在：{dataset_root}\n"
            "请先执行 python build_lerobot_dataset.py --force"
        )

    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    metadata = LeRobotDatasetMetadata(
        str(dataset_cfg["repo_id"]),
        root=dataset_root,
    )
    total_episodes = int(metadata.total_episodes)
    if total_episodes < 6:
        raise RuntimeError(f"回合数过少，无法可靠划分：{total_episodes}")

    original_output = resolve_project_path(train_cfg["output_dir"])
    configured_cv_output = train_cfg.get("cv_output_dir")
    cv_output = (
        resolve_project_path(configured_cv_output)
        if configured_cv_output
        else original_output.parent / f"{original_output.name}_cv"
    )

    if cv_output.exists():
        if args.force:
            print("删除旧交叉验证输出：", cv_output, flush=True)
            shutil.rmtree(cv_output)
        elif not args.resume and not args.dry_run:
            raise FileExistsError(
                f"交叉验证输出已经存在：{cv_output}\n"
                "从头训练使用 --force；继续中断训练使用 --resume"
            )
    cv_output.mkdir(parents=True, exist_ok=True)

    split_path = cv_output / "episode_split.json"
    if args.resume and split_path.is_file():
        split = load_json(split_path)
        if int(split["total_episodes"]) != total_episodes:
            raise RuntimeError(
                "数据集回合数已经变化，不能沿用旧划分。"
                "请使用 --force 重新生成交叉验证划分。"
            )
        if len(split["folds"]) != args.folds:
            raise RuntimeError(
                f"旧划分为 {len(split['folds'])} 折，本次要求 {args.folds} 折。"
                "请使用 --force。"
            )
    else:
        split = make_episode_split(
            total_episodes=total_episodes,
            folds=args.folds,
            test_ratio=args.test_ratio,
            seed=int(train_cfg["seed"]),
        )
        write_json(split_path, split)

    eval_batch_size = (
        int(args.eval_batch_size)
        if args.eval_batch_size > 0
        else int(train_cfg["batch_size"])
    )

    print("=" * 72)
    print("ACT 回合级交叉验证")
    print("版本：", SCRIPT_VERSION)
    print("数据集：", dataset_root)
    print("总回合：", total_episodes)
    print("测试回合：", len(split["test_episodes"]), split["test_episodes"])
    print("开发回合：", len(split["development_episodes"]))
    print("交叉验证：", len(split["folds"]), "折")
    print("最大训练步数：", int(train_cfg["steps"]))
    print("输出：", cv_output)
    print("划分文件：", split_path)
    print("选择指标：验证集 action_mae_pwm 越小越好")
    print("=" * 72, flush=True)

    if args.dry_run:
        for fold in split["folds"]:
            fold_number = int(fold["fold"])
            train_output = cv_output / f"fold_{fold_number:02d}" / "train"
            command = build_fresh_train_command(
                executable=executable,
                dataset_cfg=dataset_cfg,
                train_cfg=train_cfg,
                dataset_root=dataset_root,
                output_dir=train_output,
                episodes=list(fold["train_episodes"]),
                steps=int(train_cfg["steps"]),
                job_name=f"{train_cfg['job_name']}_cv_fold_{fold_number:02d}",
            )
            print(f"\n--- Fold {fold_number} ---")
            print("训练回合：", fold["train_episodes"])
            print("验证回合：", fold["validation_episodes"])
            print_command(command)
        print("\nDry-run 完成。最终训练步数需等待交叉验证后才能确定。")
        return

    fold_reports: list[dict[str, Any]] = []
    for fold in split["folds"]:
        fold_number = int(fold["fold"])
        fold_dir = cv_output / f"fold_{fold_number:02d}"
        train_output = fold_dir / "train"
        report_path = fold_dir / "validation_metrics.json"

        print("\n" + "#" * 72)
        print(f"开始 Fold {fold_number}/{len(split['folds'])}")
        print("训练回合：", len(fold["train_episodes"]), fold["train_episodes"])
        print("验证回合：", len(fold["validation_episodes"]), fold["validation_episodes"])
        print("#" * 72, flush=True)

        if args.resume and report_path.is_file():
            print("该折已有验证报告，直接跳过：", report_path, flush=True)
            fold_report = load_json(report_path)
        else:
            ensure_training(
                executable=executable,
                dataset_cfg=dataset_cfg,
                train_cfg=train_cfg,
                dataset_root=dataset_root,
                output_dir=train_output,
                episodes=list(fold["train_episodes"]),
                steps=int(train_cfg["steps"]),
                job_name=f"{train_cfg['job_name']}_cv_fold_{fold_number:02d}",
                resume=args.resume,
                log_path=fold_dir / "train.log",
            )
            validation = evaluate_all_checkpoints(
                train_output=train_output,
                dataset_cfg=dataset_cfg,
                dataset_root=dataset_root,
                episodes=list(fold["validation_episodes"]),
                train_cfg=train_cfg,
                eval_batch_size=eval_batch_size,
                eval_workers=int(args.eval_workers),
                eval_max_batches=int(args.eval_max_batches),
                seed=int(train_cfg["seed"]) + fold_number,
            )
            fold_report = {
                "fold": fold_number,
                "train_episodes": fold["train_episodes"],
                "validation_episodes": fold["validation_episodes"],
                "validation": validation,
            }
            write_json(report_path, fold_report)

        fold_reports.append(fold_report)

    cv_summary = aggregate_cv(fold_reports)
    cv_summary.update(
        {
            "script_version": SCRIPT_VERSION,
            "fold_count": len(fold_reports),
            "test_episodes": split["test_episodes"],
            "development_episodes": split["development_episodes"],
        }
    )
    cv_summary_path = cv_output / "cv_summary.json"
    write_json(cv_summary_path, cv_summary)

    best_step = int(cv_summary["best_step"])
    print("\n" + "=" * 72)
    print("交叉验证完成")
    print("最佳训练步数：", best_step)
    print(
        "平均验证 action_mae_pwm：",
        f"{cv_summary['best_step_metrics']['mean_action_mae_pwm']:.4f}",
    )
    print("CV 报告：", cv_summary_path)
    print("=" * 72, flush=True)

    final_dir = cv_output / "final"
    final_train_output = final_dir / "train"
    final_test_report_path = final_dir / "test_metrics.json"

    if args.resume and final_test_report_path.is_file():
        print("最终测试报告已经存在，跳过最终训练与测试：", final_test_report_path)
        test_report = load_json(final_test_report_path)
    else:
        ensure_training(
            executable=executable,
            dataset_cfg=dataset_cfg,
            train_cfg=train_cfg,
            dataset_root=dataset_root,
            output_dir=final_train_output,
            episodes=list(split["development_episodes"]),
            steps=best_step,
            job_name=f"{train_cfg['job_name']}_cv_final_{best_step}",
            resume=args.resume,
            log_path=final_dir / "train.log",
        )

        final_checkpoint = (
            final_train_output / "checkpoints" / "last" / "pretrained_model"
        )
        test_metrics = evaluate_checkpoint(
            checkpoint=final_checkpoint,
            dataset_cfg=dataset_cfg,
            dataset_root=dataset_root,
            episodes=list(split["test_episodes"]),
            device_text=str(train_cfg["device"]),
            use_amp=bool(train_cfg["use_amp"]),
            batch_size=eval_batch_size,
            num_workers=int(args.eval_workers),
            max_batches=int(args.eval_max_batches),
            seed=int(train_cfg["seed"]) + 100_000,
        )
        test_report = {
            "selected_by": "K 折平均验证集 action_mae_pwm",
            "best_step": best_step,
            "test_was_used_for_selection": False,
            "test_episodes": split["test_episodes"],
            "metrics": test_metrics,
        }
        write_json(final_test_report_path, test_report)

    source_model = final_train_output / "checkpoints" / "last" / "pretrained_model"
    best_model_path = cv_output / "best_model" / "pretrained_model"
    copy_best_model(source_model, best_model_path)

    selection_report = {
        "script_version": SCRIPT_VERSION,
        "best_step": best_step,
        "selection_metric": cv_summary["selection_metric"],
        "cross_validation": cv_summary["best_step_metrics"],
        "test": test_report,
        "best_model": str(best_model_path),
        "inference_config_value": config_path_text(best_model_path),
    }
    selection_report_path = cv_output / "best_model" / "selection_report.json"
    write_json(selection_report_path, selection_report)

    print("\n" + "=" * 72)
    print("全部完成")
    print("最佳训练步数：", best_step)
    print(
        "固定测试集 action_mae_pwm：",
        f"{test_report['metrics']['action_mae_pwm']:.4f}",
    )
    print(
        "固定测试集 first_action_mae_pwm：",
        f"{test_report['metrics']['first_action_mae_pwm']:.4f}",
    )
    print("最佳模型：", best_model_path)
    print("测试报告：", final_test_report_path)
    print("选择报告：", selection_report_path)
    print("\n将 config.yaml 中 inference.checkpoint 改为：")
    print(config_path_text(best_model_path))
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n用户中断。下次使用 --resume 继续。", file=sys.stderr)
        raise SystemExit(130)
