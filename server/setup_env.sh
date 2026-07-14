#!/usr/bin/env bash
set -euo pipefail

if [[ "$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" != "3.10" ]]; then
  echo "[ERROR] 当前 Python 不是 3.10。"
  echo "请先创建并激活环境："
  echo "  conda create -n env_lerobot_ros python=3.10 pip -y"
  echo "  conda activate env_lerobot_ros"
  exit 1
fi

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[ERROR] 没有找到 /opt/ros/humble/setup.bash"
  exit 1
fi

# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash

python -m pip install --upgrade pip wheel "setuptools<81"
python -m pip install "lerobot==0.4.3" "PyYAML>=6.0"

python - <<'PY'
import sys
from importlib.metadata import version
import rclpy
import torch
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy

print("Python:", sys.version)
print("LeRobot:", version("lerobot"))
print("rclpy:", rclpy.__file__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("ACTConfig:", ACTConfig)
print("ACTPolicy:", ACTPolicy)
PY

echo "安装完成。接下来执行：python check_system.py"
