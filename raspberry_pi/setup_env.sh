#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[ERROR] 没有找到 ROS 2 Humble：/opt/ros/humble/setup.bash"
  exit 1
fi

# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash

python -m pip install --upgrade pip
python -m pip install -r "$(dirname "$0")/requirements.txt"

python - <<'PY'
import sys
import serial
import yaml
import rclpy
print("Python:", sys.version)
print("pyserial:", serial.VERSION)
print("PyYAML:", yaml.__version__)
print("rclpy:", rclpy.__file__)
PY

printf '\n安装完成。\n'
printf '示教：python 数据采集时运行.py\n'
printf '推理：python 训练完推理时运行.py\n'
