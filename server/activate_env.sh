#!/usr/bin/env bash
# 必须使用 source activate_env.sh，使 Conda 激活作用于当前终端。
set -e

if [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
else
  echo "[ERROR] 没有找到 conda.sh" >&2
  return 1 2>/dev/null || exit 1
fi

conda activate env_lerobot_ros
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "已进入 env_lerobot_ros，ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
echo "服务器目录：$SCRIPT_DIR"
python --version
