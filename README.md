
https://github.com/user-attachments/assets/2df1886a-7c47-484c-9140-3990133e1133
Uploading 微信视频2026-07-14_190656_450.mp4…

# 众灵总线舵机机械臂：服务器端 + 树莓派端

本仓库把完整系统分成两个顶层目录：

- `server/`：Ubuntu + ROS 2 Humble + LeRobot 0.4.3，负责相机、专家数据采集、数据集构建、ACT 训练与推理。
- `raspberry_pi/`：Raspberry Pi 5 + ROS 2 Humble，负责六路众灵串行总线舵机的回读与执行。

当前推荐架构是：**front 相机和 wrist 相机都通过 USB 直接连接服务器，树莓派不再采集或转发图像，只处理舵机串口。**

---

## 1. 系统架构

```text
front 手机/UVC 相机 ── USB ─┐
                            ├─> 服务器 Ubuntu
wrist USB 相机 ─────── USB ─┘      ├─ /image_front
                                   ├─ /image_wrist
                                   ├─ /image（兼容当前单相机训练代码）
                                   ├─ 专家数据采集与 ACT 训练
                                   └─ 发布 /set_joints_pwm
                                                │
                                                │ ROS 2 DDS
                                                ▼
                                        Raspberry Pi 5
                                   ├─ 发布 /get_joints_pwm
                                   ├─ 订阅 /set_joints_pwm
                                   └─ /dev/serial0 控制 000～005 舵机
```

六个关节顺序固定为：

```text
[base, shoulder, elbow, wrist_pitch, wrist_roll, gripper]
```

ROS 2 话题：

| 话题 | 类型 | 发布端 | 订阅端 | 说明 |
|---|---|---|---|---|
| `/get_joints_pwm` | `sensor_msgs/msg/JointState` | 树莓派 | 服务器 | `position` 保存六路原始 PWM，不是弧度 |
| `/set_joints_pwm` | `std_msgs/msg/Int32MultiArray` | 服务器 | 树莓派 | 六路目标 PWM |
| `/image_front` | `sensor_msgs/msg/CompressedImage` | 服务器 | 可扩展 | front 全局相机 |
| `/image_wrist` | `sensor_msgs/msg/CompressedImage` | 服务器 | 可扩展 | wrist 腕部相机 |
| `/image` | `sensor_msgs/msg/CompressedImage` | 服务器 | 当前采集/推理代码 | 单相机兼容话题 |

> 当前上传的 `collect_expert.py`、`build_lerobot_dataset.py` 和 `inference.py` 仍是单图像版本，读取 `/image`。`本地双相机运行.py` 可以同时发布两路图像，并将配置中的 `primary` 额外镜像到 `/image`。真正使用两路图像共同训练 ACT 时，还需要把数据集特征升级为 `observation.images.front` 和 `observation.images.wrist`。

---

## 2. 仓库结构

```text
.
├── README.md
├── .gitignore
├── server/
│   ├── camera_config.yaml
│   ├── 本地双相机运行.py
│   ├── config.yaml
│   ├── collect_expert.py
│   ├── build_lerobot_dataset.py
│   ├── inspect_dataset.py
│   ├── train_act.py
│   ├── inference.py
│   ├── check_image.py
│   ├── check_system.py
│   ├── setup_env.sh
│   ├── activate_env.sh
│   ├── requirements.txt
│   ├── common/
│   └── outputs/.gitkeep
└── raspberry_pi/
    ├── 数据采集时运行.py
    ├── 训练完推理时运行.py
    ├── zhongling_core.py
    ├── best_pramas.yaml
    ├── setup_env.sh
    └── requirements.txt
```

树莓派只有两个运行入口：

```text
数据采集时运行.py
训练完推理时运行.py
```

---

# 第一部分：树莓派端

## 3. 树莓派环境要求

推荐环境：

```text
Raspberry Pi 5
Ubuntu 22.04 Jammy
ROS 2 Humble
Python 3.10
Conda 环境：env_lerobot
串口：/dev/serial0 -> /dev/ttyAMA0
波特率：115200
舵机 ID：000～005
```

### 3.1 配置串口权限

```bash
sudo usermod -aG dialout "$USER"
```

执行后注销并重新登录，或重启树莓派。

检查：

```bash
ls -l /dev/serial0
readlink -f /dev/serial0
```

期望最终指向：

```text
/dev/ttyAMA0
```

确认串口没有被系统控制台占用：

```bash
sudo systemctl disable --now serial-getty@ttyAMA0.service || true
```

### 3.2 安装依赖

```bash
cd ~/lerobot/raspberry_pi

conda activate env_lerobot
source /opt/ros/humble/setup.bash

bash setup_env.sh
```

也可以手动安装：

```bash
python -m pip install pyserial PyYAML
```

### 3.3 配置 ROS_DOMAIN_ID

服务器和树莓派必须一致：

```bash
export ROS_DOMAIN_ID=0
```

建议加入 `~/.bashrc`：

```bash
echo 'export ROS_DOMAIN_ID=0' >> ~/.bashrc
```

---

## 4. 树莓派配置文件

配置文件：

```text
raspberry_pi/best_pramas.yaml
```

关键参数：

```yaml
serial:
  port: /dev/serial0
  baudrate: 115200
  timeout_s: 0.040
  servo_ids: [0, 1, 2, 3, 4, 5]
  cycle_rate_hz: 5.0

control:
  move_time_ms: 50
  max_step_pwm: 25
  command_deadband_pwm: 2
  command_timeout_s: 0.50
  feedback_timeout_s: 0.60
  min_pwm: [500, 500, 500, 500, 500, 500]
  max_pwm: [2500, 2500, 2500, 2500, 2500, 2500]
```

### 安全提醒

`500～2500` 只是舵机协议允许范围，不等于机械臂的机械安全范围。正式推理前必须根据真实机构设置每个关节的安全上下限，并同步修改：

- `raspberry_pi/best_pramas.yaml` 中的 `control.min_pwm/max_pwm`；
- `server/config.yaml` 中的 `robot.pwm_min/pwm_max`。

---

## 5. 数据采集模式

数据采集时，树莓派只负责：

- 释放六路舵机力矩；
- 连续回读六路 PWM；
- 发布 `/get_joints_pwm`；
- 不读取相机；
- 不订阅控制命令。

启动：

```bash
cd ~/lerobot/raspberry_pi

conda activate env_lerobot
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0

mkdir -p logs
python "数据采集时运行.py" \
  2>&1 | tee "logs/数据采集_$(date +%Y%m%d_%H%M%S).log"
```

正常启动应看到：

```text
树莓派示教节点启动成功
舵机状态：已释放力矩，可人工拖动
发布：/get_joints_pwm
相机：不在树莓派读取，由服务器 USB 直接采集
```

服务器检查关节反馈：

```bash
ros2 topic hz /get_joints_pwm
```

当前固定总线周期约为 `5 Hz`。

---

## 6. 推理执行模式

推理时，树莓派负责：

- 在当前位置恢复六路舵机力矩；
- 发布 `/get_joints_pwm`；
- 订阅 `/set_joints_pwm`；
- 按固定物理总线周期执行控制与回读；
- 命令或反馈超时后停止并保持当前位置。

启动：

```bash
cd ~/lerobot/raspberry_pi

conda activate env_lerobot
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0

mkdir -p logs
python "训练完推理时运行.py" \
  2>&1 | tee "logs/推理执行_$(date +%Y%m%d_%H%M%S).log"
```

程序采用经过实机排查后的串口策略：

```text
一个物理总线周期：
最多写一批变化关节
→ 等待 write_to_read_gap_s
→ 完整回读 000～005
→ 留出最小空闲时间
→ 下一周期
```

它不会分别追赶 20 Hz 写入与 12 Hz 回读截止时间，也不会在超周期后补跑积压任务。

重点日志：

```text
read_ms
write_ms
cycle_ms
overrun
read_ok/read_fail
consecutive_fail
servo_timeout
rx_cmd/tx_cycles/servo_writes
```

---

# 第二部分：服务器端

## 7. 服务器环境要求

推荐环境：

```text
Ubuntu 22.04
ROS 2 Humble
Python 3.10
Conda 环境：env_lerobot_ros
LeRobot 0.4.3
NVIDIA GPU + CUDA
```

安装：

```bash
cd ~/桌面/lerobot/server

source ~/anaconda3/etc/profile.d/conda.sh
conda create -n env_lerobot_ros python=3.10 pip -y
conda activate env_lerobot_ros
source /opt/ros/humble/setup.bash

bash setup_env.sh
```

新终端：

```bash
cd ~/桌面/lerobot/server
source activate_env.sh
```

检查：

```bash
python check_system.py
```

---

## 8. 两个相机直接连接服务器

### 8.1 检查视频设备

```bash
sudo apt install -y v4l-utils usbutils

v4l2-ctl --list-devices
ls -l /dev/v4l/by-id/
lsusb
```

优先使用稳定路径：

```text
/dev/v4l/by-id/...-video-index0
```

不要使用同一相机的 `video-index1`。

手机必须满足以下任一条件才会出现 `/dev/video*`：

1. 手机系统原生支持 USB Webcam/UVC 模式；
2. 使用 DroidCam 等程序创建 V4L2 虚拟摄像头。

仅仅插入普通手机并选择“文件传输”不会自动变成 Linux 摄像头。

### 8.2 配置相机

编辑：

```bash
nano camera_config.yaml
```

示例：

```yaml
front:
  enabled: true
  device: /dev/video2
  topic: /image_front

wrist:
  enabled: true
  device: /dev/video0
  topic: /image_wrist

compatibility:
  publish_legacy_image: true
  primary: front
  legacy_topic: /image
```

当手机还未生成 `/dev/video2` 时，保持：

```yaml
front:
  enabled: false
```

### 8.3 启动本地双相机节点

```bash
cd ~/桌面/lerobot/server

conda activate env_lerobot_ros
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0

mkdir -p logs
python "本地双相机运行.py" \
  2>&1 | tee "logs/本地双相机_$(date +%Y%m%d_%H%M%S).log"
```

检查：

```bash
ros2 topic list
ros2 topic hz /image_front
ros2 topic hz /image_wrist
ros2 topic hz /image
```

当前单相机采集和推理代码使用 `/image`。`camera_config.yaml` 的 `primary` 决定 `/image` 来自 front 还是 wrist。

---

## 9. 专家数据采集

### 9.1 启动顺序

树莓派：

```bash
python "数据采集时运行.py"
```

服务器终端 1：

```bash
python "本地双相机运行.py"
```

服务器终端 2：

```bash
python collect_expert.py
```

快捷键：

```text
Space：开始新回合
Enter：结束并保存
Esc：结束并丢弃
q：空闲时退出
```

原始数据保存到：

```text
server/data/raw/episode_000000/
```

当前动作生成方式：

```text
action[t] = state[t + action_lead_frames]
```

默认 10 Hz、提前 2 帧，即约 0.2 秒。

---

## 10. 构建 LeRobot 数据集

```bash
cd ~/桌面/lerobot/server

python build_lerobot_dataset.py --force
python inspect_dataset.py
```

数据集默认保存到：

```text
server/data/lerobot_dataset
```

---

## 11. ACT 交叉验证训练

当前 `train_act.py` 是 K 折交叉验证版本，会：

1. 保留固定测试集；
2. 对各折训练与验证；
3. 比较不同检查点的平均验证 `action_mae_pwm`；
4. 选择最佳训练步数；
5. 使用全部开发集重新训练；
6. 在固定测试集上评估一次；
7. 保存最终最佳模型。

开始全新训练：

```bash
python train_act.py --force \
  2>&1 | tee "logs/train_act_cv_$(date +%Y%m%d_%H%M%S).log"
```

中断后继续：

```bash
python train_act.py --resume \
  2>&1 | tee "logs/train_act_cv_resume_$(date +%Y%m%d_%H%M%S).log"
```

最终模型：

```text
server/outputs/act_zhongling_cv/best_model/pretrained_model
```

报告：

```text
server/outputs/act_zhongling_cv/cv_summary.json
server/outputs/act_zhongling_cv/final/test_metrics.json
server/outputs/act_zhongling_cv/best_model/selection_report.json
```

---

## 12. 在线推理

启动顺序：

树莓派：

```bash
python "训练完推理时运行.py"
```

服务器终端 1：

```bash
python "本地双相机运行.py"
```

服务器终端 2：

```bash
python inference.py
```

推理终端命令：

```text
START   开始模型控制
STOP    停止发布
STATUS  查看状态
QUIT    退出程序
```

`server/config.yaml` 中应设置：

```yaml
inference:
  checkpoint: outputs/act_zhongling_cv/best_model/pretrained_model
  model_rate_hz: 10.0
  publish_rate_hz: 20.0
  input_timeout_s: 0.8
  max_step_pwm: 5
```

首次测试只运行 5～10 秒，并随时准备输入：

```text
STOP
```

---

## 13. 通信检查

服务器与树莓派都执行：

```bash
export ROS_DOMAIN_ID=0
```

服务器检查：

```bash
ros2 topic list
ros2 topic info /get_joints_pwm --verbose
ros2 topic info /set_joints_pwm --verbose
ros2 topic hz /get_joints_pwm
```

手动发送小幅测试命令前，必须确认机械臂安全：

```bash
ros2 topic pub -r 5 /set_joints_pwm \
  std_msgs/msg/Int32MultiArray \
  "{data: [1500, 1500, 1500, 1520, 1500, 1500]}"
```

按 `Ctrl+C` 停止发布后，树莓派看门狗会停止并保持当前位置。

---

## 14. 常见问题

### 14.1 手机插入后没有新的 `/dev/video*`

检查：

```bash
lsusb
sudo dmesg | tail -n 50
v4l2-ctl --list-devices
```

说明手机没有进入 UVC Webcam 模式。需要在手机 USB 菜单选择“Webcam/网络摄像头”，或使用 DroidCam 创建虚拟摄像头。

### 14.2 `/dev/video0`、`/dev/video2` 重启后交换

改用：

```text
/dev/v4l/by-id/...-video-index0
```

并更新 `camera_config.yaml`。

### 14.3 舵机 002 偶发回读超时

查看树莓派日志中的：

```text
servo_timeout
consecutive_fail
read_ms
write_ms
cycle_ms
overrun
```

单次失败后立即恢复可以继续观察；连续失败需要检查总线、供电、接头和负载。当前代码已经避免读写线程竞争，但软件不能修复真实硬件断连。

### 14.4 服务器提示关节反馈过期

树莓派当前物理串口周期约 5 Hz，服务器 `input_timeout_s` 建议至少为：

```yaml
input_timeout_s: 0.8
```

### 14.5 模型只记住固定轨迹

交叉验证只能评价已有数据分布，不能自动让模型学会找物体。采集时必须随机化：

- 红色物体位置；
- 干扰物体位置；
- 初始机械臂姿态；
- 光照和背景；
- 放置区域与接近路径。

front 相机应从第一帧覆盖完整工作区，wrist 相机用于接近后的局部对准。

---

## 15. 上传 GitHub

在仓库根目录执行：

```bash
git init
git add .
git commit -m "Initial server and Raspberry Pi implementation"
git branch -M main
git remote add origin https://github.com/你的用户名/你的仓库名.git
git push -u origin main
```

`.gitignore` 已排除数据集、训练模型、日志、缓存和备份文件，避免把大文件与隐私数据上传到 GitHub。

---

## 16. 安全

- 首次运行前卸下不必要负载。
- 人体远离机械臂运动范围。
- 必须设置真实机械安全 PWM 范围。
- 推理时保持 `STOP` 可立即输入。
- 不要在舵机运动时插拔总线设备。
- 舵机电源不要由普通电脑 USB 口直接供电。
- 树莓派与舵机电源必须共地。
