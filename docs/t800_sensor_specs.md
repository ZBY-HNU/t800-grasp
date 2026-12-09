# T800 系列传感器配置汇总

- 来源：
  - [T800 开发文档 - 4. T800 传感器配置](https://engineai.com.cn/open/docs/t800/05/04?entry=docs)（2026-11-03）
  - [T800 开发文档 - 6. 灵巧手（仅 PRO 版支持）](https://engineai.com.cn/open/docs/t800/05/06?entry=docs)（2026-10-16）
  - 实机只读核查（2026-12-07）：T800 PRO ROS2 包 `ros2_control.urdf.xacro`、`hand_tactile_force_control`，以及 [BrainCo Revo 2 产品手册 V2.1](https://cdn.shopify.com/s/files/1/0673/6848/5000/files/BrainCo_Bionic_Dexterous_Hand_Revo_2-Product-Manual-V2.1EN.pdf)
- 汇总日期：2026-12-07
- 适用范围：T800 系列（开发版 / PRO 版）
- 说明：本文是面向仿真搭建的摘要，不替代原文档；参数以原文档和实机标定文件为准。原文档中的图片、FOV 示意图和坐标系示意图未在此复现。

## 1. 配置清单

| 分类 | 传感器 | 安装位置 | 开发版 | PRO 版 |
|---|---|---|---|---|
| 基础 | 视觉感知 RGB（双目） | 头部 | 1 套（双目） | 1 套（双目） |
| 基础 | 激光雷达 | 头部 | 1 | 1 |
| 基础 | IMU | 躯干中心 | 1 | 1 |
| 基础 | 扭矩传感器 | 主要关节 | — | — |
| 安全交互 | 麦克风阵列 | 头部 | 环麦 ×4 | 环麦 ×4 |
| 安全交互 | 高保真扬声器 | 躯干 | 2 个 | 2 个 |
| 灵巧手 | 触觉传感器 | 指尖（每根手指 1 个） | — | 文档标称单手 5 个；实机 ROS2 配置为双手共 6 路（每手 3 指各 1 个），感知范围 20g~2500g，485 接口 |

关键结论：

- 头部视觉是**双目 RGB + 激光雷达 + IMU 一体化的 Odin2 模组**，不是单独的普通 RGB-D 相机。
- 躯干中心另有一颗 IMU；Odin2 模组内部也有 IMU，两者参数和安装位置不同，仿真中不要混为一个。
- 文档中“扭矩传感器 主要关节”为“—”，但 Q 系列关节电机集成力矩/电流传感器，官方力控精度 5%；没有独立 6 轴 F/T 传感器（实机日志 arms/legs/hands 均报 `dont have force-torque sensor`）。仿真 baseline 不要把电机力矩当标定过的接触力。
- 触觉传感器仅 PRO 版有，开发版没有；如果使用开发版，抓取观测不要依赖触觉。触觉数据走 **485** 独立总线（关节走 CANFD），采集时不能从关节 CANFD 流里取。
- 实机 3 指手（拇指/食指/中指）每根手指末端都有触觉模块安装 frame（`LINK_*_FINGERTIP_L/R`），ROS2 侧按双手共 **6 路** 触觉通道配置。官方 05/06 文档的“单手 5 个”与实机 3 指手不一致，real2sim 以实机 URDF/ROS2 配置为准，并向厂商确认。
- 触觉通道在 `ros2_control` 中不是 joint，而是 `tactile_sensor` GPIO 的 9 个 state_interface；MuJoCo 仿真不模拟触觉（xacro 仅在 `mode=real` 下添加）。

## 2. 头部 Odin2 雷达相机模组

### 2.1 组成与连接

- 集成：双目 RGB 相机 + 激光雷达（DToF）+ IMU。
- 连接：千兆以太网。
- 部件：激光发射端（TX）、激光接收端（RX）、RGB 相机 ×2。

### 2.2 详细规格

| 分类 | 项目 | 参数 |
|---|---|---|
| 激光雷达 | 测距方式 | DToF |
| 激光雷达 | FOV | 120° H × 85° V |
| 激光雷达 | 分辨率 | 约 240 × 180 |
| 激光雷达 | 测距范围（Max） | 30m @ 10% 反射率（<500 lux）；60m @ 90% 反射率（<500 lux） |
| 激光雷达 | 测距范围（Min） | 0.2m |
| 激光雷达 | 帧率 | 10 fps |
| 激光雷达 | 测距精度 | ±3cm @ 1σ |
| 激光雷达 | 角分辨率 | 约 0.5° × 0.5° |
| 激光雷达 | 波长 | 940nm |
| 激光雷达 | 安全等级 | Class 1 人眼安全 |
| RGB 相机 | CMOS | SC132GS |
| RGB 相机 | FOV | 121° H × 90° V × 151° D |
| RGB 相机 | 分辨率 | 1280 × 1088 或 640 × 544 |
| RGB 相机 | 帧率 | 最大 30 fps |
| RGB 相机 | 曝光方式 | 全局曝光（Global Shutter） |
| RGB 相机 | 数量 | 2 |
| RGB 相机 | 基线（瞳距） | 约 51mm |
| 整机 | 点云 | 真彩 SLAM 点云 / 原始点云 |
| 整机 | IMU 帧率 | 350 fps |
| 整机 | 位姿输出帧率 | 最高 350 fps |
| 结构 | 尺寸（主机） | 96.59 × 61.34 × 67.3 mm |
| 结构 | 重量（含线材） | 约 350g |
| 结构 | 防护等级 | IP66 |
| 环境 | 工作温度 | -20 ~ +60℃ |
| 环境 | 存储温度 | -40 ~ 65℃，湿度 <85% RH |

### 2.3 坐标系

原文档定义了三套直角坐标系：

- **I**：IMU 坐标系
- **L**：雷达 / 点云坐标系
- **C**：相机坐标系

仿真中如果同时使用相机、LiDAR 和 IMU，必须分别建立这三个 frame，不能默认它们重合。

## 3. 躯干 IMU 模组参数

> 这一节对应配置清单中“IMU / 躯干中心”的独立 IMU 模组。Odin2 模组内部的 IMU 只给出了 350fps 的帧率，未在本页给出完整噪声参数。

### 3.1 姿态角

| 参数 | 子项 | 典型值 | 备注 |
|---|---|---|---|
| 横滚角 | 精度 | 0.05° | 1σ RMS，25℃测量，静态/无长时间加速 |
| 横滚角 | 量程 | ±180° | |
| 俯仰角 | 精度 | 0.05° | 1σ RMS，25℃测量，静态/无长时间加速 |
| 俯仰角 | 量程 | ±90° | |
| 无参考航向角 | 精度 | 0.2° | 1σ RMS，25℃测量，上电时航向默认为 0° |
| 无参考航向角 | 量程 | ±180° | |
| 磁参考航向角 | 精度 | 1° | 1σ RMS，需稳定磁场且磁传感器现场校准 |
| 磁参考航向角 | 量程 | ±180° | |
| 角度分辨率 | | 0.001° | 量程内可检测的最小变化 |

### 3.2 陀螺仪

| 参数 | 典型值 | 备注 |
|---|---|---|
| 量程 | ±450°/s | |
| 非线性度 | ±0.05% FS | |
| 噪声密度 | 0.015°/s/√Hz | |
| 零偏不稳定性 | 5°/h | Allan variance，1σ |
| 带宽（-3dB） | 50Hz | |
| 零点偏移 | ±0.5°/s | 1σ RMS |
| 零点温漂 | ±1°/s | 1σ RMS，-40~85℃ |

### 3.3 加速度计

| 参数 | 典型值 |
|---|---|
| 量程 | ±16g |
| 非线性度 | ±0.1% FS |
| 噪声密度 | 100µg/√Hz |
| 零偏不稳定性 | 0.035mg |
| 带宽（-3dB） | 50Hz |
| 零点偏移 | ±20mg |
| 零点温漂 | ±10mg |

### 3.4 磁传感器

| 参数 | 典型值 | 备注 |
|---|---|---|
| 量程 | ±8 Gauss | |
| 非线性度 | ±0.1% FS | FS = ±8G |
| 噪声 | 0.4mGauss | RMS |

### 3.5 物理与电气指标

| 参数 | 典型值 | 备注 |
|---|---|---|
| 输入电压 | 5VDC | 噪声 ≤30mV peak-peak |
| 功耗 | 190mW | @5V |
| 通信接口 | UART / USB | UART：YIS320-E11；USB：YIS320-E30 |
| 输出协议 | Yesense YIS protocol | 私有协议 |
| 输出频率 | 200Hz | 最高 400Hz |
| 尺寸 | 22.4 × 22.4 × 9.4 mm | |
| 重量 | 7.7g | ±1g |
| 外壳 | 铝合金 | |
| 工作温度 | -40 ~ 85℃ | |
| 存储温度 | -45 ~ 85℃ | 湿度 ≤65% |
| 抗冲击 | 2000g | |

## 4. 内参与外参

### 4.1 相机内参

获取方式：

1. 启动相机驱动后，`ros_driver/config` 目录下会生成 YAML 标定文件。
2. 或从 ROS 话题读取 `camera_info`：
   - `/manifold/ODIN2/device0/camera0/camera_info`
   - `/manifold/ODIN2/device0/camera1/camera_info`

YAML 中重点字段：

- `A11`、`A22`：焦距相关项
- `A12`：倾斜项
- `u0`、`v0`：主点
- 平移量单位：m
- 分辨率对应 key，例如 `cam_0_640_544` 表示左目 640×544 的内参

### 4.2 相机-雷达与左右相机外参

同一份 YAML 中查找：

| Key | 含义 |
|---|---|
| `Tcl_0` | Camera0（左目）到 LiDAR 的外参 |
| `Tcl_1` | Camera1（右目）到 LiDAR 的外参 |
| `T_cl_cr` | 左目相机到右目相机的外参 |
| `T_cr_cl` | 右目相机到左目相机的外参 |

### 4.3 IMU 到 LiDAR 的典型外参

文档给出的典型值（4×4 齐次矩阵，平移单位 m）：

```text
T_imu2lidar =
[ 0.9999543679, -0.0086157257,  0.0041269153, -0.0305398721,
  0.0086800624,  0.9998369581, -0.0158339418,  0.0234679052,
 -0.0039898215,  0.0158690412,  0.9998661185,  0.0333162287,
  0.0000000000,  0.0000000000,  0.0000000000,  1.0000000000 ]
```

方向定义：

```text
P_lidar = T_imu2lidar × P_imu
```

说明：该值不是逐模组标定值，而是标准值 + 在线估算；仿真中可作为初值，最终应以实机标定为准。

### 4.4 模组到机器人头部的安装外参

文档给出从雷达 IMU 到 `LINK_HEAD_YAW` 的标定参考：

```xml
<joint name="LINK_O2S_IMU_Joint" type="fixed">
  <origin xyz="0.051259 -0.02988 0.031395"
          rpy="0 0.13963 0" />
  <parent link="LINK_HEAD_YAW" />
  <child link="LINK_O2S_IMU" />
  <axis xyz="0 0 0" />
</joint>
```

注意：

- 这是 **IMU 安装外参**，不是相机或 LiDAR 的安装外参。
- 相机/LiDAR 相对模组的外参要从 `Tcl_0`、`Tcl_1`、`T_cl_cr` 获取。
- 文档说明实际 T800 URDF 后续可能更新，最终应以最新 URDF 和实机标定为准。

## 5. 灵巧手与触觉传感器（仅 PRO 版）

> 来源：[T800 开发文档 - 6. 灵巧手（仅 PRO 版支持）](https://engineai.com.cn/open/docs/t800/05/06?entry=docs)。开发版不支持灵巧手，也没有触觉传感器。

### 5.1 灵巧手本体参数

| 项目 | 参数 |
|---|---|
| 重量 | 单手 740g |
| 自由度 | 7（拇指 ×3、食指 ×2、中指 ×2） |
| 传动机构 | 行星关节直驱 |
| 关节角度 | 拇指关节 0/1/2：115° / 90° / 90°；食指关节 0/1：97° / 106°；中指关节 0/1：97° / 106° |
| 指尖重复定位精度 | ±0.05mm |
| 工作电压 | 24V |
| 静态电流 | 0.2A |
| 最大电流 | 3.5A |
| 通讯接口 | CANFD + 485（文档明确：关节 CANFD、触觉 485） |
| 工作温度 | -20 ~ +40℃ |

### 5.2 触觉传感器参数

> 2026-12-07 只读核查实机（`192.168.0.162` / `192.168.0.163`），未改动机器人文件、未动关节。实机配置来源：`~/eai_project/ros2_ws/install/t800pro/share/t800pro/urdf/ros2_control.urdf.xacro`（`tactile_sensor` GPIO）和 `engineai_control` 的 `hand_tactile_force_control` 节点。

#### 5.2.1 官方文档给出的参数

| 项目 | 参数 |
|---|---|
| 数量 | 文档标称单手 5 个触觉传感器（文档列为“阵列传感器”） |
| 感知范围 | 20g ~ 2500g（约 0.196N ~ 24.5N） |
| 通讯接口 | 485（关节走 CANFD） |
| 供电 | 随灵巧手 24V |

#### 5.2.2 实机 ROS2 配置（2026-12-07 只读核查）

| 项目 | 实机值 / 说明 |
|---|---|
| 触觉通道数 | 双手共 **6 路**，即每手 3 路（拇指、食指、中指各 1 个指尖模块）；与官方“单手 5 个”不一致，以实机配置为准 |
| 安装位置 | 每根手指末端，对应 URDF 固定 frame：`LINK_THUMB_FINGERTIP_*`、`LINK_INDEX_FINGERTIP_*`、`LINK_MIDDLE_FINGERTIP_*` |
| ROS2 接口 | `ros2_control` GPIO `tactile_sensor`，每路 9 个 state_interface：`total_force_tip_{i}`、`total_force_dx_{i}`、`total_force_dy_{i}`、`total_force_dz_{i}`、`magnitude_{i}`、`valid_{i}`、`azimuth_{i}`、`elevation_{i}`、`total_force_pad_{i}`，`i=0..5` |
| 数据话题 | `/tactile_data`（`std_msgs/Float64MultiArray`），由 `hand_tactile_force_control` 节点订阅 |
| 串口配置 | `tactile_enabled=true`；`tactile_serial_port_0=/dev/ttyACM0`、`tactile_serial_port_1=/dev/ttyACM1`。注意：当前 163 上 `/dev/ttyACM0` 已被 Yesense IMU（USB CDC ACM）占用，实际接线/端口需要上电后核对 |
| 仿真支持 | xacro 仅在 `mode=real` 下添加触觉 GPIO；MuJoCo / Isaac 仿真不模拟触觉 |
| 力控参数 | `hand_tactile_force_control` 支持 `handname:=RIGHT_HAND`、`kp_force:="[0.05, 0.05]"`、`f_des:="[1.0, 1.0]"`（单位按 N 理解）；启动时先采集无载 bias |
| 标定 | 节点启动时自动估计 force bias；bias 未完成前不能进入 PRECONTACT/PREGRASP。没有找到独立的触觉标定文件 |

#### 5.2.3 厂商触觉模块参考（BrainCo Revo 2 Touch）

> 实机 hand 工具链命名为 `revo2`（`run_revo2_hand.py`、`hand_tactile_force_control`），但 T800 手本体按官方文档是 3 指 7 自由度结构，不能直接把 Revo 2 五指参数当成 T800 五指；以下仅作为模块级参考。

| 项目 | 电容式模块 | 压阻式模块 |
|---|---|---|
| 每指通道 | 6 通道，输出三维力 + 接近信息 | 每指 9 个压力采样点（沿指尖到指根） |
| 量程 | 0 ~ 25N | 文档未给 |
| 力分辨率 | 0.1N | 文档未给 |
| 通信频率 | >50Hz | 文档未给 |
| 接近距离 | 0 ~ 1cm | — |
| 模块接口 | I2C（模块内部） | — |

来源：[BrainCo Revo 2 产品参数](https://www.brainco-hz.com/docs/revolimb-hand/revo2/parameters.html)、[Revo 2 产品手册 V2.1 第 5 节](https://cdn.shopify.com/s/files/1/0673/6848/5000/files/BrainCo_Bionic_Dexterous_Hand_Revo_2-Product-Manual-V2.1EN.pdf)。

#### 5.2.4 指尖安装偏移（来自实机 3 指手 URDF）

| 手 | 指尖 frame | 父 link | 固定偏移 xyz (m) |
|---|---|---|---|
| 左 | `LINK_THUMB_FINGERTIP_L` | `LINK_THUMB_TIP_L` | `0.046, -0.0005, 0.004` |
| 左 | `LINK_INDEX_FINGERTIP_L` | `LINK_INDEX_TIP_L` | `0.006, 0, -0.045` |
| 左 | `LINK_MIDDLE_FINGERTIP_L` | `LINK_MIDDLE_TIP_L` | `0.013, 0, -0.044` |
| 右 | `LINK_THUMB_FINGERTIP_R` | `LINK_THUMB_TIP_R` | `0.046, 0.0005, 0.004` |
| 右 | `LINK_INDEX_FINGERTIP_R` | `LINK_INDEX_TIP_R` | `0.006, 0, -0.045` |
| 右 | `LINK_MIDDLE_FINGERTIP_R` | `LINK_MIDDLE_TIP_R` | `0.013, 0, -0.044` |

换算、解读与待确认：

- 20g~2500g 约等于 **0.196N ~ 24.5N**（按 g = 9.81 m/s²），与 BrainCo 电容式 0~25N 量程吻合；仿真接触力上限可按 25N 建模。
- 官方文档的“5 个”可能对应 5 指 Revo 2 的规格；T800 实机是 3 指手，ROS2 配置和 URDF 都是 **每手 3 个指尖模块、双手 6 路**。real2sim 先按 6 路建模，后续用单指按压验证索引顺序。
- 6 个索引 `i=0..5` 到左右手/手指的对应关系，配置里没有显式写出；建议先假定 `0..2=左拇指/食指/中指，3..5=右拇指/食指/中指`，再逐指按压 `/tactile_data` 验证。
- `/tactile_data` 的数组长度、单位（N / rad）和 `tip/pad` 定义没有在可读配置中给出；上电运行 hand driver 后需要实测确认。当前实机未运行 hand driver，`/tactile_data` 不在 topic 列表中，因此本次没有实测采样率和数组顺序。
- 触觉 485 与关节 CANFD 是两路数据，real2sim 采集时需单独读取并单独处理时间戳。
- 本地 `t800pro_43dof` 文件夹只有 mesh、texture 和 `serial_t800pro.urdf`；URDF 里没有 `<sensor>`、`<gazebo>`、`tactile` 或 `FINGERTIP` frame，**不包含触觉传感器参数**。触觉配置在实机 `t800pro` ROS2 包和 `engineai_control` 中。

#### 5.2.5 实机驱动启动状态（2026-12-07）

- `ros2 pkg executables engineai_control` 中没有 `hand_driver`；文件系统搜索也没有该可执行文件，`run_revo2_hand.py` 里的 `ros2 run engineai_control hand_driver` 当前无法启动。
- 当前运行的 production 栈是 `/apps/engineai_robotics/_install/bin/src_executor t800pro`；其二进制里没有 `tactile` 相关代码，`/tactile_data` 和 `/hardware/tactile_data` 都没有发布者，`ros2 topic hz /tactile_data` 报未发布。
- 开发工作区 `~/eai_project/ros2_ws` 的 `engineai_sw/robot_manager` 二进制包含触觉驱动：`tactile_dev0/1`、`/dev/ttySER_A/B`、`/hardware/tactile_data`。但 `robot_manager` 是全身 manager，单独启动可能与 production `src_executor` 冲突并影响其他关节，因此在“其他关节不要动”的约束下没有启动。
- 2026-12-07 进一步在 `ROS_DOMAIN_ID=70`、`is_simulation:=true` 下启动开发版 `robot_manager`：`/hardware/tactile_data` 话题存在，但没有数据；日志显示 `RobotManager is running in SIMULATION mode`，未初始化 `tactile_dev0/1`。触觉设备初始化需要在 `is_simulation:=false`（real 模式），而该模式是全身 43 关节 manager，存在其他关节被使能的风险，未继续。
- 2026-12-07 在 `ROS_DOMAIN_ID=70`、`is_simulation:=false`（real 模式）短时启动：如果 production 仍占用电机总线，会报 `motor version get failed` / `bus not connected`；停掉 production 后，`robot_manager` 可正常进入 `REAL-HARDWARE mode`，使能 43 个电机，并创建 `/hardware/tactile_data`（`std_msgs/Float64MultiArray`）。
- 2026-12-07 干净 real 模式复测（停 production、无残留进程）：`/hardware/tactile_data` 话题存在，但 12 秒内没有数据；`/proc/<robot_manager pid>/fd` 里没有 `/dev/ttySER_A/B` 或 `/dev/ttyACM*` 打开；日志没有 `tactile_dev0/1` 初始化记录。说明当前镜像的 `robot_manager` 虽然带触觉字符串，但没有真正初始化触觉设备，话题是空壳。
- 2026-12-07 从遥控器进入 `joint_bridge` 后，production 的电机总线恢复 ready，`/hardware/joint_state` 有 43 维数据；这说明触觉缺失不是电机总线问题，而是触觉驱动/配置没有生效。
- 2026-12-07 对 `/dev/ttySER_A/B/C` 做只读 BrainCo Modbus 探测：三个端口都是 ENGINEAI PowerBoard 的 CDC ACM 接口（USB `2026:1002`），不是裸 RS485；在 460800/115200/921600/1000000/57600/9600 bps、ID 126/127 下均没有有效 Modbus 响应，返回 88~133 字节零帧（尾部 `68ff`），是 PowerBoard 自定义帧，不是 BrainCo Modbus。因此不能绕过 PowerBoard/`robot_manager` 直接用 BrainCo 寄存器表读触觉。
- 结论：当前镜像没有可用的触觉数据通路。`/hardware/tactile_data` 只是空话题；`hand_tactile_force_control` 订阅的 `/tactile_data` 也没有发布者。要实测触觉，需要 EngineAI 提供匹配当前 T800 镜像的独立 `hand_driver` / tactile 节点或启用 `tactile_dev0/1` 的配置，或用 BrainCo SDK + 独立的 485 适配器直接接灵巧手。

#### 5.2.6 触觉数据读取现状与待办（2026-12-07）

**已确认**

- 实机 ROS2 配置有 6 路触觉通道（每手 3 指各 1 个指尖模块），指尖 frame/偏移见 5.2.4。
- 官方/厂商参考量程 20g~2500g（约 0.2~24.5N），分辨率 0.1N，通信频率 >50Hz。
- production `src_executor` 不含触觉代码；dev `robot_manager` real 模式会创建 `/hardware/tactile_data`（`std_msgs/Float64MultiArray`），但不会打开 `/dev/ttySER_A/B`，也没有 `tactile_dev0/1` 初始化日志，话题无数据。
- `/dev/ttySER_A/B/C` 是 PowerBoard CDC（USB `2026:1002`），不是裸 RS485；在 460800/115200/921600/1000000/57600/9600 bps、ID 126/127 下均无有效 BrainCo Modbus 响应，返回 88~133 字节零帧（尾部 `68ff`）。
- 当前 162/163 没有插 USB-485 适配器；直接接灵巧手 485 需要拆机器人/改线，暂时不做。

**入口判断**

- `ros2_control.urdf.xacro` 定义了 `tactile_sensor` GPIO（6 路 × 9 个 state_interface），但当前 production `src_executor` 和 dev `robot_manager` 都没有使用它；`/hardware/tactile_data` 是 `robot_manager` 创建的空发布器，不代表正确入口。
- 触觉可能存在另一条启动入口：`ros2_control`（`engineai_hardware/EngineAISystemHardware` + `hands_io`/tactile broadcaster）或独立 `hand_driver`。不同入口的话题/接口不同：GPIO state_interface / `/tactile_data` / `/hardware/tactile_data`。
- 后续应确认：当前镜像是否安装了 `engineai_hardware`、`engineai_controllers`、`hand_driver`，以及是否有 launch 文件真正加载 `tactile_enabled` 和 `tactile_dev0/1`。

**仍缺失（后续读取触觉必须确认）**

| 项目 | 当前状态 | 获取方式 |
|---|---|---|
| 手型号/触觉协议 | 3 指 7 DOF，工具链命名为 `revo2`，但是否 BrainCo Revo2 Touch 兼容未确认 | 向 EngineAI 确认，或独立 485 适配器读 901/2000/4200 |
| 触觉点数量/位置 | 官方文档写单手 5 个；实机 ROS2 配置为每手 3 个指尖 | 厂商确认；单指按压验证 |
| 6 路索引映射 | 未确认 | 逐指按压 `/tactile_data`，或读 4250/4256/4262 |
| `/hardware/tactile_data` 数组布局 | 未确认（长度/单位/字段顺序/tip/pad） | 有数据后 echo + 单指按压 |
| 实际采样率/时间戳 | 未确认（厂商参考 >50Hz） | `ros2 topic hz` 或 SDK 采集 |
| 串口/波特率/协议 | 现有 PowerBoard CDC 不可用；独立 485 默认 460800，ID 126/127 | 独立 USB-485 适配器实测 |
| 标定/零漂 | 只有启动 bias；无独立标定文件 | 厂商流程；SDK `touch_sensor_calibrate` |
| 可用驱动 | 当前镜像无 `hand_driver`；`/hardware/tactile_data` 空壳 | EngineAI 提供 hand_driver/tactile node，或独立 485 + BrainCo SDK |

**后续可选方案**

1. 首选：向 EngineAI 索取与当前 T800 镜像匹配的 `hand_driver` / tactile 节点，或启用 `tactile_dev0/1` 的配置。
2. 次选：机器人允许拆线时，用独立 USB-RS485 适配器直接接灵巧手 485，运行 `brainco_tactile_read.py`（先 `--mode modbus` 验证，再 `--mode sdk` 解码）。
3. 若两者都不可行：real2sim 先用 6 路指尖 contact 代理，量程 0.2~25N、0.1N 量化、>50Hz 降采样 + 噪声/延迟。

### 5.3 手指关节（F17）参数

| 项目 | 参数 |
|---|---|
| 型号 | F17 |
| 重量 | 30g |
| 尺寸 | D19 L |
| 减速比 | 101 |
| 最大力矩 | 1 N·m |
| 最大转速 | 138 RPM |
| 最大线电流 | 0.9A |
| 通信控制频率 | 500Hz |
| 通信方式 | CANFD |
| 编码器 | 单圈磁编 |
| 防水等级 | IP40 |
| 工作电压 | 24V |
| 电机感知反馈 | 力矩、角度、角速度、温度 |
| 电机控制指令 | 力矩、角度、角速度、刚度、阻尼 |

> 注意：F17 的“力矩”是**电机反馈**（大概率由电流估算），不是独立扭矩传感器；整机配置清单里的扭矩传感器仍是“—”。用它做触觉代理时，real2sim **不需要额外的扭矩传感器参数**，但需要模拟这条反馈链路的量程、噪声、带宽、延迟和标定；从关节力矩反推接触力还需要手指 Jacobian、接触点和摩擦模型。

关节命名（用于对应 URDF，具体限位以 URDF 为准）：

- 左手：`LINK_THUMB_BASE_L` / `LINK_THUMB_MID_L` / `LINK_THUMB_TIP_L`、`LINK_INDEX_BASE_L` / `LINK_INDEX_TIP_L`、`LINK_MIDDLE_BASE_L` / `LINK_MIDDLE_TIP_L`，对应 `J20`~`J26`。
- 右手：同名 `_R` 连杆，对应 `J34`~`J40`。

#### 5.3.1 真机力矩反馈参数（2026-12-07 核查）

**是否有独立力矩传感器**

- 配置清单的“扭矩传感器 主要关节”为“—”；实机 `model_base` 日志对 LEFT_ARM / RIGHT_ARM / TORSO / HEAD / LEFT_LEG / RIGHT_LEG / LEFT_HAND / RIGHT_HAND 都打印 `dont have force-torque sensor`，说明没有独立 6 轴力/力矩传感器。
- Q 系列关节电机集成“力矩/电流传感器”和双编码器，官方给的是**力控精度 5%**，不是独立扭矩传感器的精度/噪声/带宽指标。
- F17 手指关节的“力矩”是电机反馈（大概率电流估算），不是独立扭矩传感器。

**Q 系列关节电机**

| 型号 | 最大力矩 (N·m) | 最高转速 (rpm) | 减速比 | 质量 (kg) | 力控精度 |
|---|---:|---:|---:|---:|---:|
| Q25H | 50 | 8400 | 25 | 0.5 | 5% |
| Q50H | 160 | 8000 | 25 | 0.95 | 5% |
| Q200H | 222 | 3200 | 14.45 | 1.65 | 5% |
| Q300H | 370 | 6000 | 24 | 2.1 | 5% |
| Q300H-L | 415 | 5800 | 24 | 2.6 | 5% |

来源：T800 开发文档 05/05。

**URDF effort 限值（T800 PRO 43 DoF）**

| 关节组 | effort (N·m) |
|---|---:|
| 髋俯仰 / 膝俯仰 | 415 |
| 髋横滚 | 370 |
| 髋偏航 / 腰偏航 | 222 |
| 肩 / 肘 / 踝 | 160 |
| 肘偏航 / 头 | 52 |
| 手腕 pitch / roll | 5 |
| 手指 F17 | 1.1（URDF）；官方 F17 表 1.0 |

> URDF 的 `effort` 是执行器上限，不是传感器量程；仿真里用它做力矩限幅。

**实机力矩反馈使用注意**

- 没有独立 F/T 传感器；关节力矩只能从电机反馈/电流估算获得，官方只给力控精度 5%，没有噪声、带宽、零偏、温漂参数。
- 手腕 `wrist_force_sensor.py` 检查 `/hardware/motor_state` 的 torque 索引 18/19/32/33（左右腕 pitch/roll），脚本阈值 ±100，单位需以 `MotorState` 实际定义为准。
- real2sim：用 URDF `effort` 做限幅；电机力矩作为观测时加 5% 量级噪声、量化、低通和延迟；不要把它当标定过的接触力。
- 手指力矩代理：F17 最大 1 N·m、500Hz、0.9A、减速比 101、单圈磁编；从关节力矩反推接触力还需要手指 Jacobian、接触点和摩擦模型。

### 5.4 触觉仿真的映射建议

| 仿真项 | 建议值 / 做法 |
|---|---|
| 触觉点数量 | 单手 3 个指尖 contact / force sensor（双手 6 个）；官方文档标称单手 5 个，以实机配置为准 |
| 量程 | 0.2N ~ 24.5N（对应 20g~2500g），可按厂商 0~25N |
| 分辨率 | 0.1N（厂商电容式模块） |
| 安装位置 | `LINK_THUMB_FINGERTIP_*`、`LINK_INDEX_FINGERTIP_*`、`LINK_MIDDLE_FINGERTIP_*`，偏移见 5.2.4 |
| 力分解 | 每路按 `total_force_tip/pad` + `dx/dy/dz` + `magnitude` + `azimuth/elevation` 建模；仿真用指尖 contact force 投影到指尖 frame |
| 关节自由度 | 7（拇指 3、食指 2、中指 2），关节限位从 URDF 读取 |
| 手指力矩上限 | 1 N·m（F17） |
| 控制频率 | 关节 500Hz（CANFD）；触觉模块 >50Hz，策略侧降采样，加量化/噪声/延迟 |
| 标定 | 启动时无载采集 force bias；仿真加零偏/漂移 |
| 数据接口 | 触觉 485 单独采集（ROS 话题 `/tactile_data`），注意与相机/关节的时间同步 |

## 6. 对 Isaac Sim 仿真的直接映射

### 6.1 头部双目

| 仿真项 | 建议值 / 做法 |
|---|---|
| 相机数量 | 2（左目、右目） |
| 分辨率 | 1280×1088 或 640×544 |
| 帧率 | 30 fps（最大） |
| FOV | 121° H × 90° V |
| 基线 | 约 51mm |
| 快门 | 全局曝光；仿真中如需运动模糊，单独评估 |
| 安装 | 挂在 `LINK_HEAD_YAW` 下，使用实机标定外参 |
| 内参 | 从 YAML 或 `camera_info` 读取，不要手填默认值 |
| 深度 | 双目深度或 depth annotator；近距离抓取优先用双目，不依赖 LiDAR |

> 之前的方案里曾建议 80mm 基线，按实机参数应改为 **约 51mm**。

> 2026-12-07 实机只读核查：Odin2 **没有直接的 depth image 话题**；`/manifold/ODIN2/device0/cloud/raw` 为 10 Hz、49,152 点，字段 `x/y/z/intensity/confidence/offset_time`，`frame_id=device0/lidar`；`/cloud/slam` 为 10 Hz、`x/y/z/rgb`；`camera0/1` 为 30 Hz、640×544，`camera_info` 为 equidistant，`fx≈232.56`、`fy≈232.55`、`cx≈322.97`、`cy≈258.27`。近距离深度需要双目 SGBM，或把 `cloud/raw` 转到相机系后投影；`cloud/render` 当前未发布。

### 6.2 头部 LiDAR

| 仿真项 | 建议值 / 做法 |
|---|---|
| 类型 | DToF / RTX LiDAR |
| FOV | 120° H × 85° V |
| 分辨率 | 约 240 × 180 |
| 帧率 | 10 fps |
| 量程 | 0.2m ~ 30m（10% 反射率）/ 60m（90% 反射率） |
| 精度 | ±3cm @ 1σ；仿真可加噪声 |
| 最小距离 | 0.2m |

注意：0.2m 最小距离意味着桌面抓取时桶/手可能进入 LiDAR 盲区，**近距离操作应以双目为主**，LiDAR 用于导航和远场。

### 6.3 IMU

| 仿真项 | 建议值 / 做法 |
|---|---|
| 躯干 IMU | 200Hz 输出，最高 400Hz；带宽 50Hz |
| 头部模组 IMU | 350fps；位姿输出最高 350fps |
| 噪声 | 陀螺 0.015°/s/√Hz；加速度计 100µg/√Hz |
| 零偏 | 陀螺零偏不稳定性 5°/h；加速度计 0.035mg |
| 安装 | 躯干中心；头部模组按 `LINK_O2S_IMU_Joint` 安装 |
| 仿真 | 加噪声/零偏/温漂；策略 50Hz 时降采样，注意时间戳对齐 |

### 6.4 触觉、扭矩、音频

- **触觉**：仅 PRO 版；官方文档标称单手 5 个，实机 ROS2 配置为双手共 6 路（每手 3 指各 1 个指尖模块），范围 20g~2500g（约 0.2~24.5N），分辨率 0.1N，485 接口，数据话题 `/tactile_data`。开发版无。仿真不模拟触觉，需要用 contact sensor 代理；详见第 5 节。
- **扭矩**：没有独立 6 轴 F/T 传感器；Q 系列关节电机集成力矩/电流传感器，官方力控精度 5%；F17 手指电机反馈力矩。仿真可用 URDF `effort` 限幅 + 电机力矩代理，按 5% 量级加噪声，不要当标定过的接触力；详见 5.3.1。
- **麦克风/扬声器**：环麦 ×4、扬声器 ×2；对当前“提桶跑路”任务不是必需，可后续用于语音指令。

## 7. 仿真搭建时需要补齐的信息

以下内容原文档没有给出，建议在建模/标定阶段补齐：

1. **相机完整内参**：`fx`、`fy`、`cx`、`cy`、畸变系数（按 1280×1088 和 640×544 分别获取）。
2. **相机到模组、相机到 LiDAR 的最终外参**：以实机 YAML 为准，文档只给了 key 名称。
3. **模组到 `LINK_HEAD_YAW` 的相机/LiDAR 外参**：文档只给了 IMU 的 `LINK_O2S_IMU_Joint`，相机和 LiDAR 需结合 `Tcl_*` 和最新 URDF 推导。
4. **LiDAR 噪声/丢点模型**：文档只给 ±3cm 精度，未给完整噪声模型。
5. **IMU 随机游走参数**：文档给了噪声密度和零偏不稳定性，但未给完整的 Allan 方差模型参数。
6. **力矩反馈剩余待确认项**：已确认没有独立 6 轴 F/T 传感器；Q 系列电机集成力矩/电流传感器（力控精度 5%），F17 手指电机反馈力矩。仍需确认：`MotorState.torque` 的单位/零偏/噪声/带宽、手腕扭矩阈值 ±100 的实际单位、以及 F17 力矩是否为电流估算。详见 5.3.1。
7. **触觉传感器剩余待确认项**：已定位到实机 `revo2` 工具链，模块参数参考 BrainCo Revo 2 Touch（0~25N、0.1N、>50Hz）；已确认实机 6 路、指尖安装 frame 和 9 个 state_interface。仍需确认：`i=0..5` 与左右手/手指的对应关系、`/tactile_data` 的数组长度/单位/字段顺序、实际串口与波特率（xacro 的 ttyACM0/1 与当前 IMU 端口冲突）、以及厂商标定流程。当前因需要拆机器人接线，独立 485 实测暂缓；详见 5.2.6。
8. **相机与 IMU 的硬件同步/时间戳机制**：影响多传感器融合和 VLA 数据采集。

## 8. 一句话总结

T800 头部是一套 **Odin2 双目 RGB + DToF LiDAR + IMU** 模组：双目 121°×90°、约 51mm 基线、最高 30fps；LiDAR 120°×85°、240×180、10fps、0.2m 起测；躯干另有 200Hz IMU。PRO 版灵巧手单手 7 自由度、740g；官方文档标称单手 5 个触觉传感器，实机 ROS2 配置为双手共 6 路指尖触觉（每手 3 指各 1 个，20g~2500g，0.1N 分辨率，485，话题 `/tactile_data`）。仿真中应优先用双目做近距离抓取，LiDAR 做导航，IMU 加噪声和零偏；不要默认有扭矩反馈，触觉仅 PRO 版可用且走独立 485 总线，仿真用接触力代理。**当前镜像的触觉数据通路尚未打通（`/hardware/tactile_data` 为空话题），real2sim 先用 6 路指尖 contact 代理；待 EngineAI 提供驱动或后续独立 485 实测后再替换。**
