# T800 Pro + table_3 视觉定位抓取场景 — 完全独立交付包

- 版本：2026-12-08
- 适用环境：Isaac Sim 6.0.1
- 入口场景：`vision_grasp_scene.usda`
- 包大小：约 95 MB（含 T800 Pro 网格、房间、灯光、桌子、相机标定数据）

这个包是**资产自包含**的：场景、机器人、房间、灯光、table_3、tag 贴图、打印文件、双目 rig、相机标定和实机感知参数都在包内，不依赖原来的 `real2sim` 目录。仍然需要本机安装 Isaac Sim 和对应的 Python 环境。

---

## 1. 场景介绍

- **机器人**：完整 T800 Pro，43 DoF，站姿；`LINK_BASE` 通过世界固定关节锚定在 `(-0.55, 0, 1.015)`，腿部关节启用。
- **相机**：Odin2 头部双目 rig，640×544 FishPoly 鱼眼；相机路径、内参、外参与实机标定一致。
- **桌子**：`table_3`，桌面 1500mm × 600mm，顶面高 0.80m；场景中为 kinematic，位姿可精确设置或随机化。
- **AprilTag**：四张 100mm `DICT_APRILTAG_16h5`，四个中心构成 0.40m 正方形，位于桌面近半段。
- **目标物**：未放置；可自行添加桶、方块等抓取目标。
- **用途**：RGB/深度采集、tag 检测、桌面 6D 位姿估计、抓取位姿和手眼关系开发。

预览：`previews/vision_grasp_scene.png`  
640 检测示例：`captures/left_tags.png`  
1280 检测示例（推荐）：`captures/left_tags_1280.png`

---

## 2. 包内结构

```text
vision_grasp_standalone/
├── README.md
├── vision_grasp_scene.usda              # 场景入口
├── vision_grasp/
│   ├── table_3_tagged.usda              # table_3 + 四张 tag 贴片
│   ├── apriltag_layout.json             # tag 布局、尺寸、T_table_board
│   ├── apriltag/tag16h5_id{0..3}.png    # 场景贴图
│   ├── build_apriltag_assets.py         # 重建贴图 + 布局
│   ├── make_print_tags.py               # 生成 A4 打印 PDF + CSV
│   ├── randomize_table_pose.py          # 随机桌位姿 + GT
│   ├── check_tags.py                    # 四 tag 检测
│   └── print/                           # 四个 1:1 tag PDF、1:10 布置图、CSV
├── stereo_vision/
│   ├── t800pro_odin2_stereo.usda/.usd   # 双目 rig 覆盖层
│   ├── stereo_config.json               # 仿真相机内参/外参/路径（包内相对路径）
│   ├── calibration.py                   # FishPoly -> OpenCV fisheye 拟合
│   ├── build_stereo_rig.py              # 重建 rig（使用包内标定和 URDF）
│   ├── check_stereo_rig.py              # rig 校验
│   ├── capture_stereo.py                # 双目采集 / SGBM 稠密深度
│   └── preview_scene.py                 # 第三人称预览
├── bucket_task_usd/                     # 机器人、房间、灯光、物理材质、旧桶
│   ├── t800pro/                         # T800 Pro 完整 43 DoF 资产
│   ├── bucket/                          # 旧桶资产（场景中 BucketMount 已停用）
│   ├── lighting/ceiling_spots.usda
│   ├── textures/floor_tile_70cm_3mm.png
│   └── bucket_task_scene_table.usda     # 已去掉旧 table_1 和 GLB 桶引用
├── table_3/
│   ├── table_3.usda
│   └── grasp_pose_080.json
├── ref_pictures/
│   └── ground_1.jpg                     # 舞台地毯贴图
├── t800_calib/t800_bucket_vision_v2/    # 相机标定真源
│   ├── factory_camera.yaml
│   ├── camera_base_extrinsic_validated.json
│   ├── head_chain.json
│   ├── head_pitch_calibration.json
│   └── bucket_config.json
├── robot_perception_20261127/           # 实机感知快照（只读参考）
│   ├── calibration/                     # 实机 tag/相机标定与感知代码
│   └── runtime/                         # camera_info + perception_runtime.yaml
├── t800pro_43dof/urdf/serial_t800pro.urdf  # 相机外参重建用 URDF
├── previews/vision_grasp_scene.png
├── captures/left_rgb.png, left_tags.png, left_rgb_1280.png, left_tags_1280.png
└── docs/HANDOFF.md, docs/t800_sensor_specs.md
```

### 没包含什么

- 旧 `table_1`（58MB）和 GLB 桶 `bucket_glb`（28MB）没有打包；包内的 `bucket_task_usd/bucket_task_scene_table.usda` 已删除对它们的引用，场景不依赖它们。
- 旧桶 `bucket_task_usd/bucket/bucket.usd` 仍然保留，但场景里 `BucketMount` 是 `active=false`；需要时可以自己启用或换成自己的目标物。
- MuJoCo、RL 训练、实机 ROS 运行环境不在包内。

---

## 3. 快速开始

以下命令假设当前目录是包根目录：

```bash
cd /path/to/vision_grasp_standalone
```

### 3.1 打开场景

在 Isaac Sim GUI 中打开：

```text
vision_grasp_scene.usda
```

### 3.2 头部双目采集（推荐 1280 做 tag 定位）

```bash
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python stereo_vision/capture_stereo.py \
  --headless --no-stereo \
  --width 1280 --height 1088 \
  --out captures
```

- 不传 `--scene` 时，脚本会从包根目录解析 `stereo_config.json` 里的 `vision_grasp_scene.usda`。
- `--no-stereo` 跳过 SGBM 稠密深度；需要深度时去掉。
- 640 实机流：去掉 `--width/--height`。640 下远端 tag 是临界尺寸，见第 7 节。

### 3.3 随机桌位姿

```bash
/home/aris/venvs/isaacsim/bin/python vision_grasp/randomize_table_pose.py --seed 0

OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python stereo_vision/capture_stereo.py \
  --headless --no-stereo \
  --width 1280 --height 1088 \
  --scene vision_grasp/vision_grasp_scene_random.usda \
  --out captures/random_0
```

生成：

- `vision_grasp/vision_grasp_scene_random.usda`
- `vision_grasp/table_random_pose.usda`
- `vision_grasp/table_pose_gt.json`

默认随机范围：`x ∈ [0.30, 0.60] m`、`y ∈ [-0.15, 0.15] m`、`yaw ∈ [-20°, 20°]`；可用 `--x/--y/--yaw-deg` 指定。

### 3.4 检查 tag

```bash
/home/aris/venvs/isaacsim/bin/python vision_grasp/check_tags.py \
  --image captures/left_rgb.png \
  --out captures/left_tags.png
```

### 3.5 重建贴图 / 打印文件

```bash
/home/aris/venvs/isaacsim/bin/python vision_grasp/build_apriltag_assets.py
/home/aris/venvs/isaacsim/bin/python vision_grasp/make_print_tags.py
```

### 3.6 重建双目 rig（可选）

```bash
/home/aris/venvs/isaacsim/bin/python stereo_vision/build_stereo_rig.py
```

包内的 `build_stereo_rig.py` 已改成使用包内的 `t800_calib/` 和 `t800pro_43dof/urdf/`，不需要原仓库。

---

## 4. Tag 布置

### 4.1 坐标系

以 `table_3` 桌面中心为原点：

- `+X`：远离机器人（桌子远端）
- `+Y`：机器人面向桌子时的左侧
- 桌面 1500mm × 600mm，顶面 `z = 0.80m`
- 仿真贴纸平面 `z = 0.8005m`

### 4.2 位置数据

| ID | 位置 | 中心 X (mm) | 中心 Y (mm) | 中心距近端边 | 中心距侧边 | yaw |
|---|---|---|---|---|---|---|
| 0 | 近端正角 | -600 | +200 | 150 mm | 100 mm | 0° |
| 1 | 近端负角 | -600 | -200 | 150 mm | 100 mm | 0° |
| 2 | 远端正角 | -200 | +200 | 550 mm | 100 mm | 0° |
| 3 | 远端负角 | -200 | -200 | 550 mm | 100 mm | 0° |

- 四中心构成 **400mm × 400mm 正方形**，正方形中心 `x = -400mm, y = 0`
- 贴片 133.3mm；中心距侧边 100mm，因此贴片外缘距桌侧边 **33.3mm**
- 近端贴片距近端桌边 83.3mm；远端贴片距近端桌边 483.3mm

### 4.3 Tag 规格与朝向

- 字典：`DICT_APRILTAG_16h5`，ID 0–3
- code **100.0mm**，白边 16.7mm，贴片 **133.3mm**
- **每张 tag 的上边缘朝 +Y**（机器人左侧），四张同向，`yaw = 0`

---

## 5. 打印与张贴

- `vision_grasp/print/tag16h5_id{0..3}_100mm.pdf`：A4，1:1 单张 tag
- `vision_grasp/print/table_3_tag_placement.pdf`：A4，1:10 布置图
- `vision_grasp/print/tag_positions.csv`：位置数据

打印设置：

1. 纸张 A4
2. 缩放 **100% / 实际尺寸**
3. 关闭 **适合页面 / Fit to page / 缩放至纸张**
4. 打印后量页面下方 **100mm 校验尺**，或量黑色 code 方块应为 **100.0mm**
5. 四角有裁切标记，贴片边界 133.3mm

张贴：

- 哑光白色贴纸；避免覆膜、亮胶带
- 不要裁掉白边，quiet zone 内保持干净
- 四张 tag 上边缘统一朝 +Y
- 建议先贴远端两张，再贴近端两张；用 400mm 方框确认正方形
- 贴完用机器人头部相机采一张 1280 图，跑 `check_tags.py` 确认四张都能检出

实机桌面高度不同时，修改：

- `vision_grasp/build_apriltag_assets.py` 的 `TABLE_TOP_Z_M` / `TAG_PLANE_Z_M`
- `vision_grasp/apriltag_layout.json` 的 `table_top_z_m` / `tag_plane_z_m` / `T_table_board`

---

## 6. 相机标定与感知数据

### 6.1 仿真相机

- `stereo_vision/stereo_config.json`
  - 640×544 与 1280×1088 的 fx/fy/cx/cy、opencv fisheye 系数
  - `T_head_cam`、左右目基线、相机 prim 路径
  - 包内路径已改为相对包根目录；`capture_stereo.py` 会按包根解析
- `stereo_vision/t800pro_odin2_stereo.usda/.usd`
  - Odin2 在 `LINK_HEAD_YAW` 下的安装位姿
  - 左/右目 `Camera_Left` / `Camera_Right`
  - dToF 深度探针 `Camera_LidarDepth`

### 6.2 实机标定真源

`t800_calib/t800_bucket_vision_v2/`：

| 文件 | 内容 |
|---|---|
| `factory_camera.yaml` | 工厂 Odin2 FishPoly 内参（640/1280 两套） |
| `camera_base_extrinsic_validated.json` | 验证后的 `T_head_cam` / base 外参 |
| `head_chain.json` | 头部 J41/J42 关节链 |
| `head_pitch_calibration.json` | J41 行程与 floor pitch 实测 |
| `bucket_config.json` | 实机抓取位姿、手部关节、摩擦参数 |

### 6.3 实机感知快照

`robot_perception_20261127/`（只读参考）：

- `calibration/t800_bucket_vision_v2/`：实机 tag 板布局、AprilTag PnP、相机节点代码
- `runtime/camera0_camera_info.yaml`、`camera1_camera_info.yaml`：实机 camera_info
- `runtime/perception_runtime.yaml`：实机感知运行参数

### 6.4 其他

- `t800pro_43dof/urdf/serial_t800pro.urdf`：重建相机外参用 URDF
- `docs/HANDOFF.md`：原项目交接文档（含坐标链、标定、深度链路、已知问题）
- `docs/t800_sensor_specs.md`：T800 传感器规格摘要

> 注意：`robot_perception_20261127/` 里是实机快照，路径和参数是按实机记录的，不要直接拿来覆盖仿真配置。

---

## 7. 场景与物理说明

- **全身站姿**：完整 43 DoF，腿部启用；`FixedBase` 锚定 `LINK_BASE`，不做平衡控制也能稳定站立。
- **固定基座 vs 浮动基座**：当前 fixed-base。如果以后训练浮动基座站立/行走，删除 `/World/RobotMount/Robot/joints/FixedBase` 并接平衡控制器；否则机器人会倒。
- **桌子**：kinematic，位姿精确；手是 dynamic，手-桌接触正常。
- **不要用 `physics:kinematicEnabled` 固定机器人基座**：会让整个 articulation 近似 kinematic，手-桌接触失效。
- **头部**：场景同时写了 `LINK_HEAD_YAW` 静态下俯（0.3686rad）和 `J41_HEAD_PITCH` drive target（21.12°）；静态采集用前者，物理播放用后者。
- **无目标物**：需要抓取时自行添加桶/方块，桌子保持 kinematic。

---

## 8. 校验结果

- **独立运行**：把整个包复制到 `/tmp/vision_grasp_standalone_test` 后，`UsdUtils.ComputeAllDependencies` 只报告 Isaac 自带的 `OmniPBR.mdl`（材质库，不是缺失文件），没有包外 layer/asset。
- **独立采集**：在 `/tmp` 包内直接运行 `capture_stereo.py`（不传 `--scene`，1280×1088），四张 tag 全部检出。
- **视觉**：
  - 640×544：近端 28–32px，远端 15–22px；多数帧四张全检出，个别帧远端会丢一张。
  - 1280×1088：近端 56–66px，远端 32–45px；四张稳定检出。
- **物理**：120 步后 `LINK_BASE (-0.55, 0, 1.015)`、`LINK_WAIST_YAW (-0.55, 0, 1.122)`、膝/踝/腕位置不变。
- **打印**：A4 595.276 × 841.89 pt；150 DPI 栅格化后 code 方块 99.9–100.1mm，解码 ID 0 正常。

---

## 9. 注意事项

1. **tag 定位建议用 1280×1088**。640 下远端两张是临界尺寸，个别帧会因 DLSS/抗锯齿模糊丢失一张。
2. **不要把远端 tag 放回 x=+0.60**。100mm 在 640 下远角只有约 12×6px，检测会失败；当前 `x=-0.20` 是实测位置。
3. **正方形只覆盖近半段**。远端位姿由刚体变换外推；如果远端精度要求高，把正方形向中心移或加第 5 张 tag。
4. **打印不要 fit-to-page**。单张 tag 是 1:1，布置图是 1:10；不要拿布置图量 tag。
5. **避免高光**。哑光贴纸，不要覆亮膜；quiet zone 内不要有胶带或黑色标记。
6. **实机桌面高度不同**时，同步改布局 JSON 和重建脚本里的 `TAG_PLANE_Z_M`。
7. **Isaac Sim 运行环境**：非沙箱运行，`multi_gpu=False`，渲染接 RTX 4080。
8. **包内没有旧 table_1 和 GLB 桶**：场景已去掉对应引用；需要桶时用 `bucket_task_usd/bucket/bucket.usd` 或自己的资产。
9. **实机感知快照只读**：`robot_perception_20261127/` 是实机记录，不要用它覆盖仿真 `stereo_config.json`。

---

## 10. 常用命令速查

```bash
cd /path/to/vision_grasp_standalone

# 1280 头部双目采集
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python stereo_vision/capture_stereo.py \
  --headless --no-stereo --width 1280 --height 1088 --out captures

# 640 实机流采集
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python stereo_vision/capture_stereo.py \
  --headless --no-stereo --out captures_640

# 随机桌位姿
/home/aris/venvs/isaacsim/bin/python vision_grasp/randomize_table_pose.py --seed 0

# 检查 tag
/home/aris/venvs/isaacsim/bin/python vision_grasp/check_tags.py \
  --image captures/left_rgb.png

# 重建 tag 贴图 / 打印文件
/home/aris/venvs/isaacsim/bin/python vision_grasp/build_apriltag_assets.py
/home/aris/venvs/isaacsim/bin/python vision_grasp/make_print_tags.py

# 重建双目 rig
/home/aris/venvs/isaacsim/bin/python stereo_vision/build_stereo_rig.py
```
