# T800 Pro 提桶跑路 Real2Sim 交接文档

- 更新时间：2026-11-27
- 工作目录：`/home/aris/grasp_bucket`
- 目的：让后续接手的 agent 在不重复摸索的前提下，快速了解现有资产、标定来源、脚本用法、已验证结论和未完成事项。
- 约束：机器人侧只读；本目录下除本文档外，场景/标定/脚本均可修改，但修改前先读对应文件。

---

## 1. 当前状态一句话

Isaac Sim 6.0.1 中的桌面提桶场景、T800 Pro 43DoF 机器人、带阻尼提手的桶、Odin2 双目 rig 均已搭好；相机已从 1280×1088 切换到实机真实流 640×544，并用工厂 FishPoly 内参重建、校验通过。已从实机只读导出感知标定与运行参数。抓取感知主链路已改为**双目 real2sim**：实机与仿共用“工厂 FishPoly → fisheye stereoRectify → 640×544 校正 → SGBM 稠密深度”，仿真对 GT 的误差在 1m 内 median≈2cm；dToF 降为远场/交叉校验（默认不导出）。当前范围：自动抓取暂不推进，桌面 tag 板暂不进仿真；GUI 黑屏已解决（显示器改接 RTX 4080，根因见第 8 节）；640 右目鱼眼黑角已修复（2026-12-02，单调约束拟合，见第 8 节）。

---

## 2. 目录与资产地图

```
/home/aris/grasp_bucket/
├── real2sim/
│   ├── HANDOFF.md                     # 本文档
│   ├── t800_sensor_specs.md           # T800 传感器规格摘要（官方文档整理）
│   ├── table_task_scene.usda          # ★新场景：去掉桶和旧桌，换成 table_2（倒T腿）
│   ├── table_3_scene.usda             # table_3 场景（四角圆柱腿）
│   ├── table_4_scene.usda             # table_4 场景（侧视不对称折叠腿）
│   ├── table_task_grasp_pose.usda     # 复制场景：下蹲+双手预抓取姿态演示
│   ├── bucket_task_usd/
│   │   ├── bucket_task_scene_table.usda   # ★当前主场景（桌面提桶）
│   │   ├── bucket_task_scene_edit.usd     # 主场景的底层包装：机器人/桶/灯光/旧地面
│   │   ├── bucket_task_scene.usd          # 早期场景，不使用
│   │   ├── bucket_task_scene_table_stereo.usda          # 主场景 + 相机 rig 的包装层
│   │   ├── bucket_task_scene_table_stereo_head_down.usda # 再叠加头部下俯 0.436rad 静态 pose，用于俯视采集
│   │   ├── t800pro/
│   │   │   ├── serial_t800pro.usd             # 基础机器人 USD 包装（引用配置与网格）
│   │   │   ├── serial_t800pro_locomotion.usda # 运动学/动力学变体
│   │   │   └── serial_t800pro_contact_grasp.usda # ★接触抓取变体（手部凸包碰撞代理）
│   │   ├── bucket/
│   │   │   ├── bucket.usd                     # 旧桶本体（视觉+基础碰撞）
│   │   │   ├── bucket_contact_grasp.usda      # 旧提手碰撞代理（11mm 套管+3mm 钢丝）
│   │   │   ├── bucket_handle_damped.usda      # 旧：桶身+可转动阻尼提手（已不被主场景引用）
│   │   │   ├── bucket_realistic.usd/.usda     # 更精细的桶资产，当前未使用
│   │   │   └── textures/
│   │   ├── bucket_glb/                         # ★主场景使用的 GLB 桶
│   │   │   ├── bucket_1_visual.usd             # 由 bucket_1.glb 转换的视觉（含 4K PBR 贴图）
│   │   │   ├── textures/                       # 视觉贴图（baseColor/metallicRoughness/normal）
│   │   │   └── bucket_1.usda                   # ★单个刚体 + CoACD 21 块凸包碰撞（提手焊死）
│   │   ├── lighting/
│   │   │   └── ceiling_spots.usda              # ★顶部 5×5 射灯矩阵（暖黄/白交替），关掉 Dome/Sun
│   │   ├── table/                              # 旧桌资产
│   │   └── textures/
│   │       ├── floor_tile_70cm.png             # 旧地砖贴图（5mm 黄铜缝）
│   │       └── floor_tile_70cm_3mm.png         # ★当前地砖贴图（ground_0.png + 3mm 灰缝）
│   ├── build_bucket_asset.py                   # ★GLB→USD 转换 + CoACD + 生成 bucket_1.usda
│   ├── build_floor_texture.py                  # ★生成 70cm 地砖 + 3mm 砖缝贴图
│   ├── build_scene_lights.py                   # ★生成 ceiling_spots.usda 射灯层

│   ├── table_2/
│   │   ├── table_2.usda                        # ★新桌子（1.5×0.6m，白色塑料+4cm 铝合金倒T腿，10kg）
│   │   ├── grasp_pose.json                     # 下蹲/抓取姿态关节目标（几何 nominal）
│   │   └── teleop_grasp_seed.json              # 键盘遥操作记录的桌面系抓取 seed
│   ├── table_3/
│   │   └── table_3.usda                        # table_2 同款桌面，四角 4cm 圆柱腿
│   ├── table_4/
│   │   ├── table_4.usda                        # table_2 同款桌面，侧视“长腿+1/2 斜撑”腿
│   │   └── teleop_grasp_seed.json              # 键盘遥操作记录的 table_4 抓取 seed
│   ├── table_1/
│   │   ├── table_1.usda                        # 旧桌子（GLB 转 USD，1m 原始高度）
│   │   ├── table_1_visual.usdc                 # 桌子视觉 mesh（约 35MB）
│   │   └── textures/
│   ├── stereo_vision/
│   │   ├── calibration.py                      # 解析工厂 FishPoly + 拟合 OpenCV fisheye
│   │   ├── build_stereo_rig.py                 # ★生成相机 rig 与 stereo_config.json
│   │   ├── check_stereo_rig.py                 # ★无 GUI 校验 rig（基线/光轴/内参）
│   │   ├── capture_stereo.py                   # ★双目 RGB/深度采集
│   │   ├── keyboard_grasp_teleop.py            # 关节滑块遥操作（UI 滑块，非键盘）
│   │   ├── geometric_nominal.py                # 几何 nominal 6D 抓取帧 + 全身 IK
│   │   ├── pose_grasp_scene.py                 # 下蹲+抓取姿态演示渲染
│   │   ├── preview_scene.py                    # 场景预览渲染
│   │   ├── stereo_config.json                  # ★相机 rig/内外参主配置
│   │   ├── t800pro_odin2_stereo.usda           # rig 覆盖层（sublayer 主场景）
│   │   └── t800pro_odin2_stereo.usd
│   ├── robot_perception_20261127/              # 实机只读采集快照（2026-11-27）
│   │   ├── calibration/                        # 从实机导出的标定与感知源码
│   │   ├── perception_source/                  # 预留空目录
│   │   └── runtime/                            # ★实机运行参数
│   │       ├── camera0_camera_info.yaml
│   │       ├── camera1_camera_info.yaml
│   │       └── perception_runtime.yaml
│   ├── mujoco_env/
│   │   ├── t800pro_bucket_left.py              # MuJoCo 提桶模型构建器
│   │   └── t800pro_bucket_left.xml             # 生成的 MJCF
│   ├── previews/                               # 场景/头部双目预览图
│   │   └── cloud_alignment_640/                # ★RGB+点云对齐证据（左右 overlay、cloud npy、meta）
│   ├── ref_pictures/                           # 地砖、桌子、桶参考图
│   ├── table_1.glb / bucket_1.glb              # 原始 GLB 资产
│   └── ...
├── t800_calib/t800_bucket_vision_v2/           # ★本地标定真源
│   ├── factory_camera.yaml                     # 工厂 Odin2 FishPoly，640/1280 两套
│   ├── camera_base_extrinsic_validated.json    # 验证后的 T_head_cam
│   ├── head_chain.json                         # 头部关节链（J41/J42）
│   ├── head_pitch_calibration.json             # J41 行程与 floor_pitch 实测
│   └── bucket_config.json                      # 抓取位姿/手部关节/摩擦
├── t800pro_43dof/                              # T800 Pro URDF + mesh + texture
│   └── urdf/serial_t800pro.urdf                # 相机安装 joint 的几何来源
├── engineai_robotics_native_sdk/               # 众擎原生 SDK（MuJoCo t800pro.xml 来源）
└── engineai_rl_lab/                            # 众擎 RL 框架（参考，不直接依赖）
```

---

## 3. 主场景 `bucket_task_scene_table.usda`

### 3.1 层级关系

- `bucket_task_scene_table.usda` → sublayer `bucket_task_scene_edit.usd` + `lighting/ceiling_spots.usda`
- `bucket_task_scene_edit.usd` → 引用 `t800pro/serial_t800pro.usd`、`bucket/bucket.usd`
- 主场景再覆盖：
  - 机器人改为 `t800pro/serial_t800pro_contact_grasp.usda`
  - 桶改为 `bucket_glb/bucket_1.usda`（GLB 桶，提手与桶身焊死）
  - 关闭 `DomeLight` / `SunLight`，照明改由射灯层提供
  - 机器人整体平移到 `(-0.55, 0, 1.015)`
  - 桶平移到 `(-0.05, 0, 0.7)`（桌面中心）
  - 增加桌子、房间、地砖、舞台、台阶、物理材质

### 3.2 空间与几何

| 对象 | 参数 |
|---|---|
| 房间 | 15m × 15m，地面 z=0 |
| 墙 | 4m 高，厚 0.1m，深红 `(0.25,0.02,0.025)`，roughness 0.85 |
| 地面 | 15×15m mesh，`textures/floor_tile_70cm_3mm.png`（`ground_0.png` 水磨石 + 3mm 抗锯齿灰缝），UV 21.4286 次 → 每块砖 0.7m |
| 桌子 | 原始 1m 高，场景缩放 0.7 → 桌面 z=0.7m；桌面碰撞 0.428×0.349m；中央圆柱立柱 r=0.021m |
| 机器人基座 | `(-0.55, 0, 1.015)`，面向 +X |
| 桶 | `(-0.05, 0, 0.7)`，桶身 0.28m 高、最大外径 0.284m，含竖起的提手总高 0.40m |
| 舞台 | 5×5m，高 0.4m，中心 `(4.95, -4.95)`，占 x=2.45..7.45、y=-7.45..-2.45（东南角） |
| 台阶 | 宽 0.35m、高 0.2m，位于舞台西侧 x=2.1..2.45 |
| 灯光 | 顶部 5×5 射灯矩阵（`lighting/ceiling_spots.usda`）：3m 间距、z=3.9m、65° 锥角、暖黄 `(1.0,0.72,0.42)` 与白 `(1.0,0.97,0.93)` 交替、5000lm + exposure 9（偏暗档）；DomeLight/SunLight 已 `active=false` |
| 旧 GroundPlane | 设为 invisible，仅保留物理碰撞面 |

### 3.3 物理材质（static / dynamic friction）

| 材质 | static | dynamic | 应用对象 |
|---|---|---|---|
| Floor | 0.8 | 0.7 | 地面 |
| StageCarpet | 0.9 | 0.8 | 舞台顶/侧壁/台阶 |
| RobotFoot | 0.9 | 0.8 | 左右脚底 |
| TableTop | 0.7 | 0.6 | 桌面上表面 |
| Pedestal | 0.5 | 0.4 | 桌柱 |
| BucketBody | 0.6 | 0.5 | 桶身 |
| GripRubber | 1.0 | 0.9 | 桶提手碰撞 |
| HandRubber | 1.0 | 0.9 | 手部 `carry_contact` 代理 |

> 新桶的碰撞摩擦写在资产内部（`/bucket/Looks/BucketBody`、`/bucket/Looks/GripRubber`，数值同表）；场景里的 `PhysicsMaterials` 继续给地面/桌子/机器人脚用。

### 3.4 桶与提手

- 主场景桶资产：`bucket_glb/bucket_1.usda`，视觉来自 `real2sim/bucket_1.glb`（4K PBR 贴图，5 万面）。
- 提手与桶身**故意焊死**（用户要求，降低抓取难度）：整个桶是**一个刚体**，mass 1.0kg（0.9 桶身 + 0.1 提手），COM `(0,0,0.10)`。
- 碰撞：CoACD 凸包分解出 21 块凸包（`physics:approximation=convexHull`，`visibility=invisible`）；底座 4 块凸包最低点对齐 z=0；提手抓握段用 GripRubber，其余用 BucketBody。
- 尺寸：桶身 0.28m 高，最大外径 0.284m，桶底约 0.22m；含竖起的提手总高 0.40m。
- 旧的 `bucket/bucket_handle_damped.usda`（可转动阻尼提手）保留但已不再被引用。
- 重新生成：`python build_bucket_asset.py`；加 `--convert` 会重跑 GLB→USD 转换（需 GPU）。

### 3.5 机器人抓取代理

`serial_t800pro_contact_grasp.usda` 在左右手各连杆（腕、拇指、食指、中指，共 8 个/手）上：
- 关闭原始 `collisions`
- 新增不可见 `carry_contact` 凸包 mesh，`contactOffset=0.001`、`restOffset=0`
- 右手代理由左手代理在 link 局部系沿 Y 轴镜像（`_L` 点集 y→-y），保证两侧碰撞一致
- 目的：让手部接触更真实，避免原始大球/粗糙碰撞把桶推开

### 3.6 场景资产生成脚本

| 脚本 | 作用 | 输出 |
|---|---|---|
| `build_bucket_asset.py` | GLB→USD（asset converter）+ 缩放居中 + CoACD 凸包 + 物理材质绑定 | `bucket_glb/bucket_1.usda` |
| `build_floor_texture.py` | `ref_pictures/ground_0.png` 2×2 镜像成无缝 + 3mm 抗锯齿砖缝 | `textures/floor_tile_70cm_3mm.png` |
| `build_scene_lights.py` | 5×5 射灯（3m 间距、z=3.9m、65°、暖黄/白交替）+ 关闭 Dome/Sun | `lighting/ceiling_spots.usda` |

注意事项：
- 地砖 UV 仍是 15m 上 21.4286 次（0.7m/砖），只换贴图不用改 UV；改砖尺寸要同步改 UV。
- USD 里没有 `UsdLux.SpotLight`，射灯用 `SphereLight` + `ShapingAPI`（`inputs:shaping:cone:angle`）。
- Kit 的亮度标定下 5000lm 直射在 3.9m 高几乎不可见，需要 `inputs:exposure`（9 偏暗 / 10 默认 / 11 明亮；当前用 9）。

### 3.7 新桌子场景 `table_task_scene.usda`

- 基于 `bucket_task_scene_table.usda` 叠加：旧 `Table` 与 `BucketMount` 设为 `active=false`，新增 `/World/Table2`（引用 `table_2/table_2.usda`），房间/机器人/灯光/地砖保持不变。
- 桌面：1.50m(X) × 0.60m(Y) × 0.02m(Z)，顶面 z=0.70m，白色塑料；长边沿 X，窄端朝向机器人（-X）。
- 摆放：`/World/Table2` 平移 `(0.45, 0, 0)`，桌面世界范围 x=-0.30..1.20、y=-0.30..0.30，近端与机器人包围盒间隙约 9cm。
- 桌腿：两端 x=±0.65m（距桌面端面 10cm）各一条倒 T 腿；竖梁 0.04×0.04×0.64m（z=0.04–0.68），底脚 0.04(X)×0.50(Y)×0.04m（沿 Y 横跨桌面宽度），铝合金。
- 物理：整张桌子是一个动态刚体，总质量 10kg（桌面 6kg + 每条腿 2kg，腿内按体积均分）；COM `(0,0,0.498351)`，diagonal inertia `(0.958731,3.557415,3.032382)` kg·m²；5 个 Cube 均带 `PhysicsCollisionAPI`。
- 预览：`cd stereo_vision && python preview_scene.py --headless --scene ../table_task_scene.usda --out ../previews/table_2_scene.png`。
- 注意：桌子是动态刚体；未接管机器人时直接播放物理，机器人会先失稳并可能推倒桌子。

### 3.7.1 抓取姿态演示 `table_task_grasp_pose.usda`

- `table_task_grasp_pose.usda`：`table_task_scene.usda` 的复制层，静态演示“下蹲 + 双手接近桌沿”；演示时桌子设为 kinematic，机器人基座 z 设为 0.784m。
- `stereo_vision/geometric_nominal.py`：按桌面边缘/法向/手模型构造 nominal 6D 位姿（左手掌心向上，右手用镜像 `R_R = M_y R M_y`），解全身 IK 后写 `table_2/grasp_pose.json`。
- `stereo_vision/pose_grasp_scene.py`：读取 `table_2/grasp_pose.json`，设置各关节 drive target，settle 180 帧后渲染。
- 预览：`previews/table_task_grasp_pose.png`（全身）、`previews/table_task_grasp_pose_close.png`（近端特写）、`previews/table_task_grasp_pose_side.png`（侧面看左手包住桌沿）。
- 姿态结果：基座 0.784m；髋 -42.5°、膝 86.6°、踝 -39°（限位）；掌心向上；左右对称。指尖 z：拇指 0.719（顶面 0.70 上方）、食指/中指 0.675（底面 0.68 下方），桌面夹在拇指和两指之间。settle 后左腕 `(-0.360, 0.2245, 0.716)`，右腕 `(-0.373, -0.236, 0.710)`。
- 注意：指根在 `x≈-0.25, z≈0.713`，仍在桌面 footprint 内；指根到指尖的连杆会穿过 2cm 桌板，所以静态演示不是无碰撞抓取。要稳定接触，建议加 1–2cm 抓取唇或让掌心倾斜 15–30°，让指根在桌沿外侧、指尖从下方进入。
- IK 耗时：腿 8.3ms + 左臂 6.5ms + 右臂 2.5ms ≈ **17.3ms/次**（几何 nominal + 右臂镜像初值；通用组合解约 0.13s）；完整预览约 10s 主要是 Isaac Sim 启动/渲染。
- 命令：`cd stereo_vision && OMNI_KIT_ACCEPT_EULA=YES python pose_grasp_scene.py --headless`。

### 3.7.2 关节滑块遥操作与抓取 seed 记录

- `stereo_vision/keyboard_grasp_teleop.py`（文件名保留，内容已改为滑块）默认打开 **`table_4_scene.usda`**，从 `table_2/grasp_pose.json` 的几何 nominal 下蹲位开始；桌子设为 kinematic，腿保持 nominal 下蹲。
- 只控制上半身：窗口只有 **Waist/head、左臂（7）、左手（7）** 三组滑块；腿保持 nominal 下蹲，不暴露滑块。
- 右侧完全镜像：每帧按 `ARM_MIRROR/HAND_MIRROR` 符号把左臂/左手写到右臂/右手（`mirror_left_to_right`），只需操作左侧。
- 滑块通过 `isaacsim.core.experimental.prims.Articulation` 的 `set_dof_positions()`（弧度、每帧 teleport，锚点 `/World/RobotMount/Robot/LINK_BASE`）驱动；同时仍写 USD drive target 作为回退。Z/X、O/L/P 等按键冲突问题随之消失。
- 三个按钮：**Record seed**（记录当前镜像后的姿态）、**Reset nominal**（恢复几何 nominal）、**Zero arms/hands**（左臂/左手归零，右侧同步镜像）。
- Record seed 记录当前 **桌面系** 的左右腕位姿 + 手关节角 + 指尖位置，写到 `table_4/teleop_grasp_seed.json`；训练时用 `T_world_table @ T_table_wrist` 还原。
- 记录的是 `/World/Table2` 根坐标系；桌子随机化时保持该相对变换即可。`--headless --test-save` 仍可无 UI 验证记录路径。

### 3.7.3 手-桌碰撞与弯腰

- 手部碰撞网格左右对称存在（8 个/手）：`LINK_WRIST_ROLL / THUMB_BASE/MID/TIP / INDEX_BASE/TIP / MIDDLE_BASE/TIP` 下的 `carry_contact` 均为 `convexHull`、`collisionEnabled=True`、不可见，尺寸取自对应 visual mesh；右手代理是左手代理在 link 局部系沿 **Y 轴镜像**（`_L` 点集 y→-y），左右 world AABB 完全对称。物理材质在场景层统一绑定 `HandRubber`（static 1.0 / dynamic 0.9）。
- 该资产同时把两侧手部原有的 `collisions` 置 `active=false`（右腕原来只剩一个大球，现已被代理替换）。
- 穿模原因：遥操作/预览同时把 **机器人基座和桌子设为 kinematic**；kinematic-kinematic 不产生接触，所以手会穿桌。
- 正确修法：
  - 训练/正式仿真用 **fixed-base articulation**（Isaac Lab `fix_root_link=True`），手是 dynamic、桌子 kinematic，碰撞正常；
  - 或临时把桌子设为 dynamic（加 damping/friction），让 kinematic 手和 dynamic 桌碰撞；但桌子可能被推动，不适合作为固定抓取基准。
  - 遥操作里的 `--heavy-table` 只把桌子设为 dynamic、mass=1e5、inertia×1e4、damping=100，让桌子有接触反力；**kinematic 手不会被接触挡住，仍会穿模**，所以它不能解决碰撞。**训练时也不要使用**：训练桌子必须是 10kg 可抬。
  - 不要用“`LINK_BASE` 设 `physics:kinematicEnabled=True`”来当固定基座；它会让整个 articulation 近似 kinematic。
- 弯腰：当前 URDF 只有 `J12_TORSO_YAW`（yaw），**没有 waist pitch/roll**。要加弯腰只有两条路：
  1. 在 `LINK_WAIST_YAW` 和躯干之间加一个虚拟 pitch 关节（改 URDF/USD、actuator、IK、观测/动作、遥操作）；如果真实 T800 Pro 没有这个 DoF，则不可 sim2real；
  2. 用浮动基座 + 髋/踝整体前倾（hip lean）来做“弯腰”，需要全身平衡控制，不是固定基座能完成的。
- 影响：弯腰能降低下蹲深度、减少膝盖前移和撞桌腿，但会把 CoM 前移（踝/髋力矩增大、支撑裕度下降）、让躯干/头/手臂更靠近桌面（碰撞和相机视角变化），并改变臂基座和可达空间；加 DoF 后所有 IK/策略/标定 seed 都要重做。
- **弯腰 vs 髋 pitch 不等效**：固定基座下 hip pitch 只动腿，躯干不动；浮动基座 + 双脚固定时 hip lean 才会让骨盆/躯干整体前倾，但 CoM、踝/膝力矩、脚底压力和碰撞与 waist pitch 不同。真实机器人若没有 waist pitch，只能用 hip lean 近似，不能当成同一个关节。

### 3.7.4 桌腿形状变体 table_3 / table_4

- `table_2/table_2.usda`：已恢复原倒 T 腿（4cm 竖梁 + 0.04×0.50×0.04 底脚），10kg，COM `(0,0,0.498351)`，I `(0.958731,3.557415,3.032382)`。
- `table_3/table_3.usda`：同款桌面/材质/总质量；四角 4cm 直径圆柱腿，每条 1kg；COM `(0,0,0.55)`，I `(0.878733,3.263733,3.2458)`；场景 `table_3_scene.usda`。
- `table_4/table_4.usda`：同款桌面/材质/总质量；每端一条长腿 + 一条从长腿 1/2 高度接出的斜腿，两根都落地；**两端方向一致、不镜像**；4cm 方条，每端 2kg；COM `(0,-0.032820,0.523743)`，I `(0.811581,3.355582,3.087066)`；场景 `table_4_scene.usda`。
- 预览：`previews/table_2_scene.png`、`previews/table_3_scene.png`、`previews/table_4_scene.png`、`previews/table_4_legs_side.png`。

---

## 4. Odin2 双目 rig 与标定

### 4.1 坐标链

```
LINK_HEAD_YAW
└── LINK_O2S_IMU            (URDF: xyz 0.051259 -0.02988 0.031395, rpy 0 0.13963 0)
    ├── LINK_O2S_LEFT_RGB   (T_head_cam，来自验证外参)
    │   └── Camera_Left
    ├── LINK_O2S_RIGHT_RGB  (T_head_cam @ T_cl_cr)
    │   └── Camera_Right
    └── LINK_O2S_LIDAR      (T_head_cam_left @ Tcl_0，x前/y左/z上)
        └── DepthProbe/Camera_LidarDepth   (960×720 等距鱼眼深度探针)
```

- 左相机 `T_head_cam` 平移：`(0.103789, 0.033542, 0.072149)` m
- 右相机平移：`(0.107376, -0.016979, 0.071766)` m
- 雷达平移：`(0.090097, 0.017654, 0.049868)` m
- 基线：`0.050649 m`
- 外参真源：`t800_calib/t800_bucket_vision_v2/camera_base_extrinsic_validated.json`
- 右目外参：用工厂 `T_cl_cr`（基线 0.050582m，接近实测 0.050649m）
- 相机是 ROS optical 坐标（x 右、y 下、z 前）；USD Camera 已绕 X 旋转 180°。

### 4.2 内参：实机流是 640×544

实机驱动发布 640×544 MJPEG，因此 sim 主配置已切到 640：

| 项 | 左目 | 右目 |
|---|---|---|
| fx, fy | 234.505, 234.505 | 235.298, 235.298 |
| cx, cy | 322.970, 258.273 | 316.310, 266.945 |
| k1 | -0.093464 | -0.153493 |
| k2 | 0.269482 | 0.400265 |
| k3 | 0.192864 | 0.093334 |
| k4 | -0.100879 | -0.078829 |
| FishPoly 拟合 RMS | 0.221 px | 0.405 px |
| 拟合最大误差 | 0.861 px | 1.765 px |

- 模型：工厂 FishPoly → 拟合为 OpenCV fisheye（`opencvFisheye`）。
- 拟合在 `calibration.py:MONOTONIC_ANGLE_DEG=85°` 内强制径向多项式单调，避免 RTX 反解畸变时在图像角点落到折叠分支（右目黑角根因，见第 8 节）。两目都走这一约束；左目数值变化很小，右目 RMS 从 0.08px 增到 0.41px，最大误差 1.77px 集中在最外角。
- `factory_camera.yaml` 同时保留 `cam_*_1280_1088`，作为 alternate；`stereo_config.json` 中有 `alternate_resolution_1280x1088`。
- 水平 aperture 固定 20.955mm；640 时 focal≈7.677mm（左）/7.703mm（右）。
- 裁剪 0.05–100m；采集时 `fStop=0` 关 DOF。
- **重要区分**：实机 `camera_info` 的 `distortion_model=equidistant` + `D` 是驱动近似；实机感知节点和 sim 都用工厂 FishPoly。不要拿 `D` 当 FishPoly 系数。

### 4.3 相关脚本

| 脚本 | 用途 | 命令 |
|---|---|---|
| `calibration.py` | 解析工厂标定，默认 640×544 | 被其他脚本 import |
| `build_stereo_rig.py` | 生成 rig USD + `stereo_config.json` | `python build_stereo_rig.py` |
| `check_stereo_rig.py` | 校验分辨率/基线/光轴/内参 | `python check_stereo_rig.py` |
| `capture_stereo.py` | 双目采集 + 校正/SGBM 稠密深度（默认）；dToF 需 `--lidar-cloud` | `python capture_stereo.py --headless` |
| `preview_scene.py` | 场景第三人称预览 | `python preview_scene.py --headless` |

运行 Python：`/home/aris/venvs/isaacsim/bin/python`

已校验结果：
- `check_stereo_rig.py` → `PASS`
- 基线 0.050650m；左右光轴 dot=0.999995；相机前向对世界 +X dot=0.977465
- `capture_stereo.py --headless` → 左/右 RGB `(544,640,3)`、深度 `(544,640)`

rig 生成细节：
- `build_stereo_rig.py` 的 `SCENE` 当前指向 `bucket_task_usd/bucket_task_scene_table.usda`；换场景需改这里再重建。
- `.usda` 是带 sublayer 的覆盖层，`.usd` 是二进制覆盖层；不要用 `stage.Export()` 展开，否则会把机器人和场景打进 rig。
- `stereo_config.json` 由 `build_stereo_rig.py` 全量重写，手改会在下次重建时丢失。

俯视采集：
- 直接打开主场景时机器人是站立中性位，头部只前倾约 12°，桌面和桶落在画幅底缘。
- `bucket_task_scene_table_stereo_head_down.usda` 会给 `LINK_HEAD_YAW` 叠加 0.436rad 下俯，640 采集已验证能把桌子+桶放到画面中央：

```bash
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python capture_stereo.py \
  --headless \
  --scene /home/aris/grasp_bucket/real2sim/bucket_task_usd/bucket_task_scene_table_stereo_head_down.usda \
  --out captures/head_down_640
```

- 该包装层是静态 pose；遥操作脚本里则是通过 `J41_HEAD_PITCH=0.4rad` 驱动关节。

### 4.4 运行环境注意

- **Isaac Sim 必须绕过 agent 沙箱运行**。沙箱内会报 `GPU Foundation: Failed to create any GPU devices`；非沙箱正常。
- 混合 GPU（RTX 4080 + RTX 2080 Ti）时必须 `multi_gpu=False`。
- **GUI 必须跑在接显示器的 GPU 上**：本机显示器接 RTX 4080（GPU0）。RTX 2080 Ti 是 Turing，低于 Isaac Sim 6.0 最低要求（Ampere / RTX 4080），在其上渲染 RGB 全黑（深度正常），详见第 8 节。headless 采集默认就在 4080 上。
- 默认 `SimulationApp` 会用 `isaacsim.exp.base.python.kit`（headless）；GUI 遥操作脚本会显式指定 `isaacsim.exp.full.kit`。
- 采集默认隐藏头部外壳 `LINK_HEAD_YAW/visuals|collisions`、`LINK_HEAD_PITCH/visuals|collisions`，否则相机会在头壳内部看到遮挡。

### 4.5 Odin2 dToF 点云（远场/交叉校验，默认不导出）

> 2026-12-02 起抓取感知的主输入是第 4.6 节的双目稠密深度；本节保留用于远场、导航和与实机 `cloud/raw` 的交叉校验，`capture_stereo.py` 默认不再生成。

#### 外参

- 工厂 `Tcl_0`/`Tcl_1` 的方向是 **camera ← lidar**：`p_cam = Tcl @ p_lidar`。
- 两条链 `T_head_cam_left @ Tcl_0` 与 `T_head_cam_right @ Tcl_1` 完全一致，最大差 `8.4e-10`。
- 雷达在头部坐标：`(0.090097, 0.017654, 0.049868)` m。
- 雷达坐标系：`x 前 / y 左 / z 上`，与实机 `cloud/raw` 的 `frame_id=lidar` 一致。
- rig 新增 `LINK_O2S_LIDAR` 和 `LINK_O2S_LIDAR/DepthProbe/Camera_LidarDepth`。

#### 实机 dToF 布局

| 项 | 值 |
|---|---|
| 分辨率 | 256×192（2026-12-02 实测修正，原文档写 240×180） |
| FOV | 约 130.4°H × 89.3°V（实测线性角度网格，拟合残差 < 0.5°） |
| 帧率 | 10Hz |
| 量程 | 0.2–30m |
| 输出 | `sensor_msgs/PointCloud2`，xyz float32，lidar 系 |

#### sim 实现

- 在雷达位姿放一个 960×720、`f=400px`、k=0 的等距鱼眼深度探针，覆盖 137.5°×103°（比实测 FOV 留余量）。
- 按 256×192 的角度网格（方位 ±65.2°、俯仰 ±44.65°，行优先、俯仰从高到低）从探针深度重采样。
- 输出到 lidar 系，可选高斯测距噪声 `--lidar-noise-m`。
- 这是“雷达位姿深度重采样”，不是 RTX LiDAR 模型；默认没有反射率、丢点和真实 dToF 噪声。

#### 输出

| 文件 | 说明 |
|---|---|
| `odin2_cloud_raw.npy` | `(N,3)` float32，lidar 系，等价实机 cloud/raw 的有效点 |
| `odin2_cloud_raw_organized.npy` | `(192,256,3)` float32，NaN 表示无效 |
| `lidar_probe_depth.npy` | 探针原始 z-depth `(720,960)` |
| `left_cloud_overlay.png` / `right_cloud_overlay.png` | 点云按距离着色重投影到双目 RGB |
| `stereo_meta.json` | `lidar` 段记录外参、网格、点数、重投影残差 |

#### 已验证结果（2026-12-02 新网格，低头 0.436rad）

- 有效点 46,412 / 49,152。
- 左目重投影深度残差：median 3.38mm，p90 15.1mm。
- 右目重投影深度残差：median 3.47mm，p90 15.8mm。
- 残差主要来自雷达-相机 1.5cm 杠杆臂、边缘遮挡和最近邻重采样。
- 证据保存在 `previews/real2sim_check_20261202/sim_aligned/`。

#### 命令

```bash
# 需要 dToF 时显式开启（默认只跑双目稠密深度）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python capture_stereo.py \
  --headless --lidar-cloud \
  --scene ../bucket_task_usd/bucket_task_scene_table_stereo_head_down.usda \
  --out captures/head_down_640

# 加 3cm 测距噪声
... capture_stereo.py --headless --lidar-cloud --lidar-noise-m 0.03
```

`check_stereo_rig.py` 现在也会校验雷达链、探针分辨率、探针光轴与左目一致性。

### 4.6 双目稠密深度（real2sim 主链路）

实机当前 launch 是 `send_rectify=false`，没有可直接用的 `camera0/rect` 或 depth 图；因此在**本地对原始鱼眼帧做校正**，仿真走完全相同的代码路径，避免依赖机器人侧节点。

#### 流水线

1. 内参：工厂 FishPoly 拟合的 OpenCV fisheye（左/右 k1–k4，见 4.2）；外参：工厂 `T_cl_cr`（cam0 ← cam1）。
2. `cv2.stereoRectify`（零畸变、`CALIB_ZERO_DISPARITY`）求 `R1/R2`，再用 `cv2.fisheye.initUndistortRectifyMap` 生成 **640×544 校正图**；左右共享针孔内参 `f=234.5px`、`cx,cy=322.97,258.27`，基线 `B=50.6mm`。`f` 取左目鱼眼焦距，中心角分辨率不变、无黑边。
3. `cv2.StereoSGBM`：`numDisparities=96, blockSize=5, P1=8b², P2=32b², disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, mode=SGBM_3WAY`。
4. `z = f·B/d` → 校正左目系点云；仿真把渲染 GT 深度用同一张左目 remap（最近邻）搬到校正视图，算逐像素误差。

#### 结果（2026-12-02，低头 0.436rad，单调约束拟合后）

| 指标 | 实机 | 仿真 |
|---|---|---|
| 有效视差覆盖率 | 61.4% | 81.6% |
| 深度 p5/p50/p95 | 0.61 / 1.53 / 4.52 m | 0.71 / 2.38 / 7.31 m |
| 有效点云 | 213,893 | 284,040 |

- 仿真 vs GT（按 GT 深度分箱）：<0.6m 中位 1.4cm、0.6–1m 2.4cm、1–1.5m 3.9cm、1.5–2.5m 6.2cm、2.5–4m 14cm；4m 以上中位约 0.77m。
- 抓取区（桶面 0.5–0.8m）误差约 1–2cm；远场交给 dToF。
- 实机与 dToF 交叉核对：0.3–0.8m 中位 7.0cm、0.8–1.5m 7.9cm、1.5–2.5m 14cm。差异来自低纹理地砖的 SGBM 亚像素抖动 + dToF 角度量化/外参噪声，形状与桶沿/桌沿一致。
- 证据：修复后复测产物在 `stereo_vision/captures/corner_fix_640/` 与 `ref_real_20261202/stereo_corner_fix/`；修复前的对比图和 GT 误差热图仍保留在 `previews/real2sim_check_20261202/stereo_dense/`。

#### 官方 rectify 对照（2026-12-02）

- 机器人驱动是 `odin_ros_driver_rev1 3.4.0`（`/home/ubuntu/odin_latest`），**没有文档里的 `depth_pointcloud`**；`camera_info` 始终是原始内参（D 非零、P=K），不随 rectify 变化。
- `send_rectify` 可热切换，无需重启驱动：

```bash
ros2 service call /manifold/postprocess/set_post_process_config \
  odin_ros_driver_rev1/srv/SetPostProcessConfig \
  "{send_image_raw: -1, send_image2_raw: -1, send_cloud_render: -1,
    send_undistort: -1, send_rectify: 1, send_opencv_undistort: -1}"
```

- 实测输出 `camera0/1/rect` 为 **640×544 bgr8**，左右帧时间戳差 <2µs；采完已恢复 `send_rectify=false`。
- 官方 rect 与本地 rect 是相似变换：scale 1.0153、roll -0.11°、平移 (-7.5, +9.4)px（SIFT+RANSAC 1.5px，内点 104/354），据此推导官方 `f≈237.7px`、`cx≈320.4`、`cy≈271.6`。
- 对官方 rect 跑同一套 SGBM：覆盖率 53.5%（numDisparities=128），与 dToF 的 0.3–0.8m / 0.8–1.5m 中位差 7.0cm / 7.9cm，与本地 rect 的 7.0cm / 7.9cm 一致。说明两条校正链路一致，近场剩余差异来自成像和 dToF，不是标定。
- 证据：`ref_real_20261202/rect_official/`（原始 bin、校正图、视差、深度、`meta.json`、与本地 rect 的对比图）。
- 结论：这台 3.4.0 机器**拿不到官方双目视差点云**；需要时只能升级驱动，或继续用本地 SGBM。

#### 输出（`capture_stereo.py` 默认生成）

| 文件 | 说明 |
|---|---|
| `left_rect.png` / `right_rect.png` | 640×544 校正双目图 |
| `disparity.npy` | SGBM 视差 float32，NaN=无效 |
| `stereo_depth.npy` | 校正左目系 z-depth，NaN=无效 |
| `left_rect_gt_depth.npy` | 仿真 GT 深度搬到校正视图（仅仿真） |
| `stereo_depth_vis.png` / `stereo_depth_overlay.png` | 深度伪彩 / 叠在校正 RGB 上 |
| `stereo_cloud.npy` | `(N,3)` 校正左目光学系点云 |
| `stereo_meta.json` | `stereo` 段：校正参数、覆盖率、深度分位、对 GT 误差 |

#### 命令

```bash
# 仿真：采集 + 校正 + SGBM + 对 GT 评估
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python capture_stereo.py \
  --headless \
  --scene ../bucket_task_usd/bucket_task_scene_table_stereo_head_down.usda \
  --out captures/head_down_640_stereo

# 实机原始帧离线跑同一套（不需要机器人/ROS）
/home/aris/venvs/isaacsim/bin/python capture_stereo.py \
  --images ../ref_real_20261202/cam0.jpg ../ref_real_20261202/cam1.jpg \
  --out ../ref_real_20261202/stereo \
  --ref-cloud ../ref_real_20261202/cloud_raw.npy
```

- `--rect-focal` 可改校正焦距；默认 `234.2px`。
- `--ref-cloud` 可选，把 dToF 投到校正视图做交叉核对。
- 实机若要直采 rect 话题，需要 launch 打开 `send_rectify`；目前没必要，本地校正和 sim 完全同源。

### 4.7 深度图 vs 点云：抓取、获取成本与训练开销

#### 结论

- **同源时信息等价**：深度图和点云只是表示不同，点云 = 深度图按内参反投影；不要指望点云带来额外精度。
- 抓取建议：**深度图 ROI 做策略/检测输入，ROI 点云做几何精修和碰撞检查**。
- 桶提手约 11mm，在 0.5–0.8m 只占几个像素，SGBM 的 `blockSize=5` 平滑会吃掉；提手检测优先用 RGB，深度/点云只负责 3D 定位。

#### 抓取任务上的优缺点

| | 深度图（2.5D） | 双目点云（3D） |
|---|---|---|
| 信息 | 每像素一个 z，规则网格 | 显式 xyz，可带 rgb/intensity |
| 优势 | 2D ROI 裁剪方便；邻域一致，法向/平面/圆拟合稳定；CNN 输入便宜；与 RGB 像素对齐，可“先检测提手再取深度” | 直接算提手轴向、夹爪宽度、接近方向；可做碰撞/可达性检查；支持点云网络和几何抓取规划；多视角融合 |
| 劣势 | 只有前表面，遮挡即空洞；细提手易被平滑；需额外估法向 | 无序、内存大；降采样易把细提手采没；空洞/噪声与深度源相同；外参误差会直接旋转抓取位姿；PointNet 类更贵 |
| 适合角色 | 策略观测、提手/桶口检测、ROI 定位 | 抓取位姿精修、碰撞检查、几何规划 |

#### 真机获取成本

| 指标 | 深度图（双目 SGBM） | 双目点云 | dToF 点云 |
|---|---|---|---|
| 输出规模 | 640×544（34.8 万像素） | 实机约 21 万点 | 256×192（4.9 万点） |
| 计算 | 校正 0.6–2.3ms + SGBM 8.7ms（多线程）/30.7ms（单线程）+ 0.3ms | 深度基础上 +1.1ms 反投影 | 驱动直接输出，无额外算法 |
| 单帧数据量 | float32 ≈1.4MB（16bit PNG 可压到 ~0.3MB） | 21 万×12B ≈2.5MB | 4.9 万×18B ≈0.9MB |
| 30Hz 带宽 | ≈42MB/s | ≈75MB/s | 10Hz，≈9MB/s |
| 近场 | 0.15m 起可用、稠密 | 同源、同稠密 | 0.2m 盲区、稀疏 |
| 纹理/光照 | 强依赖 | 强依赖 | 不依赖 |
| 实测质量 | 实机覆盖 61%、仿真 81%；近场对 dToF 中位 7–8cm | 同左 | 近场 7–9cm 一致性 |

- 以上 CPU 时间为**本机 RTX 4080 工作站**实测；Orin 上 SGBM 估算慢 3–5 倍（约 30–100ms/帧），640×544 很难稳定 30Hz，降到 320×272 可把像素量减到 1/4。
- 机器人当前没有官方深度/点云输出，需要独立节点订阅 `camera0/1` 自算；`PointCloud2` 的传输和 Python 反序列化都比 `Image` 贵，建议在 Orin 上降采样后再发。

#### RL 训练开销

| 观测形式 | 单帧大小（float32） | 网络成本 | 备注 |
|---|---|---|---|
| 640×544 深度 | ≈1.4MB | CNN 便宜 | 建议裁到 160×160 ROI（≈0.1MB） |
| 160×160 深度 ROI | ≈0.1MB | 很便宜 | 0.5m 时约覆盖 0.34m 视野，够提手 |
| 21 万点原始点云 | ≈2.5MB | PointNet 很重 | 不要直接喂 |
| 2–5k 点（ROI+体素） | 24–60KB | 中等 | 适合做几何分支 |
| 64³ 占据栅格 | ≈0.26MB（bool） | 3D CNN 中等 | 折中方案 |

仿真侧实测（RTX 4080、640×544、headless、`rt_subframes=1`、简单提桶场景）：

| 配置 | 每步渲染中位耗时 |
|---|---|
| 无相机 | 3.4ms |
| 左+右 RGB | 34.4ms |
| 左+右深度 | 34.6ms |
| 左+右 RGB+深度 | 35.5ms |
| 单个 960×720 深度探针 | 26.6ms |

- RGB 和 depth 的渲染成本几乎相同，**加第二目基本线性翻倍**；标注类型不是主要开销。
- CPU SGBM（96 视差）：8.7ms（多线程）/30.7ms（单线程），每个环境都要算一遍。
- 训练主循环跑“640×544 双目 + SGBM”约 **46ms/帧/环境**；只渲染 GT 深度约 35ms，且不需要 SGBM。
- `capture_stereo.py` 的 `rt_subframes=4` 是采集质量设置，训练不能照搬（渲染成本约再乘 4）。

#### 训练建议

1. 策略输入用**深度图 ROI**（提手周围 160×160），不要直接喂 20 万点。
2. 点云只做 **ROI 精修**：从深度裁桶/提手区域，反投影后体素降到 2–5k 点，用于提手轴向、夹爪宽度和碰撞检查。
3. 训练时渲染 GT 深度并加“双目化”噪声（低纹理空洞、边缘变胖、1–2cm 深度噪声），比在循环里跑 SGBM 快一个量级，也避免策略只见过完美深度。
4. SGBM 放在评估/数据生成阶段；实机若必须实时，降到 320×272 或上 GPU 立体匹配。
5. 存数据优先存深度（16bit PNG/压缩 npy），回放/训练时再按需反投影，省带宽和磁盘。

---

## 5. 实机感知快照（2026-11-27，只读）

> 机器人已断开。所有内容来自 `cat` / `ros2 topic echo|hz|node list` / `curl`，未修改机器人。详细值见 `robot_perception_20261127/runtime/`。

### 5.1 计算单元与 ROS

| 项 | 值 |
|---|---|
| 应用计算单元 | `192.168.0.162`，`ubuntu`，Jetson AGX Orin |
| 运控计算单元 | `192.168.0.163`，仅访问头部反馈 `http://192.168.0.163:18778/head` |
| ROS | Humble |
| `ROS_DOMAIN_ID` | 69 |
| RMW | `rmw_cyclonedds_cpp` |
| `ROS_LOCALHOST_ONLY` | 0 |

### 5.2 驱动与话题

- 节点：`/odin_driver_P060300004`
- 启动：`ros2 launch odin_ros_driver_rev1 driver.launch.py start_rviz:=false`
- 安装：`/home/ubuntu/odin_latest`
- 服务：`t800-odin.service` → `/home/ubuntu/t800_services/start_odin.sh`

实测话题：

| 话题 | 频率 |
|---|---|
| `/manifold/ODIN2/device0/camera0/compressed` | 30.55 Hz |
| `/manifold/ODIN2/device0/camera1/compressed` | 30.85 Hz |
| `/manifold/ODIN2/device0/cloud/raw` | 10.25 Hz |
| `/manifold/ODIN2/device0/imu` | 401 Hz |

关键驱动参数（完整列表见 `runtime/perception_runtime.yaml`）：
- `image_format=mjpeg`、`image_width=0`、`image_height=0`（设备默认 640×544）、`image_fps=0`
- `enable_image0/1=true`、`enable_imu=true`、`enable_raw_point=true`、`enable_slam_point=true`、`enable_tf=true`
- `confidence_threshold=7`、`sensor_mode=-1`、`topic_prefix=manifold`

### 5.3 实机感知节点

`/table_board_camera` 命令行：

```bash
python3 table_board_camera.py \
  --assets /home/ubuntu/t800_bucket_vision_v2 \
  --head-url http://192.168.0.163:18778/head \
  --fixed-tag-id 1 \
  --supersample 1
```

- 订阅：`camera0/compressed`、`cloud/raw`
- 发布：`/t800/bucket_camera/apriltag`
- 使用工厂 FishPoly；`--supersample 1`
- **不使用** `bucket_vision/node.py` 的 YOLO/stereo/lidar 路径；那只是备选。

### 5.4 桌面 tag 板布局

| 项 | 值 |
|---|---|
| 字典 | `DICT_APRILTAG_16h5` |
| tag 尺寸 | 72mm |
| 板尺寸 | 400×300mm |
| tag IDs | 0, 1, 2 |
| tag 中心（板坐标） | (0.140,-0.100), (0.140,0), (0.140,0.100) |
| 板相对桶 | 桶在板坐标系 x=-0.075m |
| table yaw | -90° |
| bucket yaw | 0° |
| tag 平面偏移 | -0.5mm |
| 固定 tag | 1 |

来源：`robot_perception_20261127/calibration/t800_bucket_vision_v2/bucket_vision/table_bucket_tags.py`

> 当前范围不把这块 tag 板加入 sim；这里只记录实机布局，供以后需要复现 `/table_board_camera` 输入时使用。

### 5.5 实机 AprilTag 输出样例

一次有效输出（节选）：

```json
{"valid": true, "tag_ids": [1], "fixed_tag_id": 1,
 "processing_image_size": [640, 544],
 "reprojection_rms_px": 0.0668, "reprojection_max_px": 0.0693,
 "frame_id": "LINK_WAIST_YAW",
 "head_pitch_source": "floor_plane", "floor_fit": {"inliers": 8420, "pitch": 0.523},
 "board_tilt_deg": 3.01, "candidate_only": true, "grasp_ready": false}
```

- 同一会话早前曾出现 `valid:false`、`TAG_NOT_UNIQUE_OR_MISSING`；布局未变，说明可见性依赖位姿。
- `candidate_only=true`、`grasp_ready=false`、`metric_accuracy_verified=false`：不要当作已验证抓取位姿。
- 头部反馈 `q=[0,0]`、`v=[0,0]`（当前水平）；`head_pitch_calibration.json` 记录 J41 行程 ±0.523rad，编码器不报告头部运动，需用 floor_pitch 反推。

### 5.6 深度

- 实机没有可直接使用的 2D depth image；本次 launch 中 `enable_depth_to_pointcloud=false`、`send_rectify=false`，也没有 rect/depth 话题。
- 抓取深度由**本地双目稠密深度**生成：原始 `camera0/1` 鱼眼帧 → FishPoly 校正 → SGBM，见第 4.6 节；实机与仿真共用同一实现，抓取区（<1m）仿真对 GT 的中位误差约 2cm。
- dToF `cloud/raw`（约 10Hz，0.2m 起测）保留用于远场/导航和交叉校验。

### 5.7 实机复测快照（2026-12-02）

机器人已复连，通过 `ssh ubuntu@192.168.0.162` 只读采集了一帧双目 + 点云，**未移动任何关节**。

- 输出：`ref_real_20261202/`（`cam0.jpg`/`cam1.jpg`/`cloud_raw.npy`/`cloud_ordered.npy`/`info0.json`/`info1.json`/`meta.json`），对比图与统计在 `previews/real2sim_check_20261202/`。
- 头部反馈 `q=[0,0]`，但 AprilTag 节点给 `floor_fit.pitch=0.523rad`，说明相机实际下俯约 30°，编码器依旧不可信。
- 点云参数已按实测对齐（见第 4.5 节）：实机 `cloud/raw` 为 **256×192（49,152 点）**、线性角度网格、FOV ≈130.4°H × 89.3°V；`build_stereo_rig.py` 已从 240×180/120°×85° 改成 256×192/130.4°×89.3°，探针改为 960×720/f=400px，`check_stereo_rig.py` PASS。
- 相机参数：实机 `camera_info` 的 `K` 与工厂标称一致（左 fx=232.564、右 fx=231.772），`cx/cy` 与仿真完全相同；仿真用 FishPoly 单调约束拟合值（左 234.505、右 235.298，分别差 +0.83% / +1.52%），这是驱动 equidistant 近似、FishPoly 拟合和单调约束共同带来的差异，感知和 sim 都按同一套拟合，保持一致。
- 把实机点云按工厂 `T_cam_lidar` + FishPoly 投到实机双目图上能看到点的贴合，说明外参链和点云坐标系约定是对的；地面在 lidar 系里倾斜 44.5°，仿真同姿势为 33.2°，相差约 11°，属于头部俯仰不同，按要求不做地面绝对位姿对齐。
- 同一帧原始双目已离线跑稠密深度（第 4.6 节）：实机覆盖率 61.4%，与 dToF 近场中位差 7.0–7.9cm；仿真同姿势覆盖率 81.6%，对 GT 在 1m 内中位误差约 2cm。修复后产物在 `stereo_vision/captures/corner_fix_640/` 与 `ref_real_20261202/stereo_corner_fix/`，历史对比图在 `previews/real2sim_check_20261202/stereo_dense/`。
- 详见 `previews/real2sim_check_20261202/README.md`。

---

## 6. 遥操作脚本（历史：提桶场景，键盘）

> 2026-12-03 起该脚本已改为关节滑块 UI、默认场景为 `table_4_scene.usda`，见 3.7.2；本节仅保留早期提桶场景的键盘操作记录。

脚本：`stereo_vision/keyboard_grasp_teleop.py`（纯手动，自动抓取脚本已移除）

- 场景：`bucket_task_scene_table.usda`
- 机器人 `LINK_BASE` 设为 kinematic，腿保持 0 位，腰 J12 可动
- 头部初始位姿按 `head_pitch_calibration.json`：J41=0.36859rad（实测命令 0.4rad 时的 floor_pitch），J42=0；sim 是理想关节链，直接喂实测俯仰以复现实机相机姿态
- 左臂初始 pregrasp（URDF 逆解，目标在提手上方）
- 第 90 步才开启左臂碰撞和下半身/手部增益，避免初始扫动碰倒桶
- GUI 使用 `isaacsim.exp.full.kit`

按键：`G` pregrasp、`H` home、`A/D` 腰、`W/S` 肩 pitch、`R/F` 肩 roll、`T/B` 肩 yaw、`Q/E` 肘、`Z/X` 腕 pitch、`C/V` 合/开手、`Space` 打印目标、`Esc` 退出。

运行：

```bash
# GUI 遥操作（手动按键）
/home/aris/venvs/isaacsim/bin/python keyboard_grasp_teleop.py
```

现状：`--auto` 自动流程已按用户要求删除，只保留键盘操作。pregrasp 是按旧桶提手（枢轴 0.265m）算的，换成 GLB 桶后提手顶在桶底上方约 0.40m，`G` 位姿会悬在提手上方约 20cm，需要手动按键下探或之后重新标定。

---

## 7. MuJoCo 提桶模型

`mujoco_env/t800pro_bucket_left.py`：

- 机器人 + 地面来自 `engineai_robotics_native_sdk/assets/resource/t800pro.xml`
- 桶提手焊接到 `LINK_WRIST_ROLL_L`，用于负载行走训练；抓取本身留在 Isaac Sim 解决
- 桶身通过被动铰链摆动，对应 Isaac 的阻尼提手
- 默认丢弃视觉 mesh
- 桶参数：桶身 0.9kg + 提手 0.1kg，碰撞半径 0.108m，高 0.28m，提手枢轴 0.265m，握把在枢轴上方 0.10m

用法：

```bash
python3 t800pro_bucket_left.py                  # 打印模型摘要
python3 t800pro_bucket_left.py --visual         # 保留渲染 mesh
python3 t800pro_bucket_left.py --export-xml out.xml
```

---

## 8. 已知问题（按优先级）

1. **GUI 视口黑屏（已解决，2026-11-27）**
   - 根因：显示器原本接在 RTX 2080 Ti（Turing）上，而 Isaac Sim 6.0 官方最低要求是 Ampere 及以上（RTX 4080）。2080 Ti 上 RTX 渲染的 RGB 恒为全 0（`RealTimePathTracing` / `PathTracing` / `RaytracedLighting` / `MinimalRendering` 四种模式都黑，深度正常，日志只有 `SdRenderVarPtr missing valid input renderVar LdrColorSDhost`）；而 RTX 4080 没有显示输出，`active_gpu=0` 时窗口报 `createSwapchain failed` / `backbuffers are not initialized`。
   - 排除项：与灯光无关（场景有 DomeLight 300 / SunLight 1.5，开灯位掩码后仍黑）；也不是 `CUDA_VISIBLE_DEVICES` 问题（当前没有任何地方设置该变量）。
   - 解决：把显示器线接到 RTX 4080，并**重启 X 会话**。只热插拔不够：X 在启动时把主 GPU 绑在当时的显示卡上，之后桌面变成 reverse PRIME（gnome-shell 仍跑在 2080 Ti），Kit 在 4080 上就无法创建 swapchain。
   - 复验：`nvidia-smi` 里 Xorg / gnome-shell / trae 进程都在 GPU0（4080）；GUI 下 `createSwapchain failed`、`backbuffers are not initialized` 均为 0；视口捕获 mean≈147（此前 0.8），键盘遥操作窗口正常出图。

2. **640 右目鱼眼图四角黑边（已解决，2026-12-02）**
   - 根因不是 AA/DLSS：四种 AA 模式输出角点完全一致，pinhole 无黑角只说明问题在鱼眼畸变。右目拟合出的 OpenCV fisheye 径向多项式在图像角点外侧非单调（`theta_d` 在约 80° 后开始下降），而 RTX 构建畸变查找表时会反解该多项式，角点像素落到错误分支，RGB 出现黑色楔形；这些像素的深度为 inf 或 1m 左右，与几何无关。
   - 修复：`calibration.py` 的 `_fit_opencv_fisheye` 在 85° 内加单调约束（`MONOTONIC_ANGLE_DEG`），非单调时用 SLSQP 重拟合。左目 RMS 0.221px / max 0.861px，右目 RMS 0.405px / max 1.765px，仍为亚像素级。
   - 验证：重建 rig 后 640 左右目四角黑块均为 0；稠密深度覆盖率 81.6%（仿真）/61.4%（实机），抓取区误差约 2cm，与修复前一致。
   - 复现：`build_stereo_rig.py` → `check_stereo_rig.py` → `capture_stereo.py --headless`，产物见 `captures/corner_fix_640/`。

3. **实机 `camera_info` 与工厂模型表示不同**
   - ROS 侧是 equidistant + D；感知/sim 用 FishPoly。
   - 待办：如后续要直接用 ROS 图像做标定对齐，需在 equidistant 和 FishPoly 间做显式转换，不能混用。

4. **头部编码器不可信**
   - J41/J42 编码器在 `head_pitch_calibration.json` 中记录为几乎不变；实机用 dToF 地面平面反推 pitch。
   - sim 里若要复现实机头部姿态，应使用 `floor_pitch`/命令值，而不是编码器值。

5. **双目稠密深度已与 GT 验证，dToF 仅作远场校验**
   - 仿真同姿势对 GT：<1m 中位 2cm、1–1.5m 4cm；实机与 dToF 近场中位差 7–8cm；详见第 4.6 节。
   - 实机剩余差距主要来自成像质量（暗光/运动模糊/JPEG）和 dToF 角度量化，几何链已对齐。

历史说明：
- 旧 `apriltag_bucket.json`（桶内单个 80mm tag 的废弃原型）已删除；`robot_perception_20261127/.../run_camera.sh` 与 `bucket_vision/node.py` 只是旧路径快照，仍引用该文件名，但当前实机走 `table_board_camera.py`，不要再恢复这个配置。

---

## 9. 建议的下一步

1. 用实机同姿势（头部下俯约 0.4rad）的实拍帧做一次“桶面/桌沿”几何对比（桶沿圆或桌沿直线），替代 dToF 点对点核对，进一步确认近场尺度。
2. 若要把实机稠密深度做得更稳：抓取前用短曝光/固定曝光，或对 SGBM 结果做时域中值；当前单帧在低纹理地砖上噪声较大。
3. dToF 物理特性（±3cm 噪声、0.2m 盲区、反射率/丢点）、IMU、VLA/RL 数据管线按需扩展。
4. 自动抓取（`--auto` 已删除）和桌面 tag 板暂不推进；恢复时分别见第 6 节和实机 `table_bucket_tags.py`。

---

## 10. 常用命令速查

```bash
# 相机 rig 重建 + 校验（无需 GUI）
cd /home/aris/grasp_bucket/real2sim/stereo_vision
/home/aris/venvs/isaacsim/bin/python build_stereo_rig.py
/home/aris/venvs/isaacsim/bin/python check_stereo_rig.py

# 640×544 双目采集 + SGBM 稠密深度（必须在非沙箱环境；加 --lidar-cloud 才导出 dToF）
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python capture_stereo.py --headless

# 实机原始帧离线跑同一套稠密深度（不需要机器人/ROS）
/home/aris/venvs/isaacsim/bin/python capture_stereo.py \
  --images ../ref_real_20261202/cam0.jpg ../ref_real_20261202/cam1.jpg \
  --out ../ref_real_20261202/stereo --ref-cloud ../ref_real_20261202/cloud_raw.npy

# 场景资产重建（桶 / 地砖贴图 / 射灯）
cd /home/aris/grasp_bucket/real2sim
/home/aris/venvs/isaacsim/bin/python build_bucket_asset.py          # 已有视觉时只重跑 CoACD+资产
/home/aris/venvs/isaacsim/bin/python build_bucket_asset.py --convert # 重跑 GLB→USD（需 GPU）
/home/aris/venvs/isaacsim/bin/python build_floor_texture.py
/home/aris/venvs/isaacsim/bin/python build_scene_lights.py

# 场景预览
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python preview_scene.py --headless

# GUI 遥操作（手动按键）
# 必须跑在接显示器的 GPU（本机 RTX 4080 / GPU0）上，不要设 CUDA_VISIBLE_DEVICES
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python keyboard_grasp_teleop.py

# MuJoCo 模型
cd /home/aris/grasp_bucket/real2sim/mujoco_env
python3 t800pro_bucket_left.py
```

---

## 11. 数据来源与可信度

| 数据 | 来源 | 可信度 |
|---|---|---|
| 相机内参 | 实机 `factory_camera.yaml`（O2S-P060300004） | 高，实机文件 |
| 左目外参 | `camera_base_extrinsic_validated.json` | 高，已验证 |
| 右目外参 | 工厂 `T_cl_cr` | 中高，基线一致 |
| 头部安装 | URDF `LINK_O2S_IMU_Joint` | 高，文档+URDF 一致 |
| 实机话题/频率/参数 | 2026-11-27 实测 | 高，只读快照 |
| AprilTag 输出 | 2026-11-27 实测 | 中，随位姿变化，且 `candidate_only` |
| 桶/桌尺寸 | GLB/USD 实测 | 中高 |
| 抓取位姿/手部参数 | `bucket_config.json` | 中，需真机验证 |

> 任何涉及真机的操作仍应遵守：只读、不改配置、不重启服务、不发运动指令、不做大幅度动作。
