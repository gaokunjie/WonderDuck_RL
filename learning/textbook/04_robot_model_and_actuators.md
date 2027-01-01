# 第 4 章：机器人模型与执行器仿真：MJCF、14 关节、碰撞、BAM 与域随机化

> 本章对应工程阶段 2 的模型与执行器读解，是第 3 章第一性原理在项目代码中的落地，也是第 5 章奖励/训练配置和第 7 章仿真推理的前置知识。  
> 本章所有结论来自本机训练工程包源码、配置文件、已有短跑日志和只读模型加载验证；没有修改任何模型或执行器配置，也没有进行真机操作。

## 4.1 本章学习目标

读完本章，你应该能够：

1. 解释 MJCF（MuJoCo Modeling Format）的层次结构，并说出本项目 `robot.xml` 编译后模型的关键数字：`nq`、`nv`、`nu`、身体/几何数量、总质量、物理步长、积分器和 14 个关节范围。
2. 说清 `home` keyframe、`HOME_FRAME`、`robot.xml`、`scene.xml`、`robot_groundcontact.xml`、`scene_groundcontact.xml` 之间的关系，以及训练时模型从哪里加载。
3. 区分 `walk`、`ground`、`full` 三种碰撞配置（collision profile），知道各自启用哪些碰撞几何、为什么不是“所有零件都碰”。
4. 解释执行器从“策略动作 → 关节位置目标 → BAM 舵机模型 → 物理引擎”的完整数据流，并读懂 WonderDuck 标定 JSON 的主要参数。
5. 解释 BAM 的电压控制律、直流电机转矩与反电动势、M6 摩擦模型（Coulomb/Stribeck/负载相关/二次/黏性）和命令延迟。
6. 读懂 WonderDuck 速度任务的域随机化事件（重置、启动、间隔）及其实际范围，并解释每项随机化针对的 sim2real 差异。
7. 说明 61 维观测和 14 维动作契约如何在模型/执行器层被保证（`^(?!passive_).*`、关节顺序、HOME、`sort_actuators`）。
8. 识别模型/执行器层面的常见误区、诊断命令和 `[VERIFY]` 待确认事项。

## 4.2 问题背景：机器人模型和执行器为什么是 sim2real 的核心

在第 3 章我们看到：策略只输出 14 个数字，仿真把“当前状态 + 14 个目标”变成下一时刻的状态。但这个转换并不是抽象的数学函数，它由两个很具体的部件决定：

1. **机器人模型（MJCF + 碰撞规则 + 物理参数）**：决定机器人长什么样、有多少质量、关节能转到哪里、哪些零件会碰撞、脚踩地时摩擦怎么算。
2. **执行器模型（BAM 标定）**：决定策略给出的“关节目标角”怎样变成舵机实际出力——舵机不是理想弹簧，它有电压限制、电池电压跌落、摩擦、死区、转动惯量和延迟；同一个目标角，在电池满电和低电、静止和高速、空载和承重时，结果都不一样。

为什么这两件事决定 sim2real？`[推断：sim2real 通用原理]` 策略是在仿真里学习“什么动作会得到什么结果”的。如果仿真里的机器人质量分布、关节限位、脚的碰撞形状、舵机摩擦和延迟与真机差异很大，策略学到的因果关系在真机上就不成立：

- 如果脚底碰撞几何不完整（例如只碰撞脚踝壳而不是整个脚掌），策略在仿真里会“踩着很小的点”学会平衡，到真机上脚掌接触面积突然变大，摩擦力/支撑面完全不同；
- 如果把舵机当成理想位置伺服（瞬间到达目标角），策略会学会高频、激进的修正动作，真机舵机因为电压/摩擦/延迟根本跟不上；
- 如果域随机化范围设置不当，策略可能只对某个特定电池电压或特定摩擦有效，真机换一块电池就失败；反过来，范围过大也会让任务变得不可能学习。

所以本章不是在背一堆参数，而是建立一条完整的因果链：**模型文件 → 仿真物理 → 执行器动力学 → 观测/动作契约 → 域随机化 → sim2real gap 的来源与应对**。

## 4.3 第一性原理：从 MJCF 文本到机器人物理行为

### 4.3.1 MJCF 的结构：一棵“世界 → 身体 → 关节/几何”的树

**MJCF（MuJoCo Modeling Format，MuJoCo 建模格式）** 是 MuJoCo 使用的 XML 描述语言。本项目 WonderDuck 模型文件位于：

```text
src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/
├── robot.xml                     # 机器人本体的主 MJCF
├── robot_groundcontact.xml       # 与 robot.xml 几乎相同，开启了部分地面接触几何
├── scene.xml                     # 包含 robot.xml + 地面/灯光/相机 + home keyframe
├── scene_groundcontact.xml       # 包含 robot_groundcontact.xml + 地面 + home keyframe
├── scene_visual.xml / scene_visual_groundcontact.xml
└── actuators/wonderduck.json     # 同名目录下的 BAM 标定文件（不是 MJCF 节点）
```

`robot.xml` 的顶层结构可以按“配置区 → 世界树 → 物理选项 → 执行器 → 传感器”来读：`[源码：robot.xml]`

| XML 节点 | 作用 | 本项目内容 |
|---|---|---|
| `<asset>` | 声明网格、材质、纹理等资源 | 124 个 `<mesh>`（碰撞凸包/显示网格）、6 个 `<material>`（物理+显示材质）、1 个天空盒纹理；`<compiler meshdir="../meshes" ...>` 指向相对 `mujoco/` 目录的 `../meshes`，即 `robot/wonderduck/meshes/` |
| `<worldbody>` | 场景的根节点，里面嵌套 `<body>` 构成运动学树 | 本模型根下有一个带 `<freejoint>` 的浮动躯干 `trunk_base`（实际写法见下）以及所有连杆 |
| `<body>` | 一个刚体连杆；有位置/姿态，可带质量/惯量、关节、几何、站点 | 共 22 个 `<body>`（加上 `world` 编译后 `nbody=23`）；包括 trunk_base、imu、rear_module、左右腿髋/膝/踝/脚、颈/头、嘴、相机、TOF 等 |
| `<joint>` | 连接父/子身体的运动副 | 14 个 `<joint type="hinge">`，每个都有 `range`（弧度制）和 `axis`（转轴） |
| `<freejoint>` | 让身体相对世界自由平移+旋转的根关节 | 躯干浮动基座：qpos 7 个数（3 位置+4 四元数）、qvel 6 个数 |
| `<geom>` | 碰撞/显示几何体 | 117 个 `<geom>`：带 `_collision` 字样的碰撞几何、可视化网格、地面接触零件等；`contype/conaffinity` 决定初始碰撞对 |
| `<site>` | 附着在身体上的标记点/坐标系（不参与动力学，但可被传感器/观测引用） | 4 个：`imu`、`left_foot`、`right_foot`、`mouth_tip` |
| `<inertial>` | 刚体质量、质心、惯性张量 | 每个 `<body>` 内显式给出（`compiler inertiafromgeom="false"`，质量/惯量来自显式值） |
| `<option>` | 物理引擎全局选项 | `timestep="0.005"`、`integrator="implicitfast"`；总质量约 0.78034 kg |
| `<actuator>` | MuJoCo 原生执行器声明 | 14 个 `<position ... kp="50" ... forcerange="...">`；**训练时会被 BAM 替换**（见 4.3.5） |
| `<sensor>` | 仿真传感器声明 | 6 个：`orientation`（四元数）、`angular-velocity`、`imu_ang_vel`、`imu_lin_vel`、`imu_accel`、`root_angmom` |
| `<keyframe>` | 预设状态（`qpos`/`ctrl`） | 定义在 `scene.xml`/`scene_groundcontact.xml` 中，`home` 关键帧给出 HOME 站姿 |

`[本机实测：用 MuJoCo 加载 scene.xml 解析得到]`：

```text
scene.xml: nq=21 nv=20 nu=14 nbody=23 ngeom=118 njnt=15 nsite=4 nsensor=6
timestep=0.005 integrator=implicitfast (3) iterations=100
total_mass=0.78034 kg, nkey=1 ('home')
scene_groundcontact.xml: 同样的 nq/nv/nu/total_mass，地面几何名为 floor
```

**怎么读这些数字**（对应第 3 章的构型概念）：

- `njnt = 15` = 1 个 free joint（`trunk_base` 的浮动根）+ 14 个 hinge 关节；
- `nq = 21` = free joint 的 7 个位姿数 + 14 个关节角；
- `nv = 20` = free joint 的 6 个速度自由度 + 14 个关节速度；
- `nu = 14` = XML 中声明的 14 个位置执行器（训练时 BAM 会接管这 14 个关节）；
- 总质量只有 **0.78034 kg（约 780 g）**，是一个很小、很轻的双足机器人——这也是为什么微小接触/质量/摩擦差异的影响会被放大。`[推断：小质量导致相对扰动敏感；数值来自本机模型]`

#### 14 个铰链关节的机械限位

`robot.xml` 中每个 hinge 关节的 `range` 定义了机械可动范围（弧度制，左闭右开形式给出下限/上限）。`[本机实测：MuJoCo 编译后读取 jnt_range]`

| 索引 | 关节 | 下限–上限（rad） | 约合角度（°） |
|---:|---|---:|---:|
| 0 | `left_hip_yaw` | -0.4538 ～ 0.5236 | -26.0° ～ 30.0° |
| 1 | `left_hip_roll` | -0.6981 ～ 0.4538 | -40.0° ～ 26.0° |
| 2 | `left_hip_pitch` | -1.9199 ～ 0.7505 | -110.0° ～ 43.0° |
| 3 | `left_knee` | -1.2217 ～ 1.2915 | -70.0° ～ 74.0° |
| 4 | `left_ankle` | -1.4486 ～ 1.2217 | -83.0° ～ 70.0° |
| 5 | `neck_pitch` | -2.2689 ～ 0.9599 | -130.0° ～ 55.0° |
| 6 | `head_pitch` | -1.5708 ～ 1.4486 | -90.0° ～ 83.0° |
| 7 | `head_yaw` | -2.0944 ～ 2.0944 | -120.0° ～ 120.0° |
| 8 | `head_roll` | -0.2967 ～ 0.2967 | -17.0° ～ 17.0° |
| 9 | `right_hip_yaw` | -0.5236 ～ 0.3491 | -30.0° ～ 20.0° |
| 10 | `right_hip_roll` | -0.4538 ～ 0.6981 | -26.0° ～ 40.0° |
| 11 | `right_hip_pitch` | -0.7505 ～ 1.9199 | -43.0° ～ 110.0° |
| 12 | `right_knee` | -1.2915 ～ 1.2217 | -74.0° ～ 70.0° |
| 13 | `right_ankle` | -1.2217 ～ 1.4486 | -70.0° ～ 83.0° |

读法：

- 左右腿的同一个关节范围**不是完全镜像**（例如 `left_hip_pitch` 是 -110°～43°，`right_hip_pitch` 是 -43°～110°）——这与关节的轴方向和机械结构有关，不能想当然地认为“左右限位相等”。`[本机实测：jnt_range；推断：轴/结构差异]`
- 训练配置还通过 `soft_joint_pos_limit_factor=0.9` 设置软限位因子：在 MuJoCo/mjlab 中按比例缩小可动范围，让策略更早被奖励/约束提醒，避免真的撞到机械硬限位。`[源码：wonderduck_constants.py:90-93]`
- 这些 `range` 是 MJCF 层面的机械约束；真实舵机的控制范围、标定零点和安装偏差是否完全一致，需要真机标定验证 `[VERIFY: 真机 14 个关节的实际限位与标定零点是否与仿真一致]`。

### 4.3.2 从 MJCF 到模型数组：qpos、qvel 与“模型文件不是配置文件”

初学者常把 MJCF 当“参数表”，但 MuJoCo 会把 XML **编译成模型数组**（`MjModel`）和运行时状态数组（`MjData`）：

- `qpos`（位置向量）：长度 21。前 7 个是 `trunk_base` 的位置和四元数，后 14 个是 14 个关节角；`home` keyframe 的 `qpos` 正好有 21 个数。`[源码/本机实测：resources.py:77 校验 len(values)==21]`
- `qvel`（速度向量）：长度 20，包括基座 6 个广义速度和 14 个关节速度。
- `ctrl`：14 个执行器输入；XML 里 `home` 的 `ctrl` 与后 14 个 `qpos` 相同（即 HOME 状态下位置目标 = HOME 关节角）。
- **`qpos` 中存了 21 个数，但自由度是 20 个**：四元数有 4 个数但只有 3 个旋转自由度；加速度/速度层面的 `qvel` 就是 20 个独立量。`[推断 + 源码：MuJoCo 对 free joint 的标准表示]`

`robot.xml` 里的 `<actuator>` 声明了 14 个位置伺服（`kp=50`、`forcerange=±1.2236 Nm` 等），但**训练并不会直接使用它们**：`BamActuator.edit_spec()` 会把它们改成 motor 模式、把 forcerange 改为基于最大电压的上限（约为 ±1.15 Nm），并把关节 `damping/frictionloss` 清零后每步写入 BAM 摩擦预算。因此“XML 里的 `<actuator>` 值”和“训练时的实际执行器”不是同一回事，必须以源码和 `params/env.yaml` 为准。`[源码：.venv/.../bam/mjlab.py:234-293；本机日志 [BamActuator] force_limit=±1.15Nm]`

### 4.3.3 碰撞：不是“所有几何都互相碰”，而是用位掩码筛选

MuJoCo 中两个几何体是否可能发生接触，由 `contype` 和 `conaffinity` 两个整数位掩码决定。一般规则是：

```text
可以接触 ⇔ (contype_A & conaffinity_B) != 0  或  (contype_B & conaffinity_A) != 0
```

其中 `&` 是按位与（bitwise AND），数字表示“类别位”。此外还有：

- `condim`：接触约束的维度（1=仅法向，3=法向+2 切向摩擦等）；
- `friction`：摩擦系数数组；
- `priority`：当两个几何体都有摩擦/接触参数时，优先级高的覆盖低的；
- 接触对的选择发生在几何层面，而不是“整个机器人 vs 地面”这样的笼统开关。

**为什么不能全部打开碰撞？** 机器人由大量网格零件组成：如果所有视觉/装饰零件、舵机壳、螺丝、相邻连杆都参与碰撞，会产生大量非物理的内部接触和求解器负担，MuJoCo Warp 会变慢，而且策略可能因为被“内部零件卡住”而学到奇怪动作。反之，如果只留脚底碰撞，机器人摔倒时身体可能穿进地面，倒立/起身类任务就没有真实接触。所以本项目为不同任务设计了三种**碰撞配置（contact profile）**：`walk`、`ground`、`full`。`[源码：wonderduck_contact.py；contact_profiles.py]`

#### 三种碰撞配置的实际内容

`wonderduck_contact.py` 自己维护了几组几何名集合：

- `GROUND_CONTACT_GEOMS`：允许与地面接触的零件，包括躯干底面（`trunk_base_ground_collision`）、左右髋滚转支撑（`*_hip_roll_ground_collision`）、左右膝（复合网格 `*_knee_self_collision_0`）、左右脚（`*_foot_collision`）、头部（`head_roll_ground_collision`、`head_bottom_ground_collision`）、嘴（`mouth_ground_collision`）、左右髋俯仰（`*_hip_pitch_full_4_collision`）、躯干外壳左右（`trunk_base_self_collision_1/2`）。`[源码：wonderduck_contact.py:6-28]`
- `FOOT_COLLISION_GEOMS`：每只脚有两个几何——脚底板 `*_foot_collision` 和脚上部 `*_foot_upper_collision`；`_select_complete_foot_meshes()` 把它们换成完整脚掌/上部网格。`[源码:41-68]`
- `WALK_SELF_COLLISION_GEOMS`：行走时保留的内部对碰零件——左右小腿 `*_knee_self_collision_0` 和三个后部零件 `battery_cell`、`power_board`、`board_mount`。`[源码:29-39]`
- `DISABLED_CONTACT_GEOMS`：左右蓝色踝支架（`*_ankle_full_1_collision`）在所有任务配置中都被禁用。`[源码:69-72]`

三个添加函数及效果（`[本机实测：用项目函数编译 MjSpec 后统计活跃碰撞几何]`）：

| 配置 | 函数 / 用法 | 活跃的机器人碰撞几何数 | 包含内容 |
|---|---|---:|---|
| `walk` | `add_ground_contacts()` → `add_walk_contacts()`；`get_wonderduck_walk_spec` 使用，**WonderDuck 速度任务使用此配置** | **9** | 完整脚底板×2 + 脚上部×2 + 小腿自碰撞×2 + 后部三件（电池/电源板/板座）；其余机器人几何关闭碰撞 |
| `ground` | `add_ground_contacts()`；`get_wonderduck_contact_spec` 使用 | **19** | 在 `walk` 基础上增加躯干底面、髋滚转支撑、髋俯仰支撑、头底/头滚转/嘴与地面接触，及躯干外壳自碰撞等，适用于站立/坐站/拾取等会碰地面的任务 |
| `full` | `add_full_contacts()`；`get_full_contact_spec` 使用 | **43** | 除蓝色踝支架外，几乎所有 `*_full_*` 零件和舵机壳都打开碰撞；用于会任意部位着地的任务（如 VelStand/翻滚类），并通过 `<exclude>` 排除头部/嘴部内部安装面 |

补充：

- 两种接触掩码规则：地面/脚组合使用 `contype=1, conaffinity=3`；内部自碰撞组合使用 `contype=2, conaffinity=2`；其余 `0,0`（不接触）。`[源码：add_ground_contacts/add_walk_contacts]`
- `priority=1` 给地面接触几何和脚上部几何，确保机器人侧摩擦参数生效（注释："Robot-side friction must also take effect below the floor's nominal value"）。`[源码:46-47,104]`
- `robot_groundcontact.xml` 与 `robot.xml` 的差异很小：只有 6 个地面接触几何从 `contype=0 conaffinity=0` 改为 `contype=1 conaffinity=3`（`trunk_base_ground_collision`、左右 `hip_roll_ground_collision`、`head_bottom_ground_collision`、`head_roll_ground_collision`、`mouth_ground_collision`）；`scene_groundcontact.xml` 通过 `<include>` 引用它，用于 CPU 回放/可视化。训练时速度任务不是直接读取这些 scene 文件，而是由 `get_wonderduck_walk_spec` 现场加载 `robot.xml` 并运行 `add_walk_contacts`。`[本机实测：diff `robot.xml` 与 `robot_groundcontact.xml` 仅 6 处差异；源码：wonderduck_constants.py:30-40、wonderduck_contact.py:126-137]`
- **足迹碰撞为什么选完整脚掌**：脚底板网格 + 脚上部网格覆盖整个脚部，而不是仅脚踝壳；README 说明这是为了让仿真接触面与真机脚底一致。`[源码：add_walk_contacts/_select_complete_foot_meshes；README.md 中 --ground-contacts 说明]`

#### 地面接触对齐（plane-mesh contact）

在 MuJoCo Warp 的 GPU 物理中，平面-网格（plane-mesh）接触算出的接触流形与 CPU MuJoCo 的 native 算法可能有细微差异。`plane_mesh_contact.py` 用 Warp 内核 `NativePlaneMeshGeometry`/`NativePlaneMeshContactFilter` 复现 MuJoCo 的支撑点/接触流形选择，并在 WonderDuck 速度任务里通过 `install_ground_contact_alignment` 启动事件安装到 `left_foot_collision`、`right_foot_collision` 两个脚几何上；安装发生在启动随机化之后并重新捕获物理图。`[源码：plane_mesh_contact.py:1-318；wonderduck_velocity_env_cfg.py:42-44]` 这是本项目为了减少“仿真内部 CPU/GPU 接触不一致”做的工程细节，第 7 章仿真推理时会再次遇到。

### 4.3.4 传感器与接触观测

MJCF 原生传感器和执行器模型之外，环境还定义了额外的传感器配置（`cfg.scene.sensors`），用于观测、奖励和终止判断：

| 传感器/配置 | 定义位置 | 作用 |
|---|---|---|
| `feet_ground_contact` | `microduck_velocity_env_cfg.py:219-232` | 检测左右脚碰撞几何与 terrain 的接触，输出 `found`/`force` 等；供 criteria、air_time、foot_swing_height 等使用；`num_slots=1`，顺序 LEFT,RIGHT |
| `self_collision` | `microduck_velocity_env_cfg.py:234-241` | 检测 `trunk_base` 子树内部的自碰撞，用于 `self_collisions` 惩罚/指标 |
| `foot_height_scan` | `microduck_velocity_env_cfg.py:246-255` | 以 `left_foot`/`right_foot` site 为基准的环形射线地形高度传感器（`max_distance=1.0`），供 foot_height obs、foot_clearance/foot_swing_height 等使用 |
| MuJoCo 原生 6 个 sensor | `robot.xml:351-358` | IMU 姿态/角速度/线速度/加速度，以及 `root_angmom`（躯干角动量） |

特别地，`feet_ground_contact` 的碰撞匹配只匹配 `left_foot_collision|right_foot_collision`（脚底板几何），而不是脚上部几何；这与 `walk` 碰撞配置/完整脚掌选择共同决定观测和奖励里“脚触地”的含义。`[源码：microduck_velocity_env_cfg.py:223-228]` 第 5 章会看到 `air_time`、`foot_swing_height` 等奖励如何使用这些传感器。

### 4.3.5 执行器第一性原理：从“理想位置伺服”到 BAM 电压控制

#### 为什么不能用 XML 里的 `<position kp="50">`

`robot.xml` 里的 `<position>` 是 MuJoCo 内置的理想化位置执行器：`τ = kp·(target - q) - kv·q̇`（比例-微分弹簧）。它假设：

- 电压无限、无电流/功率限制；
- 舵机瞬间响应、没有目标平滑和死区；
- 摩擦是固定的 MuJoCo `frictionloss/damping`（可被关节速度/负载影响很小）；
- 没有电池电压跌落、没有命令延迟。

真实舵机不是这样：它用固件做 P（或 PD）控制 → 输出 PWM 占空比 → 经电机绕组电阻/反电动势产生转矩 → 减速箱和负载产生摩擦、死区、延迟。对 780 g 的小机器人，这些“非理想”就是 sim2real gap 的主要来源。`[推断：基于 BAM 模型设计目的和源码注释；源码：README.md Actuator model 段]`

#### BAM 的物理模型：BAM = Better Actuator Models

**BAM（Better Actuator Models，更好的执行器模型）** 是一个拟合真实舵机特性的模型库，本项目使用它的 M6 模型（`"model": "m6"`），并用 `servo_p` 控制器标签。它把执行器拆成几个因果层（`[源码：.venv/.../bam/actuator.py；bam/model.py；wonderduck/fitted_control.py；fitted_bam.py]`）：

1. **固件 P 控制律（位置误差 → 占空比）**  
   `SlewServoActuator.compute_control()`（`fitted_control.py:69-88`）：
   - 目标先按 `max_velocity × dt` 做斜率限制（`smooth` 每次最多向目标移动 `max_velocity·dt`，本项目 `max_velocity=100`）；
   - 若 `|smooth - q|` 小于死区 `deadband_rad`，不输出；
   - 否则 `duty = error_gain × error_gain_ratio × kp × (smooth - q)`；
   - 再裁剪到 `[-max_pwm, +max_pwm] = [-1, 1]`；
   - 输出目标电压 `volts = vin × duty`。

   本项目 `SlewServoActuator` 的 `error_gain=0.166`，JSON 中 `error_gain_ratio=0.21832355753825228`，`kp_fw=15.0`，所以未饱和时约 `duty ≈ 0.166 × 0.2183 × 15 × error ≈ 0.544 × error`（弧度误差）；`deadband_rad = 2π × 2 / 4096 ≈ 0.00307 rad ≈ 0.176°`（`SERVO_FIRMWARE` 的 `deadband_cw/ccw=2`）。`[源码：fitted_control.py:24-25,34-36,42-88；本机实测 JSON 值]`

2. **直流电机电压-转矩-反电动势方程（电压 → 转矩）**  
   `bam/actuator.py:271-292`：

   ```text
   τ_motor = kt · V / R − kt² · q̇ / R
   ```

   其中 `kt` 是电机转矩常数，`R` 是绕组电阻，`V` 是施加电压，`q̇` 是转速；右边第二项是**反电动势（back-EMF）**：转得越快，有效驱动转矩越小。`[源码：bam/actuator.py:276-292]` 本项目 JSON：`kt=0.3786588946`、`R=2.6939199635`、`armature=0.0006311693`（转子附加惯量，写入关节 armature）。`[源码/本机实测：actuators/wonderduck.json]`

3. **摩擦预算（M6 模型）**  
   BAM 把摩擦写成“每步写入 MuJoCo `dof_frictionloss`/`dof_damping` 的预算”，让 MuJoCo 求解器执行静摩擦约束。`bam/model.py:114-197` 的主要组成：
   - **Coulomb 项** `friction_base`（与速度无关的常值）；
   - **Stribeck 项**：`stribeck_coeff = exp(-(|q̇|/dtheta_stribeck)^alpha)` 乘以 `friction_stribeck`；在低速（接近停止）时 `stribeck_coeff≈1`，高速时→0，用来表示启动/低速时较大的摩擦；
   - **负载相关项**：与电机力矩/外力矩相关的 `load_friction_motor*`、`load_friction_external*` 及它们的 Stribeck/二次项；
   - **黏性项** `friction_viscous` 写入 damping（与速度成正比）。

   WonderDuck 的 `FittedBamActuator._compute_friction_budget()` 复现了方向性负载摩擦（用 `|external_torque·load_external − motor_torque·load_motor|` 等），并在最后乘以 `friction_scale` 以支持域随机化。`[源码：fitted_bam.py:32-44；bam/model.py:145-197]`

4. **供电电压与电压跌落**  
   - `vin`：供电电压。训练开始时每个环境从 `vin_range` 均匀采样一个电池电压并**固定**（不随 reset 改变）：本项目有效配置 `vin_range=(6.5, 8.2)` V、`vin_min=6.0` V。`[本机实测：params/env.yaml 146-152；短跑日志 [BamActuator] 行]`
   - `vin_drop_gain_range=(0.0, 0.2)`：每个环境采样一个内阻增益（单位 V/Nm），负载越大电压跌落越大：`V_eff = vin − vin_drop_gain × Σ|τ|`，但不会低于 `vin_min`。`[源码：bam/mjlab.py:85-91；本机实测 env.yaml]`
   - `forcerange` 上限按 `max(vin_range) × kt / R = 8.2 × 0.37866 / 2.6939 ≈ 1.15 Nm` 设置（这在短跑日志中显示 `force_limit=±1.15Nm`）。`[源码：bam/mjlab.py:248-254；本机实测日志]`

5. **命令延迟（command delay）**  
   - BAM 执行器支持以物理步为单位的离散延迟：`delay_min_lag`/`delay_max_lag` 表示延迟多少个物理步（每个物理步 0.005 s），每个环境可随机采样，且环境间相位独立（`delay_per_env_phase=True`）。
   - `fitted_control.py:23` 定义了三档：`current=(1,2)`（5–10 ms）、`official=(3,6)`（15–30 ms）、`combined=(1,6)`（5–30 ms）。
   - `make_velocity_config()` 调用 `configure_calibration(cfg, parameters, "official")`，所以**WonderDuck 速度任务实际使用 `delay_min_lag=3, delay_max_lag=6`**（15–30 ms）；短跑日志的 `params/env.yaml` 中可见 3/6。`[源码：wonderduck_velocity_env_cfg.py:36；env.yaml:136-137]`
   - 注意 JSON 里的 `command_delay=0.003034 s`（约 3.03 ms）是拟合记录值，`configure_calibration` 把它作为 `fitted_delay_s` 元数据，而仿真使用的离散延迟档位由 `DELAY_STEPS[delay_mode]` 决定；`q_offset`（-0.0587 rad）也记录在案，但当前配置 `q_offset_applied=False`（未在训练中应用）。`[源码：fitted_bam.py:121-123；fitted_control.py:23,117-126]`

6. **执行器的实际安装：BAM 接管 MuJoCo 执行器**  
   `BamActuator.edit_spec()`（`bam/mjlab.py:234-293`）加载 MJCF 时：
   - 找到匹配的 14 个 position actuator，改成 motor 模式；
   - `joint.armature = act.get_extra_inertia()`（即 JSON 的 `armature` 0.00063117）；
   - 把 `joint.damping` 和 `joint.frictionloss` 清零，之后每步由 BAM `compute()` 重新写入；
   - 设置 `forcerange = ±max(vin_range)·kt/R`；
   - `stiff_frictionloss=True` 时加硬摩擦约束（MuJoCo Warp 无 noslip 求解器，否则静摩擦会“软”导致关节缓慢漂移）。
   - `FittedBamActuator` 还继承 `FrictionDRBamActuator` 的 `friction_scale` 和 WonderDuck 的 `CommandHistory/CommandDelay`（用于训练中重置边界保留延迟历史和电机状态，避免 batch 重置时重置其他环境的执行器记忆）。`[源码：fitted_bam.py:21-44；friction_dr_bam.py:13-47；actuator/command_history.py]`

**一句话串起来**：策略动作 → `HOME + action` 关节位置目标 → 延迟队列 → 固件 P 律算占空比 → 实时电池电压（含负载跌落）→ 直流电机转矩（含反电动势）→ M6 摩擦预算 → MuJoCo 求解器积分为新的关节运动。这条链每一步都有仿真与真机的潜在差异，BAM 的目标就是把它们显式建模出来。

### 4.3.6 域随机化第一性原理：让策略学会“对差异不敏感”

**域随机化（Domain Randomization，DR）** 是在训练时主动改变仿真参数，让策略在大量略微不同的“环境/机器人”上练习：如果真机与标称仿真存在一定差异，只要差异落在训练覆盖的范围内，策略就有机会表现稳定。它不是作弊，而是把“不确定性”变成训练数据的一部分。`[推断：域随机化通用原理；项目实现源码]`

本项目速度任务的 DR 事件分三类（短跑日志 `EventManager` 与 `params/env.yaml` 确认）：

| 类型 | 什么时候发生 | 典型参数 | 设计含义 |
|---|---|---|---|
| `startup` | 环境启动时采样一次，整个训练/回合固定 | 足底摩擦系数、编码器偏置、躯干质心偏移、质量/惯量缩放、电池电压/内阻增益 | 模拟“这台机器人/这块电池/这次装配”的固定差异（不需要每回合变） |
| `reset` | 每个回合重置时重新采样 | 躯干质心扰动、头组件质心扰动、关节摩擦 scale、armature scale | 模拟每次重启后负载/温度/装配的小变化，防止策略记住某个具体偏差 |
| `interval` | 按时间间隔触发 | `push_robot` 每 3–6 秒给基座 x/y 速度 ±0.3 m/s 的扰动 | 模拟被推、被撞、地面不平，训练恢复能力 |

**本项目 WonderDuck 速度任务的有效随机化参数（来自 2026-12-28 短跑 `params/env.yaml` 与源码）**：

| 随机化对象 | 事件/位置 | 有效范围 | 证据 |
|---|---|---|---|
| 初始基座位置/朝向 | `reset_base`（reset） | x∈[-0.5,0.5] m、y∈[-0.5,0.5] m、yaw∈[-3.14,3.14] rad；z=0.111848±0.005 m = [0.106848, 0.116848] m | `env.yaml:844-864`；`wonderduck_velocity_env_cfg.py:37-38` 覆盖 HOME 高度 ±5 mm |
| 初始关节位置/速度 | `reset_robot_joints`（reset） | `position_range=(0.0,0.0)`、`velocity_range=(0.0,0.0)`（保持 HOME；由 reset_base 随机化基座位姿） | `env.yaml:865-877` |
| 动作历史缓存 | `reset_action_history`（reset） | 清零/重置每步动作缓存，避免跨回合污染 action_rate 惩罚 | `microduck_velocity_env_cfg.py:369-372` |
| 足底摩擦 | `foot_friction`（startup） | 左右脚碰撞几何 `friction[0]` 采样范围 `(0.4, 1.5)`，`operation: abs`、配置中 `shared_random: true` | `env.yaml:1001-1063`；`wonderduck_velocity_env_cfg.py:40` |
| 编码器偏置 | `encoder_bias`（startup） | 每个关节偏置 `[-0.015, +0.015] rad`（±0.86°），每个环境固定；actor 看到带偏置的 `joint_pos`，critic 保持真实值 | `env.yaml:1068-1127`；`microduck_velocity_env_cfg.py:626-635` |
| 躯干质心（启动占位事件） | `base_com`（startup） | `ranges` 记录为 x/y `±0.025 m`、z `±0.03 m`，但 `asset_cfg.body_names` 是空元组 `()`（基础模板注释 "Set per-robot"）；本项目未找到对该事件 `body_names` 的覆盖，实际作用对象需运行时确认 `[VERIFY: base_com 在当前速度任务中是否作用于任何 body]` | `env.yaml:1131-1198`；`mjlab/tasks/velocity/velocity_env_cfg.py:256-268` |
| 躯干/头部质心（每回合） | `randomize_com` / `randomize_head_com`（reset） | 躯干 `trunk_base` 质心加 `±0.003 m`；头组件 `head_pitch/neck_pitch/head_yaw/head_roll/mouth` 各 body 质心加 `±0.003 m` | `env.yaml:1216-1346`；`wonderduck_velocity_env_cfg.py:38-39`；`tasks/geometry.py:6` |
| 质量/惯量 | `randomize_mass_inertia`（startup） | `pseudo_inertia` 的 `alpha_range` 约为 `[-0.0256466472, +0.0243950821]`，等价于质量/惯量缩放 `e^(2α) ∈ [0.95, 1.05]`（±5%） | `env.yaml:1350-1407`；源码：`microduck_velocity_env_cfg.py:452-469` |
| 关节摩擦 | `randomize_joint_friction`（reset） | `friction_scale ∈ [0.9, 1.1]`，乘在 BAM 摩擦预算上（每次先重置为 1.0 再采样，防止累积） | `env.yaml:1414-1470`；`tasks/mdp.py:3354-3382` |
| 转子惯量 armature | `randomize_armature`（reset） | 缩放范围 `[0.9, 1.1]`（±10%） | `env.yaml:1477-1535` |
| 间隔推力 | `push_robot`（interval） | 每 `3.0–6.0 s` 给基座 x/y 速度区间各 `[-0.3, 0.3] m/s` | `env.yaml:932-996`；`microduck_velocity_env_cfg.py:390-406` |
| 电池电压/内阻跌落 | BAM 执行器配置（startup 采样、训练全程固定） | `vin_range=(6.5, 8.2) V`，`vin_drop_gain_range=(0.0, 0.2) V/Nm`，`vin_min=6.0 V` | `env.yaml:146-152`；`bam/mjlab.py:83-91` |
| 执行器延迟 | BAM 执行器配置（每个环境随机） | 3–6 个物理步（15–30 ms），`delay_per_env_phase=True` | `env.yaml:136-140`；`fitted_control.py:23` |
| IMU 安装误差 | actor 观测函数（每个环境固定旋转） | 最大 6°；**同一**旋转同时作用于 `base_ang_vel` 和 `projected_gravity`；critic 保持真实值 | `microduck_velocity_env_cfg.py:592-602`；`tasks/mdp.py:3783-3802` |
| 观测噪声 | actor 观测项 | 经 WonderDuck 覆盖后：`base_ang_vel ±0.06`、`projected_gravity ±0.03`、`joint_pos ±0.01`、`joint_vel ±0.25` | `env.yaml:263-...`；`wonderduck_velocity_env_cfg.py:45-47` |
| 观测延迟 | actor 观测项 | `base_ang_vel`/`projected_gravity` 0–1 个控制步；`joint_vel` 固定 1 个控制步；`joint_pos` 0 | `env.yaml observations`；`microduck_velocity_env_cfg.py:560-613` |

**两个重要的“不要累积”原则**：

- mjlab 1.3.0 的 `dr.*` 操作（`operation="add"/"scale"`）在每次 reset 时从编译时默认值重新计算，天然非累积；项目注释专门记录了历史上自定义 randomizer 因累积而导致训练退化的问题。`[源码：microduck_velocity_env_cfg.py:408-412]`
- BAM 的关节摩擦不能直接用 `dr.dof_frictionloss`：BAM 每步自己在 `compute()` 里算摩擦，MuJoCo 的 `dof_frictionloss` 被清零，所以项目用 `randomize_bam_friction` 修改 `FrictionDRBamActuator.friction_scale`（先 `reset_friction_scale` 恢复到 1.0，再采样），并且必须有 `expand_bam_friction_fields` 启动事件来让 BAM 的 `dof_frictionloss`/`dof_damping` 字段按环境展开。`[源码：tasks/mdp.py:3340-3382；microduck_velocity_env_cfg.py:364-367,471-483]`

**未启用的 DR 开关（避免误读）**：`ENABLE_KP_RANDOMIZATION=False`、`ENABLE_KD_RANDOMIZATION=False`、`ENABLE_JOINT_DAMPING_RANDOMIZATION=False`、`ENABLE_BASE_ORIENTATION_RANDOMIZATION=False`。也就是说，当前速度任务不会随机化电机增益、关节阻尼或初始倾斜角；不要因为代码里有这些函数就以为它们生效了。`[源码：microduck_velocity_env_cfg.py:31-42]`

### 4.3.7 模型层的 61 维观测 / 14 维动作契约

第 3 章从策略角度解释了 61/14；从模型和执行器角度，契约这样落地：

- **14 维动作**来自 `target_names_expr=(r"^(?!passive_).*",)` 和 `sort_actuators=True`：正则排除所有 `passive_*` 关节（例如滚轮、backlash 铰链），只匹配 14 个驱动关节；`sort_actuators=True` 让 BAM 的执行器顺序与关节顺序一致。`[源码：wonderduck_constants.py:83-94；env.yaml:128-156]`
- **观测中的 `joint_pos`/`joint_vel`** 同样使用 `joint_names=(r"^(?!passive_).*",)`，所以维度固定为 14、顺序与动作一致；`joint_pos` 用 `joint_pos_rel`（减去 HOME 默认角）并且 actor 开启 `biased=True` 以模拟编码器偏置，critic 用 `biased=False` 真值。`[源码：microduck_velocity_env_cfg.py:620-633]`
- **HOME 参考角**从 `scene.xml` 的 `home` keyframe 读取，`WONDERDUCK_WALK_ROBOT_CFG.init_state` 使用 `WONDERDUCK_HOME_FRAME`；动作偏移量再由 `JointPositionAction` 的 `use_default_offset=True` 取 `default_joint_pos`。因此模型/配置文件里的 HOME 若改动，训练和导出 ONNX 的 `policy_joint_reference` 都会跟着变，checkpoint 的 `joint_contract` 会校验关节名和 HOME 是否一致（`runner.py:27-40,75-78`）。`[源码]`
- **策略元数据**：`policy_metadata.py` 把动作通道名、`default_joint_pos`、`policy_joint_reference`、`joint_stiffness`、`joint_damping` 写入 ONNX；`runner.py:68-73` 还写入 `collision_profile` 与标定信息，供部署/仿真回放读取。`[源码：policy_metadata.py:6-26；runner.py:55-73]`

## 4.4 核心概念与术语

下面术语首次系统出现在本章，已同步登记到 `learning/_harness/01_glossary.md`；第 3 章已有的 `关节`、`自由度`、`HOME 姿态`、`执行器/舵机`、`BAM`、`域随机化` 不再重复定义。

| 术语 | 中文解释 | 在本项目中的对应/数值 |
|---|---|---|
| MJCF（MuJoCo Modeling Format） | MuJoCo 的 XML 模型描述格式 | `robot.xml`、`scene.xml`、`scene_groundcontact.xml` 等 |
| 身体（body） | 一个刚体连杆节点，可带惯量、关节、几何、站点 | `robot.xml` 有 22 个 body（含 world 共 23） |
| 几何体（geom） | 参与碰撞或可视化的形状 | 117 个 robot geom；`*_collision` 为碰撞件 |
| 站点（site） | 附着在 body 上的标记坐标系，不参与动力学 | `imu`、`left_foot`、`right_foot`、`mouth_tip` |
| 自由关节（free joint） | 让刚体相对世界有 6 个平移/旋转自由度的根关节 | `trunk_base`：qpos 7 数/qvel 6 数 |
| 铰链关节（hinge joint） | 绕单轴旋转的 1 自由度关节 | 14 个 `<joint type="hinge">` |
| qpos / qvel | MuJoCo 的位置/速度状态向量 | 本模型 nq=21、nv=20 |
| 接触掩码（contype/conaffinity） | 用位掩码决定哪些几何体之间可以接触 | `walk`：脚 (1,3)，内部 (2,2)，其他 (0,0) |
| 接触维度（condim） | 接触约束维数：1=法向；3=法向+2 切向摩擦 | 项目接触配置使用 `condim=3`（全接触 servo 壳部分用 `condim=1`） |
| 摩擦优先级（priority） | 接触对采用哪一侧摩擦参数的优先级 | 地面/脚接触设 `priority=1` |
| 碰撞配置（contact profile） | 任务选择哪些零件参与碰撞的方案 | `walk`/`ground`/`full`；速度任务用 `walk` |
| 地面接触对齐（plane-mesh contact alignment） | 用自定义 Warp 内核复现 MuJoCo 原生平面-网格接触流形 | `plane_mesh_contact.py`；WonderDuck 速度任务对两脚启用 |
| 标定文件（calibration JSON） | 拟合得到的舵机参数文件 | `.../actuators/wonderduck.json`（M6 + `servo_p`） |
| M6 模型 | BAM 中带负载/Stribeck/二次摩擦项的电机模型变体 | JSON `"model": "m6"` |
| `servo_p` | 本项目选定的纯 P 固件控制格式标签 | JSON `"actuator": "servo_p"`；`SlewServoActuator` |
| 反电动势（back-EMF） | 电机转动产生的反向电压，使转矩随速度下降 | `τ = kt·V/R − kt²·q̇/R` |
| 库仑摩擦（Coulomb friction） | 与速度无关的常值干摩擦 | `friction_base`；JSON 0.011422 |
| Stribeck 摩擦 | 低速时摩擦较大、随速度上升而下降的现象 | `friction_stribeck`、`dtheta_stribeck`、`alpha` |
| 负载相关摩擦（load-dependent friction） | 摩擦随电机/外力矩变化的项 | `load_friction_*` 字段 |
| 黏性摩擦（viscous friction） | 与速度成正比的阻尼项 | `friction_viscous`；JSON 0.001725 |
| 电压跌落（voltage sag） | 电池/线路内阻在大负载下造成的供电电压下降 | `vin_drop_gain_range=(0.0,0.2)`，`vin_min=6.0` |
| 命令延迟（command delay/lag） | 策略目标到执行器实际响应之间的离散步数延迟 | 速度任务 3–6 物理步 = 15–30 ms |
| 编码器偏置（encoder bias） | 每个关节编码器零点的固定偏差 | `bias_range=(-0.015,0.015) rad`；actor 可见、critic 真值 |
| IMU 安装误差（IMU misalignment） | 仿真模拟的 IMU 安装角度偏差 | actor 观测最多 6° 的固定旋转 |
| 启动/重置/间隔事件（startup/reset/interval event） | 域随机化三类触发时机 | 见 4.3.6 表；`EventManager` |
| 齿轮间隙/回差（backlash/gear play） | 舵机减速箱中正反转之间的空行程 | 任务变体 `-Backlash-`；`gear_play.py` 给每关节加 `passive_*_backlash` 铰链（默认速度任务 `backlash_total_deg=0.0`） |

## 4.5 系统结构与数据流

### 4.5.1 从文件到仿真环境

```mermaid
flowchart TD
  XML["robot.xml（MJCF：body/joint/geom/site/inertial）"] --> SPEC["get_wonderduck_walk_spec()<br/>加载 MjSpec + add_walk_contacts()"]
  PROFILE["wonderduck_contact.py<br/>walk/ground/full 碰撞集合"] --> SPEC
  CAL["actuators/wonderduck.json<br/>M6 + servo_p 标定（SHA-256 校验）"] --> ACT["FittedBamActuatorCfg<br/>configure_calibration(..., 'official')"]
  ROBOT["WONDERDUCK_WALK_ROBOT_CFG<br/>init_state=HOME_FRAME, sort_actuators=True"] --> ENT["scene.entities['robot']"]
  SPEC --> ENT
  ACT --> ENT
  ENV["ManagerBasedRlEnv<br/>（joint_pos 动作项、观测项、传感器）"] --> SIM["MuJoCo Warp 物理步进（0.005s × decimation）"]
  ENT --> ENV
  DR["EventManager 域随机化<br/>startup/reset/interval"] --> SIM
  ENV --> OBS["actor 61 维观测 / critic 76 维观测"]
```

### 4.5.2 动作到关节转矩/运动的执行器管线

```mermaid
flowchart LR
  A["策略输出 14 维动作 a_t"] --> B["JointPositionAction:<br/>target = HOME + a_t×1.0"]
  B --> C["减去 encoder_bias（仿真模拟）"]
  C --> D["CommandDelay 延迟缓冲<br/>3–6 物理步（15–30ms）"]
  D --> E["SlewServoActuator 固件 P 律<br/>slew 限制 → 死区 → duty clamp"]
  E --> F["DC 电机：V=vin×duty，含电池跌落<br/>τ = kt·V/R − kt²·q̇/R"]
  F --> G["BAM M6 摩擦预算<br/>friction_base + Stribeck + 负载项 + quad<br/>× friction_scale（DR）"]
  G --> H["写入 MuJoCo joint：<br/>dof_frictionloss/dof_damping/armature"]
  H --> I["MuJoCo Warp 接触 solver<br/>4 个物理子步 → 新状态"]
```

这张图是第 3 章“控制循环”图的物理执行层放大版；任何一个节点参数有误，都会直接改变策略在仿真中的动力学，进而影响 sim2real。

## 4.6 本项目实操过程：只读核对模型、碰撞、标定和随机化

以下操作均在 `/home/kelly/WonderDuck_RL/wonderduck_rl` 下执行；只加载/读取模型与配置，不修改任何文件，也不训练。

### 4.6.1 读取 MJCF 编译后的模型统计

**导师已执行（你也可以复现）的只读检查：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
.venv/bin/python - <<'PY'
import mujoco
for p in ["src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/scene.xml",
          "src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/scene_groundcontact.xml"]:
    m = mujoco.MjModel.from_xml_path(p)
    print(p.split('/')[-1], "nq", m.nq, "nv", m.nv, "nu", m.nu,
          "nbody", m.nbody, "ngeom", m.ngeom, "njnt", m.njnt, "nsite", m.nsite,
          "nsensor", m.nsensor, "mass", round(float(m.body_mass.sum()), 5),
          "timestep", m.opt.timestep, "integrator", m.opt.integrator,
          "nkey", m.nkey, "key", m.key(0).name)
PY
```

**本机实测结果摘要：**

| 项目 | `scene.xml`（`robot.xml`） | `scene_groundcontact.xml`（`robot_groundcontact.xml`） |
|---|---|---|
| `nq / nv / nu` | 21 / 20 / 14 | 21 / 20 / 14 |
| `nbody / ngeom / njnt / nsite / nsensor` | 23 / 118 / 15 / 4 / 6 | 23 / 118 / 15 / 4 / 6 |
| 总质量 | 0.78034 kg | 0.78034 kg |
| 物理步长 / 积分器 | 0.005 s / implicitfast（枚举值 3） | 同左 |
| keyframe | 1 个：`home` | 同左 |
| 活跃碰撞 geom 数（模型加载后） | 9（含 ground；机器人 8 个） | 15（含 floor；机器人 14 个；差异见 4.3.3） |
| 说明 | 用于默认查看/场景 | 6 个地面/头部/嘴部碰撞几何在 XML 中预先开启；CPU 回放场景使用 |

**注意**：上表的“活跃碰撞 geom 数”是直接加载 `scene*.xml` 的 XML 默认值；训练速度任务实际使用的是 `robot.xml + add_walk_contacts`（见 4.6.2），不是直接编译 `scene_groundcontact.xml`。

### 4.6.2 验证三种碰撞配置的活跃几何

**导师已执行的只读检查：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
.venv/bin/python - <<'PY'
import sys, mujoco
sys.path.insert(0, 'src')
from mjlab_microduck.wonderduck.robot import wonderduck_contact as wc
base = "src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/robot.xml"
for name, fn in [("walk", wc.add_walk_contacts),
                 ("ground", wc.add_ground_contacts),
                 ("full", wc.add_full_contacts)]:
    spec = mujoco.MjSpec.from_file(base)
    fn(spec)
    m = spec.compile()
    active = [m.geom(g).name for g in range(m.ngeom)
              if m.geom_contype[g] or m.geom_conaffinity[g]]
    print(name, len(active), active)
PY
```

**本机实测结果：**

- `walk`：**9 个**活跃机器人碰撞几何：`battery_cell_self_collision`、`board_mount_self_collision`、`power_board_self_collision`、`left_knee_self_collision_0`、`right_knee_self_collision_0`、`left_foot_collision`、`right_foot_collision`、`left_foot_upper_collision`、`right_foot_upper_collision`
- `ground`：**19 个**活跃几何（在上述基础上增加 `trunk_base_self_collision_1/2`、`trunk_base_ground_collision`、左右 `hip_roll_ground_collision`、左右 `hip_pitch_full_4_collision`、`head_bottom_ground_collision`、`head_roll_ground_collision`、`mouth_ground_collision` 等）
- `full`：**43 个**活跃几何（包含 `*_full_*` 零件和 `*_servo_collision` 舵机壳等）

**如何确认速度任务用的是 `walk`**：打开 `params/env.yaml` 的 robot 配置可看到 `spec_fn: !!python/name:mjlab_microduck.wonderduck.robot.wonderduck_constants.get_wonderduck_walk_spec ''`；而 `runner.py` 导出 ONNX 时调用 `training_contact_profile(robot_cfg.spec_fn)` 得到字符串 `"walk"` 并写入 ONNX 元数据 `collision_profile`。`[本机实测：env.yaml:126；源码：contact_profiles.py:9-23；runner.py:68-70]`

### 4.6.3 读取标定 JSON 和短跑日志中的执行器实际配置

**请你执行：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
python3 -c "import json; d=json.load(open('src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json')); print({k:d[k] for k in ('model','actuator','kt','R','armature','error_gain_ratio','max_velocity','q_offset','command_delay','friction_base','friction_stribeck','friction_viscous','dtheta_stribeck','alpha')})"
grep -n 'BamActuator' ../learning/labs/stage2_reproduction/short_trial_stage2.log | head -3
grep -nE 'delay_min_lag|delay_max_lag|vin_range|vin_drop_gain_range|vin_min|kp_fw' logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/env.yaml | head -15
```

**预期/本机实测结果：**

```text
JSON 关键值：
{"model": "m6", "actuator": "servo_p", "kt": 0.37865889463616276,
 "R": 2.693919963478532, "armature": 0.0006311692946518165,
 "error_gain_ratio": 0.21832355753825228, "max_velocity": 100.0,
 "q_offset": -0.058722808482383586, "command_delay": 0.003034389286993531,
 "friction_base": 0.011422072103829199,
 "friction_stribeck": 2.1093956920384148e-07,
 "friction_viscous": 0.0017253682942783327,
 "dtheta_stribeck": 0.9802298940666753, "alpha": 0.6551807241305062}

短跑日志：
[BamActuator] model='m6' joints=14 kt=0.3787 R=2.6939 vin=range=(6.5, 8.2)
  drop_gain_range=(0.0, 0.2) force_limit=±1.15Nm friction_base=0.0114
  friction_viscous=0.0017 envs=256 device=cuda:0

env.yaml：
delay_min_lag: 3
delay_max_lag: 6
vin: null
kp_fw: 15.0
vin_range: (6.5, 8.2)
vin_drop_gain_range: (0.0, 0.2)
vin_min: 6.0
```

> **提示**：不要只看 `wonderduck_constants.py` 里的 `_ACTUATORS` 就下结论。`_ACTUATORS` 默认含 `vin=7.7`、`vin_range=(6.4,8.4)`、`delay 1–2`，但 `make_velocity_config()` 是先从基础 MicroDuck 配置复制 actuator，再执行 `configure_calibration(cfg, parameters, "official")` 覆盖延迟为 3–6 等字段，并重新指定标定路径；最终生效值必须看 `params/env.yaml` 和启动日志（本机实测 `vin=null` → 使用 `vin_range` 6.5–8.2，`delay 3–6`）。`[源码：wonderduck_velocity_env_cfg.py:29-36；fitted_bam.py:93-123；本机实测 env.yaml/日志]`

### 4.6.4 核对域随机化事件是否真的启用

**请你执行：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
grep -nE '^  (reset_base|reset_robot_joints|push_robot|foot_friction|encoder_bias|base_com|randomize_com|randomize_head_com|randomize_mass_inertia|randomize_joint_friction|randomize_armature|expand_bam_friction_fields|ground_contact_alignment):' \
  logs/rsl_rl/wonderduck_velocity/2026-12-28_22-13-44_velocity/params/env.yaml
```

**预期结果**：11 个事件都能找到；结合 4.3.6 的范围表可确认 `startup`/`reset`/`interval` 三类都存在。若某个 `ENABLE_*` 开关为 `False`，对应事件不会出现在 `env.yaml`（例如 `randomize_motor_gains`、`randomize_joint_damping`、`randomize_base_orientation` 均未出现）。

### 4.6.5 比较 `robot.xml` 与 `robot_groundcontact.xml`

**请你执行（只读 diff）：**

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
diff -u src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/robot.xml \
        src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/robot_groundcontact.xml | \
  grep -E '^[+-].*ground_collision|^[+-].*self_collision' | head -20
```

**预期**：会看到约 6 组 `contype="0" conaffinity="0"` 与 `contype="1" conaffinity="3"` 的差别（涉及 `trunk_base_ground_collision`、左右 `hip_roll_ground_collision`、`head_bottom_ground_collision`、`head_roll_ground_collision`、`mouth_ground_collision`）；其余文件内容（包括所有网格、关节、限位、质量）相同。注意 diff 可能因为换行格式显示较多行，可用 `diff -w`（忽略空白）观察结构差异。`[本机实测：规范化行尾后仅 6 行成对差异]`

## 4.7 关键代码讲解

### 4.7.1 资源路径、SHA-256 校验与 HOME 读取：`resources.py`

文件 `src/mjlab_microduck/wonderduck/robot/resources.py` 是模型/标定资源的单一入口：

```python
ROBOT_DIRECTORY = Path(__file__).with_name("wonderduck").resolve()
ROBOT_XML = ROBOT_DIRECTORY / "mujoco/robot.xml"
BAM_CALIBRATION_PATH = ROBOT_DIRECTORY / 'mujoco/actuators/wonderduck.json'
BAM_CALIBRATION_SHA256 = 'dc24ebc614f8ff7572848aab0976abe4362aab098e5a7c4d75680a21c02ba58d'
BAM_DEFAULT_KP_FW = 15.0
SCENE_XML = ROBOT_DIRECTORY / "mujoco/scene.xml"
```

- `require_current_calibration()` 校验标定文件路径必须是公开标定且 SHA-256 等于 `BAM_CALIBRATION_SHA256`；不匹配直接抛 `ValueError`，防止训练使用未经批准的电机参数。`[源码:21-29]`
- `home_joint_positions()` 解析 `robot.xml` 的 `./worldbody//joint` 得到 14 个关节名，再读取 `scene.xml` 中 `key name="home"` 的 `qpos`，断言有 1 个浮动根、14 个关节、qpos 长 21，返回后 14 个数（跳过前 7 个基座位姿）作为 `{joint_name: angle}`。`[源码:67-79]`
- `model_identity()` 记录模型/标定/显示/网格文件及其 SHA-256，用于版本追溯（不是本章重点，但说明模型来源被哈希锁定）。`[源码:51-64]`

### 4.7.2 WonderDuck 机器人配置与执行器默认值：`wonderduck_constants.py`

关键对象：

```python
# 1) HOME 帧
WONDERDUCK_HOME_BASE_HEIGHT = float(
    ET.parse(_required_asset(_ROBOT_XML)).find("worldbody/body[@name='trunk_base']").get("pos").split()[2]
)  # 0.111848115018488 m
WONDERDUCK_HOME_FRAME = EntityCfg.InitialStateCfg(
    joint_pos=home_joint_positions(), joint_vel={".*": 0.0})

# 2) WonderDuck 行走模型
WONDERDUCK_WALK_ROBOT_CFG = EntityCfg(
    spec_fn=get_wonderduck_walk_spec,   # robot.xml + add_walk_contacts
    init_state=WONDERDUCK_HOME_FRAME,
    sort_actuators=True,
    collisions=(),
    articulation=EntityArticulationInfoCfg(
        actuators=(_ACTUATORS,), soft_joint_pos_limit_factor=0.9),
)
```

- `_ACTUATORS` 是基于上游参考执行器构造的 `FittedBamActuatorCfg`，默认设置 `json_path=.../wonderduck.json`、`kp_fw=15.0`、`vin=7.7`、`vin_range=(6.4,8.4)`、`delay_min_lag=1`、`delay_max_lag=2`、`motor_name=None`、`model=None`。`[源码:66-81]`
- `WONDERDUCK_CONTACT_ROBOT_CFG` 使用 `get_wonderduck_contact_spec` → `add_ground_contacts`；`FULL_CONTACT_ROBOT_CFG` 使用 `get_full_contact_spec` → `add_full_contacts`；`make_wonderduck_contact_robot_cfg(delay_min_lag=..., delay_max_lag=...)` 允许不同任务只替换执行器延迟而不改几何/限位/观测契约。`[源码:97-147]`
- 再次强调有效值：WonderDuck 速度任务的 `make_velocity_config()` 是在基础 MicroDuck 配置的 actuator 上做 `replace(... json_path=...)` 并调用 `configure_calibration(..., "official")`，所以最终 `params/env.yaml` 是 `vin_range 6.5–8.2`、`delay 3–6`；`_ACTUATORS` 的默认值服务于其他任务或作为基线。`[源码：wonderduck_velocity_env_cfg.py:29-36；configure_calibration 见 fitted_bam.py:93-123]`

### 4.7.3 碰撞配置函数：`wonderduck_contact.py` / `contact_profiles.py`

- `add_ground_contacts(spec)`：`robot_geometries(spec)` 先遍历属于 `trunk_base` 子树的所有 geom，把它们 `contype=conaffinity=0`；再按 `GROUND_CONTACT_GEOMS` 设 `(1,3)`、按 `SELF_COLLISION_GEOMS` 设 `(2,2)`；设 `condim=3`、`priority`、`friction[0]=1.`；再替换脚底板/髋支撑/小腿的部分网格为完整网格；最后设置 `GROUND_UPPER_FOOT_GEOMS` 的 `(1,3)` 和 priority。`[源码:90-123]`
- `add_walk_contacts(spec)`：先调用 `add_ground_contacts`，再把脚上部 priority 置 0，`_select_complete_foot_meshes`，最后**遍历所有机器人几何**重构掩码：只有 4 个脚几何（左右脚底板+脚上部）为 `(1,3)`，只有 `WALK_SELF_COLLISION_GEOMS`（两小腿+后部三件）为 `(2,2)`，其余全部 `(0,0)`。`[源码:126-137]`
- `add_full_contacts(spec)`：在 ground 基础上把 `*_full_*` 和特定 `*_foot_upper_collision` 等改成 `(1,3)`；跳过 `DISABLED_CONTACT_GEOMS` 和已被复合件替代的零件；给 servo 壳设 `condim=1`；添加 `head_mount`/`jaw_mount` 排除对。`[源码:140-164]`
- `contact_profiles.py`：`training_contact_profile(spec_factory)` 根据 `spec_fn` 的函数名返回 `"walk"`/`"ground"`/`"full"`，并处理 `GearPlaySpec` 包装；`policy_contact_profile(path, role)` 从 ONNX 元数据或文件名/角色推断 CPU 回放应采用哪个碰撞配置，读不到时抛出 `ValueError` 提示提供带 `collision_profile` 元数据的导出文件。`[源码:9-73]`
- `apply_contact_profile(spec, wonderduck=True, profile=...)`：CPU 仿真加载场景时按训练配置重新应用接触规则（保证 `infer_policy.py` 回放和训练一致）。`[源码:88-122]`

### 4.7.4 BAM 标定加载与控制律：`fitted_control.py` / `fitted_bam.py` / `friction_dr_bam.py`

1. **标定校验**：`validate_actuator_parameters(value)` 只接受 `actuator ∈ {"identified","servo_p"}` 且 `model == "m6"`；检查 `kt/R/armature/dtheta_stribeck/alpha` 为正、数值有限等。WonderDuck 的 `wonderduck.json` 正是 `"actuator": "servo_p"`。`[源码：fitted_control.py:191-199]`
2. **控制类选择**：`servo_actuator_class(parameters)` 检查是否含 `error_gain_ratio` 和 `max_velocity`（本项目都有），若都有且为正则返回 `SlewServoActuator`（带目标斜率限制的纯 P 控制器）。`[源码:91-100]`
3. **`SlewServoActuator.compute_control`**：`del dq`（纯 P，D=0），先用 `q_target_smooth ± max_velocity*dt` 限制目标变化，计算 `outside = |smooth - q| > deadband_rad`，`duty = error_gain * error_gain_ratio * kp * (smooth - q)`，deadband 外才输出，最后 `clamp(duty, -max_pwm, max_pwm)` 返回 `vin * duty`。`[源码:69-88]`
4. **BAM 模型加载与摩擦**：`FittedBamActuatorCfg.build()` 读 JSON，若 `actuator == 'servo_p'` 在 `servo_actuator_registry(parameters)` 上下文中构造 `FittedBamActuator`（临时把 `servo_p` 类注册进 BAM 的 `actuators` 注册表，结束后恢复，避免影响其他模型）。`[源码：fitted_bam.py:47-56；fitted_control.py:103-114]`
5. **摩擦预算与 DR 接口**：`FittedBamActuator._compute_friction_budget()` 基于 `FrictionDRBamActuator` 的 `friction_scale` 乘数实现 WonderDuck 方向性负载摩擦；`FrictionDRBamActuator._compute_friction_budget()` 的 `base * fs` 把每个环境的 `friction_scale` 乘到 BAM 的与速度无关摩擦预算上；`randomize_bam_friction()` 每次 reset 先恢复 1.0 再采样 `scale_range`。`[源码：fitted_bam.py:32-44；friction_dr_bam.py:28-53；tasks/mdp.py:3354-3382]`
6. **配置入口 `configure_calibration(env, parameters_path, delay_mode, backlash_total_deg=0.)`**：
   - 校验 `env.sim.mujoco.timestep == 0.005`（否则延迟比较失效）；
   - `delay_mode` 映射到 `DELAY_STEPS`；
   - 用 `calibration_firmware(value)` 取 `kp`（`servo_p` + Slew 时是 15.0）；
   - 替换 robot 的执行器配置并设置 `json_path/kp_fw/delay_min_lag/delay_max_lag`；
   - 返回元数据 `path/sha256/delay_mode/delay_steps/fitted_delay_s/firmware/q_offset_applied=False`，可供 ONNX 元数据/审计使用；
   - 若 `backlash_total_deg != 0`，调用 `configure_gear_play` 给每个关节加 `passive_<joint>_backlash` 铰链（`gear_play.py`，范围 ±total_deg/2）。默认速度任务 `backlash_total_deg=0`，所以不启用回差变体。`[源码：fitted_bam.py:93-128；gear_play.py:33-125]`

### 4.7.5 域随机化函数的实现要点：`tasks/mdp.py`、`microduck_velocity_env_cfg.py`

- `expand_bam_friction_fields` 本身是空函数，作用是通过装饰器/事件框架声明 BAM 会写的模型字段 `dof_frictionloss`、`dof_damping` 需要按环境展开（否则所有环境共享同一缓冲区）；速度任务必须在 `startup` 注册它。`[源码：tasks/mdp.py:3340-3352；microduck_velocity_env_cfg.py:361-367]`
- `randomize_bam_friction`：对匹配的 `FrictionDRBamActuator` 调用 `reset_friction_scale(env_ids)` 再 `set_friction_scale(env_ids, samples)`；不对 BAM 执行器以外的执行器做事（No-op）。`[源码:3354-3382]`
- `reset_action_history`：重置 `_prev_leg_actions`/`_prev_neck_actions` 等动作速率缓存到当前动作或 0，防止新回合被上一回合末动作误导。`[源码:274-330]`
- `robot_state_is_nan`：检查关节位置/速度、根位置/四元数/线速度/角速度、接触力等的 `isfinite`，任一非有限即终止该环境并重置，避免 NaN 进入策略网络；配置在 `terminations["nan_state"]`。`[源码:1105-1146；microduck_velocity_env_cfg.py:378-386]`
- `base_ang_vel_imu_misaligned` / `projected_gravity_imu_misaligned`：从每个环境的固定随机旋转四元数 `_imu_misalignment_quat(env, max_angle_deg)` 出发，对真实角速度/投影重力做旋转，仅用于 actor 观测（critic 不经过这两个函数）。`[源码:3783-3802]`
- `make_velocity_config()` 的 WonderDuck 覆盖：`foot_friction` 范围改为 `(.4, 1.5)`；`randomize_joint_friction.func = randomize_bam_friction`；`ground_contact_alignment` 启动事件绑定到左右 `foot_collision`；actor 观测噪声改 `base_ang_vel ±0.06`、`projected_gravity ±0.03`、`joint_pos ±0.01`；`twist` 命令换成 `MotionSequenceCommandCfg`；`head_pose.zero_command_prob = 0.25`。`[源码：wonderduck_velocity_env_cfg.py:27-66]`

### 4.7.6 策略元数据与部署契约：`policy_metadata.py` / `runner.py`

`runner.py` 在每次 `save()` 自动导出 ONNX 时：
- 调用 `export_policy_to_onnx()`，附加 `collision_profile: "walk"`；
- 调用 `environment_calibration(env.cfg)` 取标定信息并附加；
- 附加 `policy_metadata.get_policy_metadata()` 产出的关节名、HOME 偏移、参考姿态、关节刚度/阻尼。`[源码：runner.py:42-73；policy_metadata.py:6-26]`

这意味着部署/回放时，ONNX 不只是网络权重，还携带“动作通道顺序、HOME、所用碰撞配置、标定”这些模型层契约信息；第 7、10 章会查看具体字段。

## 4.8 为什么这样设计

| 设计选择 | 本项目做法 | 理由 | 代价/注意事项 |
|---|---|---|---|
| 模型用 MJCF + 程序化碰撞配置 | `robot.xml` 保留完整零件，`wonderduck_contact.py` 按任务名函数在加载时重写 `contype/conaffinity/condim/priority` | 同一个机器人模型可派生不同接触口径；避免为每个任务复制整套 XML 网格；碰撞选择可测试、可审计 | 原始 XML 的 `contype/conaffinity` 很容易误导读者；必须以 `spec_fn`/profile 为准；改动碰撞会改变奖励和可学行为 |
| `walk` 只留脚 + 少量内部碰撞 | 9 个活跃碰撞几何（完整脚掌 + 小腿 + 后部三件） | 行走任务关心脚与地面接触；关闭无关碰撞可减少求解器开销和假接触，防止策略利用“身体碰撞”投机 | 摔倒时身体可能穿透地面（行走任务用 `fell_over` 终止处理）；不能直接复用到倒地/起身任务 |
| `ground`/`full` 分级 | 19 / 43 个活跃碰撞几何，`full` 排除安装面/蓝色支架 | 站立、坐站、拾取、倒地恢复需要真实的身体/头部/嘴部/任意零件接触；按任务需求平衡真实性和速度 | 碰撞几何越多，GPU 求解成本/数值难度越高；`full` 有特定排除对，不能简单理解成“全部打开” |
| 完整脚掌网格 | 脚底板 + 脚上部替换为完整脚掌/上部网格 | 避免只碰撞脚踝壳导致接触面积/支撑面错误，这是 sim2real 的关键 | 需要确认真机脚垫的实际几何与摩擦；CPU 回放必须按 `collision_profile` 应用同一套（`contact_profiles.py`） |
| 地面接触对齐 | 对两脚平面-网格接触使用 `NativePlaneMeshContactFilter` | 让 MuJoCo Warp GPU 接触流形与 MuJoCo CPU native 一致，减少仿真内部差异 | 自定义 Warp kernel 增加复杂度；启动时必须在随机化后安装并重建 physics graph |
| BAM 电压控制 + DC 电机模型 | JSON 参数化 `kt/R/armature/...` + `servo_p` 纯 P 律 | 舵机在小机器人上是 sim2real 最大误差源之一；直接反馈电压/反电动势/摩擦/延迟比理想 PD 更接近真实 | 标定文件 SHA-256 被硬性校验；参数/协议变更需同步校验；不能随意改 JSON |
| 纯 P + 目标斜率限制 + 死区 | `SlewServoActuator`：`max_velocity=100`、死区 ≈0.176° | 模拟真实固件行为（目标平滑、编码器分辨率/死区、纯 P），避免策略学到理想 PD 才有的高频响应 | `error_gain_ratio` 等参数来自拟合；更换硬件/标定必须重新核对 |
| M6 摩擦项 + 摩擦缩放 DR | `friction_base` + Stribeck + 负载项 + 二次 + 黏性；`friction_scale` 0.9–1.1 | M6 覆盖静摩擦/低速/负载依赖；DR 使策略对真实减速箱/装配差异鲁棒 | BAM 接管后 MuJoCo 原生 `dof_frictionloss` 被清零；必须用 BAM 专用随机化；注意不要重复累积 |
| 电池电压/内阻 DR | `vin_range 6.5–8.2 V`、`vin_drop_gain_range 0–0.2`、`vin_min 6.0 V` | 真机电池电量/压降会改变最大转矩和响应；训练覆盖电压不确定性 | 电压范围/最小值需与真机电池实测匹配 `[VERIFY]`；范围过宽会降低性能上限 |
| 延迟 3–6 物理步 | `official` 档 15–30 ms，每环境随机/相位独立 | 真机控制回路/总线/舵机响应有延迟；固定小延迟会让策略过度依赖即时反馈 | 延迟档位与真机差异需实测验证 `[VERIFY]`；不要混淆 JSON `command_delay` 拟合值与离散延迟 |
| 编码器偏置/IMU 误差仅作用于 actor | actor 看到的 `joint_pos` 带偏置、IMU 旋转，critic 看真值 | 训练时让策略学会容忍传感偏差，同时 critic 保持稳定价值估计；部署时真实传感器也有偏差 | 偏置/误差范围（±0.015 rad、6°）是否覆盖真机需核对 `[VERIFY]`；不能把这些误差传给 critic 导致过度悲观 |
| 非累积 DR + 每环境字段展开 | `dr.*` 默认重建；`randomize_bam_friction` 先 reset；`expand_bam_friction_fields` 声明字段 | 防止随机化随 reset 叠加（会导致训练退化）；多环境共用模型字段必须展开 | 新增自定义 DR 时必须遵守 restore-then-apply；漏掉 expand 会静默退化 |
| 回差（Backlash）变体按需启用 | 每关节加 `passive_*_backlash` ±half 铰链，默认速度任务 `backlash_total_deg=0` | 真机减速箱有齿轮间隙；变体用于单独评估/训练 | 增加 14 个被动自由度，`passive_` 命名避免进入 14 维动作/观测；变体必须镜像基础模型以免混淆 A/B 比较 |

## 4.9 常见错误与排查方法

| 症状/常见错误 | 根因 | 诊断方法 | 正确处理 |
|---|---|---|---|
| 直接加载 `robot.xml` 看到 117 个 geom，以为 117 个都会碰撞 | 把 XML 声明当实际碰撞配置；`add_*_contacts` 会重写 `contype/conaffinity` | 用 4.6.2 脚本分别编译 `walk/ground/full` 并统计活跃 geom，或查看 `spec_fn` | 训练速度任务是 `walk`（9 个活跃机器人碰撞几何）；其余为 `ground`（19）/`full`（43） |
| 把 `scene_groundcontact.xml` 当成速度任务训练模型 | 速度任务 `create` 时用 `robot.xml + add_walk_contacts`，不是直接加载 scene 文件 | 查看 `params/env.yaml` `spec_fn: get_wonderduck_walk_spec`；`runner.py` metadata `collision_profile` | 速度任务用 `walk`；`scene_groundcontact.xml` 是 CPU 回放/可视化场景（内嵌 6 处地面接触），回放时按 `collision_profile` 应用 |
| 看到 `params/env.yaml` 里 `delay_min_lag: 3, delay_max_lag: 6` 与 `wonderduck_constants.py` 的 1/2 不一致 | `make_velocity_config()` 的 `configure_calibration(..., "official")` 覆盖延迟；`_ACTUATORS` 只是默认基线 | 用 4.6.3 的 grep 查 env.yaml 与日志；读 `wonderduck_velocity_env_cfg.py:29-36` | 以运行配置 `params/env.yaml`/启动日志为准；默认常量不能直接推断任务有效值 |
| 以为 `vin: null` 表示没有电源电压 | `None` 表示不使用固定 `vin`，改用 `vin_range` 每环境采样 | 查 `env.yaml` `vin_range`、`vin_drop_gain_range` 和 `[BamActuator]` 日志 | 有效电压是每环境从 6.5–8.2 V 采样并受负载跌落/6.0V 下限约束 |
| 以为 JSON `command_delay`（0.003 s）就是仿真延迟 | JSON 记录的是拟合延迟；仿真通过 `DELAY_STEPS` 离散档位控制 | 看 `configure_calibration` 的 `delay_mode` 和 `fitted_bam.py:110-123`；env.yaml 3/6 | 速度任务实际 3–6 物理步（15–30 ms）；`fitted_delay_s` 仅作元数据 |
| 以为 `q_offset` 已生效 | `configure_calibration` 返回 `q_offset_applied=False`，未应用到训练 | 看 `fitted_bam.py:121-123` 及 `fitted_control.py:250,296-297` | 不要在解释零位时把 `q_offset` 当成已生效校正；若需应用需查证并做实验 |
| 用 `dr.dof_frictionloss` 给 BAM 做摩擦随机化，结果没效果 | BAM 在 `edit_spec` 中清零 `dof_frictionloss`，并在每步 `compute()` 自己写摩擦；原生 `dr.dof_frictionloss` 是空操作 | 查看 `bam/mjlab.py:234-293` 和 `randomize_bam_friction` 注释 | 用 `randomize_bam_friction` 改 `friction_scale`；并确保 `expand_bam_friction_fields` startup 事件存在 |
| 训练一开始 OOM/很慢，怀疑模型/碰撞有 bug | 并行环境 + 高碰撞数/大地形/渲染开销 | 看启动日志 env 数、`EventManager`/活跃 geom，先用 256 环境小跑；查 `--env.scene.num-envs` | 冒烟试跑用 256 环境；显式指定 env 数；不要直接默认 4096 盲跑；检查是否误开 `full` 碰撞给行走任务 |
| 修改了 `robot.xml` 的 `<actuator>` 参数，训练效果没变 | BAM 接管执行器并重写 armature/forcerange/friction；XML `<position>` 参数不是 BAM 参数 | 查 `BamActuator.edit_spec` 源码；查 `params/env.yaml` 的 `json_path` 和执行器配置 | 修改执行器行为应改 JSON 标定（需校验 SHA-256）或 `fitted_control.py`/任务配置；改 XML 位置执行器参数无效 |
| 出现 `nan_state` 终止或训练崩 NaN | 物理接触/高冲击/数值不稳定，或观测/奖励未做 NaN 保护 | 查日志 `Episode_Termination/nan_state`、`robot_state_is_nan` 覆盖字段；检查 env 数/碰撞/初始高度/是否跳过 smoke test | 先用 256 环境短跑定位，保留日志；不要忽略 `nan_state` 指标；检查是否修改了接触/质量/延迟导致不稳定 |
| 把 `collision_profile` 切换了但仿真回放表现不同 | 回放场景没有按策略元数据/`--ground-contacts` 应用同一套接触；或 ONNX 缺少 `collision_profile` | 检查 ONNX metadata；查 `policy_contact_profile` 如何推断；对比 `apply_contact_profile` 的 profile | 使用 `scripts/export.py` 导出的带 `collision_profile` 元数据的 ONNX；按 profile 应用接触（第 7 章实操） |

## 4.10 动手练习

### 练习 4.1（模仿）：读出模型的“身份证”

**任务**：用 4.6.1 的命令加载 `scene.xml`，写出并解释：

1. `nq`、`nv`、`nu`、`njnt` 分别是多少？为什么 `nq` 比 `nv` 大 1？
2. 总质量是多少 kg？机器人有多少个 `<body>`？
3. `home` keyframe 的 `qpos` 长度是多少？前 7 个数代表什么，后 14 个数代表什么？

**参考**：见 4.3.1–4.3.2 和 4.6.1。

### 练习 4.2（拆解）：碰撞配置对照

**任务**：用 4.6.2 的命令分别编译 `walk/ground/full`，回答：

1. 三种配置的活跃机器人碰撞几何数分别是多少？
2. `walk` 相比 `ground` 少打开了哪些类型的几何？为什么行走任务敢关掉它们？
3. `ground` 和 `full` 的差别是什么？哪些几何在 `full` 中仍然被禁用？
4. `scene_groundcontact.xml` 和训练用的 `ground` 配置一样吗？请给出证据。

**提示**：对照 4.3.3 的集合说明和 `wonderduck_contact.py` 的 `DISABLED_CONTACT_GEOMS`、`add_full_contacts`。

### 练习 4.3（独立判断）：解释一次动作从策略到关节运动

**任务**：不看正文，按顺序写出以下 7 个环节，并各标注一个本项目源码/配置证据：

```text
策略输出 action → ? → ? → ? → ? → ? → MuJoCo 物理积分
```

然后回答：

1. `encoder_bias` 在哪一步被减去？为什么 actor 的 `joint_pos` 还带有偏置？
2. 为什么训练速度任务实际延迟是 3–6 个物理步，而不是 JSON 中的 `command_delay=0.003 s`？
3. 如果修改 `robot.xml` 中 `<position kp="50">` 的 `kp`，会影响训练结果吗？为什么？
4. 如果忘记注册 `expand_bam_friction_fields` 会有什么后果？

**参考答案方向**：`JointPositionAction` 计算 `HOME + a×1.0`；`apply_actions` 减去 `encoder_bias`；`CommandDelay`；`SlewServoActuator`；DC 电机（`kt/R/vin/反电动势`）；M6 摩擦 + `friction_scale`；写入 MuJoCo 字段并由物理步进积分。偏置只影响 actor 观测（critic 真值）而动作目标处减去偏置是为了模拟真机目标与编码器读数的关系。延迟档位由 `configure_calibration(..., "official")` 设置；XML position 参数被 BAM `edit_spec` 覆盖；忘记 expand 会导致多个环境共享摩擦字段、DR 失效/异常。

## 4.11 自测题

1. **MJCF 中 `<worldbody>`、`<body>`、`<joint>`、`<geom>`、`<site>` 分别承担什么角色？**
2. **为什么 nq=21 但自由度是 20？free joint 在 qpos/qvel 中各占几个数？**
3. **14 个 RL 关节的命名规律是什么？为什么嘴部舵机不在 14 维动作内？（结合第 1、3 章）**
4. **`walk`、`ground`、`full` 三种碰撞配置的活跃几何数和用途分别是什么？**
5. **`contype`/`conaffinity` 如何决定两个几何能否接触？`walk` 配置中脚和内部零件分别用什么掩码？**
6. **BAM 的 M6 模型至少包含哪几类摩擦？BAM 如何把摩擦写入 MuJoCo？**
7. **写出 BAM 的直流电机转矩公式，并解释反电动势项和 `kt`、`R`、`armature`、`vin` 各自的作用。**
8. **WonderDuck 速度任务的有效 `vin_range`、`vin_drop_gain_range`、`vin_min`、`kp_fw`、`delay` 是多少？请给出至少两个证据来源。**
9. **`encoder_bias`、IMU 安装误差、足底摩擦、躯干/头部质心、质量/惯量、关节摩擦/armature、推力分别属于哪类事件（startup/reset/interval）？**
10. **为什么 BAM 下不能直接用 `dr.dof_frictionloss`？`expand_bam_friction_fields` 和 `randomize_bam_friction` 各解决什么问题？**

### 参考答案（要点版）

1. `<worldbody>` 场景根；`<body>` 刚体连杆（质量/惯量/位姿/子树）；`<joint>` 连接父子的运动副；`<geom>` 碰撞/显示几何；`<site>` 附着标记坐标系（不参与动力学，供传感器/观测引用）。
2. free joint 的位姿用 3 个位置 + 4 个四元数共 7 个数存在 qpos，但旋转只有 3 个自由度；加上 14 个铰链 qpos=7+14=21，而速度自由度为 6+14=20（qvel 长度 20）。
3. 14 个驱动关节：0–4 左腿、5–8 颈/头、9–13 右腿；嘴部舵机不在 RL 观测/动作契约中（手册共 15 个舵机，RL 使用 14 个）。
4. `walk` 9 个（完整脚底板×2 + 脚上部×2 + 小腿×2 + 后部三件；速度任务）；`ground` 19 个（增加躯干底面/髋支撑/头底/嘴/躯干壳等地面接触；站立/坐站/拾取等）；`full` 43 个（几乎所有 `*_full_*` 和舵机壳，排除蓝色踝支架和部分内部安装面；任意部位着地/倒地恢复）。
5. 按位与：两个 geom 可接触当 `(contype_A & conaffinity_B) != 0` 或 `(contype_B & conaffinity_A) != 0`。`walk`：脚 (1,3)；内部小腿/后部三件 (2,2)；其余机器人 geom (0,0)。
6. 包括 Coulomb（`friction_base`）、Stribeck（低速度项）、负载相关（`load_friction_*` 及方向/二次项）和黏性（`friction_viscous` → damping）；BAM `edit_spec` 将关节改为 motor、armature 来自模型、清零 `dof_frictionloss/damping`，每一步 `compute()` 把当前摩擦预算写入 MuJoCo 的 `dof_frictionloss`/`dof_damping`。
7. `τ = kt·V/R − kt²·q̇/R`；`kt` 转矩常数（同时关联反电动势）、`R` 绕组电阻、`V = vin×duty` 供电电压、`armature` 转子侧附加惯量（写入关节 armature）。反电动势项使转速越高可用转矩越小。
8. `vin_range=(6.5,8.2) V`、`vin_drop_gain_range=(0.0,0.2) V/Nm`、`vin_min=6.0 V`、`kp_fw=15.0`、延迟 `delay_min_lag=3, delay_max_lag=6` 物理步（15–30 ms）；证据：`params/env.yaml`（运行配置）与短跑日志 `[BamActuator]` 行、`fitted_control.py:23`、`wonderduck_velocity_env_cfg.py:36`。
9. startup：足底摩擦、编码器偏置、base_com、质量/惯量、电池电压/内阻跌落；reset：randomize_com、randomize_head_com、关节摩擦 `friction_scale`、armature 缩放；interval：push_robot（3–6 s 间隔，±0.3 m/s x/y）。
10. BAM 在 `edit_spec` 中把 MuJoCo 原生 `dof_frictionloss/damping` 清零，改由 `compute()` 每步写入，所以原生 `dr.dof_frictionloss` 是空操作。`expand_bam_friction_fields` 通过事件框架声明这些字段需按环境展开，否则多环境共享同一缓冲；`randomize_bam_friction` 修改 `FrictionDRBamActuator.friction_scale`（先恢复 1.0 再采样 0.9–1.1），实现 BAM 原生的每回合关节摩擦随机化且不累积。

## 4.12 阶段总结

### 已掌握（通过本章应能做到）

- 读懂 `robot.xml` 的 body/joint/geom/site/sensor/actuator/keyframe 结构；知道本机编译模型 nq=21、nv=20、nu=14、nbody=23、总质量 0.78034 kg、timestep=0.005 s、implicitfast、6 个传感器。
- 说出 14 个关节的顺序、机械限位（`jnt_range`）与 HOME 来源（`scene.xml` 的 `home` keyframe）；区分 `robot.xml`/`robot_groundcontact.xml`/`scene*.xml` 的用途。
- 区分 `walk`/`ground`/`full` 三种碰撞配置的实际活跃几何数与用途；知道速度任务用 `walk`、`robot.xml + add_walk_contacts`，以及地面接触对齐的作用。
- 解释 BAM 的电压控制律、DC 电机反电动势、M6 摩擦项、电池电压跌落、离散延迟与 `servo_p` 纯 P 参数；读懂 JSON 标定主要字段与 SHA-256 校验。
- 解释 WonderDuck 速度任务各项域随机化的类型、范围与设计目的（含 `encoder_bias`、IMU 6°、friction scale、armature、质心、质量、推力、延迟、电压）。
- 说明 61 维观测/14 维动作契约如何在模型/执行器层被保证，以及 ONNX 导出元数据里的 `collision_profile`/标定/关节参考信息。
- 能用只读脚本和 grep 核对模型统计、碰撞数量、标定关键值和 env.yaml 有效参数。

### 仍不确定 / 待验证

- `[VERIFY]` 标定 JSON 的 M6 参数和 `servo_p` 控制律是否完全匹配你手中这台 WonderDuck 的当前舵机/固件版本；不同硬件版本（标准/豪华/旗舰）需核对（阶段 7 前）。
- `[VERIFY]` 真机电池电压实际范围/内阻跌落是否落在 `vin_range 6.5–8.2 V`、`vin_drop_gain_range 0–0.2`、`vin_min 6.0 V` 内。
- `[VERIFY]` 真机 14 关节机械限位、编码器零点偏置范围（仿真 ±0.015 rad）和 IMU 安装偏差（仿真 6°）是否与真机实测一致。
- `[VERIFY]` 真机控制/通信延迟是否对应 3–6 个 5 ms 物理步（15–30 ms）；JSON `command_delay=0.003034 s` 与实际 bus/固件延迟关系需要真机测量。
- `[VERIFY]` `q_offset=-0.0587 rad` 未应用（`q_offset_applied=False`）是否会在部署/真机上需要另行标定。
- `[VERIFY]` `ground`/`full` 碰撞配置在具体其它任务（VelStand/SitStand/GroundPick/BallKick）中的调用与差异；本章只实测了三种 profile 的几何数和速度任务的 `walk` 路径。
- `[VERIFY]` `full` 配置下碰撞数量 43 对 GPU 训练速度/显存的影响未在本机正式训练中测量。
- `[VERIFY]` `robot_groundcontact.xml` 6 处预开启碰撞与 `add_ground_contacts()` 19 个地面接触几何之间差异的原因/历史演化（可能与旧任务/CPU 回放兼容有关），需结合任务文件逐一确认。

### 下一章依赖什么

第 5 章「RL 训练工程深读：mjlab/rsl_rl、任务配置、奖励、PPO 与课程」将直接使用本章的：
- `robot_groundcontact`/`walk` 接触与传感器定义（奖励如 `foot_clearance`、`air_time`、`self_collisions` 依赖它）；
- 14 关节顺序/HOME 与 `JointPositionAction` 动作契约（奖励 `pose`、`dof_pos_limits`、观测 `joint_pos/joint_vel` 依赖它）；
- 域随机化事件与 `event_manager` 机制（课程、日志中的 `Curriculum/*`、重置行为依赖它）。

在进入第 5 章前，请先完成 4.10 的三个只读练习，并确认你能回答：**“从策略的 14 维动作，到 MuJoCo 里实际关节运动，中间经过哪 6 个执行器环节？速度任务实际使用的延迟、电压、摩擦标定是多少？”** 如能用自己的话讲清，就可以继续。
