# 第 1 章：WonderDuck 项目全景、硬件组成与安全边界

> 本章对应工程阶段 0（项目审计与学习路线确认）。本章只做只读认识与整理，不安装依赖、不修改源码、不训练模型、不操作真机。

## 1.1 本章学习目标

读完本章，你应该能够：

1. 说清 `WonderDuck_RL` 仓库里四类资料的用途，并知道遇到问题该查哪一份。
2. 用一句话解释“强化学习训练 → 仿真推理 → 真机部署”这条链路以及每一环的输入输出。
3. 说出 WonderDuck 机器鸭的主要硬件组成、14 个受控关节与嘴部舵机的关系。
4. 区分**已确认事实**、**合理推测**和**待验证事项**，并说明证据来自哪里。
5. 画出项目全景图，并列出当前环境下最重要的一项阻塞风险（GPU，Graphics Processing Unit，图形处理器，驱动问题）。
6. 复述安全红线：哪些操作现在绝对不能做，真机测试前必须满足什么条件。
7. 清楚三个资料空间（项目仓库、RL_Toolbox、学习教材）的职责边界。

## 1.2 问题背景：为什么不能一上来就“跑命令”

想象你拿到一台双足机器人和一袋官方资料。最直接的做法是照着教程敲命令：装依赖、训练、部署。但这样做有三个风险：

- **看不懂结果**：命令可能“跑通”了，但你不知道每个数字、每个文件、每个报错代表什么；一旦环境或配置稍有变化就束手无策。
- **环境差异**：官方教程和本机系统不一定完全一致。本机是 Ubuntu 26.04、内核 7.0、RTX A4000，而官方教程只要求 Ubuntu 20.04 以上；直接照搬可能失败，需要先审计环境。
- **真机危险**：双足机器人可能失衡、关节堵转、舵机过热、按错误策略乱动。未经核对的策略放到真机上，可能损坏设备甚至伤人。

因此阶段 0 的原则是：**先调查、后行动；先仿真、后真机；以官方流程为基线；每次只推进一个可验证的小目标**。本章就是这次调查的整理结果，也是后续所有工作的“地图”。

## 1.3 第一性原理：从“想法”到“动作”的因果链

先把机器鸭拆成最小、最基础的因果链。

### 1.3.1 真机是怎么动起来的

```text
传感器读数（如惯性测量单元 IMU, Inertial Measurement Unit、关节编码器）
        ↓
策略（policy）：根据观测 observation 算出动作 action
        ↓
控制指令（目标角度）
        ↓
执行器 / 舵机（actuator / servo）：把指令变成关节力矩或角度
        ↓
机械结构（连杆、关节、脚掌）与地面相互作用
        ↓
身体姿态/速度发生变化 → 传感器读到新状态 → 循环继续
```

这条闭环每秒钟要重复很多次。本项目训练时的控制频率是 **50 Hz**，也就是每 20 毫秒（ms）读取一次观测、算一次动作、更新一次目标角。 [官方文档：教程 4.3]

要点：

- **策略**是一个“函数”：输入观测，输出动作。在强化学习里，它通常是一个神经网络。
- **观测**是策略的“眼睛”，不是摄像头画面，而是一串数字（例如机身角速度、重力投影、关节角、关节速度、上一步动作、用户指令等）。
- **动作**是策略的“手”，本项目输出 14 个数字，表示 14 个关节相对参考站姿（HOME 姿态）的增量。
- **执行器**不是理想的“给角度就到角度”：真实舵机会有电压限制、摩擦、延迟、负载跌落，这些差异决定了仿真能不能迁移到真机。

### 1.3.2 强化学习（RL，Reinforcement Learning）在做什么

强化学习可以概括为一个循环：

```text
策略看到观测 → 输出动作 → 仿真环境执行动作 → 环境给出奖励和新观测 → 更新策略 → 再试
```

- **奖励（reward）**是一个标量分数，告诉策略“刚才做得好不好”。例如“线速度越接近指令速度分越高”“摔倒扣分”。
- **回合（episode）**是一次从开始到结束（超时或摔倒等终止条件）的尝试。
- **PPO（Proximal Policy Optimization，近端策略优化）**是本项目使用的强化学习算法，它通过限制每次策略更新的幅度来让训练更稳定。 [官方文档：教程 4.3；源码：`params/agent.yaml` 中 `algorithm.class_name: PPO`]

把上亿次“试错”放到真机上做既慢又危险，所以训练在**仿真**里完成：把同一个机器人模型复制成 4096 份（环境 env），并行试错，每 250 轮保存一次训练存档（checkpoint）。 [官方文档：教程 4.3]

### 1.3.3 为什么需要仿真到真机迁移（sim2real）

sim2real（Simulation to Reality，仿真到真机迁移）指的是：把仿真中训练/验证过的策略用到真实机器人上。它难在“仿真和真机不完全一样”：

- 机械模型的尺寸、质量、质心、摩擦、关节限位可能有偏差；
- 舵机的电压、摩擦、响应延迟、负载特性不是理想模型；
- 真实地面、传感器噪声、装配误差、电池电量都会变化；
- 软件接口契约（关节顺序、观测维度、动作缩放、归一化）只要错一点，真机行为就会完全变形。

本项目用多项工程手段缩小这个差距：用 **BAM（Better Actuator Models）** 建模舵机特性、用**域随机化（Domain Randomization）** 在训练中随机化质量/摩擦/电压/延迟、固定 61 维观测和 14 维动作契约、导出带归一化器的 ONNX（Open Neural Network Exchange，模型交换格式）模型。 [源码：`wonderduck_constants.py`、`AGENTS.md`；官方文档：教程 4.3]

> **安全警告：** 仿真中能走路，**不等于**真机安全。真机上的任何测试都必须先有明确测试计划、支撑/防跌落措施、停止方法和回退方案。

## 1.4 核心概念与术语

本教材统一使用以下术语（与 `learning/_harness/01_glossary.md` 一致）。

| 术语 | 中文解释 | 在本项目中的具体对应 |
|---|---|---|
| 强化学习（RL, Reinforcement Learning） | 通过与环境交互、依据奖励调整策略以最大化长期回报的学习范式 | 训练 7 个 WonderDuck 任务（行走、起身、坐站等） |
| 策略（policy） | 根据观测输出动作的函数或神经网络 | 输入 61 维观测、输出 14 维动作增量的网络 |
| 观测（observation） | 策略每个控制步接收到的输入向量 | 61 维；48 维本体感知 + 13 维指令 [官方文档：教程 4.3] |
| 动作（action） | 策略输出的控制量 | 14 维；各关节相对 HOME 的增量，训练/导出侧缩放为 1.0 |
| 奖励（reward） | 每个控制步的标量反馈，引导策略学习 | 线速度跟踪、角速度跟踪、腾空时间、姿态正则等正负项 |
| 回合（episode） | 一次从初始状态到终止条件的完整交互 | 超时正常结束；摔倒或数值异常提前终止 |
| PPO（Proximal Policy Optimization，近端策略优化） | 本项目使用的 RL 算法，通过限制更新幅度稳定训练 | `rsl_rl` 实现，配置在 `params/agent.yaml` |
| `rsl_rl` | 基于 PyTorch（深度学习框架）的强化学习算法库 | 通过 mjlab 使用其 PPO/OnPolicyRunner 实现 |
| `mjlab` | 基于 MuJoCo Warp 的机器人 RL 训练框架 | 固定版本 1.3.0，`pyproject.toml` 依赖 |
| MuJoCo / MuJoCo Warp | 机器人物理仿真引擎 / 其 GPU 加速版本 | 训练在 GPU 上并行运行大量仿真环境 |
| MJCF（MuJoCo Modeling Format） | MuJoCo 的 XML 模型/场景格式 | `wonderduck/robot/wonderduck/mujoco/*.xml` |
| 关节（joint） / 自由度（DOF, Degree of Freedom） | 连杆间的运动连接 / 描述独立运动维度的数量 | 14 个驱动关节参与 RL 动作；嘴部舵机不在动作空间 |
| HOME 姿态 / `HOME_FRAME` | 训练和部署共用的参考站姿 | 实际目标角 = HOME + 动作 × 动作缩放 |
| 执行器 / 舵机（actuator / servo） | 把控制指令转换为关节运动的硬件部件 | 总线舵机，训练时用 BAM 建模 |
| BAM（Better Actuator Models） | 拟合真实舵机特性的执行器模型库 | 电压控制、摩擦、延迟、负载电压跌落 |
| 域随机化（Domain Randomization） | 训练时随机化物理/传感器参数，提高真机鲁棒性 | 质心、质量、摩擦、电压、延迟等 |
| sim2real（Simulation to Reality） | 从仿真迁移到真机的过程和差异处理 | 导出 ONNX、真机槽位加载、低速分级验证 |
| checkpoint / `.pt` | 训练存档，含网络权重、归一化器、优化器、迭代数等 | `logs/rsl_rl/wonderduck_velocity/<run>/model_*.pt` |
| ONNX（Open Neural Network Exchange） | 跨框架模型交换格式 | `model/*.onnx` 及 `scripts/export.py` 的导出产物 |
| 归一化器（obs normalizer） | 对观测做标准化的统计量 | 导出 ONNX 时被烘焙进计算图，部署不可遗漏 |
| 控制频率（Hz） | 策略每秒更新的次数 | 训练控制频率 50 Hz [官方文档] |
| 环境（env） | 仿真中一个独立的机器人实例及其任务逻辑 | 默认 4096 个并行环境 [官方文档/源码] |
| 轮次（iteration） | 采集一批数据并更新一次网络的计数单位 | `num_steps_per_env = 24`；每 250 轮存 checkpoint |
| `uv` / `.venv` | Python 包与环境管理工具 / 隔离的项目虚拟环境 | `uv sync` 建环境，`uv run` 执行命令；`.venv` 不能跨机器复制 |
| CUDA | NVIDIA GPU 并行计算平台 | 训练需要 CUDA 版 PyTorch（深度学习框架）与可用 NVIDIA 驱动 |
| CPU（Central Processing Unit，中央处理器） | 计算机的主处理器 | 本机为 Intel i7-13700（24 线程）；训练与运行命令在本机执行 |
| Git / Git LFS（Large File Storage） | 版本控制系统 / Git 大文件存储扩展 | Git 追踪项目变更；LFS 管理大 PDF（便携式文档格式）文件、训练工程包 zip、CAD（计算机辅助设计）文件 |
| IMU（Inertial Measurement Unit，惯性测量单元） | 测量机器人姿态/角速度等状态的传感器 | 机器人状态与策略观测的来源之一 |
| TOF（Time of Flight，飞行时间） | 飞行时间测距传感器 | 测量前方障碍距离，用于避障/跟随等上层功能 |
| API（Application Programming Interface，应用程序接口） | 软件/硬件/服务之间交互的接口 | 官方 `WonderDuck API接口.pdf` 定义 HTTP（超文本传输协议）/ WebSocket（全双工通信协议）控制与状态接口 |
| SSH（Secure Shell，安全外壳协议） | 加密远程登录与文件传输协议 | 通过 SSH 登录机器人上传/回退策略或执行 `robotctl` |
| actor / critic（策略网络 / 价值网络） | 强化学习中的策略网络与价值估计网络 | 本项目 actor 输入 61 维观测输出 14 维动作；critic 用于训练时估计价值 |
| 多层感知机（MLP, Multi-Layer Perceptron） | 由全连接层组成的神经网络结构 | 本项目 actor/critic 均为 `MLPModel`，隐藏层 `[512, 256, 128]` |
| `robotd` | 机器人端控制守护进程（daemon，常驻后台服务） | 加载策略、连接硬件与上层接口 |
| `robotctl` | 机器人端命令行控制工具 | 查看/应用策略、健康检查、卸力等 |
| WonderDuck Studio | 网页端管理与调试平台 | 直连地址 `192.168.149.1:8090` |
| 模型槽位（policy slot） | 运行时按用途划分的策略位置 | `walk`、`stand`、`sitstand`、`ground_pick`、`kick_left`、`kick_right` |
| 热切换 / 回退 | 不重启机器人即可替换槽位策略 / 恢复到上一版或出厂默认 | 网页或 SSH 操作 `robotd` |
| 训练工程包 | 与官方 Ubuntu 教程 4.3 匹配的 RL 工程压缩包 | `2 软件工具/5 模型训练工程包/wonderduck_rl.zip` |
| 源码资料包 | 本地源码快照压缩包 | `3 源码资料/wonderduck_rl-main.zip`（RL）和 `wonderduck-main.zip`（运行时） |

## 1.5 系统结构与数据流

### 1.5.1 三个资料空间的职责边界

```mermaid
flowchart TB
    subgraph WD["WonderDuck_RL 项目仓库"]
        DOC["官方教程/工具/源码/硬件资料"]
        PROJ["真实实验记录、配置索引、项目教材、_harness"]
    end
    subgraph TB["RL_Toolbox 知识资产库（独立 GitHub 仓库）"]
        ASSET["去项目化的知识卡片 / Playbook / 故障案例 / 实验方法 / 工具 / 模板"]
    end
    subgraph LT["learning/textbook（本项目教材）"]
        BOOK["按 Textbook Builder 工作流逐章编写的连续教材"]
    end
    WD -->|"实践产生真实证据"| BOOK
    WD -->|"验证后提炼可复用经验"| ASSET
    ASSET -->|"检索、引用适用条件"| PROJ
    BOOK -->|"引用资产但不复制正文"| ASSET
```

- `WonderDuck_RL`：保存项目代码/配置索引、真实实验记录、硬件/接口事实、项目教材和项目专属 Harness。
- `RL_Toolbox`：保存经过整理、去项目化、标明证据/适用边界/验证状态的可复用资产。目前只完成初始化（提交 `fde2840`），**暂无正式经验资产**。 [本机实测：2026-12-28]
- `learning/textbook/`：本教材连续章节；`learning/_harness/` 保存术语表、风格指南、目录状态和状态账本。

### 1.5.2 项目全景与数据流

```mermaid
flowchart LR
    subgraph 本地资料["本地 WonderDuck_RL 仓库"]
        T1["1.教程资料：官方教程/API/部署"]
        T2["2 软件工具：训练工程包/APP/WonderRL/烧录"]
        T3["3 源码资料：运行时源码 + RL 源码"]
        T4["4 硬件资料：CAD/原理图/舵机资料"]
    end

    subgraph 训练推理["训练与仿真推理链路（wonderduck_rl 训练工程包）"]
        CFG["7 个 WonderDuck 任务配置<br/>61D 观测 / 14D 动作 / 奖励 / 课程"]
        SIM["mjlab + MuJoCo Warp 仿真<br/>MJCF + BAM 舵机模型 + 域随机化"]
        PPO["PPO（rsl_rl）训练<br/>每 250 轮保存 .pt"]
        EXP["scripts/export.py<br/>归一化器烘焙进 ONNX"]
        INF["play / infer_policy.py<br/>仿真回放与评估"]
        CFG --> SIM --> PPO --> EXP --> INF
        EXP --> ONNX["ONNX 策略"]
    end

    subgraph 真机["真机链路（WonderDuck 硬件）"]
        HW["RK3566 主控 + AT32 控制器<br/>14 关节舵机 + 嘴部舵机<br/>IMU/TOF/摄像头/7.4V 电池"]
        RD["robotd 运行时<br/>6 个策略槽位热切换"]
        UI["WonderDuck Studio 网页 / SSH / robotctl / API"]
        UI --> RD --> HW
    end

    T1 --> CFG
    T2 --> CFG
    T3 --> RD
    T4 --> HW
    ONNX --> RD
```

### 1.5.3 本地仓库四大资料区

| 资料区 | 主要内容（本机实测目录与文件） | 用途 |
|---|---|---|
| `1.教程资料/` | `1 使用手册.pdf`、`2.WonderDuck Studio 使用说明.pdf`、`3 强化学习基础.pdf`、`4.1 WonderRL应用.pdf`、`4.2 WonderDuck 训练与仿真推理(Windows版本).pdf`、`4.3 WonderDuck 训练与仿真推理(Ubuntu版本).pdf`、`5.WonderDuck 真机部署.pdf`、`6.WonderDuck 手柄控制.pdf`、`附录/WonderDuck API接口.pdf`、`附录/WonderDuck 维护指南.pdf`、`附录/WonderDuck偏差调试教程_x264.mp4` | 官方操作与学习依据；本机 Ubuntu 优先参考 4.3 |
| `2 软件工具/` | 手机应用（APP，Application；安卓 APK、iOS 说明与二维码）、SSH 客户端 MobaXterm、镜像烧录工具、WonderRL Windows 安装包（0.1.32）、**`5 模型训练工程包/wonderduck_rl.zip`**、手柄地址修改工具 | 官方工具与**官方训练工程包** |
| `3 源码资料/` | `wonderduck-main.zip`（481 个条目的机器人运行时/守护进程 Rust 源码，含 `robotd`、`robotctl`、`duck-control`、`kinematics`、`odometry`、`mediad` 等）、`wonderduck_rl-main.zip`（450 个普通文件的 RL 源码快照） | 源码参考；**不要与训练工程包混用** |
| `4 硬件资料/` | `鸭子.stp`（CAD 整机模型，LFS 管理）、`HX-08LCM双轴磁编码舵机` 资料网页链接、`SCH_Wonderduck-EXP_V1.0(1).pdf`、`Wonderduck-PWR_V.0.pdf` | 硬件结构、电路与舵机资料 |
| 根目录说明文件 | `WONDERDUCK_LEARNING_PROMPT_v3.md`（未跟踪）、`learning/`（学习资料目录） | 学习协议与教材 Harness |

### 1.5.4 硬件组成

以下硬件事实来自官方 `使用手册.pdf` 与 `API接口.pdf` [官方文档]：

| 部件 | 作用 |
|---|---|
| RK3566 核心板 | 提供主要算力，是上层主控（运行机器人系统、`robotd` 等） |
| RK3566 扩展板 | 连接扩展接口与传感器/外设 |
| AT32 控制器 | 底层运动控制相关控制器 |
| 总线舵机（HTS-01A 控制嘴部，其余关节舵机） | 驱动各关节运动；RL 动作空间使用其中 14 个驱动关节 |
| 7.4V 2200mAh 10C 锂电池 | 整机供电；电压随电量变化会影响舵机出力 |
| TOF 传感器 | 测距，用于避障/跟随等上层功能 |
| 800 万像素摄像头模组 | 视觉数据，配合识别/追踪功能 |
| 扬声器 | 开机提示音、音效等 |

**关节数量要点**：官方手册列出右腿 5 个（10–14）、左腿 5 个（20–24）、头颈与嘴部 5 个（30–34），共 15 个舵机；但强化学习策略的 14 维动作**不包含嘴部舵机**，嘴部在运行时保持不动。 [官方文档：教程 4.3；使用手册]

对于标准版/豪华版/旗舰版的具体配件差异（例如手柄、翅膀），手册有说明；**你手上的具体版本与当前设备状态尚未确认** [VERIFY: 阶段 7 前核对版本、电池与舵机状态]。

### 1.5.5 真机部署链路（先理解，不操作）

根据官方教程 5 与 API 文档 [官方文档]（API 即应用程序接口，HTTP 为超文本传输协议，WebSocket 为全双工通信协议）：

```mermaid
flowchart LR
    PC["电脑（浏览器或 SSH）"] -->|"上传 walk.onnx / 应用更新"| STUDIO["WonderDuck Studio :8090<br/>或 model_deploy.py"]
    STUDIO --> ROBOTD["robotd<br/>校验并写入策略槽位"]
    ROBOTD --> SLOT["模型槽位：walk / stand / sitstand /<br/>ground_pick / kick_left / kick_right"]
    SLOT --> SERVO["舵机/电机执行动作"]
    ROBOTD -->|"状态回传"| API["HTTP / WebSocket API"]
    PC -->|"robotctl policy list / health / robot relax"| ROBOTD
```

- 直连模式下机器人热点网络地址（IP, Internet Protocol）为 `192.168.149.1`，Studio 网页端口 `8090`，SSH 用户 `wonderduck`；默认热点/登录凭据请查阅官方教程或设备说明（不在本教材中复制）。 [官方文档]
- 策略文件有固定契约：**61 维观测输入、14 维动作输出**；不匹配的文件会被拒绝，不会覆盖正在运行的策略。 [官方文档：教程 5]
- 更新流程会让机器人先“休息”（坐下并收回姿态），校验文件后再更新并自动站起；支持替换与恢复默认模型回退。**现阶段只学习链路，不进行任何真机操作。**

## 1.6 本项目实操过程（阶段 0 只读审计记录）

本节记录 2026-12-28 实际执行过的只读检查与结果，作为后续对照基线。所有命令均为只读或写入 `/tmp` 临时目录，未改动项目文件。

### 1.6.1 确认仓库根目录与 Git 状态

```bash
pwd
git status --short --branch
git log --oneline -5
git remote -v
```

- **目的**：确认位于 `WonderDuck_RL` 根目录，检查分支、未提交修改和远程地址，保护你的未提交内容。
- **参数说明**：`status --short --branch` 用简短格式显示修改与分支；`log --oneline -5` 看最近 5 条提交；`remote -v` 看远程仓库。
- **实际结果** [本机实测]：
  - 路径 `/home/kelly/桌面/WonderDuck_RL`
  - 分支 `main`，跟踪 `origin/main`
  - 最近提交 `e87f030 初始化提交:WonderDuck 机器鸭完整资料`
  - 远程 `origin https://github.com/gaokunjie/WonderDuck_RL.git`
  - 未跟踪文件仅有 `WONDERDUCK_LEARNING_PROMPT_v3.md`（你的 Prompt 文件）
- **常见失败原因**：不在仓库根目录会报 `not a git repository`；如果看到其他 `M`/`A`/`D` 文件说明有未提交修改，必须先询问并保护，不要直接覆盖。

### 1.6.2 检查 Git LFS 大文件是否完整

```bash
git lfs version
git lfs ls-files
git lfs fsck
```

- **目的**：确认大文件不是只有“指针文本”，而是真正下载了内容。
- **参数说明**：`ls-files` 列出被 LFS 跟踪的文件，前面的 `*` 表示本地已拉取对象；`fsck` 校验对象完整性。
- **实际结果** [本机实测]：
  - `git-lfs/3.7.1`
  - 3 个 LFS 文件均显示 `*`：
    - `1.教程资料/1 使用手册.pdf`
    - `2 软件工具/5 模型训练工程包/wonderduck_rl.zip`
    - `4 硬件资料/鸭子.stp`
  - `git lfs fsck` 输出 `Git LFS fsck OK`
  - 进一步计算本地文件的 SHA-256（一种文件哈希摘要算法，用来校验内容是否一致），与 Git 中 LFS pointer 的 oid（对象标识符）完全一致（`1 使用手册.pdf` 约 108 MB、训练工程包 zip 约 124 MB、`鸭子.stp` 约 471 MB）。
- **为什么要检查**：如果没有真正拉取 LFS 对象，用文本编辑器打开 PDF/zip 会看到类似下面的几行文本，而不是真正的文件内容：

  ```text
  version https://git-lfs.github.com/spec/v1
  oid sha256:...
  size ...
  ```

  这就是所谓的 **LFS pointer**，它只是“凭证”，不是文件本体。
- **常见失败原因**：未安装 `git-lfs` 或克隆时未拉取对象；在离线环境无法拉取。**本机当前已完整，不需要重新拉取。**

### 1.6.3 盘点顶层目录和压缩包

```bash
ls -la
find . -maxdepth 4 -not -path './.git/*' -printf '%y %10s %p\n' | sort -k3 | head -200
unzip -l "2 软件工具/5 模型训练工程包/wonderduck_rl.zip" | head -120
unzip -l "3 源码资料/wonderduck_rl-main.zip" | head -120
unzip -tq "2 软件工具/5 模型训练工程包/wonderduck_rl.zip"
unzip -tq "3 源码资料/wonderduck_rl-main.zip"
```

- **目的**：看清资料分布、压缩包内文件结构并确认压缩包未损坏。
- **参数说明**：`find` 限制深度为 4 避免输出海量网格文件；`unzip -l` 只列出不解压；`-tq` 静默测试压缩包完整性。
- **实际结果** [本机实测]：
  - 顶层有 4 个中文资料目录和 2 个说明文件；`.gitattributes` 把上述 3 个大文件交给 LFS。
  - 两个 zip 均 `No errors detected in compressed data`。
  - 训练工程包（`2 软件工具/5...`）解压后 **484 个普通文件**，包含：
    - `wonderduck_rl/model/` 下 6 个出厂 ONNX；
    - `wonderduck_rl/logs/rsl_rl/wonderduck_velocity/` 下 3 个训练 run、共 8 个 `.pt` 存档；
    - `robot_groundcontact.xml`、`scene_groundcontact.xml` 等 WonderDuck 场景文件；
    - `PORTABLE_README.md`、`WINDOWS.md`、27 个测试文件。
  - 源码资料包 `wonderduck_rl-main.zip` 解压后 **450 个普通文件**，相对训练工程包**缺少** groundcontact 场景 XML、`model/`、`logs/`、`PORTABLE_README.md` 等文件。
- **结论**：官方教程 4.3 要求“从工程包中取出 `wonderduck_rl`”，所以**后续训练基线统一使用训练工程包**；源码快照仅作参考/对照。 [官方文档：教程 4.3；本机实测]

### 1.6.4 读取官方教程与工程说明

使用 `pdftotext -layout` 将关键 PDF 提取到 `/tmp/wd_pdf_text/`（临时目录，不改项目）后阅读，并用 `unzip -p` 读取 zip 内文件，不需要解压到项目目录。核心收获：

- 官方教程 4.3（Ubuntu）给出完整流程：检查 NVIDIA 驱动 → 安装 `uv` → 解压训练工程包并 `uv sync --frozen` → 校验 CUDA 版 PyTorch → `uv run --no-sync list-envs` 确认任务 → 256 环境 5 轮短跑试跑 → 4096 环境 10000 轮正式训练 → TensorBoard/viser 观察 → 导出 ONNX → `infer_policy.py` 仿真回放。 [官方文档]
- 训练工程包的 `README.md`、`PORTABLE_README.md`、`AGENTS.md` 说明工程结构、已训练权重、常见坑与奖励设计经验。 [源码/项目文档]
- 教程 5 说明真机部署的网页/SSH 两条路径、模型槽位和回退方法。 [官方文档]

### 1.6.5 本机环境检查（重点：GPU 驱动阻塞）

```bash
cat /etc/os-release
uname -a
lscpu | grep -E 'Model name|^CPU\(s\)'
free -h
df -h .
lspci | grep -Ei 'vga|3d|nvidia|amd'
nvidia-smi
lsmod | grep -i nvidia
dpkg -l | grep -iE 'nvidia|cuda'
which uv && uv --version
python3 --version
git lfs version
```

- **目的**：了解操作系统、CPU/内存/磁盘、GPU 硬件与驱动/内核模块状态、Python 与工具链版本。
- **实际结果** [本机实测]：

| 项目 | 结果 | 判断 |
|---|---|---|
| 操作系统 | Ubuntu 26.04.1 LTS，Linux `7.0.0-48-generic`，x86_64 | 高于教程基线 Ubuntu 20.04+，兼容性 `[VERIFY]` |
| CPU | 13th Gen Intel Core i7-13700，24 线程 | 满足 |
| 内存 | 30 GiB（可用约 21 GiB） | 满足教程 16 GB+ |
| 磁盘 | 1.8 TB，可用约 1.6 TB | 满足教程 15 GB+ |
| GPU 硬件 | `lspci` 识别到 NVIDIA RTX A4000（GA104GL） | 具备 NVIDIA 独立显卡 |
| GPU 驱动 | 已安装 `nvidia-driver-595-open` 595.99.02，但其内核模块是为 `7.0.0-42-generic` 构建的；当前内核是 `7.0.0-48-generic` | **驱动模块未加载** |
| `nvidia-smi` | 报错：`NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver` | **当前 GPU 不可用于训练** |
| 内核模块 | `lsmod | grep nvidia` 无输出；`/dev/nvidiactl` 存在，但无 `/dev/nvidia0` | 与驱动未加载一致 |
| 显存 | 驱动未工作，暂时无法读取 | `[VERIFY: 修复驱动后用 nvidia-smi 确认]` |
| uv / Python | `uv 0.13.6`；uv 管理目录有 Python 3.12.16；系统 `python3` 是 3.14.4 | 工程要求 `>=3.12,<3.13`，必须用 uv 管理的 3.12，不能用系统 3.14 |
| Git LFS | `3.7.1` | 满足 |

> **提示：** 你已选择方案 A：在阶段 1 于本机处理 GPU 驱动/内核匹配问题。本轮只做了诊断，没有执行任何安装/重启/修改驱动操作。

## 1.7 关键代码讲解（关键文件与配置）

### 1.7.1 训练工程包的目录结构（整体视图）

以下为训练工程包内 `wonderduck_rl/` 的简化结构（省略了大部分网格资源与普通脚本）：

```text
wonderduck_rl/
├── README.md                  # 上游工程说明（任务、仿真、导出、发布）
├── PORTABLE_README.md         # 中文便携工程说明：换机准备、自检、续训、权重列表、常见坑
├── WINDOWS.md                 # Windows 适配说明（本机 Ubuntu，仅作参考）
├── AGENTS.md                  # 工程约定与奖励设计经验（重要设计变量/不变量）
├── pyproject.toml             # 依赖、Python 版本约束、uv 配置、命令入口
├── uv.lock                    # 依赖版本锁定
├── docs/                      # 任务设计与训练 checkpoint 说明
├── model/                     # 6 个出厂 ONNX 策略
├── logs/rsl_rl/               # 训练存档（3 个 run、8 个 .pt + 对应 yaml/事件文件）
├── scripts/                   # export.py、infer_policy.py、play_latest.py 等
├── tests/                     # 27 个 CPU 回归测试
└── src/mjlab_microduck/
    ├── tasks/                 # 共享 MDP、奖励、观测、随机化与 Microduck 任务
    ├── robot/                 # Microduck 模型、常量、测试台
    ├── actuator/              # 摩擦/延迟执行器等通用实现
    ├── export.py              # checkpoint → ONNX（烘焙归一化器）
    ├── train_cli.py           # train 命令入口
    └── wonderduck/            # WonderDuck 专属实现
        ├── tasks/             # 7 个 WonderDuck 任务配置与奖励/指令/课程
        ├── robot/             # wonderduck MJCF、标定 json、网格、碰撞配置
        ├── actuator/          # BAM 标定与延迟/摩擦实现
        ├── teachers/          # 教师策略 ONNX
        ├── runner*.py         # 各任务训练运行器
        └── helpers            # 标定/元数据/CPU 执行器对照
```

### 1.7.2 关键文件逐个看

#### （1）`pyproject.toml`：工程“身份证”和依赖清单

[源码：`wonderduck_rl/pyproject.toml`]

- `requires-python = ">=3.12, <3.13"`：限定 Python 3.12，原因是依赖 `better-actuator-models`（BAM）对 Python 版本有约束。
- 核心依赖：`mjlab==1.3.0`、`warp-lang==1.12.0`、`better-actuator-models`（导入名 `bam`）、`onnxruntime>=1.24.4`、`torch==2.9.1` 等。
- `[project.entry-points."mjlab.tasks"]` 注册任务包，使得 `train`/`list-envs` 能发现 WonderDuck 任务。
- `[project.scripts]` 定义 `train`（训练入口）、`publish`、`duck-body`、`share-training` 等命令。
- 还包含针对不同系统/架构的 PyTorch CUDA 索引配置（Linux x86_64、Linux aarch64、Windows 不同处理）。

#### （2）`README.md` / `PORTABLE_README.md` / `AGENTS.md`：三份不同用途的说明

- `README.md`：上游 Microduck RL 工程主说明，介绍任务表、BAM 执行器、MJCF 模型、仿真与导出流程。 [项目文档]
- `PORTABLE_README.md`：中文换机说明，给出本工程包的权重列表、推荐权重 `2026-11-25_18-12-48_walk_v1_resume_shot/model_1000.pt`、出厂 6 模型回放命令和常见坑。 [项目文档]
- `AGENTS.md`：写给开发者的工程不变量与经验，例如 61 维观测布局、14 关节顺序、归一化必须烘焙进 ONNX、不要擅自加动作滤波、奖励符号约定等。后续做修改/实验时会重点参考。

#### （3）`src/mjlab_microduck/wonderduck/tasks/__init__.py`：任务注册表

[源码：`src/mjlab_microduck/wonderduck/tasks/__init__.py`]

这个文件通过 `register_mjlab_task(...)` 把任务名、环境配置、训练配置和运行器绑定在一起。例如行走任务：

```python
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Wonderduck",
    env_cfg=_velocity_env,
    play_env_cfg=_velocity_play_env,
    rl_cfg=_velocity_agent,
    runner_cls=VelocityRunner,
)
```

本工程共注册了 7 个 WonderDuck 任务：

| 任务 ID | 技能 |
|---|---|
| `Mjlab-Velocity-Flat-Wonderduck` | 平地速度跟踪行走 |
| `Mjlab-VelStand-Rough-Wonderduck` | 行走 + 摔倒恢复 |
| `Mjlab-StandUp-Flat-Wonderduck` | 从趴/仰/坐起身 |
| `Mjlab-SitStand-Flat-Wonderduck` | 坐 ↔ 站 |
| `Mjlab-GroundPick-Flat-Wonderduck` | 蹲下用嘴触地 |
| `Mjlab-BallKick-Left-Flat-Wonderduck` | 左脚踢球 |
| `Mjlab-BallKick-Right-Flat-Wonderduck` | 右脚踢球 |

选择任务时，命令里的任务名（例如 `Mjlab-Velocity-Flat-Wonderduck`）必须与这里注册的 ID **完全一致**，大小写敏感。 [源码/官方文档]

#### （4）`wonderduck_velocity_env_cfg.py`：行走任务的配置工厂

[源码：`src/mjlab_microduck/wonderduck/tasks/wonderduck_velocity_env_cfg.py`]

`make_velocity_config(*, play=False)` 负责创建行走任务的环境与训练配置：

- 基于共享的 `make_microduck_velocity_env_cfg`，再替换为 WonderDuck 专属机器人配置 `WONDERDUCK_WALK_ROBOT_CFG`；
- 通过 `require_current_calibration()` 加载经过校验的舵机标定文件；
- 设置训练/回放环境数与随机种子（非 play 时 `num_envs=4096`，play 时 1；`seed=42`）；
- 将 `agent.experiment_name` 设为 `"wonderduck_velocity"`（决定训练日志保存到 `logs/rsl_rl/wonderduck_velocity/`）；
- 创建 PPO 配置 `VelocityPpoCfg` 并启用对称性配置 `symmetry_cfg`；
- 调用 `configure_rewards(cfg, play=play)` 配置行走奖励。

#### （5）`wonderduck_constants.py` 与 `mujoco/actuators/wonderduck.json`：机器人模型与舵机标定

[源码：`src/mjlab_microduck/wonderduck/robot/wonderduck_constants.py`]

- 定义参考站姿 `WONDERDUCK_HOME_FRAME`（`home_joint_positions()`）与初始高度。
- 定义行走碰撞模型 `WONDERDUCK_WALK_ROBOT_CFG`、支撑接触碰撞模型 `WONDERDUCK_CONTACT_ROBOT_CFG`（用于起身/坐站/拾取/踢球等任务）。
- 执行器参数来自 `wonderduck.json` 标定（电感、电阻、摩擦、延迟等）与 `FittedBamActuatorCfg`；文件中可见 `kp_fw`、`vin=7.7`、`vin_range=(6.4, 8.4)`、`delay_min_lag=1`、`delay_max_lag=2` 等配置。
- 行走与接触场景 XML 分别对应 `robot.xml` 和 `robot_groundcontact.xml`。

#### （6）`logs/.../params/agent.yaml`：训练超参数快照

[源码/项目存档：`logs/rsl_rl/wonderduck_velocity/2026-11-25_18-12-48_walk_v1_resume_shot/params/agent.yaml`]

从这份已训练存档的参数文件可以确认：

- `algorithm.class_name: PPO`；`max_iterations: 10000`；`save_interval: 250`；`num_steps_per_env: 24`
- 策略网络（actor）与价值网络（critic）都是多层感知机模型 `MLPModel`，隐藏层 `[512, 256, 128]`，激活函数 `elu`（ELU, Exponential Linear Unit，指数线性单元），`obs_normalization: true`
- 学习率 `0.001`，调度 `adaptive`，`gamma: 0.99`，`lam: 0.95`，`entropy_coef: 0.01`，`clip_param: 0.2`
- `symmetry_cfg.use_mirror_loss: true`（对称性镜像损失）
- `experiment_name: wonderduck_velocity`

#### （7）`scripts/export.py` 与 `scripts/infer_policy.py`

- `scripts/export.py`：只是薄封装，实际调用 `mjlab_microduck.export.main`；负责把 `.pt` checkpoint 导出为 ONNX，并把观测归一化器烘焙进计算图。**不要手工转换 checkpoint。** [源码/项目文档]
- `scripts/infer_policy.py`：CPU MuJoCo 推理入口，用键盘控制 `/` 加载多个 ONNX 策略。关键参数（来自 `--help`/源码）：
  - `--walking`、`--standing`、`--sitstand`、`--ground-pick`、`--kick-left`、`--kick-right`：各技能 ONNX 路径；
  - `--new-cmd-obs`：使用 61 维新指令布局；
  - `--calibration`：使用 WonderDuck 拟合舵机标定（bare 形式默认 WonderDuck 标定）；
  - `--delay`、`--vin`、`--kp-fw`、`--ground-contacts`、`--scene`：匹配训练域的参数与场景；
  - `--lin-vel-x` 等：启动时初始速度指令。
- 出厂 6 个模型与本项目槽位对应：

| 文件（`wonderduck_rl/model/`） | 策略 | `infer_policy.py` 参数 |
|---|---|---|
| `velocity.onnx` | 行走 | `--walking` |
| `standing.onnx` | 站立 | `--standing` |
| `sitstand.onnx` | 坐站 | `--sitstand` |
| `model.onnx` | 地面拾取 | `--ground-pick` |
| `ball_kick_left.onnx` | 左脚踢球 | `--kick-left` |
| `ball_kick_right.onnx` | 右脚踢球 | `--kick-right` |

> **提示：** 这 6 个模型按 61 维观测与 `actuators/wonderduck.json` 舵机标定训练；官方教程与 `PORTABLE_README.md` 强调回放必须带 `--new-cmd-obs` 与 `--calibration`（以及 `--delay 1 --vin 8.0 --ground-contacts --scene ...scene_groundcontact.xml`），否则会出现原地磨、偏航漂或倒地爬不起来。 [官方文档：教程 4.3；项目文档：PORTABLE_README.md]

#### （8）`tests/` 与 `docs/`

- `tests/` 共 27 个测试文件，主要是 CPU 上的配置不变量与 MDP 函数回归测试（如 `test_infer_policy_wonderduck.py`、`test_nan_guard.py` 等），后续改代码前先跑测试可减少破坏契约的风险。 [源码/项目文档]
- `docs/` 含 `training_checkpoints.md`、`sitstand_policy.md`、`velstand_policy.md`、`roller_standup_policy_summary.md` 以及 `superpowers/` 设计文档，后续深读阶段使用。

### 1.7.3 一次训练/部署的数据流总结

```text
[任务配置 + 机器人 MJCF + BAM 标定]
        ↓ 环境创建（4096 并行环境）
[观测 61D] → [策略网络] → [动作 14D]
        ↓                        ↓
[仿真步进 50Hz] ←──────── [奖励/终止条件]
        ↓ 采样 24 步/环境 → PPO 更新（5 epochs, mini-batch 4）
[checkpoint .pt（含 actor/critic/归一化器/优化器/迭代数）]
        ↓ scripts/export.py（归一化器烘焙）
[ONNX 策略（输入 61D，输出 14D）]
        ├─→ scripts/infer_policy.py（CPU MuJoCo 仿真回放/评估）
        └─→ 真机 robotd 模型槽位（网页/SSH 上传、热切换、可回退）
```

> **说明：** 上图中的网络结构、训练轮次等数字来自本工程包内已有的 `params/agent.yaml` 与 `PORTABLE_README.md`；后续阶段会带你逐项读懂和实际运行。本章只需要先建立整体印象。

## 1.8 为什么这样设计

- **为什么先审计、后行动**：项目和系统状态是唯一工程事实来源；先确认 LFS、版本、硬件与环境，能避免在不完整或错误的前提下做实验。
- **为什么训练用 4096 个并行环境**：强化学习需要大量交互样本；GPU 并行仿真让试错速度足够快。 [官方文档]
- **为什么用 BAM 执行器模型和域随机化**：小型双足机器人对舵机特性非常敏感；如果执行器太理想、环境太固定，仿真学到的策略到真机就会失效。 [项目文档：AGENTS.md/README]
- **为什么固定 61 维观测、14 维动作并共享契约**：运行时的不同技能策略可以热切换（走/站/坐站/拾取/踢球），它们必须说同一种“输入输出语言”，否则无法在同一套机器人运行时里互换。 [项目文档：AGENTS.md；官方文档：教程 5]
- **为什么 `.pt` 不能直接给机器人**：`.pt` 是训练 checkpoint（含 critic、优化器、课程进度等训练状态），而部署需要推理格式 ONNX；并且 ONNX 必须通过 `scripts/export.py` 烘焙归一化器，否则策略看到的观测与训练时不一致。 [项目文档：AGENTS.md/教程 4.3]
- **为什么支持模型槽位热切换与回退**：每次只换一个槽位、只测一个动作，出问题时能立刻定位并回退到上一版或出厂默认模型，降低真机风险。 [官方文档：教程 5]
- **为什么把资料分成三个空间**：项目仓库保存真实上下文和证据，RL_Toolbox 沉淀去项目化的可复用经验，教材负责循序渐进地教学；三者的职责不同，避免重复维护和“项目经验冒充通用规律”。

## 1.9 常见错误与排查方法

| 症状 | 可能原因 | 诊断步骤 | 处理建议 |
|---|---|---|---|
| 打开 PDF/zip 只有几行 `version https://git-lfs...` | 只拿到了 LFS pointer，没拉取真实对象 | `git lfs ls-files` 看是否有 `*`；检查文件大小是否只有几百字节 | 在正确网络下按官方方式拉取 LFS；本机当前已确认完整，无需操作 |
| 照教程找不到 `scene_groundcontact.xml`、`model/` 或 `logs/` | 用了 `3 源码资料/wonderduck_rl-main.zip` 而不是训练工程包 | `unzip -l` 对比两个包是否含这些文件 | 统一以 `2 软件工具/5 模型训练工程包/wonderduck_rl.zip` 为训练基线 |
| `nvidia-smi` 报 `couldn't communicate with the NVIDIA driver` | 已安装的驱动内核模块与当前运行内核不匹配（本机：模块为 `7.0.0-42`，当前内核 `7.0.0-48`） | `uname -r`；`lsmod \| grep nvidia`；`dpkg -l \| grep nvidia` | **阶段 1 专门处理**（方案 A）；不要盲目重装或升级其他组件 |
| `python3 --version` 显示 3.14，`uv sync` 报 `requires-python` 不匹配 | 系统 Python 版本不符合工程要求 `>=3.12,<3.13` | 查看 `pyproject.toml` 的 `requires-python` 与 `uv` 管理的 Python 版本 | 使用 uv 管理的 Python 3.12；不要用系统 3.14；不要复制别人的 `.venv` |
| 把 `.pt` 当作部署文件，或手工转换 ONNX | 混淆训练 checkpoint 与推理模型格式；漏掉归一化器 | 查看教程 4.3/5 与 `scripts/export.py` 说明；核对 ONNX 元数据 | 一律使用 `scripts/export.py` 导出；部署前核对 61D/14D 契约与 sha256 |
| 认为“仿真里能走，真机就可以直接跑” | 忽略 sim2real 差异与硬件安全 | 检查是否做了行为检查、低速分级、支撑/看护与回退准备 | 遵守安全规则；真机必须按阶段 7/11 的流程分级验证 |
| 在错误目录或含中文/空格路径中执行命令失败 | 当前工作目录不对、引号遗漏、路径解析问题 | `pwd` 确认目录；给含空格/中文的路径加双引号 | 先 `cd` 到工程目录再运行命令；路径加引号 |
| `git add -A` 误把 Prompt 或无关文件提交进项目 | 未检查 `git status` 就批量暂存 | 先 `git status --short` 查看未跟踪/修改文件 | 提交前逐个确认；不要随意提交或修改 `WONDERDUCK_LEARNING_PROMPT_v3.md` 与未授权文件 |

## 1.10 动手练习

> 以下均为**只读**操作，不会安装依赖或修改任何项目文件。请你在终端中执行并把输出/答案告诉我。

### 练习 1：亲自核验仓库与两个压缩包

**请你执行**：

```bash
cd /home/kelly/桌面/WonderDuck_RL
pwd
git status --short --branch
unzip -l "2 软件工具/5 模型训练工程包/wonderduck_rl.zip" | tail -5
unzip -l "3 源码资料/wonderduck_rl-main.zip" | tail -5
unzip -l "2 软件工具/5 模型训练工程包/wonderduck_rl.zip" | grep -E 'model/.*\.onnx|scene_groundcontact\.xml'
unzip -l "3 源码资料/wonderduck_rl-main.zip" | grep -E 'model/.*\.onnx|scene_groundcontact\.xml' || echo "源码包中没有这些文件"
```

- **目的**：自己验证“两个包内容不同”的结论，并熟悉 `unzip -l` 只读查看压缩包。
- **预期结果**：
  - `pwd` 显示项目根目录，`git status` 显示 `main...origin/main` 以及未跟踪的 `WONDERDUCK_LEARNING_PROMPT_v3.md`（后续还有 `learning/`）。
  - 训练工程包列出 6 个 `model/*.onnx` 和 `scene_groundcontact.xml`；源码包不会列出这些文件。
- **常见失败原因**：路径中的空格/中文未加引号导致 `unzip` 找不到文件；不在项目根目录。如果报 `command not found: unzip`，请告诉我实际输出。

### 练习 2：用自己的话画数据流（纸上或文字即可）

请在不看本章的情况下，写出以下三个问题的答案：

1. 训练时，一个策略从“观测”到“产生动作”再到“保存 checkpoint”的数据流是什么？
2. 仿真推理（`infer_policy.py`）和真机部署（`robotd`）分别加载什么格式的模型文件？它们的输入输出维度是多少？
3. 为什么仿真里训练好的 `.pt` 不能直接复制到机器人的模型槽位？

**提示**：答案分别在 1.7.3、1.4 和 1.8 节。

### 练习 3：安全判断

判断以下说法是否正确，并说明理由：

1. “我在仿真里让机器鸭成功走了 10 米，所以可以直接把 ONNX 放到真机上让它跑。”
2. “真机测试时，只要策略文件是官方的，就不需要准备停止或回退方案。”
3. “为了让 `uv sync` 成功，我可以把 `pyproject.toml` 的 Python 版本改成系统自带的 3.14。”

**提示**：三句话都不正确；理由分别涉及 sim2real/分级验证、安全预案与回退、官方依赖约束（不应擅自修改项目配置）。

## 1.11 自测题

1. **强化学习的基本循环包含哪几个要素？**
2. **本项目策略的观测维度和动作维度分别是多少？动作是什么含义？**
3. **本项目使用的仿真物理引擎和 RL 算法分别是什么？**（请引用证据位置）
4. **写出本地训练工程包与 `3 源码资料/wonderduck_rl-main.zip` 的三点区别。**
5. **什么是 Git LFS pointer？为什么要把 LFS 文件拉全？**
6. **本机 `nvidia-smi` 失败的直接原因是什么？**（至少说出两个命令证据）
7. **真机上的 6 个模型槽位分别是什么？** 模型更新失败时旧策略会怎样？
8. **为什么导出 ONNX 必须使用 `scripts/export.py`？**
9. **说出至少三条真机安全规则。**
10. **WonderDuck_RL、RL_Toolbox 和 learning/textbook 各自负责什么？为什么不要把所有内容都放进 RL_Toolbox？**

### 参考答案（提示版）

1. 策略根据观测输出动作，环境执行后给出奖励和新观测，策略据此更新并继续试错（对应 1.3.2）。
2. 61 维观测、14 维动作；动作是 14 个关节相对 HOME 姿态的增量（1.4、1.7）。
3. mjlab + MuJoCo Warp 仿真，PPO（rsl_rl）；证据：`pyproject.toml`、`params/agent.yaml`、教程 4.3。
4. 训练工程包有 `model/` 6 个 ONNX、`logs/` 训练存档和 `robot_groundcontact.xml`/`scene_groundcontact.xml`；源码包缺少这些；文件数也不同（484 vs 450 个普通文件）。
5. LFS pointer 是 Git 中保存的大文件引用文本（含 oid/size），不是文件本体；不拉取对象就无法打开真实 PDF/zip/CAD。
6. 已安装的 NVIDIA 内核模块为 `7.0.0-42-generic` 构建，而当前内核是 `7.0.0-48-generic`；`lsmod | grep nvidia` 无输出、`nvidia-smi` 报无法与驱动通信。
7. `walk`、`stand`、`sitstand`、`ground_pick`、`kick_left`、`kick_right`；校验失败或内容不匹配时旧策略仍在运行。
8. 它会把观测归一化器烘焙进 ONNX 计算图；手工转换或漏掉归一化器会导致部署时观测不一致。
9. 例如：仿真优先、真机后置；未经验证的策略不直接驱动真机；不绕过限位/急停/安全保护；真机测试需低速度、小幅度、短时、支撑/看护、可立即停止/断电/卸力并准备回退（第 8 节 Prompt 安全规则）。
10. WonderDuck_RL 保存项目代码/配置索引、真实实验记录与项目教材/Harness；RL_Toolbox 保存去项目化、可复用、标注证据和状态的知识资产；`learning/textbook` 是系统教学教材。职责不同，避免重复维护，也避免把项目私有信息或未经抽象的项目细节混入通用资产库。

## 1.12 阶段总结

### 已掌握（通过本章应能做到）

- 说出 `WonderDuck_RL` 本地仓库四大资料区的用途，以及训练工程包和源码资料包的区别。
- 描述“训练 → checkpoint → ONNX → 仿真推理/真机部署”的完整数据流。
- 说出 WonderDuck 的主要硬件组成、14 个 RL 关节与嘴部舵机的关系、真机 6 个模型槽位。
- 区分已确认事实（附证据）与待验证事项，并知道当前 GPU 驱动/内核不匹配是首要阻塞项。
- 复述安全边界与“先调查、后行动；先仿真、后真机”的原则。
- 知道三个资料空间的职责边界。

### 仍不确定 / 待验证

- `[VERIFY]` NVIDIA 驱动修复后 `nvidia-smi` 显示的显存、驱动是否满足官方要求及 PyTorch CUDA 可用性。
- `[VERIFY]` Ubuntu 26.04 上 `uv sync --frozen`、mjlab/MuJoCo Warp 依赖兼容性，以及 `list-envs` 是否能列出预期 52 个任务。
- `[VERIFY]` 本地训练工程包与 `wonderduck_rl-main.zip` 的确切版本关系。
- `[VERIFY]` 你的 WonderDuck 具体版本（标准版/豪华版/旗舰版）及电池/舵机状态（阶段 7 前确认）。
- `[VERIFY]` 后续实际训练耗时与显存占用（需在驱动修复后用短跑试跑实测）。

### 下一阶段依赖什么

阶段 1（本地开发环境与工具链）依赖本章确认的两个关键事实：

1. 本机是 Ubuntu 26.04 + RTX A4000，但当前 NVIDIA 驱动内核模块与运行内核不匹配；
2. 你已选择方案 A：在阶段 1 本机处理该问题。

你确认本章理解无误后，下一阶段将从最小、可验证的步骤开始：先核验驱动/内核状态，给出需要你在终端执行的诊断/修复命令（涉及管理员权限或重启前会明确说明目的、风险与预期结果），再验证 PyTorch CUDA 与工程环境。在进入下一阶段前，我不会自行安装依赖、修复驱动或启动训练。
