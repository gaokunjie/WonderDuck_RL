# Glossary

One canonical entry per term. Add entries as chapters are written — do not pre-populate beyond what Phase 1/2 already surfaced.

Rule: before using any domain term in a chapter, check this table. If it's not there, decide the canonical form and add it — never introduce a synonym for an existing entry.

| Term | Canonical meaning (as used in this book) | Introduced in |
|------|-------------------------------------------|----------------|
| 强化学习（RL, Reinforcement Learning） | 智能体通过与环境交互、依据奖励信号调整策略以最大化长期回报的学习范式 | 阶段 1/2 讨论（第 3 章系统讲解） |
| 策略（policy） | 根据观测输出动作的函数或神经网络；本项目为输入 61 维观测、输出 14 维动作增量的策略网络 | 阶段 1/2 讨论（第 3 章系统讲解） |
| 观测（observation） | 策略每个控制步接收到的输入向量；本项目为 61 维 | 阶段 1/2 讨论（第 3 章系统讲解） |
| 动作（action） | 策略输出的控制量；本项目为 14 个关节相对 HOME 姿态的增量 | 阶段 1/2 讨论（第 3 章系统讲解） |
| 奖励（reward） | 每个控制步由任务定义给出的标量反馈，用于引导策略学习目标行为 | 阶段 1/2 讨论（第 3 章系统讲解） |
| 回合（episode） | 一次从初始状态到终止条件（如超时或摔倒）的完整交互过程 | 阶段 1/2 讨论（第 3 章系统讲解） |
| MDP（Markov Decision Process，马尔可夫决策过程） | 用状态、动作、转移、奖励、折扣因子描述序贯决策问题的数学框架 | 阶段 1/2 讨论（第 3 章系统讲解） |
| PPO（Proximal Policy Optimization，近端策略优化） | 本项目使用的强化学习算法（rsl_rl 实现），通过限制策略更新幅度稳定训练 | 阶段 1/2 讨论（第 5 章系统讲解） |
| rsl_rl | 基于 PyTorch 的强化学习算法库，本项目通过 mjlab 使用其 PPO/OnPolicyRunner | 阶段 1/2 讨论（第 5 章系统讲解） |
| mjlab | 基于 MuJoCo Warp 的机器人强化学习训练框架（本项目固定 1.3.0） | 阶段 1/2 讨论（第 5 章系统讲解） |
| MuJoCo | 机器人动力学与接触仿真物理引擎 | 阶段 1/2 讨论（第 4 章系统讲解） |
| MuJoCo Warp | MuJoCo 的 GPU 加速版本，本项目训练时通过它并行运行大量仿真环境 | 阶段 1/2 讨论（第 4 章系统讲解） |
| MJCF（MuJoCo Modeling Format） | MuJoCo 使用的 XML 机器人/场景模型格式 | 阶段 1/2 讨论（第 4 章系统讲解） |
| 关节（joint） | 机器人连杆之间的可转动连接；本项目 RL 动作空间含 14 个驱动关节（嘴部舵机不在其中） | 阶段 1/2 讨论（第 4 章系统讲解） |
| 自由度（DOF, Degree of Freedom） | 描述系统独立运动维度的数量；机器人学中常与可运动关节数量对应 | 阶段 1/2 讨论（第 3 章系统讲解） |
| HOME 姿态 / HOME_FRAME | 训练和部署共同使用的参考站姿；策略动作是相对 HOME 的增量，实际目标角 = HOME + 动作（× 动作缩放） | 阶段 1/2 讨论（第 4 章系统讲解） |
| 执行器 / 舵机（actuator / servo） | 把控制指令转换为关节运动的硬件部件；本项目使用总线舵机并由 BAM 建模 | 阶段 1/2 讨论（第 4 章系统讲解） |
| BAM（Better Actuator Models） | 用于拟合真实舵机特性的执行器模型库，含电压控制、摩擦、延迟、负载电压跌落等 | 阶段 1/2 讨论（第 4 章系统讲解） |
| 域随机化（Domain Randomization） | 训练时随机化质量、摩擦、电压、延迟等参数，使策略对真机差异更鲁棒的技术 | 阶段 1/2 讨论（第 4 章系统讲解） |
| 课程（curriculum） | 训练过程中按阶段逐步改变奖励权重、指令范围或随机化范围的训练调度策略 | 阶段 1/2 讨论（第 5 章系统讲解） |
| 奖励投机（reward hacking） | 策略利用奖励定义漏洞获得高分但未完成真实目标的现象 | 阶段 1/2 讨论（第 8 章系统讲解） |
| 灾难性遗忘（Catastrophic Forgetting） | 训练后期策略因过拟合/探索下降等原因忘记早期较优行为、平均奖励下降的现象 | 阶段 1/2 讨论（第 8 章系统讲解） |
| sim2real（Simulation to Reality，仿真到真机迁移） | 把仿真中训练/验证的策略迁移到真实机器人的过程及差异处理 | 阶段 1/2 讨论（第 10–11 章系统讲解） |
| checkpoint / `.pt` | 训练存档（含策略/价值网络、归一化器、优化器、迭代数等）；本项目每 250 轮保存一次 | 阶段 1/2 讨论（第 5–6 章系统讲解） |
| ONNX（Open Neural Network Exchange） | 跨框架模型交换格式；本项目将 checkpoint 导出为 ONNX 供部署与 CPU 推理使用 | 阶段 1/2 讨论（第 6–7 章系统讲解） |
| ONNX Runtime | 执行 ONNX 模型的推理运行时；机器人端 robotd 也使用它加载策略 | 阶段 1/2 讨论（第 10 章系统讲解） |
| 归一化器（obs normalizer） | 对观测做标准化的统计量；本项目导出 ONNX 时烘焙进计算图，部署时不可遗漏 | 阶段 1/2 讨论（第 6 章系统讲解） |
| 控制步 / 控制频率（control step / Hz） | 策略读取观测、输出动作并更新的周期；本项目训练控制频率 50 Hz | 阶段 1/2 讨论（第 4 章系统讲解） |
| 环境（env / simulation environment） | 仿真中一个独立的机器人实例及其状态、物理和任务逻辑；训练时大量并行 | 阶段 1/2 讨论（第 5 章系统讲解） |
| 轮次（iteration） | 训练中采集一批数据并更新一次网络的计数单位；本项目 `num_steps_per_env = 24` | 阶段 1/2 讨论（第 5 章系统讲解） |
| uv | Python 包与环境管理工具；本项目用 `uv sync` 创建 `.venv`、`uv run` 执行命令 | 阶段 1/2 讨论（第 2 章系统讲解） |
| `.venv` / 虚拟环境 | 隔离项目 Python 解释器与依赖的本地目录；不能跨机器复制 | 阶段 1/2 讨论（第 2 章系统讲解） |
| CUDA | NVIDIA GPU 并行计算平台；本项目训练需要 CUDA 版 PyTorch 与可用 NVIDIA 驱动 | 阶段 1/2 讨论（第 2 章系统讲解） |
| Git LFS（Large File Storage） | Git 大文件存储扩展；本项目用其管理大 PDF、训练工程包 zip、CAD 模型 | 阶段 1/2 讨论（第 2 章系统讲解） |
| robotd | 机器人端常驻控制守护进程，加载并运行策略、连接硬件与上层接口 | 阶段 1/2 讨论（第 10 章系统讲解） |
| robotctl | 机器人端命令行控制工具，用于策略槽位查看/加载、健康状态检查、卸力等 | 阶段 1/2 讨论（第 10 章系统讲解） |
| WonderDuck Studio | 机器人网页端管理与调试平台（默认直连地址 `192.168.149.1:8090`），含运动控制、设备状态、动作编辑、模型管理等 | 阶段 1/2 讨论（第 10 章系统讲解） |
| 模型槽位（policy slot） | 机器人运行时按用途划分的策略位置：`walk`、`stand`、`sitstand`、`ground_pick`、`kick_left`、`kick_right` | 阶段 1/2 讨论（第 10 章系统讲解） |
| 热切换 / 回退 | robotd 在不重启机器人/不重烧镜像的情况下替换当前槽位策略；回退指恢复到上一版或出厂默认策略 | 阶段 1/2 讨论（第 10–11 章系统讲解） |
| 训练工程包 | 本地 `2 软件工具/5 模型训练工程包/wonderduck_rl.zip`，与官方 Ubuntu 教程 4.3 匹配，含 `model/`、`logs/`、完整 WonderDuck 任务与场景文件 | 阶段 0 审计；第 1 章 |
| 源码资料包 | 本地 `3 源码资料/wonderduck_rl-main.zip` 与 `wonderduck-main.zip`；前者为 RL 源码快照（缺部分工程包文件），后者为机器人运行时 Rust 源码 | 阶段 0 审计；第 1 章 |
| GPU（Graphics Processing Unit，图形处理器） / CPU（Central Processing Unit，中央处理器） | GPU 负责并行计算（本项目用于 NVIDIA 加速仿真/训练）；CPU 为通用主处理器 | 第 1 章 |
| IMU（Inertial Measurement Unit，惯性测量单元） | 测量机器人姿态/角速度等状态的传感器 | 第 1 章 |
| TOF（Time of Flight，飞行时间） | 飞行时间测距传感器，用于测量前方障碍距离 | 第 1 章 |
| API（Application Programming Interface，应用程序接口） / HTTP / WebSocket | 软件间交互接口；HTTP 为超文本传输协议，WebSocket 为全双工通信协议 | 第 1 章 |
| SSH（Secure Shell，安全外壳协议） | 加密远程登录与文件传输协议 | 第 1 章 |
| actor / critic（策略网络 / 价值网络） | 强化学习中的策略网络与价值估计网络；actor 输出动作，critic 在训练时估计价值 | 第 1 章 |
| MLP（Multi-Layer Perceptron，多层感知机） | 由全连接层组成的神经网络结构 | 第 1 章 |
| ELU（Exponential Linear Unit，指数线性单元） | 本项目 actor/critic 使用的激活函数 | 第 1 章 |
| SHA-256 | 文件内容哈希摘要算法，用于校验文件完整性（如比对 LFS 文件与 pointer） | 第 1 章 |
| 内核（kernel） | 操作系统核心，管理硬件资源与进程；驱动内核模块必须与运行内核版本匹配 | 第 2 章 |
| 内核模块（kernel module） | 可动态加载进内核的驱动代码，针对特定内核版本编译；`vermagic` 记录目标内核版本等编译信息 | 第 2 章 |
| NVIDIA 驱动（NVIDIA driver） | 让系统访问 NVIDIA GPU 的软件集合，含内核模块与用户态库/工具（如 `nvidia-smi`）；本机为 `nvidia-driver-595-open` 595.112.07 | 第 2 章 |
| 设备节点（device node） | `/dev/` 下的特殊文件，用户态程序通过它与设备驱动交互 | 第 2 章 |
| CUDA Toolkit / CUDA runtime | NVIDIA GPU 计算工具链/运行库；PyTorch、Warp 轮子各自内置运行库，系统一般只需驱动（本机驱动支持 13.2，torch 内置 12.8，Warp 自带 12.9） | 第 2 章 |
| 轮子（wheel，`.whl`） | Python 预编译二进制分发包格式；CUDA 版 PyTorch 轮子内含 CUDA 运行库 | 第 2 章 |
| 锁文件（lockfile，`uv.lock`） | 记录全部依赖精确版本和来源的文件；`uv sync --frozen` 严格按它安装、不修改它 | 第 2 章 |
| `--frozen` | `uv sync` 参数：只按现有锁文件安装，不重新解析或更新锁文件 | 第 2 章 |
| `--no-sync` | `uv run` 参数：直接使用当前 `.venv`，执行前不再同步依赖 | 第 2 章 |
| `UV_HTTP_TIMEOUT` | 环境变量：uv 下载依赖的网络超时秒数；本项目按官方要求设为 600 | 第 2 章 |
| `UV_PYTHON_PREFERENCE` | 环境变量：uv 选择 Python 的偏好；`only-managed` 表示只用 uv 托管的 Python | 第 2 章 |
| pytest | Python 测试框架；本项目 27 个测试文件用它运行，但锁文件未声明，需临时用 `--with pytest` 叠加 | 第 2 章 |
| `train` / `list-envs` | 项目与 mjlab 提供的命令：启动训练 / 列出已注册任务（本机 52 个，其中 WonderDuck 7 个） | 第 2 章 |
| DKMS（Dynamic Kernel Module Support） | 在内核更新时自动重新编译内核模块的机制；启用 Secure Boot 时还需 MOK（Machine Owner Key，机器所有者密钥）签名 | 第 2 章 |
| 坐标系（coordinate frame） | 描述位置和方向的参考基准；本项目区分世界坐标系与基座坐标系 | 第 3 章 |
| 基座坐标系（base/body frame） | 固定在机器人躯干上的参考系；`base_ang_vel`、`projected_gravity` 在此坐标系表达 | 第 3 章 |
| 构型（configuration） | 由基座姿态和全部关节角确定的机器人几何形态 | 第 3 章 |
| 浮动基座（floating base） | 不固定于世界的躯干基座，具有 6 个运动自由度；MuJoCo 用 7 个数存位姿（3 位置 + 4 四元数） | 第 3 章 |
| 倒立摆（inverted pendulum） | 支点在下的不稳定平衡模型；用于理解双足站立/行走的不稳定性 | 第 3 章 |
| 状态（state） | 环境完整内部状态，决定未来演化；本项目 actor 只能看到部分观测 | 第 3 章 |
| 回报（return） | 从某时刻起未来奖励的折扣和 `G_t = Σ γ^k r_{t+k}` | 第 3 章 |
| 折扣因子（discount factor，γ） | 未来奖励的衰减系数；本项目 `gamma=0.99` | 第 3 章 |
| 价值函数（value function） | 从状态开始的期望折扣回报估计；由 critic 网络学习 | 第 3 章 |
| 优势函数（advantage） | 某动作相对当前策略平均水平的优劣；PPO 用它加权策略梯度 | 第 3 章 |
| GAE（Generalized Advantage Estimation，广义优势估计） | 用参数 λ 在偏差和方差之间折中的优势估计方法；本项目 `lam=0.95` | 第 3 章 |
| on-policy（同策略） | 只用当前策略采集的数据做更新的学习方式；PPO 属于此类 | 第 3 章 |
| 物理步长（physics timestep） | 物理引擎前进一步的时间；本项目 0.005 s（200 Hz） | 第 3 章 |
| 抽取/降频（decimation） | 每个控制步内执行的物理步数；本项目 4 | 第 3 章 |
| rollout（采样批次） | 一轮训练迭代中所有并行环境采集到的经验序列；本项目每轮每环境 24 步 | 第 3 章 |
| 本体感知（proprioception） | 机器人对自身运动状态的传感信息；本项目 actor 48 维本体+动作历史 | 第 3 章 |
| 特权信息（privileged information） | 训练时只提供给 critic、部署不需要（真机不可得）的信息；本项目 critic 多出基座线速度与足部接触信息 | 第 3 章 |
| 高斯分布（GaussianDistribution） | 连续动作采样分布；actor 输出均值与可学习标准差，`init_std=1.0` | 第 3 章 |
| 对称镜像损失（symmetry mirror loss） | 利用左右对称性约束策略输出的附加损失；本项目 `agent.yaml` 中 `use_mirror_loss: true`、系数 0.5 | 第 3 章 |
| 学习优先级（learning priority） | 在 PPO 更新时对稀有指令样本的 advantage 加权；本项目的 `BalancedLearningPriority` | 第 3 章 |
| 身体（body） | MJCF 中的刚体连杆节点，可带质量/惯量、关节、几何和站点 | 第 4 章 |
| 几何体（geom） | 参与碰撞或可视化的形状；`contype/conaffinity` 决定接触资格 | 第 4 章 |
| 站点（site） | 附着在 body 上的标记坐标系，不参与动力学 | 第 4 章：`imu`、`left_foot`、`right_foot`、`mouth_tip` |
| 自由关节（free joint） | 让刚体相对世界具有 6 个平移/旋转自由度的根关节；qpos 占 7 数、qvel 占 6 数 | 第 4 章：`trunk_base` 浮动基座 |
| 铰链关节（hinge joint） | 绕单轴旋转的 1 自由度关节 | 第 4 章：14 个驱动关节 |
| `qpos` / `qvel` | MuJoCo 的位置/速度状态向量 | 第 4 章：本模型 nq=21、nv=20 |
| 接触掩码（`contype` / `conaffinity`） | 用位掩码决定哪些几何体之间可能接触 | 第 4 章：`walk` 脚 (1,3)、内部 (2,2)、其他 (0,0) |
| 接触维度（`condim`） | 接触约束维数：1=法向，3=法向+2 切向摩擦 | 第 4 章 |
| 摩擦优先级（`priority`） | 接触对采用哪一侧摩擦/接触参数的优先级 | 第 4 章：地面/脚接触 priority=1 |
| 碰撞配置（contact profile） | 任务选择哪些零件参与碰撞的方案 | 第 4 章：`walk`/`ground`/`full`；速度任务用 `walk` |
| 地面接触对齐（plane-mesh contact alignment） | 用自定义 Warp 内核复现 MuJoCo 原生平面-网格接触流形的机制 | 第 4 章：`plane_mesh_contact.py`；WonderDuck 速度任务对两脚启用 |
| 标定文件（calibration JSON） | 拟合得到的舵机参数文件，训练前校验 SHA-256 | 第 4 章：`.../actuators/wonderduck.json` |
| M6 模型 | BAM 中带负载/Stribeck/二次摩擦项的电机模型变体 | 第 4 章：JSON `"model": "m6"` |
| `servo_p` | 本项目选定的纯 P 固件控制格式标签 | 第 4 章：`SlewServoActuator`，`kp_fw=15.0` |
| 反电动势（back-EMF） | 电机转动产生的反向电压，使转矩随转速下降 | 第 4 章：`τ = kt·V/R − kt²·q̇/R` |
| 库仑摩擦（Coulomb friction） | 与速度无关的常值干摩擦 | 第 4 章：`friction_base=0.011422` |
| Stribeck 摩擦 | 低速时较大、随速度增大而下降的摩擦项 | 第 4 章：`friction_stribeck`、`dtheta_stribeck`、`alpha` |
| 负载相关摩擦（load-dependent friction） | 随电机/外力矩变化的摩擦项 | 第 4 章：`load_friction_*` |
| 黏性摩擦（viscous friction） | 与角速度成正比的阻尼项 | 第 4 章：`friction_viscous=0.001725` |
| 电压跌落（voltage sag） | 电池/线路内阻在大负载下造成的供电电压下降 | 第 4 章：`vin_drop_gain_range=(0.0,0.2)`、`vin_min=6.0` |
| 命令延迟（command delay/lag） | 策略目标到执行器实际响应之间的离散物理步延迟 | 第 4 章：速度任务 3–6 物理步 = 15–30 ms |
| 编码器偏置（encoder bias） | 每个关节编码器零点的固定偏差 | 第 4 章：`bias_range=(-0.015,0.015) rad`；actor 可见、critic 真值 |
| IMU 安装误差（IMU misalignment） | 模拟 IMU 实际安装角度与模型坐标系不一致的固定旋转 | 第 4 章：actor 观测最多 6° |
| 启动/重置/间隔事件（startup/reset/interval event） | 域随机化的三类触发时机 | 第 4 章：`EventManager` |
| 齿轮间隙/回差（backlash/gear play） | 舵机减速箱正反转之间的空行程 | 第 4 章：`-Backlash-` 任务变体；`gear_play.py` 添加 `passive_*_backlash` 铰链，默认速度任务值为 0 |
| 概率比（probability ratio） | 新策略与旧策略对同一动作概率之比 `π_θ(a|o)/π_old(a|o)` | 第 5 章 |
| 代理目标（surrogate objective） | 用概率比和优势构造的 PPO 策略损失目标 | 第 5 章：`ppo.py:296-313` |
| 裁剪价值损失（clipped value loss） | 限制 critic 单次更新幅度的价值损失 | 第 5 章：`use_clipped_value_loss=true`，`clip_param=0.2` |
| 熵奖励（entropy bonus） | 鼓励探索的策略熵项 | 第 5 章：`entropy_coef=0.01` |
| KL 散度（KL divergence） | 衡量新旧策略分布差异的量 | 第 5 章：`desired_kl=0.01`，用于自适应学习率 |
| 自适应学习率（adaptive learning rate） | 按 KL 是否超出 `[0.5,2]×desired_kl` 调整学习率 | 第 5 章：`schedule=adaptive`，范围 `[1e-5,1e-2]` |
| 优势归一化（advantage normalization） | 对一批优势减均值除标准差 | 第 5 章：`compute_returns` 末尾，`(A−mean)/(std+1e-8)` |
| mini-batch / epoch | PPO 每轮数据的分批更新单位/重复训练轮数 | 第 5 章：`num_learning_epochs=5`、`num_mini_batches=4` → 20 次/轮 |
| timeout bootstrap | 因时间上限截断时用价值估计补偿未来回报 | 第 5 章：`ppo.py:174-179`；`time_out` 标志为 true 的终止项 |
| `scale_rewards_by_dt` | 奖励是否乘以控制步长 `dt` | 第 5 章：`true`，`dt=0.02 s` |
| `Episode_Reward/<name>` | 奖励项级回合指标（含权重与 dt 缩放，除以最大回合长度 20 s） | 第 5 章 |
| `Curriculum/<name>` | 课程项实时值日志 | 第 5 章 |
| `Metrics/<name>` | 奖励/环境写入的调试指标日志 | 第 5 章 |
| `common_step_counter` | 所有并行环境累计控制步数，课程时钟 | 第 5 章 |
| run 目录（run directory） | 每次训练的独立输出目录 `logs/rsl_rl/<experiment>/<timestamp>_<run_name>/` | 第 5 章 |
| 短跑试跑（smoke test / short trial） | 用少量环境、少量轮次验证训练链路，不用于判断学习效果 | 第 6 章：`256 环境 / 5 轮`，官方四判据 |
| 正式训练（formal run） | 官方完整规模训练；WonderDuck 速度任务教程命令为 `4096 环境 / 10000 轮` | 第 6 章：`--agent.run-name`、`tee`；本机尚未执行 |
| `tee` | 将命令标准输出同时写到终端和日志文件 | 第 6 章：`... 2>&1 \| tee <log>` |
| TensorBoard | PyTorch/rsl_rl 写出的训练曲线可视化工具 | 第 6 章：2.20.0，`--logdir logs/rsl_rl`，默认 `localhost:6006` |
| event 文件（`events.out.tfevents.*`） | TensorBoard 的二进制事件记录，包含 scalar tag 和 step | 第 6 章：每个 run 目录一个；短跑含 92 个 scalar tag |
| scalar tag | TensorBoard 单条曲线名，如前缀 `Train/`、`Episode_Reward/`、`Curriculum/` | 第 6 章 |
| viser 播放器 | mjlab 的浏览器端仿真可视化器，由 `play --viewer viser` 启动 | 第 6 章：默认 `localhost:8080`；单环境回放、占独立显存 |
| 续训（resume） | 从已有 checkpoint 继续训练，保留迭代计数、课程计数、权重、critic、优化器与归一化器 | 第 6 章：`load-run` + `load-checkpoint` + `resume True`；`max_iterations` 为新增轮数 |
| 热启动（warm start） | 加载权重/归一化器/优化器，但把迭代计数和课程时钟归零以重新走课程 | 第 6 章：`MICRODUCK_WARM_START=1`，Patch 5 |
| 自动导出（auto export） | 每次 `save()` 后由 runner 导出的 `<run_dir>/<run_dir>.onnx`，同名覆盖 | 第 6 章：对应最后一次保存的 `.pt` |
| 显式导出（explicit export） | 用 `scripts/export.py` 从指定 `.pt` 导出到指定 `--onnx-file` | 第 6 章：追加 `task_id`/`checkpoint`/`checkpoint_sha256` 等来源元数据 |
| 烘焙归一化器（baked normalizer） | 把观测归一化计算包含在 ONNX 计算图中，而不是留给外部运行时 | 第 6 章：导出图为 `actor(normalizer(obs))` |
| ONNX opset | ONNX 算子集版本，影响运行时兼容性 | 第 6 章：本机导出 `opset_version=18`、IR 8、producer `pytorch 2.9.1` |
| 固定输入/输出形状 | ONNX 图静态维度（本任务无动态 batch 轴） | 第 6 章：输入 `obs [1,61]`、输出 `actions [1,14]`，`dynamic_axes={}` |
| ONNX 元数据（`metadata_props`） | 附在 ONNX 内的键值对，供推理/部署端校验契约与标定 | 第 6 章：关节顺序、`action_scale`、`collision_profile`、`actuator_calibration` 等 |
| `policy_joint_reference` | 策略训练所围绕的关节参考姿态（HOME），动作和 relative 观测都相对它 | 第 6 章：自动导出/出厂 ONNX 有；本机 `scripts/export.py` 实测未写入该键 |
| `run_path` | ONNX 元数据中的训练/导出来源标识 | 第 6 章：自动导出且 tensorboard logger 时为 `local`；显式导出时为传入的 checkpoint 路径 |
| `checkpoint_sha256` | 显式导出写入 ONNX 元数据的 checkpoint 文件 SHA-256 | 第 6 章：本机 `model_1000.pt` 为 `1e5d5050…`，与 MANIFEST 一致 |
| `export_commit` / `export_dirty` | 导出 checkout 的 git commit 简写及工作区是否 dirty | 第 6 章：本机显式导出 `e87f03056` / `false` |
| 基线清单（baseline manifest） | 记录资产路径、大小、SHA-256 与恢复方式的清单 | 第 6 章：`learning/labs/stage2_baseline/MANIFEST.md` |
