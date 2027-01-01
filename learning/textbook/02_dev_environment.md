# 第 2 章：开发环境与工具链：Linux、Git/LFS、Python/uv 与 NVIDIA 驱动

> 本章对应工程阶段 1（本地开发环境与工具链）。本章记录 2026-12-28 在本机实际完成的环境修复、搭建与验收过程。

## 2.1 本章学习目标

读完本章，你应该能够：

1. 画出从“GPU 硬件”到“Python 里能执行 CUDA 计算”的分层依赖链，并解释每一层的作用。
2. 独立用命令检查操作系统、内核、NVIDIA 内核模块、驱动、GPU 显存、`nvidia-smi` 和 PyTorch CUDA 是否正常。
3. 解释 `nvidia-smi` 里的 `CUDA Version`、PyTorch 的 `+cu128`、`torch.version.cuda` 和 Warp 报告的 CUDA Toolkit 版本分别是什么，为什么不矛盾。
4. 解释 `uv`、`.venv`、`uv.lock`、`--frozen`、`--no-sync` 的作用，以及为什么 `.venv` 不能跨机器或跨路径直接复制。
5. 复现本项目的环境搭建流程：解压训练工程包 → `uv sync --frozen` → 验证 CUDA 版 PyTorch → `list-envs` → 运行自检测试 → 官方 5 轮短跑试跑。
6. 对常见环境错误（驱动无法通信、装成 CPU 版 torch、Python 版本不匹配、下载超时、找不到测试框架等）说出症状、诊断步骤和修复方法。
7. 说清本机当前环境的完整版本基线，并区分哪些结论来自官方文档、源码、本机实测或推断。

## 2.2 问题背景：为什么环境本身就是一个工程问题

强化学习训练要同时用到很多东西：Linux 操作系统、NVIDIA 显卡和驱动、CUDA 计算库、指定版本的 Python、几十个相互依赖的 Python 包、仿真引擎，以及一个用于复现实验的依赖锁文件。任何一层不匹配，现象都可能很迷惑人：

- 本机最初 `nvidia-smi` 直接报错“无法与 NVIDIA 驱动通信”，看起来像“显卡坏了”或“驱动没装”，实际根因是**驱动内核模块只为旧内核编译，而机器运行在新内核上**；
- 系统自带的 `python3` 是 3.14.4，工程却要求 `>=3.12, <3.13`，直接用它一定失败；
- Linux x86_64 上 PyTorch 可能是 CPU 版（`2.9.1+cpu`），安装不会报错，但 `torch.cuda.is_available()` 是 `False`；
- 把 `.venv` 从旧路径搬走，命令可能找不到解释器或脚本路径失效。

所以阶段 1 的目标不是“敲几条安装命令”，而是：**能按层定位问题、能验证每一层真的工作、能记录可复现的版本基线**。本章的所有操作都以官方教程 4.3（Ubuntu 版本）和训练工程包内的 `PORTABLE_README.md` 为依据，并记录了本机实际结果。

## 2.3 第一性原理：从 GPU 到策略训练的分层因果链

### 2.3.1 五层依赖链

先看一张最小化的层次图。上层依赖下层，排错时通常**自下而上**检查：

```text
第 5 层  Python 代码与训练命令        uv run --no-sync train ... / import torch
          ↓ 依赖
第 4 层  项目虚拟环境 .venv          按 uv.lock 安装的精确依赖（Python 3.12.16 + torch 2.9.1+cu128 + mjlab ...）
          ↓ 依赖
第 3 层  GPU 计算运行库               PyTorch 轮子内置 CUDA 12.8 运行库；Warp 报告 CUDA Toolkit 12.9
          ↓ 通过驱动 API 调用
第 2 层  用户态驱动 + 内核模块        /dev/nvidia0、nvidia-smi、nvidia.ko（为特定内核版本编译）
          ↓ 依赖
第 1 层  Linux 内核 + GPU 硬件        Ubuntu 26.04、内核 7.0.0-56-generic、NVIDIA RTX A4000
```

**第一性原理问题：驱动为什么必须和内核匹配？**

- **内核（kernel）**是操作系统的核心，负责管理 CPU、内存、设备等资源。第三方硬件驱动不是内核本体的一部分，而是以**内核模块（kernel module）**的形式在启动时加载进内核（NVIDIA 的就是 `nvidia.ko`）。
- 内核模块是 C 代码，编译时依赖特定内核版本的内部接口（用 `vermagic` 标记——内核模块版本魔数，记录目标内核版本等编译信息）。**为 7.0.0-42-generic 编译的模块不能加载到 7.0.0-48-generic 内核里**——这就是最初 `lsmod` 看不到 `nvidia`、`nvidia-smi` 无法通信的根因。
- 内核模块加载后会在 `/dev/` 下创建**设备节点（device node）**，例如 `/dev/nvidia0`、`/dev/nvidiactl`。用户态程序（包括 PyTorch、`nvidia-smi`）通过设备文件和驱动 ioctl 接口访问 GPU。
- 所以检查顺序是：内核版本 → 该内核对应的模块是否存在/已加载 → 设备节点 → 用户态驱动能否通信（`nvidia-smi`）→ 计算框架能否使用 GPU。

### 2.3.2 三个容易混淆的“CUDA 版本”

本机实测同时出现了三个 CUDA 相关数字，很多初学者会困惑，提前说明：

| 来源 | 本机数值 | 含义 |
|---|---|---|
| `nvidia-smi` 右上角 `CUDA Version` | **13.2** | 当前 NVIDIA 驱动**最高支持**到的 CUDA 版本，不是要求你必须安装 13.2 |
| `torch.version.cuda`（`torch.__version__` 带 `+cu128`） | **12.8** | PyTorch 轮子**内置**的 CUDA 运行库版本 |
| Warp 启动日志 `CUDA Toolkit 12.9` | **12.9** | `warp-lang 1.12.0` 轮子自带的 CUDA Toolkit 版本 |

第一性原理：**NVIDIA 驱动向后兼容旧版 CUDA 运行库**。只需系统驱动版本号 ≥ 运行库所需（驱动支持 13.2 ≥ 12.8/12.9），就可以直接使用；CUDA 运行库由 PyTorch/Warp 的 Python 轮子自带，**一般不需要单独安装系统 CUDA Toolkit**。[官方文档：教程 4.3 提示；本机实测：短跑日志]

### 2.3.3 Python 与虚拟环境的因果链

- 项目需要 Python `>=3.12, <3.13`（`pyproject.toml` 的 `requires-python`，原因写在注释里：依赖 `better-actuator-models` 限制 `<3.13`，且官方测试用 3.12）。[源码：`wonderduck_rl/pyproject.toml`]
- 系统 Python 是 3.14.4，不能直接用。`uv` 可以安装并管理独立的 Python 3.12.16，并创建隔离的**虚拟环境（virtual environment，`.venv`）**。
- `uv.lock` 锁文件记录每个依赖的精确版本与来源；`uv sync --frozen` 严格按锁文件把依赖装进 `.venv`，保证和官方训练环境一致。
- `.venv` 里的脚本（如 `.venv/bin/python`、`.venv/bin/train`）带有指向该路径的绝对路径信息，所以换机器或移动目录后不能直接搬用，必须重建。

## 2.4 核心概念与术语

第 1 章已登记 `uv`、`.venv`、`CUDA`、`Git LFS`、`GPU/CPU` 等术语；本章新增或展开如下（与 `learning/_harness/01_glossary.md` 一致）：

| 术语 | 中文解释 | 在本项目中的具体对应 |
|---|---|---|
| 内核（kernel） | 操作系统核心，管理硬件与进程 | 本机运行内核 `7.0.0-56-generic` |
| 内核模块（kernel module） | 可动态加载进内核的驱动代码，针对特定内核版本编译；`vermagic` 标记目标内核 | NVIDIA 的 `nvidia.ko`、`nvidia-uvm.ko` 等，位于 `/lib/modules/<内核版本>/kernel/nvidia-595-open/` |
| NVIDIA 驱动（NVIDIA driver） | 让系统访问 NVIDIA GPU 的软件集合，包括内核模块与用户态库/工具（如 `nvidia-smi`） | 本机 `nvidia-driver-595-open` 595.112.07 |
| 设备节点（device node） | `/dev/` 下的特殊文件，用户态程序通过它与驱动交互 | `/dev/nvidia0`、`/dev/nvidiactl`、`/dev/nvidia-uvm` 等 |
| CUDA Toolkit / CUDA runtime | NVIDIA GPU 计算工具链/运行库；PyTorch、Warp 的轮子各自内置运行库，系统一般只需驱动 | PyTorch 内置 12.8；Warp 报告 12.9；驱动最高支持 13.2 |
| 轮子（wheel，`.whl`） | Python 预编译二进制分发包格式；CUDA 版 PyTorch 轮子内含 CUDA 运行库，体积约 2.5 GB | `torch-2.9.1+cu128` 等 |
| 锁文件（lockfile，`uv.lock`） | 记录全部依赖精确版本和来源的文件；`uv sync --frozen` 严格按它安装，不修改它 | `wonderduck_rl/uv.lock`（241 KB） |
| `--frozen` | `uv sync` 参数：只按锁文件安装，不重新解析/更新锁文件 | 首次环境搭建使用 |
| `--no-sync` | `uv run` 参数：直接使用当前 `.venv`，执行前不再同步依赖 | 官方教程与 `PORTABLE_README` 建议环境建好后所有命令都加 |
| `UV_HTTP_TIMEOUT` | 环境变量：uv 下载依赖时的网络超时秒数 | 官方教程要求设为 `600` |
| `UV_PYTHON_PREFERENCE` | 环境变量：控制 uv 选择 Python 的偏好；`only-managed` 表示只用 uv 托管的 Python | `PORTABLE_README.md` 建议；本机用 uv 托管的 Python 3.12.16 |
| pytest | Python 测试框架；工程有 27 个测试文件，但锁文件未声明 pytest，需要临时叠加运行 | `uv run --no-sync --with pytest pytest tests -q` |
| `train` / `list-envs` | 工程与 mjlab 提供的命令：启动训练 / 列出已注册任务 | `uv run --no-sync list-envs`、`uv run --no-sync train ...` |

## 2.5 系统结构与数据流

### 2.5.1 环境分层与故障定位路径

```mermaid
flowchart TB
    subgraph HW["硬件"]
        GPU["NVIDIA RTX A4000（GA104GL，16 GiB，sm_86）"]
    end
    subgraph OS["Linux 内核层"]
        K["运行内核 7.0.0-56-generic"]
        M["内核模块 nvidia.ko 595.112.07<br/>（为 7.0.0-56 编译并签名）"]
        D["设备节点 /dev/nvidia0 等"]
    end
    subgraph USER["用户态与计算层"]
        DRV["用户态驱动库 + nvidia-smi<br/>（驱动最高支持 CUDA 13.2）"]
        TORCH["PyTorch 2.9.1+cu128<br/>（内置 CUDA runtime 12.8）"]
        WARP["Warp 1.12.0 / MuJoCo Warp<br/>（自带 CUDA Toolkit 12.9）"]
        VENV[".venv（Python 3.12.16）<br/>mjlab 1.3.0、rsl_rl、BAM ..."]
    end
    GPU --> K
    K --> M --> D --> DRV
    DRV --> TORCH --> VENV
    DRV --> WARP --> VENV
```

排错原则：**先确认下层，再怀疑上层**。例如 `import torch` 报 CUDA 不可用时，先看 `nvidia-smi` 是否正常（第 1–2 层），再看 `torch.__version__` 是否带 `+cu128`（第 3 层），最后看 `.venv` 与 Python 版本（第 4–5 层）。

### 2.5.2 环境搭建与验收数据流

```mermaid
flowchart LR
    ZIP["训练工程包 wonderduck_rl.zip<br/>（含 pyproject.toml + uv.lock，不含 .venv）"]
    EX["解压到英文路径<br/>/home/kelly/WonderDuck_RL/wonderduck_rl"]
    PY["uv 托管 Python 3.12.16"]
    CACHE["uv 本地缓存<br/>~/.cache/uv"]
    VENV[".venv（约 7.9 GB）"]
    CHK1["验证 torch CUDA<br/>2.9.1+cu128 True RTX A4000"]
    CHK2["验证任务注册<br/>list-envs 52 个任务"]
    CHK3["自检测试<br/>291 passed, 4 skipped"]
    CHK4["官方短跑试跑<br/>256 envs, 5 轮, 无 NaN"]
    ZIP --> EX -->|"uv sync --frozen<br/>（读取 uv.lock）"| VENV
    PY --> VENV
    CACHE --> VENV
    VENV --> CHK1 --> CHK2 --> CHK3 --> CHK4
```

## 2.6 本项目实操过程

以下命令均在 2026-12-28 本机实际执行过；标注 `[本机实测]` 的是真实输出摘要。

### 2.6.1 第一步：确认操作系统、CPU、内存、磁盘

```bash
cat /etc/os-release
uname -a
lscpu | grep -E 'Model name|^CPU\(s\)'
free -h
df -h .
```

- **目的**：确认系统版本和资源是否满足官方基线（Ubuntu 20.04+、内存 16 GB+、磁盘 15 GB+）。
- **参数说明**：`uname -a` 打印内核版本与架构；`free -h` 看内存；`df -h .` 看当前分区剩余空间。
- **实际结果** [本机实测]：Ubuntu 26.04.1 LTS，内核 `7.0.0-56-generic`（修复后），x86_64；Intel i7-13700（24 线程）；内存 30 GiB；磁盘 1.8 TB，可用约 1.6 TB。
- **常见失败原因**：如果 `df -h .` 剩余空间少于约 20 GB，`uv sync` 下载 3 GB 依赖加上 `.venv`（重建后实测约 7.9 GB）可能空间不足。

### 2.6.2 Git 与 Git LFS 核对

```bash
cd /home/kelly/WonderDuck_RL
git status --short --branch
git lfs ls-files
git lfs fsck
```

- **目的**：确认处于仓库根目录、没有未提交修改被覆盖，且 LFS 大文件已完整拉取。
- **实际结果** [本机实测]：分支 `main...origin/main`，最近提交 `e87f030`；3 个 LFS 文件均带 `*`（已拉取）：`1.教程资料/1 使用手册.pdf`、`2 软件工具/5 模型训练工程包/wonderduck_rl.zip`、`4 硬件资料/鸭子.stp`；`git lfs fsck` 输出 `Git LFS fsck OK`。
- **补充**：`.gitattributes` 用三行规则把这三个路径交给 LFS（`filter=lfs diff=lfs merge=lfs -text`）。[源码：`/home/kelly/WonderDuck_RL/.gitattributes`]
- **常见失败原因**：未安装 `git-lfs` 会显示 pointer 文本而非真实文件；`git status` 出现 `M` 文件说明有未提交修改，先确认再操作。

### 2.6.3 NVIDIA 驱动故障的诊断与修复（阶段 1 关键事件）

**症状**：初始状态下 `nvidia-smi` 报错：

```text
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
Make sure that the latest NVIDIA driver is installed and running.
```

同时 `lsmod | grep nvidia` 无输出；`/dev/nvidiactl` 存在但没有 `/dev/nvidia0`；`/proc/driver/nvidia` 不存在。

**诊断命令**：

```bash
uname -r
lsmod | grep -i nvidia
lspci -nnk | grep -A3 -i nvidia
ls -l /dev/nvidia* 2>/dev/null
dpkg -l | grep -iE 'nvidia-driver|linux-modules-nvidia'
ls /lib/modules/$(uname -r)/kernel/ 2>/dev/null | grep -i nvidia
```

- **目的**：分别检查运行内核、已加载模块、GPU 硬件与绑定驱动、设备节点、已安装的驱动与内核模块包、当前内核是否有对应模块文件。
- **实际结果** [本机实测，修复前]：
  - 运行内核 `7.0.0-48-generic`；
  - 已安装用户态驱动 `nvidia-driver-595-open` 595.99.02；
  - 已安装内核模块包只有 `linux-modules-nvidia-595-open-7.0.0-42-generic`（`nvidia.ko` 的 vermagic 为 `7.0.0-42-generic`）；
  - 当前内核 `7.0.0-48-generic` 下没有 nvidia 模块目录；
  - Secure Boot 开启，`systemd-detect-virt` 为 none（不是虚拟机）。
- **根因**：内核升级到了 7.0.0-48，但驱动内核模块仍只为 7.0.0-42 构建，模块无法加载，用户态驱动无法与内核通信。GPU 硬件本身正常（`lspci` 识别为 `GA104GL [RTX A4000]`）。
- **修复方案（已获学习者确认后执行）**：安装 Ubuntu 官方签名的、与内核匹配的驱动与模块包：

  ```bash
  sudo apt update
  sudo apt install linux-modules-nvidia-595-open-generic nvidia-driver-595-open \
      linux-modules-nvidia-595-open-7.0.0-48-generic
  ```

  - **目的**：把用户态驱动升级到与模块匹配的版本，并为当前及新内核安装对应模块。
  - **实际结果** [本机实测]：下载约 530 MB；升级 19 个、新装 7 个、移除旧的 42 模块包，无错误。安装后确认：
    - `nvidia-driver-595-open` 595.112.07-0ubuntu0.26.04.1；
    - `linux-modules-nvidia-595-open-7.0.0-48-generic` 7.0.0-48.48；
    - `linux-modules-nvidia-595-open-7.0.0-56-generic` 7.0.0-56.56；
    - `linux-modules-nvidia-595-open-generic` 7.0.0-56.56；
    - `modinfo` 显示 `nvidia.ko` 版本 595.112.07、vermagic 与内核一致、签名者 `Canonical Ltd. Kernel Module Signing`。
  - 之后在 7.0.0-48 内核上执行 `sudo modprobe nvidia` 先验证可用，随后重启进入新内核 `7.0.0-56-generic`。
- **修复后验证** [本机实测，重启后]：

  ```bash
  uname -r
  lsmod | grep -i nvidia
  ls -l /dev/nvidia*
  cat /proc/driver/nvidia/version
  nvidia-smi
  ```

  实际结果：
  - 内核 `7.0.0-56-generic`；
  - `nvidia`、`nvidia_uvm`、`nvidia_modeset`、`nvidia_drm` 均已加载；
  - `/dev/nvidia0`、`/dev/nvidiactl`、`/dev/nvidia-uvm`、`/dev/nvidia-uvm-tools`、`/dev/nvidia-modeset` 存在；
  - `/proc/driver/nvidia/version`：`NVIDIA UNIX Open Kernel Module for x86_64 595.112.07`；
  - `nvidia-smi`：GPU `NVIDIA RTX A4000`，Driver Version `595.112.07`，CUDA Version `13.2`，显存 `16376 MiB`（当时桌面占用约 637 MiB）。

> **提示：** 这不是 WonderDuck 特有的问题，而是 Linux 上“内核升级后驱动模块失配”的通用故障。修复思路已整理为知识资产草稿（参见本章 2.12 节与后续 RL_Toolbox 资产）。

### 2.6.4 训练工程包解压与目录整合

```bash
# 本机最初的实际执行（当时仓库还在桌面）：
unzip -q "/home/kelly/桌面/WonderDuck_RL/2 软件工具/5 模型训练工程包/wonderduck_rl.zip" -d /home/kelly
```

官方教程 4.3 要求“从工程包中取出 `wonderduck_rl`，复制到英文路径下”。上面命令把压缩包内的顶层目录 `wonderduck_rl/` 解压到 `/home/kelly` 下（共 484 个文件）。之后按学习者要求把项目合并为一个顶层目录：原桌面仓库整体移到 `/home/kelly/WonderDuck_RL`，解压出的 `wonderduck_rl` 移到其子目录 `wonderduck_rl/`：

```text
/home/kelly/WonderDuck_RL/
├── 1.教程资料/  2 软件工具/  3 源码资料/  4 硬件资料/   ← 官方资料（git 仓库）
├── learning/  WONDERDUCK_LEARNING_PROMPT_v3.md          ← 学习资料与 Harness
└── wonderduck_rl/                                        ← 训练工作目录（484 个文件）
    ├── pyproject.toml  uv.lock  .venv/
    ├── src/ scripts/ model/ logs/ tests/ docs/
    └── README.md PORTABLE_README.md AGENTS.md ...
```

- **目的**：把“资料仓库”和“可运行的训练工程”放在同一个英文路径项目目录下，避免中文/空格路径引起的工具兼容问题和两个文件夹的混淆。
- **注意**：虚拟环境与具体绝对路径绑定（脚本首行解释器声明 shebang 及内部路径指向 `.venv` 自身）；本机把工程从旧路径移到新路径后，直接删除旧 `.venv` 并重建（见 2.6.5）。
- **常见失败原因**：如果直接解压到含中文或空格的路径，个别编译/脚本工具可能解析异常；官方教程明确建议英文路径。仓库本地 `.git/info/exclude` 已加入 `wonderduck_rl/`，避免训练工作目录出现在仓库 `git status` 里（这是本地设置，不提交）。

### 2.6.5 用 uv 安装依赖并重建虚拟环境

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
export UV_HTTP_TIMEOUT=600
export UV_PYTHON_PREFERENCE=only-managed
uv sync --frozen
```

- **目的**：按锁文件安装精确版本的依赖，创建项目专属 `.venv`。
- **参数说明**：
  - `UV_HTTP_TIMEOUT=600`：把单次网络请求超时提高到 600 秒，防止首次下载约 3 GB（CUDA 版 PyTorch 约 2.5 GB）时因网络波动中断（官方教程要求）。
  - `UV_PYTHON_PREFERENCE=only-managed`：只用 uv 自己管理的 Python，避免误用系统 Python 3.14（`PORTABLE_README.md` 建议）。
  - `uv sync --frozen`：严格按 `uv.lock` 安装，不重新解析版本、不改写锁文件（官方教程要求）。
- **预期结果**：下载/安装结束后命令退出码为 0，出现 `.venv/`；`uv run --no-sync python --version` 显示 `Python 3.12.16`。
- **实际结果** [本机实测]：首次在 `/home/kelly/wonderduck_rl` 执行耗时几分钟、退出码 0；移动到 `/home/kelly/WonderDuck_RL/wonderduck_rl` 后重建 `.venv` 走本地缓存，很快完成，退出码 0。`.venv` 大小约 7.9 GB（`du -sh .venv`）。
- **常见失败原因**：
  - `error sending request` 中途断开：通常是网络超时，确认设置了 `UV_HTTP_TIMEOUT=600` 后重试，已下载部分会复用缓存。
  - `failed to spawn Python child process` 或 `requires-python` 不匹配：目录里有别的机器留下的 `.venv` 或选错了解释器；删除 `.venv` 后重新 `uv sync --frozen`。
  - 卡在 `Resolving` 很久：需要访问 GitHub 拉取 `better-actuator-models`（`pyproject.toml` 中 git 依赖），检查网络/代理后重试，成功一次后进入缓存。

### 2.6.6 验证 PyTorch CUDA 与真实 GPU 计算

```bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- **目的**：官方教程 4.2.3.4 的三项验证——版本带 `+cu128`、CUDA 可用为 `True`、设备名是显卡型号。
- **实际结果** [本机实测]：

  ```text
  2.9.1+cu128 True NVIDIA RTX A4000
  ```

  补充检查：`torch.version.cuda` = `12.8`；`torch.cuda.device_count()` = `1`；执行一次 1024×1024 CUDA 矩阵乘法成功；`torch.cuda.mem_get_info()` 显示空闲/总显存 = `14889 / 15976 MiB`（与 `nvidia-smi` 的 16376 MiB 略有差异，是驱动保留等原因，属于正常现象 `[推断]`）。

- **为什么多做一步矩阵乘法**：`is_available()` 只说明驱动和运行时被识别；真正做一次 GPU 计算能排除“能检测但不能算”的罕见情况。
- **常见失败原因**：
  - 打印 `2.9.1+cpu False`：装成了 CPU 版；删除 `.venv` 后重新 `uv sync --frozen`。不要手工 `uv pip install torch==2.9.1+cu128`，下次同步会按锁文件换回去且不报错。
  - 报 `CUDA driver version is insufficient` 或找不到设备：回到 2.6.3 检查驱动。

### 2.6.7 验证任务注册

```bash
uv run --no-sync list-envs
```

- **目的**：确认工程的任务入口被 mjlab 正确发现。
- **实际结果** [本机实测]：列出共 **52 个任务**，其中 7 个 WonderDuck 任务：

  ```text
  Mjlab-BallKick-Left-Flat-Wonderduck
  Mjlab-BallKick-Right-Flat-Wonderduck
  Mjlab-GroundPick-Flat-Wonderduck
  Mjlab-SitStand-Flat-Wonderduck
  Mjlab-StandUp-Flat-Wonderduck
  Mjlab-VelStand-Rough-Wonderduck
  Mjlab-Velocity-Flat-Wonderduck
  ```

  首次运行会打印三行 `[mdp] Patch ... active` 提示（NaN-safe、ONNX 导出过滤、课程热启动），属于正常输出。
- **常见失败原因**：`No module named mjlab_microduck` 说明不在工程目录，先 `cd /home/kelly/WonderDuck_RL/wonderduck_rl`；任务名区分大小写。

### 2.6.8 运行 27 个 CPU 回归测试

工程锁文件没有声明 `pytest`，直接运行 `uv run --no-sync pytest tests -q` 会报 `No module named pytest`。因此使用临时叠加方式：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync --with pytest pytest tests -q
```

- **目的**：运行工程自带的 27 个测试文件，确认配置不变量和推理契约没有被破坏。
- **参数说明**：`--with pytest` 让 uv 临时叠加 pytest 到本次运行环境，不修改 `pyproject.toml` 与 `uv.lock`。
- **实际结果** [本机实测]：`291 passed, 4 skipped, 2 warnings in 18.69s`。4 个跳过原因是测试自身条件不满足：1 个要求 Linux aarch64（ARM 64 位架构）+ GPU；2 个因 `Model/velocity.onnx not present`（原因待后续核对 `[VERIFY]`）；1 个因非 git checkout 无提交来源信息。2 条 warning 是 PyTorch 2.9 对旧版 TorchScript ONNX 导出器的弃用提示，非失败。

### 2.6.9 官方 5 轮短跑试跑（最小训练验收）

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync train Mjlab-Velocity-Flat-Wonderduck \
    --env.scene.num-envs 256 \
    --agent.max-iterations 5
```

- **目的**：官方教程 4.2.3.5 的最小训练验收，确认 MuJoCo Warp 能在本机 GPU 上并行仿真并完成 PPO 更新。
- **参数说明**：`--env.scene.num-envs 256` 指定 256 个并行仿真环境（正式训练默认 4096）；`--agent.max-iterations 5` 只跑 5 轮迭代。
- **实际结果** [本机实测，2026-12-28]：退出码 0，总耗时约 15 秒（第 0 轮 11.01 秒含首次 Warp 内核编译，后续每轮约 1.10 秒；每轮学习时间约 0.07–0.12 秒）。四项判据全部满足：

| 判据 | 日志证据 |
|---|---|
| 环境数 256 | `Number of environments | 256`，`device=cuda:0` |
| 动作 14 维 | `Active Action Terms (shape: 14)` |
| 观测 61 维 | `Active Observation Terms in Group: 'actor' (shape: (61,))`（critic 为 76 维） |
| 5 轮跑完且无 NaN | `Learning iteration 0/5` 至 `4/5`；`Episode_Termination/nan_state: 0.0000` |

  其他日志要点：Warp 1.12.0 初始化报告 `CUDA Toolkit 12.9, Driver 13.2`、`"cuda:0": "NVIDIA RTX A4000" (16 GiB, sm_86)`；BAM 执行器模型 `m6` 14 关节 `envs=256 device=cuda:0`。新日志目录生成在 `wonderduck_rl/logs/rsl_rl/wonderduck_velocity/2026-12-28_21-58-46_velocity/`，内有 `model_0.pt`、`model_4.pt`、`params/agent.yaml`、`params/env.yaml`、TensorBoard 事件文件、`.onnx` 与 `git/WonderDuck_RL.diff`。
- **日志中的正常 warning**：tyro 类型提示、actuator 同时匹配 14 个关节和 4 个 site（`imu/left_foot/mouth_tip/right_foot`）、MjSpec attach 的 timestep/integrator 提示、Warp deprecation；均不是错误。
- **常见失败原因**：显存不足（本机 16 GiB，256 环境很小，正式 4096 环境显存需后续实测 `[VERIFY]`）；任务名拼写错误；未在工程目录执行；驱动/模块未就绪（返回 2.6.3）。

## 2.7 关键代码与配置讲解

### 2.7.1 `pyproject.toml`：依赖与版本约束的“身份证”

位置：`wonderduck_rl/pyproject.toml`。[源码]

- `requires-python = ">=3.12, <3.13"`：限定 Python 3.12，注释说明 `better-actuator-models` 限制 `<3.13`、官方测试使用 3.12。
- `dependencies` 中的关键版本：`mjlab==1.3.0`、`warp-lang==1.12.0`、`better-actuator-models`（git 依赖，import 名为 `bam`）、`torch==2.9.1`、`onnxruntime>=1.24.4` 等。
- `[project.entry-points."mjlab.tasks"]`：注册 `mjlab_microduck` 与 `wonderduck` 任务包，`list-envs` 才能发现 52 个任务。
- `[project.scripts]`：定义 `train`（训练入口，注释说明故意覆盖 mjlab 同名命令）、`duck-body`、`publish`、`share-training`。
- `[tool.uv] override-dependencies`：为兼容性覆盖 `protobuf>=4.0,<7.0`、`onnx>=1.20.1`，并用假标记移除无效的 `zmq` 依赖。
- `[tool.uv.sources]`：
  - `better-actuator-models` 来自 GitHub `Rhoban/bam` 的 `mjlab_frictionloss` 分支；
  - `torch` 只对 Linux aarch64（索引 `pytorch-cu129`）和 Windows（`pytorch-cu128`）指定 CUDA 索引。**Linux x86_64 不在其中**，因为 PyPI 上的 `torch==2.9.1` 轮子已自带 CUDA 运行库；本机实测 `2.9.1+cu128` 验证了这一点。[源码 + 本机实测]

### 2.7.2 `uv.lock` 与 `.venv` 的关系

- `uv.lock` 是文本锁文件，记录每个包的精确版本、来源与哈希；`pyproject.toml` 表达“需求范围”，`uv.lock` 表达“实际锁定的精确解”。[源码]
- `uv sync --frozen` 读取 `uv.lock` 并把结果安装到 `.venv`；如果锁文件与 `pyproject.toml` 不一致，`--frozen` 会报错而不是偷偷改锁文件——这正是“可复现环境”的核心。
- `.venv` 是从锁文件生成的**本地产物**，不属于源码；训练工程包不包含它，`.gitignore` 已忽略 `.venv`、`logs`、`*.onnx` 等。

### 2.7.3 `PORTABLE_README.md` 与官方教程的互补

- 官方教程 4.3 给出 Ubuntu 完整流程（驱动 → uv → 解压到英文路径 → `UV_HTTP_TIMEOUT=600` → `uv sync --frozen` → 验证 → `list-envs` → 短跑试跑）。
- 工程内 `PORTABLE_README.md` 补充：`UV_PYTHON_PREFERENCE=only-managed`、所有后续命令加 `uv run --no-sync`、权重列表与推荐 checkpoint、`pytest` 自检、出厂 6 模型回放命令与常见坑。[项目文档]
- 注意：`PORTABLE_README.md` 写的是 Windows 路径示例，本机按 Linux 路径调整；它提到 `pytest` 但 `pyproject.toml`/`uv.lock` 未声明 pytest（本机实测发现的文档与锁文件差异）。

### 2.7.4 Git 忽略与本地路径配置

- 仓库根 `.gitattributes`：3 条 LFS 规则。
- 提取出的 `wonderduck_rl/.gitignore`：忽略 `.venv`、`logs`、`*.onnx`、`*.pt`、`wandb` 等产物。
- 仓库 `.git/info/exclude`：本机追加 `wonderduck_rl/`，让嵌在仓库目录下的训练工作目录不显示为未跟踪文件；该文件不进入 Git 历史。

## 2.8 为什么这样设计

- **为什么用官方 Ubuntu 官方签名驱动包，而不是官网 `.run` 手动安装**：apt 包由 Ubuntu 针对每个内核版本自动构建并签名，Secure Boot 开启时可直接加载；手动 `.run` 安装容易与内核升级脱节（本机最初的问题正是模块与内核脱节），且卸载/回滚麻烦。[官方文档 + 本机实测]
- **为什么驱动更新后要重启**：内核模块在系统启动时加载；更新内核和模块后，要进入新内核并重新加载模块。本机在旧内核上 `modprobe nvidia` 先验证可用，最终以重启到 `7.0.0-56-generic` 完成验证。
- **为什么用 `uv` 而不是系统 Python / conda**：`uv` 同时管理 Python 解释器（3.12.16）、锁文件依赖解析和虚拟环境，速度快且可复现；官方工程已提供 `uv.lock` 和 `pyproject.toml` 的 uv 配置。[官方文档 + 源码]
- **为什么用 `--frozen`**：工程包已经提供经过官方验证的锁文件，冻结它避免“装出来的版本和官方不一样”；想升级依赖应显式更新锁文件并验证，而不是让同步过程自动漂移。
- **为什么环境建好后用 `--no-sync`**：避免每次运行命令都做一次依赖一致性检查/潜在改动，减少启动时间与意外；代价是如果手动改了依赖，需要你自己显式 `uv sync`。
- **为什么要在英文路径下**：减少中文/空格路径在编译脚本、shebang、C/CUDA 工具中的兼容风险；同时单一顶层目录让“资料”和“可运行环境”关系清晰。
- **为什么需要临时 `--with pytest`**：不修改官方锁文件的前提下运行测试；如果正式把 pytest 加入项目依赖，应当作为一次显式的项目配置变更来讨论和验证。
- **为什么短跑试跑只跑 5 轮**：以最小成本验证“环境 → 仿真 → GPU 计算 → 训练更新 → 保存存档”整条链路可用，不等同于训练有效。真正的训练效果评估在后续阶段做。

## 2.9 常见错误与排查方法

| 症状 | 可能原因 | 诊断步骤 | 处理建议 |
|---|---|---|---|
| `nvidia-smi` 报 `couldn't communicate with the NVIDIA driver` | 内核模块缺失或与运行内核版本不匹配 | `uname -r`；`lsmod \| grep nvidia`；检查 `/lib/modules/$(uname -r)/kernel/` 下有无 nvidia 模块；`dpkg -l \| grep linux-modules-nvidia` | 安装与运行内核/新内核匹配的 Ubuntu 签名驱动与模块包，重启后验证（见 2.6.3） |
| Secure Boot 下模块加载报签名错误或 `modprobe: Key was rejected` | 模块未签名或签名不被信任 | `modinfo nvidia \| grep -E 'vermagic\|signer'`；`dmesg \| grep -i nvidia` | 优先使用发行版签名包；DKMS（Dynamic Kernel Module Support，动态内核模块支持）方案需配置 MOK（Machine Owner Key，机器所有者密钥）`[VERIFY: 本机未使用 DKMS]` |
| `torch.__version__` 是 `2.9.1+cpu`、`torch.cuda.is_available()` 为 `False` | 装成了 CPU 版轮子 | 看 `torch.__version__` 与 `torch.version.cuda` | 删除 `.venv` 后重新 `uv sync --frozen`；不要手工 `uv pip install` 替换 |
| `uv sync` 报 `requires-python` 不匹配 | 用了系统 Python 3.14 或旧 `.venv` | `uv python list`；`uv run --no-sync python --version` | 设置 `UV_PYTHON_PREFERENCE=only-managed`，删除旧 `.venv` 后重新同步 |
| `failed to spawn Python child process` | 复制了别的机器/路径留下的 `.venv` | 查看 `.venv` 是否异常古老、路径是否变化 | 删除 `.venv` 重新 `uv sync --frozen` |
| `error sending request` / 下载中途断开 | 网络超时 | 检查是否设置了超时变量 | `export UV_HTTP_TIMEOUT=600` 后重试，已下载缓存会复用 |
| 卡在 `Resolving` 很久后失败 | 需要访问 GitHub 拉取 BAM 依赖 | 检查网络/代理 | 检查网络后重试；成功一次后走缓存 |
| `No module named mjlab_microduck` | 不在工程目录 | `pwd` | `cd /home/kelly/WonderDuck_RL/wonderduck_rl` 后再运行 |
| `No module named pytest` | 锁文件未声明 pytest | 查看 `pyproject.toml`/`uv.lock` | `uv run --no-sync --with pytest pytest tests -q`（不改锁文件） |
| 移动工程目录后 `uv run` 异常 | `.venv` 内记录旧绝对路径 | 查看 `.venv/bin/` 脚本首行 shebang（解释器路径声明）或报错 | 删除 `.venv` 后在新路径重新 `uv sync --frozen` |
| 任务名找不到或 `list-envs` 任务数不对 | 任务名大小写拼写错误；环境未正确注册 | 对照 52 任务列表；确认从正确目录运行 | 使用与注册表完全一致的 `Mjlab-Velocity-Flat-Wonderduck` 等名称 |
| 短跑试跑报 GPU 显存不足 | 其他进程占用或环境数设置过大 | `nvidia-smi` 看占用；确认 `--env.scene.num-envs` | 关闭无关 GPU 进程；试跑按官方用 256 环境 |

## 2.10 动手练习

> 以下均为**只读检查**，不会修改项目文件。请你在终端执行并把结果与判断告诉我。

### 练习 1：自下而上检查整条环境链

**请你执行**：

```bash
uname -r
lsmod | grep -i nvidia
ls -l /dev/nvidia0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cat /proc/driver/nvidia/version

cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python -c "import sys, torch; print(sys.executable); print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
uv run --no-sync list-envs | grep -c 'Wonderduck'
```

- **目的**：独立验证第 1 层到第 5 层都正常，并确认命令用的是 `.venv` 内的 Python 而不是系统 Python。
- **预期结果**：内核 `7.0.0-56-generic`；nvidia 模块已加载；`/dev/nvidia0` 存在；`nvidia-smi` 显示驱动 `595.112.07`、`16376 MiB`；`sys.executable` 指向 `/home/kelly/WonderDuck_RL/wonderduck_rl/.venv/bin/python`；torch 输出 `2.9.1+cu128 12.8 True NVIDIA RTX A4000`；WonderDuck 任务数为 `7`。
- **常见失败原因**：如果 `sys.executable` 是 `/usr/bin/python3.14`，说明你可能在错误目录或用了系统 python 而非 `uv run`。

### 练习 2：用 uv 查看锁文件与环境的关系

**请你执行**：

```bash
cd /home/kelly/WonderDuck_RL/wonderduck_rl
uv run --no-sync python -c "import sys; print(sys.version)"
ls -lh .venv | head -5
du -sh .venv
grep -n 'name = "torch"' -A4 uv.lock | head -12
```

- **目的**：体会“锁文件声明精确版本 → `.venv` 是按它生成的本地产物”。
- **预期结果**：Python 3.12.16；`.venv` 约 7.9 GB；`uv.lock` 中能看到 `torch` 的版本 2.9.1 及来源信息。
- **提示**：不要把 `.venv` 提交到 Git，也不要从别的机器复制过来。

### 练习 3：判断三种故障该先查哪一层

判断以下故障最先应该检查分层链中的哪一层、用什么命令：

1. `import torch` 成功，但 `torch.cuda.is_available()` 为 `False`，且 `torch.__version__` 是 `2.9.1+cpu`。
2. `uv sync` 报错 `No Python at ...` / requires-python 不匹配。
3. `uv run --no-sync train ...` 报 `No module named mjlab_microduck`。

**提示**：1 在第 3–4 层（检查 torch 轮子版本与 `.venv`，重装环境）；2 在第 4–5 层（检查 uv 托管的 Python 与旧 `.venv`）；3 是工作目录/第 5 层调用路径问题。

## 2.11 自测题

1. **为什么为 7.0.0-42-generic 编译的 NVIDIA 内核模块不能加载到 7.0.0-56-generic 内核？**
2. **`nvidia-smi` 显示 `CUDA Version: 13.2`，PyTorch 显示 `+cu128`（运行时 12.8），Warp 日志显示 CUDA Toolkit 12.9。这些数值矛盾吗？为什么？**
3. **背景里最初 `nvidia-smi` 失败的直接根因是什么？至少说出两个诊断证据。**
4. **`uv sync --frozen` 与 `uv lock` / 普通 `uv sync` 的区别是什么？为什么官方要求用 `--frozen`？**
5. **为什么 `.venv` 不能跨机器或跨路径复制？本机哪个操作验证了这一点？**
6. **`.venv` 里的 `torch.__version__` 显示 `2.9.1+cpu` 时如何处理？为什么不要手工 `uv pip install torch==2.9.1+cu128`？**
7. **官方 5 轮短跑试跑的四个判据是什么？本机实际结果是什么？**
8. **为什么 `uv run --no-sync pytest tests -q` 会失败？本章如何在不修改锁文件的情况下运行测试？**
9. **`UV_HTTP_TIMEOUT=600` 和 `UV_PYTHON_PREFERENCE=only-managed` 各自解决什么问题？**
10. **说出本章验收后的环境版本基线（至少：系统、内核、驱动、GPU 显存、Python、torch、uv、mjlab、warp-lang）。**

### 参考答案（提示版）

1. 内核模块依赖特定内核版本的内部接口（`vermagic` 标记），内核升级后旧模块不兼容、无法加载；需要为该内核重新编译或安装对应模块包。
2. 不矛盾：13.2 是驱动最高支持的 CUDA 版本（向后兼容）；12.8 是 PyTorch 轮子内置 runtime；12.9 是 Warp 轮子内置 Toolkit；只要驱动 ≥ 运行库要求即可。
3. 运行内核为 `7.0.0-48-generic`，但已装的 NVIDIA 内核模块只为 `7.0.0-42-generic` 构建；证据：`uname -r` 与 `dpkg -l` 显示的模块包版本不一致、`lsmod | grep nvidia` 无输出、`/dev/nvidia0` 缺失、`nvidia-smi` 报无法与驱动通信。
4. `--frozen` 严格按现有 `uv.lock` 安装、不重新解析也不改锁文件；普通 `uv sync` 可以更新锁文件/解析版本；官方要复现验证过的精确依赖，避免版本漂移。
5. `.venv` 内的可执行脚本与配置记录了绝对路径；移动目录后旧路径失效，必须重建。本机把工程从 `/home/kelly/wonderduck_rl` 移到 `/home/kelly/WonderDuck_RL/wonderduck_rl` 后删除旧 `.venv` 并重新 `uv sync --frozen`，重建后验证通过。
6. 说明安装的是 CPU 版轮子：删除 `.venv` 后重新 `uv sync --frozen`；手工 `uv pip install` 不会改锁文件，下次同步会按锁文件换回 CPU 版且不报错。
7. 环境数 256、动作 14 维、观测 61 维、5 轮跑完无 NaN；本机全部满足（`Number of environments | 256`、`shape: 14`、`shape: (61,)`、iteration 0/5–4/5、`nan_state: 0.0000`）。
8. `pytest` 未在 `pyproject.toml`/`uv.lock` 声明、`.venv` 里没有；使用 `uv run --no-sync --with pytest pytest tests -q` 临时叠加运行，实测 291 passed, 4 skipped。
9. `UV_HTTP_TIMEOUT=600` 防止大包下载网络超时中断；`UV_PYTHON_PREFERENCE=only-managed` 强制 uv 只用托管的 Python（3.12.16），避免误用系统 Python 3.14 导致 `requires-python` 不匹配。
10. Ubuntu 26.04.1 LTS；内核 `7.0.0-56-generic`；驱动 `595.112.07`；RTX A4000 显存 `16376 MiB`；Python `3.12.16`（uv 托管）；torch `2.9.1+cu128`（runtime 12.8）；uv `0.13.6`；mjlab `1.3.0`；warp-lang `1.12.0`。

## 2.12 阶段总结

### 已掌握（通过本章应能做到）

- 画出 GPU 硬件 → 内核/模块 → 设备节点/驱动 → CUDA 运行库 → `.venv`/Python 的分层链，并自下而上定位问题。
- 解释 NVIDIA 驱动内核模块与运行内核匹配的必要性，以及本机 `nvidia-smi` 故障的诊断、修复和验证全过程。
- 解释 `uv`、`.venv`、`uv.lock`、`--frozen`、`--no-sync`、两个环境变量的用途；复现完整环境搭建流程。
- 复现并解释四项环境验收：CUDA 版 PyTorch 验证、`list-envs`（52 任务 / 7 个 WonderDuck 任务）、自检测试（291 passed, 4 skipped）、官方短跑试跑（256 环境、5 轮、动作 14 / 观测 61、无 NaN）。
- 说出常见环境错误的症状、诊断命令与修复方式。

### 仍不确定 / 待验证

- `[VERIFY]` 正式训练（4096 环境、10000 轮）在本机 RTX A4000 16 GiB 上的显存占用、迭代耗时与稳定性（需在后续训练阶段实测）。
- `[VERIFY]` `pytest` 未在锁文件声明是工程包的有意选择还是遗漏；是否需要以受控方式加入项目依赖（后续如涉及项目配置变更再评估）。
- `[VERIFY]` 4 个跳过测试中的 `Model/velocity.onnx not present` 是否与运行目录或模型路径约定有关（后续推理章节核对）。
- `[VERIFY]` 其他发行版/启用 DKMS 的机器上驱动修复步骤的差异（写入知识资产时已标注适用边界）。
- `[VERIFY]` 训练工程包与 `3 源码资料/wonderduck_rl-main.zip` 的确切版本关系（留待阶段 2）。

### 下一阶段依赖什么

阶段 2（读懂项目结构并复现官方流程）依赖本章确认的环境基线：

1. 工程位于 `/home/kelly/WonderDuck_RL/wonderduck_rl`，`.venv` 已按 `uv.lock` 重建且验证 CUDA 可用；
2. 后续所有工程命令使用 `uv run --no-sync ...`；
3. 已确认 `Mjlab-Velocity-Flat-Wonderduck` 任务可注册并能在 GPU 上完成 5 轮短跑。

下一章（第 3 章）将从第一性原理讲解双足机器人运动、控制与强化学习，为阅读项目配置与源码建立概念基础；在进入阶段 2 实操前，请先确认本章理解无误。
