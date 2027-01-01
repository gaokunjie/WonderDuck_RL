# GATE42_RISK_REGISTER

日期：2026-12-31  
Gate：Gate 4.2（集成后风险登记；真实仿真已完成但 0 次 PPO update/无训练）  
项目目录：`learning/labs/golden_rooster_stage2_rl_gate4_2/`

> 证据分级：**A** 测试/真实日志证明；**B** 真实仿真观察；**C** 未训练验证；**D** 后续建议。  
> 本登记不改变冻结基线、BAM、原21 checks/安全阈值、Gate1–4.1 证据；任何训练需另行明确批准。

| ID | 风险 | 证据/分级 | 影响 | 检测/验证 | 缓解/前置条件（D） | 状态 |
|---|---|---|---|---|---|---|
| R42-1 | 64env 多世界 GPU/Warp 数值不可逐位复现：同 seed/同代码的冻结 Gate3 64env 两次独立运行前5步 qpos max 4.89e-4/qvel0.0164；Gate4.2 vs 冻结 Gate3 参考 780步 raw max0.039/qpos0.0116；1env 与冻结 trace 控制输出0差/物理≤1e-6 | **A/B** 实测 + `gate42_baseline_equivalence.json` | 不能宣称64env逐位一致；若把微差误判为集成错误或被环境差异掩盖物理回归 | 1env 精确对拍；同进程/同 horizon 对照；记录 seed/代码/RNG/额外 reset；自复现性基线 | 后续对比使用容差/同进程基准并明确环境级噪声；如需逐位一致需单独研究冻结确定性仿真设置（不得改物理/阈值）；不降低21 checks/安全标准 | OPEN（已如实记录） |
| R42-2 | Reward_v1 CPU adapter：冻结 Gate4.1 posture refs 为 CPU tensor，直接 CUDA 输入报 device 错误；Gate4.2 env 将 reward/gate 输入移 CPU 后返回 device；若未来 device/dtype/grad 行为变化可能不一致或性能开销 | **A** 修复/单测/真实运行；**C** 训练性能未测 | GPU-CPU copy 每 step 64×数组增加耗时（实测64env 46s/780步可接受，但训练时需评估）；未来冻结模块更新可能改变设备假设 | 离线重放 vs Gate4.1 max2–3e-7；真实 reward finite；单测；保持 CPU 输入一致；记录 adapter 位置 | 不修改冻结 reward_v1；训练版可评估缓存/批量化但必须数值对拍证明一致；勿删除 device 适配导致训练崩溃 | CONTROLLED（已记录） |
| R42-3 | Contact slot 语义粒度：采用 geom-pair 语义槽（每足4 bit），不是单接触点持久 ID；空间点簇/象限槽在正常接触中翻转312/235次被弃用；接触点瞬时增减依赖 count/reimpact/hover 等其它字段监控 | **A/B** probe统计 + 真实49,920步L1_R1稳定；**C** 训练扰动下槽切换比例未知 | 若训练出现 sole↔upper/other 槽切换会触发 gate false；单点抖动未被 bitmask 精细区分 | 每步记录 masks/start/end/switch/reimpact/raw counts/gate原因；unit permutation测试；真实64env/invalid0 | 保持 canonical mask 语义；若需更细槽研究持久几何ID/接触簇并单独审计，不关闭 gate；监控训练槽事件率 | CONTROLLED（当前） |
| R42-4 | Fail-closed gate 可能导致学习崩溃或误锁：raw contact缺失/非法/非有限/count不一致时 slot_valid=false → mask故意不匹配→正 reward0；未来若传感器/raw数组变化触发全0 | **A** 单测/真实0 invalid；**C** 长时间/硬件变更未知 | 训练可能因 gate 误判学不到或 reward 冻结 | `slot_valid/invalid_reason` 每步日志；真实运行all valid；控制/接触配置冻结 | 训练前预检确认 slot_valid全部true；任何invalid即暂停审阅，禁止通过关闭 gate 绕过；保留原安全阈值 | OPEN（训练前监控） |
| R42-5 | 在线20项清单与 evaluator 未来漂移：当前基線3 seeds/model10 3 seeds/真实64env 64/64 无误配；若未来定义/阈值/字段改变未同步，terminal bonus 与评估可能分叉 | **A** 对拍；**C** 训练复杂轨迹/边界未全穷尽 | 训练发 bonus 但 evaluator 失败或反之 | 逐项 mapping JSON+测试；episodes逐项bool；每候选独立 evaluator | 保持 mapping/测试同步；任何新增 check 同步修改并审计；不以 terminal bonus 替代 evaluator；不得改原21 checks/阈值 | CONTROLLED（当前） |
| R42-6 | Reward 学习效果/参数未训练验证：band/rolling/contact gate/slip barrier/posture权重/terminal 在 PPO 优化下可能过强/过弱/被利用；真实 residual=0 仅基线集成验证 | **A** 离线/真实集成；**B** 真实基线reward统计；**C** 训练未知 | 学习失败/过保守/未达 T15/行为异常 | 未来批准训练后逐组件日志、KL/grad/value/EV、独立3seed eval、停止规则 | 不把集成运行当训练成功；任何训练需批准与分段预算；参数调整需审计；不修改冻结基线/阈值 | OPEN |
| R42-7 | Telemetry 无 update 模式不可用字段被误用为0或伪造：CSV写literal `"unavailable"`并附availability JSON；若下游解析强制float可能报错或填0 | **A** 测试真实64env CSV；**C** 未来训练解析器未知 | 误把 unavailable 当0或训练监控错误 | `telemetry_availability.json`、chunk availability、测试断言 unavailable string；真实运行验证 | 训练前解析器显式处理 unavailable/启用真实 update 后再产生数值；禁止默认填充0；保持可见性 | CONTROLLED（当前） |
| R42-8 | Telemetry trainer RNG/状态副作用：曾因 actor stochastic 采样消耗RNG导致 residual=0 轨迹偏离；已改为 deterministic forward+distribution.update并恢复初始化RNG；若未来修改 forward/sampling 可能重现 | **A** 修复前后对比/v5 1env exact0/单测 RNG不变；**C** 未来代码维护 | 影响与冻结基线/评测对拍 | 单测断言RNG逐位不变；1env trace精确对拍；每次改telemetry重跑 | 保持 deterministic forward 读取分布；不采样/不更新normalizer；训练时如启用随机采样需隔离开关与RNG审计 | CONTROLLED（当前） |
| R42-9 | 已修复缺陷重现/历史误用：早期失败 run（phase标签bug、extra reset、RNG、CPU device错误）保留在runs/；若误把旧run/5-step run当正式证据 | **A** 所有run唯一目录/汇总文件；`gate42_baseline_equivalence.json`指向有效run；失败记录在报告 | 误读旧运行/错误宣称等价或通过 | summary.json核对/对照报告/审计JSON/tests锁定有效run；保留失败不删 | 未来引用只认有效主运行与审计JSON；禁止删除历史；重跑使用新唯一目录 | CONTROLLED（已记录） |
| R42-10 | 训练/并发/评估保护与冻结漂移：本阶段无 optimizer update/无训练；未来若误把集成 runner 当训练或并发>限制/覆盖历史/改冻结文件 | **A** 证据前后125+4+3+history全一致；git/进程扫描；actor/critic/optimizer unchanged；guard | 违背用户授权/安全/可追溯性 | gate42_evidence.py before/after；tests冻结SHA；summary flags；ps扫描 | 训练必须另行明确批准，单训练进程/并发≤3；eval独立；保留所有run；不得修改Gate1–4.1/manifest/BAM/21checks | CONTROLLED（当前） |
| R42-11 | 资源/耗时与规模：64env×780实测46s、CPU8.0GB、GPU peak30MiB，无异常；未测试256/512 env/长训资源 | **A/B** 本次资源；**C** 长训未测 | 未来训练资源可能变化 | resources.json每run、超时/OOM停止规则 | 不自动扩env/训练；每次训练资源监控；异常即停报告 | CONTROLLED（当前A）/OPEN（未来） |

## 总结

- **高优先级训练前**：R42-1 多世界可复现性与对比容差规范；R42-4 槽valid训练监控；R42-6 reward学习未验证；R42-10 训练授权/冻结保护。
- **中优先级**：R42-2 CPU adapter 性能/一致性、R42-5 清单定义同步、R42-7/8 telemetry 可用性与 RNG 维护、R42-9/11 历史与资源。
- **当前结论**：Gate4.2 集成/真实仿真/无update telemetry验证完成；无 optimizer update、无 actor/critic参数修改；未启动训练/PPO smoke，等待人工审阅与明确下一阶段批准。
