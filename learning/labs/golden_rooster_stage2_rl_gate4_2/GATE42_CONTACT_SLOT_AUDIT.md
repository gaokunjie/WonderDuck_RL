# GATE42_CONTACT_SLOT_AUDIT

日期：2026-12-31  
Gate：Gate 4.2（接触槽 mask 稳定识别、日志与 fail-closed 审计）  
实现：`contact_slots.py`；测试：`tests/test_contact_slots.py`（5 tests）  
证据：`analysis/probe_contact_1env_summary.json`、`analysis/probe_contact_1env_780.csv`、`analysis/probe_contact_2env.log`、`analysis/gate42_contact_slot_audit.json`、真实 64env 运行 `runs/residual0_64env_20261231_110923_seed1001_env64/contact_slot_audit.json`

> 证据分级：**A** 已由代码/单测/探测日志证明；**B** 真实仿真观察；**C** 训练期利用/长时稳定性未验证；**D** 后续建议。

## 1. 为什么不能直接使用 mjlab ContactSensor 的 slot 索引（A）

- mjlab `ContactSensorCfg` 文档明确 `reduce="none"` 为 *fast, non-deterministic*；sensor 数据 `found/force/pos/...` 的 16 个 slot 仅表示当前匹配批次位置，并非持久接触 ID。
- 1 env 780 步探测（`analysis/probe_contact_1env_summary.json`）：raw Warp `contact.rows` 的几何对固定为 terrain+left(52)/right(117)，但 raw 行序号在各步出现 2 种排列模式（778 步 `[0,2,4,6]/[1,3,5,7]`，2 步 `[0,2,4]/[1,3,5,6,7]`）；sensor slot pattern 也随 valid 接触数变化（left `(0,1,2,3)` 778 步 / `(0,1,2)` 2 步；right `(0,1,2,3)` 716 步 / `(0,1,2)` 64 步）。
- 2 env 探测（`analysis/probe_contact_2env.log`）：raw `contact.geom` 400 行中 row0 world1、row2 world0、row4 world1、row6 world0… **跨 env 交错**；`worldid` 决定归属。任何依赖 raw 行号或 sensor slot 序号的做法都会把列表排序/跨 env 交错误当接触切换。
- 足底局部坐标探测：contacts 在 foot geom 局部系 x≈-0.007m 平面，y/z 跨约 ±0.02m；按象限或 kmeans 4 簇定义“空间槽”在 780 步正常接触中分别发生 **312/124** 次（quadrant）或 **310/235** 次（kmeans）mask 变化（A 脚本统计），不能作为稳定接触槽 ID。

## 2. 采用的稳定标识：canonical geom-pair semantic slots（A）

`ContactSlotTracker` 在构造时从编译后 MuJoCo model 按名字解析固定 geom ID（避免依赖场景前缀）：
`terrain=0`, `robot/left_foot_collision=52`, `robot/left_foot_upper_collision=49`, `robot/right_foot_collision=117`, `robot/right_foot_upper_collision=114`（实际 model 值由 tracker 解析并写入 audit JSON）。

每只脚定义 4-bit 语义槽（`SLOT_ID_LAYOUT version=gate42_canonical_geom_slots_v1`）：

| bit | 槽名 | 定义（active raw contact row 集合存在性） |
|---:|---|---|
| 0 | sole_ground | `left/right_foot_collision ↔ terrain` |
| 1 | upper_ground | `left/right_foot_upper_collision ↔ terrain` |
| 2 | sole_other | `left/right_foot_collision ↔ 任一非 terrain geom` |
| 3 | upper_other | `left/right_foot_upper_collision ↔ 任一非 terrain geom` |

- 对每个 env 过滤 `worldid==env_id`、`dim>0`、`efc_address[:,0]>=0` 的 active raw rows；把每类槽的命中行数 scatter_add 到 `(N,8)`，存在性即 bitmask。该定义是**集合成员测试**，对 raw 行顺序/跨 env 交错完全不变（已用多组 permutation 单元测试，mask/计数逐位一致）。
- 不访问/不依赖 `smoke_left_foot_contact`/`right_foot_contact` 的 slot 顺序；传感器 slot 置换对 tracker 输出无影响（单元测试显式加入 sensor 对象验证）。
- 正常接触期间稳定性（B）：真实 64env residual=0 780 步共 49,920 env-steps，**L1_R1 占 49,920/49,920（100%）**；`left/right_contact_start` 各 64（每个 env 首步初始接触获取），`end=0`、`switch=0`、`reimpact=0`；`slot_valid` 全部 true；contact gate 在全部49,920步（含B_hold 4,800步）为 true。1env residual=0 与非零 residual 运行同样 `L1_R1` 780/780 步、0 invalid。

## 3. 事件记录（A/B）

- `contact_start`：当前该足 mask 非零且（无上一步或上一步 mask 为零/首步获取）。
- `contact_end`：上一步 active、当前 mask 为零。
- `contact_switch`：上一步与当前均 active 但 mask 发生变化（例如 sole→upper 或增加 other 槽）。
- `reimpact`：沿用 Gate4.1/Gate2 定义——上一步 `cnt<=0 → 当前 cnt>0`，或上一步 `fn<=1e-6 → 当前 fn>0.05*weight_n`；**episode 首步/reset 后首步屏蔽**（与 Gate2 termination/Gate4.1 语义一致）。
- `initial_acquisition`：首步/reset 后第一次接触获取；首步 gate 采用 current mask 作为 prev mask 以避免把初始获取误判为 slot switching（真实 start 仍记日志）；reimpact 首步强制 false。
- 每 env 每 step 记录 `left/right_slot_mask`、`left/right_slot_mask_raw_prev`、start/end/switch/reimpact 各足与组合、`left/right_sole_ground_raw_count`、`slot_valid`、`slot_invalid_reason`、以及 contact gate 子条件（both_contact/no_hover/no_reimpact/slot_stable）。episode 汇总保存 per-foot start/end/switch/reimpact 计数与最后 mask。

## 4. 缺失/非法/不一致 fail-closed（A）

`raw_slot_extract` 以 bitmask reason 记录并置 `slot_valid=False`：
- `REASON_RAW_UNAVAILABLE`：`env.sim.data.contact` 或 geom/worldid/pos/dist/dim/efc_address 缺失/不可读；
- `REASON_SHAPE`：数组 ndim/列数/length 不一致；
- `REASON_NONFINITE`：active contact 的 pos/dist 非有限；
- `REASON_ILLEGAL_ROW`：active row geom ID 越界、foot geom 出现在 inactive/非法行（dim≤0 或 efc<0 或非有限）、geom 自配对、active row worldid 越界；
- `REASON_COUNT_INCONSISTENT`：measurement `left_count>0` 与左足 sole-ground 槽存在性不一致（或右足同理）——这是 raw contact 与 sensor/measurement 之间的 fail-closed 一致性校验；
- `REASON_MEASUREMENT_INVALID`：measurement count 非有限。

Env 在发现 `slot_valid=False` 时向 reward_v1 传入**故意不匹配的 prev/current masks**（-1 vs -2），使 `contact_quality_gate(enforce_slot_stability=True)` 判定 gate=False，正 load/support/return reward 归零；**从不设置 enforce_slot_stability=False，也不通过关闭 contact gate 让奖励重新生效**。负向惩罚仍有限计算；真实 env 的官方安全终止/21 checks 不变。单元测试覆盖缺失 raw、NaN、越界 geom、inactive foot row、count 不一致、measurement NaN、gate 正常/失败路径与 raw/sensor 顺序置换不变性（6/6 PASS）。

## 5. 真实仿真审计结果（B）

| 运行 | env-steps | slot_invalid | mask patterns | starts L/R | ends L/R | switches L/R | reimpact L/R | gate true total / B_hold |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `residual0_64env_20261231_110923_seed1001_env64` | 49,920 | **0** | `L1_R1`: 49,920 | 64 / 64 | 0 / 0 | 0 / 0 | 0 / 0 | 49,920 / 4,800 |
| `residual0_1env_seed0_20261231_110836_seed0_env1` | 780 | **0** | `L1_R1`: 780 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 780 / 75 |
| `nonzero_1env_seed0_20261231_111232_seed0_env1` | 780 | **0** | `L1_R1`: 780 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 780 / 75 |

- 结论：正常接触期间 canonical slot mask 完全稳定，未因接触列表排序/跨 env 交错/足底点滑动误判；非零 residual 真实扰动下仍保持有效接触；gate 保持启用且全部通过。
- 局限（C）：canonical slot 是几何对语义存在性（每足 4 bit），不是单个接触点的持久身份；真实接触点的瞬时增减通过 `left/right_contact_count`、raw sole-ground count、Gate4.1 reimpact/count/hover 与官方 checks 另行监控；训练中若发生 sole↔upper/other 切换，mask 会变化并触发 gate false，但本基线未出现；长时/扰动训练下槽切换比例未知，需未来训练日志验证。
