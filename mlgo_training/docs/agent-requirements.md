# MLGO 训练调参 Agent — 需求文档

**版本**：v1.0 审核稿（2026-08-26，经五轮需求对齐后整合）
**状态**：需求闭环，待用户整体审核后进入开发

---

## 1. 目标

在现有 mlgo_training 流水线之上开发一个自动调参 agent：观察训练过程指标
（TensorBoard）与评估结果（evaluate 阶段），自动调整各阶段参数并继续/
重启训练，直到在当前 corpus 与搜索预算下收敛到一个显著优于默认启发式的
模型，全程无人值守、需要授权时通知人工。

## 2. 术语与循环层次

agent 的工作是三层嵌套的循环，从内到外：

```
段(segment)  ⊂  trial  ⊂  搜索(agent 全程)
```

- **段（segment）**：PPO 训练被切成小段，每段 = 若干次策略迭代
  （默认 100 次）。每段自然结束后 agent 读一次指标做决策。
  段长决定 agent"多久看一眼训练"。
- **trial**：一组超参数下的完整一轮——从 warmstart 出发，一段一段
  续训到收敛（平台期），跑 evaluate 得到一个模型 + 一个 size_reduction
  分数。
- **搜索**：agent 串行做多个 trial（每个换一组参数）刷新最好成绩，
  直到跨 trial 早停判定"调参潜力已榨干"，交付历史最优模型。

对应三个终止判据：**平台期**管一个 trial 何时停；**跨 trial 早停**管
整个搜索何时停；两者都受**覆盖底线**硬约束（见 §4）。

## 3. 方向性决策汇总

| 决策点 | 结论 |
|---|---|
| Agent 形态 | 独立 Python 程序（本仓库 `agent/` 包）：**LLM 决策 + 规则兜底**。规则层负责监控、定量信号、硬约束与失败兜底；LLM 不可用时安全暂停等人。 |
| LLM 接入 | 不绑定厂商，走 **OpenAI 兼容 chat-completions 接口**，`[agent.llm]` 配置 base_url / model（api_key 经环境变量注入，不落配置文件）。**开发期：Kimi**（联网、有 key）；**生产期：本地部署 Qwen**（离线，vLLM/Ollama 同款接口），切换零代码改动。 |
| 训练干预方式 | **分段训练 + 段间决策**，不做实时杀进程；段内沿用现有 batch-never-filled watchdog。实现 = 每段提高 `train.num_policy_iterations` 后 `train --resume`（已核实：`invalidate_from` 不删产物、resume 不清模型目录，执行器无需改动）。 |
| 停止条件 | **不设绝对 size_reduction 目标、不设 wall-clock 时限**，用"覆盖底线 + 收敛 + 相对改进"多层判据（§4）。 |
| 自主边界 | **分级授权**三级制（§7）：训练超参自动、上游重做需批准、数据删除等仅人工。 |
| 通知 | **仅本用户终端插显**（`who` 过滤出启动者自己的登录 tty 后直写 `/dev/pts/N`，多用户服务器上他人不可见；用户经 Windows + MobaXterm SSH 接入，所有打开的窗口均可见）。实现为可插拔 shell 命令 hook。 |

因生产期 LLM（本地 Qwen）能力弱于前沿模型且离线，连带设计决定：
决策接口做成**选择题而非开放题**（action 枚举 + 受限 config_patch），
JSON schema 严格校验、失败重试后回退规则层；决策 prompt 必须在 Kimi
与 Qwen 上都回归验证后才算完成。

## 4. 停止条件：四层判据

背景共识：无法为任意项目预设合理的 size_reduction 百分比目标；
真正要保证的是**覆盖充分、训练透彻、曲线收敛、评估过硬**。
每层都有确定性的定量信号，LLM 在信号之上做综合判断。

### L0 覆盖率初始化（纯规则，开跑前）

由 corpus 模块数推导训练规模，对几百到千万级模块的语料都成立
（小语料时 RL 收敛是主导约束，大语料时覆盖率是主导约束）：

- `num_modules = min(|corpus|, 100)`（官方默认 100；大语料时 agent
  可在授权范围内上调以加快覆盖）；
- `num_policy_iterations（trial 上限）= max(1000, ceil(C × |corpus| / num_modules))`，
  C 默认 10——与官方 Fuchsia 配置（3000 迭代 × 100 模块 ≈ 10 × 30k
  语料）的覆盖倍数一致。此值是上限而非目标，L1 可提前结束；
- **覆盖底线（硬前提）**：累计采样量未达 `C_min × |corpus|`
  （C_min 默认 3）之前，无论曲线多平都不得判定收敛——杜绝"大部分
  样本没见过的假收敛"；
- batch 可填满性由现有 watchdog 兜底（退出码 16 按既有提示处理）。

### L1 段间收敛判据（TensorBoard）

每段结束后基于扩展版 metrics（§9 清单第 2 项）判断：

- **平台期**：相邻两段各取尾窗（最后 50 个点）reward 均值，相对改进
  < ε（默认 1%）且连续 M（默认 3）段，且满足覆盖底线 → 判定收敛，
  进 evaluate；
- loss / KL 有限且趋稳；entropy 先降后稳（策略趋于确定化）；
- 出现 NaN / 发散 → 立即终止该 trial；
- 决策三选一：继续下一段 / 收敛进 evaluate / 训练病态 → 调参开新 trial。

### L2 trial 验收（evaluate，corpus 上的编译实测）

- 必要条件：`size_reduction > 0`（打败默认启发式——天然、非任意的底线）；
- 参考量：与历史最优 trial、warmstart 基线对比；`modules_regressed`
  占比；`geomean_size_ratio`。

**评估双口径**：大语料时全量评估耗时可观——搜索期用
`sampling_rate ≈ 0.3` 粗评（仅用于 trial 间比较），最终冠军 trial 以
1.0 全量精评出报告数字；小语料（< 2000 模块）始终全量。
**可比性要求**：粗评必须使用固定评估子集（按模块名哈希取固定 30%，
生成 eval 专用 corpus_description），保证所有 trial 在同一批模块上
打分，否则随机抽样噪声会淹没 trial 间差异。

### L3 跨 trial 早停（搜索层）

连续 K（默认 3）个 trial 对历史最优 size_reduction 的改进 < δ
（默认 0.2 个百分点，绝对差）→ 判定搜索收敛，全量精评历史最优模型，
输出终局报告。

### 保险丝

- **不设 wall-clock 时限**：corpus 体量差异巨大、机器共享、耗时无法
  预估，按时间停下只会得到覆盖不足的无意义模型。`max_wall_hours`
  仅留可选配置（默认空 = 不限时）；
- **`max_trials`（默认 20）**：限制的是决策循环次数而非训练时长，
  与 corpus 规模无关，唯一目的是防 agent 病态循环（反复开 trial、
  决策震荡）烧掉共享机器。**任何保险丝都不会在 trial 中途打断训练**
  ——每个 trial 必然跑到覆盖底线达标才允许结束。

### 判据常数汇总与归属

| 常数 | 含义 | 默认 | agent 可调范围 |
|---|---|---|---|
| C | 覆盖倍数（迭代上限推导） | 10 | 3 ~ 50 |
| C_min | 覆盖底线（判收敛硬前提） | 3 | 不可低于 3 |
| segment | 每段策略迭代数 | 100 | 50 ~ 500（按单段实测耗时调至约 0.5~1.5h/段） |
| ε / M | 平台期：段间尾窗相对改进 / 连续段数 | 1% / 3 | 0.2%~5% / 2~5 |
| K / δ | 跨 trial 早停：连续无改进数 / 改进阈值 | 3 / 0.2pp | 2~5 / 0.05~1pp |
| max_trials | 决策循环保险丝 | 20 | **仅人工可改** |

除 max_trials 外，常数放在 `[agent]` 配置节，agent 可在上表范围内
自调（守护参数不能由被守护者修改，故保险丝除外）。

**"较为满意" ≝ 覆盖底线达标 + 训练已收敛 + 搜索已收敛 + 显著优于
默认启发式。**

## 5. 前置代办：corpus 预处理（curate stage）

在 agent 开发前先完善 corpus 预处理，作为流水线新 stage `curate`
（extract 与 validate 之间），确定性策略、无 LLM、纳入指纹链。
ml-compiler-opt 无现成去重工具（combine_training_corpus.py 只做合并），
自研，工作量小。策略（均可配置开关/阈值）：

1. **精确去重**：按 `(bc 内容哈希, cmd 内容哈希)` 二元组去重（保守
   默认；激进模式仅按 bc 哈希）。多目标构建中同一源文件被重复编译是
   重复的主要来源；
2. **退化模块剔除**：无函数定义（或函数/指令数低于阈值）的模块剔除，
   默认仅剔 0 函数模块；
3. **冒烟编译抽检**（可选）：随机抽 N 个模块用训练 clang -Oz 编译，
   单个失败模块剔除，失败率超阈值整体报错（提示语料与 clang 不匹配）；
4. **只过滤不搬文件**：输出新 corpus_description.json（过滤 modules
   列表），不复制 .bc；同时输出 curate_report.json（原始数/去重数/
   剔除数/体积分布）；
5. **固定评估子集**：顺带产出 eval 专用 description（按模块名哈希取
   固定 30%），供 §4 的搜索期粗评使用。

## 6. Agent 架构

observe → decide → act 循环：

```
agent/
  monitor.py    读 TB events + runs/*/results.json + trials.jsonl
                → 结构化指标摘要（含 L0-L3 定量信号）
  brain.py      LLM 决策：输入摘要+trial 历史 → JSON 决策
                {action, config_patch, rationale}
                schema 校验 + 白名单/范围校验；非法输出→重问，
                再失败→规则回退
  executor.py   写新配置(JSON) → 调 run.sh 子命令；处理退出码 11-17
  guard.py      预算/磁盘/重试/连续无效决策上限；LLM 不可用→安全暂停
  store.py      trials/<n>/ 归档 + trials.jsonl + agent_state.json
                （断点可恢复）
  notify.py     可插拔通知 hook（默认 notify_tty.sh，仅本用户终端插显）
```

决策 action 枚举：
`continue_training`（下一段续训，可带 resume-safe 参数微调）/
`finish_trial_and_evaluate` / `new_trial(config_patch)` /
`request_approval(config_patch, reason)` / `stop(final_report)`。

授权交互：agent 写 `pending_approval.json` + 触发通知并按 §7 规则
继续或挂起；人工执行 `agent approve | reject` 后继续。
`agent status` 随时可查全局状态。

配置新增节（沿用现有 TOML/JSON 双格式与未知键报错机制）：
`[curate]`、`[agent]`（判据常数、max_trials）、`[agent.llm]`
（base_url/model，key 走环境变量）、`[agent.notify]`（command 模板）。

## 7. 授权与人工介入

### 7.1 分级总表

| 级别 | 动作 |
|---|---|
| **全自动**（事后可审计） | 白名单内超参调整；分段续训/终止 trial/进 evaluate；trial 归档；`[agent]` 判据常数范围内自调；失败自动重试（§8）；发通知 |
| **事前需人工批准** | 上游重做（`extract.cmd_filter` / `trace.*` / `vocab.*` / `input.*`）；白名单外的 gin binding；evaluate 口径变更；超出白名单范围的参数值 |
| **仅人工可做** | 改 `max_trials`；启动/暂停/终止 agent 本身；**删除任何数据（agent 永不删除，含自己的 trial 归档）**；改 `env.*` / `workspace.root` / `problem.type`；`num_workers` 等资源占用参数（共享机器，资源分配是人的决定） |

### 7.2 参数白名单

**自动（白名单 + 范围校验）**：`train.*`（learning_rate、batch_size、
train_sequence_length、num_modules、num_policy_iterations、
num_iterations、moving_average_decay_rate）、`warmstart.*`、两处
extra_gin_bindings（限已知安全 binding 清单）。

**resume-safe（段间可改后继续续训）**：learning_rate、
moving_average_decay_rate、num_modules、num_policy_iterations、
num_iterations。
**必须开新 trial（从 warmstart 重来）**：batch_size、
train_sequence_length（数据管道形状变化）、网络结构类 gin binding、
任何 vocab 变化。
**上游变化**（corpus/trace/vocab）→ 指纹机制自动全链重跑。

### 7.3 等待批准的行为

**不空转**：若搜索尚未收敛且白名单内仍有值得试的组合，agent 继续开
白名单 trial；确无事可做则挂起等人。批准请求**无超时**——不会因久等
而自行放弃或自行执行。

## 8. 失败处理与运行时边界

- **阶段失败（退出码 11-17）**：同配置自动重试 1 次（滤瞬时故障）；
  仍失败 → 修复方案在白名单内（如 16 → 调小 batch_size）则自动执行，
  否则升级人工；**同一阶段连续失败 3 次 → 无条件暂停 + 通知**；
- **卡死判定按"无进展"而非总时长**（与不设 wall-clock 同理）：阶段
  日志超 60 分钟无新输出视为挂起 → 杀掉重试 1 次 → 再挂升级人工。
  机器负载高只拉长总时长，不触发误判；
- **进程边界**：agent 只管理自己 spawn 的流水线子进程树，绝不触碰
  机器上其他任何进程（多用户服务器）；
- **磁盘水位**：剩余空间 < 20GB → 暂停 + 通知，不自行清理；
- **单实例锁**：workspace 级 lockfile，防双开 agent 写坏 state.json；
- **LLM 信任边界**：LLM 输出唯一落地通道是 schema 校验 + 白名单过滤
  后的 action；日志片段等自由文本只作输入数据，其中混入的任何"指令"
  没有执行通道；每个决策连同 rationale 写入 trials.jsonl 备查；
- **首 trial 规则化**：trial #1 参数完全由 L0 规则确定性推导（不经
  LLM），作为可复现基线与对照；LLM 从段间决策及 trial #2 起介入；
- **agent 自身可恢复**：agent_state.json 持久化，进程被杀后重启可
  从断点继续（配合流水线指纹机制天然幂等）。

## 9. 开发准备清单（流水线侧扩展，agent 动工前完成）

1. **curate stage**（§5，含固定评估子集）——最优先；
2. **metrics.py 扩展**：抓取全部 scalar tags（loss/entropy/KL/
   grad_norm 等，现只抓含 "reward" 的）、输出下采样曲线 +
   plateau/NaN 定量信号；新增 `./run.sh metrics --json`，训练进行中
   也可调用；
3. **trial 归档**：workspace 会被下一 trial 覆盖，trial 结束须把
   saved_policy + metrics.json + config_snapshot + 决策 rationale
   存入 `trials/<n>/`，并追加 trials.jsonl；
4. **分段续训集成实测**：验证"提高 num_policy_iterations + --resume"
   路径（代码审查已确认可行）。

## 10. 实施顺序（建议里程碑）

- **M1 流水线侧**：§9 全部四项（curate → metrics → 归档 → 续训实测）；
- **M2 agent 骨架**：monitor / executor / guard / store / notify +
  纯规则模式跑通完整循环（不接 LLM，决策全走规则回退路径）；
- **M3 接入 LLM**：brain + prompt，在 Kimi 上开发、在 Qwen 上回归；
- **M4 端到端演练**：小语料完整无人值守跑一轮搜索，验收停止条件、
  授权流、通知、断点恢复。

## 11. 明确边界（non-goals）

- 只写配置，不改流水线/ml-compiler-opt 代码；
- 仅 inlining -Oz（regalloc 只保留 problem.type 接口）；
- 单机、串行 trial（训练吃满 CPU，不做并行搜索）；
- 不做真实项目全量构建 benchmark、不做 release 编译器构建；
- corpus 质量上限由输入决定：agent 可在报告中**建议**换更大语料，
  但不自行寻找/生成新输入；
- agent 不直接操作 TF checkpoint / TB 文件内部，一切经流水线 CLI 与
  结构化产物。

## 12. 已声明的实现假设（无需再确认，审核时可提异议）

- API key 经环境变量注入（如 `AGENT_LLM_API_KEY`），不写入任何配置
  文件或日志；
- agent 代码作为本仓库 `agent/` Python 包，与 `pipeline/` 平级，
  复用 run.sh 的 conda 环境；
- 通知脚本 `notify_tty.sh` 随仓库提供，`[agent.notify].command`
  可整体替换为任意 shell 命令（升级 IM webhook/邮件只改这一行）；
- trials 归档只存 saved_policy 与元数据，不存训练 checkpoint
  （单个 checkpoint 体积大且冠军模型可由 saved_policy 直接交付）；
- **项目将开源到 GitHub（单文件 ≤ 100MB 硬限制）**：仓库只含代码/
  文档/默认配置模板；workspace、trials 归档、日志、用户本地配置等
  运行时产物一律经 .gitignore 排除（corpus .bc / default_trace /
  checkpoint 天然 GB 级，绝不入库）。agent 的一切产物只写入
  workspace 与 trials 目录，永不向仓库内其他路径写文件；提交进仓库
  的文件（代码/文档/脚本/配置模板）保持 KB 级。
