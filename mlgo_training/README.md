# mlgo-training

自动化的 MLGO（inlining -Oz）模型训练流水线。基于
[mlgo_env](../mlgo_env) 搭建的环境（clang/LLVM 开发模式构建 +
ml-compiler-opt + mlgo conda 环境）。

用户提供构建产物（或现成 corpus），流水线自动完成：

```
extract ──> validate ──> trace ──> vocab ──> warmstart ──> train ──> evaluate
corpus提取   corpus校验   默认策略    特征分位数   行为克隆      PPO强化    策略评估+
(extract_ir)             轨迹采集    词表(可选)   (warmstart)   学习训练    指标提取
```

## 快速开始

1. 准备输入。两种方式任选：
   - **构建产物**（推荐）：目标项目用 mlgo_env 构建出的 clang 编译，编译选项
     加 `-Xclang -fembed-bitcode=all`，并导出 `compile_commands.json`
     （CMake 加 `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`）；
   - **现成 corpus**：已用 `extract_ir` 提取好的 corpus 目录。

2. 复制并编辑配置：

   ```bash
   cp config/default.toml my.toml
   # 编辑 my.toml: 填 input.compile_commands（或 mode="corpus" + corpus_dir）
   ```

3. 跑整条流水线（train 阶段可能长达数小时～半天，建议 nohup）：

   ```bash
   nohup ./run.sh -c my.toml all > train.out 2>&1 &
   tail -f train.out
   ```

4. 查看状态与结果：

   ```bash
   ./run.sh -c my.toml status
   cat workspace/artifacts/evaluate/metrics.json     # 机器可读指标
   tensorboard --logdir workspace/artifacts/model    # 训练曲线
   ```

最终产物：`workspace/artifacts/model/saved_policy`（可用于 LLVM release
模式嵌入或 `-mllvm -ml-inliner-model-under-training` 加载）。

## 命令

```
./run.sh [-c CFG] <command> [--force] [--resume]
```

| command | 说明 |
|---|---|
| `all` | 按需跑完整条流水线（已是最新的阶段自动跳过） |
| `extract` … `evaluate` | 跑到指定阶段为止（缺失/过期的上游阶段自动补跑） |
| `status` | 显示各阶段状态与最新指标 |

- `--force`：强制重跑指定阶段（`all --force` 全部重跑）
- `--resume`：train 阶段不清空模型目录，从已有 checkpoint 续训

## 增量与失效机制

每个阶段的"指纹" = 本阶段相关配置 + 输入文件哈希 + 上游阶段指纹。
重跑时指纹一致且产物存在的阶段直接跳过；任何配置或输入变化会自动使
该阶段及其所有下游失效。例如：

- 只改 `[train]` 超参重跑 `all` → corpus/trace/vocab/warmstart 全部复用；
- 改了 `extract.cmd_filter` 重跑 `all` → 从 extract 起全部重做；
- 换了 clang（重新构建过 LLVM）→ trace 起全部重做。

`num_workers`/`parallelism` 这类只影响速度的参数不参与指纹。

## 工作目录布局

```
workspace/
  artifacts/
    corpus/      extract_ir 输出（input.mode="corpus" 时不使用）
    trace/       default_trace（默认启发式轨迹）
    vocab/       特征分位数词表
    warmstart/   行为克隆模型（saved_policy）
    model/       PPO 训练输出（saved_policy、checkpoint、tensorboard events）
    evaluate/    performance_report.csv + metrics.json
  state.json     各阶段指纹与状态（增量机制的依据）
  runs/<run_id>/ 每次调用：config_snapshot.json、各阶段日志、results.json
  runs/latest -> 最近一次调用
```

`results.json` / `metrics.json` 为程序（如后续的调参 agent）设计：
包含各阶段状态与耗时、size 缩减比例（`size_reduction`，正数表示优于
默认启发式）、逐模块胜负计数、TensorBoard reward 曲线摘要。

## 给调参 agent 的接口约定

- 所有可调参数都在配置文件里（TOML 或 JSON 均可），
  `warmstart.extra_gin_bindings` / `train.extra_gin_bindings` 可透传任意
  gin 绑定，无需修改流水线代码；
- 典型循环：写一份新配置 → `./run.sh -c cfg.json all` → 读
  `runs/latest/results.json` 的 `metrics` → 决定下一组参数。
  增量机制保证只有受影响的阶段被重跑；
- 退出码：`0` 成功；`2` 配置错误；`11`-`17` 分别对应
  extract/validate/trace/vocab/warmstart/train/evaluate 阶段失败，
  失败阶段的日志路径记录在 `runs/latest/results.json`；
- 完全非交互，无任何标准输入等待。

## 常见问题

- **validate 报模块太少**：检查构建是否真的带了
  `-Xclang -fembed-bitcode=all`；或 `extract.cmd_filter` 过滤过严
  （如目标项目用 `-O2` 构建，可改为 `"^-O2|-Os|-Oz$"`）。
- **vocab 阶段内存过高**：调低 `vocab.sampling_fraction`、设置
  `vocab.parallelism`。
- **train 阶段报 "training makes no progress: batch never filled"**：
  官方 `train_locally.py` 在采集数据填不满一个 batch 时只警告并无限空转，
  流水线的 watchdog 会在连续 10 次警告后主动中止（退出码 16）。按提示
  调小 `train.batch_size` / `train.train_sequence_length`，或增大
  `train.num_modules` / 语料规模。
- **corpus 太小训练效果差**：这是输入侧问题——需要用更大的项目
  （官方 demo 用 Fuchsia）重新产出构建产物，流水线本身无法弥补。
- **中断续训**：`./run.sh -c my.toml train --resume`。
