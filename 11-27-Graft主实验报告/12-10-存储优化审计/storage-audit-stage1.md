# Conductor / Graft Stage 1 存储审计

取证时间为 2026-12-10T01:46:41-08:00。使用 Phase 2-CPU 的 H 集群开发容器 SSH 入口。远端删除、移动、截断、修改均为 0，GPU 操作 0。下列清理项仅供协调者审核。

| 场景 | 逻辑容量 | 实际占块 |
|---|---:|---:|
| 当前已测项目总量 | 3,076.30 GiB / 3,303.15 GB | 3,093.88 GiB / 3,322.03 GB |
| Tier 1 可释放 | 1,845.98 GiB / 1,982.10 GB | 1,845.98 GiB / 1,982.11 GB |
| Tier 2 新增释放 | 919.64 GiB / 987.45 GB | 919.65 GiB / 987.46 GB |
| Tier 1 后剩余 | 1,230.32 GiB / 1,321.05 GB | 1,247.90 GiB / 1,339.93 GB |
| 两级合计释放 | 2,765.61 GiB / 2,969.56 GB | 2,765.63 GiB / 2,969.57 GB |
| 两级后剩余 | 310.69 GiB / 333.60 GB | 328.26 GiB / 352.46 GB |

500 GB = 465.66 GiB。优先目标为 350 GiB。预计余量按候选文件的 inode 与占块计算，保留目录和日志的开销计入剩余。对于环境共享的 conda 包，独立统计结果会偏保守。

按现有盘点，两级执行后同时满足 500 GB 十进制和 500 GiB 二进制双上限。按较大的占用口径，距 500 GB 还有 137.40 GiB / 147.54 GB。

两级执行后的较大口径为 328.26 GiB / 352.46 GB，低于 350 GiB。

## 项目根目录与最大占用

| 路径 | 逻辑容量 | 实际占块 |
|---|---:|---:|
| `GPFS/fugu-ultra-repro` | 1,303.67 GiB / 1,399.80 GB | 1,309.45 GiB / 1,406.02 GB |
| `SOLUTION/miniconda3/envs/conductor-accel-train` | 10.92 GiB / 11.73 GB | 14.55 GiB / 15.62 GB |
| `GPFS/conductor-scale-20261122-v1` | 1,666.95 GiB / 1,789.87 GB | 1,667.38 GiB / 1,790.33 GB |
| `GPFS/fugu-router-single` | 30.85 GiB / 33.12 GB | 31.35 GiB / 33.66 GB |
| `SOLUTION/miniconda3/envs/fugu-repro` | 7.10 GiB / 7.63 GB | 8.89 GiB / 9.55 GB |
| `SOLUTION/miniconda3/envs/fugu-ultra-train` | 6.37 GiB / 6.84 GB | 8.88 GiB / 9.53 GB |
| `SOLUTION/miniconda3/envs/fugu-ultra` | 1.69 GiB / 1.82 GB | 3.95 GiB / 4.24 GB |
| `GPFS/models/Devstral-Small-2-24B-Instruct-2512` | 48.08 GiB / 51.62 GB | 48.08 GiB / 51.62 GB |
| `SOLUTION/envs/deorch-author-20261021` | 0.04 GiB / 0.05 GB | 0.20 GiB / 0.21 GB |
| `SOLUTION/envs/deorch-author-wheels-20261021` | 0.01 GiB / 0.01 GB | 0.01 GiB / 0.01 GB |
| `GPFS/services/h-inference-20261011` | 0.17 GiB / 0.19 GB | 0.32 GiB / 0.34 GB |
| `GPFS/services/h-inference-20261013` | 0.26 GiB / 0.28 GB | 0.46 GiB / 0.50 GB |
| `GPFS/services/h-inference-20261023` | 0.20 GiB / 0.21 GB | 0.37 GiB / 0.40 GB |

### 主目录内最大项

| 路径 | 逻辑容量 | 实际占块 |
|---|---:|---:|
| `operations/exp1-pure-grpo-base` | 339.11 GiB / 364.12 GB | 339.85 GiB / 364.91 GB |
| `operations/p05-lineb-v2-00CD1k41` | 133.52 GiB / 143.36 GB | 133.73 GiB / 143.59 GB |
| `operations/p05-review-VLsxQgC9` | 116.81 GiB / 125.42 GB | 116.94 GiB / 125.56 GB |
| `runs/conductor-logiqa-pure-grpo-s50-v1` | 99.43 GiB / 106.77 GB | 99.44 GiB / 106.77 GB |
| `runs/conductor-logiqa-diversity020-s50-20261125` | 99.40 GiB / 106.73 GB | 99.40 GiB / 106.74 GB |
| `runs/conductor-diversity-strong-s50-20261125` | 99.40 GiB / 106.73 GB | 99.40 GiB / 106.73 GB |
| `runs/conductor-diversity-base-s50-20261125` | 99.37 GiB / 106.70 GB | 99.38 GiB / 106.71 GB |
| `runs/conductor-diversity-base-s50-20261125-smoke` | 99.32 GiB / 106.65 GB | 99.32 GiB / 106.65 GB |
| `runs/graft-logiqa-glm-low-v1` | 56.86 GiB / 61.05 GB | 57.95 GiB / 62.22 GB |
| `runs/h-conductor-qwen25-full-s200-g8-gemma-bf16ckpt-20261013` | 28.81 GiB / 30.93 GB | 28.81 GiB / 30.94 GB |
| `runs/h-conductor-qwen25-full-s200-g8-bf16ckpt-20261011-r1` | 28.76 GiB / 30.89 GB | 28.77 GiB / 30.89 GB |
| `runs/h-conductor-glm-expand-u50-mmlu-rlpr-s100-g16-20261019` | 28.50 GiB / 30.60 GB | 28.51 GiB / 30.62 GB |
| `runs/h-conductor-pool-add-coder-math45-smoke4-20261019` | 28.40 GiB / 30.49 GB | 28.40 GiB / 30.50 GB |
| `runs/h-conductor-glm-expansion-smoke2-g16-20261019` | 28.40 GiB / 30.49 GB | 28.40 GiB / 30.49 GB |
| `runs/h-conductor-pool-gemma-qwen3-add-coder-u100-math45-s200-g8-20261019` | 14.30 GiB / 15.35 GB | 14.30 GiB / 15.36 GB |

## KEEP

| 路径 | 逻辑容量 | 实际占块 |
|---|---:|---:|
| `GPFS/conductor-scale-20261122-v1/balance-C/exports/best/step-000224` | 17.55 GiB / 18.84 GB | 17.55 GiB / 18.84 GB |
| `GPFS/conductor-scale-20261122-v1/balance-D-formal/exports/best/step-000224` | 17.55 GiB / 18.84 GB | 17.55 GiB / 18.84 GB |
| `GPFS/conductor-scale-20261122-v1/balance-E/exports/best/step-000128` | 17.55 GiB / 18.84 GB | 17.55 GiB / 18.84 GB |
| `GPFS/conductor-scale-20261122-v1/exports/A/best/step-000032` | 17.55 GiB / 18.84 GB | 17.55 GiB / 18.84 GB |
| `GPFS/conductor-scale-20261122-v1/exports/B/best/step-000064` | 17.55 GiB / 18.84 GB | 17.55 GiB / 18.84 GB |
| `GPFS/conductor-scale-20261122-v1/sft/final` | 17.55 GiB / 18.84 GB | 17.55 GiB / 18.84 GB |
| `GPFS/fugu-ultra-repro/operations/deepseek-flash-probe-HyMI7mZ0` | 0.00 GiB / 0.00 GB | 0.00 GiB / 0.00 GB |
| `GPFS/fugu-ultra-repro/operations/deorch-commercial-review-zrv57Dt6` | 0.10 GiB / 0.11 GB | 0.10 GiB / 0.11 GB |
| `GPFS/fugu-ultra-repro/operations/exp1-pure-grpo-base/smoke-four-domains` | 0.13 GiB / 0.14 GB | 0.47 GiB / 0.50 GB |
| `GPFS/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP` | 0.06 GiB / 0.07 GB | 0.06 GiB / 0.07 GB |
| `GPFS/fugu-ultra-repro/operations/graft-v21-hybrid-revised-pyyaG6QM` | 0.00 GiB / 0.00 GB | 0.00 GiB / 0.00 GB |
| `GPFS/fugu-ultra-repro/operations/graft-v3-review-hZRRodlk` | 0.05 GiB / 0.06 GB | 0.05 GiB / 0.06 GB |
| `GPFS/fugu-ultra-repro/operations/graft-v3-review-hZRRodlk/eval` | 0.05 GiB / 0.05 GB | 0.05 GiB / 0.05 GB |
| `GPFS/fugu-ultra-repro/operations/graft-v3-review-hZRRodlk/peer-cache` | 0.00 GiB / 0.00 GB | 0.00 GiB / 0.00 GB |
| `GPFS/fugu-ultra-repro/operations/icml2027-cpu-method-v2` | 0.00 GiB / 0.00 GB | 0.01 GiB / 0.01 GB |
| `GPFS/fugu-ultra-repro/operations/icml2027-rebuttal-upgrade` | 0.02 GiB / 0.02 GB | 0.03 GiB / 0.04 GB |
| `GPFS/fugu-ultra-repro/operations/icml2027-rebuttal-upgrade/code` | 0.00 GiB / 0.00 GB | 0.00 GiB / 0.00 GB |
| `GPFS/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41/exp1_7b` | 0.00 GiB / 0.00 GB | 0.00 GiB / 0.00 GB |
| `GPFS/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41/lineb-v2-2SukcU7w/update/policy-step-60` | 16.70 GiB / 17.93 GB | 16.70 GiB / 17.93 GB |
| `GPFS/fugu-ultra-repro/operations/p1-iid-diagnostic-eUqxs1B6` | 0.01 GiB / 0.01 GB | 0.01 GiB / 0.01 GB |
| `GPFS/fugu-ultra-repro/operations/p1-multi-graft-oof-dmmBc1m8` | 0.03 GiB / 0.03 GB | 0.03 GiB / 0.03 GB |
| `GPFS/fugu-ultra-repro/operations/prospective-1360-paper` | 0.29 GiB / 0.32 GB | 0.71 GiB / 0.76 GB |
| `GPFS/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh` | 0.18 GiB / 0.19 GB | 1.13 GiB / 1.21 GB |
| `GPFS/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/lib` | 0.00 GiB / 0.00 GB | 0.01 GiB / 0.01 GB |
| `GPFS/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/step2` | 0.00 GiB / 0.00 GB | 0.00 GiB / 0.00 GB |
| `GPFS/fugu-ultra-repro/runs/h-conductor-qwen25-full-s200-g8-gemma-bf16ckpt-20261013/inference-checkpoints/step-000200` | 14.20 GiB / 15.24 GB | 14.20 GiB / 15.24 GB |
| `GPFS/models/Devstral-Small-2-24B-Instruct-2512` | 48.08 GiB / 51.62 GB | 48.08 GiB / 51.62 GB |
| `SOLUTION/miniconda3/envs/conductor-accel-train` | 10.92 GiB / 11.73 GB | 14.55 GiB / 15.62 GB |

主树保留的 ≤100 MiB 文件合计 112,721 个，逻辑 4.02 GiB / 4.31 GB，占块 9.80 GiB / 10.52 GB。这个总值也包含留存的其他小文件，原始数据、代码、锁、缓存、评测及日志均列入保护范围。

## DELETE Tier 1

候选清单以 JSON 中的文件路径为准。包含 optimizer.pt、确认命中的 smoke 权重、早期审稿大权重和已被 Track 3 正式步取代的 180 步权重。保留 smoke 的脚本、结果和日志。完整训练状态需保留 Adam 状态才能原样续训。Track 2 LoRA SFT 和从 60 步权重 fresh warm-start RL 重新初始化优化器，只依赖 policy-step-60 推理权重。

共 27 个优化器状态，逻辑 1,701.63 GiB / 1,827.11 GB，占块 1,701.63 GiB / 1,827.11 GB。
- `GPFS/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41/lineb-v2-2SukcU7w/update/optimizer.pt`，逻辑 100.07 GiB / 107.45 GB，占块 100.07 GiB / 107.45 GB。

## DELETE Tier 2

| 历史实验或资产组 | Tier 2 释放逻辑 | Tier 2 释放占块 | 用途与归档 |
|---|---:|---:|---|
| `GPFS/conductor-scale-20261122-v1/A` | 35.05 GiB / 37.64 GB | 35.05 GiB / 37.64 GB | 两卡扩训与配比实验。根目录 report.md 和 frozen-selection.json 已存在，保留 B/64 导出、SFT 初始权重和所有指标。A/32、C/224、D/224 和 E/128 入选权重同时保留。C、D、E 各自 comparison.json、test summary 和 selection.json 已核实存在。 |
| `GPFS/conductor-scale-20261122-v1/B` | 35.05 GiB / 37.64 GB | 35.05 GiB / 37.64 GB | 两卡扩训与配比实验。根目录 report.md 和 frozen-selection.json 已存在，保留 B/64 导出、SFT 初始权重和所有指标。A/32、C/224、D/224 和 E/128 入选权重同时保留。C、D、E 各自 comparison.json、test summary 和 selection.json 已核实存在。 |
| `GPFS/conductor-scale-20261122-v1/balance-C` | 175.27 GiB / 188.20 GB | 175.27 GiB / 188.20 GB | 两卡扩训与配比实验。根目录 report.md 和 frozen-selection.json 已存在，保留 B/64 导出、SFT 初始权重和所有指标。A/32、C/224、D/224 和 E/128 入选权重同时保留。C、D、E 各自 comparison.json、test summary 和 selection.json 已核实存在。 |
| `GPFS/conductor-scale-20261122-v1/balance-D-formal` | 122.69 GiB / 131.74 GB | 122.69 GiB / 131.74 GB | 两卡扩训与配比实验。根目录 report.md 和 frozen-selection.json 已存在，保留 B/64 导出、SFT 初始权重和所有指标。A/32、C/224、D/224 和 E/128 入选权重同时保留。C、D、E 各自 comparison.json、test summary 和 selection.json 已核实存在。 |
| `GPFS/conductor-scale-20261122-v1/balance-E` | 105.16 GiB / 112.92 GB | 105.16 GiB / 112.92 GB | 两卡扩训与配比实验。根目录 report.md 和 frozen-selection.json 已存在，保留 B/64 导出、SFT 初始权重和所有指标。A/32、C/224、D/224 和 E/128 入选权重同时保留。C、D、E 各自 comparison.json、test summary 和 selection.json 已核实存在。 |
| `GPFS/conductor-scale-20261122-v1/exports` | 70.11 GiB / 75.28 GB | 70.11 GiB / 75.28 GB | 两卡扩训与配比实验。根目录 report.md 和 frozen-selection.json 已存在，保留 B/64 导出、SFT 初始权重和所有指标。A/32、C/224、D/224 和 E/128 入选权重同时保留。C、D、E 各自 comparison.json、test summary 和 selection.json 已核实存在。 |
| `GPFS/fugu-ultra-repro/operations/exp1-pure-grpo-base` | 120.96 GiB / 129.88 GB | 120.96 GiB / 129.88 GB | 9B 纯 GRPO 对照，11-29 独立评测报告已记录结论。Phase 2-CPU 使用的 smoke-four-domains 代码保留。 |
| `GPFS/fugu-ultra-repro/runs/conductor-diversity-base-s50-20261125` | 42.56 GiB / 45.69 GB | 42.56 GiB / 45.69 GB | 多样性系数梯度及 LogiQA 换题库实验。11-26-Conductor 实验报告有结论和评测记录。 |
| `GPFS/fugu-ultra-repro/runs/conductor-diversity-strong-s50-20261125` | 42.56 GiB / 45.69 GB | 42.56 GiB / 45.69 GB | 多样性系数梯度及 LogiQA 换题库实验。11-26-Conductor 实验报告有结论和评测记录。 |
| `GPFS/fugu-ultra-repro/runs/conductor-logiqa-diversity020-s50-20261125` | 42.56 GiB / 45.69 GB | 42.56 GiB / 45.69 GB | 多样性系数梯度及 LogiQA 换题库实验。11-26-Conductor 实验报告有结论和评测记录。 |
| `GPFS/fugu-ultra-repro/runs/conductor-logiqa-pure-grpo-s50-v1` | 42.56 GiB / 45.69 GB | 42.56 GiB / 45.69 GB | 多样性系数梯度及 LogiQA 换题库实验。11-26-Conductor 实验报告有结论和评测记录。 |
| `GPFS/fugu-ultra-repro/runs/graft-logiqa-glm-low-v1` | 56.74 GiB / 60.93 GB | 56.74 GiB / 60.93 GB | LogiQA 换池 Graft 与持续 GRPO 对照。11-27 主实验报告归档结果与结论。 |
| `GPFS/fugu-ultra-repro/runs/h-conductor-glm-expand-u50-mmlu-rlpr-s100-g16-20261019` | 28.37 GiB / 30.46 GB | 28.37 GiB / 30.46 GB | 历史基线。11-26-Conductor 实验报告列出提交、运行和评测记录。 |

仅拟删除清单中明确列出的历史权重文件。目录、日志、指标 JSON/MD、原始样本、训练参数、RNG 状态、可复现代码和历史路由张量缓存保留。未核实结论归档或现有权重消费者的组须由协调者逐项审核。

## 链接与进程

主树和两套兄弟实验树记录 100 个符号链接及 0 组多链接 inode。发现 18 个已断链。候选名单排除了与保留路径共享 inode、硬链接数量与盘点范围不符或被保留符号链接指向的文件，共 0 项。

CPU 容器内可见 95 个进程。检查参数、工作目录、fd 和 maps，观察到 0 条匹配，权限拒绝 0 个进程。此快照覆盖当前 SSH 容器，GPU 作业容器和其他 GPFS 客户端仍须在 Stage 2 签核时确认。

## 挂载与项目边界

```
Filesystem      Size  Used Avail Use% Mounted on
kataShared       42T   41T  1.9T  96% /mnt/shared-storage-gpfs2/solution-gpfs02/tangjia
kataShared      500G  282G  219G  57% /mnt/shared-storage-user/tangjia
kataShared       27T   26T  1.2T  96% /mnt/shared-storage-user/solution/tangjia
kataShared       27T   26T  1.2T  96% /mnt/shared-storage-user/solution/tangjia
```

公共 Hugging Face hub、bagel、train_yinlian_debug.py、moerouter、cpt、bilevel 和无法单独归属本项目的 HF/pip/vLLM 通用缓存均为 OUT-OF-SCOPE。JSON 记录所见一级目录和边界证据，未对这些资产计算释放量。三套独立 h-inference 服务保留其日志和缓存，历史 Fugu 路由张量缓存也保留。三套旧 Fugu 环境与服务目录按根目录保留，其子项继承 KEEP。

## Stage 2 审核门禁

协调者签核具体候选文件后，需复查跨容器或节点的作业占用，现场比对候选 inode、链接数和体积，再按文件清单逐层处理并复测双口径容量。清理后应逐项复核 KEEP 路径及冻结输入，随后按授权运行零 GPU 的复现验证。

## 本地归档依据

- 11-26 Conductor 多样性与训练题库实验报告记录 diversity / LogiQA 历史评测。
- 11-27 Graft 与持续 GRPO 在连续换池中的适配效率报告记录 Graft LogiQA 对照及独立 Devstral worker 来源。
- 11-29 9B 最终模型独立评测记录纯 GRPO 与多样性 GRPO 对照。
- 12-03 Track 2/3 待审运行口径指定两个推理检查点，12-10 run_cpu.sh 决定离线代码、输入和缓存保护项。
