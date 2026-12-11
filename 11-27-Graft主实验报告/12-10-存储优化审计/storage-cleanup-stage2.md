# Conductor / Graft Stage 2 清理回执

批准清单 SHA-256 为 `a41c8c3d12924fa781efe683bee70759566f29dca9a29053feec416a526ca655`。H 集群 CPU 开发机执行窗口为 2026-12-10T10:07:50+00:00 至 2026-12-10T10:07:52+00:00。先执行 Tier 1，再执行 Tier 2。GPU 操作和商业 API 调用均为 0。

| 批次 | 删除 | 跳过 | 释放逻辑容量 | 释放文件占块 |
|---|---:|---:|---:|---:|
| Tier 1 | 57 | 0 | 1,845.98 GiB / 1,982.10 GB | 1,845.98 GiB / 1,982.11 GB |
| Tier 2 | 188 | 0 | 919.64 GiB / 987.45 GB | 919.65 GiB / 987.46 GB |
| 合计 | 245 | 0 | 2,765.61 GiB / 2,969.56 GB | 2,765.63 GiB / 2,969.57 GB |

现场核对逐文件检查普通文件类型、设备、inode、链接数、大小、修改时间及当前容器的打开句柄。清理完成后再次检查候选路径，仍存在的候选有 0 个。清单外删除数为 0。

## 13 个项目根目录复测

| 项目根目录 | 逻辑容量 | 实际占块 |
|---|---:|---:|
| `GPFS/fugu-ultra-repro` | 99.05 GiB / 106.36 GB | 104.84 GiB / 112.57 GB |
| `SOLUTION/miniconda3/envs/conductor-accel-train` | 10.92 GiB / 11.73 GB | 14.55 GiB / 15.62 GB |
| `GPFS/conductor-scale-20261122-v1` | 105.95 GiB / 113.76 GB | 106.37 GiB / 114.21 GB |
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
| **合计** | **310.69 GiB / 333.60 GB** | **328.26 GiB / 352.46 GB** |

500 GB 十进制上限通过，500 GiB 二进制上限通过，350 GiB 优先目标通过。容量由各根目录分别实测汇总，conda 环境间共享硬链接可能重复计入。

与 Stage 1 根目录之和相比，逻辑容量减少 2,765.61 GiB / 2,969.56 GB，实际占块减少 2,765.63 GiB / 2,969.57 GB。

## 挂载空间

| 挂载 | 清理前可用 | 验收时可用 | 字节变化 |
|---|---:|---:|---:|
| `/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia` | 1,908.36 GiB / 2,049.09 GB | 4,673.99 GiB / 5,018.66 GB | +2,969,567,232,000 |
| `/mnt/shared-storage-user/tangjia` | 218.24 GiB / 234.34 GB | 218.24 GiB / 234.34 GB | +0 |
| `/mnt/shared-storage-user/solution/tangjia` | 1,164.25 GiB / 1,250.10 GB | 1,164.25 GiB / 1,250.10 GB | +0 |

挂载统计和逐文件占块使用不同口径。以本表记录挂载当时可用空间，以各根目录的 `du` 复测判定项目容量。

```
Filesystem      Size  Used Avail Use% Mounted on
kataShared       42T   38T  4.6T  90% /mnt/shared-storage-gpfs2/solution-gpfs02/tangjia
kataShared      500G  282G  219G  57% /mnt/shared-storage-user/tangjia
kataShared       27T   26T  1.2T  96% /mnt/shared-storage-user/solution/tangjia
```

## 完整性与离线回归

| 保护权重或导出 | 实测文件数 | 与 Stage 1 一致 |
|---|---:|---|
| `GPFS/conductor-scale-20261122-v1/balance-C/exports/best/step-000224` | 6 | 通过 |
| `GPFS/conductor-scale-20261122-v1/balance-D-formal/exports/best/step-000224` | 6 | 通过 |
| `GPFS/conductor-scale-20261122-v1/balance-E/exports/best/step-000128` | 6 | 通过 |
| `GPFS/conductor-scale-20261122-v1/exports/A/best/step-000032` | 6 | 通过 |
| `GPFS/conductor-scale-20261122-v1/exports/B/best/step-000064` | 6 | 通过 |
| `GPFS/conductor-scale-20261122-v1/sft/final` | 2 | 通过 |
| `GPFS/models/Devstral-Small-2-24B-Instruct-2512` | 8 | 通过 |
| `GPFS/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41/lineb-v2-2SukcU7w/update/policy-step-60` | 6 | 通过 |
| `GPFS/fugu-ultra-repro/runs/h-conductor-qwen25-full-s200-g8-gemma-bf16ckpt-20261013/inference-checkpoints/step-000200` | 11 | 通过 |

九组检查对照 Stage 1 文件名、大小和 inode。9B/7B 的基线包含配置及 tokenizer，其他组从 Stage 1 原始文件清单补充。全部 28 个保护路径可读，13/13 个 `PYTHONPATH` 目录可读。
冻结策略锁 SHA-256 为 `689f160f855cfa1bda517ef2b5539e7ed4babbfd31792dfa6516f034c030bb48`。peer-verify SQLite 以 immutable 只读打开，`PRAGMA quick_check` 返回 `ok`。

在独立网络命名空间复跑 Phase 2-CPU 单测 13/13 和归档回归 12/12。两套退出码分别为 0 和 0。

验收结论为 **通过**。打开句柄检查覆盖当前 SSH 容器的 PID 命名空间。
