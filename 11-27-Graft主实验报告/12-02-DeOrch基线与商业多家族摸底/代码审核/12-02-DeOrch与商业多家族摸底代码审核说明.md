# DeOrch 基线与商业多家族摸底代码审核

本轮提交代码和断网 CPU 校验。外部生成请求为 **0**，未打开历史 985 题、封存前瞻面板或盲测样本，未加载模型。功能测试使用合成题、模拟响应和临时账本。

## DeOrch 基线

| 审核项 | 实现 |
|---|---|
| 样本和特征 | 复用 Graft v3 的 11、22、33、44、55 五次分层切分。每次 400 题作探针，200 题作验证，385 题作测试。共用同一冻结 MiniLM 向量，DeOrch 分支做 L2 归一化。域标签只参与切分和结果汇总。 |
| 密度校正 | 核密度除以训练探针密度中位数，密度权重与相似度核相乘后归一化。默认 h_rel=0.05、h_den=0.02、ν=1、ε=0.01。质量和成本敏感的调参版本均在验证集从 0.02、0.05、0.10、0.20 选择带宽。同效用时优先原论文默认值。 |
| 动作和成本 | Base 全量局部路径成本为 L，末步直接替换为 GLM 的成本为 L−1+κ，DeOrch 的核验次数为 0。两个动作评分相等时保留 Base。无效计划强制保留 Base，用已观察的 Base 标签构造训练探针的两个潜在执行结果，逐切分报告强制保留数量。 |
| 在线更新 | 使用两动作共享的高斯后验，单位精度先验和 0.01 观测噪声方差。联合采样两动作的后验校正，选择后只读取所选动作的奖励，并用奖励减 matcher 预测值作残差。每种子支持 1 次或 5 次抽样，也支持后验均值。 |
| 两种在线口径 | 逐题更新版从先验开始，按冻结测试题序逐题适配。验证适配版先在 200 题验证流更新后验，再冻结后验处理 385 道测试题，对应论文附录 B.2 的独立适配流设计。逐题更新版的配对结果以该自适应路径为条件，单列呈现。 |
| 同题对齐 | 固定每切分有序题 ID 的 SHA-256、费用网格和 peer 缓存。沿用已保存的 Graft v3 验证阈值和窗口，在同一训练切分复建 Graft v3 后，逐价格和逐分组核对历史指标，并核对三个 Graft v3 策略对三个固定控制的历史配对 CS。匹配成功才输出 DeOrch 的配对。 |
| 输出 | 每种子输出总样本、四域及 Single-GLM-matched 分母的准确率、成本、效用、Pareto、AUACC 和配对 BettingLowerCS。报告 Base、Last-GLM-low、Single-GLM-low、Graft v3 Cascade、Hybrid、Selective-Verify。TS 的五次均值先在种子内计算，配对 CS 保留逐抽样结果。 |

复现范围是论文 §3.3 的匹配器和附录 A.1 的后验更新。本实验采用 MiniLM、固定上游和两个末步动作。原论文的完整任务分配及推理操作搜索超出此复现范围。历史 Graft v3 归档没有逐题动作文件，审核代码在授权后重放并检查既有汇总与配对统计。[DeOrch 原论文](https://arxiv.org/html/2610.07556v2)

## 商业模型摸底

| 阶段 | 审核口径 |
|---|---|
| 协议冒烟 | 固定测试 6 个候选，每个模型 1 个算术请求，max_tokens=32，temperature=0.2，reasoning_effort=low。先在 SQLite 原子占位，再发送 HTTP。保留已占位但结果未知的请求，重启继续剩余候选。结果记录 HTTP 状态、网关返回的模型名、延迟和低思考字段接受情况。 |
| 字段兼容 | 返回 200 且响应结构有效时记录网关接受 low。明确的 400 字段不兼容建议下一阶段选 none，保留原冒烟预算。选 none 时请求仅携带 model、messages、temperature 和 max_tokens。 |
| 同题 Pilot | 沿用历史 DeepSeek 摸底的 graft_train seed=19，四域各 20 题。先验证原始 80 道请求键序列的签名，再单独为各模型和协议产生请求哈希。保持历史末步 messages，TACO 最多 6144 token，其余域最多 4096 token。 |
| 预算和恢复 | 每候选至多 80 道题、96 次 HTTP 尝试，并发 4。每候选固定一个 reasoning mode 和一个 SQLite 账本。进程中断后继续同一独立目录。沿用受审的瞬态状态重试、响应先落盘再判分和脱敏逻辑。既有 DeepSeek 和 Step 2 账本保持只读输入隔离。 |
| 结果和分母 | 校验历史 DeepSeek 汇总签名，逐行对齐 Base、GLM、DeepSeek 和新模型。原 DeepSeek 80 题中 77 题有判分，缺失保留为空。每域和总体同时报告各臂可用分母、全池共同分母、延迟与完成 token 的观测分母，以及商业专家并集、独有答对和任意两臂的四格矩阵。 |

固定冒烟候选为 kimi-for-coding-highspeed、k3.1-pro-highspeed、glm-5.4、deepseek-v4-pro、glm-4.5-air、glm-5.3-flashx-legal。对前瞻面板的选池和测试本轮继续封存。

## 核验与复审入口

断网 CPU 环境中 28 项测试通过，包含 17 项新增测试及 11 项既有缓存和统计回归。日志记录了禁用 loopback、Python socket guard 和空 CUDA 设备。新增端到端合成测试使用与历史评测相同的计费、统计和 CS 入口，覆盖历史配对不一致时中止。[CPU 单测日志](<unit-tests.log>) · [SHA-256 清单](<SHA256.json>)

远端审核副本位于 `/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/deorch-commercial-review-zrv57Dt6`。以下命令供批准对应阶段后使用，所有商业调用共用一次批准的独立输出根目录。先根据冒烟记录锁定协议和模型，再批准 Pilot。

```bash
ops=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations
cd /mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/deorch-commercial-review-zrv57Dt6
runner=/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python
graft="$ops/graft-v3-review-hZRRodlk"
deepseek="$ops/deepseek-flash-probe-HyMI7mZ0"
gateway=/mnt/shared-storage-user/solution/tangjia/gpfs2/fugu-ultra-repro/operations/diversity-bench-20261125/code/configs/experiment-additional-worker.json
export PYTHONPATH="$ops/graft-v3-review-hZRRodlk":"$ops/deepseek-flash-probe-HyMI7mZ0":"$ops/p1-multi-graft-oof-dmmBc1m8":"$ops/p1-iid-diagnostic-eUqxs1B6":"$ops/graft-v21-hybrid-revised-pyyaG6QM":"$ops/graft-v2-cascade-zj4w2VlP":"$ops/lib"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

# 历史 CPU 回放，批准后运行
unshare --user --map-root-user --net "$runner" eval_deorch_baseline.py \
  --source "$ops/graft-v2-cascade-zj4w2VlP" --peer-cache "$graft/peer-cache/peer-verify.sqlite" \
  --graft-eval "$graft/eval" --ts-repeats 5 --out "$PWD/deorch-eval"

# 商业冒烟，单独批准后运行
"$runner" commercial_pool_probe.py --smoke-models --gateway "$gateway" --out "$PWD/commercial-run"

# 商业 Pilot，锁定 MODEL 与 MODE 并单独批准后运行
"$runner" commercial_pool_probe.py --pilot --model "$MODEL" --reasoning-mode "$MODE" \
  --gateway "$gateway" --out "$PWD/commercial-run" \
  --source "$ops/graft-v2-cascade-zj4w2VlP" \
  --formal "$ops/step2-graft-4dom-oe8F7Owh/formal-l8PjuQHI" \
  --score "$ops/exp1-pure-grpo-base/smoke-four-domains/score.py" \
  --deepseek-results "$deepseek/results/results.json"
```
