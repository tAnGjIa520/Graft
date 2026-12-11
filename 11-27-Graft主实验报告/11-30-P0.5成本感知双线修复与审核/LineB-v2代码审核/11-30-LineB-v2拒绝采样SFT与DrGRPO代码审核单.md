# 11-30 Line B-v2 拒绝采样 SFT 与 Dr.GRPO 代码审核单

**提交复审。** 两个训练入口已在 CPU 小模型上贯通。正式 GPU 训练、正式 worker 调用和付费 API 调用均为 0。v2 的独立测试正确率、多步救回题数、最终 SFT 语料大小均待正式运行。

## 决策背景

上一版 Qwen3.5-9B 在冻结 385 题上答对 137 题，低于 Devstral 直答的 157 题。有效轨迹中 328/369 只用 Devstral。v2 同时引入正确轨迹热启动、去掉组内标准差除法、调整学习率和步数惩罚。单次对照可以检验组合配方，无法从 v1 的路由集中现象单独确定成因。[v1 实验报告](../LineB-60步快验结果/11-30-LineB-60步训练与独立评测.md)

## 数据与选择

| 用途 | 数据 | 隔离与用途 |
|---|---|---|
| SFT 候选池 | 训练序列下标 960 起，每域按原序取前 150 题，共 600 题 | 校验训练与测试文件 SHA-256，检测重复 ID，并分别检查与 RL、留出集的 ID 及空白归一化题干交集 |
| Dr.GRPO | 同一训练文件前 960 题，60 × 16 题，每题采样 8 条 | 策略和冻结 KL 参考均初始化自本次 SFT checkpoint |
| 双阶段评测 | TACO 96、MuSiQue 97、DAPO 96、LogiQA 96，共 385 题 | 冻结题目、判分和种子，沿用 balanced-v2 提示；两个 checkpoint 共用同一面板 |

两份历史训练日志各有 30,720 条，分别覆盖全部 600 道候选题。仅纳入 `valid` 且 `correct`、解析成功、记录的调用序列与计划相同的 2–5 步工作流。按题合并后有 **447/600** 题具备正确多步方案。441 题的最短方案是 3 步，1 题是 4 步，5 题是 5 步。按域为 TACO 64、MuSiQue 115、DAPO 131、LogiQA 137。[只读历史盘点](evidence/history-inventory.json)

正式采集为 600 题各执行三路本地直答，共 1,800 个单步方案，复用冻结直答指令、生产判分和 TACO 6,144 输出预算。单题单模型结果原子写入，重跑同一个 `build-data --output` 可复用已校验结果。三个单 worker 全错时取最短正确历史方案。单模型独胜取该模型，多模型答对取候选池内本域直答正确率最高的胜者，同率按题号和模型 ID 的稳定哈希打破平局。多步样本占比低于 20% 时，从独胜或 DAPO/MuSiQue 且有 2–3 步正确解的题中替换目标，向 30% 补齐。每题保留一个目标，可补齐的数量取决于真实判分。语料、分域和来源统计分别写入 `sft-dataset.jsonl` 和 `sft-summary.json`。

## 配方与判读

1. SFT 从原始 9B 权重全参训练，仅监督工作流回复和 EOS。2 个 epoch，microbatch 1、累积 8，按有效回复 token 数汇总损失。峰值学习率 5e-6，10% warmup 后 cosine 衰减。GPU 路径使用 BF16、gradient checkpointing 和 StreamingMasterAdamW。实际 tokenizer 检查 600 题直答与可选历史目标，最长 6,009 token。预计两轮合计 131 万至 187 万输入及目标 token。[上下文核验](evidence/sft-context-audit.json)
2. SFT 后先评测 `sft-warmstart`，随后从同一个 checkpoint 做 60 步 RL。答错或无效奖励为 0，正确方案按每个额外步骤扣 0.015，最低 0.1。优势为本题奖励减本组均值，KL β=0.02，峰值学习率 1.5e-6。不启用多样性奖励。保留 v1 的参考前向搬运和显存分配器设置。此处 Dr.GRPO 指本次指定的去标准差变体，沿用原策略损失的长度归一化。
3. 评测 `sft-drgrpo-s60`。优先比较其与 SFT 的逐题差值、与最强单模型的差距，以及各域调用成本、一步率和最常见序列占比。最终 `heldout-final/comparison.json` 同表展示两个 v2 模型、v1 s60、两组 s240、初始策略和三个单 worker 共九组，附配对统计和逐域路由指标。

## CPU 核验

| 检查 | 结果 |
|---|---|
| 优势与梯度 | 全对组 [1, 1, 0.97, 0.97] 去均值后为 ±0.015，混合组两条正确轨迹优势均为正。旧默认公式保留。生产梯度回放与实时优势最大绝对误差为 0。 |
| 数据与恢复 | 实际数据 ID 交集为 0；注入重复 ID 或题干会失败。覆盖多步救援、独胜、按域选优、多步补齐、断点续跑与过期缓存拒绝。 |
| Tiny GPT-2 | CPU 实跑 SFT 8 次更新，首末 loss 为 3.208 和 1.816，checkpoint 可重载。随后从该 checkpoint 走正式训练主循环，以 CPU FP32 和本地模拟 rollout 完成一次带 KL 的 Dr.GRPO 更新，策略和 master 权重均变化，裁剪前梯度范数 0.744。 |
| 独立评测 | 两个 arm 各对齐 385 个 prompt 与逐题种子。最终 arm 的干跑标记 SFT 实际结果待生成。另以已有逐题结果作测试夹具，验证最终 9 组 × 6 个汇总范围，SFT 同题配对和路由数据落盘。 |
| 回归 | Line B 共 22 项，21 通过、1 项 GPU 专属优化器恢复测试按 CPU 门禁跳过；Line A 22 项、Graft 兼容性 15 项均通过。总计 58 通过、1 跳过。补丁在归档 v1 源码上通过 git apply --check 和逐文件重建核对；启动脚本通过 bash -n。 |

[Line B 单测](evidence/line-b-regression.log) · [Line A 回归](evidence/line-a-regression.log) · [Graft 兼容性](evidence/compat-regression.log) · [双阶段干跑](evidence/dry-evals.log) · [补丁核验](evidence/patch-check.log)

## 正式墙钟估算

按 GPU 0 独占、三个本地 worker 健康估算 **约 2.3–5.3 小时**，尚无 v2 正式计时。1,800 个直答方案按历史单模型面板耗时预留 10–30 分钟。SFT 按 0.5–2 千训练 token/s 的假设、112–150 次优化器更新和存盘预留 15–75 分钟。60 步 RL 以 v1 实测 100.4 分钟为参照，若增加多步调用，预算 100–180 分钟。两次评测及服务切换共预留 12–35 分钟。实际主要取决于 SFT 吞吐和 RL 采样出的工作流长度。

节点目录为 `/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41`。复审通过后的一键入口如下，GPU 0 空闲检查、worker 健康检查和数据校验均由脚本执行。

```bash
bash /mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p05-lineb-v2-00CD1k41/exp1_7b/run_p05_lineb_v2.sh
```

[完整增量补丁](LineB-v2实现.diff) · [SHA-256 清单](文件与SHA256.json) · [五阶段启动脚本](source/exp1_7b/run_p05_lineb_v2.sh)
