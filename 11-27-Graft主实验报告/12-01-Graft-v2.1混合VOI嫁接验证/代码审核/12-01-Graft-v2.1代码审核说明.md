# Graft v2.1 混合 VOI 嫁接代码审核

本次交付覆盖实现、CPU 单测、训练与验证输入签名核验和策略锁定。当前没有执行 385 题盲测。节点运行只读取 v2 缓存，使用本地 MiniLM 在 CPU 上编码。训练和验证均为零本地 vLLM 请求、零付费 API 请求。Python 进程禁止创建 IPv4 和 IPv6 套接字，并拒绝套接字连线和域名解析。[CPU 单测](evidence/cpu-tests.log) · [审核凭证](evidence/review-receipt.json)

## 数据和模型

- 将已有训练及验证区的原始回复、遥测和 v2 策略锁按 SHA-256 逐项核对，验证 400 / 200 题的题号和归一化题干无交集。两个原始训练计划无效，因此概率和救回、损伤模型使用 398 条有效记录。MiniLM 的 8 维 PCA 只在 400 道训练题文本上拟合一次，供验证及正式评估投影。五折监督验证复用这份训练集 PCA。
- 执行前只看题目、PCA、计划步数、末步 worker 和编排器的末步角色概率。执行前、纯执行和带校验的执行检测器各自拟合，普通和带校验的两个融合器各使用两个 logit。融合器与救回、损伤模型共用外层五折，外层训练特征由内层再做折外预测，避免外层留出标签间接影响二级模型。救回和损伤模型根据训练集折外 Brier 选择 5 维紧凑特征或 16 维完整特征及 L2。任一分类不足五例时回退到平滑先验。
- 复现组沿用 v2.0 的 worker 分桶、概率模型和旧阈值网格。原来八个工作点的验证曲线及锁定点已逐项复现。新增七点复用同一模型，在验证集上选阈。v2.1a 保留同一个 v2.0 执行期正确率模型，将救回和损伤替换为条件模型，再用 v2.1 网格选阈。v2.1b 与 v2.1c 才引入执行前三动作。
- 已在验证集锁定全部 15 个工作点。旧八点正式评测时校验 Domain-Bandit 路由与历史冻结记录一致。新增点的 Domain-Bandit 使用训练结果打破验证效用并列。该对照和事后分域统计会使用真实标签域，级联的拟合与决策只使用上述特征。

## 本次复审修订

安全边际 θ 只针对每次 API 使用扣一次。BYPASS 的期望保守效用扣 θ。CASCADE 仅在场景触发升级时扣 θ，再按场景概率汇总。预执行选取保守效用最高且严格高于 KEEP 的动作。验证和盲测使用原始准确率、成本和效用计分，θ 只用于决策。

条件模拟按 Base 正误保存执行期 logit 相对预执行 logit 的折外偏移。对每道题，把对应偏移加到当前题预执行 logit，以此推导各场景的升级及校验。校验比例随当前题的预执行概率改变。缓存复原时，BYPASS 的计算成本必须与真实 Last-API 路由成本逐题一致。

复审凭证记录七个模型的训练折外 AUROC、Brier、交叉拟合常数基线，并列出三个指定工作点的门限、验证效用增益、预计对数财富和三动作题数。旧策略锁保留在第一次运行目录，修订使用下述独立节点目录。[修订凭证](evidence/review-receipt.json)

## 三动作及计费

| 执行前动作 | 实际结果来源 | 每题成本 |
|---|---|---|
| KEEP | Base 末步 | 原计划本地调用次数 L |
| BYPASS | 相同前序依赖的 Last-API 末步 | L−1+κ |
| CASCADE | 默认 Base，检测超过门限时使用 Last-API | L + 升级时 κ + 实际校验时 1 |

只有 v2.1c 的 CASCADE 路径能使用选择性校验。其触发条件为执行期 Tier 1+2 本地正确率估计落在 [0.20, 0.80] 且这项校验可用。截止概率按截断后的边际成本计算，因此在成本到达效用上限时仍与直接增益公式等价。每档的实际答案来自对应缓存分支。验证锁定使用同题效用变化及 BettingLowerCS 财富外推。诊断扫描将在正式 JSON 中单列，与从验证集冻结的成绩区分。

## 节点入口

节点路径为
`/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v21-hybrid-revised-pyyaG6QM`。

```bash
cd '/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v21-hybrid-revised-pyyaG6QM'
export PYTHONPATH=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/lib HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python -m unittest -v test_hybrid
/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python run_v21.py fit --source '/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP' --run '<独立输出目录>'
```

正式评估入口是同一脚本的 `blind` 命令，读取已经锁定的策略、固定盲测面板及遥测。届时核对 v2.0 主点是否复现 200/385 和 4.416，并输出全部工作点、四域动作选择与救回损伤校准、配对统计及诊断包络。[实现](source/hybrid.py) · [运行入口](source/run_v21.py) · [单测](source/test_hybrid.py)
