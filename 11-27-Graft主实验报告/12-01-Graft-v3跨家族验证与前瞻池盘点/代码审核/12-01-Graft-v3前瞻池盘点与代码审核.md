# Graft v3 跨家族验证与前瞻池盘点

前一轮完成网关目录查询、三个现有 worker 的合成微测试与候选池盘点。12-02 更新代码、三个本地模型的上下文元数据及断网 CPU 单测。本次修订的生成请求为 0，批量采集与历史 985 题评估等待复审。

## 前瞻数据池

从四个 1,400 题训练来源缓存及四个 124 题补充缓存按冻结顺序重建。排除完整 RL 训练 3,840 题与历史 985 题，再按 ID 和 NFKC、casefold、空白归一化后的题干去重。与历史 985、SFT 600、RL 前缀 960、完整 RL 3,840 四集合分别复核，ID 和题干交集均为 0。盘点只输出聚合统计与签名。[八份源文件绝对路径、SHA-256 和重叠审计](<prospective-pool-audit.json>)

| 题域 | 总数 | 原 train | 原 val/dev | 原 test | 难度及长度观察 |
| --- | ---: | ---: | ---: | ---: | --- |
| TACO | 468 | 440（94.02%） | 0 | 28（5.98%） | EASY 183，MEDIUM 66，MEDIUM_HARD 58，HARD 43，VERY_HARD 25，未知 93。题干中位 1,424.5 字符，历史 1,768.5。 |
| MuSiQue | 467 | 440（94.22%） | 27（5.78%） | 0 | 2/3/4 跳 373/85/9，历史 184/49/14。题干中位 9,981 字符，历史 10,208。 |
| DAPO | 344 | 344（100%） | 0 | 0 | 缺统一难度标签。题干中位/P90 为 455/680，历史 457/753。 |
| LogiQA | 468 | 440（94.02%） | 0 | 28（5.98%） | 缺统一难度标签。题干中位/P90 为 834.5/1,228，历史 798/1,177。 |
| 合计 | 1,747 | 1,664（95.25%） | 27（1.55%） | 56（3.21%） | 长度、难度标签和跳数是结构代理。 |

原 train 来源可支持四域各 100/50/190 的 400/200/760 面板，DAPO 仍余 4 题。若目标是同分布，三段可从同一域内母池按来源、TACO 难度、MuSiQue 跳数及统一长度桶共同分层，再冻结盲测和 S4 轮次。原 dev/test 的 83 题可留作独立来源对照。统计同分布和 S4 检验力仍取决于冻结设计、配对差方差与实际结果。

## 外部网关目录

`GET /v1/models` 返回 HTTP 200，当前可见 24 个 ID。旗舰候选包括 `glm-5.4`、`deepseek-v4-pro`、`k3.1-pro`，`glm-4.5-air` 可作为较小档的摸底候选。别名可能共享权重，目录只证实注册情况。[脱敏目录回执](<gateway-models.json>)

`deepinfer/deepseek-flash`、`deepinfer/glm-5.3`、`deepinfer/glm-5.3-flash`、`deepseek-flash`、`deepseek-v4-pro`、`glm-4.5`、`glm-4.5-air`、`glm-4.6`、`glm-4.7`、`glm-5`、`glm-5-turbo`、`glm-5.1`、`glm-5.2`、`glm-5.3`、`glm-5.3-flash`、`glm-5.3-flashx`、`glm-5.3-flashx-legal`、`glm-5.4`、`k3`、`k3-256k`、`k3.1-pro`、`k3.1-pro-highspeed`、`kimi-for-coding`、`kimi-for-coding-highspeed`。

## MuSiQue 损伤与审核拒答

四条 `Base=1, DeepSeek=0` 响应均正常 stop，均有一个 `<answer>` 标签。两条最终 span 选错，推理正文包含参考别名。另两条在标签内包含参考别名和额外内容，完整归一化后未精确匹配。推理中出现别名只能证实文本包含关系。三条 GLM `1301` 拒答中，DeepSeek 得 1/3，唯一答对的题 Base 本已答对。其余两条分别是错误 span 和附加内容。[脱敏逐例记录](<musique-audit.json>)

## 现有 worker 接口微测试

在指定节点对 18101、18102、18103 各执行一次本地合成请求，三者均返回 Yes 和一个 completion token。`top_logprobs` 中 Yes、No 均可见，返回的 token 字段为 `token, bytes, logprob, top_logprobs`。Qwen3 关闭 thinking。接口未返回单请求的独立 prefill 时间。实测端到端包含客户端往返、prefill 和单 token 解码。[接口审计](<worker-microtest.json>)

| 端口 | 模型 | 健康/生成 HTTP | prompt/输出 token | 端到端 ms | top-N | log Yes / log No / 差 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 18101 | Devstral-24B | 200/200 | 45/1 | 42.5 | 20 | -0.0010 / -7.0010 / 7.0000 |
| 18102 | Gemma-3-27B | 200/200 | 50/1 | 331.0 | 20 | 0.0000 / -29.2500 / 29.2500 |
| 18103 | Qwen3-32B | 200/200 | 53/1 | 332.5 | 20 | -0.0000 / -15.5000 / 15.5000 |

## Graft v3 代码审核

- [采集器](<collect_peer_verify.py>)以同一域无关提示验证原 Base 最后一步，覆盖 980 个有效计划，共 2,940 个逻辑查询。大小写及前导空格变体按 logsumexp 合并。某类 token 未见时用 top-20 的最小 logprob 平滑，覆盖状态入库。`answering_worker` 单列到索引，批量入口只使用三个环回端口。
- 采集器在发请求前读取各 worker 的 `max_model_len`，用各自的本地 tokenizer 估计完整提示长度并预留 128 token 安全余量和 1 个输出 token。超限时只确定性截去题干中段，保留题干头尾与完整待审回答，记录 `truncated`、原始请求键和最终键。若长度无法容纳完整回答，或服务返回上下文专用 400，该条以单独状态收录。离线测得最长题干 18,095 字符、最长回答 30,326 字符。三个 worker 上限均为 32,768，最长完整提示估计为 Devstral 7,583、Gemma 7,670、Qwen3 7,166 token，三者均为 0 截断和 0 无法容纳。[上下文上限回执](<worker-context-limits.json>) · [离线长度审计](<historical-panel-audit.json>)
- [评测器](<eval_graft_v3_iid.py>)复用既有 5 个种子的 400/200/385 分层。每个内部训练子折分别拟合三个 worker 的 Yes-No 校准器，再以通用 logit 构造 Self、1-Peer、2-Peer、All-3。Fusion-1Peer、Fusion-2Peer、Fusion-All3 接收折内 OOF 的 Tier1+2 logit 和各自的低维 peer 特征，分别计 1、2、3 次核验。主 Cascade 与非选择性 Hybrid 默认使用 Fusion-2Peer。1-Peer 取非原答题 worker 中角色序第一位。
- 执行前的 Base/GLM 头在训练折内用冻结 MiniLM 和计划特征拟合。执行期 GLM 头只用 15 或 18 个特征，包括执行前 logits、执行期 Base logit 及变化、可用的 peer 统计、计划结构与折内拟合的六簇软余弦亲和度。联合头与条件子集头分别输出外层 OOF Brier 和 AUROC。条件概率按预测的 Base 概率混合。末步头只用具备缓存末步的训练行，测试分母保留全部题。旧 v2.0/v2.1b 依同种子训练数据重拟合。
- Hybrid-Selective 在执行前比较 KEEP、BYPASS 和 CASCADE，根据嵌套 OOF 情景对核验费取期望。实际进入 CASCADE 后，只在 Tier1+2 落入验证集锁定的不确定区间时执行一次跨家族核验。保留原 Cascade、Hybrid 和双 peer Selective-Verify。显式域标签只交给分层、汇总和 Domain-Bandit，所有阈值和区间在验证集锁定。
- 标准工作点按 κ、λ 和核验费扫描，并保留三组旧归一化效用。输出确定性 Pareto 点和可随机混合的上凸包，AUACC 在同一 Base 至 All-GLM 成本区间积分。保存同准确率成本降幅、同成本准确率增益和配对 CS。`Single-GLM-low` 的历史缺失通过同题配对及独立覆盖分母列明。
- 实测核验费以同 worker 的历史 pure/Base 请求中位 RTT 为单位。每种子只用训练 ID 拟合 RTT 与 token 比例，实测开销代理与固定价格情景单列。未来有服务端 prefill 字段时另行保留，字段缺失按空值输出。
- [15 项断网 CPU 单测](<test_graft_v3.py>)全部通过，覆盖确定性中段截断、完整回答保护、缓存回放、分 worker 尺度校准、外层折隔离、384 维排除、预期和实际核验计费及合成端到端流程。[运行日志](<unit-tests.log>) · [审核包哈希](<SHA256.json>)

复审通过后，采集入口在 15311701-shpwx 使用。CPU 评估在具备 Linux 隔离网络命名空间的节点执行。共享审核副本和参数如下。

```bash
ops=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations
cd "/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v3-review-hZRRodlk"
env PYTHONPATH=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p1-multi-graft-oof-dmmBc1m8:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p1-iid-diagnostic-eUqxs1B6:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v21-hybrid-revised-pyyaG6QM:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/lib HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python" collect_peer_verify.py \
  --source "$ops/graft-v2-cascade-zj4w2VlP" --out "$PWD/peer-cache" --execute-local

unshare --user --map-root-user --net env PYTHONPATH=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p1-multi-graft-oof-dmmBc1m8:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/p1-iid-diagnostic-eUqxs1B6:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v21-hybrid-revised-pyyaG6QM:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/lib HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python" eval_graft_v3_iid.py \
  --source "$ops/graft-v2-cascade-zj4w2VlP" --peer-cache "$PWD/peer-cache/peer-verify.sqlite" \
  --reference-calls "$ops/exp1-pure-grpo-base/paired-heldout-9b-s240-98imOOJs/calls.jsonl" \
  --out "$PWD/eval"
```

