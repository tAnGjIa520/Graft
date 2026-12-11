# 12-01 Graft v2 执行期级联可行性验证审核说明

当前交付包含只读缓存审计、实现、CPU 单测和三次本地 vLLM 兼容性探针。每个 worker 使用一道训练题。原始 API 账本保持 3,176 次。批量遥测及 385 题评估等待本次快审。

## 只读复原与样本口径

| 集合 | 题数 | Base | Last-API | Single-API | All-API |
|---|---:|---:|---:|---:|---:|
| 训练 | 400 | 398 | 398 | 250 | 398 |
| 验证 | 200 | 200 | 200 | 129 | 200 |
| 盲测 | 385 | 382 | 382 | 385 | 382 |

表中为完成全部调用的题数。两道训练题和三道盲测题的原始计划无效，三个依赖计划的策略计原始无效结果。Single-API 在训练缺 150 条、验证缺 71 条，完整覆盖评估所用的 385 道盲测题。Base 和 Last-API 有 398 条有效训练配对与 200 条有效验证配对。盲测每条路线和实际调用序列均与原始评测逐题核对，正确性沿用已冻结的原评测标签。训练和验证的缓存回复用原评分器打分。[缓存核验](evidence/coverage.json)

原三份题单的内容及顺序均通过旧清单 SHA-256 验证。三份题单之间的 ID 和归一化题干交集均为零。所有 8,094 份响应文件的请求内容都与其文件名的 SHA-256 匹配。复原过程只读取旧目录，SQLite 使用只读模式。整个实现只绑定三个 loopback vLLM 端口，缓存审计、校准拟合和盲测统计阶段关闭套接字连接。外部客户端初始化数和外部请求数均为零。[复原代码](source/cache_replay.py) · [本地请求限制](source/telemetry.py)

## 级联决策与消融

- Tier 1 从 Base 末步生成读取长度、结束原因、答案标签、代码块语法与原计划信息。Tier 2 用本地 tokenizer 重建缓存回复的 token 序列，再用 vLLM 对该序列做 teacher forcing。记录真实回复 token 的 logprob、答案片段的 top-1/top-2 间距以及 top-5 加尾部桶的近似熵。旧缓存缺少原始 token ID，因此这些概率对应重建后的序列。单条 Devstral 探针返回 617 个对齐的 prompt token，其中 501 个属于缓存回复；答案片段取最后 32 个 token。Gemma、Qwen 启动时使用的目录当前不可读，本地重建改用固定版本的同名模型 tokenizer 快照。三个角色均通过离线编码检查和单题服务端探针。[单题证据](evidence/probe.json) · [Gemma 探针](evidence/probe-role1.json) · [Qwen3 探针](evidence/probe-role2.json) · [三 worker 离线编码](evidence/offline-tokenizers.json)
- Tier 3a 由下一位本地 worker 对 Base 候选解给出 verdict。校验器可以先解释核查过程，解析取最后一条有效标签。若返回的候选 token 同时包括两个完整标签，记录其对数概率差，否则使用可解析的判定 token logprob。全面校验臂对有效轨迹校验一次，选择性臂仅当 Tier 1+2 估计的本地正确率位于 [0.20, 0.80] 时校验。两臂每次实际触发校验均计 +1。批量采集为全校验消融保留 verifier 输出，生产成本按各策略实际决策重计。两个遥测环节都读取服务端上下文长度，预留生成空间。超长校验回退到 Tier 1+2，并按校验是否执行计费。
- 校准器只用训练数据，五折搜索 L2 强度。带叶值正则的浅层 GBDT 和对折外概率做 Platt 校准用于概率质量消融。救回率和损伤率按原末步 worker、是否多步分组，计数向训练集总体比率收缩。真实域标签仅用于旧调用复原、冻结 Domain-Bandit 对照和分域汇总。
- 级联费用为 Base 本地调用数加实际校验次数，再加升级时的 κ。升级增益扣除归一化成本截断前后的真实边际差。验证门限结合实际平均效用增益与按 385 题外推的 BettingLowerCS 财富；无合格门限时停用整个级联。盲测使用已锁定的门限和原来的固定题序，对 Base、Single-API、Last-API 做整面板配对效用认证和准确性 McNemar 检验。各工作点与策略的检验按点解释。盲测输出的 diagnostic_threshold_curve 扫描全部候选阈值，仅用于事后诊断。历史盲测已经用于 v2 动机诊断，本轮结果用来判断可行性。[拟合与评估](source/cascade.py) · [CPU 测试](evidence/cpu-tests.log)

## 复现入口

节点工作目录为
`/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP`。

```bash
cd '/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/graft-v2-cascade-zj4w2VlP'
export PYTHONPATH=/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/lib:/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base/smoke-four-domains
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python -m unittest -v test_cascade
/mnt/shared-storage-user/solution/tangjia/miniconda3/envs/conductor-accel-train/bin/python run.py --run . audit \
  --formal '/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/step2-graft-4dom-oe8F7Owh/formal-l8PjuQHI' \
  --blind-file '/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base/paired-heldout-9b-s240-98imOOJs/test.jsonl.gz' \
  --score '/mnt/shared-storage-gpfs2/solution-gpfs02/tangjia/fugu-ultra-repro/operations/exp1-pure-grpo-base/smoke-four-domains/score.py'
```

单请求探针由 `run.py --run . probe` 提供。节点已有探针凭证。通过快审后的顺序为 `acquire --split graft_train`、`acquire --split graft_val`、`fit`、`acquire --split blind`、`blind`，每步沿用上述 Python 路径与环境。[运行入口](source/run.py)

正式采集首次启动时，多个线程同时进入 Transformers 的延迟导入。运行入口现先串行预加载三个 tokenizer，再开启采集线程。恢复时沿用已校验的原缓存及首次启动已落盘的遥测文件。
