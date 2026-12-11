---
type: ml-experiment-report
tags: [machine-learning, experiment-report]
---

# DeepSeek Flash（low）四域 80 题摸底

2026-12-01 在 9197487-wqv86 节点使用 CPU，通过现有外部网关采集。结束用时 1565.9 秒，HTTP 尝试 80 次，其中重试 0 次。正式采样得到 77/80 条可判分配对。表内正确率和互补性采用这些共同题目。 [审核代码](<../代码审核/12-01-DeepSeek-Flash摸底代码审核说明.md>) · [脱敏逐题结果](<results.json>)

## takeaways

- **三臂同题正确数为 Base 44、GLM-low 45、DeepSeek-low 45，配对分母 77。** DeepSeek 相对 Base 救回 11、损伤 10。[同题准确率](#同题准确率与救回损伤)
- **两家 API 的并集正确 53/77，加入 Base 的 Oracle 并集为 58/77。** GLM 独有正确 8，DeepSeek 独有正确 8。[两家 API 与三方 Oracle](#两家-api-与三方-oracle)
- **Base 答错的 33 题中，两家都能救回 7、仅 GLM 救回 3、仅 DeepSeek 救回 4。** 两家都没救回 19。[Base 错题的救回互补](#base-错题的救回互补)
- **在两家都有 token 记录的 74 题上，DeepSeek 末步平均 1,528.9，GLM 平均 646.5。** DeepSeek 有 7 条只有推理、没有最终正文。[用量明细](#推理用量和结束原因)

## (exp1) 同一冻结计划只替换末步

> 对齐同题、前序结果与 token 上限，衡量 DeepSeek Flash（low）与 GLM-low 在训练样本上的准确率、用量及互补。

### 数据

![四域样本与程序判分](<数据与判分.png>)

种子 19，从已签名的 400 道训练题中按域抽取 Base 计划有效的题，每域 20 题。TACO 用原 CPU 沙箱运行代码，其余按标准答案或别名程序匹配。[签名题单预检](<../代码审核/input-audit.json>)

### 流程

![同一计划下比较原末步和两种 API 末步](<同题末步替换.png>)

复用冻结的四域原系统提示、前序步骤和上下文。DeepSeek 与历史 GLM 的末步请求消息和 token 上限逐题核对相同。[运行与统计口径](#运行与统计口径)

### 结论

![分域同题正确率和三方并集](<正确率与救回互补.png>)

### 同题准确率与救回损伤

救回为 Base 错而该专家对，损伤为 Base 对而该专家错。所有准确率使用同一配对分母。

| 范围 | 配对/计划 | Base | Last-GLM-low | Last-DeepSeek-low | GLM 救回/损伤 | DeepSeek 救回/损伤 |
| --- | --- | --- | --- | --- | --- | --- |
| 总体 | 77/80 | 44/77（57.1%） | 45/77（58.4%） | 45/77（58.4%） | 10/9 | 11/10 |
| TACO | 18/20 | 9/18（50.0%） | 9/18（50.0%） | 8/18（44.4%） | 2/2 | 2/3 |
| MuSiQue | 20/20 | 10/20（50.0%） | 8/20（40.0%） | 7/20（35.0%） | 2/4 | 1/4 |
| DAPO | 20/20 | 13/20（65.0%） | 14/20（70.0%） | 15/20（75.0%） | 3/2 | 5/3 |
| LogiQA | 19/20 | 12/19（63.2%） | 14/19（73.7%） | 15/19（78.9%） | 3/1 | 3/0 |

### 两家 API 与三方 Oracle

Oracle 按题取已判分分支的正确并集，表示可补位的题量。

| 范围 | 配对 | Both=1 | GLM-only | DeepSeek-only | GLM ∪ DeepSeek | Base ∪ GLM ∪ DeepSeek |
| --- | --- | --- | --- | --- | --- | --- |
| 总体 | 77 | 37 | 8 | 8 | 53 | 58 |
| TACO | 18 | 7 | 2 | 1 | 10 | 11 |
| MuSiQue | 20 | 5 | 3 | 2 | 10 | 13 |
| DAPO | 20 | 12 | 2 | 3 | 17 | 18 |
| LogiQA | 19 | 13 | 1 | 2 | 16 | 16 |

### Base 错题的救回互补

| 范围 | Base=0 | Both rescue | GLM-only rescue | DeepSeek-only rescue | Neither |
| --- | --- | --- | --- | --- | --- |
| 总体 | 33 | 7 | 3 | 4 | 19 |
| TACO | 9 | 2 | 0 | 0 | 7 |
| MuSiQue | 10 | 0 | 2 | 1 | 7 |
| DAPO | 7 | 3 | 0 | 2 | 2 |
| LogiQA | 7 | 2 | 1 | 1 | 3 |

### 推理用量和结束原因

用量与耗时均为最后一步，每项括号内是有效记录数。历史 Base 与 GLM 的耗时和独立推理字段缺失处以横线表示。DeepSeek 耗时为终次请求的完整缓冲耗时，整批用时另含评分和调度。

| 范围 | 策略 | 平均输出 token（n） | 平均耗时秒（n） | 结束原因与次数 | 仅有推理 | 错误或审核拒答 |
| --- | --- | --- | --- | --- | --- | --- |
| 总体 | Base | 611.7（77） | — | length 3、stop 74 | — | 0 |
| 总体 | Last-GLM-low | 646.5（74） | — | content_filter_1301 3、length 5、stop 69 | — | 3 |
| 总体 | Last-DeepSeek-low | 1473.1（77） | 65.76（77） | length 9、stop 68 | 7 | 0 |
| TACO | Base | 517.3（18） | — | stop 18 | — | 0 |
| TACO | Last-GLM-low | 1411.1（18） | — | length 2、stop 16 | — | 0 |
| TACO | Last-DeepSeek-low | 3083.7（18） | 133.13（18） | length 4、stop 14 | 3 | 0 |
| MuSiQue | Base | 13.2（20） | — | stop 20 | — | 0 |
| MuSiQue | Last-GLM-low | 17.0（17） | — | content_filter_1301 3、stop 17 | — | 3 |
| MuSiQue | Last-DeepSeek-low | 186.8（20） | 10.47（20） | stop 20 | 0 | 0 |
| DAPO | Base | 1441.3（20） | — | length 3、stop 17 | — | 0 |
| DAPO | Last-GLM-low | 1046.4（20） | — | length 3、stop 17 | — | 0 |
| DAPO | Last-DeepSeek-low | 2050.5（20） | 88.26（20） | length 5、stop 15 | 4 | 0 |
| LogiQA | Base | 457.8（19） | — | stop 19 | — | 0 |
| LogiQA | Last-GLM-low | 64.6（19） | — | stop 19 | — | 0 |
| LogiQA | Last-DeepSeek-low | 693.6（19） | 36.46（19） | stop 19 | 0 | 0 |

### 接口回执

| 范围 | HTTP 尝试 | 重试 | HTTP 状态与次数 | 错误码与次数 | 响应模型名与次数 |
| --- | --- | --- | --- | --- | --- |
| 总体 | 80 | 0 | 200 77、no_http_status 3 | transport_error 3 | deepseek-v4.1-flash 77 |
| TACO | 20 | 0 | 200 18、no_http_status 2 | transport_error 2 | deepseek-v4.1-flash 18 |
| MuSiQue | 20 | 0 | 200 20 | — | deepseek-v4.1-flash 20 |
| DAPO | 20 | 0 | 200 20 | — | deepseek-v4.1-flash 20 |
| LogiQA | 20 | 0 | 200 19、no_http_status 1 | transport_error 1 | deepseek-v4.1-flash 19 |

总体请求状态为 completed 77、transport_error 3。未完成或未能评分的记录为 missing_reply 3。调用使用 `deepinfer/deepseek-flash`，请求体设置 `reasoning_effort="low"`；表中模型名为网关返回值。

远端账本核对了 3 条无 HTTP 状态的 300 秒超时。涉及 TACO 2 题、LogiQA 1 题。已发送请求按冻结规则保留记录，重试为 0 次。

### 运行与统计口径

- 这一轮是训练集分层摸底。分域各 20 题，数字用来比较同题表现和发现互补，独立测试表现仍待单独评测。
- 所有 Last-New 共用原本地前序，Last-GLM-low 对应历史 `glm-5.3-flash` 的 low 档并复用已判分缓存。TACO 上限 6,144 token，其余 4,096。DeepSeek 请求并发最多 4，含重试硬预算 96 次。内容审核拒答按 0 分计，缺失响应单列。
- `results.json` 仅保留任务标识、正确性、用量和安全的运行元数据。原始回答与推理保留在远端私有权限的 SQLite 里。[归档校验和](<SHA256.json>)
