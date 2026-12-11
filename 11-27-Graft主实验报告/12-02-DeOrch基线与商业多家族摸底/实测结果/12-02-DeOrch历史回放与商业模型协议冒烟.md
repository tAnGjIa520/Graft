---
type: ml-experiment-report
tags: [machine-learning, experiment-report]
---

# 12-02-DeOrch 历史回放与商业模型协议冒烟

**实验时间**　2026-12-02（UTC+8）  
**运行环境**　共享 H 节点。历史回放在断网 Linux 网络命名空间执行，两项均使用 0 GPU。  
**代码版本**　使用 Orca 复审锁定的两个入口，签名见[附录 A](#a-代码与环境)。

## takeaways

- κ=5、实测核验费下，Graft 最高为 **Graft v3 Cascade 0.5461**，DeOrch 最高为 **DeOrch Cost-Aware Tuned 0.5413**。Graft 与 DeOrch 相差 +0.0048。见 [exp1 结论](#exp1-results)。
- 五个预设工作点中，Graft 族内最高 U 在 **5/5** 个工作点高于 DeOrch 族内最高 U。表中差值按同题配对计算，族内最高值用于描述本批数据。见[关键工作点](#关键工作点)。
- 六次冒烟返回 **3 个有效 200**。`deepseek-v4-pro` 和 `glm-5.4` 返回同名模型，`glm-4.5-air` 返回 `glm-5.3-flash`。两个 Kimi 请求返回 403，`glm-5.3-flashx-legal` 返回 429。见 [exp2 结论](#exp2-results)。

## (exp1) DeOrch 与 Graft v3 同题历史回放

> **目标**　比较固定模型池下的密度校正匹配、在线 Thompson 适配以及已有 Graft v3 策略。

### 数据

![历史 985 题与五次分层切分](<exp1-数据与切分.png>)

各种子 385 道测试题，沿用四域分层与历史判分。[实验设置](#b-实验设置)

### 流程

![DeOrch 与 Graft v3 的历史回放流程](<exp1-历史回放流程.png>)

DeOrch 与 Graft 共享题目、冻结嵌入和缓存。Graft 沿用历史验证锁，重放后核对历史分组指标和配对统计。[CPU 运行回执](<deorch-eval/run.json>)

<a id="exp1-results"></a>

### 结论

![同一成本区间的归一化准确率曲线面积](<exp1-归一化AUACC.png>)

归一化 AUACC 在 Base 到 All-GLM 成本区间内积分。每个策略沿 λ 网格取准确率上凸包。下表对应 κ=5、实测 RTT 核验费。[CPU 聚合结果](<deorch-eval/aggregate.json>)

| 策略 | Normalized AUACC |
|---|---:|
| Base | 0.4847 |
| Last-GLM-low | 0.5398 |
| DeOrch Static | 0.5322 |
| DeOrch Tuned | 0.5348 |
| DeOrch Cost-Aware | 0.5367 |
| DeOrch Cost-Aware Tuned | 0.5413 |
| DeOrch TS Test | 0.5324 |
| DeOrch TS Test CA | 0.5352 |
| DeOrch TS Val-Frozen | 0.5330 |
| DeOrch TS Val-Frozen CA | 0.5357 |
| Graft v3 Cascade | 0.5461 |
| Graft v3 Hybrid | 0.5460 |
| Graft v3 Selective-Verify | 0.5449 |

#### 关键工作点

| λ | κ | Graft v3 最高 U | DeOrch 最高 U | 配对 ΔU（Graft − DeOrch） |
|---:|---:|---|---|---:|
| 0.01 | 5 | Graft v3 Cascade · 0.5097 | DeOrch Cost-Aware Tuned · 0.5012 | +0.0086 |
| 0.015 | 5 | Graft v3 Cascade · 0.4925 | DeOrch TS Val-Frozen · 0.4719 | +0.0206 |
| 0.005 | 10 | Graft v3 Cascade · 0.5185 | DeOrch Cost-Aware Tuned · 0.5051 | +0.0134 |
| 0.01 | 10 | Graft v3 Cascade · 0.4879 | DeOrch TS Val-Frozen · 0.4553 | +0.0326 |
| 0.005 | 20 | Graft v3 Cascade · 0.4967 | DeOrch Cost-Aware Tuned · 0.4663 | +0.0304 |

<details>
<summary>展开五个价格点的准确率、成本、效用和成对 ΔU</summary>

**λ=0.01，κ=5**

| 策略 | 准确率 | 成本 | U | ΔU vs Base | ΔU vs Last |
|---|---:|---:|---:|---:|---:|
| Base | 48.47% | 1.737 | 0.4673 | +0.0000 | -0.0376 |
| Last-GLM-low | 56.21% | 5.718 | 0.5049 | +0.0376 | +0.0000 |
| DeOrch Static | 54.75% | 5.117 | 0.4964 | +0.0290 | -0.0085 |
| DeOrch Tuned | 55.32% | 5.454 | 0.4987 | +0.0314 | -0.0062 |
| DeOrch Cost-Aware | 53.77% | 4.374 | 0.4939 | +0.0266 | -0.0110 |
| DeOrch Cost-Aware Tuned | 55.53% | 5.415 | 0.5012 | +0.0339 | -0.0037 |
| DeOrch TS Test | 54.75% | 5.087 | 0.4967 | +0.0293 | -0.0082 |
| DeOrch TS Test CA | 53.57% | 4.349 | 0.4922 | +0.0249 | -0.0127 |
| DeOrch TS Val-Frozen | 54.84% | 5.101 | 0.4974 | +0.0300 | -0.0075 |
| DeOrch TS Val-Frozen CA | 53.74% | 4.374 | 0.4936 | +0.0263 | -0.0113 |
| Graft v3 Cascade | 54.96% | 3.986 | 0.5097 | +0.0424 | +0.0048 |
| Graft v3 Hybrid | 54.91% | 4.619 | 0.5029 | +0.0356 | -0.0020 |
| Graft v3 Selective-Verify | 54.96% | 4.171 | 0.5079 | +0.0406 | +0.0030 |

**λ=0.015，κ=5**

| 策略 | 准确率 | 成本 | U | ΔU vs Base | ΔU vs Last |
|---|---:|---:|---:|---:|---:|
| Base | 48.47% | 1.737 | 0.4586 | +0.0000 | -0.0177 |
| Last-GLM-low | 56.21% | 5.718 | 0.4763 | +0.0177 | +0.0000 |
| DeOrch Static | 54.75% | 5.117 | 0.4708 | +0.0121 | -0.0055 |
| DeOrch Tuned | 55.32% | 5.454 | 0.4714 | +0.0128 | -0.0049 |
| DeOrch Cost-Aware | 52.26% | 4.037 | 0.4620 | +0.0034 | -0.0143 |
| DeOrch Cost-Aware Tuned | 54.18% | 4.864 | 0.4689 | +0.0102 | -0.0074 |
| DeOrch TS Test | 54.75% | 5.087 | 0.4712 | +0.0126 | -0.0051 |
| DeOrch TS Test CA | 52.18% | 3.987 | 0.4620 | +0.0033 | -0.0144 |
| DeOrch TS Val-Frozen | 54.84% | 5.101 | 0.4719 | +0.0132 | -0.0045 |
| DeOrch TS Val-Frozen CA | 52.12% | 4.008 | 0.4611 | +0.0025 | -0.0152 |
| Graft v3 Cascade | 54.60% | 3.566 | 0.4925 | +0.0339 | +0.0162 |
| Graft v3 Hybrid | 53.82% | 3.472 | 0.4861 | +0.0275 | +0.0098 |
| Graft v3 Selective-Verify | 54.55% | 3.600 | 0.4915 | +0.0328 | +0.0152 |

**λ=0.005，κ=10**

| 策略 | 准确率 | 成本 | U | ΔU vs Base | ΔU vs Last |
|---|---:|---:|---:|---:|---:|
| Base | 48.47% | 1.737 | 0.4760 | +0.0000 | -0.0326 |
| Last-GLM-low | 56.21% | 10.695 | 0.5086 | +0.0326 | +0.0000 |
| DeOrch Static | 54.75% | 9.343 | 0.5008 | +0.0248 | -0.0078 |
| DeOrch Tuned | 55.32% | 10.101 | 0.5027 | +0.0268 | -0.0059 |
| DeOrch Cost-Aware | 53.14% | 7.492 | 0.4940 | +0.0180 | -0.0146 |
| DeOrch Cost-Aware Tuned | 55.48% | 9.937 | 0.5051 | +0.0291 | -0.0035 |
| DeOrch TS Test | 54.75% | 9.276 | 0.5012 | +0.0252 | -0.0075 |
| DeOrch TS Test CA | 52.90% | 7.416 | 0.4920 | +0.0160 | -0.0166 |
| DeOrch TS Val-Frozen | 54.84% | 9.306 | 0.5018 | +0.0258 | -0.0068 |
| DeOrch TS Val-Frozen CA | 53.09% | 7.464 | 0.4936 | +0.0176 | -0.0150 |
| Graft v3 Cascade | 54.96% | 6.217 | 0.5185 | +0.0425 | +0.0099 |
| Graft v3 Hybrid | 54.60% | 7.511 | 0.5084 | +0.0324 | -0.0002 |
| Graft v3 Selective-Verify | 54.96% | 6.589 | 0.5167 | +0.0407 | +0.0081 |

**λ=0.01，κ=10**

| 策略 | 准确率 | 成本 | U | ΔU vs Base | ΔU vs Last |
|---|---:|---:|---:|---:|---:|
| Base | 48.47% | 1.737 | 0.4673 | +0.0000 | +0.0122 |
| Last-GLM-low | 56.21% | 10.695 | 0.4551 | -0.0122 | +0.0000 |
| DeOrch Static | 54.75% | 9.343 | 0.4541 | -0.0132 | -0.0010 |
| DeOrch Tuned | 55.32% | 10.101 | 0.4522 | -0.0151 | -0.0029 |
| DeOrch Cost-Aware | 51.22% | 5.776 | 0.4544 | -0.0129 | -0.0007 |
| DeOrch Cost-Aware Tuned | 51.84% | 6.510 | 0.4533 | -0.0140 | -0.0018 |
| DeOrch TS Test | 54.75% | 9.276 | 0.4548 | -0.0125 | -0.0004 |
| DeOrch TS Test CA | 51.15% | 5.725 | 0.4542 | -0.0131 | -0.0009 |
| DeOrch TS Val-Frozen | 54.84% | 9.306 | 0.4553 | -0.0120 | +0.0002 |
| DeOrch TS Val-Frozen CA | 51.22% | 5.716 | 0.4550 | -0.0123 | -0.0001 |
| Graft v3 Cascade | 52.99% | 4.197 | 0.4879 | +0.0206 | +0.0328 |
| Graft v3 Hybrid | 52.62% | 4.367 | 0.4826 | +0.0153 | +0.0274 |
| Graft v3 Selective-Verify | 52.94% | 4.439 | 0.4850 | +0.0177 | +0.0298 |

**λ=0.005，κ=20**

| 策略 | 准确率 | 成本 | U | ΔU vs Base | ΔU vs Last |
|---|---:|---:|---:|---:|---:|
| Base | 48.47% | 1.737 | 0.4760 | +0.0000 | +0.0172 |
| Last-GLM-low | 56.21% | 20.648 | 0.4588 | -0.0172 | +0.0000 |
| DeOrch Static | 54.75% | 17.795 | 0.4586 | -0.0174 | -0.0003 |
| DeOrch Tuned | 55.32% | 19.394 | 0.4563 | -0.0197 | -0.0026 |
| DeOrch Cost-Aware | 51.12% | 9.968 | 0.4613 | -0.0147 | +0.0025 |
| DeOrch Cost-Aware Tuned | 51.90% | 10.531 | 0.4663 | -0.0097 | +0.0075 |
| DeOrch TS Test | 54.75% | 17.653 | 0.4593 | -0.0167 | +0.0004 |
| DeOrch TS Test CA | 50.95% | 9.769 | 0.4607 | -0.0153 | +0.0018 |
| DeOrch TS Val-Frozen | 54.84% | 17.716 | 0.4598 | -0.0162 | +0.0009 |
| DeOrch TS Val-Frozen CA | 50.95% | 9.832 | 0.4603 | -0.0156 | +0.0015 |
| Graft v3 Cascade | 52.99% | 6.638 | 0.4967 | +0.0207 | +0.0378 |
| Graft v3 Hybrid | 52.68% | 6.929 | 0.4921 | +0.0161 | +0.0333 |
| Graft v3 Selective-Verify | 52.94% | 7.125 | 0.4937 | +0.0177 | +0.0349 |


</details>

U = 正确率 − λ × 平均成本。成本以一次本地生成计价。CA 指 Cost-Aware。TS 每个种子五次抽样后求均值，再跨种子取均值。逐题适配的 ΔU 以本次测试顺序为条件。五次重切分共享部分题目，结果按描述性统计解读。配对 BettingLowerCS 按种子及抽样分别保留。[CPU 聚合结果](<deorch-eval/aggregate.json>)

## (exp2) 六个商业候选的协议与用时

> **目标**　检查候选能否接受固定的 low 请求，并记录网关返回模型名。

### 数据

![六个候选与单条算术请求](<exp2-冒烟数据.png>)

每个候选都使用同一条算术提示。80 题 Pilot 保持冻结。[实验设置](#b-实验设置)

### 流程

![请求预算、网关与脱敏回执](<exp2-协议冒烟流程.png>)

每模型占一条预算。失败无重试。[商业网关回执](<commercial-run/smoke/results.json>)

<a id="exp2-results"></a>

### 结论

![冒烟 HTTP 状态和往返用时](<exp2-冒烟状态与延迟.png>)

| model | HTTP | model_returned | elapsed_s | 接受 low | 建议 Pilot 协议 |
|---|---:|---|---:|---|---|
| kimi-for-coding-highspeed | 403 | — | 2.738 | 未知 | — |
| k3.1-pro-highspeed | 403 | — | 2.542 | 未知 | — |
| glm-5.4 | 200 | glm-5.4 | 1.694 | 是 | low |
| deepseek-v4-pro | 200 | deepseek-v4-pro | 1.190 | 是 | low |
| glm-4.5-air | 200 | glm-5.3-flash | 1.385 | 是 | low |
| glm-5.3-flashx-legal | 429 | — | 1.919 | 未知 | — |

单次短请求用于检查可达性与协议。403 和 429 的 low 能力未知。200 表示网关接受该参数，实际推理强度未在此度量。`glm-4.5-air` 的返回模型名需按回执记录，单独专家身份尚未验证。

## 附录

### A. 代码与环境

- DeOrch 入口 SHA-256 为 `abaff14f859b5dbe94cef4b854c69b3d57dd7d4cab4c89d28340297e2475e371`。`unshare --user --map-root-user --net` 运行回执记录仅有关闭的 loopback，付费 API 0 次。
- 商业冒烟入口 SHA-256 为 `82faab6c7015ec6ac2c6cd6dabfd1955e765dc361595b1237cf6d755abefd93c`。独立 SQLite 账本保留 6 次预算。历史 DeepSeek 和 Step 2 账本无写入。
- [代码审核说明](<../代码审核/12-02-DeOrch与商业多家族摸底代码审核说明.md>) · [实测归档签名](<SHA256.json>)

### B. 实验设置

- 用冻结 MiniLM 实现两个末步动作的 DeOrch Matcher。默认 h_rel=0.05、h_den=0.02、ν=1、ε=0.01。Tuned 只在验证集选带宽。TS 在选择动作后读取所选奖励。验证适配版先更新后验，再冻结后验进入测试。
- 无效计划归入 Base。Graft 沿用原验证锁和核验成本网格。聚合文件包含整体、四域与 Single-GLM-matched 口径，以及配对 BettingLowerCS。
- 商业冒烟使用 max_tokens=32、temperature=0.2、reasoning_effort=low。返回模型名来自网关的脱敏回执。

### C. 参考资料

- DeOrch 密度校正 §3.3，共享高斯后验附录 A.1，独立适配流附录 B.2。[DeOrch 原论文](https://arxiv.org/html/2610.07556v2)
- [Graft v3 原始五种子结果](<../../12-01-Graft-v3跨家族验证与前瞻池盘点/实测结果/12-02-Graft-v3跨家族核验五种子实测分析.md>)
