# ICML 2027 盲审报告：Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression

- **Template:** `ccfa-review-1`
- **Mode:** `full`
- **Detail:** `detailed`
- **Rubric:** `generic-7` (calibrated to ICML 2027 acceptance standards)
- **Contribution Type:** Empirical Method + Systems Framework + Supporting Theory
- **Source Version:** Local ICML 2027 submission package (`papers/icml2027/main.pdf`, 17 pages: 8-page main body + Impact Statement + References + Appendices A–F; compiled with `icml2026.sty`)

## 1. 评审信息与范围 / Review Information

- **论文标题 / Title:** *Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression*
- **目标会议与年份 / Venue & Track:** ICML 2027 Main Conference (Double-Blind Review)
- **评审模式 / Review Mode:** `full`（完整科学评审 + 写作与 LaTeX/格式审计；独立盲审，严格隔离稿件外任何内部文件）
- **领域与贡献类型 / Field & Contribution Type:** LLM 多模型编排、路由与级联（Routing & Cascading）、随时有效统计认证（Anytime-Valid Certification）；实证方法与系统框架为主，辅以支撑性理论分析。
- **已检查材料 / Materials Inspected:** 完整阅读提交包全部 16 个文件：`main.pdf`（第 1–17 页逐页视觉与文本核查）、`main.tex`、`icml2026.sty`、`references.bib`、`sections/01_intro.tex`、`sections/02_related.tex`、`sections/03_method.tex`、`sections/04_theory.tex`、`sections/05_experiments.tex`、`sections/06_discussion.tex`、`sections/appendix.tex`、`figures/fig1_overview.tex`、`figures/fig2_pareto.tex`、`figures/fig3_domains_and_ablation.tex`、`figures/fig4_safety_and_s4.tex`。
- **缺失材料与覆盖边界 / Missing Materials & Coverage Boundary:** 未随稿提供匿名代码仓库、完整运行日志、prompt 完整模板集合（仅附录 F 提供 1-token 验证 prompt）或附加补充材料；所有实证数据均以稿件正文与附录表格为准进行交叉一致性与统计逻辑核验。
- **隐私与检索边界 / Privacy & Search Boundary:** 严格遵守双盲边界，未读取仓库内任何非提交文件；仅使用公开关键词检索核验最近相关工作（Dekoninck et al., 2025; Waudby-Smith & Ramdas, 2024; Conductor; DeOrch; Router-R1; ICL-Router）及 ICML 格式规则，未将私有稿件文本输入任何外部检索。

## 2. 总体结论与关键理由 / Expected Review Outcome

- **校准总体立场 / Calibrated Stance:** **Borderline Negative（偏拒稿边缘，5/10；Recommendation: `borderline`）**
- **总体评分 / Overall Score:** **5/10**（学术置信度 / Scholarly Confidence: **4/5**）
- **写作质量与风险评分 / Writing Quality & Risk Score:** **3.28 / 5.00**（风险等级：**moderate**；详见第 7 节写作评分表）

**决定性理由 / Decisive Reasons:**

1. **真实贡献价值（为什么不是明显拒稿）：** 论文针对“已训练 RL 编排器在模型池演化下的零重训无退化适配”提出了清晰、工程扎实且实证自律的方案。最突出的实质洞见在于**复用既有非作者本地模型做 1-token prefill 跨家族同行验证（Peer Verification）**：稿件有力证明了其与作者自身 token 遥测（`Tier1+2`）之间具有显著正交性（相关性 $r=0.156$–$0.326$ 对比自验证 $r=0.426$，残差偏相关 $r=0.224, p<5\times 10^{-10}$），且在对称 15d 能力头和固定阈值 $\theta$ 下全面优于遥测单模态与自验证融合。同时，SHA-256 锁定盲测协议、5 种子历史基准、200 次流排列与验证集重采样稳定性审计、预填充计费敏感度扫描（最高至 $c_{\text{ver}}=0.4492$）以及作者对负向边界的坦诚披露都达到了很高的实验规范度。
2. **核心阻断问题（为什么当前版本未达到 ICML 录用线）：**
   - **主基准统计显著性与关键基线优势不足 [C001]：** 在首要的 760 题密封盲测（S1）中，密封版 `Graft (Auto-Mode)` 在非零 $\lambda$ 的 **18 个工作点中有 13 个输给极简常数臂 `Best Last-New`**（Table 5），在 Token 计费 $\lambda \ge 0.015$ 退化回 `Base`，在 Balanced Primary 工作点（$\lambda=0.01$）输给零同行验证开销的 `Cascade Routing (Tier1+2)`（`0.5748` vs. `0.5849`，Table 1）；其 Hetero nAUACC 相对 `DeOrch`（$p=.371$）、`Best Last-New`（$p=.310$）和 `Cascade Routing`（$p=.089$）均未达统计显著，且摘要/引言/结论中存在已证实的基线混用错误（将相对 `Last-glm-5.4` 全集的 `-20.7%` 成本降幅并置于相对 `Single-glm-5.4` 多步子集的 `+6.97 pp` 精度增益之后）。
   - **与最接近路由基线 `Cascade Routing` 的比较不完整且存在混淆 [C002]：** `Cascade Routing` 在 $\lambda=0.01$ 击败全部 Graft 变体，却缺席 Table 5（21 格全扫描）、Table 10（高验证费扫描，而 `Cascade Routing (Tier1+2)` 的 $c_{\text{ver}}=0$）、Table 2、Table 3 与 Figure 2；且从未测试 `Cascade Routing + Fusion-2Peer`，导致论文未能分离“同行验证信号增益”与“Graft 路由器结构增益”。同时缺乏离线 SFT/LoRA 与 logit 预热 RL 的实证对照。
   - **泛化边界过窄与多步编排路由增益极薄 [C003]：** 全部主实验与历史实验仅基于单一 9B 编排器（`Conductor 9B`）和单一 3 家族本地池；盲测中 **61.7%（469/760）为单步任务（$K=1$）**，实质退化为单轮 LLM 级联路由；而在仅有的 37.8% 多步任务（$K \ge 2, n=287$）上，相对 `Single-glm-5.4` 的 `+6.97 pp` 增益中几乎全部来自冻结前缀（`Last-glm-5.4` 占 19/20 题），Graft 路由本身在 $\lambda=0.002$ 仅多对 **1 题**（`+0.35 pp`），在 $\lambda=0.01$ 甚至输给 `Last-glm-5.4`（Table 8）。
   - **认证门控的实用成本与多轮推广瓶颈 [C004]：** `BettingLowerCS` 理论有效但样本效率代价沉重：在 Exp 1（$\lambda=0.01$）中 `Shadow-then-Promote` 总效用跌至 `0.5314`（低于除 `Base` 与 `Supervised` 外几乎所有基线）；在 Exp 3（S4）中第 3 轮旗舰升级在两个 $\lambda$ 下均被 `HOLD` 未能上线，附录 F 功效曲线显示 $+0.02$ 真实增益在 $\delta_3=0.0042$ 下需要约 3,352（中位数）至 6,527（80% 功效）条带精确奖励真值的在线影子样本；且认证模块与路由器解耦，对 `DeOrch` 同样实现 0.00% 退化拦截。
   - **理论精确性瑕疵与复现细节缺失 [C005][C006][C007]：** Proposition 1 Eq. (7) 的等式假设“竞争 logits 固定”，与 GRPO 恒等式 $\sum_v \Delta z_v \equiv 0$ 存在数学矛盾（遗漏最高 2 倍系数，虽不破坏 $\Omega(1/\pi_0)$ 阶）；若干方法实现细节（390 维 $x_{\text{pre}}$ 中的 6 个计划特征、`Fusion-1Peer` 选同行规则、`Selective-Verify` 跳过验证时的特征/能力头回退机制等）在正文与附录 F 中均未说明。

- **置信度摘要 / Confidence Summary:** 学术置信度 **4/5**。已逐行核查全部 17 页 PDF、全部定理证明、全部 12 张表格与 4 张图的内部一致性与统计含义；唯一未及直接审计的是未公开的源码与原始逐题日志（故非 5/5），但现有稿件内部证据已足以稳健支撑上述判断。

## 3. 预审与投稿适配 / Desk Rejection Assessment

### 预审检查项 / Desk Checks

- **Check:** Paper Length & Structure（正文页数与必备章节）
  - **Status:** `pass`
  - **Evidence:** `main.pdf` 正文严格占满第 1–8 页（行 000–439），`Impact Statement` 位于第 9 页开头（不计入 8 页正文），`References` 位于第 9–10 页，单栏附录 A–F 位于第 11–17 页；符合 ICML 8 页正文硬性上限。
  - **Consequence:** 无超页桌拒风险。
  - **Required action:** 保持 8 页正文上限，修改正文时避免挤压导致溢出至第 9 页。

- **Check:** Topic Compatibility（ICML 主题适配）
  - **Status:** `pass`
  - **Evidence:** 问题涉及 RL 编排策略适配、多模型路由/级联决策、校准与序贯统计认证，与 ICML 机器学习方法、统计学习及大语言模型系统方向高度契合。
  - **Consequence:** 主题完全适配。
  - **Required action:** 无。

- **Check:** Policy / Anonymity / Template Compliance（匿名性、模板与 ICML 2027 政策合规）
  - **Status:** `uncertain`（当前草稿无桌拒违规，但正式提交 ICML 2027 前有两项待办）
  - **Evidence:** 作者栏与页脚完全匿名（`Anonymous Authors`），无作者/机构/仓库链接泄露；`icml2026.sty` 未被篡改（页边距自检完好、行号开启、审稿页脚完整）。但 `main.tex` 第 12 行注明当前沿用 `icml2026.sty`（因 ICML 2027 模板尚未发布），且稿件未包含 ICML 2027 若要求独立提交的 `AI Disclosure Statement`。
  - **Consequence:** 当前预审阶段不构成违规；若正式投稿时未替换官方 `icml2027.sty` 或漏掉当年强制声明，将触发合规风险。
  - **Required action:** 待 ICML 2027 官方模板与 CFP 发布后切换至 `icml2027.sty`/`icml2027.bst`，并按当年政策补齐 AI 使用披露声明（如有要求）。

- **Check:** Minimum Quality & Ethics / Reviewability（最低质量、伦理与可审性）
  - **Status:** `pass`
  - **Evidence:** 包含完整的方法、算法框、理论证明、多组对照实验、坦诚局限性（Section 6）和面向代理评测偏差与上线后漂移的 `Impact Statement`（第 9 页）。
  - **Consequence:** 具备完整可审性。
  - **Required action:** 见 [C007] 补齐复现细节。

- **Check:** Prompt Injection And Hidden Manipulation Detection（隐藏指令与操控检测）
  - **Status:** `pass`
  - **Evidence:** 已全文检查所有 `.tex` 源码、注释、图代码及 PDF 文本，未发现针对审稿人或 LLM 的隐藏指令、白字或操控性内容。
  - **Consequence:** 安全通过。
  - **Required action:** 无。

### 桌拒风险结论 / Desk Verdict

```text
Desk rejection risk: low
Reason: 正文严格 8 页、完全双盲匿名、包含规范 Impact Statement 与完整证明/实验，无隐藏操控；唯一低风险项为正式提交 ICML 2027 时需替换为官方 icml2027.sty 并核对当年 AI 披露声明要求。
Can be fixed before review? yes
```

### ICML 适配画像 / Venue-Fit Output

```text
Venue: ICML 2027
Venue family: ICML
Primary scoring dimensions: Technical quality (soundness), significance, novelty/originality, clarity, reproducibility, and ML generality.
Evidence package expected: Rigorous proofs without hidden contradictions; statistically significant wins over strongest same-budget/same-signal baselines; breadth beyond a single model/pool; transparent protocol and reproducible specifications.
Likely reviewer taste: Appreciates clean problem framing, honest anti-leakage protocols, and crisp orthogonality ablations (Exp 4); skeptical of single-orchestrator scope, non-significant primary margins, and incomplete comparisons to recent ICML baselines (Cascade Routing).
Likely AC concern: Does the routing mechanism itself—beyond frozen prefixes and 1-token peer verification—deliver statistically significant, generalizable gains over Cascade Routing and Best Last-New across realistic cost regimes?
Biggest mismatch risk: Framing the work as general multi-step RL orchestrator evolution when 61.7% of test tasks are K=1, only one 9B orchestrator is tested, and sealed Auto-Mode loses 13/18 cells to a constant arm.
Writing moves that improve fit: Fix headline baseline attribution, integrate Cascade Routing across all sweeps (including a same-estimator control), incorporate pure Bypass + length prediction into a prospectively validated policy, and broaden evaluation beyond one orchestrator/pool.
```

## 4. 论文摘要与贡献拆解 / Summary And Contributions

**研究问题：** 在实际部署中，经过 RL 训练的多模型编排器（如 `Conductor`）通过匿名 worker ID 调用固定本地模型池 $\mathcal{W}_{\text{old}}$ 中的模型。当模型池演化（加入更强的商业旗舰模型、定价变化或出现隐性退化端点）时，直接继续 RL（GRPO）会因 softmax 梯度缩放陷入**选择锁死（selection lock-in）**且在线 API 试错成本脆弱；而冻结编排器并训练**执行前路由器**（如静态嫁接、监督克隆或 DeOrch）则面临**信息瓶颈**，仅凭 prompt 难以准确预测黑盒新模型的相对优势，容易在高成本比下退化并向陷阱端点泄漏流量。

**提出方法（Graft）：** 论文提出一种冻结编排器与本地模型池、仅在工作流末端步骤（step $K$）执行残差路由的框架，包含三个模块：
1. **零新模型 1-token 本地同行验证（§3.2）：** 先在本地执行原工作流 $\tau$，提取 34 维零额外调用遥测特征 `Tier1+2`，同时向非作者本地模型家族 $w \in \mathcal{W}_{\text{old}} \setminus \{a_K\}$ 发出 1-token prefill 校验请求提取 $\mathrm{P}(\text{Yes})/\mathrm{P}(\text{No})$ 对数几率 $\ell_w$（中位 RTT 成本 $c_{\text{ver}}=0.0302$ 本地调用），通过嵌套折内两阶段堆叠校准融合为局部失败概率 $\hat p_{\text{det}}$，再配合 6 簇球面 $k$-means 紧凑能力头预测新专家成功率 $\hat p_m$。
2. **成本感知三动作残差策略（§3.3）：** 在 $U_\lambda = R - \lambda C$ 目标下提供 `Cascade`、`Selective-Verify` 和 `Hybrid`（统一 `Keep`、`Bypass` 与 `Cascade`，以 1D $p_0$ 的 $k=48$ 近邻估计级联信息价值 VOI），并由验证集 $\mathcal{D}_{\text{val}}$ 联合锁定统一策略 `Graft (Auto-Mode)`。
3. **随时有效多轮非退化认证（§3.4–§4）：** 在互斥测试流上基于预承诺物理上界 $S_t = 1 + \lambda \Delta C_{\max, t}$ 运行单侧投注超鞅 `BettingLowerCS`（Waudby-Smith & Ramdas, 2024），通过 $\delta_t = \delta / (t(t+1))$ 控制跨轮族错误率 $\mathrm{FWER} \le \delta$，采用 `Shadow-then-Promote` 策略在达到认证阈值后切换上线。

**核心主张（来自摘要、引言与结论）：**
- **主张 1（锁死与执行前瓶颈）：** 续训 RL 存在 $\Omega(1/\pi_0)$ 逃逸壁垒（7B Conductor 仅 6.97% 采纳率，9B Dr.GRPO 在 12 步消耗 601 次调用遇 429 限流）；执行前路由器在旗舰模型上 OOF AUROC 仅 0.58–0.64，高成本比下退化并向陷阱端点泄漏流量。
- **主张 2（跨家族同行验证正交增益）：** 1-token 非作者本地同行检查无需新增模型或训练验证器，注入与作者遥测正交的错误信号（$p < 5\times 10^{-10}$），提升失败检测 AUROC（$0.7305 \to 0.7623$–$0.7688, p \le 0.022$）并在每个固定 $\theta$ 上击败纯遥测与自验证级联。
- **主张 3（跨前沿实证优势）：** 锁定 `Auto-Mode` 在 5 种子历史基准与 1,360 题（760 盲测）SHA-256 密封基准上，在 Hetero/Equal/Token 三种定价前沿击败全部 8 个 `DeOrch-Multi` 变体、`Cascade Routing` 和 `Supervised Pre-Exec`，在 $\lambda=0.002$ 达 67.37% @ 8.49（多步计划相对 `Single-glm-5.4` 提升 +6.97 pp）。
- **主张 4（零退化与陷阱防御）：** 在纯陷阱/混合场景（S2/S3）保持 0.00% 陷阱路由，在锁后静默退化（Exp 2b）和三轮顺序演化（S4）中提供随时有效非退化保障。

## 5. 主要优势 / Strengths

1. **跨家族 1-token 本地同行验证的“正交误差信号”洞见扎实且机制清晰（§3.2, §5.6, Fig. 3b, Table 4, Table 11）。** 论文不仅提出复用既有本地异构模型做零解码 1-token prefill 校验（$c_{\text{ver}}=0.0302$ RTT），还从机制上诊断出为何自验证（`Self-Verify` 独立 AUROC 0.7178 高于 `2-Peer` 0.7095）融合后反而不如跨家族同行：自验证与作者遥测 `z_tier` 高度共线（$r=0.426$），而跨家族同行冗余更低（$r=0.156/0.326$），对 `Tier1+2` 残差提供强正交信号（偏相关 $r=0.224, p<5\times 10^{-10}$）。更重要的是，作者主动补做了严格对称 15d 能力头和固定阈值 $\theta \in \{0, 0.02, 0.04, 0.06, 0.10\}$ 消融（Table 11），排除了验证集阈值锁定抖动和特征维度不对称的混淆因素。
2. **反泄漏实验纪律与敏感度审计远高于同类路由论文平均水准（§5.1, §5.3, §5.6, Appendix D, F）。** 论文构建了与历史评测/SFT/RL 数据严格零 ID 与 NFKC 文本重叠的 1,360 题前瞻面板，在 Linux 断网命名空间（`unshare --net`）下完成 SHA-256 策略锁定与一次性盲测（6,064/6,064 调用零传输错误）；并补充了 200 次盲测流排列审计、200 次 $\mathcal{D}_{\text{val}}$ 分层重采样方差测试、覆盖计算受限预填充 token 比（最高 $c_{\text{ver}}=0.4492$，14.9 倍于 RTT 比）的三定价敏感度扫描（Table 10），以及完整公开 21 格无筛选扫描表（Table 5）与后验诊断（Table 6）。
3. **命题 2 与定理 1 的数学推导及物理界构造严谨无误（§4, Appendix A.2–A.3, F）。** Proposition 2 通过条件期望塔性质将随机 token 成本严格纳入 EVOI 与沉没成本边界 $\delta_{\text{loc}}(x) \in [0, \lambda c_{\text{loc}}(a_K)]$，精准解释了高 $\lambda$ 下常数旁路占优的经验相变；Theorem 1 结合硬输出 token 上限预承诺物理界 $S_t$（经逐项核算 `15.060404`、`5.060404`、`4.060404`、`81.959924` 均精确到小数点后 6 位），且单侧投注超鞅 $M_{t,n}(m)$ 经检验关于 $m \in [0,1]$ 严格单调非增，保证下界反演合法有效。
4. **陷阱端点鲁棒性与历史高成本比区间的稳健表现（§5.4–§5.5, Table 2, Table 3, Fig. 4a）。** 在 5 种子 985 题历史基准上，Graft 在全部 5 个工作点优于全部 8 个 `DeOrch` 变体，尤其在 $\kappa \in \{10, 20\}$ 时避免了 `DeOrch` 全部 8 个变体均跌破 `Base` 的退化；在 S2/S3 静态陷阱场景中保持 0.00%（0/760）陷阱误路由，显著优于 `DeOrch`（0.13%–13.55%）。
5. **科学写作坦诚度高（§5.3, §6, Impact Statement, Appendix F）。** 作者在正文中明确披露非显著 $p$ 值、密封策略 13/18 输给 `Best Last-New`、S4 第 3 轮 `HOLD`、3.3k 功效样本需求、MuSiQue 上 47 次 GLM 内容过滤及 `Devstral-24B` 分词器 regex 提示，为审稿人准确评估边界提供了极佳透明度。

## 6. 主要问题与严重程度 / Major Concerns

### C001: 主密封基准上的统计显著性薄弱、高频输给常数基线 `Best Last-New` 且核心陈述存在基线混用 (P0)

- **Type / 类型:** `unsupported_claim`
- **Severity / 严重程度:** `major`
- **Location / 位置:** Abstract (`main.tex` L67); Introduction (`01_intro.tex` L23–24); Section 5.3 (`05_experiments.tex` L67–76); Section 6 (`06_discussion.tex` L6); Table 1, Table 5, Table 6, Table 8.
- **Evidence / 证据:**
  1. **主基准统计显著性与工作点败绩：** 在首要 760 题密封盲测（S1）中，Hetero nAUACC 上 `Graft (Auto-Mode)`（`0.6471`）相对 `DeOrch CA Tuned`（`0.6416`, $p=.371$）、`Best Last-New`（`0.6414`, $p=.310$）与 `Cascade Routing (Tier1+2)`（`0.6342`, $p=.089$）**均不具统计显著性**；Token nAUACC 上密封 `Auto-Mode`（`0.6517`）**低于** `Best Last-New`（`0.6578`, $p=.443$）且相对 `DeOrch`（`0.6506`, $p=.742$）仅差 `+0.0011`（§5.3 L67）。在 Quality-First（$\lambda=0.002$）上，`Auto-Mode` 相对 `Single-glm-5.4`（$p=.209$）、`DeOrch`（$p=.227$）和 `Last-glm-5.4`（$p=.240$）均为非显著点增益；在 Balanced Primary（$\lambda=0.01$）上，`Auto-Mode`（`0.5748`）**输给**零同行验证开销的 `Cascade Routing (Tier1+2)`（`0.5849`，Table 1）且相对 `DeOrch`（`0.5577`）仍不显著（$p=.202$）。在全部 18 个非零 $\lambda$ 单元格（Table 5）中，零验证、零路由的极简验证切换常数臂 `Best Last-New` 在 **13/18 个单元格击败密封 `Graft Auto`**，并在 Token $\lambda \ge 0.015$ 领先 `0.060`–`0.084` 效用（Graft 全部退回 `Base`）。
  2. **已证实的基线混用错误：** Abstract（`main.tex` L67）声称 `+6.97 pp on multi-step plans at \lambda=0.002 vs. Single-glm-5.4: +6.67 pp prefix, +0.30 pp routing, -20.7% total cost`（引言 L23 与结论 L6 重复）。但核对 Table 1 与 Table 8 可证实：`-20.7%` 是全集（$n=760$）相对 **`Last-glm-5.4`** 的成本降幅（`8.49` vs. `10.71`），全集相对 `Single-glm-5.4`（`10.00`）的成本降幅仅为 **`-15.1%`**（如 Fig. 2a 所示），而在多步计划（$K \ge 2$）上 `Graft (Cascade)` 的成本（`11.5`）实际上比 `Single-glm-5.4`（`10.0`）**高出 `+15.0%`**！将不同基线与不同子集的指标拼接在同一括号内构成明确的数值归因错误。
  3. **未标注后验状态的 Token 修复数字：** 引言 L24 直接引用 `fix Token tail fallback via length prediction (nAUACC 0.6572; 0.6618 with bypass)` 作为核心实证亮点，未注明这两项均属于盲测开封后的**后验诊断（post-lock diagnostics）**（Table 6），违背前文强调的“SHA-256 密封盲测一次锁定”承诺；而且即便在后验 Table 6 中，`Auto+Byp (Mean)` 在 $\lambda=0.020$ 仍出现 **低于 `Base` 的效用退化**（`.4767` vs. `.4801`），在 $\lambda=0.030$ 仍坍塌至 `Base`（`.4570` vs. `Best Last-New` `.5172`）。
- **Countercheck / 反证复核:** 完整核查了 Section 5.3（L67–76）、Table 2（5 种子历史基准）、200 次 $\mathcal{D}_{\text{val}}$ 重采样统计及 Section 6。作者确实在 Section 5.3 坦诚列出了非显著 $p$ 值与 13/18 败绩，且在 Equal 定价 nAUACC（$p \le 0.016$）与 5 种子历史基准（5/5 胜出）中确有显著优势；200 次 $\mathcal{D}_{\text{val}}$ 重采样也显示 `Auto-Mode` 具有更低的验证方差。然而，这些正向证据并不足以抵消主密封 Hetero/Token 基准的非显著性、13/18 输给常数臂及摘要基线混用问题，因此该担忧在精准限定范围后完全成立。
- **Judgment / 判断:** 在 ICML 审稿标准下，主推的密封统一策略在多数成本工作点输给简单常数基线、在主均衡工作点输给零验证基线、在主异构定价前沿缺乏统计显著性，叠加摘要中的成本基线误归因与后验修复未标明，严重削弱核心实证主张的可信度。
- **Criterion / 维度:** `Evidence / 证据`, `Clarity / 清晰度`, `Soundness / 正确性`
- **Resolution / 解决或改判条件:** (1) 立即修正摘要、引言与结论中 `-20.7%` 的基线归属（明确区分相对 `Single-glm-5.4` 全集 `-15.1%` / 多步 `+15.0%` 与相对 `Last-glm-5.4` 全集 `-20.7%`），并在引言中明确将 `0.6572`/`0.6618` 标为后验诊断；(2) 将均值/长度预测与纯 `Bypass` 臂纳入统一预承诺版本，在**新的真正未开封盲测面板**（或跨多随机划分）上验证其是否能消除 Token $\lambda=0.020$ 退化并稳定击败 `Best Last-New` 与 `DeOrch`。
- **Status / 状态:** `unresolved`

### C002: 与最强近期基线 `Cascade Routing` 的对比不完整且特征不对称，且缺少离线 SFT/LoRA 与预热 RL 对照 (P0)

- **Type / 类型:** `unsupported_claim`
- **Severity / 严重程度:** `major`
- **Location / 位置:** Section 2 (`02_related.tex` L8); Section 3.1 (`03_method.tex` L12); Section 5.1–5.3 (`05_experiments.tex` L52, L57–59, L67–76); Table 1, Table 2, Table 5, Table 10; Appendix F (`appendix.tex` L324).
- **Evidence / 证据:**
  1. **`Cascade Routing` 对比缺席关键表格且存在信号混淆：** 在 Table 1 中，`Cascade Routing (Tier1+2)`（Dekoninck et al., 2025，零同行验证开销）在 Balanced Primary（$\lambda=0.01$）达到 **`0.5849`**，击败包括 `Auto-Mode`（`0.5748`）、`Cascade`（`0.5670`）和 `Hybrid`（`0.5795`）在内的所有 Graft 变体；在同一 `Tier1+2` 估计器下，`Cascade Routing` 在 Hetero nAUACC 上也高于 `Graft-Tier1+2`（`0.6342` vs. `0.6313`）。然而，`Cascade Routing` 却完全未出现在 **Table 5（21 格扫描）**、**Table 10（高 $c_{\text{ver}}$ 扫描）**、**Table 2（5 种子历史基准）**、**Table 3（安全性实验）**、**Table 8（深度分层）** 和 **Figure 2（帕累托曲线）** 中。尤其在 Table 10 中，当预填充验证费 $c_{\text{ver}}$ 升至 `0.4492` 时，作者仅将 Graft（Hetero $\lambda=0.01$ 降至 `0.5674`–`0.5676`）与 `DeOrch CA`（`0.5577`）对比，却遗漏了零验证费且已稳定在 `0.5849` 的 `Cascade Routing (Tier1+2)`！更重要的是，Dekoninck et al. (2025) 的方法本身与质量估计器正交，但论文从未评测 **`Cascade Routing + Fusion-2Peer`**，导致无法判断 Graft 的 nAUACC 增益究竟来自 1-token 同行验证信号，还是来自 Graft 自身的三动作路由策略（Eqs. 4–6）。
  2. **动机对比的基线薄弱或不对称：** 论文将“续训 RL 锁死”和“离线 SFT/LoRA 局限”作为核心立论（§1, §3.1, §5.2），但续训锁死实验（6.97% 采纳率）仅在未做 logit 偏置预热或熵探索激励的 **7B Conductor** 上进行（并非主实验的 9B 模型），9B Dr.GRPO 仅跑 12 步就因 HTTP 429 限流中止；在相同 400 条离线反事实数据 $\mathcal{D}_{\text{train}}$ 上零额外 API 成本即可执行的**离线 SFT/LoRA** 从未被实证对比；而 Table 1 中的 `Supervised Pre-Exec`（`0.5580`）是在 390 维高维特征上以 400 样本直接克隆离散 `argmax` 的弱基线（甚至比 `Random Cascade` `0.6251` 低 6.7 个百分点，比作者自己的 `Static Pre-Exec` `0.6304` 低 7.2 个百分点）。
- **Countercheck / 反证复核:** 核查了 Section 6（Limitations）与 Appendix F（L324）。作者在 Limitations 中坦承 logit 预热 RL 与 GPU LoRA/SFT+`BettingLowerCS` 留待未来工作，并在 §5.2 诚实说明 9B Dr.GRPO 中止源于 API 限流脆弱性。但该坦承无法弥补 Table 5、Table 10 遗漏 `Cascade Routing` 以及缺乏同估计器控制实验（`Cascade Routing + Fusion-2Peer`）所造成的核心归因漏洞。
- **Judgment / 判断:** 缺少同估计器对照 `Cascade Routing + Fusion-2Peer` 且在最不利于高 $c_{\text{ver}}$ 的 Table 10 中省略 `Cascade Routing (Tier1+2)`，使审稿人无法确认 Graft 的路由算法相对 ICML 2025 既有统一级联路由框架的增量价值；同时过弱的 `Supervised Pre-Exec` 削弱了对“执行前监督路由”类别的普遍性结论。
- **Criterion / 维度:** `Evidence / 证据`, `Soundness / 正确性`, `Novelty / 新颖性`
- **Resolution / 解决或改判条件:** (1) 在 Table 5、Table 10、Table 2 和 Figure 2 中补全 `Cascade Routing (Tier1+2)`；(2) 增加核心控制臂 **`Cascade Routing + Fusion-2Peer`**，剥离“同行验证估计器”与“路由算法”各自贡献；(3) 在 400 条反事实轨迹上补充至少一个合理的执行前强基线（例如低维/PCA 正则化或离线 SFT/LoRA，或在 logit 预热/熵正则下验证 RL 逃逸与工作流漂移代价）。
- **Status / 状态:** `unresolved`

### C003: 实验范围局限于单一 9B 编排器与单一 3 家族池，且 61.7% 任务为单步（$K=1$），多步编排上的路由净增益微乎其微 (P1)

- **Type / 类型:** `unsupported_claim`
- **Severity / 严重程度:** `major`
- **Location / 位置:** Section 1 (`01_intro.tex` L6, L14–20); Section 5.1 (`05_experiments.tex` L43–48); Section 5.3 (`05_experiments.tex` L68); Section 5.4 (`05_experiments.tex` L83); Section 6 (`06_discussion.tex` L4); Appendix C (`appendix.tex` L159–182, Table 8).
- **Evidence / 证据:**
  1. **单一编排器与单一模型池：** 主实验 S1–S4 与历史 985 题基准全部共享同一个编排器（`Conductor 9B`）、同一个 3 家族本地池（`Devstral-24B`/`Gemma-27B`/`Qwen3-32B`）和同一组 4 个基准数据集；甚至历史基准新增的唯一专家（`glm-5.3-flash`）亦已包含在 S1 中。未测试第二类编排器架构（如 Fugu、Router-R1 或其他规模/训练轨迹的 Conductor）、未测试少于 3 家族或同质本地池（此时跨家族同行验证的前提不成立）。
  2. **绝大多数样本实为单步任务，多步任务上的路由贡献极小：** Appendix C（L160）显示 760 题盲测中 `K=0` 占 4 题、**`K=1` 占 469 题（61.7%）**、`K>=2` 仅占 287 题（37.8%，几乎全是 `K=3` 的 283 题）。在 `K=1` 子集上，所谓“冻结多步编排器适配”完全退化为单轮 LLM 级联路由（且 Table 8 显示 $\lambda=0.002$ 时 `Single-glm-5.4` 效用 `0.6750` 高于 `Graft Cascade` `0.6688` 和 `Graft Hybrid` `0.6492`）。而在真正体现多步编排价值的 `K>=2` 子集（$n=287$）上，Table 8 显示：$\lambda=0.002$ 时 `Last-glm-5.4` 精度 `66.6%`（$191/287$）已获取相对 `Single-glm-5.4`（`59.9%`, $172/287$）的 19/20 题增益，`Graft (Cascade)`（`66.9%`, $192/287$）在精度上**仅比无路由的 `Last-glm-5.4` 多对 1 题**（成本从 `12.0` 微降至 `11.5`，效用 `+0.0046`）；而在 $\lambda=0.01$ 时，无路由的 `Last-glm-5.4`（`0.5453`）**直接击败** `Graft (Cascade)`（`0.5238`）和 `Graft (Hybrid)`（`0.5405`）！
  3. **末端步骤假设的结构限制：** 仅替换 step $K$ 无法纠正步骤 $1\dots K-1$ 的上游推理或规划错误（例如 `K>=2` 上 `Base` 仅 48.1% 精度），也限制了 DeOrch 等需要全计划重分配的方法发挥优势。
- **Countercheck / 反证复核:** 核查了 Table 8 与 Section 6（Limitations）。作者主动报告了 $K=1$ vs. $K \ge 2$ 分层结果并在局限性中列明了单一编排器、61.7% $K=1$ 和仅末端路由的边界。诚实披露值得肯定，但对于以“通用 LLM 编排器演进适配”为题的 ICML 投稿，实证广度不足与多步核心场景下路由净收益极薄仍是制约意义与证据得分的实质短板。
- **Judgment / 判断:** 论文的核心多步编排收益主要源于“保留现有 Conductor 前缀本身”（即 `Last-glm-5.4` 即可获得），而非 Graft 的残差路由算法；在单一编排器/单一异构本地池设定下，向更广泛多步编排系统泛化的证据不足。
- **Criterion / 维度:** `Evidence / 证据`, `Significance / 意义`
- **Resolution / 解决或改判条件:** 至少在以下两方面之一补充实质证据：(1) 扩展至第二个不同编排器或不同本地模型池（含 2 家族或更深 $K \ge 2$ 占主导的复杂多步基准，如 SWE/多步工具推理），验证方法在多步主导工作负载下的路由净增益；(2) 若保持当前设定，应相应收缩标题与引言中的通用编排宣称，将其精确定位为“浅层/末端步骤冻结前缀与跨家族执行期验证”。
- **Status / 状态:** `unresolved`

### C004: 随时有效认证门控在真实升级规模下样本效率过低，且未摊销总效用大幅落后于未认证基线 (P1)

- **Type / 类型:** `unsupported_claim`
- **Severity / 严重程度:** `major`
- **Location / 位置:** Abstract (`main.tex` L66–67); Section 1 (`01_intro.tex` L19, L25); Section 3.4 (`03_method.tex` L64); Section 5.3 & 5.5 (`05_experiments.tex` L73, L108–110); Table 1, Table 3, Figure 4(b); Appendix F (`appendix.tex` L327).
- **Evidence / 证据:**
  1. **Exp 1 中 `Shadow-then-Promote` 总效用严重折损：** Table 1 显示在 Balanced Primary（$\lambda=0.01$）上，认证门控直到 $n_{\text{stop}}=353$（全集 760 题的 46.4%）才放行上线；在影子期系统对外服务较弱的 `Base`，同时仍支付 `g` 的全额商业 API 调用费，导致**总效用从 `0.5748` 跌至 `0.5314`**（总成本 `4.49`，精度仅 `57.63%`），落后于 `Single-glm-5.4`（`0.5566`）、`Last-glm-5.4`（`0.5600`）、`DeOrch`（`0.5577`）、`Static Pre-Exec`（`0.5482`）、`Random Cascade`（`0.5395`）和 `Cascade Routing`（`0.5849`），全前沿 nAUACC 也由 `0.6471` 跌至 `0.6330`。
  2. **多轮顺序演化（S4）未能认证核心旗舰升级且功效门槛极高：** 在 Exp 3（S4，三轮每轮 253–254 题）中，第 3 轮引入 `glm-5.4` 与 `deepseek-v4-pro` 尽管带来正增益（$\Delta U = +0.0216$ 于 $\lambda=0.005$；$+0.0052$ 于 $\lambda=0.010$），却在两个 $\lambda$ 下均被 `HOLD`（未能部署）。附录 F（L327）的功效重采样明确显示：对于非常现实的 $\Delta U = +0.02$ 升级增益，在 $\delta=0.05$ 下需要中位数 **1,684**（80% 功效 **3,411**）条样本，到第 3 轮（$\delta_3=0.0042$）更需要中位数 **3,352**（80% 功效 **6,527**）条**带精确在线真值奖励 $R \in \{0,1\}$** 的生产样本！且一旦模型池历经 $t$ 轮升级，调和级数分配 $\delta_t = \delta/(t(t+1))$ 会持续加剧后续升级的停滞。
  3. **路由器无关性与流顺序高方差：** Exp 2b（Table 3）表明 `BettingLowerCS` 对 `DeOrch` 与 `Graft` 均可实现 0.00% 退化拦截，属于完全外挂的路由器无关组件；同时单种子 $n_{\text{stop}}$ 方差巨大（同一 `flash` 模型在 S4-R1 的 $\delta_1=0.025$ 下仅 160 步通过，而在 Exp 2b 宽松两倍的 $\delta=0.05$ 下却需 514 步），使 Exp 2b 中 `316` vs. `353`、`514` vs. `620` 的单序列加速宣称缺乏多排列统计检验支持。
- **Countercheck / 反证复核:** 核查了 Section 5.3（200 次盲测流排列审计）、Section 6（Limitations）和 Appendix F（L327）。作者在 S1 上确实做了 200 次流排列（`Auto-Mode` 100% 通过、中位数 $n_{\text{stop}}=164$，优于 `DeOrch` 74.5% 通过、中位数 `426`），也诚实披露了 $N \gg n_{\text{stop}}$ 摊销前提、3.3k 功效需求及需要精确奖励 $R$。但这些约束在摘要与引言中几乎不可见，使系统在真实短周期升级或非自动可验证任务上的实用价值被高估。
- **Judgment / 判断:** 认证框架的统计保证成立，但在常见升级幅度（$\Delta U \approx +0.01$–$+0.02$）与多轮场景下过于保守，需要数千条带真值标注的影子查询才能放行，实测中直接阻塞了 S4 第 3 轮旗舰升级并显著拉低有限样本总效用。
- **Criterion / 维度:** `Significance / 意义`, `Evidence / 证据`
- **Resolution / 解决或改判条件:** (1) 在 Exp 2b 补充 200 次流排列的 $n_{\text{stop}}$ 分布对比以验证相对 `DeOrch+BCS` 认证加速的稳健性；(2) 讨论并实证评估更实用的误差预算策略（如非单调/滑动窗口 FWER 或允许小幅可容忍退化容差 $\epsilon > 0$ 的非劣效检验），并在摘要/引言中如实限定认证模块依赖可观测真值奖励与长流摊销（$N \gg n_{\text{stop}}$）。
- **Status / 状态:** `unresolved`

### C005: Proposition 1 等式 (7) 中“固定竞争 logits”假设与 GRPO 恒等零和更新 $\sum_v \Delta z_v \equiv 0$ 存在数学矛盾 (P1)

- **Type / 类型:** `confirmed_flaw`
- **Severity / 严重程度:** `major`
- **Location / 位置:** Section 4, Proposition 1 (`04_theory.tex` L6–16, Eq. 7); Appendix A.1 (`appendix.tex` L4–23).
- **Evidence / 证据:**
  在 Appendix A.1（L6–14）中，作者正确推导出未裁剪组平均 GRPO 对任意 worker $v$ 的 logit 更新为 $\Delta z_v = \frac{\eta}{G}\sum_{i=1}^G \hat A_i \mathbb{I}[a_i=v]\mathbb{I}[E_{\text{var}}]$，因组内标准化满足 $\sum_{i=1}^G \hat A_i = 0$，故有 $\mathbb{E}[\Delta z_D] = \eta \pi(D) q_D(\pi) \bar A(D; \pi)$。然而随后作者假定“在收敛的既有静止点附近，竞争既有 worker 的 logits 净漂移可忽略并保持固定（competing logits fixed）”，直接套用单变量导数 $\mathrm{d}\pi(D)/\mathrm{d}z_D = \pi(D)(1-\pi(D))$，宣称精确等式：
  $$\frac{\mathrm{d}\pi(D)}{\mathrm{d}s} = \eta\, q_D(\pi)\, \bar A(D; \pi)\, \pi(D)^2(1-\pi(D)) \quad \text{(Eq. 7)}.$$
  **反证推导：** 在 GRPO 更新下，对全部 worker 求和满足精确恒等式：
  $$\sum_{v} \Delta z_v = \frac{\eta}{G}\sum_{i=1}^G \hat A_i \left(\sum_v \mathbb{I}[a_i=v]\right)\mathbb{I}[E_{\text{var}}] = \frac{\eta}{G}\sum_{i=1}^G \hat A_i \mathbb{I}[E_{\text{var}}] \equiv 0.$$
  因此只要 $\mathbb{E}[\Delta z_D] > 0$，竞争 logits 的期望漂移之和必为 $\sum_{w \neq D}\mathbb{E}[\Delta z_w] = -\mathbb{E}[\Delta z_D]$，与 $\mathbb{E}[\Delta z_D]$ **完全同阶**，绝非可忽略！例如在单一主导既有模型 $w^*$ 占据 $\pi(w^*) \approx 1-\pi(D)$ 时（如 §5.2 实测 99% 锁死在 `Gemma-27B`），有 $\mathbb{E}[\Delta z_{w^*}] \approx -\mathbb{E}[\Delta z_D]$，完整的 softmax 链式法则 $\dot\pi(D) = \pi(D)\big(\dot z_D - \sum_v \pi(v)\dot z_v\big)$ 实际给出：
  $$\frac{\mathrm{d}\pi(D)}{\mathrm{d}s} = \pi(D)(1-\pi(D))(\dot z_D - \dot z_{w^*}) \approx 2\,\eta\, q_D(\pi)\,\bar A(D;\pi)\,\pi(D)^2(1-\pi(D)),$$
  即真实漂移系数为 Eq. (7) 的 **2 倍**！因此 Eq. (7) 的第一行等号在真实 GRPO 动态下不成立（除非人为冻结所有竞争 logits，这不再是 GRPO）；此外，将静止点局部假设直接积分到任意常数 $\pi_{\text{target}} \in (\pi_0(D), 1)$ 也忽略了 $\pi(D)$ 增大后竞争 logits 的非局部耦合，且表格型 SGD 忽略了真实 Conductor 所使用的 AdamW、KL 惩罚和序列级自回归生成。
- **Countercheck / 反证复核:** 逐行复核了 `04_theory.tex` L8–18 和 `appendix.tex` L6–22。作者在正文 L18 确实补充说明了 AdamW 与竞争 logits 移动时的零梯度概率 $(1-\pi(D))^G$，且经核验：只要去掉“竞争 logits 固定”的矛盾假设，利用既有静止点在不含 $D$ 组上的零漂移与含 $D$ 组上 $\sum_{w \neq D} \Delta z_w = -\Delta z_D$，可推得上界 $\frac{\mathrm{d}\pi(D)}{\mathrm{d}s} \le 2\eta q_{\max} A_{\max}\pi(D)^2(1-\pi(D))$，从而 $\Omega((\eta q_{\max} A_{\max}\pi_0(D))^{-1})$ 的渐近逃逸时间下界依然成立。因此该缺陷不是致命性推翻，而是主命题核心等式中可证实且易修复的数学不自洽。
- **Judgment / 判断:** ICML 理论命题中的核心等式（Eq. 7）包含与所分析算法（GRPO）自身更新恒等式矛盾的假设，必须修正等式与证明推导，才能确保理论严谨性。
- **Criterion / 维度:** `Soundness / 正确性`
- **Resolution / 解决或改判条件:** 删去“competing logits fixed”的矛盾假设与 Eq. (7) 的第一行等号，改用完整 softmax 雅可比 $\dot\pi(D) = \pi(D)(\dot z_D - \sum_v \pi(v)\dot z_v)$ 结合 $\sum_v \Delta z_v \equiv 0$ 给出精确因子 2 的微分不等式 $\dot\pi(D) \le 2\eta q_{\max}A_{\max}\pi(D)^2(1-\pi(D))$（并明确将积分终点限定在局部区间 $\pi_{\text{target}} \le \pi_{\text{loc}}$ 或说明对任意常数 $\pi_{\text{target}}$ 通过先到达局部常数 $\epsilon$ 即可得到同一 $\Omega(1/\pi_0)$ 下界）。
- **Status / 状态:** `unresolved`

### C006: 验证消融与模式选择的内部张力：`1Peer` vs. `2Peer`、`15d` vs. 默认 `18d`、`Hybrid` 弱于 `Cascade` 以及缺少固定 $\theta$ 盲测显著性检验 (P1)

- **Type / 类型:** `clarification`
- **Severity / 严重程度:** `major`
- **Location / 位置:** Section 3.2–3.3 (`03_method.tex` L29–31, L53–59); Section 5.3 & 5.6 (`05_experiments.tex` L73, L180–183); Table 1, Table 4, Table 5, Table 11.
- **Evidence / 证据:**
  1. **跨家族 vs. 自验证的盲测统计检验缺口：** 在 Exp 4 中，`Fusion-1Peer`/`Fusion-2Peer` 相对 `Fusion-SelfVerify` 的原始 AUROC 差异**不具统计显著性**（$p \ge 0.286$，§5.6 L181），且 `Fusion-SelfVerify` 的温度缩放校准误差更优（`TS-ECE 0.056` vs. `0.058/0.060`，Table 4）。Table 11 底部在严格对称 15d 固定 $\theta$ 扫描中展示 `Fusion-1Peer/2Peer` 在全部 5 个 $\theta$ 上优于 `Fusion-SelfVerify`，但正文仅报告了 $\theta=0.06$ 时相对 `Tier1+2` 的盲测 $p=0.031$，**未报告固定 $\theta$ 下相对 `Fusion-SelfVerify (15d)` 的盲测配对检验 $p$ 值**；所报告的“200 次 $\mathcal{D}_{\text{val}}$ 重采样 100% 胜率”仅衡量固定盲测集上的验证超参稳定性，**不等价于跨测试样本的统计显著性**！且 $\lambda=0.01$ 的固定 $\theta$ 分项数据未在 Table 11 列出。
  2. **默认 `Fusion-2Peer (18d)` 的设计选择未得到自身消融支持：** Table 4 与 Table 11 显示：(a) `Fusion-1Peer (15d)` 仅需 **1 次**同行检查（验证开销减半），却达到更高 AUROC（`0.7688` vs. `0.7623`）并在 $\lambda=0.002$ 全部 5 个固定 $\theta$ 上与 `Fusion-2Peer (15d)` 打平或略胜（`.6500/.6500/.6531/.6555/.6424` vs. `.6483/.6497/.6528/.6553/.6421`）；(b) 去掉 3 个额外同行特征的对称 `15d` 能力头在 $\lambda=0.01$ 上显著优于论文默认的 `18d`（`Fusion-2Peer`: `0.5758` vs. `0.5670`；`Fusion-1Peer`: `0.5690` vs. `0.5525`）。
  3. **`Hybrid` 1D-VOI 与 `Auto-Mode` 验证选择失灵：** 在 Table 1 中，`Graft (Hybrid)` 在全部三个定价前沿的 nAUACC 上均**低于**简单 `Graft (Cascade)`（`0.6410/0.6186/0.6468` vs. `0.6460/0.6202/0.6511`），原因可能在于 Eq. (6) 将 390 维 $X_{\text{pre}}$ 压成 1D $p_0$（混叠不同领域任务）且在 $\max(\cdot)$ 内部减去 $\theta$ 导致低估级联价值。此外，在 Table 5 中，`Auto-Mode` 在 $n=200$ 验证集上频繁选错模式（如 Hetero $\lambda=0.005/0.010/0.015$ 均漏选更优的 `Hybrid`，Equal $\lambda=0.010$ 漏选 `Cascade` `.6095` 而仅得 `.5962`，Token $\lambda=0.002$ 漏选 `Cascade` `.6529` 而仅得 `.6477`）。
- **Countercheck / 反证复核:** 核查了 Table 4、Table 11 与 Appendix E（Table 12）。正交残差相关（$p<5\times 10^{-10}$）和固定 $\theta$ 全点领先确为真实强信号，并非偶发；但 `Fusion-SelfVerify (15d)` 的固定 $\theta$ 盲测配对 $p$ 值缺失以及默认 `2Peer (18d)` 弱于 `1Peer/2Peer (15d)`、以及 `Hybrid` 弱于 `Cascade` 的内部张力均未被解释。
- **Judgment / 判断:** 这些内部消融张力指向方法设计尚不收敛（更简单、半开销的 `1Peer (15d)` 与纯 `Cascade` 往往优于默认的 `2Peer (18d)` 与 `Hybrid`），且关键的跨家族 vs. 自验证路由优势尚缺盲测样本维度的配对显著性检验。
- **Criterion / 维度:** `Soundness / 正确性`, `Evidence / 证据`
- **Resolution / 解决或改判条件:** (1) 补充固定 $\theta$ 下 `Fusion-1Peer/2Peer (15d)` 相对 `Fusion-SelfVerify (15d)` 在 $\lambda=0.002$ 与 $\lambda=0.01$ 的盲测配对 bootstrap $p$ 值，并将 $\lambda=0.01$ 固定 $\theta$ 结果收入 Table 11；(2) 明确解释为何选择 `2Peer (18d)` 而非开销减半、表现持平或更优的 `1Peer (15d)`/`2Peer (15d)`，并分析 Eq. (6) 中 1D-$p_0$ VOI 与内部减 $\theta$ 导致 `Hybrid` 落后于 `Cascade` 的原因。
- **Status / 状态:** `unresolved`

### C007: 若干关键实现细节与代码/补充材料缺失，影响独立复现 (P1)

- **Type / 类型:** `clarification`
- **Severity / 严重程度:** `major`
- **Location / 位置:** Section 3.2–3.3 (`03_method.tex` L29–31, L51–59); Section 5.3 (`05_experiments.tex` L76); Appendix B (`appendix.tex` L110); Appendix F (`appendix.tex` L300–342).
- **Evidence / 证据:** 逐项核对正文与附录 F 后，至少 6 项复现所必需的规范未给出：
  1. **特征定义不完整：** §3.3（L53）提及 390 维 $x_{\text{pre}}$ 由 384 维 MiniLM + **6 个计划特征**构成，§3.2（L31）提及 15 维 $\phi_{\text{cap}}$ 包含 **5 个工作流线索**，但附录 F（L312）仅列出了 `z_tier` 的 34 维及 7 个工作流线索，从未指明 6 个计划特征与 5 个工作流线索分别是哪几维。
  2. **`Fusion-1Peer` 的同行选择规则缺失：** 本地池有 2 个非作者同行模型，表 4 与表 11 中的 `Fusion-1Peer` 究竟如何从 2 个非作者中选出 1 个（随机、固定循环序、还是基于验证集排序）完全未说明；不同本地家族（`Devstral`/`Gemma`/`Qwen3`）校验能力与 log-odds 尺度差异超过 4 倍，该规则对结果有直接影响。
  3. **`Selective-Verify` 跳过验证时的能力头回退未说明：** §3.3（L51）规定当 $\hat p_{\text{tier}} \notin [w_L, w_H]$ 时跳过 2-peer 检查并“用 $\hat p_{\text{tier}}$ 代入 Eq. (4)”，但默认的 18 维能力头 $\hat p_m(\phi_{\text{cap}})$ 依赖 $\mathrm{logit}(\hat p_{\text{det}})$ 与 3 维同行统计量 `mean/min/max{logit(q_w)}`；未验证时究竟是切换至独立的 `Tier1+2` 15 维能力头还是对同行特征填零，未做说明。
  4. **前置模型与后验诊断组件规范缺失：** $p_0(x_{\text{pre}}), p_m^{\text{pre}}(x_{\text{pre}})$ 及其在 $\phi_{\text{cap}}$ 中的 logits 是否同样做嵌套 OOF 防泄漏未明写；Table 6 中 9 特征 log-token 岭回归（`Len-Pred`）的 9 个特征与 `Hybrid-v2` 的 10 维 VOI 特征均未定义。
  5. **4 条 $K=0$ 无效计划的路由与计费处理未说明：** 正文仅说明检测器在 $n=756$ 有效计划上评测、路由在 $n=760$ 上评测，未明确 $K=0$ 时各方法（`Base`、`Single-*`、`Last-*`、`Graft`）的奖励与成本计入规则。
  6. **匿名代码与 API 模型快照信息缺位：** 仅承诺“发表后开源”，审稿期无匿名代码仓库；未列明 `glm-5.3-flash`、`glm-5.4`、`deepseek-v4-pro` 的精确模型快照版本号、调用时间窗口与系统/编排器完整 prompt 模板。
- **Countercheck / 反证复核:** 已全文检索 `03_method.tex`、`05_experiments.tex` 与 `appendix.tex`（L296–342），确认上述 6 项细节均未出现在正文或附录任何位置。虽然稿件已给出 1-token 验证 prompt、34 维 `z_tier` 列表、L2-logistic 网格、DeOrch 超参及 6 位小数物理界 $S_t$（显著好于一般投稿），但上述 6 项空缺仍阻碍独立第三方精确复现 `Fusion-1Peer`、`Selective-Verify`、`Hybrid` 与 `Len-Pred`。
- **Judgment / 判断:** 方法本身轻量可复现，但因 8 页压缩与附录遗漏导致关键算法分支未完全定义，扣减可复核性维度评分。
- **Criterion / 维度:** `Reproducibility / 可复核性`, `Clarity / 清晰度`
- **Resolution / 解决或改判条件:** 在附录 F 增补一页规范表，逐一列出：(a) 6 个计划特征、5 个工作流线索、9 个长度回归特征和 10 维 VOI 特征清单；(b) `Fusion-1Peer` 选择规则与 `Selective-Verify` 未校验分支的能力头回退规则；(c) $K=0$ 处理规则与 API 快照版本；(d) 审稿阶段提供匿名代码与锁文件包。
- **Status / 状态:** `unresolved`

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C008: 正文与表格间的局部数值舍入、差值口径与标签不一致 (P2)

- **Type / 类型:** `confirmed_flaw`
- **Severity / 严重程度:** `minor`
- **Location / 位置:** Section 5.3 (`05_experiments.tex` L67–68); Table 1, Table 3, Table 8; Figure 4(b).
- **Evidence / 证据:**
  1. **多步子集精度拆分的整数口径不一致：** 在 $K \ge 2$（$n=287$）上，整数题数对应的单题精度步长为 $1/287 = 0.3484\%$（`19/287 = 6.62%`, `20/287 = 6.97%`），不存在能同时产生 `+6.67 pp`（前缀）和 `+0.30 pp`（路由）的整数题数差；该数值似乎是将 Table 8 中保留 1 位小数的 `66.6%` 直接与 2 位小数的 `59.93%`/`66.90%` 相减所得（`66.60 - 59.93 = 6.67`, `66.90 - 66.60 = 0.30`），准确整数拆分应为 `+6.62 pp`（19 题）+ `+0.35 pp`（1 题）。
  2. **Hetero nAUACC 差值与 Table 1 存在 0.0010–0.0013 偏差：** §5.3（L67）报告 Hetero nAUACC 相对 `Base`（`+.1219`）、`Single-glm-5.4`（`+.0301`）、`Last-glm-5.4`（`+.0265`）的增益，与 Table 1 对应点估计差值（`0.6471 - 0.5263 = .1208`、`0.6471 - 0.6180 = .0291`、`0.6471 - 0.6219 = .0252`）均差 `0.0010`–`0.0013`，而同一句话中其余比较（`Supervised` `.0891`、`Cascade Routing` `.0129`、`Best Last-New` `.0057`、`DeOrch` `.0056`）均与 Table 1 精确匹配到 `0.0001`，疑似前三项混用了 bootstrap 均值差（对应 `Graft Auto` bootstrap 均值 `0.6482`）而后四项使用了点估计差。
  3. **未标注的斜杠差值与口径差异：** §5.3（L68）写 `Cascade Routing (+.0473/+.0362, p=.0002)`，但 Table 1 未列出 `Cascade Routing (Self-Verify)`，读者无法直接对应 `+.0362` 的来源；Table 3（Exp 3）给出的是 253/254 轮内切片的 $\Delta U$（`+.078`/`+.069`），而 Figure 4(b) 绘制的是全集 760 题部署效用增量（`0.5817-0.5175 = +.0642`, `0.5601-0.5087 = +.0514`），Table 3 表注未注明其为轮内切片 $\Delta U$。
- **Countercheck / 反证复核:** `not needed`（已直接通过 Table 1、Table 3、Table 8 与 Figure 4(b) 原始数值做精确算术核验）。
- **Judgment / 判断:** 虽不改变主要定性趋势，但多处局部小数点/口径不一致会降低严谨审稿人对数据流水线一致性的信任。
- **Criterion / 维度:** `Clarity / 清晰度`, `Evidence / 证据`
- **Resolution / 解决或改判条件:** 统一使用精确原始比率计算多步拆分为 `+6.62 pp`（19/287）+ `+0.35 pp`（1/287）；统一 §5.3 L67 全部差值采用 Table 1 点估计差（或在括号说明 bootstrap 均值差）；补标 `+.0362` 对应 `Self-Verify` 并在 Table 3 表注写明 Exp 3 的 $\Delta U$ 为轮内切片值。
- **Status / 状态:** `unresolved`

### C009: 正文过度压缩导致的阅读阻力、高 $c_{\max}$ 对 nAUACC 的平台效应未说明以及局部笔误 (P2)

- **Type / 类型:** `clarification`
- **Severity / 严重程度:** `minor`
- **Location / 位置:** Section 1 (`01_intro.tex` L23); Section 5.3, 5.5, 5.6 (`05_experiments.tex` L67–76, L108–153, L180–183); Section 6 (`06_discussion.tex` L6); Appendix F (`appendix.tex` L313–317).
- **Evidence / 证据:**
  1. 为压入 8 页上限，§5.3、§5.5、§5.6 与 Table 3 出现极高密度的斜杠串联数字（如 `+.078/0.0`, `+.017/-.038`, `353/316(BLK)`, `.5816/.5777/.5785`），Table 3 列间距被压缩至 `1.15pt` 且两轮 S4 结果挤在同一行，阅读负担显著偏高。
  2. `01_intro.tex` L23 与 `06_discussion.tex` L6 出现重复加号笔误（`+6.67 pp prefix + +0.30 pp routing`、`+6.67 pp + +0.30 pp routing`）。
  3. Hetero 定价下 `c_max = 15.68` 由被严格支配的 `Last-ds-pro` 拉至右侧，导致 `Graft Auto` 最高精度点（`c = 8.49`）到 `15.68` 的 **51.7% 积分区间**为水平延伸平台，使 Hetero nAUACC 高度偏向低 $\lambda$ 最大精度而非中等成本区间；正文与附录未对这一度量特性做说明。
- **Countercheck / 反证复核:** `not needed`（直接检视 PDF 第 2、6、7、8 页及 nAUACC 积分公式核实）。
- **Judgment / 判断:** 影响审稿人流畅阅读与对 nAUACC 指标权重的准确理解，容易引发“过度堆砌数字”的负面观感。
- **Criterion / 维度:** `Clarity / 清晰度`
- **Resolution / 解决或改判条件:** 删去两处 `+ +` 笔误；拆分 Table 3 的 S4 为单轮一行并适当放宽列距（可通过精简重复总结句腾出空间）；在附录 F 简短说明 `c_max` 水平延拓对 Hetero nAUACC 权重的含义，或同时报告截断至 `c_max = 10.71`（最优单模型成本）的敏感度校验。
- **Status / 状态:** `unresolved`

### C010: LaTeX 排版与视觉细节瑕疵及 ICML 2027 正式模板待办 (P3)

- **Type / 类型:** `confirmed_flaw`
- **Severity / 严重程度:** `minor`
- **Location / 位置:** `main.tex` L12–13; `figures/fig2_pareto.tex` L160, L177; `figures/fig3_domains_and_ablation.tex` L124; `figures/fig1_overview.tex` L20, L59–66; `sections/appendix.tex` (PDF pp. 12–16).
- **Evidence / 证据:**
  1. **字面双连字符渲染错误：** Figure 2 标题（PDF 第 7 页 L345）中的 `\texttt{0.6202--0.6186}` 与 Figure 3 标题（PDF 第 8 页 L399）中的 `\texttt{0.7623--0.7688}` 因在等宽字体 `\texttt` 内使用 `--`，实际渲染为字面双短横 `--` 而非连字符 `–`。
  2. **附录表格跨节严重漂移：** PDF 第 12 页中属于 Appendix B 的 `Table 5` 漂移至 Appendix A.3（Theorem 1 证明）之前；第 13 页中属于 Appendix B 的 `Table 6` 插入 Appendix C 段落中间；第 15–16 页中属于 Appendix D/E 的 `Table 10`、`Table 11`、`Table 12` 全部漂移进 Appendix F 文本中间，严重打断附录阅读顺序。
  3. **图形细节与模板待办：** Figure 2(b) 中 `Last-5.4` 标注紧贴顶部边框线；Figure 1 中 `Incumbent Pool W_old` 单一节点内写 `Run \tau -> y_base, Tier1+2`，但上方虚线 `BYPASS` 箭头又进出该同一节点标注“skip $a_K$”，语义略微重载；正式投稿 ICML 2027 前需从 `icml2026.sty`/`icml2026.bst` 更新至 `icml2027` 套件并确认 AI Disclosure Statement 要求。
- **Countercheck / 反证复核:** `not needed`（直接目视检查 `main.pdf` 第 2、7、8、12、13、15、16 页渲染图与源码确认）。
- **Judgment / 判断:** 属于易修复的排版与模板工程瑕疵，但跨节漂移的附录表格和字面 `--` 会显得定稿打磨不够细致。
- **Criterion / 维度:** `Clarity / 清晰度`
- **Resolution / 解决或改判条件:** 将图注中 `\texttt{0.6202--0.6186}` 改为 `0.6202--0.6186`（移出 `\texttt` 或使用 `\texttt{0.6202}--\texttt{0.6186}`）；在附录各节之间加 `\FloatBarrier` 或 `\clearpage` 固定表格归属节；微调 Fig. 2(b) `Last-5.4` 坐标；待官方发布后切换至 `icml2027.sty`。
- **Status / 状态:** `unresolved`

### LaTeX 与格式审计 / LaTeX And Format Audit

```text
Format verdict: Pass with minor polish required (strict 8-page main body, unmodified icml2026.sty, double-blind clean; pending official icml2027.sty swap)
Blocking compliance issues: None for current pre-submission draft; must switch to icml2027.sty/bst and verify ICML 2027 AI Disclosure Statement before final submission.
LaTeX/source issues: Literal "--" rendered inside \texttt{...} in Fig. 2 & Fig. 3 captions; appendix floats (Tables 5, 6, 10, 11, 12) drift across section boundaries (use \FloatBarrier / \clearpage); double-plus typos ("+ +0.30 pp") in 01_intro.tex L23 and 06_discussion.tex L6.
Figure/table/caption issues: Table 3 is overly cramped (\tabcolsep=1.15pt, two S4 rounds merged per row); Table 3 Exp 3 caption omits that Delta-U is the in-round 253/254 slice (vs. Full-760 in Fig. 4b); Fig. 2(b) "Last-5.4" label touches top border; Fig. 1 slightly overloads the Incumbent Pool box for both full-tau and prefix-only Bypass paths.
Citation/reference issues: No missing citation keys or undefined refs detected in compiled PDF; bibliography follows icml2026.bst cleanly; all 28 references are formatted consistently.
Notation/equation issues: Eq. (7) mathematical assumption contradiction [C005]; missing feature definitions for x_pre (6 plan features), phi_cap (5 workflow cues), Len-Pred (9 features), and Hybrid-v2 (10d VOI) [C007]; c_loc(a_K) defined as expected local step-K cost in Prop. 2 while used as fixed scalar in Eq. (5).
Suggested checks or build command: Compiled main.pdf inspected directly (17 pages); after edits, recompile with pdflatex -> bibtex -> pdflatex x2 and verify main body remains <= 8 pages and zero overfull/float-order issues.
```

### 写作质量与风险评分 / Writing Quality & Risk Scorecard

> 注：下表依据 `writing-review-rubric.md` 评估沟通清晰度、格式规范与审稿人误解风险（满分 5.00，独立于第 12 节科学评分）。

| Writing Dimension | Weight | Score (1-5) | Confidence (1-5) | Evidence basis | Concrete repair |
| :--- | ---: | ---: | ---: | :--- | :--- |
| Storyline and motivation | 10 | 4 | 5 | §1–§2 清晰拆解“续训锁死”与“执行前信息瓶颈”并引出执行期验证 | 精简 §1 尾段堆砌数字，使问题—机制—证据节奏更舒展 |
| Contribution display | 10 | 3 | 5 | Abstract L67 与 §1 L23–24 混用 `-20.7%` 基线并省略 Token 修复后验标注 [C001] | 明确标注 `-15.1%` vs. `Single-glm-5.4`、`-20.7%` vs. `Last-glm-5.4` 及后验诊断标签 |
| Paragraph logic | 10 | 3 | 5 | §5.3、§5.5、§5.6 单段塞入过多斜杠统计量与嵌套括号 [C009] | 将每小节拆为独立主题短段或要点，避免超长压缩句 |
| Claim-evidence alignment | 12 | 3 | 5 | 摘要/引言强宣称与 Table 5（13/18 输给常数臂）、Table 1（$\lambda=.01$ 输给 Cascade Routing）及 S4-R3 `HOLD` 存在落差 [C001][C004] | 校准摘要/引言措辞至与 §5.3、§6 相同的实证边界 |
| Method readability | 9 | 3 | 5 | §3 缺少 6 个计划特征、`Fusion-1Peer` 选同行规则、`Selective-Verify` 回退头及 `Len-Pred`/`Hybrid-v2` 定义 [C007] | 在 §3 简要说明并在附录 F 补全完整特征与分支规范表 |
| Experiment narration | 9 | 3 | 5 | §5.3 L67–68 存在 0.0010–0.0013 nAUACC 差值口径偏差、未说明 `+.0362` 来源及 `+6.67/+0.30` 整数拆分不一致 [C008] | 逐项核对并统一至原始全精度点估计口径 |
| Related-work positioning | 8 | 4 | 4 | §2 全面涵盖 Conductor、Fugu、DeOrch、Router-R1、ICL-Router、AutoMix、Cascade Routing 与 betting CS | 更精确界定与 `Cascade Routing` 的关系并避免在缺同估计器对照下夸大路由算法差异 [C002] |
| Terminology and notation consistency | 8 | 3 | 5 | Table 3 轮内 $\Delta U$ 与 Fig. 4b 全集 $U$ 未显式区分；Eq. (7) 固定竞争 logits 与 GRPO 符号矛盾 [C005][C008] | 统一 $\Delta U_{\text{slice}}$ vs. $\Delta U_{\text{full}}$ 记号并修正 Eq. (7) |
| Prose discipline and voice | 10 | 4 | 5 | 整体克制客观、无空泛吹捧；存在 `+ +0.30 pp` 笔误与过密电报式表达 [C009] | 修正笔误并恢复自然学术连接词 |
| LaTeX and format discipline | 6 | 3 | 5 | 严守 8 页与匿名规则，但存在 `\texttt{--}` 字面渲染、附录表格跨节漂移与拥挤 Table 3 [C010] | 修正 `\texttt` 连字符、加 `\FloatBarrier`、扩宽 Table 3 |
| Reviewer-facing risk | 8 | 3 | 5 | 摘要基线误归因、Table 5/10 缺 `Cascade Routing` 及后验修复未标明均极易触发严厉审稿人扣分 [C001][C002] | 按第 14 节 P0 优先级优先消除上述三大显性雷区 |

- **Writing Score (assessed weight 100/100):** $(4\times 28 + 3\times 72)/100 = \mathbf{3.28 / 5.00}$
- **Writing Risk Band:** **moderate**

## 8. 新颖性与相关工作 / Novelty And Positioning

论文定位于“已训练 RL 多模型编排器在模型池演化下的零重训无退化适配”。从组件拆解看，核心机制多为对成熟思想的工程化融合，但在**复用既有非作者本地模型做 1-token prefill 跨家族验证以绕开作者遥测共线性**这一点上具有真实、实用且非显而易见的新颖洞见。整体新颖性评定为**中等偏上但非突破性（3/5）**。

| Work / source | What it already establishes | Overlap and remaining difference | Consequence / concern ID |
| --- | --- | --- | --- |
| **Cascade Routing** (Dekoninck et al., ICML 2025; `searched` + `supplied`) | 统一单模型查询的路由（Bypass）与级联（Cascade），建立最优决策理论框架，并指出质量估计器是核心瓶颈。 | **高度重叠：** Graft 的三动作（Keep/Bypass/Cascade）与 Prop. 2 是其向“冻结多步编排器末端残差 + 显式验证费 $c_{\text{ver}}$”的直接推广。**差异：** 引入跨家族 1-token 同行验证与 `BettingLowerCS`。但因缺少 `Cascade Routing + Fusion-2Peer` 对照且在 Table 5/10 省略 `Cascade Routing`，路由机制本身的独立新颖性/优势未被有效剥离。 | 直接影响 `Novelty` 与 `Evidence` 评估 [C002] |
| **DeOrch** (Wu & Lu, arXiv:2610.07556, 2026; `searched` + `supplied`) | 将多智能体任务规划与具体 worker 分配解耦，利用密度校正嵌入匹配与在线 Thompson Sampling 适应动态模型池而无需重训规划器。 | **重叠：** 同样解决动态模型池免重训编排。**差异：** DeOrch 属于执行前路由且无非退化统计认证；Graft 保留冻结 Conductor 前缀并引入执行期验证与认证。但评测中 DeOrch 被限制在 Graft 的冻结前缀末端空间（禁止其全流程重规划），且在 Hetero/Token 上差距不显著。 | 需公平界定对比边界 [C001][C002] |
| **Conductor / Fugu / Router-R1** (Nielsen et al., 2025; Tang et al., 2026; Zhang et al., NeurIPS 2025; `searched` + `supplied`) | RL 训练自然语言编排器（Conductor/Fugu）或以模型描述子实现多轮 RL 路由聚合（Router-R1）。 | **差异：** Graft 面向既有已部署的 ID 绑定型 RL 编排器（Conductor）做免 RL 残差嫁接；但未与 Router-R1 等基于描述子的动态编排范式或 logit 预热/离线 SFT 做跨范式对比，且仅在单一 Conductor 9B 上验证。 | 限制通用编排适配主张的广度 [C002][C003] |
| **P(True) & Self-Preference / AutoMix** (Kadavath et al., 2022; Panickssery et al., NeurIPS 2024; Aggarwal et al., NeurIPS 2024; `supplied`) | 1-token `P(True)` 置信度提取；LLM 评判器偏爱自身输出；AutoMix 采用多样本自验证 + POMDP 路由。 | **重叠：** 1-token log-odds 与自偏置动机均来自上述工作。**差异（本文亮点）：** 发现跨家族本地同行 1-token 检查与作者 `Tier1+2` 遥测具有强正交性（$r=0.16$–$0.33$ vs. $0.43$, 偏相关 $p<5\times 10^{-10}$），以极低 prefill 延迟实现零新模型验证。 | 构成论文最站得住脚的原创贡献，但需补齐固定 $\theta$ 相对 `Fusion-SelfVerify` 的盲测 $p$ 值 [C006] |
| **Waudby-Smith & Ramdas (JRSS-B 2024) & Mei et al. (ICML 2020) & Two-Stage L2D** (Mao et al., NeurIPS 2023; `searched` + `supplied`) | 可预测插件投注置信序列（Thm. 3, Eq. 26）；softmax 策略梯度慢收敛机制；多专家两阶段延迟决策（L2D）。 | **高度重叠：** Thm. 1 为 Thm. 3 结合物理上界与标准 $\delta/(t(t+1))$ 并集界的直接应用；Prop. 1 为 Mei et al. (2020) 向未裁剪 GRPO 的轻量移植。**差异：** 系统级整合至多轮模型池门控。 | 理论贡献属支撑性适配而非新统计理论；Prop. 1 等式存在局部数学矛盾 [C004][C005] |

## 9. 方法正确性与主张支撑 / Soundness And Claim Support

### 理论正确性逐项核查
- **Proposition 1（§4 Eq. 7 & Appendix A.1）：** 组内标准化消去基线项与期望步推导正确，但“competing logits fixed”假设与 GRPO 恒等零和更新 $\sum_v \Delta z_v \equiv 0$ 矛盾，使 Eq. (7) 等号漏掉最高 2 倍系数；修正后上界为 $\le 2\eta q_{\max} A_{\max}\pi(D)^2(1-\pi(D))$，渐近结论 $\Omega(1/\pi_0(D))$ 仍成立 [C005]。
- **Proposition 2（§4 Eqs. 8–10 & Appendix A.2）：** 完全严格无误。因 `Bypass` 与 `Cascade` 对同一专家 $m$ 均保留前缀 $1\dots K-1$ 替换第 $K$ 步（相同 $Y_m$），塔性质在随机 token 成本 $C_m$ 下亦成立，Jensen 不等式与 $\delta_{\text{loc}}(x) \in [0, \lambda c_{\text{loc}}(a_K)]$ 推导精确。唯一轻微实现落差在于 §3.3 Eq. (6) 用 1D $p_0$ 的 $k=48$ 近邻近似高维条件期望且在 $\max$ 内减 $\theta$，实证中导致 `Hybrid` 整体弱于 `Cascade` [C006]。
- **Theorem 1（§4 Eqs. 11–12 & Appendix A.3 & F）：** 证明严格正确。经独立复核：(a) 附录 F 中 6 组预承诺物理界 $S_t$ 全部满足精确代数核算（如 Hetero $\Delta C_{\max}=15+2\times 0.030202=15.060404$，Token $\Delta C_{\max}=6144\times 0.01333+0.060404=81.959924$）；(b) 可预测投注因子 $\eta_{t,i} \in [0, 1]$ 保证因子 $\ge 1/2 > 0$；(c) 下界反演函数 $M_{t,n}(m)=\prod_i (1+\min(\eta_{t,i}, c_{\text{cap}}/m)(z_{t,i}-m))$ 在 $m \in [0, 1]$ 上逐因子连续单调非增，故 $\sup$ 反演合法；(d) $\mathcal{H}_{0,t} \in \mathcal{F}_{t-1}$ 配合独立新流和 Ville 不等式确保自适应多轮 FWER $<\delta$。需注意理论仅保证平稳 i.i.d. 流上的**上线前非退化**（论文已诚实说明）。

### 核心主张—证据映射审计 / Claim-Evidence Audit

| Claim / location | Inspected support | Judgment | Consequence / concern ID |
| --- | --- | --- | --- |
| 续训 RL 存在严重锁死（6.97% 采纳率）与 API 预算脆弱（Abstract L65, §1 L8, §5.2 L58, Prop. 1） | 7B Conductor 50 步 GRPO 仅 6.97%（223/3,200）采纳；9B Dr.GRPO 12 步耗 601 次调用遇 HTTP 429；Prop. 1 推导。 | **weak / partial：** 7B 实验未测 logit 预热或熵探索；9B 仅因限流中止；Prop. 1 Eq. (7) 有系数矛盾。 | 需修正 Prop. 1 等式并弱化对“所有续训 RL”的泛化表述 [C002][C005] |
| 1-token 非作者同行验证与作者遥测正交，提升检测与级联路由（Abstract L66, §1 L17, §5.6, Table 4, Table 11） | 相关性 $r=0.156/0.326$ vs. $0.426$，残差偏相关 $r=0.224$（$p<5\times 10^{-10}$）；AUROC 相对 `Tier1+2` 显著提升（$p\le .022$）；对称 15d 固定 $\theta$ 全点胜出。 | **adequate / strong（带统计局部缺口）：** 正交机制成立，但相对 `Fusion-SelfVerify` 原始 AUROC 不显著（$p\ge .286$），缺固定 $\theta$ 相对 `Fusion-SelfVerify` 盲测 $p$ 值，且 `1Peer (15d)` 持平/优于默认 `2Peer (18d)`。 | 论文最强支撑项，补齐盲测 $p$ 值并解释 `2Peer (18d)` 选择即可更稳健 [C006] |
| 锁定 Graft 在 Hetero/Equal/Token 前沿击败全部 8 个 DeOrch、Cascade Routing 与监督路由（Abstract L67, §1 L23, Table 1, Table 5） | 5 种子历史基准 5/5 胜；Equal nAUACC 显著胜 `DeOrch`/`Best Last-New`（$p\le .016$）；但 Hetero nAUACC 相对 `DeOrch`/`Best Last-New`/`Cascade Routing` 不显著（$p=.371/.310/.089$），Balanced $\lambda=.01$ 输给 `Cascade Routing`（`.5748` vs. `.5849`），13/18 单元格输给 `Best Last-New`，Token 密封版 $\lambda\ge .015$ 坍塌回 `Base`。 | **weak：** 摘要将点估计优势笼统表述为跨三前沿全面胜出，掩盖了主要异构前沿无显著性、13/18 负于常数臂及未测 `Cascade Routing + Fusion-2Peer` 的事实。 | 决定性降分项，需实证改进与口径收敛 [C001][C002] |
| 多步计划 $\lambda=.002$ 相对 `Single-glm-5.4` 获 `+6.97 pp`（`+6.67 pp` 前缀 + `+0.30 pp` 路由，`-20.7%` 总成本）（Abstract L67, §1 L23, §6 L6, Table 8） | Table 8 显示 $K\ge 2$（$n=287$）下 `Single-glm-5.4` 59.9%@10.0，`Last-glm-5.4` 66.6%@12.0，`Graft Cascade` 66.9%@11.5；Table 1 全集 `Single-glm-5.4` 成本 10.00，`Last-glm-5.4` 10.71，`Graft` 8.49。 | **absent / contradicted（部分）：** `-20.7%` 实际对应全集相对 `Last-glm-5.4`（相对 `Single-glm-5.4` 全集仅 `-15.1%`，多步子集反而 `+15.0%` 更贵）；`+6.67/+0.30` 与 $n=287$ 整数题数（`19/287=6.62 pp`, `1/287=0.35 pp`）不符；且 $K\ge 2, \lambda=.01$ 时 `Last-glm-5.4` 胜过 Graft。 | 明确的归因与算术口径错误，必须更正 [C001][C003][C008] |
| 0.00% 陷阱路由、阻断锁后退化及多轮顺序升级非退化认证（Abstract L67, §1 L25, §5.5, Table 1, Table 3, Fig. 4） | S2/S3 陷阱路由 0/760（0.00%）；Exp 2b 阻断退化（`DeOrch+BCS` 同样 0.0pp 退化）；Exp 3（S4）R1 通过、R2 拦截、R3 两个 $\lambda$ 均被 `HOLD`；Exp 1 `Shadow-then-Promote` 总效用跌至 `0.5314`。 | **adequate（安全性）/ weak（多轮升级实用性）：** 静态陷阱防护强；但认证对 S4-R3 失效、高功效需 3.3k–6.5k 带真值影子样本且显著拉低有限流总效用。 | 需如实交代认证成本与 S4-R3 未放行的现实代价 [C004] |

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

- **实验设计与反泄漏规范：** 1,360 题前瞻面板的零重叠去重、断网命名空间执行与 SHA-256 锁定流程设计堪称典范，能有效阻断调参泄漏。但作者随后在盲测开封后新增 Table 6（`Mean`、`Len-Pred`、`Auto+Byp`）来修补密封版 Token 坍塌问题，虽然在 §5.3 与 Table 6 诚实标为“post-lock diagnostics”，却在 §1 亮点中直接混入未标后验标签的 `0.6572; 0.6618`，且 `Auto+Byp (Mean)` 在 $\lambda=0.020$ 仍出现 `Base` 退化 [C001]。
- **关键基线覆盖与公平性：**
  - 对 `DeOrch` 完整评测了 8 个变体，并做 200 次验证集重采样和 5 种子历史对比，做得较为扎实（但需注意仅评测了末端步骤匹配器而非全计划 DeOrch）。
  - 对最直接的竞品 **`Cascade Routing` (ICML 2025)** 的评测严重不足：缺席 Table 5、Table 10、Table 2、Table 3、Table 8 和 Figure 2，且未构造 `Cascade Routing + Fusion-2Peer` 控制臂 [C002]。
  - `Supervised Pre-Exec` 在 390 维高维特征上以 400 样本做离散 `argmax` 克隆，性能远逊于 `Random Cascade` 和 `Static Pre-Exec`，未能代表合理的监督路由基线；离线 SFT/LoRA 与预热 RL 完全未评测 [C002]。
- **统计实践评估：**
  - 优点：大量使用配对 bootstrap（10k 点估计 / 2k 前沿）、200 次盲测流排列、200 次 $\mathcal{D}_{\text{val}}$ 分层重采样，且不隐藏非显著 $p$ 值。
  - 不足：(a) 主密封基准仅 1 次划分、1 个编排器、1 个 3 家族池，样本量 $n=760$ 下多个关键差异处于噪声区间（$p=0.089$–$0.742$）[C001][C003]；(b) Table 11 混淆了 $\mathcal{D}_{\text{val}}$ 重采样胜率（固定盲测集）与盲测集配对检验，缺少固定 $\theta$ 下相对 `Fusion-SelfVerify (15d)` 的盲测 $p$ 值 [C006]；(c) Exp 2b 认证步数对比（`316` vs. `353`, `514` vs. `620`）仅为单序列结果，未像 S1 那样报告多排列分布 [C004]；(d) §5.3 L67 三项 Hetero nAUACC 差值与 Table 1 存在 0.0010–0.0013 偏差 [C008]。
- **证明与计算成本审查：**
  - Prop. 2 与 Thm. 1 证明完备；Prop. 1 存在 Eq. (7) 固定竞争 logits 与 $\sum_v \Delta z_v \equiv 0$ 矛盾 [C005]。
  - 论文主动补充了计算受限预填充 token 比扫描（Table 9–10，最高 $c_{\text{ver}}=0.4492$），是非常到位的系统工程审查（解决了仅按 RTT 计费 `0.0302` 可能低估 GPU 吞吐占用的质疑）；但正因如此，在 Table 10 省略零验证开销且已在 $\lambda=0.01$ 领先的 `Cascade Routing (Tier1+2)` 显得尤为刺眼 [C002]。
  - 历史基准 $c_{\text{ver}}=0.0093$ 比前瞻基准低 3.2 倍，附录 F 已诚实归因于历史批量高并发下的长生成延迟，解释合理。
- **可复核性评估：** 存在 6 项具体实现规范缺失（6 计划特征、5 工作流线索、`Fusion-1Peer` 选择策略、`Selective-Verify` 未验证分支回退、`Len-Pred`/`Hybrid-v2` 特征、$K=0$ 处理及无匿名代码），当前不足以保证第三方精确复现 [C007]。

## 11. 多视角评审与综合意见 / Reviewer Perspectives And Synthesis

> 注：以下为单评审者基于不同证据透镜的结构化视角综合，不构成多个独立评审人投票或群体共识。

### 证据透镜观察 / Evidence Lenses
- **Novelty / positioning 透镜：** 跨家族 1-token 同行验证与作者遥测的正交机制（§3.2, §5.6）是清晰、克制、立即可用的好洞见；其余模块（三动作路由、EVOI、投注超鞅认证）均是对 Dekoninck et al. (2025)、Mei et al. (2020) 与 Waudby-Smith & Ramdas (2024) 的直接组合与适配。缺少 `Cascade Routing + Fusion-2Peer` 导致路由本身新颖性边界模糊 [C002]。
- **Method / soundness 透镜：** Prop. 2 和 Thm. 1（含物理界与单调反演）完全站得住脚；Prop. 1 Eq. (7) 存在与 GRPO 零和更新矛盾的 2 倍系数疏漏 [C005]；密封 `Auto-Mode` 缺少纯 `Bypass` 臂且 Token 计费误用中位数导致坍塌，而 `Hybrid` 1D-VOI 在三前沿全线弱于 `Cascade` [C001][C006]。
- **Evidence / evaluation 透镜：** 反泄漏纪律与多维度敏感度测试值得高度肯定，但核心实证结论偏弱：Hetero/Token 前沿对 `DeOrch`/`Best Last-New`/`Cascade Routing` 不显著、13/18 单元格输给 `Best Last-New`、$\lambda=0.01$ 输给零验证 `Cascade Routing`、61.7% 为 $K=1$ 且多步 $K\ge 2$ 路由增益仅 1 题（$\lambda=.01$ 为负）、S4 第 3 轮认证 `HOLD` [C001][C002][C003][C004]。
- **Reproducibility / reader 透镜：** 写作透明坦诚，但摘要/引言存在 `-20.7%` 基线误归因与后验数字未标明问题，附录表格跨节漂移且缺失 6 项关键实现规范 [C001][C007][C008][C010]。

### 三视角综合表 / Three-View Synthesis

| View | Decisive basis / concern IDs | Stance | What would change it |
| --- | --- | --- | --- |
| **Best-supported assessment（最佳证据综合）** | 跨家族 1-token 同行验证正交性、反泄漏协议、5 种子历史胜绩及严格 Prop. 2/Thm. 1 证明均属真实亮点；但密封主基准 13/18 输给 `Best Last-New`、$\lambda=.01$ 输给零验证 `Cascade Routing`、Hetero/Token 无统计显著性、缺少 `Cascade Routing + Fusion-2Peer`、单编排器且 61.7% $K=1$ 及 Prop. 1 瑕疵 [C001][C002][C003][C004][C005][C006][C007] 共同拉低至录用线以下。 | **Borderline Negative（5/10）** | 补全 `Cascade Routing`（含 `+Fusion-2Peer`）全表对照，将含纯 `Bypass` 与长度预测的修复版在真正新盲测上验证显著优势，修正 Prop. 1 与摘要归因，并拓宽至第二编排器/多步主导设定，可上调至 Weak Accept（7/10）。 |
| **Strongest favorable reading（最强有利解读）** | 论文提出一个高度诚实、零重训、工程可落地的编排适配框架：在 Equal 定价（$p\le .016$）与 5 种子历史基准（5/5）稳定胜出，在固定 $\theta$ 对称 15d 下跨家族同行验证全面击败自验证与遥测，且在陷阱防御（0.00%）和 200 次验证重采样稳定性（方差降 2.5–3.5 倍）上明显优于 `DeOrch`。 | **Borderline Positive（6/10）** | 依赖于假设：读者的首要关注点在于“跨家族 1-token 同行验证 + 工程安全门控”本身，而非三动作路由算法在异构/Token 前沿相对 `Cascade Routing` 与 `Best Last-New` 的显著优势。 |
| **Strongest critical reading（最强批判解读）** | 除冻结前缀（`Last-glm-5.4` 即可得）和外挂的 `BettingLowerCS`（同样保护 `DeOrch`）外，核心密封路由器在 13/18 单元格输给常数臂、在主平衡点输给零验证 `Cascade Routing`、在多步任务（$K\ge 2$）仅多对 1 题（$\lambda=.01$ 反而输给 `Last-glm-5.4`）、未评估 `Cascade Routing + Fusion-2Peer`，且全篇仅测单一 9B 编排器与 61.7% 单步任务 [C001][C002][C003][C004]。 | **Weak Reject（4/10）** | 通过同估计器 `Cascade Routing + Fusion-2Peer` 对照、多步主导/第二编排器实验以及修正后无退化的预承诺盲测结果，直接回应“除前缀与验证信号外路由本身是否有效”的质疑。 |

**综合裁定：** 最强有利解读与最强批判解读都承认论文的实验自律性和跨家族同行验证洞见，分歧焦点在于主密封基准的薄弱显著性、缺失的 `Cascade Routing` 控制臂以及单一编排器/61.7% $K=1$ 范围是否越过 ICML 录用门槛。按 ICML 约 25% 录用率的严格校准标准，上述尚未解决的实质证据与归因缺口（[C001]–[C005]）不能被实验规范度平均抵消，故最终校准为 **5/10（Borderline Negative）**。

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
| :--- | :---: | :---: | :--- | :--- |
| Novelty / 新颖性 | 3 | 4 | §2, §3.2–§3.4, §5.6, Table 4, Table 11（跨家族 1-token 同行验证正交洞见扎实；三动作路由/EVOI/投注认证为 Dekoninck et al. 2025 与 Waudby-Smith & Ramdas 2024 的直接适配） | 扣 2 分：整体以已知组件系统集成为主，且缺少 `Cascade Routing + Fusion-2Peer` 对照未能剥离路由算法新意 [C002]。改判条件：在同估计器下证明新路由机制的独立增量或将跨家族验证拓展至更一般的多步中间节点纠错。 |
| Soundness / 正确性 | 3 | 4 | §4 Eqs. 7–12, Appendix A.1–A.3, F, Abstract L67, Table 1, Table 5, Table 6（Prop. 2 与 Thm. 1 证明与物理界核算精确；Prop. 1 Eq. 7 固定竞争 logits 与 GRPO 零和恒等式矛盾；摘要误归因 `-20.7%`；密封 `Auto-Mode` 缺纯 Bypass 且误用中位数） | 扣 2 分：Prop. 1 数学矛盾 [C005]、摘要基线混用 [C001]、`Cascade Routing` 不对称对比 [C002] 及 `Hybrid`/Token 建模缺口 [C006]。改判条件：修正 Prop. 1 证明与摘要归因，补齐同估计器对照并验证修复版策略无 Base 退化。 |
| Evidence / 证据 | 3 | 4 | §5.1–§5.6, Tables 1–12（SHA-256 密封盲测、5 种子历史、200 排列与重采样、高 $c_{\text{ver}}$ 扫描严谨；但 Hetero/Token nAUACC 不显著、13/18 输给 `Best Last-New`、$\lambda=.01$ 输给 `Cascade Routing`、单一编排器 61.7% $K=1$、S4-R3 `HOLD`） | 扣 2 分：主密封基准统计显著性不足与 13/18 败于常数臂 [C001]、关键表格缺 `Cascade Routing` 及离线 SFT/预热 RL [C002]、单一编排器/多步路由净增仅 1 题 [C003]、认证总效用与 S4-R3 瓶颈 [C004]。改判条件：在新盲测面板与第二编排器/多步工作负载上显著击败 `Best Last-New` 与 `Cascade Routing`。 |
| Significance / 意义 | 3 | 4 | §1, §5.3–§5.6, §6, Table 1, Table 3, Table 8, Appendix F L327（解决真实编排演化痛点，零新模型同行校验立即可用；但依赖异构多家族本地池、仅改末端步骤且认证需 3.3k–6.5k 带真值影子样本） | 扣 2 分：多步增益 95% 来自冻结前缀而非路由 [C003]、认证样本门槛高且阻断 S4-R3 [C004]。改判条件：展示多步主导任务上的实质路由净收益，或提出低样本/弱监督实用认证机制。 |
| Clarity / 清晰度 | 3 | 5 | `main.pdf` pp. 1–17, Abstract, §5.3–§5.6, Tables 1–12, Figs. 1–4（整体脉络与 Fig. 1 清晰、局限披露坦诚；但 §5 与 Table 3 过密、摘要存在基线混用、局部差值与舍入口径不一、附录表格跨节漂移、图注 `\texttt{--}` 渲染异常） | 扣 2 分：摘要基线归因与后验标注问题 [C001]、局部算术口径偏差 [C008]、高密度排版与附录表格漂移 [C009][C010]。改判条件：修复所有数值口径、重排 Table 3 与附录 `\FloatBarrier`、更正图注连字符与笔误。 |
| Reproducibility / 可复核性 | 3 | 4 | §3.2–§3.3, Appendix F L300–342（给出验证 prompt、34 维 `z_tier`、6 位小数 $S_t$ 与 SHA-256 哈希；但缺失 6 计划特征、5 工作流线索、`Fusion-1Peer` 选择规则、`Selective-Verify` 回退头、`Len-Pred`/`Hybrid-v2` 规格、$K=0$ 处理及匿名代码） | 扣 2 分：6 项关键方法/实验规范未在正文或附录定义且无审稿期代码 [C007]。改判条件：在附录 F 补齐全部特征与分支规范，并随修回提供匿名代码包。 |
| Ethics / Limitations / 伦理与局限 | 4 | 5 | §6 (`06_discussion.tex` L4), Impact Statement (`main.tex` L78), Appendix F L328, L342（局限性与社会影响讨论具体、克制、诚实，涵盖代理评测偏差、真值依赖、上线后漂移、单编排器边界、内容过滤与分词器提示） | 扣 1 分：摘要/引言的头版宣称与 §6 坦诚边界间尚存张力 [C001]，且正式提交 ICML 2027 前需核对 AI Disclosure Statement 政策 [C010]。改判条件：使摘要/引言表述完全对齐 §6 边界并按当年 CFP 补齐声明。 |

**Overall:** 5/10 | **Scholarly Confidence:** 4/5

**Recommendation:** borderline

**Verdict:** 当前版本定位于 **Borderline Negative（5/10）**，低于 ICML 录用线（5 分与 6 分的决胜点在于：尽管跨家族 1-token 同行验证正交性和反泄漏实验纪律属于清晰亮点，但主密封基准上 `Graft (Auto-Mode)` 在 13/18 个非零 $\lambda$ 工作点输给常数臂 `Best Last-New`、在主平衡点 $\lambda=0.01$ 输给零同行验证的 `Cascade Routing (Tier1+2)`、在异构与 Token 前沿相对核心基线缺乏统计显著性、缺少 `Cascade Routing + Fusion-2Peer` 控制臂，且全部实验局限于单一 9B 编排器与 61.7% 单步任务）。若作者能在修回中补齐同估计器 `Cascade Routing` 全量对照、修正 Prop. 1 与摘要归因、将含纯 `Bypass` 与长度预测的策略在真正未开封盲测/更广多步编排场景中验证出统计显著优势，并补齐复现规范，评分有望上调至 Weak Accept（7/10）；反之若同估计器对照显示 Graft 路由本身不如 `Cascade Routing` 或新盲测下仍普遍输给常数臂，则可能下调至 Weak Reject（4/10）。

### 改判条件表 / Score-Change Conditions

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| Raise score | 补齐 `Cascade Routing`（含 `+Fusion-2Peer`）在 Tables 2/5/10 的对照并证明 Graft 路由的独立增益；修正 Prop. 1 Eq. (7) 与摘要 `-20.7%` 归因；将含纯 `Bypass` 与长度预测的修复策略在真正新的未开封盲测或第二个多步编排器上取得统计显著优势；补齐附录 F 的 6 项复现规范。 | Soundness, Evidence, Reproducibility, Clarity | 可向 Weak Accept（7/10）锚点移动（不保证） |
| Lower score | 若补充 `Cascade Routing + Fusion-2Peer` 后发现其全面优于 Graft 的 `Auto-Mode`/`Hybrid`，或在新盲测中即便加入纯 `Bypass` 与长度预测仍在多个工作点输给 `Best Last-New`/出现 `Base` 退化（如 Table 6 中 $\lambda=0.020$ 的 `.4767`）。 | Evidence, Novelty, Soundness | 可能下移至 Weak Reject（4/10） |
| No quick change | 扩展至第二类编排器架构（如 Fugu/Router-R1）、支持中间步骤 $1\dots K-1$ 纠错、或在无精确在线真值奖励下实现高效多轮认证。 | Significance, Evidence | 属于实质研究工作量，较难在短期小修中完成 |

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. **Q1（核心控制实验，关联 [C002]）：** 当将 Dekoninck et al. (2025) 的 `Cascade Routing` 与 Graft 使用**完全相同的 `Fusion-2Peer` 质量估计器**结合（即 `Cascade Routing + Fusion-2Peer`），并在 Table 5（全部 21 格）与 Table 10（高预填充费用 $c_{\text{ver}} \le 0.4492$）中同步报告 `Cascade Routing (Tier1+2)` 与 `Cascade Routing + Fusion-2Peer` 时，Graft 的 `Auto-Mode`/`Hybrid` 路由规则本身相对 `Cascade Routing` 是否仍有显著增益？（*类型：支持已声称主张的补充实验；若能证明独立增益将直接提升 Evidence 与 Novelty 评估。*）
2. **Q2（Token 修复的 Base 退化与前瞻有效性，关联 [C001][C006]）：** 在 Table 6 的后验诊断中，为何已经加入纯 `Bypass` 臂的 `Auto+Byp (Mean)` 仍在 Token $\lambda=0.020$ 跌破 `Base`（`.4767` vs. `.4801`）并在 $\lambda=0.030$ 坍塌回 `Base`（`.4570`），而 `Best Last-New` 在同一验证集 $\mathcal{D}_{\text{val}}$ 上却正确选出 `Last-flash` 取得 `.5562` 和 `.5172`？将 `Len-Pred` 与纯 `Bypass` 臂联合纳入统一策略后，在**未曾用于诊断的全新划分**上表现如何？（*类型：方法缺陷排查与补充支持；若能消除退化并在新盲测上胜出将显著改善 Soundness 与 Evidence。*）
3. **Q3（默认 `2Peer (18d)` vs. `1Peer (15d)` 及固定 $\theta$ 显著性，关联 [C006]）：** 在 Table 4 与 Table 11 中，`Fusion-1Peer (15d)` 以一半验证开销取得了最高 AUROC（`0.7688`）并与 `Fusion-2Peer (15d)` 在固定 $\theta$ 下打平或略优，且 `15d` 在 $\lambda=0.01$ 上显著高于默认的 `18d`（`.5758` vs. `.5670`）。为何默认采用 `Fusion-2Peer (18d)`？此外，在对称 `15d` 和固定 $\theta$ 下，`Fusion-1Peer/2Peer` 相对 `Fusion-SelfVerify` 的**盲测配对检验 $p$ 值**（跨 760 测试任务，而非 $\mathcal{D}_{\text{val}}$ 重采样）在 $\lambda=0.002$ 和 $\lambda=0.01$ 上分别是多少？（*类型：澄清与统计补充；若固定 $\theta$ 盲测 $p<0.05$ 且合理解释默认选型，将巩固本文最核心的实验支柱。*）
4. **Q4（多步编排与外部泛化，关联 [C003]）：** 既然当前盲测 61.7% 为 $K=1$，且在 $K \ge 2$（$n=287$）上 `Graft` 相对无路由 `Last-glm-5.4` 在 $\lambda=0.002$ 仅多对 1 题、在 $\lambda=0.01$ 反而效用更低，作者能否在更深多步任务占主导的基准或第二个不同编排器/本地池（例如含 2 家族或不同规模编排器）上展示 Graft 相对 `Last-m` 的实质路由净收益？（*类型：实质研究扩展；这是区分“特定 9B 编排器技巧”与“通用 ICML 编排框架”的关键。*）
5. **Q5（Proposition 1 零和漂移修正，关联 [C005]）：** 在未裁剪组平均 GRPO 中，$\sum_v \Delta z_v \equiv 0$ 恒成立，意味着当 $\Delta z_D > 0$ 时竞争 logits 必然产生同阶负漂移 $-\Delta z_D$，使完整 softmax 链式法则在主导既有模型处出现 2 倍系数。作者是否同意删去“competing logits fixed”假设与 Eq. (7) 的精确等号，改写为因子 2 的严格微分不等式？（*类型：理论澄清与修正；明确修复即可消除已证实的数学瑕疵。*）
6. **Q6（复现细节补全，关联 [C007]）：** 请明确列出：(a) $x_{\text{pre}}$ 的 6 个计划特征与 $\phi_{\text{cap}}$ 的 5 个工作流线索；(b) `Fusion-1Peer` 从 2 个非作者中选择 1 个的具体规则；(c) `Selective-Verify` 跳过同行检查时所用能力头的确切输入与模型；(d) 4 条 $K=0$ 无效计划的奖励与成本处理规则。（*类型：复现澄清；补入附录 F 即可直接消除 [C007]。*）

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| [C001] | P0 / major | 修正 Abstract/§1/§6 中 `-20.7%` 成本基线归属（明确区分 `Single-glm-5.4` 全集 `-15.1%` / 多步 `+15.0%` 与 `Last-glm-5.4` 全集 `-20.7%`）；在 §1 明确将 Token 修复标为后验诊断；将含纯 `Bypass` 与 `Len-Pred` 的统一策略在全新盲测划分上验证并消除 $\lambda=0.020$ 的 Base 退化。 | 直接消除已证实的基线误归因，并回应密封策略 13/18 输给常数臂与主前沿缺乏显著性的核心拒稿风险。 | `unresolved` / v1 |
| [C002] | P0 / major | 在 Tables 2、5、10 与 Fig. 2 中补全 `Cascade Routing (Tier1+2)`；新增核心控制臂 `Cascade Routing + Fusion-2Peer`；补充 400 样本离线 SFT/LoRA 或合理低维正则执行前强基线（及 logit 预热 RL 对照）。 | `Cascade Routing` 已在 $\lambda=.01$ 击败 Graft 且验证费为 0；不剥离估计器与路由器贡献将使方法核心主张难以站稳。 | `unresolved` / v1 |
| [C005] | P1 / major | 修正 Proposition 1（Eq. 7）与 Appendix A.1：删去与 GRPO $\sum_v \Delta z_v \equiv 0$ 矛盾的“固定竞争 logits”假设，改用完整 softmax 雅可比推导含因子 2 的微分不等式并明确局部积分区间。 | 消除主命题核心等式中的已证实数学矛盾，守住 ICML 理论严谨性底线。 | `unresolved` / v1 |
| [C006] | P1 / major | 在 Table 11 补充固定 $\theta$ 下 `Fusion-1Peer/2Peer (15d)` 相对 `Fusion-SelfVerify (15d)` 在 $\lambda=.002$ 与 $\lambda=.01$ 的盲测配对 $p$ 值及完整 $\lambda=.01$ 数据；解释默认 `2Peer (18d)` 相对更简更优 `1Peer (15d)`/`2Peer (15d)` 及 `Hybrid` 弱于 `Cascade` 的原因。 | 巩固论文最具原创价值的跨家族同行验证支柱，并消除默认设计的内部自相矛盾。 | `unresolved` / v1 |
| [C003] | P1 / major | 扩展至第二个编排器/本地池或多步（$K \ge 2$）占主导的评测集以验证多步路由净收益；若受限于算力则如实收窄标题与引言中的通用多步编排宣称。 | 单一 9B 编排器且 61.7% 单步任务、多步路由仅多对 1 题，是目前制约通用 ML 意义的主要瓶颈。 | `unresolved` / v1 |
| [C004] | P1 / major | 为 Exp 2b 补充 200 次盲测流排列的 $n_{\text{stop}}$ 分布；讨论/评估滑动窗口或非劣效容差认证以缓解 S4-R3 `HOLD` 与 3.3k–6.5k 样本门槛；在摘要/引言透明交代真值奖励依赖与长流摊销前提。 | 避免认证模块因高样本门槛与总效用折损被审稿人视为“纸面安全、实用受限”。 | `unresolved` / v1 |
| [C007] | P1 / major | 在附录 F 补全 6 项缺失实现规范（6 计划特征、5 工作流线索、`Fusion-1Peer` 选同行规则、`Selective-Verify` 回退头、`Len-Pred`/`Hybrid-v2` 特征、$K=0$ 处理及 API 版本），并在修回期提供匿名代码包。 | 消除复现阻断项，直接提升 Reproducibility 与 Method Readability。 | `unresolved` / v1 |
| [C008] | P2 / minor | 将多步精度拆分更正为严格整数口径 `+6.62 pp`（19/287）+ `+0.35 pp`（1/287）；统一 §5.3 L67 Hetero nAUACC 差值与 Table 1 点估计一致；标明 `+.0362` 对应 `Self-Verify` 并在 Table 3 注明 Exp 3 为轮内切片 $\Delta U$。 | 消除跨表/正文局部算术不一致，提升数据可信度。 | `unresolved` / v1 |
| [C009] | P2 / minor | 删除 §1 L23 与 §6 L6 的 `+ +0.30 pp` 笔误；适度释放 §5 文本与 Table 3 排版密度（S4 拆分为单轮一行）；在附录 F 说明 `c_max=15.68` 平台效应对 Hetero nAUACC 的权重影响。 | 改善可读性并预防审稿人对 nAUACC 指标偏差的质疑。 | `unresolved` / v1 |
| [C010] | P3 / minor | 修复 Fig. 2/3 图注 `\texttt{--}` 字面双横杠；在附录各节间加入 `\FloatBarrier` 阻止 Tables 5/6/10/11/12 跨节漂移；微调 Fig. 2(b) `Last-5.4` 标签位置；正式投稿时切换 `icml2027.sty` 并核对 AI Disclosure Statement。 | 消除显性排版瑕疵并确保 ICML 2027 正式提交零格式合规风险。 | `unresolved` / v1 |