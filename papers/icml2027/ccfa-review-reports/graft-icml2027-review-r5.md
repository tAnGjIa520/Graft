# ICML 2027 独立双盲学术审稿报告：Graft

- **Template:** `ccfa-review-1`
- **Review mode:** `full` (`scientific` + writing/LaTeX format audit)
- **Detail level:** `detailed`
- **Rubric:** `generic-7`（锚定 ICML 1–10 分制与 2027 投稿标准）
- **Source version:** `papers/icml2027/main.pdf`（23 页，配套 `main.tex`、`sections/*.tex`、`figures/*.tex`、`references.bib`、`icml2026.sty`）
- **Contribution type:** 实证方法 + 系统机制与统计安全保障（Empirical Method / ML Systems + Theoretical Analysis）

---

## 1. 评审信息与范围 / Review Information

- **论文标题：** *Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression*
- **目标会议与年份：** ICML 2027（主赛道常规投稿，采用官方未修改 `icml2026.sty` 双盲审稿模板，因 ICML 2027 模板尚未发布）
- **审稿模式与覆盖范围：** 完整双盲同行评审（`full` 模式，覆盖全部 8 页正文、Impact Statement、28 篇参考文献、Appendix A–F、全部 4 幅图与 16 张表，以及对应 LaTeX 源码与 `.bib` 文件）。
- **已审查材料：** `main.pdf`（第 1–23 页全页文字与视觉版面）、`main.tex`、`sections/01_intro.tex`–`06_discussion.tex`、`sections/appendix.tex`、`figures/fig1_overview.tex`–`fig4_safety_and_s4.tex`、`references.bib`、`icml2026.sty`。
- **未提供材料与范围边界：** 审稿包未附匿名代码仓库、评测脚本、原始逐任务预测日志或 23 项单元测试代码；因此无法离线重跑 2k/10k bootstrap 检验、验证 SHA-256 哈希回执或核查 `Graft v1`/`v2` 在 5 个重划分中逐 split 的原始表。该缺失仅限制复核置信度与代码级审计，不作为预设缺陷处理。此外，本次评审在允许公开安全检索的边界内检索了关键近邻文献（不泄露手稿私密文本）。

---

## 2. 总体结论与关键理由 / Expected Review Outcome

- **总体裁定：** **5 / 10 — Borderline Negative（边缘偏拒，建议 Major Revision 后重投或需强力 rebuttal 补证）**
- **学术置信度：** **4 / 5**（已逐行核查全文证明、16 张表格、4 幅图及近邻文献，仅有少量依赖原始代码的细节无法独立复算）

**核心正面价值与未决阻塞项的权衡：**
1. **实质性正面价值：** 论文切中一个真实且及时的部署痛点——如何在模型池演化时适配已通过强化学习训练好的多模型编排器（如 Conductor），同时保留其工作流结构并防止隐性性能退化。论文提出的「零新增本地模型、1-token prefill 跨家族 peer $\mathrm{P}(\text{Yes})$ 校验」确实注入了与作者自身遥测（`Tier1+2`）正交的错误信号（偏相关 $r=0.224, p < 5\times 10^{-10}$），显著提升失败检测 AUROC（$0.7305 \to 0.7623\text{--}0.7688, p \le 0.022$），且能即插即用提升 Cascade Routing；Proposition 2 与 Theorem 1 的数学推导严谨清晰；SHA-256 封存盲测协议、离线命名空间审计与对负向/非显著结果的坦诚披露远高于平均水平。
2. **决定分数低于 ICML 接收线（6–7 分）的关键阻塞项：**
   - **主实验边际收益微弱且多数不显著，且无单一版本跨定价机制通吃 `[C001]`：** 在主封存盲测（S1）的「Balanced Primary ($\lambda=0.01$)」设定下，主打方法 `Graft (Auto-Mode)`（$0.5748$）仅排第 4，落后于零 peer 的 `Cascade Routing (Tier1+2)`（$0.5849$）、`Graft (Hybrid)`（$0.5795$）乃至纯执行前路由器 `Pre-Exec PCA-32 L2-LogReg`（$0.5787$）；在 Hetero `nAUACC` 上对 `DeOrch`（$p=.371$）、`Pre-Exec`（$p=.177$）、`CR`（$p=.079$）和 `CR+2P 18d`（$p=.221$）均未达统计显著；在 S1 的 18 个非零 $\lambda$ 格子中 13 个输给简单的 `Best Last-New`。封存版 `Graft v1` 在高 $\lambda$ Token 定价下退化回 `Base`，在 5-resplit Token `nAUACC` 上垫底；而解锁后诊断版 `Graft v2` 修复了 Token 退化，却在 S1 截断前沿跌至垫底（$.6212$）、在 5-resplit Hetero（$.0302$）与 Equal 上分别落后于 `DeOrch` 和 `CR (T1+2)`，并打破 S3 的 0.00% trap 零泄漏纪录。
   - **实验范围窄且多数任务退化为单步（$K=1$），真多步（$K \ge 2$）增益几乎全靠冻结前缀而非 Graft 路由 `[C002]`：** 全文全部主实验仅基于单一 9B 编排器与单一三模型本地池，且 S1 盲测中 61.7% 任务为 $K=1$（无多步前缀）；在 37.8% 的真多步任务（$K \ge 2$，Table 10）中，$\lambda=.002$ 下相对 `Single-glm-5.4` 的 $+6.97$ pp 增益有 $+6.62$ pp（19/20 题）完全来自无需学习的 `Last-glm-5.4` 冻结前缀，Graft 路由仅贡献 1/287 题（$+0.35$ pp），而在主设定 $\lambda=.01$ 下，`Graft (Cascade)`（$.5238$）与 `Graft (Hybrid)`（$.5405$）双双输给固定基线 `Last-glm-5.4`（$.5453$）、`Pre-Exec PCA-32`（$.5620$）和 `CR (T1+2)`（$.5704$）。同时缺少在相同 400–600 条离线反事实数据上做离线 SFT/LoRA 适配的直接基线。
   - **跨家族 peer 校验相对自校验的优势证据偏弱，且对计算受限 prefill 成本高度敏感 `[C003]`：** `Fusion-1Peer/2Peer` 相对 `Fusion-SelfVerify` 的 AUROC 差异不显著（$p \ge .286$），校准指标 `TS-ECE` 反而是 `Fusion-SelfVerify` 最优（$.056$）；对称 15d 下游效用检验在 $\lambda=.002$ 下无一通过 5 路 Holm 校正（$p_{\text{Holm}} \ge .114$），在主设定 $\lambda=.01$ 下 5 个 $\theta$ 全部不显著（最优 $p=.082$）。当按真实计算/token 比例计费（$c_{\text{ver}}=0.4492$，约为默认 RTT 比例 $0.0302$ 的 $14.9\times$）时，2-peer `Graft v1` 的优势显著侵蚀并在多处落后于零验证成本基线。
   - **已确认的理论表述缺陷与内部数值/文档矛盾 `[C004, C005]`：** Corollary 1 在正式推论环境中声称「tightens small-effect power under skewed costs (Appendix A)」，但 Appendix A.4 对该性质没有任何数学证明（且 S1 200 次置换中 ONS 冷启动中位停止步数反而慢于 `Orig-BCS`）；Table 8 标题及正文声称 `Graft v2` 消除了「15/15 Token $\lambda \ge .015$ Base regressions」，与 Table 8 自身给出的均值数据（`Graft v1` 在 Token $.015/.020$ 均显著高于 `Base`）直接矛盾；§3.3 承诺在 Appendix B 消融多特征 VOI 与纯 `BYPASS` 分支，但 Appendix B 并未提供独立消融；Table 16 中的 `DC-EB`、`Skewed Synth.` 与 `tilted S4-R3` 全文均无定义。
   - **序贯多轮认证的实用瓶颈 `[C006]`：** 在三轮序贯演化实验（S4）中，引入两个旗舰模型的第 3 轮因检验效能不足被门控冻结（HOLD），即使用 `DC-ONS` 检测 $+0.02$ 提升仍需 2,066–5,326 条带精确奖励标签的影子任务；且在 760 题主基准上 `Shadow-then-Promote` 因 353 题双执行开销导致总效用骤降至 $0.5314$（低于 `Single-glm-5.4` 与 `DeOrch`）。

**关于 4 分与 5 分以及 5 分与 6 分的临界判断：** 相比 4 分（Weak Reject），本文的问题定义、零新增模型跨家族验证信号（$p < 5\times 10^{-10}$）、反泄漏实验工程规范与 Proposition 2/Theorem 1 提供了扎实的正面信号，不至给出偏负的弱拒；相比 6 分（Borderline Accept），主封存基准上不显著且不统一的实证优势、$K\ge 2$ 主设定下的劣势，以及 `[C004]`/`[C005]` 两处可确认的严谨性缺陷，尚不足以支撑 ICML 接收推荐。因此给出 **5 / 10（Borderline Negative）**。

---

## 3. 预审与投稿适配 / Desk Rejection Assessment

### 预审检查项

- **Check:** 篇幅与模板合规（Paper Length & Template Compliance）
  - **Status:** `pass`（含一项 minor 模板版本提示）
  - **Evidence:** `main.pdf` 正文（Abstract + Sections 1–6）精确止于第 8 页第 434 行，严格满足 ICML 8 页正文上限；`Impact Statement` 位于第 8 页末尾至第 9 页顶部，参考文献占第 9–10 页，附录占第 11–23 页，均不计入 ICML 8 页正文限制。当前使用官方未修改 `icml2026.sty`（`main.tex` 第 12 行注明 ICML 2027 模板尚未发布）。
  - **Consequence:** 无桌拒风险；正式提交 ICML 2027 时须替换为官方 `icml2027.sty`。
  - **Required action:** 待官方发布 `icml2027.sty` 后切换样式文件并重新核查分页是否仍严格在 8 页内。

- **Check:** 主题适配度（Topic Compatibility）
  - **Status:** `pass`
  - **Evidence:** 研究主题涵盖 LLM 多模型编排、级联路由（Cascade Routing）、跨模型不确定性校验与 anytime-valid 序贯统计认证（Betting Confidence Sequences），与 ICML 机器学习方法、统计决策与 LLM 系统方向高度契合。
  - **Consequence:** 符合 ICML 主赛道定位。
  - **Required action:** 无需调整投稿赛道。

- **Check:** 基本审稿完备性（Minimum Quality）
  - **Status:** `pass`
  - **Evidence:** 包含完整引言、相关工作、方法、理论分析、实证评测、局限性与结论、Impact Statement、28 篇参考文献及详细附录（证明、全量消融、复现规格）；无残缺章节、无 `TODO`/`??` 占位符。
  - **Consequence:** 完全可审。
  - **Required action:** 补齐 `[C005]` 指出的若干未定义符号/基线名称。

- **Check:** 双盲匿名性与政策合规（Policy / Anonymity / Compliance）
  - **Status:** `pass`
  - **Evidence:** 作者栏为 `Anonymous Authors` / `Anonymous Institution` / `anon.email@domain.com`；`icml2026.sty` 强制 `pdfauthor={Anonymous Authors}`；正文、图注、附录与参考文献中未发现泄露作者身份的仓库链接、机构标识或个人路径；包含合规的 `Impact Statement`。
  - **Consequence:** 满足双盲匿名与 ICML 伦理声明要求。
  - **Required action:** 无需修改；如后续补充代码附件须保持匿名化。

- **Check:** 提示注入与隐蔽操纵检测（Prompt Injection Detection）
  - **Status:** `pass`
  - **Evidence:** 已完整检查 `main.tex`、全部 `sections/*.tex`、`figures/*.tex`、`references.bib` 与 `main.pdf` 全文，未发现任何针对 LLM 或审稿人的隐藏指令、白字文本或异常注释。
  - **Consequence:** 无操纵风险。
  - **Required action:** 无。

- **Check:** 伦理与可复核性（Ethics And Reviewability）
  - **Status:** `concern`（非桌拒级）
  - **Evidence:** 伦理与风险披露较充分（依赖程序化奖励的代理对齐风险、发布后漂移需持续 canary 监控、沙箱评测 TACO），但未附匿名代码包，且主实验依赖专有商业 API 网关（不暴露模型权重版本 ID）并存在 MuSiQue 内容过滤差异 `[C005, C009]`。
  - **Consequence:** 不构成桌拒，但影响可复核性评分。
  - **Required action:** 补充匿名离线复现代码/日志子集，并补齐 Table 16 缺失定义。

### Desk Verdict

```text
Desk rejection risk: none
Reason: 严格满足 ICML 8 页正文上限、双盲匿名、Impact Statement 与可审性要求；无格式违规或隐蔽操纵。
Can be fixed before review? yes（仅需在 ICML 2027 模板发布后替换 .sty 文件）
```

### Venue-Fit Output

```text
Venue: ICML 2027
Venue family: ICML
Primary scoring dimensions: Technical quality (soundness & theory), Empirical rigor & breadth, Novelty/originality, Significance, Clarity, Reproducibility
Evidence package expected: 严谨无误的理论声明与证明、在多架构/多池或充分统计检验下站得住脚的实证优势、公平且完整的基线对照、可复现实现细节
Likely reviewer taste: 高度重视方法是否真的比简单基线（如 Cascade Routing + Peer、正则化执行前路由器、离线微调）带来统计显著且稳定的收益，以及理论声明是否严格对应证明
Likely AC concern: 主表 S1 关键设定（λ=0.01）排第 4 且多数 p>0.05、多数任务 K=1 削弱「多步编排器适配」定位、v1/v2 分裂且无单一胜者、Corollary 1 存在未证条款
Biggest mismatch risk: 以宏大「多步 RL 编排器无回归演化」叙事包装实则主要依赖「1-token 跨家族验证器接入 Cascade Routing」的增量收益
Writing moves that improve fit: 精简压缩过度的摘要与 §5 文本，统一 v1/v2，收敛跨家族校验与序贯认证主张至已证统计边界，并将 Corollary 1 未证条款移为实证观察
```

---

## 4. 论文摘要与贡献拆解 / Summary And Contributions

- **研究问题：** 当基于强化学习（如 GRPO/Dr.GRPO）在固定本地模型池 $\mathcal{W}_{\text{old}}$ 上训练的多模型编排器（Conductor）面临模型池演化（新增更强商业旗舰、价格变化或端点隐性退化）时，直接追加新模型 ID 继续在线 RL 会遭遇严重的策略选择锁死（selection lock-in），而冻结编排器后使用执行前路由器（如静态嫁接、正则化分类器或 DeOrch 匹配器）则在缺乏运行时错误可见性的情况下盲目决策，易在高成本比下退化或误路由至退化端点。
- **提出机制（Graft）：**
  1. **冻结工作流结构 + 残差末步延迟（§3.1, §3.3）：** 冻结原编排器 $\pi_{\text{old}}$ 与本地池 $\mathcal{W}_{\text{old}}$，保留工作流 DAG $\sigma$ 与前缀步骤 $1\dots K-1$，仅在终端步骤 $K$ 学习轻量残差路由器 $g$，在 \textsc{Keep}、\textsc{Bypass} 与 \textsc{Cascade} 间权衡 $U_\lambda = R - \lambda C$，并提出 `Cascade`、`Selective-Verify`、`Hybrid` 三种嵌套模式及验证集锁定的统一选择器 `Auto-Mode`。
  2. **零新增模型 1-Token 跨家族本地 Peer 校验（§3.2）：** 执行本地轨迹后，将 34 维零调用遥测特征（`Tier1+2`）与来自非作者本地常驻模型（$\mathcal{W}_{\text{old}}\setminus\{a_K\}$）的 1-token prefill $\mathrm{P}(\text{Yes})/\mathrm{P}(\text{No})$ 对数几率融合，经嵌套折内两阶段 Platt/L2 堆叠得到失败检测器 $\hat p_{\text{det}}$，并基于 6 个球面 $k$-means 原型构建 15/18 维紧凑能力预测头 $\hat p_m$。
  3. **Anytime-Valid 多轮无回归认证（§3.4, §4）：** 在影子部署流上构造基于预承诺物理界 $S_t = 1+\lambda\Delta C_{\max,t}$ 的单侧 betting 超鞅（`BettingLowerCS`），通过 $\delta_t = \delta/(t(t+1))$ 实现跨轮 FWER $< \delta$，并提出分歧条件非对称 ONS 下注变体（`DC-ONS-Betting`）跳过同路径重复影子调用。
- **贡献类型：** 以实证方法与系统机制设计为主，辅以三项理论分析（Proposition 1 刻画表格 softmax GRPO 锁死逃逸时间 $\Omega(1/\pi_0)$；Proposition 2 给出执行时信息价值 EVOI 与沉没成本边界；Theorem 1 与 Corollary 1 给出多轮非回归 FWER 控制与单调下界反演）。
- **论文核心主张：**
  1. 继续 RL 存在严重锁死（7B 6.97% 采纳率，9B 遇 429 限流），而执行前路由缺乏运行时错误信号易退化；
  2. 非作者本地 1-token peer 校验无需新增模型，提供与作者遥测正交的错误信号，提升检测 AUROC 并即插即用改善 Cascade Routing；
  3. 冻结前缀结合残差混合路由在多定价机制下取得更优精度-成本前沿，保留多步前缀收益；
  4. Anytime-valid 认证实现 0.00% trap 误路由、200/200 拦截隐性退化并支持序贯无回归升级，且 `DC-ONS` 降低 12%–31% 样本量。

---

## 5. 主要优势 / Strengths

1. **问题切入真实且系统抽象清晰（§1, §3.1, Figure 1）：** 随着前沿商业模型高频迭代而企业内部常驻本地编排器难以频繁重训 RL，如何在保留多步编排先验的同时安全接入新模型是一个具有现实工程价值的 ML 系统问题。冻结 $\pi_{\text{old}}$ 并以残差末步延迟保证「零残差精确退化为原策略」的设计简洁直观。
2. **零新增模型 1-Token 跨家族 Peer 校验机制巧妙且具有统计显著的误差正交性（§3.2, §5.6, Figure 3b, Table 4）：** 复用已部署本地模型池中的非作者模型执行单 token prefill $\mathrm{P}(\text{Yes})$ 判断，避免了额外部署外部验证器的显存开销，且实证确认其能预测作者遥测残差 $Y_{\text{old}} - \hat p_{\text{tier}}$（偏相关 $r=0.224, p < 5\times 10^{-10}$），将失败检测 AUROC 从 $0.7305$ 显著提升至 $0.7623\text{--}0.7688$（$p \le 0.022$），并在 S1 全三类定价体制（§5.3）和 5-seed 历史基准 5/5 设定（Table 2）中均能即插即用提升 `Cascade Routing`。
3. **高水准的反泄漏实验工程规范与诚实的局限性报告（§5.1, §5.3, §6, Appendix F）：** 论文在四类程序化评测域（含 chroot/seccomp 沙箱代码评测）上构建了零 ID/NFKC 重叠的 1,360 题前瞻面板，采用离线网络命名空间（`unshare --net`）与 SHA-256 策略锁执行一次性盲测；未对不利结果隐瞒，主动报告了 S1 异质定价非显著 $p$ 值（$.079\text{--}.371$）、13/18 项输给 `Best Last-New` 的结果、前缀与路由增益的拆分（$+6.62$ pp vs $+0.35$ pp）、计算受限 prefill 成本扫描，并将解锁后改进明确标为 `Graft v2` 诊断项。
4. **核心决策边界与多轮 FWER 框架推导清晰可靠（Proposition 2, Theorem 1, Appendix A.2–A.3）：** Proposition 2 利用 Jensen 不等式与条件期望塔性质严格给出了 $\mathrm{EVOI}(Z_{\text{exec}}\mid X_{\text{pre}})$ 与本地沉没成本 $\delta_{\text{loc}}(x)$ 的充要判据，自然解释了高 $\lambda$ 下 `BYPASS`/`KEEP` 反超 `CASCADE` 的现象；Theorem 1 结合物理 token 上限与 Ville 不等式及裂项求和 $\sum \delta/(t(t+1)) < \delta$，在不对检测器校准做任何假设的前提下保证了多轮 FWER 控制，5,000 次空假设压测中实际 FWER $\le 2.54\% < 5\%$（Table 16）。

---

## 6. 主要问题与严重程度 / Major Concerns

### C001: 主封存基准（S1）实证优势微弱且大多不显著，无单一版本跨定价机制稳定胜出，且 `nAUACC` 积分上限失真

Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1); §1 (p.2, Empirical Highlights); §5.3 (p.6, Table 1 & lines 295–325); Appendix B (pp.14–15, Tables 5–8)
Evidence / 证据: (1) 在 Table 1 标明的「Balanced Primary ($\lambda=0.01$)」设定下，核心方法 `Graft (Auto-Mode)` 效用 $U=0.5748$ 仅位列第 4，落后于零 peer 校验的 `Cascade Routing (Tier1+2)`（$0.5849, p=.374$）、`Graft (Hybrid)`（$0.5795, p=.492$）及纯执行前基线 `Pre-Exec PCA-32 L2-LogReg`（$0.5787, p=.767$）；且 Table 1 对两个在该设定下胜过 Graft 的基线（`CR T1+2`、`Pre-Exec PCA-32`）未报告认证停止步数 $n_{\text{stop}}$（标为 `---`），却对效用更低的 `DeOrch` 报告了 $n_{\text{stop}}=749$，造成认证效率比较不对称。(2) 在 S1 Hetero `nAUACC` 上，`Auto-Mode`（$.6471$）对所有学习型路由基线均未达到 $p<0.05$ 显著性：对 `DeOrch` $p=.371$、对 `Pre-Exec L2` $p=.177$、对 `CR T1+2` $p=.079$、对匹配估计器的 `CR+2P 18d` $p=.221$；在 $\lambda=.002$ 上对 `Single/Last-glm-5.4` 亦不显著（$p=.209/.240$）；在 Equal `nAUACC` 上未报告对 `CR T1+2`（$.6110$ vs $.6195$）的检验 $p$ 值。(3) Table 1 的 Hetero `nAUACC` 积分区间 $[1.76, 15.68]$ 受被严格支配的常数臂 `Last-ds-pro` 拉长，导致超过 50% 的积分区间只是各方法在 $\lambda=0/.002$ 单点最高精度上的水平延拓，放大了 Graft 在低 $\lambda$ 单点的优势；截断至合理上限 $c_{\max}=10.71$ 后差距缩窄至 $.6324$ vs $.6281$（Table 7），而在 5 次分层重划分（同源于同一 1,360 题池，测试集两两重叠约 56%）上，`Graft v1` 在 Hetero $.0302$ 仅领先 `DeOrch` $+0.24$ pp（$.6124\pm .0093$ vs $.6100\pm .0106$，不足 $0.25$ 个标准差），在 Equal 上次于 `CR+2P 18d`（$.6060$ vs $.6068$），在 Token 上以 $.5952$ 在全部学习型方法中垫底。(4) S1 全 21 格扫描（Table 5）中，`Graft Auto` 在 13/18 个非零 $\lambda$ 格子落后于仅在验证集选单模型的 `Best Last-New`，并在 Token $\lambda \ge .015$ 全部退化为 `Base`；而解锁后 `Graft v2` 虽将 5-resplit Token 提至 $.6121$（仍低于 `Pre-Exec` $.6131$ 与 `Best Last-New` $.6122$），却导致 S1 截断前沿跌至全部非 Base 方法垫底（$.6212$）、5-resplit Hetero $.0302$ 落于 `DeOrch` 之后（$.6098$ vs $.6100$）、Equal 落于 `CR T1+2` 之后（$.6035$ vs $.6042$），并在 S3 发生 0.13% trap 泄漏。
Countercheck / 反证复核: 复查了 §5.4 历史 5-seed 单专家基准（Table 2：`Graft Casc.` 5/5 胜过 `DeOrch`、`CR` 及 `CR+2P`，且在 $\kappa \in \{10, 20\}$ 时 8 种 DeOrch 全部低于 Base 而 Graft 增益 $+.021$）、S1 Equal `nAUACC` 显著检验（对 `DeOrch`/`Best Last-New`/`Pre-Exec` $p \le .038$）以及 Table 8 固定费率 12/14 格子胜率（Hetero $\lambda=.01$ $.5637$ vs `DeOrch` $.5628$，Equal $\lambda=.01$ $.5878$ vs `Pre-Exec` $.5847$）。结果：该质疑成立并已校准边界——Graft 在高 $\kappa$ 单专家场景与 Equal 定价前沿确有实质收益，但多专家主基准上的核心收益幅度小、多数缺乏统计显著性，且 `v1`/`v2` 之间存在明显的跨机制性能分裂。
Judgment / 判断: 显著削弱论文「Graft 在多定价与多专家演化下带来可靠前沿提升」的实证说服力，也是 ICML 审稿人最容易聚焦的拒稿点。
Criterion / 维度: Evidence / 证据; Significance / 意义
Resolution / 解决或改判条件: (1) 提出单一统一版本（无需在 `v1`/`v2` 间按定价机制切换）并使其在固定费率与 Token 定价下均保持零 trap 泄漏且不劣于强基线；(2) 以合理截断成本上限为主表 `nAUACC` 口径，补全 `CR (T1+2)` 与 `Pre-Exec PCA-32` 的 $n_{\text{stop}}$ 及 Equal 对 `CR` 的显著性检验，或在更大规模独立盲测集上验证统计显著性。
Status / 状态: unresolved

### C002: 实验范围单一且 61.7% 任务为单步（$K=1$），真多步（$K \ge 2$）收益几乎全来自冻结前缀且主设定下落后于基线，同时缺失离线 SFT/LoRA 对照

Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1); §1 (p.2); §5.1–§5.3 (pp.5–6); §6 (p.8, Limitations 1); Appendix C (p.16, Table 10)
Evidence / 证据: (1) 全文所有主实验（Exp 1–4 与 §5.4 历史基准）均只使用同一个冻结编排器（`Conductor 9B`）和同一组三家族本地模型池（§5.2 中的 `7B Conductor` 仅用于展示 GRPO 锁死，未评测 Graft），难以支撑面向通用「已训练 LLM 编排器」的普适结论。(2) Appendix C（第 249 行）显示，760 题 S1 盲测中 $K=0$ 占 4 题、$K=1$ 占 469 题（61.7%，其中 LogiQA 高达 182/190 = 95.8%，TACO 占 119/190 = 62.6%），真正的多步工作流（$K \ge 2$）仅占 287 题（37.8%）。因此大部分测试样本本质上是单步 LLM 路由而非多步编排器适配。(3) 在真多步子集 $K \ge 2$（Table 10，$n=287$）中：$\lambda=.002$ 下 `Graft (Cascade)` 相对 `Single-glm-5.4` 的 $+6.97$ pp 精度优势中，有 $+6.62$ pp（19/287 题）与无需任何路由学习的固定基线 `Last-glm-5.4` 完全相同，Graft 路由仅多答对 1 题（$+0.35$ pp，成本 $11.5$ vs $12.0$）；更严峻的是，在主平衡设定 $\lambda=.01$ 下，`Graft (Cascade)`（$U=.5238$）与 `Graft (Hybrid)`（$U=.5405$）双双输给无路由固定臂 `Last-glm-5.4`（$.5453$）、执行前基线 `Pre-Exec PCA-32`（$.5620$）和零 peer 基线 `CR (Tier1+2)`（$.5704$），且主方法 `Graft (Auto-Mode)` 未出现在 Table 10 中。(4) Graft 在适应阶段已经花费商业 API 预算采集了 400–600 题的完整反事实轨迹 $(Y_{\text{old}}, \{Y_m\})$；但在 §5.2 否定 RL 适配时仅测试了未加 logit-bias 热启动的 7B 在线 GRPO 及触发 429 限流的 12 步 9B Dr.GRPO，未与利用同一批 400–600 条离线反事实数据进行离线 SFT/LoRA 或 DPO 适配的基线对比（该基线同样零在线 rollout、无 429 风险）。
Countercheck / 反证复核: 复查了 §6 Limitations (1)（作者诚实披露了单编排器、61.7% $K=1$ 及未测热启动 RL/GPU LoRA 的局限）以及 §5.3（作者明确拆分了 $+6.62$ pp 前缀与 $+0.35$ pp 路由贡献）。结果：质疑依然成立——局限声明体现了学术诚实，但无法替代对论文核心主张（「适配多步 RL 编排器」）所必需的实证覆盖，尤其 $K \ge 2, \lambda=.01$ 落后于固定基线 `Last-glm-5.4` 直接动摇了多步残差路由的有效性。
Judgment / 判断: 限制了方法的泛化证据与多步编排场景下的核心价值主张。
Criterion / 维度: Evidence / 证据; Significance / 意义
Resolution / 解决或改判条件: (1) 在 Table 10 中补充 `Graft (Auto-Mode)` 并诊断修复 Graft 在 $K \ge 2, \lambda=.01$ 上落后于 `Last-glm-5.4` 与 `CR (Tier1+2)` 的根因；(2) 增加至少第二个不同编排器或更高多步占比（$K \ge 2$ 主导）的评测基准；(3) 在相同 400/600 离线反事实数据上加入轻量离线 SFT/LoRA 末步适配基线（或带 logit-bias 热启动的离线/受控 RL 对照）。
Status / 状态: unresolved

### C003: 跨家族 1-Token Peer 校验相对自校验的优势统计证据偏弱、对计算受限验证成本敏感，且 `Auto-Mode` 相对 `CR+Peer` 的增量贡献未获充分证成

Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1); §1 (p.2, Key Insight & item 1); §3.2–§3.3 (p.3); §5.6 (p.8, Table 4); Appendix B (p.15, Table 7); Appendix D (pp.17–18, Tables 11–13); Appendix E (p.19, Table 14)
Evidence / 证据: (1) 尽管 peer 校验相对纯遥测 `Tier1+2` 的正交增量（偏相关 $p<5\times 10^{-10}$，AUROC $p\le .022$）确凿，但论文反复强调的「跨家族 peer 校验优于自校验（`Fusion-SelfVerify`）」缺乏稳定统计支撑：在检测器 AUROC 上，`Fusion-1Peer/2Peer`（$.7688/.7623$）相对 `Fusion-SelfVerify`（$.7575$）不显著（$p \ge .286$），且温度缩放校准误差 `TS-ECE` 反而是 `Fusion-SelfVerify` 最优（$.056$ vs $.058/.060$，Table 4）；在对称 15d 能力头的下游固定 $\theta$ 检验中（Table 13），$\lambda=.002$ 下对 `Fusion-SelfVerify` 的全部 5 个 $\theta$ 均未通过 5 路 Holm 校正（$p_{\text{Holm}} \ge .1140/.1705$），主设定 $\lambda=.01$ 下 5 个 $\theta$ 甚至连未校正显著性都无一通过（最优 $p=.082$，对 `Tier1+2` 全 $\ge .141$）。此外，Table 14 显示加入 peer 信息后，三个真实商业模型的能力预测头 OOF AUROC 反而均略有下降（例如 `deepseek-v4-pro` 从 $.639$ 降至 $.624$），且 5-resplit 汇总表（Table 7）未包含 `Cascade + Self-Verify` 对照。(2) 默认验证费用 $c_{\text{ver}}=0.0302$ 取自低并发墙钟 RTT 比值，但 Table 11 给出的真实 token/计算比值高达 $0.2662\text{--}0.4492$（中位数 $0.3813$，为 RTT 比值的 $12.6\times$）；同时 Token 定价规则仅计输出 token 而不计输入 prompt token（Appendix F line 1093），系统性低估了全由输入 prefill 构成的 1-token 验证开销。当按计算受限比例 $c_{\text{ver}}=0.4492$ 计费时（Table 12 & Table 7），2-peer `Graft v1` 在 S1 Hetero $\lambda=.01$ 降至 $.5674$（落后零验证成本的 `CR T1+2` $-1.75$ pp、`Pre-Exec` $-1.13$ pp），在 Equal $\lambda=.01$ 降至 $.5887$（落后 `DeOrch`/`CR`/`Pre-Exec`），在 5-resplit Hetero 落于 `DeOrch` 之后（$.6095$ vs $.6100$），而 `CR+2Peer 18d` 跌至 $.6028$（低于零 peer `CR T1+2` $.6076$）。(3) 相比直接将 peer 校验接入已有 `Cascade Routing`（即 `CR+2P 18d` / `Graft Hybrid`），Graft 额外引入的三模式 `Auto-Mode` 切换机制在 S1 三个定价体制上均无统计显著增量（$p=.221/.826/.306$），在 S1 主设定 $\lambda=.01$ 上落后于 `Hybrid`（$.5748$ vs $.5795$），在 5-resplit Equal 与 Token 上亦均落后于 `CR+2P 18d`（$.6060$ vs $.6068$；$.5952$ vs $.5992$），且验证模式选择稳定性仅 $49.5\%$（§5.3）。
Countercheck / 反证复核: 复查了 Table 13 中 200 次 $\mathcal{D}_{\text{val}}$ 自助抽样胜率（`2Peer 15d` 相对 `F-SV 15d` 在 $\lambda=.002/.01$ 胜率 100%/88.5%）、S1 Hetero `nAUACC` 上 `2Peer` 对 `F-SV` 的 $p<10^{-4}$（受 $c_{\max}=15.68$ 及 $\theta=.06$ vs $.10$ 选择差异放大），以及 Table 7 中 1-Peer / `Graft v2` 在 $c_{\text{ver}}=.4492$ 下的部分缓解（$.6107$ vs `DeOrch` $.6100$）。结果：质疑成立并已细化——peer 信号相对纯遥测的有效性可靠，但「跨家族显著优于自校验」、「高吞吐计算成本下仍稳健领先」与「`Auto-Mode` 相对 `CR+Peer` 的结构性收益」三点均被高估。
Judgment / 判断: 影响核心方法论的新颖性界定与成本模型公允性。
Criterion / 维度: Soundness / 正确性; Evidence / 证据; Novelty / 新颖性
Resolution / 解决或改判条件: (1) 在 5-resplit（Table 7）补齐 `Cascade + Self-Verify` 与 `Cascade + 1Peer (15d)` 公平对照，并按统计证据准确收缩「跨家族显著胜过自校验」的措辞；(2) 在 Token 定价中纳入真实输入+输出双计费（含验证 prompt 输入 token），评估端到端计算预算下的净收益；(3) 精简或重新证明 `Auto-Mode` 相对简洁 `CR + 1/2Peer` 的稳定净增益。
Status / 状态: unresolved

### C004: Corollary 1 在正式推论环境中包含未在附录证明的「提升小效应检验效能」主张，且 Proposition 1 建模假设与实际 RL 训练存在落差

Type / 类型: confirmed_flaw
Severity / 严重程度: major
Location / 位置: §4 (p.4, Prop. 1 lines 211–219 & p.5, Cor. 1 lines 246–257); §5.5 (p.8, lines 421–428); Appendix A (pp.11–13, A.1 & A.4)
Evidence / 证据: (1) Corollary 1 正式陈述了三项结论并明确指向 `(Appendix A)`：「preserves FWER $< \delta$, admits a monotone lower bound on $\mathbb{E}[d_{t,i}\mid E_{t,i}]$, and **tightens small-effect power under skewed costs (Appendix A)**」。但逐行审阅 Appendix A.4（第 78–89 行）可见，证明仅完整推导了前两项（FWER $< \delta$ 与单调下界反演），对第三项「提升偏斜成本下小效应检验效能」**没有任何数学定理、样本复杂度上界或期望停止时间对比证明**。不仅如此，§5.5 第 427–428 行自身报告，在 S1 的 200 次置换上 `DC-ONS`（$c_{\text{cap}}=0.5$）冷启动中位停止步数为 $218.5$，反而**慢于**原版 `Orig-BCS` 的 $188$，说明效能提升并非无条件成立的推论性质。此外，Appendix A.4 采用的 ONS 下注步长因子 $\frac{2}{2-\ln 3}$ 源自 Cutkosky & Orabona (2018) / Waudby-Smith & Ramdas (2024) 在 $|u_k|\le 1$ 下的凸优化悔界，未注明出处且未在推论中限定 $U_t \le |L_t|$（虽然超鞅 FWER 有效性不受 $u_k > 1$ 破坏）。(2) Proposition 1 仅在无裁剪、无 KL 惩罚、连续时间表格 SGD 且假设所有竞争常驻模型满足 $\dot z_w \le 0$ 的理想化设定下推导了 $\Omega(1/\pi_0)$ 逃逸时间；实际 Conductor 训练采用带裁剪与 AdamW 自适应预处理的 GRPO/Dr.GRPO，其中 AdamW 二阶矩归一化在 $D$ 被采样时会部分抵消梯度随 $\pi(D)$ 的二次衰减。
Countercheck / 反证复核: 逐行复核了 Appendix A.1–A.4 全部公式与不等式。确认 Proposition 1 在其声明假设下的推导无误、Proposition 2 与 Theorem 1（含 §4 第 240 行反演下界与 A.3 条件 $\sigma$-代数论证）及 Corollary 1 前两项证明完全严谨。结果：对 Corollary 1 第三项「无证明写入正式推论」确认为 `confirmed_flaw`；Proposition 1 的建模落差在 §4 第 18 行已有部分说明，属次要补充说明项。
Judgment / 判断: 在 ICML 理论审稿标准下，将未经证明（且存在反例慢于基线）的经验结论写进正式 `Corollary` 环境并引用附录证明属于明确的数学严谨性硬伤。
Criterion / 维度: Soundness / 正确性
Resolution / 解决或改判条件: 从 Corollary 1 正式陈述中删除「and tightens small-effect power under skewed costs」，将该现象改写为紧随推论后的实证/启发式 Remark（或给出明确的分布/偏度假设与严格的期望对数财富增长率下界证明），并补引 Cutkosky & Orabona (2018) 及说明 $U_t \le |L_t|$ 适用条件。
Status / 状态: unresolved

### C005: Table 8 存在「15/15 Token Base regressions」内部数值矛盾，缺失 §3.3 承诺的消融实验，且多项关键实验配置未定义

Type / 类型: confirmed_flaw
Severity / 严重程度: major
Location / 位置: §3.3 (p.4, lines 179–180); §5.3 (p.6, lines 322–324); Appendix B (p.15, Tables 7–8 captions & lines 817–819); Appendix D (p.18, Table 13 line 964); Appendix F (pp.21–22, Tables 15–16)
Evidence / 证据: (1) **内部数值矛盾：** §5.3、Table 7 标题与 Table 8 标题均宣称 `Graft v2`「eliminates all 15/15 Token $\lambda \ge .015$ Base regressions」（5 个重划分 $\times$ 3 个高 $\lambda$ 值）。但 Table 8 自身给出的 5-resplit 均值显示：在 Token $\lambda=.015$ 时，`Graft v1 (Auto)` 均值为 `.5153`，显著高于 `Base` 的 `.4763`（$+3.90$ pp）；在 Token $\lambda=.020$ 时，`Graft v1 (Auto)` 均值为 `.4804`，同样高于 `Base` 的 `.4650`（$+1.54$ pp）；仅有 Token $\lambda=.030$ 均值低于 `Base`（$.4338$ vs $.4423$）。在 5 个重划分上，均值高于 `Base` 近 4 个百分点与「全部 15/15 格都发生 Base regression」在数学上不可能同时成立（除非作者混淆了「退化至/低于 Base」与「`Graft v2` 15/15 格全部优于 `Base` / 优于 `Graft v1`」的口径）。(2) **未兑现的消融指针：** §3.3（line 52 / p.4 line 179–180）明确写道「multi-feature VOI and pure BYPASS arms are ablated in Appendix B」。但整节 Appendix B 仅在 Table 6 报告了 Token 定价下的 `Auto+Byp (Mean)`，并在 Tables 7–8 将 14d EVOI 与其它 4 项改动打包进 `Graft v2`，从未提供多特征 VOI 对比 1D-$p_0$ VOI 或 Hetero/Equal 下纯 `BYPASS` 分支的独立消融。(3) **缺失的可复核定义与实现瑕疵：** Table 16 对比了 `DC-EB`（$c_{\text{cap}}=.50$），但全文任何位置均未定义 `DC-EB` 是何算法；同一表格的 `Skewed Synth.` 合成数据分布与 `tilted S4-R3` 倾斜构造方法亦无数学定义。`commercial-trap` 究竟是将哪一底层模型截断为 32 token 全文从未明说（仅能从 Appendix F 第 496 行 GLM 内容过滤计数间接推测）。Table 13 中的 `Fusion-1Peer (18d)` 对单个 peer 的校准对数几率附加 `mean/min/max` 三维特征，实质上是复制了 3 份完全共线的同一标量，隐式改变了 L2 正则化权重（且 `Fusion-1Peer 15d` 在 $\lambda=.01$ 反超 `18d`：$.5690$ vs $.5525$）。
Countercheck / 反证复核: 已通读全部正文、Appendix B、D、E、F 及 Table 15（`tab:repro_spec`），确认上述矛盾、缺失消融与缺失定义在手稿任何位置均未获解答。结果：确认为 `confirmed_flaw`。
Judgment / 判断: 直接损害论文的数据可信度与实验可复核性，容易在审稿讨论阶段触发对整套结果严谨性的怀疑。
Criterion / 维度: Soundness / 正确性; Reproducibility / 可复核性; Clarity / 清晰度
Resolution / 解决或改判条件: (1) 核对 5 个重划分中 `Graft v1` 在 15 个高 $\lambda$ Token 格的逐 split 数值，修正「15/15 Base regressions」的准确统计表述；(2) 在 Appendix B 补齐多特征 VOI vs 1D-$p_0$ VOI 及纯 `BYPASS` 独立消融，或删除 §3.3 的失实指针；(3) 在 Appendix F 明确定义 `DC-EB`、`Skewed Synth.`、`tilted S4-R3` 与 `commercial-trap` 底层模型，修正 `Fusion-1Peer (18d)` 冗余共线特征说明，并提供匿名代码与评测脚本以复核 SHA-256 流程。
Status / 状态: unresolved

### C006: `Shadow-then-Promote` 在现实样本规模下效用代价高昂且序贯演化（S4）在 R3 停滞，合成 32-token Trap 难度偏低

Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p.1); §3.4 (p.4); §5.3 (p.6, Table 1); §5.5 (pp.7–8, Table 3); §6 (p.8, Limitations 3); Appendix D (p.17, Fig. 4); Appendix F (p.22, Table 16)
Evidence / 证据: (1) 在 S1 主设定 $\lambda=.01$（Table 1）中，完整流程 `Graft (Shadow-then-Promote)` 因在前 353 题同时服务 `Base` 并影子执行 `Graft`，全 760 题总效用从 $0.5748$ 骤降至 **$0.5314$**（服务效用 $0.5445$），低于直接部署 `Single-glm-5.4`（$0.5566$）、`Last-glm-5.4`（$0.5600$）甚至未认证的 `DeOrch`（$0.5577$）。(2) 在三轮序贯池演化实验 S4（Table 3, Fig. 4b）中，虽然第 3 轮引入两个强旗舰模型带来正增益（$\lambda=.005$ 时 $\Delta U=+.0216$），但在 $n=254, \delta_3=.0042$ 下认证门控无法通过（HOLD），导致系统在第 1 轮后即停止演化。Table 16 进一步表明，即便采用 `DC-ONS`，在 R3 以 80% 检验效能认证 $+0.02$ 的现实升级幅度仍需 **2,066–5,326 条带精确真值奖励 $R$ 的影子任务**，且该认证仅防范上线前漂移，无法自动捕获上线后的模型端点退化。(3) Exp 2a/2b 的退化模型是人为将输出硬截断为 32 token 的 `commercial-trap`（总准确率仅 29.1%，OOF 检测 AUROC 高达 $0.842$，Table 14）。在此极端退化下，Exp 2b 中 `DeOrch+BCS` 同样 200/200 拦截了 trap；该实验未能检验系统面对更隐蔽的真实生产退化（例如输出长度正常、仅在代码或数学子域出现 $-5$ 至 $-10$ pp 质量下滑）时的拦截灵敏度与验证效能。
Countercheck / 反证复核: 复查了 §3.4 与 §6 Limitations (3)，作者已明确说明需精确奖励 $R$、需在 $N \gg n_{\text{stop}}$ 下摊销开销、仅防晋升前漂移及 2.1–5.3k 样本量需求。结果：质疑成立且已充分考量作者的坦诚说明——尽管不构成隐瞒，但结合 S4 实际仅有 1/2 轮有益升级获得晋升的事实，摘要中「certifies non-regression across sequential upgrades」的实践意义被明显高估。
Judgment / 判断: 削弱了认证机制在多轮持续模型池演化中的实际可用性与压力测试说服力。
Criterion / 维度: Significance / 意义; Evidence / 证据
Resolution / 解决或改判条件: (1) 补充一个更贴近现实的隐蔽退化场景（如正常长度、局部子域 $-5$ 到 $-10$ pp 退化或错误提示词版本），检验静态与流式拦截表现；(2) 报告 S4 在更长流规模下的多轮晋升摊销曲线，并在摘要与引言中明确限定 `BettingLowerCS` 的适用前提（大流量、具备精确奖励、晋升前把关）。
Status / 状态: unresolved

---

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C007: 缺少与 2026 年演进模型池/防模型锁死路由近邻文献的定位对照，以及 ONS 下注常数的原始引用

Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: §2 (p.2, Related Work); Appendix A.4 (p.13, line 663); `references.bib`
Evidence / 证据: 论文以「evolving model pools」与「selection lock-in」为核心主题，但未讨论 2026 年直接面向动态扩池与模型锁死的两项近邻工作：`CARvE` / `CMRBench`（*Continual Model Routing in Evolving Model Hubs*, Bell et al., ICML 2026, arXiv:2605.28577，已检索）与 `ZeroRouter`（*Breaking Model Lock-in: Cost-Efficient Zero-Shot LLM Routing via a Universal Latent Space*, Yan et al., AAAI 2026, arXiv:2601.06220，已检索）；同时 Appendix A.4 使用的 $\frac{2}{2-\ln 3}$ ONS 步长公式未引用 Cutkosky & Orabona (2018) 或显式标明源自 Waudby-Smith & Ramdas (2024)。
Countercheck / 反证复核: not needed（次要文献定位与引用完备性问题；经核查两项 2026 文献均面向单步执行前路由，不推翻本文多步残差+执行时验证的差异化定位）。
Judgment / 判断: 补充对照有助于清晰界定本文在「演进模型池路由」谱系中的独特位置，避免被领域审稿人质疑遗漏重要同期工作。
Criterion / 维度: Novelty / 新颖性; Clarity / 清晰度
Resolution / 解决或改判条件: 在 §2 补充对 `CARvE`（ICML 2026）与 `ZeroRouter`（AAAI 2026）的简明区分（单步执行前路由 vs 冻结多步编排器+执行时跨家族校验+统计认证），并在 Appendix A.4 补全 ONS 步长出处引用。
Status / 状态: unresolved

### C008: 正文与摘要过度压缩导致信息密度过高，Table 3 排版拥挤，部分图注与标签存在轻度视觉重叠

Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: Abstract (p.1); §5.3 (p.6); §5.6 (p.8); §6 (p.8); Table 1 (p.6); Table 3 (p.8); Fig. 2(b) (p.7); Fig. 4 (p.17)
Evidence / 证据: (1) Abstract 超过 280 词并塞入 20 余组括号统计量与超参数，阅读负担重；§5.3、§5.6 与 §6 充斥密集缩写（`CR T1+2`, `Self-V`, `F-SV`, `DO/Gr`, `vr`, `TS-ECE`）和电报体句式（如 `Needs exact R`），压缩痕迹明显。(2) Table 3 将三个独立子实验（Exp 2a/2b/3）硬塞入单栏 6 列表格，各子块列含义完全切换且大量单元格采用斜杠双值（`+.078/.000`, `PASS(145)/BLK`），易读性差。(3) Table 1 末行 `.6400/.6383` 与 `.5445/.5314` 省略前导零，与其余行 `0.6567` 格式不统一；Fig. 2(b) 右上角 `67.24%` 标签轻度压盖青色曲线且 `Single-glm-5.4`/`Last-5.4` 区域较拥挤；Fig. 4(a) 中 `S2 (\kappa=1)` 的 `0.1%` 距柱顶偏高略显漂浮，Fig. 4(b) 中 `PASS (160)` 与 `BLOCK` 较近且在同一纵轴下混合标注了全量 760 效用曲线与 254 分片增量。
Countercheck / 反证复核: not needed（直接目视核查 `main.pdf` 第 1、6、7、8、17 页截图确认）。
Judgment / 判断: 不影响可审性，但显著提高审稿人提取核心结论的认知摩擦，容易导致关键正面发现被淹没在数字墙中。
Criterion / 维度: Clarity / 清晰度
Resolution / 解决或改判条件: 精简摘要至核心机制与 3–4 项最关键数字；将 §5.3 次要括号统计量移入对应附录表；将 Table 3 拆分或展宽为双栏表格；统一 Table 1 前导零并微调 Fig. 2(b) 与 Fig. 4 的 TikZ 标签坐标。
Status / 状态: unresolved

### C009: 若干协议实现细节需澄清（Token 定价下的 $c_{\text{loc}}(a_K)$ 估计、MuSiQue 内容过滤偏置与 Devstral 分词器正则告警）

Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: §3.3 (p.3, Eq. 4); §6 (p.8, Limitations 4); Appendix F (p.21, line 1121 & p.23, lines 1224–1227)
Evidence / 证据: (1) Eq. (4) 在执行本地末步 $a_K$ 之前调用 $c_{\text{loc}}(a_K)$ 计算 \textsc{Bypass} 增益，但在 Token 定价模式下步骤 $a_K$ 尚未运行、真实输出 token 未知，手稿未说明 `Graft v1` 如何估计 $c_{\text{loc}}(a_K)$。(2) Appendix F（p.23）披露 47 次提供商内容过滤响应全部发生在 MuSiQue 且全部来自 GLM 端点（`glm-5.3-flash`: 16 次，`glm-5.4`: 15 次，`commercial-trap`: 16 次，`deepseek-v4-pro`: 0 次），均按 0 分计；虽然作者已诚实记录，但该不对称过滤会轻微扭曲 MuSiQue 上 GLM vs DeepSeek 的能力对比。(3) `Devstral-24B` 离线重算 Tier 2 logprobs 时触发了 Mistral 分词器正则告警，虽全分片一致但未做敏感性消融。
Countercheck / 反证复核: not needed（直接核对 §3.3 与 Appendix F 确认）。
Judgment / 判断: 属局部实现透明度与外部效度细节，不影响核心逻辑，但需在修订稿中补充明确说明。
Criterion / 维度: Reproducibility / 可复核性; Soundness / 正确性
Resolution / 解决或改判条件: 补充 Token 体制下 `Graft v1` 对 $c_{\text{loc}}(a_K)$ 的估计公式，并在附录简短报告剔除 47 条内容过滤样本后 MuSiQue 主结论是否不变。
Status / 状态: unresolved

### LaTeX 与排版格式审计 / LaTeX And Format Audit

```text
Format verdict: Pass with minor polish needed (not compiled locally; inspected provided 23-page main.pdf and full .tex/.bib sources)
Blocking compliance issues: 无。正文严格位于第 1–8 页（§6 止于 p.8 line 434），Impact Statement 位于 p.8–9，References 位于 p.9–10，Appendix 位于 p.11–23，符合 ICML 8 页正文与双盲规范。正式投稿 ICML 2027 时需将 icml2026.sty / icml2026.bst 替换为官方 icml2027 套件。
LaTeX/source issues: 无未定义引用（0 处 ??），无溢出裁切，无隐藏文本或禁用宏包。sections/01_intro.tex 使用了 \setlength{\itemsep}{0.1pt} 等轻量列表压缩，未篡改页面边距或正文字号。
Figure/table/caption issues: Fig. 1 与 Fig. 3 清晰规范；Fig. 2(b) 右上角 67.24% 标签轻度压盖曲线；Fig. 4(a) S2 的 0.1% 标签距柱顶偏高、Fig. 4(b) 混合展示全量 760 曲线与 254 分片增量；Table 3 过密且跨子块换列；Table 1 末行省略前导零（.6400 vs 0.6567）[C008]。
Citation/reference issues: 全部 28 条 BibTeX 键均在正文正确引用且格式完整；但缺失 Cutkosky & Orabona (2018)（ONS 步长）以及 2026 年演进模型池路由近邻文献 CARvE (ICML 2026) 与 ZeroRouter (AAAI 2026) [C007]。
Notation/equation issues: 数学公式排版规范、标点正确；仅 Corollary 1 含未在附录证明的条款 [C004]，Table 16 出现未定义的 DC-EB [C005]，Eq. (4) 在 Token 定价下的 c_loc(a_K) 估计未定义 [C009]。
Suggested checks or build command: not compiled（建议作者使用 pdflatex + bibtex 重新编译，检查 overfull \hbox 告警，待 ICML 2027 模板发布后以 \usepackage{icml2027} 验证仍严格 ≤ 8 页正文）。
```

---

## 8. 新颖性与相关工作 / Novelty And Positioning

论文在工程与系统设计上的核心差异化在于将四个已有思想组合到「冻结多步 RL 编排器演进」这一具体问题上：（1）残差末步延迟保持工作流结构，（2）零新增模型、非作者本地常驻模型的 1-token prefill $\mathrm{P}(\text{Yes})$ 校验，（3）融合 \textsc{Keep}/\textsc{Bypass}/\textsc{Cascade} 的成本感知路由，以及（4）基于 betting confidence sequence 的多轮无回归认证。其中最具原创性的实用洞见是利用**已托管的多家族常驻本地池**实现零额外部署成本的跨家族 1-token 验证；而整体路由框架与认证理论均较紧密地建立在 Cascade Routing（Dekoninck et al., ICML 2025）与 Betting CS（Waudby-Smith & Ramdas, JRSSB 2024）之上，且实验表明 `Auto-Mode` 相对直接给 `Cascade Routing` 插上 1–2 个 peer 校验（`CR+2P 18d`）并没有统计显著的额外提升 `[C003]`。

| Work / source | What it already establishes | Overlap and remaining difference | Consequence / concern ID |
| --- | --- | --- | --- |
| **Conductor** (Nielsen et al., 2025) & **Fugu** (Tang et al., 2026) `[supplied]` | 用 GRPO 训练自然语言多模型编排器（通过匿名 worker ID 调度异构模型池并生成动态 DAG） | 本文以此为冻结上游 $\pi_{\text{old}}$；差异在于解决其固定模型池演化时的选择锁死问题而无需重训 RL，但实验仅验证了单一 9B Conductor 且 61.7% 任务退化为 $K=1$ | 清晰界定上游基座，但多步泛化证据受限 `[C002]` |
| **DeOrch** (Wu & Lu, arXiv:2610.07556, 2026) `[supplied & searched]` | 解耦两阶段 worker-agnostic 规划器与基于探测集行为画像的轻量匹配器+在线 Thompson sampling，支持零重训接入新 worker | 同为面向演化模型池的多智能体编排适配；差异在于 DeOrch 是执行前匹配且无统计无回归保障，而 Graft 在冻结前缀末步引入执行时验证与 betting 认证。需注意本文评测将 DeOrch 限制在 Graft 的冻结末步动作空间且未给其提供 6 维计划特征 | 差异成立，但对比仅在终端延迟子问题上进行且 S1 异质定价前沿差距不显著（$p=.371$） `[C001]` |
| **Cascade Routing** (Dekoninck et al., ICML 2025) `[supplied & searched]` | 为单步 LLM 查询给出路由与级联统一框架（\textsc{Keep}/\textsc{Bypass}/\textsc{Cascade}）及理论最优策略，强调质量估计器的决定性作用 | 与本文 §3.3 与 Prop. 2 高度重叠；差异在于本文推广到冻结多步编排器的残差末步延迟、显式计入验证费用 $c_{\text{ver}}^{\text{tot}}$、接入跨家族 peer 校验并附加认证门控。但实证显示 `Graft Auto` 相对匹配估计器的 `CR+2P 18d` 无统计显著提升（$p=.221/.826/.306$） | 说明 Graft 实证增益主要来自「1-token peer 校验插件」，而非超越 CR 的新路由范式 `[C003]` |
| **AutoMix** (Aggarwal et al., NeurIPS 2024), **P(True)** (Kadavath et al., 2022) & **Self-Preference** (Panickssery et al., NeurIPS 2024) `[supplied]` | 分别确立了自校验级联 POMDP、单 token $\mathrm{P}(\text{True})$ 置信度估计以及 LLM 评估器偏爱自身生成结果的偏差现象 | 本文组合上述观察，改用非作者本地常驻模型做 1-token $\mathrm{P}(\text{Yes})$ 校验以避免自校验与作者遥测的冗余；然而相对 `Fusion-SelfVerify` 的 AUROC 差异不显著（$p\ge .286$）且下游效用未通过 Holm 校正 | 想法自然且有效于纯遥测，但相对自校验的实证增量未达强统计显著 `[C003]` |
| **Betting CS & ONS Betting** (Waudby-Smith & Ramdas, JRSSB 2024; Cutkosky & Orabona, 2018) `[supplied & searched]` | 确立了有界随机变量的单侧 betting 超鞅置信序列（Thm. 3）及基于 ONS（步长 $\frac{2}{2-\ln 3}$）的自适应下注策略 | 本文将其用于多轮策略差值 $d_{t,i}$ 的 FWER 控制，并增加分歧条件 $E_{t,i}$ 与非对称成本界 $[L_t, U_t]$；但 Cor. 1 声称的效能收紧未获理论证明且漏引 ONS 步长出处 | 属严谨的统计工具适配而非基础理论突破；需修复 Cor. 1 未证条款 `[C004, C007]` |
| **CARvE / CMRBench** (Bell et al., ICML 2026, arXiv:2605.28577) & **ZeroRouter** (Yan et al., AAAI 2026, arXiv:2601.06220) `[searched]` | 分别形式化演进模型库下的持续模型路由（防遗忘）与通用隐空间零样本路由（打破「model lock-in」） | 均面向单步执行前路由，未涉及多步 RL 编排器结构保留、执行时跨家族校验或 anytime-valid 无回归认证；但主题与术语（「evolving model pools」「model lock-in」）高度相邻，正文完全未提及 | 属相关工作定位遗漏，不推翻新颖性但须在 §2 明确区分 `[C007]` |

---

## 9. 方法正确性与主张支撑 / Soundness And Claim Support

**理论与机制正确性审查结论：**
- **Proposition 1（Selection Lock-in，Appendix A.1）：** 在无裁剪表格 softmax GRPO、$\dot z_w \le 0$ 局部假设下的连续时间 ODE 推导与部分分式积分完全正确；但与实际带裁剪/KL/AdamW 的神经网络训练存在一定建模差距（§4 已部分承认） `[C004]`。
- **Proposition 2（Execution-Time VOI，Appendix A.2）：** 塔性质、凸函数 Jensen 不等式、沉没成本项 $\delta_{\text{loc}}(x) \in [0, \lambda \bar c_{\text{loc}}(x)]$ 与充要边界推导**完全严谨**。需注意的是，实际 `Hybrid` 实现（Eq. 5）仅用 1D 标量 $p_0$ 的 $k$-NN 近似条件期望 $\mathbb{E}[\cdot \mid X_{\text{pre}}]$，混叠了不同领域/专家优势分布，而 §3.3 宣称在 Appendix B 给出的多特征 VOI 消融实际缺失 `[C005]`。
- **Theorem 1（Multi-Round Non-Regression，Appendix A.3 & §4 line 57）：** 预承诺物理界 $S_t$ 的计算经逐项验算全部无误（含多轮 Token 下 `BYPASS` 对 `CASCADE` 的额外局部上界说明），可预测下注比例 $\eta_{t,i}$、非负超鞅验证、Ville 不等式、跨轮条件期望与裂项求和 $\sum_{t=1}^T \delta/(t(t+1)) < \delta$ 以及单调下界反演公式**均数学严格**。
- **Corollary 1（`DC-ONS-Betting`，Appendix A.4）：** 耦合执行下 $d_{t,i}\equiv 0$ on $E_{t,i}^c$、条件均值同号性、ONS 超鞅 FWER 证明及截断分支单调反演推导均正确；**但推论正文第三项「tightens small-effect power under skewed costs (Appendix A)」在附录中无任何证明**，属确认缺陷 `[C004]`。

### 主张—证据审计表

| Claim / location | Inspected support | Judgment | Consequence / concern ID |
| --- | --- | --- | --- |
| 1. 继续在线 RL 导致严重选择锁死（Abstract; §1; §4 Prop. 1; §5.2） | 7B Conductor 50 步 GRPO 采纳率 6.97%；9B Dr.GRPO 12 步遇 HTTP 429；Prop. 1 给出表格 SGD 下界 | **部分支撑（adequate/weak）：** 揭示了朴素在线 RL 的真实痛点，但 6.97% 来自不同 7B 模型且未测 logit-bias 热启动或利用相同 400–600 条离线反事实数据的离线 SFT/LoRA | 无法排除轻量离线微调作为更简替代方案 `[C002, C004]` |
| 2. 1-token 非作者本地 peer 校验提供正交错误信号并显著优于纯遥测与自校验（Abstract; §1; §3.2; §5.6 Table 4; Table 13） | 相对 `Tier1+2`：偏相关 $r=.224$（$p<5\times 10^{-10}$），AUROC $.7305\to .7623/.7688$（$p\le .022$），$\lambda=.002, \theta=.10$ 效用 $p_{\text{Holm}}\le .032$，即插即用提升 CR。但相对 `Fusion-SelfVerify`：AUROC $p\ge .286$，`TS-ECE` 劣于 `F-SV`（$.058/.060$ vs $.056$），下游效用全部未通过 Holm 校正（$p_{\text{Holm}}\ge .114$），$\lambda=.01$ 全部不显著（$p\ge .082$） | **混合支撑（strong vs telemetry / weak vs self-verify）：** 对纯遥测优势确凿，对自校验的统计优越性以及计算受限成本下的稳健性被高估 | 需下调跨家族胜过自校验的措辞并补齐 5-resplit 自校验与真实计算成本对比 `[C003]` |
| 3. 锁定 Graft 在演化模型池上取得领先前沿收益，并跨定价机制稳定胜出（Abstract; §1; §5.3 Table 1; Tables 5–8） | S1 Equal `nAUACC` 对 `DeOrch`/`Pre-Exec` 显著（$p\le .038$）；5-seed 历史基准 5/5 胜出；5-resplit 固定费率 12/14 胜出。但 S1 Balanced Primary ($\lambda=.01$) 仅排第 4，S1 Hetero `nAUACC` 对所有学习基线不显著（$p=.079\text{--}.371$）且受 $c_{\max}=15.68$ 拉伸，S1 13/18 非零 $\lambda$ 输给 `Best Last-New`，`v1` 在 Token 崩塌而 `v2` 在 S1 Trunc/Hetero/Equal 回落且破零 trap | **偏弱（weak）：** 单一版本无法跨定价体制稳定胜过强基线，核心主表优势不显著 | 直接压低 Evidence 与 Significance 评分 `[C001]` |
| 4. Graft 保留多步编排前缀并有效做多步残差路由（Abstract; §1; §5.3; §6; Table 10） | Table 10：$K\ge 2$（仅占 37.8%）在 $\lambda=.002$ 下 $+6.62$ pp 来自固定前缀 `Last-glm-5.4`，路由仅 $+0.35$ pp（1/287 题）；在主设定 $\lambda=.01$ 下 `Graft Cascade/Hybrid`（$.5238/.5405$）落后于固定臂 `Last-glm-5.4`（$.5453$）、`Pre-Exec`（$.5620$）与 `CR T1+2`（$.5704$） | **偏弱（weak）：** 前缀价值确凿但归功于冻结策略而非 Graft 路由；多步主设定路由实际跑输固定基线 | 动摇「多步编排器残差路由」的核心定位 `[C002]` |
| 5. `Graft v2` 消除了全部「15/15 Token $\lambda\ge .015$ Base regressions」（§5.3; Tables 7–8 captions） | Table 8 显示 `Graft v1` 在 Token $.015/.020$ 均值（$.5153/.4804$）显著高于 `Base`（$.4763/.4650$），仅 $.030$ 低于 `Base`（$.4338$ vs $.4423$） | **与表内数据矛盾（contradicted）：** 数学上不可能 15/15 格全回归至/低于 Base | 必须核对原始逐 split 表并纠正表述 `[C005]` |
| 6. Anytime-valid 认证保证跨轮非回归、零 trap 泄漏，且 `DC-ONS` 理论上并实证上提升小效应检验效能（Abstract; §4 Thm. 1 & Cor. 1; §5.5; Tables 3 & 16） | Thm. 1 与 Cor. 1 的 FWER 证明无误，5k 压测 FWER $\le 2.54\%$，200/200 拦截 32-token trap，倾斜/合成流上 `DC-ONS` 降样本 12–31%。但 Cor. 1 效能收紧无附录证明且 S1 置换冷启动反而慢于 `Orig-BCS`（218.5 vs 188）；S4-R3 停滞（HOLD）；`Shadow-then-Promote` 在 S1 总效用跌至 $.5314$ | **混合支撑（adequate on FWER / flawed in Cor. 1 / weak on multi-round practicality）：** FWER 严格，但 Cor. 1 存在未证条款且多轮认证在现实样本量下过保守 | 修复 Cor. 1 并校准序贯升级实用性表述 `[C004, C006]` |

---

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

- **实验设计与协议公允性评价：**
  - **优点：** 四领域任务覆盖较均衡（每域 190 盲测题），程序化评测消除 LLM-as-a-judge 主观噪声，SHA-256 策略锁与离线命名空间有效杜绝超参窥探；历史 5-seed 基准与前瞻封存基准互补。
  - **关键缺口（均直接绑定核心主张）：**
    1. *决定性对比缺位：* 缺少利用相同 400–600 条离线反事实轨迹做轻量微调（SFT/LoRA/DPO）的基线 `[C002]`；Table 1 缺少对胜出基线 `CR (T1+2)` 与 `Pre-Exec PCA-32` 的 $n_{\text{stop}}$ 报告 `[C001]`；Table 7 缺少 `Cascade + Self-Verify` `[C003]`；Table 10 缺少主方法 `Graft (Auto-Mode)` `[C002]`；Appendix B 缺少 §3.3 承诺的多特征 VOI 与纯 `BYPASS` 独立消融 `[C005]`。
    2. *指标与成本口径偏差：* Table 1 主 `nAUACC` 积分上限 $c_{\max}=15.68$ 受劣质臂拉伸 `[C001]`；默认 $c_{\text{ver}}=0.0302$（墙钟 RTT）与计算/token 比（$0.3813\text{--}0.4492$）相差逾 12 倍，且 Token 定价豁免输入 token 偏袒 1-token prefill 校验 `[C003]`；5 次重划分共享同一 1,360 题池（约 56% 测试重叠），不可等同于 5 个独立分布 `[C001]`。
    3. *压力测试难度偏低：* 合成 32-token trap（29.1% 准确率，0.842 AUROC）过于明显，缺乏正常长度的隐蔽子域退化测试 `[C006]`。
- **统计处理评价：** 论文使用了配对 bootstrap（10k 单点 / 2k 前沿）、Holm 多重检验校正、200 次盲测流置换、200 次验证集自助重采样和 5,000 次 FWER 空假设模拟，统计工具箱规范且透明；但也正因这些规范检验，暴露出主封存基准上多数核心对比未达统计显著（$p > 0.05$）的事实 `[C001, C003]`。
- **证明审查评价：** Proposition 2、Theorem 1 与 Corollary 1 前两项证明规范可读；仅 Corollary 1 第三项缺失证明 `[C004]`。
- **可复核性评价：** Table 15、验证 prompt 模板、特征清单、6 位小数物理上界 $S_t$ 与 API 采集 UTC 窗口提供了良好的文档基础；但因未附匿名代码包，且缺失 `DC-EB`、`Skewed Synth.`、`tilted S4-R3`、`commercial-trap` 底层模型与 Token `c_loc(a_K)` 估计定义，加上商业 API 不暴露权重版本 ID，当前尚不足以独立完全复现所有表格（特别是 Table 16 与 5-resplit 细节） `[C005, C009]`。

---

## 11. 多视角评审与综合意见 / Reviewer Perspectives And Synthesis

*说明：以下多视角分析为单一审稿人在同一独立评审会话中基于不同审查维度（方法/理论、实证/评测、系统实用性）完成的综合推演，并非多位独立审稿人的投票或实证共识。*

| View | Decisive basis / concern IDs | Stance | What would change it |
| --- | --- | --- | --- |
| **Best-supported assessment（最受证据支持的综合判断）** | 肯定零新增模型跨家族校验的正交误差信号（$p<5\times 10^{-10}$）、严谨反泄漏规范与 Thm. 1/Prop. 2；但主封存基准 $\lambda=.01$ 排第 4 且 Hetero 优势不显著 `[C001]`、$K\ge 2$ 路由在 $\lambda=.01$ 跑输固定基线 `[C002]`、对自校验优势弱且怕高 prefill 成本 `[C003]`、存在 Cor. 1 证明缺失与 Table 8 数值矛盾 `[C004, C005]`、S4 多轮认证停滞 `[C006]` | **Borderline Negative (5/10)** | 修复 `[C004, C005]`，统一 `v1`/`v2` 为单一跨体制稳健方法，并在更强多步或第二编排器基准上建立统计显著增益 |
| **Strongest favorable reading（最强正面解读）** | 聚焦「面向演进模型池的防回归工程闭环」：5-seed 历史基准 5/5 胜出、S1 Equal 前沿显著领先（$p\le .038$）、5-resplit 固定费率 12/14 胜出、peer 校验即插即用稳定提升 CR，且实验极其诚实透明；若认为 S1 单次划分的 $n=760$ 功效有限，可将其视为有价值的系统与实证洞见论文 | **Borderline Positive (6/10)** | 依赖前提：`[C004, C005]` 为可快速修复的表述瑕疵，且读者接受「主要贡献在跨家族校验插件 + 安全工程协议而非全面显著超越 CR/Pre-Exec」 |
| **Strongest critical reading（最强批判解读）** | 剔除归功于固定前缀 `Last-glm-5.4` 的 $+6.62$ pp 与可单独复用的 `BettingLowerCS` 包装器后，Graft 自身复杂的 `Auto-Mode` 路由在主封存基准 $\lambda=.01$ 输给零 peer 的 `CR` 与 `Pre-Exec`、在真多步 $K\ge 2$ 输给固定臂 `Last-glm-5.4`，`v1` 在 Token 崩盘而 `v2` 全面回落，且连同 Cor. 1 未证条款与 Table 8 矛盾，整体增量不足以达 ICML 门槛 | **Weak Reject (4/10)** | 需通过统一改进版本在多步基准上显著击败 `CR+SelfVerify`、`Pre-Exec` 与离线 SFT/LoRA 基线，并彻底清除理论与表格瑕疵 |

**综合裁定：** 正反视角的核心分歧不在于数据真伪，而在于「严谨的工程卫生 + 真实的 1-token peer 正交信号」是否足以抵消「主基准上微弱/不显著/不统一的下游增益 + 多步任务薄弱 + 两处明确严谨性缺陷」。遵循 ICML 对主主张须有坚实证据且正式推论不容无证明条款的标准，在确认 `[C001]`–`[C006]` 尚未解决前，不能仅凭诚实的局限披露给出接收倾向；但鉴于核心信号真实且修改路径清晰，最终校准为 **5 / 10（Borderline Negative）**。

---

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
| :--- | :---: | :---: | :--- | :--- |
| Novelty / 新颖性 | 3 | 4 | §1, §2, §3.2–§3.3, §4, Table 1, Table 7 (`[C003, C007]`) | 扣分：组件多源自既有工作（CR、P(True)、Betting CS），`Auto-Mode` 相对 `CR+Peer` 无显著增益，且漏引 2026 同期 `CARvE`/`ZeroRouter`。改判：明确定位为精简统一的跨家族校验+安全适配框架，补齐 2026 近邻对比并证明超越 `CR+Peer` 的结构性机制价值。 |
| Soundness / 正确性 | 3 | 4 | §3.3, §4, Appendix A (A.1–A.4), Table 1, Table 8, Tables 11–12 (`[C001, C003, C004, C005]`) | 扣分：Cor. 1 含未证功率收紧条款；Table 8 与「15/15 Base regressions」矛盾；主表 `nAUACC` 上限 $15.68$ 失真且 Token 定价忽略输入 prefill 成本。改判：修正 Cor. 1 声明与 Table 8 矛盾，统一截断前沿与含输入 token 计费口径。 |
| Evidence / 证据 | 3 | 4 | §5.2–§5.6, Tables 1–4, Appendix B–E (Tables 5–14) (`[C001, C002, C003, C006]`) | 扣分：S1 主设定 $\lambda=.01$ 排第 4 且 Hetero 前沿无显著优势；61.7% 为 $K=1$ 且 $K\ge 2, \lambda=.01$ 输给 `Last-glm-5.4`/`CR`/`Pre-Exec`；`v1`/`v2` 分裂；对自校验 AUROC/Holm 效用不显著；缺失离线 SFT/LoRA 对照与多编排器验证。改判：提出单一统一版本在多步基准（及第二编排器/离线微调对照下）展现统计显著且稳健优势。 |
| Significance / 意义 | 3 | 4 | §1, §5.3, §5.5, §6, Tables 1, 3, 10, 12, 16 (`[C001, C002, C003, C006]`) | 扣分：单一编排器与末步限定窄化适用面；计算受限 $c_{\text{ver}}$ 下优势消退；多轮认证 S4-R3 停滞且需 2.1–5.3k 标注任务，760 题影子期损失 4.34 pp 总效用。改判：在高多步比例基准、真实计算费率与温和隐蔽退化场景下证明净收益与可落地的认证摊销方案。 |
| Clarity / 清晰度 | 3 | 5 | Abstract, §3.3, §5.3, §5.6, §6, Table 3, Fig. 2(b), Fig. 4 (`[C005, C008]`) | 扣分：摘要与实验节极度压缩形成缩写数字墙，Table 3 过载换列，§3.3 存在未兑现的附录消融指针，个别图标签轻度压盖。改判：重写精简摘要与 §5 叙事、拆分 Table 3、核对所有附录指针并微调图标签。 |
| Reproducibility / 可复核性 | 3 | 4 | §3.3, §5.1, Appendix F (Tables 15–16, p.23) (`[C005, C009]`) | 扣分：缺失 `DC-EB`、`Skewed Synth.`、`tilted S4-R3`、`commercial-trap` 底层模型与 Token `c_loc(a_K)` 定义；未提供匿名代码包且依赖无权重版本号的专有 API。改判：补全所有算法/分布/估计器定义并提供匿名离线复现代码与部分公开模型池对照。 |
| Ethics / Limitations / 伦理与局限 | 4 | 5 | §6, Impact Statement (pp.8–9), Appendix F (p.23) (`[C006]`) | 轻微扣分：局限与伦理声明整体诚实全面（已涵盖代理奖励对齐、发布后漂移、正则告警与 2.1–5.3k 样本限制），仅需更清晰区分合成 32-token trap 防御与真实生产安全保证，并修复 `Graft v2` 无截断 token 预测尾部（57,431）。 |

**Overall:** 5 | **Scholarly Confidence:** 4

**Recommendation:** borderline

**Verdict:** 当前手稿处于 **Borderline Negative（5/10）**，低于 ICML 接收线。其零新增模型跨家族 1-token 验证洞见、反泄漏盲测工程和 Theorem 1/Proposition 2 具备扎实价值，但主封存基准 $\lambda=.01$ 排第 4 且多数前沿差异不显著、`v1`/`v2` 性能分裂、真多步 $K \ge 2$ 主设定落后于固定基线、以及 Corollary 1 证明缺失与 Table 8 内部数值矛盾共同阻碍了接收。若作者能修复全部理论/表格硬伤、将 `v1`/`v2` 合并为跨定价体制零 trap 泄漏的单一方法，并在真实多步场景与离线微调基线对比中补强显著证据，裁定有望上移至 Borderline Positive / Weak Accept（6–7/10）；反之若核查发现 `15/15` 存在更深数据口径问题或在高计算成本/多步基准下无法超越 `CR+SelfVerify` 与 `Pre-Exec`，则可能下移至 Weak Reject（4/10）。

### Score-Change Conditions

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| Raise score | 修正 Corollary 1 未证条款与 Table 8「15/15」矛盾，补全 Table 16 缺失定义与 §3.3 消融；推出统一版 Graft（无 `v1`/`v2` 分裂、S3 trap 0.00%）；补齐 `CR`/`Pre-Exec` 的 $n_{\text{stop}}$、`CR+SelfVerify` 5-resplit 及离线 SFT/LoRA 对照，并在 $K\ge 2$ 或第二编排器上验证稳定统计显著优势 | Soundness, Evidence, Reproducibility, Significance | 可望提升至 6–7/10（不保证，视新增实验结果而定） |
| Lower score | 复核逐 split 数据后发现 Table 8「15/15」矛盾源自评测口径错误，或在纳入真实输入 token 计费、隐蔽局部退化或离线 SFT/LoRA 对照后 Graft 相对 `CR (T1+2)` / `Pre-Exec` 无实质净优势 | Soundness, Evidence, Significance | 可能降至 4/10（Weak Reject） |
| No quick change | 跨多编排器架构（非仅 9B Conductor）、非程序化奖励场景、以及小样本多轮序贯认证（解决 S4-R3 需数千任务瓶颈）的根本性突破 | Significance, Novelty | 需实质性新研究工作，难以在单次 rebuttal 内彻底解决 |

---

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. **【针对 `[C005]` 内部数值矛盾 — 澄清与勘误】** Table 8 显示 5-resplit 下 `Graft v1 (Auto)` 在 Token $\lambda=.015$ 均值为 `.5153`（vs `Base` `.4763`）、$\lambda=.020$ 均值为 `.4804`（vs `Base` `.4650`），仅在 $\lambda=.030$ 低于 `Base`（`.4338` vs `.4423`）。请列出 5 个重划分 $\times$ 3 个高 $\lambda$ 共 15 个格子的逐 split 数值，解释为何多处声称 `Graft v2` 消除了「all 15/15 Token $\lambda \ge .015$ Base regressions」？该 15/15 究竟统计的是什么事件？
2. **【针对 `[C004]` 理论严谨性 — 修订与补证】** Corollary 1 声称 `DC-ONS-Betting`「tightens small-effect power under skewed costs (Appendix A)」，但 Appendix A.4 并无此结论的证明，且 §5.5 显示其在 S1 200 置换上的冷启动中位停止步数慢于 `Orig-BCS`（218.5 vs 188）。作者能否给出该效能收紧的严格数学条件与证明，还是愿意将其移出正式 Corollary 改为实证 Remark？
3. **【针对 `[C001]` 与 `[C003]` 主实验统一性与公平性 — 补充支撑】** (a) 为何 Table 1 对在 $\lambda=.01$ 胜过 `Graft Auto` 的 `CR (Tier1+2)` 与 `Pre-Exec PCA-32` 未报告认证步数 $n_{\text{stop}}$，能否补全？(b) 能否补齐 S1 Equal `nAUACC` 上 `Graft Auto` 对 `CR (Tier1+2)` 的配对 bootstrap $p$ 值，以及 Table 7（5-resplit）上的 `Cascade + Self-Verify` 结果？(c) 能否给出一个**单一统一方法**（不需在 `v1` 与 `v2` 间二选一），在固定费率、Token（含真实输入+输出 token 计费）与计算受限 $c_{\text{ver}}$ 下均同时保持 0.00% trap 泄漏且优于基线？
4. **【针对 `[C002]` 多步价值与离线适配对照 — 实质性实证补充】** (a) Table 10（$K \ge 2, n=287$）为何未列出主方法 `Graft (Auto-Mode)`？为何在主设定 $\lambda=.01$ 下 `Graft Cascade/Hybrid`（$.5238/.5405$）反而在真多步任务上落后于固定臂 `Last-glm-5.4`（$.5453$）与零 peer 基线 `CR (T1+2)`（$.5704$）？(b) 既然 Graft 已在 400–600 题上采集了完整反事实轨迹，使用完全相同的离线反事实数据对 9B Conductor 末步选择头做轻量离线 SFT/LoRA（零在线 rollout）表现如何？
5. **【针对 `[C005]` 与 `[C009]` 复核细节 — 澄清】** 请给出 Table 16 中 `DC-EB`、`Skewed Synth.` 与 `tilted S4-R3` 的精确定义，明确 `commercial-trap` 对应的底层模型，说明 Eq. (4) 在 Token 定价下对未执行 $c_{\text{loc}}(a_K)$ 的估计方式，并确认剔除 47 条 GLM 内容过滤响应后 MuSiQue 结论是否稳定。
6. **【针对 `[C006]` 隐蔽退化测试 — 补充支撑】** 除极端的 32-token 截断 trap（29.1% 准确率）外，若某一商业端点保持正常输出长度、仅在单个领域（如 TACO 或 DAPO）隐蔽退化 5–10 pp，Graft 的静态路由防误导能力与 `BettingLowerCS` 拦截样本量表现如何？

---

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| `[C004]` | P0 / critical-to-fix (major) | 将 Corollary 1 中未证明的「tightens small-effect power」移出正式推论改为实证 Remark（或补齐严格分布条件与证明），并补引 Cutkosky & Orabona (2018) 及说明 $U_t \le |L_t|$ | 消除正式理论环境中的无证明硬伤，守住 ICML 理论正确性底线 | `unresolved` (v1 review) |
| `[C005]` | P0 / critical-to-fix (major) | 核查并修正 Table 8 与正文/表注中「15/15 Token Base regressions」的数值矛盾；补齐 §3.3 承诺的多特征 VOI 与纯 `BYPASS` 独立消融（或更正指针）；在 Appendix F 定义 `DC-EB`、`Skewed Synth.`、`tilted S4-R3`、`commercial-trap` 底层模型，修正 `Fusion-1Peer (18d)` 共线特征并附匿名复现代码 | 消除直接可见的内部矛盾与复核黑盒，维护实验可信度 | `unresolved` (v1 review) |
| `[C001]` | P1 / decisive (major) | 融合 `v1` 与 `v2` 优点形成单一统一默认方法（截断 log-Ridge 尾部 + 保持 S3 零 trap 泄漏）；在主表采用合理截断成本上限并补齐 `CR (T1+2)` 与 `Pre-Exec PCA-32` 的 $n_{\text{stop}}$ 及缺失 $p$ 值 | 解决无单一版本跨体制胜出与主表不显著/不对称的核心拒稿风险 | `unresolved` (v1 review) |
| `[C002]` | P1 / decisive (major) | 补齐 Table 10 的 `Auto-Mode` 并定位修复 $K\ge 2, \lambda=.01$ 输给 `Last-glm-5.4`/`CR` 的原因；补充相同 400–600 条离线反事实数据上的离线 SFT/LoRA 对照，并尽可能扩展至第二个编排器或更高多步占比评测集 | 支撑论文「适配多步 RL 编排器」而非仅单步路由的核心价值主张 | `unresolved` (v1 review) |
| `[C003]` | P1 / decisive (major) | 在 5-resplit Table 7 补齐 `Cascade + Self-Verify`；在 Token 定价中纳入输入 prefill token 成本并给出真实计算预算下的对比；按实际统计显著性校准「跨家族胜过自校验」与 `Auto-Mode` 相对 `CR+Peer` 的叙事 | 避免审稿人因成本口径偏袒与过度宣称而扣除新颖性与正确性分 | `unresolved` (v1 review) |
| `[C006]` | P2 / important (major) | 增加一个正常输出长度、局部子域 $-5$ 至 $-10$ pp 退化的隐蔽漂移压测；在摘要与引言清晰限定序贯认证的大流量摊销与晋升前前提 | 提升安全认证实验的现实说服力，消除「S4 仅晋升一轮」与摘要表述的落差 | `unresolved` (v1 review) |
| `[C007]` | P3 / refinement (minor) | 在 §2 补充与 `CARvE`（ICML 2026）和 `ZeroRouter`（AAAI 2026）的精准区分；正式投稿时替换 `icml2027.sty` | 完善 2026–2027 最新演进模型池路由谱系定位与模板合规 | `unresolved` (v1 review) |
| `[C008]` | P3 / refinement (minor) | 精简摘要与 §5.3/§5.6/§6 数字墙，拆分 Table 3，统一 Table 1 前导零，微调 Fig. 2(b) 与 Fig. 4 标签位置 | 显著降低审稿人阅读阻力，突出真正成立的核心贡献 | `unresolved` (v1 review) |
| `[C009]` | P3 / refinement (minor) | 明确 Eq. (4) 在 Token 定价下对 $c_{\text{loc}}(a_K)$ 的估计方式，并在附录报告剔除 47 条 GLM 内容过滤样本后的 MuSiQue 敏感性检验 | 封闭最后几处局部实现与外部效度细节 | `unresolved` (v1 review) |
