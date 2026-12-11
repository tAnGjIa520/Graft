# CCFA Academic Paper Review Report (ICML 2027)

## 1. 评审信息与范围 / Review Information

```text
Template: ccfa-review-1
Mode: full (scientific + writing/format audit)
Detail level: detailed
Rubric: generic-7 (+ ICML 2027 venue alignment & CCFA Writing Review Rubric 1-5)
Venue/year/track: ICML 2027 (Main Conference, Double-Blind Review)
Contribution type: Empirical Method + System Framework + Theoretical Analysis (LLM Orchestration / Routing / Safe Adaptation)
Field: Machine Learning / Multi-LLM Orchestration, Routing & Cascading, Anytime-Valid Statistical Certification
Paper title: Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression
Paper slug: graft-adapting-trained-llm-orchestrators
Source version: Submitted manuscript PDF (16 pages: 8-page main body + Impact Statement/References pp. 9-10 + Appendices A-F pp. 11-16) and full LaTeX sources
Input format: pdf + tex + sty + bib (compiled PDF inspected page-by-page alongside raw .tex/.bib/.sty)
Materials read:
  - main.pdf (all 16 pages, including screenshots, layout, typography, figures, tables, equations, Impact Statement, References, Appendices A-F)
  - main.tex, icml2026.sty, references.bib
  - sections/01_intro.tex, 02_related.tex, 03_method.tex, 04_theory.tex, 05_experiments.tex, 06_discussion.tex, appendix.tex
  - figures/fig1_overview.tex, fig2_pareto.tex, fig3_domains_and_ablation.tex, fig4_safety_and_s4.tex
Materials missing:
  - Author code repository, evaluation scripts, lock JSON artifacts, and raw task-level logs (promised upon publication in Impact Statement)
  - Official ICML 2027 LaTeX style kit (not yet issued; manuscript uses unmodified icml2026.sty)
Privacy boundary: Strict double-blind isolation; only submitted manuscript files inspected; zero private manuscript text pasted into web searches
Search permission: Public-safe keyword search used solely to verify closest prior work and venue guidelines
```

**评估范围说明：** 本报告基于提交稿件的完整正文、参考文献、附录证明、图表与 LaTeX 源码执行完整科学评审与写作/格式审计。因代码与原始日志未随匿名投稿提供，所有计算复核均严格以稿件内公开呈现的公式、数值、统计量与实验协议为准；未提供材料作为覆盖范围边界单独标注，不据此推定存在缺陷。

---

## 2. 总体结论与关键理由 / Expected Review Outcome

**总体立场：** **Borderline Reject（`5 / 10`，边界偏拒）** | **学术置信度（Scholarly Confidence）：`4 / 5`** | **写作与呈现评分：`3.63 / 5.00`（中等风险）**

**核心贡献价值：** 本文切中一个真实且日益紧迫的工程与机器学习痛点——当底层外部模型池演化（新增旗舰模型、价格变化、静默性能退化）时，已通过强化学习训练好的多模型编排器（如 Conductor）如何无损适配。论文提出的 **Freeze-and-Graft** 思路简洁优雅：冻结原有编排器与本地异构模型池以保留多步前缀结构，零新增模型/零验证器训练地复用现有本地异构同行（peers）执行 1-token prefill $\mathrm{P}(\text{Yes})$ 交叉核验并做折内分家族校准，再以基于 Waudby-Smith & Ramdas (2024) 鞅边界的 `BettingLowerCS` 实现多轮随时有效非退化认证。论文的反泄漏实验规范（零重叠面板、SHA-256 锁定、离线命名空间盲测、完整 21 格无过滤汇报与主动披露失败边界）在顶会投稿中尤为难得。

**决定当前立场的关键阻碍：**
1. **核心经验优势区间偏窄且面对朴素基线竞争力不足 `[C001]`：** 在完整 21 格盲测扫描（Appendix Table 5）中，完全不做逐查询路由、零核验、零能力头的极简基线 `Best Last-New` 在 **13 / 18** 个非零 $\lambda$ 单元中击败了论文的统一推荐策略 `Graft (Auto-Mode)`（1 格打平、仅 4 格胜出），并在 Token 定价前沿 nAUACC 上同时领先密封版（`0.6578` vs `0.6517`）与锁后均值诊断版（`0.6578` vs `0.6563`，且 Table 6 中 `DeOrch CA Tuned` `0.6576` 亦反超 `Graft Auto`）；主表（Table 1）Hetero 重点工况上的点效用增益对 `Single-glm-5.4`、`Last-glm-5.4` 与 `DeOrch` 均未达 $p<0.05$ 统计显著性（$p=0.209, 0.264, 0.086$），且摘要突出的 $K \ge 2$ 上 `+6.97 pp` 收益中 `+6.67 pp` 仅来自冻结前缀（`Last-glm-5.4` 已达 `66.6%`），Graft 残差路由本身仅贡献 `+0.30 pp`。
2. **验证广度有限与关键对照缺失 `[C002]`：** 前瞻实验仅覆盖单一编排器（`Conductor 9B`）且其中 **61.7%（469/760）** 为单步任务（$K=1$），退化为常规单模型路由/级联问题；动机审计中 9B `Dr.GRPO` 因 HTTP 429 限流中止而非收敛失败，且缺失简单锁死缓解（新 worker logit 偏置热启动/熵正则）、`SFT/LoRA + BettingLowerCS`、`Cascade Routing`（Dekoninck et al., 2025）以及 Exp 2b 中的 `DeOrch + BettingLowerCS` 对照。
3. **跨表数值不一致与 Exp 4 机制/阈值混杂 `[C003]`：** `Graft (Cascade)`（默认 `Fusion-2Peer`）在 Table 1 中 Hetero nAUACC 为 **`0.6460`**，在 Table 4 与 Appendix Table 11 中却为 **`0.6446`**（同表 `Tier1+2` 严格一致为 `0.6302`），存在未解释的内部数值矛盾；同时 Figure 3(b) 显示独立 `Self-Verify` AUROC（`0.7178`）反而高于独立 `2-Peer`（`0.7095`）与 `1-Peer`（`0.6629`），削弱了“自偏好导致同行核验天然优于自检”的动机叙述，且 $\lambda=0.002$ 下 `+0.0339` 路由优势严重混杂了验证集 $\theta=0.10$ vs `0.06` 离散锁定差异。
4. **认证效用损耗、Hybrid 近似粗糙与 Token 成本建模缺陷 `[C004]`，以及多项复现关键细节缺失 `[C005]`：** `Shadow-then-Promote` 在 $\lambda=0.01$ 处总效用跌至 `0.5314`（低于所有基线），顺序升级 S4-R3 在 $n=254$ 上无法认证 `+2.16 pp` 旗舰升级；Token 定价在均值修复后于 $\lambda=0.020$ 仍退化低于 `Base`；历史 985 任务基准设定、Table 1 的 $\delta$ 与任务到达序列、$T_{\max}=6,144$ 截断执行与 `Token Ratio` 公式均未在正/附录中给出。

**置信度总结：** 全部 16 页 PDF、全部 `.tex/.sty/.bib` 源码及所有数学证明均已逐行核验，数学与内部数值核对高度确信；仅因代码与历史 985 基准原始设定未随稿提供，置信度定为 `4 / 5`。

---

## 3. 预审与投稿适配 / Desk Rejection Assessment

### 预审检查记录

```text
Check: Paper Length (ICML 8-page main body limit)
Status: pass
Evidence: main.pdf 正文（Title/Abstract + §§1-6）严格止于第 8 页右栏末尾（line 439）；Impact Statement 与 References 位于第 9-10 页（按 ICML 规则不计入 8 页上限），Appendices A-F 位于第 11-16 页（单栏）。
Consequence: 完全满足 ICML 8 页正文上限，无超页 desk-reject 风险。
Required action: 无（维持在 8 页内；修订时注意避免溢出至第 9 页）。

Check: Topic Compatibility (ICML 2027)
Status: pass
Evidence: 研究主题涵盖多 LLM 编排、成本感知路由/级联、残差延迟决策与随时有效统计认证（§§1-4），与 ICML 机器学习系统、在线/序贯统计推断及 LLM 推理优化方向高度契合。
Consequence: 主题完全适配 ICML 社区。
Required action: 无。

Check: Minimum Quality & Required Sections
Status: pass
Evidence: 具备完整摘要、引言、相关工作、方法与算法、理论分析及完整证明（Appendix A）、四组主/消融实验、明确局限性讨论（§6）、独立无编号 Impact Statement（p. 9，位于 References 之前）与完整参考文献。
Consequence: 达到完整可审稿件门槛。
Required action: 补齐 C005 所列复现信息与 C007 所列未定义符号。

Check: Policy / Anonymity / Template Compliance
Status: pass (with 1 minor pre-submission note)
Evidence: 使用未篡改的官方 icml2026.sty（内含 \ifmarginsmessedwith 检查且全稿无任何负 \vspace 或字号/页边距黑客修改）；作者/机构/邮箱均严格匿名（Anonymous Authors / anon@example.com），SHA-256 哈希与附录中无泄露身份的 URL、路径或自引线索；仅需在 ICML 2027 官方模板发布后将 icml2026.sty 替换为 icml2027.sty（当前 PDF metadata 中 pdfsubject 仍为 ICML 2026）。
Consequence: 无匿名性违规或格式篡改导致的 desk-reject 风险。
Required action: 提交 ICML 2027 正式系统前切换至官方 icml2027.sty。

Check: Prompt Injection And Hidden Manipulation Detection
Status: pass
Evidence: 逐行检查 main.tex、sections/*.tex、figures/*.tex 与 references.bib，未发现任何隐藏白字、注释指令或针对审稿人/LLM 的提示词注入。
Consequence: 稿件内容干净可信。
Required action: 无。

Check: Ethics And Reviewability
Status: pass
Evidence: Impact Statement（p. 9）正面讨论了认证依赖程序化奖励（proxy-grader misalignment）及上线后漂移需持续 canary 监控等风险；Appendix F 披露了 47 次 MuSiQue 提供商内容过滤及 Devstral-24B tokenizer regex 提示。
Consequence: 伦理与透明度合规。
Required action: 无。
```

### Desk Verdict

```text
Desk rejection risk: low
Reason: 严格满足 ICML 8 页正文上限、双盲匿名要求、Impact Statement 规范及无模板篡改标准；唯一格式注意事项为待官方发布后将 icml2026.sty 切换为 icml2027.sty。
Can be fixed before review? yes
```

### ICML Venue-Fit Analysis

```text
Venue: ICML 2027
Venue family: ICML (CCF-A, General Machine Learning)
Primary scoring dimensions: Technical quality/soundness, significance, novelty/originality, clarity, reproducibility, fit to ML
Evidence package expected: 扎实的理论边界或机制洞见、覆盖多个编排器/强基线的广度实证、严格统计显著性检验、清晰的消融与诚实的失效边界分析
Likely reviewer taste: 高度欣赏清晰的问题建模、零新增模型的轻量交叉核验巧思、严谨的鞅非退化证明以及极高透明度的反泄漏实验纪律
Likely AC concern: 面对极简零路由基线 Best Last-New 在 13/18 单元落败、主工况点效用缺乏统计显著性、单编排器且 61.7% 任务为单步 (K=1) 是否足以支撑面向“多步 RL 编排器演化”的通用 ICML 贡献
Biggest mismatch risk: 将一个工程纪律极强、但在当前设定下仅在特定定价/低 λ/高风险子区显著占优的终端级联适配器，包装为跨全部成本前沿全面压制所有基线的通用编排演化方案
Writing moves that improve fit: 精确收窄核心主张至验证充分的工况，明确拆解“冻结前缀收益”与“残差路由收益”，消除 Table 1/4 数值矛盾，补齐关键基线与复现规格
```

---

## 4. 论文摘要与贡献拆解 / Summary And Contributions

**研究问题：** 当一个已针对固定本地异构模型池 $\mathcal{W}_{\text{old}}$ 训练完成的强化学习多智能体编排器 $\pi_{\text{old}}$（如 Conductor）在部署后遭遇模型池演化（新增更强商业旗舰模型、定价变动、或上线静默退化端点）时，现有两条路径均陷入困境：（1）**继续 RL 训练锁死（Selection lock-in）**，因新 worker 初始概率 $\pi_0(D) \ll 1$ 难以被 GRPO 探索；（2）**执行前路由瓶颈（Pre-execution bottleneck）**，仅凭提示词在执行前预测黑盒专家相对收益噪声过大，易在成本升高或面对欺骗性端点时退化。

**核心机制（Graft）：** 论文提出一种执行期残差适配框架，包含三个紧密耦合的组件：
1. **结构保留与零新增模型 1-Token 本地同行核验（§3.1–§3.2）：** 完全冻结 $\pi_{\text{old}}$ 与本地三家族模型池 $\mathcal{W}_{\text{old}}$（`Devstral-24B`、`Gemma-27B`、`Qwen3-32B`），保留编排器生成的工作流前缀 $1\dots K-1$；在本地运行完成后，融合 34 维零调用遥测特征（`Tier1+2`）与同池非作者本地模型在 1-token prefill 下输出的 $\mathrm{P}(\text{Yes})/\mathrm{P}(\text{No})$ 对数几率（中位 RTT 成本 $c_{\text{ver}} = 0.0302$），通过 5 折嵌套两阶段堆叠（分家族 Platt 校准 + Stage-2 融合）得到失败检测概率 $\hat p_{\text{det}}$，并基于 6 簇球面 $k$-means 构造紧凑专家能力头 $\hat p_m$（Joint / Conditional 按嵌套 OOF Brier 自动择优）。
2. **成本感知混合残差路由（§3.3）：** 在效用 $U_\lambda = R - \lambda C$ 下提供 `Cascade`、`Selective-Verify`（仅在 $\hat p_{\text{tier}} \in [w_L, w_H]$ 时触发同行核验）与 `Hybrid`（在本地第 $K$ 步前比较 \textsc{Bypass}、\textsc{Keep} 与近邻估计的 \textsc{Cascade} 预期收益）三种嵌套策略，由统一部署策略 `Graft (Auto-Mode)` 在验证集 $\mathcal{D}_{\text{val}}$ 上联合锁定 $(\text{mode}, \theta, [w_L, w_H])$，若验证增益 $\le 0$ 则回退至 $\theta=\infty$（`Base`）。
3. **多轮随时有效非退化认证（§3.4, §4）：** 在独立盲流上对候选策略与现役策略的成对效用差施加预承诺物理界 $S_t = 1 + \lambda\Delta C_{\max, t}$，使用单侧预测插入式下注超鞅 `BettingLowerCS`（Waudby-Smith & Ramdas, 2024）配合 $\delta_t = \delta/(t(t+1))$ 控制跨轮家族错误率 $\mathrm{FWER} \le \delta$，并在 `Shadow-then-Promote` 模式下于停止时刻 $n_{\text{stop}}$ 前始终服务现役策略。

**贡献类型：** 经验方法与系统框架（主贡献）+ 理论分析（支撑贡献：Propositions 1–2 与 Theorem 1）。

**主要声称与支撑组件区分：**
- **核心主贡献：** 冻结编排前缀 + 零新增模型 1-token 跨家族本地同行核验与校准融合（§3.2），以及基于 `BettingLowerCS` 的多轮随时有效升级认证（§3.4, Thm. 1）。
- **支撑组件：** 表格型 Softmax GRPO 锁死逃逸时间下界（Prop. 1）、执行期 VOI 与沉没成本边界（Prop. 2）、`Hybrid` / `Auto-Mode` 路由规则（§3.3），以及 SHA-256 密封的四领域 1,360 任务评估面板（§5.1）。
- **论文宣称的核心发现：** （1）统一 `Auto-Mode` 在三种定价前沿（Hetero/Equal/Token）上击败全部 8 个 `DeOrch-Multi` 变体并在 $\lambda=0.002$ 下多步计划（$K\ge 2$）超越 `Single-glm-5.4` `+6.97 pp`；（2）在历史 5 种子 985 任务上 5/5 工况胜出；（3）将静态陷阱路由压至 `0.00%` 且在锁后静默退化下保持 `0.00%` 服务退化；（4）在对称 15 维能力头及高达 $c_{\text{ver}}=0.4492$ 的计算受限 prefill 费用下，跨家族核验仍显著优于仅遥测与自检级联。

---

## 5. 主要优势 / Strengths

1. **精准切中多 LLM 编排演化痛点，问题分解清晰：** 论文清晰揭示了前沿单模型迭代与 RL 编排器（Conductor / Fugu）之间的现实冲突，并将失败归纳为“继续 RL 选型锁死”与“执行前信息瓶颈”两个正交维度（§1, pp. 1–2），动机自然且具有实际系统意义。
2. **零新增模型的 1-Token 跨家族本地同行核验设计简洁而实用：** 在不引入任何外部验证器或额外 GPU 模型托管的前提下，直接利用本地池中已常驻的异构模型家族做 1-token prefill $\mathrm{P}(\text{Yes})$ 交叉核验（中位 RTT 仅为本地生成的 `0.0302`），并敏锐诊断出跨家族原始 log-odds 高达 $>4\times$ 的尺度异质性（`+7.0` / `+29.25` / `+15.5`），通过折内两阶段分家族校准有效释放了融合信号（§3.2, p. 3；§5.6, Table 4 & Fig. 3(b)）。
3. **理论推导清晰严谨，多轮非退化认证无分布假设依赖：** Appendix A.1–A.3 的数学推导干净简洁；尤其是 Theorem 1（§4, Eq. 11–12；Appendix A.3）严格复现 Waudby-Smith & Ramdas (2024) 预测插入式下注超鞅，且经审稿人逐项求导复核，其反演界所涉函数 $M_{t,n}(m)$ 在 $(0,1]$ 上确为连续单调非增，保证在检测器或能力头任意误设的情况下仍满足跨轮 $\mathrm{FWER} < \delta$。
4. **罕见高标准的防泄漏实验纪律与结果透明度：** 前瞻 1,360 任务面板做了零 ID 与 NFKC 题目去重审计、按固定种子分层、在离线 Linux 网络命名空间（`unshare --net`）中提交 SHA-256 锁后一次性盲测，全部 6,064 次盲测 API 调用零传输错误并如实审计了 47 次 MuSiQue 内容过滤（§5.1, Appendix F）。同时，作者毫无遮掩地给出了全部 21 格无过滤结果（Appendix Table 5）、如实报告未显著的 $p$ 值（$0.209, 0.264, 0.086$）、明确区分密封锁结果与锁后 Token-Mean 诊断（Table 6）、主动披露 S4-R3 保守未晋升（Table 3）以及高达 $c_{\text{ver}}=0.4492$ 的 prefill 费用压力测试（Table 10）。这种科研诚信值得高度肯定。

---

## 6. 主要问题与严重程度 / Major Concerns

### C001: 完整 21 格工况下相对极简基线 `Best Last-New` 多数落败，主工况点效用缺乏统计显著性，且摘要对多步增益归因偏宽

```text
Type / 类型: unsupported_claim
Severity / 严重程度: major (P1)
Location / 位置: Abstract (p. 1, lines 38-47); §1 (p. 2, lines 94-109); §5.3 & Table 1 (pp. 6-7, lines 275-346); Appendix B Tables 5-6 (pp. 12-13, lines 605-670); Appendix C Table 8 (p. 13, lines 693-703)
Evidence / 证据:
  1. 在完整 21 格盲测结果（Appendix Table 5）中，与零核验、零逐查询路由、仅靠验证集选定单一新模型替换终端步的极简基线 `Best Last-New` 相比，论文统一推荐策略 `Graft (Auto-Mode)` 在 18 个非零 λ 单元中落败 13 格、打平 1 格（Equal λ=0.005: .6384），仅胜出 4 格（Hetero .002/.010、Equal .002 仅 +0.0010、Equal .030）。即便在 3 种 Graft 模式中事后择优，`Best Last-New` 仍在 12/18 个非零 λ 单元占据最高或并列最高效用。
  2. 在 Token 定价前沿 nAUACC 上，`Best Last-New`（0.6578）同时击败密封版 `Graft Auto`（0.6517，Table 1）与锁后均值诊断版 `Graft Auto`（0.6563，Table 6）；且在同等均值修复后，Table 6 显示 `DeOrch CA Tuned` Token nAUACC 升至 0.6576，同样超过 `Graft Auto`（0.6563），但正文 §5.3（line 80）仅强调了 `Graft Auto` 提升至 0.6563 而未提及 `DeOrch` 与 `Best Last-New` 在同表中均高于 `Graft Auto`。
  3. Table 1 的 Hetero 主工况点效用对比中，`Auto-Mode`（0.6567）在 λ=0.002 下相对 `Single-glm-5.4`（ΔU=+0.0201, 95% CI [-0.0113, +0.0506], p=0.209）与 `Last-glm-5.4`（p=0.264）均不具统计显著性，相对 `DeOrch CA Tuned`（0.6448, ΔU=+0.0119）未报 p 值；在 λ=0.01 下，`Hybrid` 对 `DeOrch CA Tuned`（ΔU=+0.0218, p=0.086）亦未达 0.05 显著性，`Auto-Mode`（0.5748）距 `DeOrch` 更近（+0.0171）且低于固定臂 `Last-flash`（0.5868）。Hetero nAUACC（0.6471）仅汇报了相对单臂固定模型（其前沿退化为单条弦）的显著 p 值，未汇报对 `DeOrch CA Tuned`（0.6416, +0.0055）或 `Best Last-New`（0.6414, +0.0057）的显著性检验。
  4. 摘要与引言以 “+6.97 pp over Single-glm-5.4 on multi-step workflows at λ=0.002” 作为亮点，但 Appendix Table 8 显示在 K>=2 子集（n=287）上，不做任何核验与路由、仅保留 Conductor 前缀并固定使用 `glm-5.4` 的 `Last-glm-5.4` 已达 66.6%（+6.67 pp），Graft 残差路由本身仅增加 +0.30 pp 准确率（+0.0046 效用），且在 K>=2、λ=0.01 下 `Last-glm-5.4`（0.5453）反超 `Graft Cascade`（0.5238）与 `Graft Hybrid`（0.5405）。
Countercheck / 反证复核: 核查了 §5.3、§5.4（Table 2）、Table 1 与 Appendix Tables 5/6/8。确认作者在 §5.3 中确实如实说明 `Best Last-New` 赢得 12/18 非零 λ 单元、公开报告了不显著的 p 值、提供了 200 次验证集自举稳定性（λ=0.002 胜率 92.0%/87.5%，λ=0.01 胜率 74.5%/54.5%）、在 Equal nAUACC 上相对 `DeOrch CA Tuned`（p=0.0020）和 `Best Last-New`（p=0.0110）显著胜出，且在历史 5 种子高成本比 κ∈{10,20} 下全部胜出（Table 2）。反证表明作者并非隐瞒数据，但客观数据仍证实 Graft 在中等及偏高 λ 与 Token 定价下大面积不敌极简 `Best Last-New`，且主表 Hetero 收益显著性不足。该问题保留为 major。
Judgment / 判断: 直接削弱论文“统一 Auto-Mode 全面主导三大定价前沿”的中心实证主张；审稿人与 AC 会质疑增加 1-token 同行核验、两阶段校准、6 簇能力头与多模式锁定后，为何在 13/18 个非零 λ 工况下反而不如“冻结前缀 + 验证集挑单个最优新模型”。
Criterion / 维度: Evidence / 证据；Significance / 意义；Claim-evidence alignment
Resolution / 解决或改判条件: (1) 补报 Hetero nAUACC 下 `Auto-Mode` 对比 `DeOrch CA Tuned` 与 `Best Last-New` 的配对自举 p 值与 95% CI；(2) 定位并改进 Graft 在 λ>=0.015 及 Equal λ∈{.01,.015} 落败于 `Best Last-New` 的根因（主要是 Cascade 沉没本地第 K 步成本且 Hybrid 预执行跳过头太弱）；(3) 将摘要、引言与 §5.3 表述精确校准：明确区分冻结前缀贡献（+6.67 pp）与残差路由贡献（+0.30 pp），并如实交代 Table 6 中 `DeOrch` 与 `Best Last-New` 的 Token-Mean nAUACC。
Status / 状态: unresolved
```

### C002: 实验覆盖广度不足（单编排器且 61.7% 为单步计划）且缺失决定性对照基线

```text
Type / 类型: unsupported_claim
Severity / 严重程度: major (P1)
Location / 位置: §1 (p. 1, lines 28-45); §2 (p. 2, lines 80-100); §3.1 (p. 3, lines 136-142); §5.1-5.2 & §5.5 (pp. 5-6, 8); §6 (p. 8, lines 435-439); Appendix C (p. 13, lines 656-703)
Evidence / 证据:
  1. 单编排器与高比例单步任务：全部前瞻实验（S1-S4, Exp 1-4）仅基于单一 9B `Conductor` 与单一 3 模型本地池；更关键的是 Appendix C（line 160）披露盲测 760 题中 K=1（单步计划）占 469 题（61.7%）、K=0（无效计划）占 4 题，真正多步工作流（K>=2）仅占 37.8%（287 题）。在占多数的 K=1 上，问题本质上退化为普通单模型路由/级联，且 λ=0.002 下 `Single-glm-5.4`（0.6750）优于 Graft（0.6688）。
  2. 动机审计与继续 RL 基线不充分：§5.2（line 25）中 9B `Conductor` 的成本感知 Dr.GRPO 仅运行 12 步就因商业 API 的 HTTP 429 速率限制中断，这属于 API 配额工程限制而非算法无法收敛的证明；同时 7B 与 9B 继续 RL 均未测试最基本的锁死缓解基线（如新 worker token logit 偏置热启动至均匀先验 π_0(D)=1/|W'|、熵正则项、或用同批 400 条 D_train 反事实样本做 SFT 热启动再 RL）。
  3. 缺失强力可比基线：(a) §3.1 仅口头排除了在 D_train (n=400) 上对编排器做轻量离线 SFT/LoRA（再外包 `BettingLowerCS`）而未实测；(b) 理论部分 Prop. 2 直接扩展自 Cascade Routing（Dekoninck et al., 2025），但实验未纳入 Cascade Routing、RouteLLM（Ong et al., 2025）或 GraphRouter（Feng et al., 2025）作为终端步路由/级联对照；(c) AutoMix 仅保留 1-token 自检而未测试原始多采样/POMDP；(d) 唯一多专家基线 `DeOrch`（Wu & Lu, 2026）原本执行全工作流规划-分配解耦，本文将其限制在 Graft 的终端步冻结空间，但未在正文显式强调该适配限制；(e) Exp 2b（Table 3 中栏）将“未认证的 DeOrch”与“带 BettingLowerCS 认证的 Graft”直接对比，未包含 `DeOrch + BettingLowerCS` 对照，导致将与路由器无关的认证外包功劳（0.00% 服务退化）与 Graft 路由本身混为一谈（Table 1 已证明 BettingLowerCS 可直接套用于 DeOrch）。
Countercheck / 反证复核: 核查了 §5.1-5.2、§6（Limitations）与 Appendix C。确认作者在 §6 诚实列出了单编排器、61.7% K=1 与离线 SFT/LoRA + BettingLowerCS 留待未来工作，并在 Appendix C 说明了对全部 8 个 DeOrch 变体采用同一冻结前缀空间以实现受控比较。然而，局限性说明不能替代支撑中心主张（“克服继续 RL 锁死与预执行瓶颈的通用编排器适配框架”）所需的关键实证对照，尤其是 HTTP 429 中止的 9B RL 审计与 Exp 2b 缺失 `DeOrch + BettingLowerCS` 对照。该问题保留为 major。
Judgment / 判断: 在 ICML 评审标准下，单编排器 + 61.7% 单步任务 + 缺失关键强基线（锁死缓解 RL / SFT+BettingCS / Cascade Routing / Exp 2b 中 `DeOrch+BettingCS`）显著削弱了方法泛化性与对比说服力。
Criterion / 维度: Evidence / 证据；Novelty / 新颖性；Soundness / 正确性
Resolution / 解决或改判条件: (1) 在 Exp 2b 中补加 `DeOrch + BettingLowerCS` 对照，清晰拆分“认证包装器防退化”与“路由自身鲁棒性”；(2) 在相同 D_train (n=400) 上补测至少两类决定性基线：离线 LoRA/SFT（+ BettingLowerCS）与 Cascade Routing（Dekoninck et al., 2025）或带 logit 热启动/熵正则的继续 RL（解决 429 限流并完成训练）；(3) 补充第二套编排器或以多步工作流（K>=2）为主的基准验证泛化性。
Status / 状态: unresolved
```

### C003: Table 1 与 Table 4/11 存在内部数值矛盾，且 Exp 4 跨家族核验机制解释与阈值锁定存在混杂

```text
Type / 类型: confirmed_flaw
Severity / 严重程度: major (P1)
Location / 位置: §3.2-3.3 (p. 3, lines 144-164); §5.3 Table 1 (p. 7, line 343); §5.6 & Table 4 (pp. 6-8, lines 374-384, 419-426); Figure 3(b) (p. 8); Appendix D Table 11 (p. 15, lines 784-796)
Evidence / 证据:
  1. 确认的跨表内部数值矛盾：§3.3（line 43）定义 `Cascade` 默认采用 `Fusion-2Peer` 观测器。核对 Table 1 的 `Graft (Cascade)` 与 Table 4 / Appendix Table 11 的 `Fusion-2Peer (2c)` / `(18d)`：两者在 λ=0.002（67.37@8.49, U=0.6567）与 λ=0.01（60.92@4.23, U=0.5670）完全一致，同表 `Graft-Tier1+2` 的 Hetero nAUACC 亦在 Table 1、Table 4、Table 11 中严格一致为 `0.6302`（Table 1 题注亦注明 `Graft-Tier1+2 matches Table 4`）。然而，`Graft (Cascade)` 在 Table 1 中的 Hetero nAUACC 为 **0.6460**，在 Table 4 与 Table 11 中却为 **0.6446**，相差 0.0014 且全稿无任何解释。
  2. 独立 AUROC 结果与“自偏好偏置”动机叙述脱节：§1 与 §3.2 援引 Panickssery et al. (2024) 称跨家族同行核验旨在克服自检的自偏好偏置，但 Figure 3(b) 显示独立 `Self-Verify` 的盲测 AUROC（**0.7178**）反而高于独立 `2-Peer`（**0.7095**）和独立 `1-Peer`（**0.6629**）！跨家族优势仅在与 `Tier1+2`（0.7305）融合后才出现（`Fusion-1Peer` 0.7688、`Fusion-2Peer` 0.7623 vs `Fusion-SelfVerify` 0.7575，且 `Fusion-SelfVerify` 拥有全场最低 TS-ECE 0.056，而 `0.7623` vs `0.7575` 这 +0.0048 AUROC 差值未汇报统计显著性）。更合理的机制应是作者自身 `Self-Verify` 与作者 token 级 `Tier1+2` 遥测高度冗余/相关，而异构同行提供了正交误差信息，但论文未做任何误差相关性分析来验证这一机制。
  3. 下游路由消融受验证集离散阈值锁定混杂：§5.6 强调对称 15d 下 `Fusion-2Peer` 在 λ=0.002 显著击败 `Fusion-SelfVerify`（0.6553 vs 0.6228, p=0.0002）。但查看 Appendix Table 11 可见：在 λ=0.002 下，`Tier1+2`、`Self-Verify` 与 `Fusion-SelfVerify` 全部在 n_val=200 上锁定了极端高阈值 θ=0.10（仅升级 57%–69%），而 `Fusion-1Peer/2Peer` 锁定了 θ=0.06（升级 81%–82%）。值得注意的是，当 `Fusion-1Peer (18d)` 在 λ=0.01 处同样因锁定 θ=0.10 而意外暴跌至 0.5525（低于 `Fusion-SelfVerify` 0.5551）时，作者专门补做固定 θ∈{0,.02,.04,.06} 扫描将之归因于 n_val=200 锁阈值噪声——而在该固定 θ 扫描中，`2Peer`（0.576–0.586）对 `Tier1+2`（0.561–0.579）与 `Fusion-SelfVerify`（0.557–0.577）的真实同阈值优势收窄为约 +0.007–0.015；但作者在 λ=0.002 处却未执行对称的固定 θ 审计，难以区分 +0.0325 增益中有多少来自检测器本身、有多少来自验证集锁到 θ=0.10 vs 0.06 的运气。此外，`Fusion-All3` AUROC（0.7657）高于 `Fusion-2Peer`（0.7623），却在全部路由指标与对称 15d 下系统性落后（0.6352 vs 0.6425），原因亦未解释。
Countercheck / 反证复核: 仔细复查 Table 1、Table 4、Fig. 3(b)、§5.6 与 Appendix Table 11。首先，由于 Hetero nAUACC 综合了 7 个 λ，`Fusion-2Peer (15d)`（0.6425）与 `Fusion-1Peer (15d)`（0.6421）确实稳定优于 `Tier1+2`（0.6302）和 `Fusion-SelfVerify`（0.6290），因此“融合跨家族 1-token 核验优于仅遥测与融合自检”的定性结论是成立的；但 0.6460 vs 0.6446 矛盾确凿无疑，且机制解释与 λ=0.002 固定 θ 审计确实缺失。该问题保留为 major。
Judgment / 判断: 确认的跨表数值不一致直接损害可信度（Soundness）；机制解释与实验结果之间的张力及未控制的阈值锁定混杂削弱了论文最核心的技术卖点（§3.2 跨家族核验）的因果说服力。
Criterion / 维度: Soundness / 正确性；Evidence / 证据；Clarity / 清晰度
Resolution / 解决或改判条件: (1) 核查并修正/解释 Table 1（0.6460）与 Tables 4/11（0.6446）的 Hetero nAUACC 差异；(2) 补充 `Tier1+2` 与 `Self-Verify` vs `Peer` 预测残差的相关性分析，准确重构跨家族融合有效的机制解释（并解释 `Fusion-All3` 路由退化原因）；(3) 补做 λ=0.002 下的固定 θ∈{0,.02,.04,.06,.10} 扫描与 AUROC 差异检验，将检测器真实增益与验证集 θ 锁定方差剥离。
Status / 状态: unresolved
```

### C004: 认证样本效率与影子成本代价高、`Hybrid` 预期收益近似过粗，且 Token 定价与 Prefill 费用鲁棒性边界仍存在实质缺口

```text
Type / 类型: confirmed_flaw
Severity / 严重程度: major (P1)
Location / 位置: §3.3 Eqs. (5)-(6) (pp. 3-4); §3.4 (p. 4); §5.3 & Table 1 (pp. 6-7); §5.5 & Table 3 (pp. 6, 8); §5.6 & Table 10 (pp. 7, 15); Appendix B Table 6 (p. 13); Appendix F (p. 15)
Evidence / 证据:
  1. 认证的有限样本影子税与多轮功效瓶颈：在 Table 1 中 λ=0.01 下，`Shadow-then-Promote` 需 353 题（占全盲测流 46%）才停止，导致计入影子成本后的总效用从 0.5748 暴跌至 **0.5314**（远低于 `Single-glm-5.4` 0.5566、`Last-glm-5.4` 0.5600 与 `DeOrch CA Tuned` 0.5577）；若后续部署含 `Bypass` 的 `Hybrid` 策略，影子阶段同时运行 `Base` 与 `Bypass` 还将额外叠加 $c_{\text{loc}}(a_K)$ 成本。在 Exp 3（顺序 S4，Table 3）中，第 3 轮（δ_3=0.00417）即便从弱模型 `glm-5.3-flash` 升级到两大旗舰（`glm-5.4`, `ds-pro`，盲测真增益 +0.0216），在 n=254 个带真值标签任务上仍因 `LB=-0.0380` 被保守拦截（HOLD）；按定理复杂度估算，在多轮小幅增量升级（+1–2 pp）场景中往往需要数千至上万条带精确程序化真值的独立样本才能晋升。
  2. `Hybrid` 的一维近邻近似（Eq. 6）与 `Auto-Mode` 锁定次优：Proposition 2 定义 $V_{\text{casc}}^\star(x) = \mathbb{E}[f(U(Z_{\text{exec}})) \mid X_{\text{pre}}] - \lambda c_{\text{ver}}^{\text{tot}}$ 需以全部 390 维预执行特征 $X_{\text{pre}}$ 为条件，但 Eq. (6) 却仅按标量 $p_0(x_{\text{pre}})$ 取 k=48 训练 OOF 近邻，将 `Base` 成功率相近但所属领域与专家优势迥异的任务（如 TACO 代码 vs LogiQA 逻辑）强行混池；同时 `Hybrid` 内部总是调用完整 2-peer `Cascade` 而非 `Selective-Verify`，在 λ=0.002 下落后 `Cascade` 达 -0.0158（0.6409 vs 0.6567）。另一方面，`Auto-Mode` 在 n_val=200 上做联合选择时，在 Hetero λ∈{.005,.010,.015} 均未能选中更优的 `Hybrid`（分别落后 0.0135 / 0.0047 / 0.0289），且在 Table 10 中当核验费用飙升 15 倍（0.0302 -> 0.4492）时，`Auto-Mode` 核验触发率 `vr` 僵死在 96% / 89% 完全未自适应下调。
  3. Token 定价持续失效与 Prefill 费用敏感性范围偏窄：密封版 Graft 在 Token 定价 λ>=0.015 全部退回 `Base`；即便在 Appendix Table 6 采用锁后全局均值修复后，`Graft Auto` 在 λ=0.020 下依然**退化低于 `Base`**（0.4767 vs 0.4801，未认证），在 λ=0.030 再次退回 `Base`（0.4570 vs `Best Last-New` 0.5172、`DeOrch` 0.5142）。此外，Table 10 的计算受限 prefill 费用扫参（最高 c_ver=0.4492）仅汇报了 Hetero λ∈{.002,.01}；在 Equal 定价 λ=0.01 处，`Auto-Mode` 原本仅领先 `DeOrch` +0.0030（0.5962 vs 0.5932），按 Table 10 实际 89% 双同行核验率计算，c_ver=0.4492 会带来 `0.01 * 0.89 * 2 * 0.4492 ≈ 0.0080` 的额外惩罚，将直接把 `Auto-Mode` 压低至 `DeOrch` 之下。
Countercheck / 反证复核: 核查了 §3.3、§3.4、§5.3、§5.5、§5.6、§6 与 Appendix Tables 5/6/9/10。作者在 §6 诚实指出了影子成本需在 N >> n_stop 时摊销、S4-R3 体现功效-安全权衡、以及 Token 尾部 λ>=0.02 需提示词条件长度预测；然而这些均是影响方法核心工程可用性与声称鲁棒性的实质设计局限，而非边缘细节。该问题保留为 major。
Judgment / 判断: 制约了 Graft 在真实多轮升级流、Token 按量计费生产环境及高并发计算受限本地服务下的实用价值与方法完备性。
Criterion / 维度: Soundness / 正确性；Significance / 意义；Evidence / 证据
Resolution / 解决或改判条件: (1) 在 Eq. (6) 中将 1D p_0 近邻升级为结合聚类/领域嵌入或 (p_0, {p_m^pre}) 的条件 VOI 回归器，并允许 `Hybrid` 内部嵌套 `Selective-Verify`；(2) 补做 Equal 与 Token 定价下的 prefill 费用敏感性测试（c_ver 最高至 0.4492），并在 Token 模式下测试轻量提示词/任务特征长度预测器解决 λ>=0.02 退化；(3) 量化多轮认证在给定增量 ΔU 下的样本需求曲线（如基于真实方差的功效模拟），明确给出可操作的部署流量门槛与轮次预算策略（如重置/窗口 FWER 策略）。
Status / 状态: unresolved
```

### C005: 多项关键实验与协议规格缺失，妨碍独立复现与结果审计

```text
Type / 类型: clarification
Severity / 严重程度: major (P1)
Location / 位置: §3.4 (p. 4, line 198); §5.1 (p. 5); §5.3 Table 1 (p. 7); §5.4 Table 2 (pp. 6-7); §5.5 (p. 6); Appendix D Table 9 (p. 14); Appendix F (pp. 14-15)
Evidence / 证据:
  1. 历史 985 任务 5 种子基准（§5.4, Table 2）缺乏最基本设定说明：全文（含附录）均未交代该 985 任务包含哪些数据集/领域比例、使用的是 7B 还是 9B Conductor、本地模型池构成、为何验证费用 c_ver=0.0093±0.0005 仅为前瞻面板（0.0302）的三分之一，以及为何该表仅评估 `Graft (Cascade)` 而非统一 `Auto-Mode`。
  2. Table 1 中 `n_stop` 与 `Shadow-then-Promote` 缺少关键认证协议参数：全文未说明 Exp 1（Table 1）与 Exp 2b 计算 `n_stop`（如 98、353、749、316/514）时采用的显著性水平 δ（单轮 δ=0.05 还是 δ_1=0.025？），更未说明 760 条盲测任务到达流的具体排列顺序/随机种子——因为随时有效停止时刻 `n_stop` 与影子阶段服务效用高度依赖四领域任务的到达顺序，且未汇报跨随机排列的 `n_stop` 分布（中位数/分位数）。
  3. 物理界与成本折算公式不完整：§3.4（line 64）显式引用 Appendix F 说明行动/token 上限 `T_max = 6,144`，但 Appendix F（§F）通篇未提及 `6,144`，未确认是否在所有本地和商业 API 调用上硬性强制 `max_tokens=6,144`（这对 Theorem 1 的确定性有界假设 |d_{t,i}| <= S_t 至关重要）；Appendix Table 9 未给出 `Token Ratio`（0.4492 / 0.2662 / 0.3813）的精确定义公式（prefill tokens 除以本地输出 token 还是总 token？）；Appendix F 亦未说明 `c_ver` 在 Token-weighted 计费体制下如何折算为成本单位（ΔC_max = 81.960 = 6144 * 0.01333 + 0.0604，暗示直接沿用了本地调用单位的 0.0604，但未加说明）。
Countercheck / 反证复核: 逐行检索全部正文与 Appendix A-F 的 `.tex` 源码，确认 `6,144` 仅在 `03_method.tex` 出现一次，历史 985 基准的组成与 Table 1 的 δ/流顺序在任何章节与附录中均未给出。该问题确认为实质复现信息缺失，保留为 major。
Judgment / 判断: 在不开放原始代码与日志的匿名评审阶段，缺失上述协议参数导致审稿人无法独立验证 Table 1 停止时刻、Table 2 跨基准可比性以及 Token 体制下 Theorem 1 物理界 S_t 的严格成立条件。
Criterion / 维度: Reproducibility / 可复核性；Clarity / 清晰度
Resolution / 解决或改判条件: 在 Appendix F 中逐项补齐：(1) 历史 985 任务基准的数据集构成、编排器/本地池版本、c_ver=0.0093 来源及 `Auto-Mode` 结果；(2) Table 1 与 Exp 2b 的精确 δ 值、盲测流排列种子及多排列（如 100 次随机打乱）下 `n_stop` 与 `Shadow-then-Promote` 效用的均值/IQR；(3) 商业与本地调用的 `max_tokens=6,144` 强制截断说明、Table 9 `Token Ratio` 公式及 Token 体制下 `c_ver` 的精确定义。
Status / 状态: unresolved
```

---

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C006: 理论命题的建模理想化与轻微形式边界细节

```text
Type / 类型: clarification
Severity / 严重程度: minor (P2)
Location / 位置: §4 Propositions 1-2 & Theorem 1 (pp. 4-5, lines 217-253); Appendix A.1-A.3 (pp. 11-12, lines 552-648); Appendix F (p. 15, lines 820-824)
Evidence / 证据:
  1. Proposition 1 的“固定竞争 logits”假设：连续时间漂移推导 dπ(D)/ds = π(D)(1-π(D)) ż_D 依赖竞争 logits 不动；若竞争模型存在净负加权优势漂移（∑_{w≠D} π(w) ż_w < 0），Softmax 耦合项 -π(D)∑_{w≠D} π(w) ż_w 会引入 O(π(D)) 线性项而非 O(π(D)^2)，逃逸时间可从 Ω(1/π_0) 降至 O(log(1/π_0))。该假设仅在原池策略 π_old 已收敛至局部平稳点附近时近似成立，建议明示；同时应讨论为何在开源权重编排器中不能通过简单初始化新 worker logit 偏置打破 π_0(D) ≪ 1。
  2. Proposition 2 的确定性成本假设与等号边界：证明将 c_m、c_loc(a_K) 与 c_ver^tot 视为常数（条件期望不依赖 Z_exec），这在异构/均价下成立，但在 Token 按量计费下实现成本 C_m 与执行轨迹 Z_exec 强相关（难题同时伴随更长输出），此时需将 U_m(·) 写为 E[Y_m - Y_old - λ C_m | ·] 方可保持塔性质成立。另 Appendix A.2 line 603 在 V_pre^*(x)=0 时称 KEEP “strictly dominates both CASCADE and BYPASS”，当 max_m(U_m(X_pre)+λ c_loc(a_K))=0 边界处实为弱支配（weakly dominates）BYPASS。
  3. Theorem 1 的两个微小边界：(a) §4 line 57 反演下界 LB_{t,n} 的 m_{t,n}^* = sup{m ∈ [0,1] : ... > 1/δ_t} 当集合为空时需显式约定取 0（即 LB_{t,n} = -S_t）；(b) Appendix F（line 311）汇报的 ΔC_max = 15.060 / 5.060 / 4.060 比精确值 15 + 2×0.0302 = 15.0604（及 5.0604 / 4.0604）略小 0.0004——若仅为 3 位小数打印舍入无妨，但应向上取整（如 15.061 或写足 4 位 15.0604）以严格保证物理上界不被截断误差违背。
Countercheck / 反证复核: 逐行验证了 Appendix A.1-A.3 全部代数与概率步骤（含部分分式积分、Jensen 凸性、Predictable plug-in 鞅非负性、Ville 不等式与 M_{t,n}(m) 关于 m 的单调非增性），所有主体推导均严格正确，上述问题均为理想化前提界定或轻微边界严谨性修补。
Judgment / 判断: 不动摇理论核心正确性，但修补后可显著提升 ICML 理论审稿人的认可度。
Criterion / 维度: Soundness / 正确性；Clarity / 清晰度
Resolution / 解决或改判条件: 在 §4 与 Appendix A/F 中补充上述 4 处简短精准的限定语与精确 4 位上界数字。
Status / 状态: unresolved
```

### C007: 符号未定义、图表标签不一致与局部排版细节

```text
Type / 类型: confirmed_flaw
Severity / 严重程度: minor (P2)
Location / 位置: §1 (p. 1, line 44); §5.2 (p. 5, line 270); §5.4-5.6 & Table 2-4 (pp. 6-8); Figures 1, 2, 4 (pp. 2, 7, 14); main.tex (line 13)
Evidence / 证据:
  1. 未定义符号：全文多处使用 κ（§1 line 44 “κ>=10”、§5.2 “κ=5”、§5.4 & Table 2 “κ∈{10,20}”、§5.5 & Table 3 & Fig. 4 “κ_trap∈{1,4}”）以及 α（§5.2 “α=0.15”），但通篇（含附录）从未给出 κ 与 α 的正式数学定义。
  2. 图表命名与内容错位：Figure 2(a) 图例标注 `Graft Sel-Verify (0.6471)`，但 Table 1 与 Table 5 中并无 `Sel-Verify` 行，该数值对应的是 `Graft (Auto-Mode)`（需由 Table 1 题注间接推断其在 Hetero 恰好锁定了 `Selective-Verify`）；Figure 2(b) 题注声称 “Graft sweeps the top three ranks (0.6202--0.6186)”，但图中仅绘制了 `Graft Cascade (0.6202)` 与 `Graft Hybrid (0.6186)`，未绘出排名第 2 的 `Graft Auto (0.6195)`。
  3. 正文样本量跳变未解释：§5.6（p. 6）与 Table 4 / Fig. 3(b) 突然将样本数由 760 变为 `n=756`，但直至 Appendix C（p. 13, line 689）才说明有 4 例 K=0 无效计划；正文首次出现 `n=756` 处应以半句交代。
  4. 局部图示语义与视觉微瑕：(a) Figure 1 中 `BYPASS` 顶部虚线直接跨过 `Incumbent Pool` 指向 `New Pool`，与标注文字 “run local prefix 1...K-1, skip final local step a_K” 存在视觉微歧义；且底部阴影箭头从 `Served Output` 指向 `BettingLowerCS`，略微遮蔽了影子流需同时评估 g 与 g_prev 及真值奖励 R 的成对机制；(b) Figure 4(a) 中 `S2 (κ=1)` 的 `0.1%` 与 `0%` 标签水平紧贴，Figure 4(b) 中 `PASS (160)` 标签文字略微压到 R1 上升斜线；(c) main.tex 使用 `icml2026.sty`（需待官方发布后更换 `icml2027.sty`）。
Countercheck / 反证复核: not needed (局部符号、标签与 TikZ 绘图经 PDF 渲染截图与 `.tex` 源码直接核实)。
Judgment / 判断: 虽非核心科学缺陷，但未定义符号与 Figure 2/Table 1 命名脱节会直接增加审稿人的阅读摩擦并引发对数值一致性的怀疑。
Criterion / 维度: Clarity / 清晰度；Terminology and notation consistency；LaTeX and format discipline
Resolution / 解决或改判条件: 首次出现处正式定义 κ、α 与 n=756；统一 Fig. 2 图例与 Table 1 策略名称并补齐或调整 Fig. 2(b) 题注；微调 Fig. 1 箭头语义与 Fig. 4(a)/(b) 标签偏移坐标。
Status / 状态: unresolved
```

### 写作与呈现专项评分表 / Writing & Presentation Rubric Scorecard

| Dimension | Weight | Score (1-5) | Confidence (1-5) | Evidence basis | Concrete repair |
| --- | ---: | ---: | ---: | --- | --- |
| Storyline and motivation | 10 | 4 | 5 | §1 两类失效模式清晰引出 Freeze-and-Graft，但 Fig. 3(b) 独立 `Self-Verify` > `Peer` AUROC 与自偏好动机存在轻微断层 `[C003]` | 将动机表述精确化为“跨家族同行提供与作者遥测正交的核验信号” |
| Contribution display | 10 | 4 | 5 | §1 三条贡献与章节严格对应；Abstract/§1 的 `+6.97 pp` 未拆分前缀贡献（`+6.67 pp`）与路由贡献（`+0.30 pp`）`[C001]` | 摘要与引言显式标注 `Last-glm-5.4` 前缀基线对比，收窄主张边界 |
| Paragraph logic | 10 | 4 | 5 | 段落紧扣论点、无废话；§5.3 与 §5.6 单段信息密度过高（多组 CI、p 值与子结论高度压缩） | 适度拆分子论点或移入结构化小表提升扫读体验 |
| Claim-evidence alignment | 12 | 3 | 5 | 高度透明地公开全部 21 格与不显著 p 值，但主叙述弱化了 `Best Last-New` 13/18 胜率、Table 6 `DeOrch > Graft` 及 Exp 4 θ 混杂 `[C001, C003]` | 同步汇报 Table 6 全部方法 nAUACC 与 Hetero 缺失 p 值，弱化超界表述 |
| Method readability | 9 | 4 | 5 | §3 公式（1）–（6）与 Alg. 1 结构清晰；Eq. (6) 仅按 1D p_0 取近邻缺乏充分理由，且 `T_max=6,144` 交叉引用落空 `[C004, C005]` | 在 §3.3 交代 Eq. (6) 简化动机，在 Appendix F 补全 `T_max` 规范 |
| Experiment narration | 9 | 3 | 5 | 存在 Table 1 vs Table 4/11 nAUACC 数值矛盾（`0.6460` vs `0.6446`），缺历史 985 基准说明、Table 1 δ/流顺序与正文 `n=756` 解释 `[C003, C005, C007]` | 核查并统一 nAUACC，补齐历史基准与认证流协议说明 |
| Related-work positioning | 8 | 4 | 4 | 准确区分 Conductor/Fugu/DeOrch/Cascade Routing/AutoMix/WSR24；遗漏 `ICL-Router` (AAAI 2026) 与 `Router-R1` (NeurIPS 2025)，且正文未明示 DeOrch 仅适配终端步 `[C002]` | 在 §2 增补动态池无重训路由与 RL 多轮路由最新文献并明示 DeOrch 适配范围 |
| Terminology and notation consistency | 8 | 3 | 5 | 符号 κ、α 通篇未定义；Fig. 2(a) 写 `Graft Sel-Verify` 与 Table 1 `Auto-Mode` 脱节，Fig. 2(b) 题注称前三而图缺 `Auto-Mode` `[C007]` | 定义全部符号并统一表图策略命名 |
| Prose discipline and voice | 10 | 4 | 5 | 学术语言精炼客观、无浮夸营销词汇；受 8 页篇幅压缩，多处缩写略显紧凑（如 `Sel-V`, `unc.`） | 在图表题注中确保所有缩写首次完整展开 |
| LaTeX and format discipline | 6 | 4 | 5 | 严格 8 页正文、未改 `icml2026.sty`、零负 `\vspace`、匿名完备、交叉引用零报错；Fig. 4 标签轻微重叠，待换 `icml2027.sty` `[C007]` | 微调 Fig. 1/4 TikZ 坐标并适时切换 `icml2027.sty` |
| Reviewer-facing risk | 8 | 3 | 5 | 高透明度赢得好感，但 `Best Last-New` 13/18 胜出、Table 1/4 数值矛盾与未定义 κ/α 极易触发挑剔审稿人压分 `[C001, C003, C007]` | 优先修复数值矛盾、符号定义与基线叙述校准 |

**Writing & Presentation Composite Score：** $(10\times 4 + 10\times 4 + 10\times 4 + 12\times 3 + 9\times 4 + 9\times 3 + 8\times 4 + 8\times 3 + 10\times 4 + 6\times 4 + 8\times 3) / 100 = 363 / 100 =$ **`3.63 / 5.00`**（Writing risk band: `moderate`；注：该分值衡量沟通清晰度与呈现风险，不等同于科学录用评分）。

### LaTeX 与格式审计摘要 / LaTeX And Format Audit

```text
Format verdict: pass (with minor visual/template refinements needed)
Blocking compliance issues: none (8-page main body, unmodified icml2026.sty, double-blind clean, Impact Statement properly placed before References)
LaTeX/source issues: main.tex line 13 uses icml2026.sty placeholder (swap to icml2027.sty once official kit is released); no negative \vspace hacks, no undefined \ref/\cite, no TODO/TBD placeholders.
Figure/table/caption issues: Fig. 2(a) legend "Graft Sel-Verify" mismatches Table 1 "Graft (Auto-Mode)"; Fig. 2(b) omits Auto-Mode despite "top three ranks" caption; Fig. 1 BYPASS visual skips Incumbent Pool despite running prefix 1..K-1; Fig. 4(a) tight "0.1%"/"0%" labels and Fig. 4(b) "PASS (160)" intersecting trajectory line [C007].
Citation/reference issues: All 26 bib entries properly formatted and cited; missing discussion of recent dynamic-pool/RL routers ICL-Router (AAAI 2026) and Router-R1 (NeurIPS 2025).
Notation/equation issues: Symbols \kappa and \alpha never defined [C007]; Table 1 vs Tables 4/11 Hetero nAUACC mismatch (0.6460 vs 0.6446) [C003]; \Delta C_max 3-decimal rounding (15.060 vs 15.0604) and missing T_max=6,144 in Appendix F [C005, C006].
Suggested checks or build command: Recompile with official icml2027.sty once released and re-verify 8-page main body boundary + overfull hbox log.
```

---

## 8. 新颖性与相关工作 / Novelty And Positioning

| Work / source | What it already establishes | Overlap and remaining difference | Consequence / concern ID |
| --- | --- | --- | --- |
| **Conductor** (Nielsen et al., 2025, arXiv:2512.04388) & **Fugu** (Tang et al., 2026, arXiv:2606.21228) (`supplied` + `searched`) | 用 GRPO 训练自然语言多模型编排器输出 DAG 工作流及匿名 worker ID，组合异构模型超越单模型。 | Graft 直接建立在冻结 Conductor 编排器之上，解决其模型池演化时的匿名 ID 锁死问题；差异在于 Graft 不改编排权重而做执行期终端残差适配与认证。 | 定位准确；但实验仅覆盖单个 Conductor 9B 且 61.7% 为 K=1 `[C002]` |
| **DeOrch** (Wu & Lu, 2026, arXiv:2610.07556) (`supplied` + `searched`) | 通过两阶段 worker 无关规划器 + 密度校正嵌入匹配与在线 Thompson 采样解耦规划与分配，免重训支持新模型。 | 与 Graft 最接近的直接竞品；差异在于 DeOrch 严格在执行前决策且无非退化认证，而 Graft 在执行后融合 1-token 同行核验并加 BettingLowerCS。但本文仅在终端步冻结空间适配 DeOrch 匹配器，未测试完整两阶段重规划 DeOrch，且 Exp 2b 缺 `DeOrch+BettingCS`。 | 对比需更准确界定范围并补齐 Exp 2b 对照 `[C002]` |
| **Cascade Routing** (Dekoninck et al., ICML 2025, arXiv:2410.10347) (`supplied` + `searched`) | 理论统一单模型场景下的路由（Bypass）与级联（Cascade），证明最优权衡并提出 Cascade Routing。 | Proposition 2 直接将之扩展至带显式核验费 $c_{\text{ver}}^{\text{tot}}$ 的冻结多步编排器残差延迟，理论增量较温和；且实验未将其作为 K=1 及终端步的直接基线比较。 | 理论原创度偏渐进；实验缺直接对照 `[C002]` |
| **AutoMix** (Aggarwal et al., NeurIPS 2024) & **P(True) / Self-Preference** (Kadavath et al., 2022; Panickssery et al., NeurIPS 2024) (`supplied`) | 利用多采样少样本自检 + POMDP 路由做级联；提出 1-token $\mathrm{P}(\text{Yes})$ 置信度与评估者自偏好偏置。 | Graft 的巧妙之处在于零新增模型复用本地异构池做 1-token 跨家族同行核验 + 分家族校准；但独立 `Self-Verify` AUROC 高于 `Peer` 的现象提示真实机理更偏向与 `Tier1+2` 的信息正交性而非简单自偏好。 | 核心技术亮点成立，但机理叙述与 AutoMix 完整基线需完善 `[C002, C003]` |
| **Betting Confidence Sequences** (Waudby-Smith & Ramdas, JRSS-B 2024) (`supplied` + `searched`) | 提出有界均值估计的预测插入式下注超鞅（Thm. 3, Eq. 26）与随时有效置信序列。 | Theorem 1 直接将单轮单侧检验经由 $\delta_t=\delta/(t(t+1))$ 联合界移植到多轮编排器升级认证，数学严谨但属成熟统计工具的直接应用。 | 工程应用恰当，理论新颖度温和 `[C004, C006]` |
| **ICL-Router** (Wang et al., AAAI 2026, arXiv:2510.09719) & **Router-R1** (Zhang et al., NeurIPS 2025, arXiv:2506.09033) (`searched`) | `ICL-Router` 通过上下文模型表示在无需重训路由器的前提下将新发布 LLM 接入动态模型池；`Router-R1` 用 RL 训练交替 think/route 的多轮动态路由聚合器。 | 均为 2025–2026 顶会中针对“动态模型池免重训适配”与“RL 多轮路由”的近邻工作，本文 §2 未引用讨论。虽然两者未结合冻结多步 DAG 编排器与执行期同行核验认证，但在定位上高度相关。 | 需在 §2 增补讨论以完善相关工作定位 `[C002]` |

---

## 9. 方法正确性与主张支撑 / Soundness And Claim Support

### 数学定理与证明逐行核查结论
- **Proposition 1（Selection Lock-in，§4 & Appendix A.1）：** 在其明示前提（表格型 Softmax、无裁剪组平均 GRPO、无 KL 项、**竞争 logits 固定**）下，优势和为零消去基线项、期望漂移 $\mathbb{E}[\Delta z_D] = \eta\pi(D)q_D(\pi)\bar A(D;\pi)$、连续时间链式法则得 $\dot\pi(D) \le c'\pi(D)^2(1-\pi(D))$、部分分式 $\frac{1}{p^2(1-p)}=\frac{1}{p^2}+\frac{1}{p}+\frac{1}{1-p}$ 积分给出 $s_{\text{escape}} = \Omega((\eta q_{\max} A_{\max} \pi_0(D))^{-1})$，**推导严格正确**。需补充说明竞争 logits 固定在收敛原池附近才近似成立，以及开源权重下 logit 偏置热启动可绕开小 $\pi_0(D)$ `[C006]`。
- **Proposition 2（Execution-Time VOI，§4 & Appendix A.2）：** 在确定性成本 $c_m, c_{\text{loc}}, c_{\text{ver}}^{\text{tot}}$ 下，利用 $X_{\text{pre}}$ 的 $\sigma(Z_{\text{exec}})$ 可测性（塔性质）与 $f(u)=\max(0,\max_m u_m)$ 的凸性（Jensen 不等式），推得恒等式 $V_{\text{casc}}^\star(x) - V_{\text{pre}}^\star(x) = \mathrm{EVOI} - \lambda c_{\text{ver}}^{\text{tot}} - \delta_{\text{loc}}(x)$ 且 $0 \le \delta_{\text{loc}}(x) \le \lambda c_{\text{loc}}(a_K)$，**主体推导严格正确**。存在两处细节：Token 定价下随机成本 $C_m$ 依赖 $Z_{\text{exec}}$ 时需改写期望；$V_{\text{pre}}^\star(x)=0$ 边界处 \textsc{Keep} 对 \textsc{Bypass} 实为弱支配 `[C006]`。另实践中的 `Hybrid` Eq. (6) 将 390 维条件期望粗暴降维为 1D $p_0$ 近邻，与 Prop. 2 存在明显落差 `[C004]`。
- **Theorem 1（Multi-Round Non-Regression，§4 & Appendix A.3）：** 核验 Eq. (11) 中 $V_{t,i-1}\ln(1+i)$ 与 Waudby-Smith & Ramdas (2024, Eq. 26) 完全一致；$\eta_{t,i}\in[0,1]$ 可预测且每个乘子 $\ge 1/2 > 0$，原假设 $\tilde\mu_t < 1/2$ 下确为非负超鞅，由 Ville 最大不等式及 $\sum_{t=1}^T \frac{\delta}{t(t+1)} = \delta(1 - \frac{1}{T+1}) < \delta$ 得证；经求导复核，反演式中的 $M_{t,n}(m)$ 在 $(0,1]$ 上确单调非增。**主体证明完全正确**，仅需补齐空集 $\sup\emptyset \to 0$ 约定、4 位精确 $\Delta C_{\max}$ 展示（`15.0604` 而非 `15.060`）以及 Appendix F 中 `T_max=6,144` 强制截断说明 `[C005, C006]`。

### 主张—证据核查矩阵 / Claim-Evidence Audit

| Claim / location | Inspected support | Judgment | Consequence / concern ID |
| --- | --- | --- | --- |
| 继续 RL 导致严重选型锁死（Abstract; §1; §5.2; Prop. 1） | 7B Conductor 50 步 GRPO 仅 6.97% 采纳；9B Dr.GRPO 运行 12 步因 HTTP 429 中断；Prop. 1 理论下界 | **weak / partial** — 7B 审计支持默认 GRPO 锁死，但 9B 因 API 429 中止不能证明算法锁死，且未测 logit 偏置热启动等简单缓解 | 削弱“必须彻底放弃 RL/微调”的必然性 `[C002, C006]` |
| 统一 `Auto-Mode` 在三大定价前沿击败全部 8 个 `DeOrch` 变体且优于固定臂（Abstract; §1; §5.3; Table 1; Tables 5-7） | 密封锁下 nAUACC：Auto-Mode 0.6471/0.6195/0.6517 > 全 8 个 DeOrch（最高 0.6416/0.6003/0.6506）；但 `Best Last-New` Token 达 0.6578 且在 13/18 非零 λ 格击败 `Auto-Mode`；锁后均值修复 Table 6 中 `DeOrch` (0.6576) 与 `Best Last-New` (0.6578) 均超 `Auto-Mode` (0.6563)；Hetero 主点效用 p=0.209/0.264/0.086 不显著 | **weak / mixed** — 严格字面仅对密封锁版 DeOrch nAUACC 成立，对极简 `Best Last-New` 与同等修复后 Token 定价不成立，点效用显著性不足 | 中心实证优势需收窄边界并补全显著性检验 `[C001]` |
| 多步工作流（$K\ge 2$）上 $\lambda=0.002$ 领先 `Single-glm-5.4` `+6.97 pp`（Abstract; §1; §5.3; Table 8） | Table 8 数值精确吻合（66.90% vs 59.93%），但 `Last-glm-5.4` 已达 66.6%（+6.67 pp），且在 $K\ge 2, \lambda=0.01$ 反超 Graft | **adequate (but misleadingly framed)** — 数值无误，但 96% 收益源于冻结前缀而非 Graft 路由 | 摘要表述易使读者高估残差路由自身贡献 `[C001]` |
| 1-token 跨家族同行核验显著提升检测 AUROC 与对称 15d 下游路由（Abstract; §1; §5.6; Table 4; Table 11; Fig. 3b） | 融合后 AUROC 0.7305→0.7623–0.7688 (p≤0.022)；对称 15d Hetero nAUACC 0.6425/0.6421 > 0.6302/0.6290；但独立 `Self-Verify` (0.7178) > `2-Peer` (0.7095)，λ=0.002 路由大差距混杂 θ=0.10 vs 0.06 锁定，且 Table 1 (0.6460) vs Table 4/11 (0.6446) 矛盾 | **mixed** — 定性方向有 nAUACC 支持，但存在确认的跨表数值矛盾与机制/阈值混杂 | 需修复矛盾、补 λ=0.002 固定 θ 审计并澄清机理 `[C003]` |
| 零陷阱误路由（0.00%）并阻断锁后静默退化，保证多轮 FWER ≤ 0.05（Abstract; §5.5; Table 3; Thm. 1） | S2/S3 均 0/760；Exp 2b `Graft+BettingCS` 阻断退化保持 0.00%；S4 R1 通过、R2 阻断、R3 保守未通过；Thm. 1 证明无误 | **adequate (with scope caveats)** — 安全性主张扎实，但 Exp 2b 缺 `DeOrch+BettingCS` 对照，且 S4-R3 未能认证 +2.16 pp 旗舰升级、`Shadow-then-Promote` λ=0.01 总效用低至 0.5314 | 需明确安全-功效代价并剥离认证包装器与路由贡献 `[C002, C004]` |
| 在高达 $c_{\text{ver}}=0.4492$ 的计算受限 prefill 费用下保持鲁棒（§1; §5.6; Table 10） | Table 10 经算术验证精确，Hetero λ∈{.002,.01} 下 `Auto-Mode` 与 `Hybrid` 仍优于 `DeOrch` 与 `Tier1+2` | **partial** — 仅在 Hetero 两个低/中 λ 验证，未测 Equal（λ=0.01 处预期将被反超）与高 λ，且未定义 `Token Ratio` | 鲁棒性主张须限定于已测 Hetero 区间或补齐其余定价 `[C004, C005]` |

---

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

1. **实验协议与统计规范：**
   - **正面典范：** 零重叠 1,360 任务面板、SHA-256 锁定、离线网络命名空间、47 例内容过滤全量审计、配对 Bootstrap CI / McNemar 检验及 200 次验证集自举稳定性实验均体现出高水准统计意识；对基础指标算术关系（Table 1、Table 2、Table 3、Table 4、Table 8、Table 9、Table 10、Fig. 3(a) 以及 4,059 次核验、6,064 次 API 调用计数）的逐项复算均严格吻合（除 Table 1 vs Tables 4/11 的 `0.6460` vs `0.6446` 外 `[C003]`）。
   - **核心短板：** （a）主表 Hetero 点效用对主要竞品均未达 $p<0.05$，且缺失 Hetero nAUACC 对 `DeOrch CA Tuned` 和 `Best Last-New` 的 $p$ 值 `[C001]`；（b）`nAUACC` 将单点固定臂锚定在 `Base` 形成单条直线，天然偏向多 $\lambda$ 扫参的路由策略，因而单凭对 `Single-glm-5.4`/`Last-glm-5.4` 的 nAUACC 显著性不足以支撑对动态/验证切换基线的优势 `[C001]`；（c）`Shadow-then-Promote` 的 $n_{\text{stop}}$ 与效用仅基于单一未披露的任务到达序列，缺乏跨排列稳健性汇报 `[C005]`。
2. **基线充分性与消融深度：**
   - 对比 8 个 `DeOrch-Multi` 变体与对称 15d 能力头消融是有价值的受控设计；但缺少 `SFT/LoRA + BettingLowerCS`、锁死缓解版继续 RL、`Cascade Routing`（Dekoninck et al., 2025）、完整 `AutoMix` 及 Exp 2b 中的 `DeOrch + BettingLowerCS` `[C002]`。
   - Exp 4 中仅在 $\lambda=0.01$ 做固定 $\theta$ 扫描解释 `1Peer` 下跌，未在 $\lambda=0.002$ 做同等审计以检验 `Self-Verify` 锁定 $\theta=0.10$ 的混杂影响 `[C003]`。
3. **可复核性核查：**
   - 论文给出完整 1-token prompt、34 维 `z_tier` 特征名、L2 正则/Platt 校准/DeOrch 带宽超参、Conductor 9B 训练超参及三个 SHA-256 摘要，整体可复核性显著高于平均水平；但历史 985 任务基准设定、Table 1/Exp 2b 的 $\delta$ 与流顺序、`max_tokens=6,144` 强制执行、Table 9 `Token Ratio` 定义以及 Token 体制下 `c_ver` 计费单位均属实质遗漏 `[C005]`。
4. **必要补强与可选扩展区分：**
   - *决定立场的必要补强（绑定中心主张）：* 修复 `0.6460`/`0.6446` 矛盾 `[C003]`、补齐 `Exp 2b` 中 `DeOrch+BettingCS` 与 `Hetero nAUACC` 缺失 $p$ 值 `[C001, C002]`、补做 $\lambda=0.002$ 固定 $\theta$ 审计与相关性分析 `[C003]`、补充 `SFT/LoRA+BettingCS` 及 `Cascade Routing`（或锁死缓解 RL）基线 `[C002]`、补全 `[C005]` 复现规格与精确校准主张。
   - *非阻塞的可选扩展：* 扩展至工作流中间步（$1\dots K-1$）的图级残差嫁接、同质本地池扩展及在线提示词条件长度预测器全量重锁。

---

## 11. 多视角评审与综合意见 / Reviewer Perspectives And Synthesis

*注：以下视角为同一审稿代理基于不同审查维度对全部已读材料所做的多角度检验，未执行独立多代理调用，不代表多人共识。*

### 三视角综合表 / Three-View Synthesis

| View | Decisive basis / concern IDs | Stance | What would change it |
| --- | --- | --- | --- |
| **Best-supported assessment（最受证据支持评估）** | 肯定零新增模型 1-token 跨家族核验、鞅认证证明与反泄漏透明度；但 `Best Last-New` 13/18 胜出、单编排器（61.7% K=1）及缺失关键基线、Table 1/4 数值矛盾与 Exp 4 θ 混杂、认证影子税/功效局限和复现规格缺失共同将稿件拉至边界线下 `[C001–C005]` | **Borderline Reject (`5/10`)** | 消除数值矛盾与复现缺口，补齐强基线与固定 θ 审计，并证明 Graft 相对 `Best Last-New` 在多步/宽 $\lambda$ 工况的稳健显著优势 |
| **Strongest favorable reading（最有利解读）** | 若将论文定位为“面向生产环境受限多模型编排器的零重训安全适配系统与基准”，其 1-token 同行核验在对称 15d nAUACC（+0.012–0.014）、Equal 前沿显著优势（$p\le 0.011$）、历史高 $\kappa$ 5/5 胜出、200 次验证锁极低方差以及 0.00% 陷阱/静默退化防护构成一套罕见诚实且可直接落地的工程方案 | **Borderline Accept (`6/10`)** | 依赖假设：接受其仅适用于单编排器低 $\lambda$/Equal/高风险子区，容忍在 13/18 非零 $\lambda$ 单元输给 `Best Last-New` 及缺失 SFT/Cascade-Routing 对比 |
| **Strongest critical reading（最严厉有效批评）** | 61.7% 盲测任务仅为单步路由；多步 `+6.97 pp` 中 `+6.67 pp` 仅靠冻结前缀（`Last-glm-5.4`）即可白得；零路由极简基线 `Best Last-New` 击败 `Auto-Mode` 13/18 格；主表 Hetero 点效用无一显著；Exp 2b 未给 DeOrch 配同一认证外包；Table 1/4 存在数值矛盾 `[C001–C003]` | **Weak Reject (`4/10`)** | 须证明在真正多步编排（$K\ge 2$ 主导）和宽成本区间内，Graft 显著击败 `Best Last-New`、`Cascade Routing` 与 `SFT/LoRA + BettingLowerCS`，并厘清跨家族核验机理 |

### 透镜观察要点
- **Novelty / Positioning 透镜：** 跨家族本地同行 1-token 核验 + 分家族校准具实用巧思，但整体框架由现有部件组合而成，理论多为已有结果的直接延展（Mei et al., 2020; Dekoninck et al., 2025; Waudby-Smith & Ramdas, 2024），且 61.7% 单步任务削弱了相对单模型路由文献的差异度 `[C002]`。
- **Method / Soundness 透镜：** 三个理论证明主体扎实无硬伤，但 Table 1 vs 4/11 的 `0.6460`/`0.6446` 矛盾、Exp 4 独立 `Self-Verify` 高于 `Peer` 的机理脱节与 $\theta=0.10$ 混杂、Eq. (6) 1D 近似与 Token $\lambda=0.020$ 退化均需正面解决 `[C003, C004, C006]`。
- **Evidence / Evaluation 透镜：** 反泄漏纪律堪称标杆，却也正因这份诚实暴露出 `Best Last-New` 在 13/18 格领先、Hetero 主点效用不显著、9B RL 审计因 429 夭折以及 S4-R3 无法认证旗舰升级等硬伤 `[C001, C002, C004]`。
- **Reproducibility / Ethics 透镜：** 伦理声明与内容过滤审计到位，但历史 985 基准规格、Table 1 $\delta$/流顺序、$T_{\max}=6,144$ 强制说明及 `Token Ratio` 公式缺失 `[C005]`。

**最终综合裁决：** 最有利解读高度依赖大幅收窄问题野心并忽略关键基线缺口，而最严厉批评所指的 5 项主要问题均有确凿稿件证据支撑；但鉴于方法无致命逻辑/泄漏错误、核心执行期核验洞见成立、证明严谨且实验透明度极高，不应压至强拒（3–4），最校准的 ICML 2027 立场为 **`5 / 10`（Borderline Reject）**。

---

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
| :--- | :---: | :---: | :--- | :--- |
| Novelty / 新颖性 | 3 | 4 | §3.2 零新增模型 1-token 同行核验与校准具有工程巧思；但核心机制与理论直接组合/延展自 Residual RL、L2D、Cascade Routing (ICML 2025) 与 WSR24，且 61.7% 任务为 $K=1$ `[C002]` | 扣 2 分：部件级组合特征明显、理论延展温和且多步独特性受 $K=1$ 占比稀释。改判条件：拓展至多步中间节点或证明超越 `Cascade Routing`/`ICL-Router` 的独特编排优势 |
| Soundness / 正确性 | 3 | 5 | Appendix A 三个证明主体严密、反泄漏协议规范；但存在 Table 1 (`0.6460`) vs Tables 4/11 (`0.6446`) 矛盾、Exp 4 机理/$\theta$ 混杂、Exp 2b 缺 `DeOrch+BettingCS`、Eq. (6) 粗糙近似及 Token $\lambda=.020$ 退化 `[C002, C003, C004, C006]` | 扣 2 分：确认跨表数值矛盾与实证归因/设计瑕疵。改判条件：解决 `0.6460`/`0.6446` 差异、补 $\lambda=.002$ 固定 $\theta$ 审计与相关性机制、补 `DeOrch+BettingCS` 及改进 Eq. (6)/Token 成本估计 |
| Evidence / 证据 | 3 | 5 | 密封 1,360 面板、200 次验证自举、5 种子历史基准与 prefill 扫参透明详尽；但 `Best Last-New` 赢 `Auto-Mode` 13/18 格且 Token 领先（Table 6 中 `DeOrch` 亦超 `Auto-Mode`），Hetero 点效用均 $p>0.05$，单编排器 61.7% $K=1$ 且缺强基线 `[C001, C002, C004]` | 扣 2 分：相对极简基线优势区间过窄、主工况显著性不足、实验广度与强基线不足。改判条件：补第二编排器/多步主导基准与关键基线，给出相对 `Best Last-New`/`DeOrch` 的统计显著优势或精准收窄主张 |
| Significance / 意义 | 3 | 4 | 编排器模型池演化与安全非退化认证是高价值现实问题；但受限于多数非零 $\lambda$ 单元不敌 `Best Last-New`、`Shadow-then-Promote` 在 $\lambda=0.01$ 影子税严重（0.5314）且 S4-R3 无法在 $n=254$ 认证旗舰升级 `[C001, C004]` | 扣 2 分：实用性价比优势区偏窄且多轮认证样本门槛高。改判条件：提升中/高 $\lambda$ 与 Token 体制表现并展示高功效多轮认证路径 |
| Clarity / 清晰度 | 3 | 5 | 结构紧凑、图 1 流程清晰、附录证明易读；但 $\kappa$/$\alpha$ 通篇未定义、Fig. 2 与 Table 1 命名脱节、正文 `n=756` 未释义、Fig. 1/4 存在视觉微瑕 `[C007]` | 扣 2 分：符号未定义与图表命名不一致妨碍精确核读。改判条件：定义全部符号、统一图表标签并微调 Fig. 1/4 |
| Reproducibility / 可复核性 | 3 | 5 | 公布精确 prompt、34 维特征、超参与 SHA-256 哈希；但缺失历史 985 基准设定、Table 1/Exp 2b 的 $\delta$ 与流顺序、`T_max=6,144` 强制说明、`Token Ratio` 公式及 Token `c_ver` 定义 `[C005]` | 扣 2 分：关键实验规格遗漏导致若干核心表无法独立复现。改判条件：在 Appendix F 完整补齐上述五项协议规格 |
| Ethics / Limitations / 伦理与局限 | 4 | 5 | Impact Statement 规范实质（p. 9）、§6 局限性诚实全面、Appendix F 披露内容过滤与 tokenizer regex 提示；仅需补明 9B RL 429 中止性质与 Exp 2b 认证包装器归因 `[C002]` | 扣 1 分：两处实验局限归因可更显式。改判条件：在 §5.2/§5.5/§6 增补 1–2 句精确说明 |

**Overall:** 5/10 | **Scholarly Confidence:** 4/5

**Recommendation:** borderline-reject (Borderline Reject)

**Verdict:** 当前稿件具备清晰的现实问题定义、巧妙的零新增模型 1-token 同行核验构思、严密的多轮鞅认证理论与罕见高标准的防泄漏实验透明度，但尚未跨过 ICML 2027 录用门槛——决定性拉低因素在于统一策略在完整 21 格中于 13/18 非零 $\lambda$ 单元落败于零路由极简基线 `Best Last-New`、主工况 Hetero 点效用缺乏显著性、实验局限于 61.7% 单步任务的单一编排器且缺失关键基线（SFT/LoRA+BettingCS、Cascade Routing、Exp 2b `DeOrch+BettingCS`），以及确认的 Table 1/4 数值矛盾与多项复现规格缺失。若作者能在修订中解决上述 5 项主要问题，稿件完全具备向 Weak Accept / Accept（6–7+）跃升的潜力。

### ICML 2027 维度映射与写作综合评分

| Venue / Auxiliary Metric | Rating | Notes |
| :--- | :---: | :--- |
| **Soundness (ICML 1–10)** | **5 / 10** | 对应 generic-7 `3/5`（证明主体无误，扣分来自 `[C003, C004, C006]`） |
| **Presentation (ICML 1–10)** | **6 / 10** | 对应 Writing & Presentation Rubric **`3.63 / 5.00`**（版式合规、行文凝练，扣分来自 `[C003, C005, C007]`） |
| **Contribution (ICML 1–10)** | **5 / 10** | 对应 generic-7 Novelty/Evidence/Significance `3/5`（巧思与纪律突出，但优势区间与验证广度偏窄 `[C001, C002]`） |
| **Overall Score (ICML 1–10)** | **5 / 10** | **Borderline Reject** |
| **Confidence (1–5)** | **4 / 5** | 全文 16 页及源码逐行核验，仅缺公开代码与历史 985 基准原始设定 |

### Score-Change Conditions

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| Raise score | 修复 Table 1/4 `0.6460`/`0.6446` 矛盾 `[C003]`；补全 `[C005]` 全部复现规格与 `[C007]` 符号定义；补报 Hetero nAUACC 缺失 $p$ 值、`λ=0.002` 固定 $\theta$ 审计与相关性分析；新增 `DeOrch+BettingCS`、`SFT/LoRA+BettingCS` 及 `Cascade Routing` 对照并改进中/高 $\lambda$ 与 Token 表现或补充第二套多步编排器 `[C001–C004]` | Soundness, Evidence, Clarity, Reproducibility, Overall | 有望从 Borderline Reject (`5`) 上移至 Borderline Accept / Weak Accept (`6–7`)；不作必然保证 |
| Lower score | 若核查发现 `0.6460` vs `0.6446` 源于评估口径/锁定泄漏，或在 `λ=0.002` 固定 $\theta$ 审计下跨家族同行核验对 `Fusion-SelfVerify` 优势完全消失，或在多排列下 Table 1 `n_stop` 显著恶化 | Soundness, Evidence, Overall | 可能下移至 Weak Reject (`4`) 甚至 Reject (`3`) |
| No quick change | 扩展至多步工作流中间节点（$1\dots K-1$）嫁接与全新第二套 RL 编排器完整多模型训练面板 | Novelty, Significance, Evidence | 需较大新实验周期，投稿前较难快速完成（但多步基准重构与 SFT/Cascade-Routing 对比在现有数据上可行） |

---

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. **[C003 — 澄清与勘误] Table 1 与 Table 4/11 的 Hetero nAUACC 数值矛盾：** §3.3 明确 `Cascade` 默认采用 `Fusion-2Peer`，且两表在 $U_{.002}$、`U_{.01}` 与 `Tier1+2` nAUACC（`0.6302`）上均完全一致。为何 `Graft (Cascade)` 在 Table 1 中 Hetero nAUACC 为 `0.6460`，在 Table 4 与 Table 11 中却为 `0.6446`？请确认哪一数值对应密封锁评估，并核查是否涉及不同的 $\lambda$ 网格或 $c_{\max}$。*（改判条件：确认无锁泄漏并统一全稿数值，可立即消除 `[C003]` 中的硬伤扣分。）*
2. **[C003 — 补充证据] Exp 4 中 $\lambda=0.002$ 固定 $\theta$ 扫描与跨家族核验机制：** Figure 3(b) 中独立 `Self-Verify`（`0.7178`）高于独立 `2-Peer`（`0.7095`）和 `1-Peer`（`0.6629`），而 `Fusion-2Peer`（`0.7623`）与 `Fusion-SelfVerify`（`0.7575`）的 AUROC 仅差 `0.0048`，为何在 $\lambda=0.002$ 对称 15d 下产生 `+0.0325` 路由差距？请提供 $\lambda=0.002$ 下固定 $\theta \in \{0, .02, .04, .06, .10\}$ 的路由效用扫描（与你们在 $\lambda=0.01$ 处所做一致），以及 `Tier1+2` 预测残差与 `Self-Verify` vs `Peer` 的相关性分析，并解释为何 `Fusion-All3` 在更高 AUROC 下路由全面退化。*（改判条件：若固定 $\theta$ 下跨家族优势依然稳健且残差正交性得证，可显著增强核心技术卖点的说服力。）*
3. **[C001 — 补充证据与主张校准] 面对极简基线 `Best Last-New` 与 Hetero 显著性：** 请补报 Hetero nAUACC 上 `Auto-Mode` 相对 `DeOrch CA Tuned`（`0.6416`）和 `Best Last-New`（`0.6414`）的配对自举 $p$ 值与 95% CI。同时，鉴于 `Best Last-New` 在 13/18 非零 $\lambda$ 格击败 `Auto-Mode`（且在 Table 6 中与 `DeOrch` 均超过 `Graft Auto`），能否分析为何 `Hybrid` 在 $\lambda \ge 0.015$ 仍无法通过跳过本地第 $K$ 步追平 `Best Last-New`？改进 Eq. (6) 的条件 VOI 估计（而非仅用 1D $p_0$ 近邻）能否扭转这一劣势？*（改判条件：在现有密封面板上给出完整统计检验并定位/缓解中偏高 $\lambda$ 劣势，同步精准校准摘要与正文主张。）*
4. **[C002 — 补充基线对照] 缺失的关键基线与 Exp 2b 公平对照：** (a) 在 Exp 2b 中加入 `DeOrch + BettingLowerCS` 对照的结果如何？(b) 在同一 400 条 $\mathcal{D}_{\text{train}}$ 反事实数据上，将 `Cascade Routing`（Dekoninck et al., 2025）与 `离线 LoRA/SFT + BettingLowerCS`（以及带新 worker logit 偏置热启动的继续 GRPO）纳入 S1 对比，Graft 是否仍具清晰优势？*（改判条件：若 Graft 在可比基线——尤其是 `Cascade Routing` 与 `SFT/LoRA + BettingLowerCS`——面前仍展现显著前沿或效率优势，将大幅提升 Evidence 与 Significance 评价。）*
5. **[C004 & C005 — 澄清与补充规格] 认证流顺序、$\delta$ 设定、历史 985 基准与物理界执行：** (a) Table 1 与 Exp 2b 计算 `n_stop` 使用的 $\delta$ 与盲测任务排列顺序/种子是什么？跨 100 次随机排列的 `n_stop` 与 `Shadow-then-Promote` 总效用分布（中位数与 IQR）如何？(b) 历史 985 任务基准（§5.4）的具体数据集、编排器版本、本地池与 `c_ver=0.0093` 成因是什么？(c) 所有本地与商业调用是否均在代码层硬性强制 `max_tokens=6,144`？Table 9 `Token Ratio` 的精确公式及 Equal $\lambda=0.01$ 在 `c_ver=0.4492` 下的表现如何？*（改判条件：完整透明的规格补全可直接将 Reproducibility 提升至 4/5，并验证 Theorem 1 与预填充鲁棒性边界。）*

---

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| `[C003]` | **P1 / major** | 核查并统一 Table 1 (`0.6460`) 与 Tables 4/11 (`0.6446`) 的 `Graft (Cascade)` / `Fusion-2Peer` Hetero nAUACC；补做 $\lambda=0.002$ 固定 $\theta$ 扫描与 `Tier1+2` vs `Self-Verify`/`Peer` 残差相关性分析，修正机理叙述并解释 `Fusion-All3` 下滑。 | 消除确认的内部数值矛盾，夯实论文最核心技术卖点（跨家族 1-token 核验）的因果证据。 | unresolved (v1 submission) |
| `[C001]` | **P1 / major** | 补报 Hetero nAUACC 对比 `DeOrch CA Tuned` 与 `Best Last-New` 的配对 $p$ 值/CI；精确校准 Abstract/§1/§5.3 主张（显式拆分冻结前缀 `+6.67 pp` 与残差路由 `+0.30 pp`，如实汇报 Table 6 `DeOrch`/`Best Last-New` 表现）；探索提升中/高 $\lambda$ 相对 `Best Last-New` 的竞争力。 | 防止超界宣称引发 AC/审稿人强力反驳，界定并扩展方法相对零路由基线的真实优势区。 | unresolved (v1 submission) |
| `[C002]` | **P1 / major** | 在 Exp 2b 补加 `DeOrch + BettingLowerCS`；在现有 $\mathcal{D}_{\text{train}}$ 面板补测 `Cascade Routing`（Dekoninck et al., 2025）、`LoRA/SFT + BettingLowerCS` 及带 logit 热启动的继续 RL；在 §2 增补 `ICL-Router` (AAAI 2026) 与 `Router-R1` (NeurIPS 2025) 讨论，并尽可能补充第二套编排器或多步主导基准。 | 弥补单编排器（61.7% $K=1$）与缺失强基线的核心短板，剥离认证包装器与路由贡献。 | unresolved (v1 submission) |
| `[C005]` | **P1 / major** | 在 Appendix F 补全历史 985 任务基准设定与 `Auto-Mode` 结果、Table 1/Exp 2b 的 $\delta$ 与流排列种子（附多排列 `n_stop` 分布）、`max_tokens=6,144` 强制截断说明、Table 9 `Token Ratio` 公式及 Token 体制下 `c_ver` 计费定义。 | 补齐关键可复核性缺口，确保 Theorem 1 有界前提与核心表数字可独立审计。 | unresolved (v1 submission) |
| `[C004]` | **P1 / major** | 改进 Eq. (6) 条件 VOI 估计（突破 1D $p_0$ 近邻）并允许 `Hybrid` 嵌套 `Selective-Verify`；补充 Equal/Token 体制下的 prefill 费用扫参；在 Token 体制探索轻量提示词长度估计器消除 $\lambda=0.020$ 退化；给出多轮认证功效-样本量曲线。 | 解决 Token 计费退化、`Hybrid` 次优与多轮认证实用边界问题，提升方法完整性与工程价值。 | unresolved (v1 submission) |
| `[C006]` | **P2 / minor** | 完善 Prop. 1 固定竞争 logits 近似条件与 logit 热启动讨论、Prop. 2 随机成本与边界弱支配表述、Thm. 1 $\sup\emptyset\to 0$ 约定及 Appendix F 4 位精确物理上界（`15.0604` 等）。 | 消除理论边界细微瑕疵，增强理论审稿人满意度。 | unresolved (v1 submission) |
| `[C007]` | **P2 / minor** | 首次出现处正式定义 $\kappa$、$\alpha$ 与正文 `n=756`；统一 Fig. 2 图例与 Table 1 名称并修正 Fig. 2(b) 题注；微调 Fig. 1 箭头与 Fig. 4(a)/(b) 标签位置；待官方发布后将 `icml2026.sty` 换为 `icml2027.sty`。 | 提升可读性与排版完成度，消除无谓的审稿阅读摩擦。 | unresolved (v1 submission) |

*复审记录说明：本报告为首轮双盲初审（v1 submission），所有问题 ID `C001–C007` 均已冻结以便后续修订版按相同 ID 逐项追踪验证。*