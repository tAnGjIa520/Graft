# 匿名双盲审稿报告：Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression

## 1. 评审信息与范围 / Review Information

- **Template:** `ccfa-review-1`
- **Review Mode:** `full`（完整科学评审 + 写作与格式审计）
- **Detail Level:** `detailed`（14 节标准详版）
- **Rubric:** `generic-7`（结合 ICML 2027 评审重点与 Desk-Check 规则）
- **Target Venue / Year / Track:** ICML 2027（CCF-A，匿名双盲投稿，正文严格 8 页上限，不含 Impact Statement、References 与 Appendices）
- **Paper Title:** *Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression*
- **Contribution Type:** 算法与系统结合的实证机器学习方法（附带理论分析与安全门控机制 / Empirical ML Method + Theoretical Analysis + Systems Evaluation）
- **Field:** 大语言模型多模型编排、路由与级联、安全策略适配（Multi-LLM Orchestration, Routing & Cascading, Safe Adaptation）
- **Source Version:** 编译 PDF（`main.pdf`，共 13 页：正文第 1–8 页，Impact Statement 第 8–9 页，References 第 9–10 页，Appendices A–F 第 11–13 页）及完整 LaTeX 源码（`main.tex`, `icml2027.sty`, `references.bib`, `sections/01_intro.tex`–`06_discussion.tex`, `sections/appendix.tex`, `figures/fig1_overview.tex`–`fig4_safety_and_s4.tex`）
- **Materials Inspected:** 全部 13 页编译 PDF（含排版、图表视觉检查与页数核验）及上述全部 LaTeX 源文件、证明、表格与参考文献；公开安全关键词检索用于核验最接近相关工作（Conductor、Sakana Fugu、DeOrch、Cascade Routing、GraphRouter、Waudby-Smith & Ramdas 2024）及 ICML 2027 投稿规范。
- **Materials Missing / Coverage Limits:** 投稿未附匿名代码仓或原始评测日志压缩包（Impact Statement 声明录用后开源），因此代码级实现细节与未在正文/附录中列出的超参数无法直接核验；未接触任何投稿包以外的外部/内部材料（严格遵守双盲隔离边界）。
- **Privacy Boundary & Search Permission:** 严格双盲隔离；仅使用不泄露稿件原文的公开关键词检索。

---

## 2. 总体结论与关键理由 / Expected Review Outcome

- **Meta-Review Decision / Calibrated Stance:** **Weak Reject（偏拒稿 / 4/10）**
- **Overall Score:** **4 / 10** | **Scholarly Confidence:** **4 / 5**
- **Writing Composite Score:** **3.12 / 5.00** | **Writing Risk Band:** **high**

**核心贡献与正面价值：**
论文切入了一个真实且具时效性的部署难题——如何在不重新做昂贵 RL 训练、不遗忘既有工作流结构且不发生性能回退的前提下，将已训练好的多模型 LLM 编排器（Conductor）适配到持续演化的外部模型池。其核心思路（冻结编排器与本地池 + 复用既有异构本地模型家族做 1-token prefill $\mathrm{P}(\text{Yes})$ 跨家族互验 + 折内分家族校准 + 基于 `BettingLowerCS` 的 anytime-valid 跨轮 FWER 非回退门控）设计清晰、工程直觉良好。作者在防泄漏协议（NFKC 零重叠审计、SHA-256 锁定、离线命名空间）、透明披露不显著 $p$ 值与 21 格完整扫参、以及静态陷阱（0/760 误路由）和锁后静默退化拦截方面的严谨度值得肯定。

**决定当前偏拒稿判定的关键阻塞问题：**
尽管选题与防泄漏纪律亮眼，稿件在当前状态下尚未达到 ICML 2027 录用门槛，主要受以下七项实质性问题制约：
1. **核心消融存在已证实的内部数值矛盾与混杂因子 `[C001]`**：同一 760 题盲测集上，`Tier1+2-Cascade` 在 Table 1（$U_{.002}=0.6316$, 65.13%）与 Table 4（$U_{.002}=0.6168$, 63.03%）出现 1.48 分效用 / 2.10 pp 准确率矛盾，且 Section 5.6 的显著性检验（$p=0.0002$）基于更低的 Table 4 数值；同时 Table 4 中 `Fusion-SelfVerify` 在 TS-ECE 与 TPR@20 上优于 `Fusion-2Peer`，却在 $\lambda=0.002$ 出现未解释的 3.69 pp 骤降，而最高 AUROC 的 `Fusion-1Peer`（0.7688）在主工作点 $\lambda=0.01$ 反而输给 `Tier1+2` 与 `Fusion-SelfVerify`，且存在 15 维 vs. 18 维能力头特征不对称。
2. **缺少 Algorithm 1 规定的统一验证锁模策略，主优势统计不显著且多数格点弱于极简基线 `[C002]`**：Algorithm 1 要求在 $\mathcal{D}_{\text{val}}$ 锁定 `mode`，但 Table 1/5 未报告统一的 `Graft (Auto-Mode)`，而是跨 4 种变体分别取胜者；即便如此，S1 盲测上对 `Single-glm-5.4`（$p=0.209$）、`Last-glm-5.4`（$p=0.264$）及 `DeOrch CA Tuned`（$p=0.086$）的成对效用提升均未达到 $p<0.05$；在 18 个非零 $\lambda$ 格点中，极简基线 `Best Last-New` 在 **12/18 格点**上同时击败 `Graft Cascade` 与 `Graft Hybrid`。
3. **真实 Token 计费下的建模错误导致大范围坍缩，且验证费率严重低估 Prefill 计算成本 `[C003]`**：Section 3.3 在期望效用目标中误用全局训练**中位数**而非（条件）**均值**估计 token 成本，导致重尾分布下低估 $5.6\times$–$10\times$，使所有 Graft 变体在 Token 计费 $\lambda \ge 0.015$ 全部回退到 `Base`；同时验证费 $c_{\text{ver}}=0.0302$ 仅取单请求空闲 RTT 比值，忽视了 Table 8 所示高达 `0.2662`–`0.4492` 的实际 prefill Token Ratio（2-peer 折合 $\approx 0.76$ 本地生成 token 量）。
4. **理论推导瑕疵与认证阶段高昂的“影子税” `[C004]`**：Proposition 2 Claim (2) 存在明确反例（遗漏 $V_{\text{pre}}^\star(x) > 0$ 前提）；Proposition 1 证明未严格处理 $E_{\text{var}}$ 相关性、竞争 logits 变化与 $\bar A(D;\pi)$ 对 $\pi(D)$ 的依赖；Eq. (12) 的 $V_{t,i-1}$ 及 Table 3 的 `LB` 未给出数学定义；`Shadow-then-Promote` 在主工作点 $\lambda=0.01$ 将 760 题总效用拉低至 `0.5314`（低于 `Random Cascade` 和 `DeOrch`），且对晋升后（post-promotion）漂移无保障。
5. **动机审计不充分与缺失关键基线 `[C005]`**：摘要声称继续 RL 会导致“工作流结构遗忘”，但全文零测量；50 步 GRPO 锁定实验来自不同规模的 7B 模型，9B 主实验模型仅跑 12 步即因 HTTP 429 限流中断；未比较基于相同 600 条配对反事实样本的离线 SFT/LoRA + `BettingLowerCS` 认证基线或简单 logit warm-start RL 修复。
6. **泛化范围窄且单切分评估 `[C006]`**：全部前瞻实验（S1–S4）仅基于单一编排器（Conductor 9B）、单一三模型本地池与单一随机切分，61.7% 盲测任务为单步（$K=1$），且仅替换终步 $K$。
7. **模板合规风险与可复核性缺口 `[C007]`**：提交使用了自定义压缩间距的 `icml2027.sty`（非官方模板），换回官方样式可能超出 8 页限制；多项关键公式与超参数未明示且未提供匿名代码。

**置信度总结：**
对所有核心批评均已完成全文、附录与编译 PDF 的反证复核，判断依据充分（Scholarly Confidence = 4/5）。剩余轻微不确定性仅来自缺少公开代码/日志，无法核实 Table 1 与 Table 4 中 `Tier1+2` 矛盾的底层成因。

---

## 3. 预审与投稿适配 / Desk Rejection Assessment

### 3.1 预审检查表

- **Check:** Paper Length（正文页数上限）
  **Status:** pass（附带模板风险提示）
  **Evidence:** `main.pdf` 正文（Section 1–6）结束于第 8 页右栏第 31 行，Impact Statement 始于第 8 页右栏第 32 行并延续至第 9 页左栏第 7 行，References 占第 9–10 页，Appendix A–F 占第 11–13 页，符合 ICML 8 页正文上限（不含 Impact Statement、References、Appendices）。
  **Consequence:** 当前 PDF 页数未越线，但因 `icml2027.sty` 压缩了章节与浮动体间距，切换至官方 ICML 2027 样式后存在越过 8 页线的较高风险 `[C007]`。
  **Required action:** 换用官方发布的 `icml2027.sty` 重新编译并确认正文严格 $\le 8$ 页。

- **Check:** Topic Compatibility（主题与社区适配）
  **Status:** pass
  **Evidence:** 论文研究多 LLM 编排器的持续池演化适配、执行时验证路由与 anytime-valid 统计非回退认证，契合 ICML 机器学习系统、决策路由与在线统计认证的核心兴趣。
  **Consequence:** 无主题错配风险。
  **Required action:** 无。

- **Check:** Minimum Quality（最低科学完整性）
  **Status:** pass
  **Evidence:** 包含完整引言、相关工作、方法、理论分析、多组实证实验、局限性讨论、Impact Statement、参考文献与完整证明/扫参附录。
  **Consequence:** 具备完整可审稿形态。
  **Required action:** 修复正文内部数值冲突 `[C001]` 与符号缺失 `[C007]`。

- **Check:** Policy / Anonymity / Compliance（匿名性与模板合规）
  **Status:** concern
  **Evidence:** （1）匿名性检查通过：作者栏为 `Anonymous Authors / Submitted to ICML`，全文、图表、注释、BibTeX 与 SHA-256 哈希均未发现作者/机构/仓库泄露。（2）**模板合规存在风险**：`icml2027.sty`（lines 1–3, 80–120）为自制近似样式（含自定义 `\icmlauthorblock`、`fancyhdr`、`lineno` 以及紧缩的 `\section` `-7pt`/`2.5pt` 与 `\textfloatsep 7pt`），并非 ICML 官方发布的标准模板；此外 ICML 2027 规范要求核实是否需附带 AI Disclosure Statement。
  **Consequence:** 若在正式投稿中保留篡改间距的自制 `.sty` 文件，可能面临 ICML 格式违规或 Desk Reject 风险 `[C007]`。
  **Required action:** 严格替换为官方 `icml2027.sty`，取消手动紧缩间距，并按 ICML 2027 官方 CFP 补充必要的 AI 使用披露声明。

- **Check:** Prompt Injection And Hidden Manipulation Detection（隐藏指令检测）
  **Status:** pass
  **Evidence:** 逐文件核查全部 `.tex` 源码与 PDF 提取文本，未发现白字、微字、注释提示词注入或针对 LLM 审稿人的隐藏操纵内容。
  **Consequence:** 无合规安全风险。
  **Required action:** 无。

- **Check:** Ethics And Reviewability（伦理、影响声明与可审性）
  **Status:** pass
  **Evidence:** 包含独立 `Impact Statement`（p.8–9），客观讨论代理评测器对齐风险、保守回退防护与开源计划；Appendix F 透明披露 47 例商业端内容过滤响应处理口径。
  **Consequence:** 伦理披露达标。
  **Required action:** 建议补充“认证后漂移监控责任”说明。

### 3.2 Desk Verdict

- **Desk rejection risk:** medium（源于非官方紧缩间距的 `icml2027.sty` `[C007]`；若换回官方样式且控页在 8 页以内，则降至 none/low）
- **Reason:** 正文页数、双盲匿名、Impact Statement 与主题均达标，但自制 `icml2027.sty` 修改了章节与浮动体间距且未使用官方模板结构。
- **Can be fixed before review?** yes

### 3.3 ICML 2027 Venue-Fit 摘要

- **Venue:** ICML 2027 (CCF-A)
- **Venue family:** Core Machine Learning / ML Systems
- **Primary scoring dimensions:** Soundness, Significance, Originality/Novelty, Clarity/Presentation, Reproducibility, ML Fit
- **Evidence package expected:** 严谨无瑕疵的数学证明、统一验证锁定的单一算法指标、具统计显著性的对比证据、对真实计费与系统开销的诚实核算、可复核的超参数与消融设计。
- **Likely reviewer taste:** 欣赏简洁优雅的 1-token 跨家族互验与防泄漏评测协议，但对“内部数字矛盾”、“理论反例”、“重尾中位数低估错误”及“多变体择优展示”极其敏感。
- **Likely AC concern:** 核心增益在主盲测集上对强基线不显著（$p=0.086$–$0.264$）、12/18 非零 $\lambda$ 格点不及极简 `Best Last-New`、且 Table 1/4 矛盾直接动摇核心消融论据。
- **Biggest mismatch risk:** 摘要/引言的强叙事（“全面击败旗舰与全部 DeOrch 变体”）与细表统计显著性、Token 计费退化、以及 `Shadow-then-Promote` 影子税之间的落差。
- **Writing moves that improve fit:** 修正全部数值矛盾与证明瑕疵，增补统一 `Graft (Auto-Mode)` 与均值/预测 token 成本修复，将摘要主张严格校准至可证统计区间内。

---

## 4. 论文摘要与贡献拆解 / Summary And Contributions

**研究问题：**
已通过 RL（如 GRPO/Dr.GRPO）在固定本地工人池 $\mathcal{W}_{\text{old}}$ 上训练完成的多模型编排器（以 Conductor 为代表），因以匿名 ID 隐式编码工人偏好，在外部模型池演化至 $\mathcal{W}' = \mathcal{W}_{\text{old}} \cup \mathcal{W}_{\text{new}}$（加入更强商业旗舰、价格变化或存在静默退化端点）时面临两难：继续在线 RL 会遭遇 softmax 选择锁定并伴随高昂 API 开销；而冻结编排器仅做执行前路由（如静态嫁接或 DeOrch）又受限于仅靠 prompt 预测黑盒专家优势的信息瓶颈。

**提出机制（Graft 框架）：**
1. **冻结结构 + 零新增模型 1-Token 跨家族互验（Section 3.1–3.2）：** 完全冻结 $\pi_{\text{old}}$ 与三家族本地池 $\mathcal{W}_{\text{old}}$（`Devstral-24B`, `Gemma-27B`, `Qwen3-32B`），保留 DAG 拓扑 $\sigma$ 与前缀步骤 $1\dots K-1$，仅对终步 $K$ 做残差转交决策。执行本地工作流后，融合 34 维零调用遥测特征（`Tier1+2`）与来自异构本地同伴 $w \in \mathcal{W}_{\text{old}}\setminus\{a_K\}$ 的 1-token prefill $\mathrm{P}(\text{Yes})$ 对数几率 $\ell_w$，经 5 折嵌套分家族 1D 校准与二阶段堆叠得到失败检测器 $\hat p_{\text{det}}$，并基于 6 簇 MiniLM 球面原型构建紧凑专家能力头 $\hat p_m$（折外 Brier 择优 Joint 或 Conditional）。
2. **成本感知三动作残差路由（Section 3.3）：** 在 $U_\lambda = R - \lambda C$ 目标下提供 `Cascade`、`Selective-Verify`（仅在 $\hat p_{\text{tier}} \in [w_L, w_H]$ 时触发 2-peer 验证）以及统一执行前 `Bypass`、执行时 `Cascade` 与 `Keep` 的 `Hybrid` / `Hybrid-Greedy` 策略。
3. **Anytime-Valid 跨轮非回退认证（Section 3.4, 4）：** 基于预设物理效用跨度 $S_t = 1 + \lambda\Delta C_{\max,t}$ 对配对效用差 $d_{t,i}$ 构造单侧正鞅 `BettingLowerCS`（Waudby-Smith & Ramdas, 2024），以 $\delta_t = \delta/(t(t+1))$ 控制跨 $T$ 轮池演化的族错误率（FWER $< \delta$），通过 `Shadow-then-Promote` 在认证通过前继续服务旧策略。

**贡献类型与核心主张（来自 Abstract、Section 1、Section 4 与 Section 6）：**
- **主贡献：** 将多模型编排器池演化适配从在线 RL 重训或纯执行前路由，转化为“冻结工作流 + 零新增模型 1-token 跨家族执行时验证 + 成本感知混合残差路由 + anytime-valid 非回退门控”的完整框架。
- **支撑理论：** Proposition 1（表格 softmax GRPO 的 $\Omega(1/\pi_0)$ 选择锁定）、Proposition 2（执行时 EVOI 与沉没成本边界）、Theorem 1（跨多轮 FWER 非回退保证）。
- **核心实证主张：**
  1. 在 1,360 题（760 盲测）四域前瞻基准（S1）的 $\lambda=0.002$ 下达到 67.37% @ 8.49，同时在准确率与成本上超越最强单旗舰 `Single-glm-5.4`（65.66% @ 10.00）及固定多步基线 `Last-glm-5.4`（66.71% @ 10.71）。
  2. 在异构、等权与 Token 加权三种成本前沿上（nAUACC）击败全部 8 种 `DeOrch-Multi` 变体，并在历史 5 种子 985 题基准上 5/5 工作点领先。
  3. 1-token 跨家族互验显著提升失败检测 AUROC（$0.7305 \to 0.7623$–$0.7688$, $p \le 0.022$），并在下游路由中以 $p \le 0.0002$ 显著超越 `Tier1+2` 与 `AutoMix`-style 自验证。
  4. 在静态陷阱场景（S2/S3）保持 0.00%（0/760）误路由，并在锁后静默退化（Exp 2b）与多轮序列化演化（S4）中实现零服务回退。

---

## 5. 主要优势 / Strengths

1. **问题定义真实且切中多模型编排部署痛点（Section 1, Section 3.1）：** 区别于单模型静态查询路由，论文聚焦 RL 训练的多步编排器（Conductor/Fugu 范式）在外部前沿模型持续迭代时的适配难题，准确指出匿名工人 ID 导致的探索锁定与纯执行前路由的信息瓶颈。
2. **复用既有本地异构池做 1-token 跨家族互验的机制简洁且有实质检测收益（Section 3.2, Table 4, Figure 4(b)）：** 无需训练或额外托管专用验证器，直接调用已在 $\mathcal{W}_{\text{old}}$ 中的非作者模型做 1-token prefill $\mathrm{P}(\text{Yes})$ 判断，并敏锐发现跨家族 raw log-odds 存在 $>4\times$ 尺度异质性（Devstral $+7.0$ vs. Gemma $+29.25$），经折内二阶段校准将失败检测 AUROC 从 `0.7305` 显著提升至 `0.7623`–`0.7688`（$p = 0.0004$–$0.0216$），温度缩放后 ECE 降至 `0.058`–`0.060`。
3. **罕见的防泄漏评测纪律与结果透明度（Section 5.1, Section 5.3, Section 6, Appendix B, F）：** 构建了经 ID 与 NFKC 文本零重叠审计的 1,360 题前瞻四域面板，所有策略在离线网络命名空间中通过 SHA-256 锁定后一次性盲测（6,064/6,064 零传输失败）；作者诚实披露不显著的 $p$ 值（$0.086$–$0.264$）、全部 21 格无筛选扫参表（Table 5）、Token 计费回退根因、以及 `Shadow-then-Promote` 的真实全成本。
4. **安全门控对静态陷阱与锁后静默退化的防护效果扎实（Section 3.4, Theorem 1, Table 3, Figure 5）：** 将 Waudby-Smith & Ramdas (2024) 投注置信序列与 $\delta_t=\delta/(t(t+1))$ 跨轮分配结合，在 S2/S3 保持 0/760 陷阱路由（对比 DeOrch 最高 13.55%），在 Exp 2b 锁后静默退化压力测试中将未认证策略的 $-4.61$ 至 $-16.05$ pp 暴跌完全拦截为零回退。
5. **多步工作流前缀保留价值与 5 种子历史基准验证清晰（Section 5.3–5.4, Table 2, Appendix C Table 7）：** 在 $K \ge 2$ 多步工作流（$n=287$）上，保留 Conductor 冻结前缀使 Graft 在 $\lambda=0.002$ 领先 `Single-glm-5.4` 达 `+6.97 pp`（66.90% vs. 59.93%）；在 5 种子 985 题历史基准（Table 2）中，Graft 在 5/5 工作点击败全部 8 种 DeOrch 变体，并在高价区（$\kappa \in \{10, 20\}$）避免了所有 DeOrch 变体跌破 `Base` 的回退。

---

## 6. 主要问题与严重程度 / Major Concerns

### C001: Table 1 与 Table 4 中 `Tier1+2` 级联基线存在已证实的内部数值矛盾，且 Exp 4 自验证消融存在未解释的机制反转与特征混杂
- **Type / 类型:** confirmed_flaw
- **Severity / 严重程度:** major
- **Location / 位置:** Section 5.3 Table 1 (p.6, row `Tier1+2-Cascade (no peer verify)`), Section 5.6 (p.7–8, text lines 171–174 & Table 4 rows `Tier1+2`, `Fusion-SelfVerify`, `Fusion-1Peer`, `Fusion-2Peer`), Section 3.2 (p.3, $\phi_{\text{cap}}$ dim 15 vs. 18), Appendix E Table 9 (p.13).
- **Evidence / 证据:**
  1. **直接数值矛盾：** 在同一 760 题 S1 盲测集（Heterogeneous 定价）上，Table 1 报告 `Tier1+2-Cascade (no peer verify)` 在 $\lambda=0.002$ 为 **65.13% @ 9.87 ($U=0.6316$)**，在 $\lambda=0.01$ 为 **60.66% @ 4.67 ($U=0.5599$)**；而 Table 4 与 Section 5.6 正文却报告 `Tier1+2 (telemetry only)` 在 $\lambda=0.002$ 为 **63.03% ($U=0.6168$)**、在 $\lambda=0.01$ 为 **$U=0.5613$**（两表中的 `Fusion-2Peer` 则完全一致，均为 `0.6567` / `0.5670`）。Section 5.6 据更低的 `0.6168` 得出“跨家族互验显著超越纯遥测 `$+0.0399, p=0.0002$`”的核心结论，而全文未给出任何关于存在两套不同 `Tier1+2` 级联配置的说明。
  2. **检测指标与下游路由的剧烈反常：** Table 4 中，`Fusion-SelfVerify` 与 `Fusion-2Peer` 的 AUROC 仅差 `0.0048`（`0.7575` vs. `0.7623`）、Brier 仅差 `0.0011`（`0.2148` vs. `0.2137`），且 `Fusion-SelfVerify` 的温度缩放 ECE（`0.056` vs. `0.058`）与 TPR@20（`56.7%` vs. `54.5%`）均**优于** `Fusion-2Peer`；但到下游路由 $\lambda=0.002$ 时，`Fusion-2Peer` 却骤增 `+0.0339` 效用 / `+3.69 pp` 准确率（$p < 10^{-4}$）。更反常的是，拥有全场最高 AUROC（`0.7688`）与最高 TPR@20（`59.6%`）的 `Fusion-1Peer`，在主工作点 $\lambda=0.01$ 的下游效用仅为 **`0.5525`**——反而**输给** `Tier1+2`（`0.5613`）和 `Fusion-SelfVerify`（`0.5562`）！
  3. **特征维度混杂与关键指标缺失：** Section 3.2 写明 `Tier1+2`/`Self-Verify` 的专家能力头 $\phi_{\text{cap}}$ 为 15 维，而跨家族观察者额外加入了 3 维校准 peer 统计量（18 维），使 Exp 4 未能干净隔离“检测器 $\hat p_{\text{det}}$ 变好”与“能力头输入维度增多”的贡献；且 Table 4 缺失各变体的 `Acc`、`Cost`、锁定阈值 $\theta$ 及全前沿 `nAUACC`，无法排除 $\lambda=0.002$ 处 3.69 pp 落差源于小验证集（$n=200$）上 $\theta$ 离散跳变的偶然效应。
- **Countercheck / 反证复核:** 逐行检查 Section 3.2、Section 5.3、Section 5.6、Appendix E（Table 9 仅有一列 `Tier1+2` 能力头，且各观察者在三大旗舰上的 OOF AUROC/Brier 几乎无差异，如 `glm-5.4` 均为 `.603–.608 / .227–.228`）及 Appendix F，确认全文没有任何文字解释 Table 1 与 Table 4 的 `Tier1+2` 差异，也未讨论 `Fusion-1Peer` 在 $\lambda=0.01$ 的倒挂。该问题完全成立。
- **Judgment / 判断:** 严重削弱论文最核心的机理主张（“跨家族 1-token 互验而非自验证或遥测驱动了决定性的下游路由收益”），并引发对实验脚本口径一致性的直接质疑。
- **Criterion / 维度:** Soundness / 正确性, Evidence / 证据
- **Resolution / 解决或改判条件:** 核清并统一 Table 1 与 Table 4 中 `Tier1+2` 的实验口径（若确为两套配置需说明差异并重新计算对比 Table 1 `0.6316` 的 $p$ 值）；在 Table 4 补全全部检测器对应的 `Acc`、`Cost`、锁定 $\theta$、升级率及全前沿 `nAUACC`；在相同特征维度（给 `Fusion-SelfVerify` 同等对称的校准统计特征）与成本匹配/固定 $\theta$ 曲线下重新验证跨家族相对于自验证的净收益，并解释 `Fusion-1Peer` 在 $\lambda=0.01$ 的性能退化。
- **Status / 状态:** unresolved

### C002: 缺少 Algorithm 1 规定的统一验证锁模策略（`Auto-Mode`），且 S1 对强基线的成对效用优势统计不显著、多数格点不及极简基线 `Best Last-New`
- **Type / 类型:** unsupported_claim
- **Severity / 严重程度:** major
- **Location / 位置:** Abstract (p.1), Section 1 (p.2), Section 3.3 Algorithm 1 Step 2 (p.4), Section 5.3 Table 1 (p.6) & text (p.5–6), Appendix B Table 5 (p.12), Appendix C Table 7 (p.12).
- **Evidence / 证据:**
  1. **缺席的统一锁模策略：** Algorithm 1 Step 2 明确规定在 $\mathcal{D}_{\text{val}}$ 联合锁定 `(mode, \theta, [w_L, w_H])`，但 Table 1 与 Table 5 均未报告单一的 `Graft (Auto-Mode)`，而是并列展示 4 个变体（`Cascade`, `Selective-Verify`, `Hybrid`, `Hybrid-Greedy`）并在正文中按指标分别引用最优变体：$\lambda=0.002$ 引用 `Cascade/Selective-Verify`（此时 `Hybrid` `0.6409` 与 `Hybrid-Greedy` `0.6424` 均**输给** `Last-glm-5.4` `0.6457` 和 `DeOrch CA Tuned` `0.6448`）；$\lambda=0.01$ 引用 `Hybrid/Hybrid-Greedy`；Hetero nAUACC 引用 `Selective-Verify`，Equal nAUACC 引用 `Cascade`（而 `Hybrid` 在 Hetero 与 Token nAUACC 均低于 `DeOrch CA Tuned`）；Table 5 的 “16/21” 与 “9/21” 胜率亦按 $\max(\text{Cascade}, \text{Hybrid})$ 事后择优统计。
  2. **主基准统计显著性不足：** S1（$n=760$）上，Graft 相对强基线的成对效用差均未达 $p<0.05$：$\lambda=0.002$ 对比 `Single-glm-5.4` 为 $\Delta U=+0.0201$（95% CI $[-0.0113,+0.0506]$, $p=0.209$），对比 `Last-glm-5.4` 为 $\Delta U=+0.0110$（95% CI $[-0.0084,+0.0295]$, $p=0.264$）；$\lambda=0.01$ 对比 `DeOrch CA Tuned` 为 $\Delta U=+0.0218$（95% CI $[-0.0033,+0.0465]$, $p=0.086$），对比 `Online-TS Val-Frozen CA` 为 $p=0.099$。全文未报告 `nAUACC` 的置信区间或显著性检验，其中 Token nAUACC 领先最佳 DeOrch 仅 `0.0006`（`0.6512` vs. `0.6506`），且低于 `Best Last-New`（`0.6578`）。
  3. **极简基线 `Best Last-New` 占优多数格点：** 在 Table 5 全部 18 个非零 $\lambda$ 格点中，无需任何验证调用或路由模型的 `Best Last-New` 在 **12/18 格点**同时击败 `Graft Cascade` 与 `Graft Hybrid`（单一 `Cascade` 仅赢 4/18，单一 `Hybrid` 仅赢 3/18）。在占总量 61.7% 的 $K=1$ 任务上（Table 7），$\lambda=0.002$ 时 `Single-glm-5.4`（69.5% @ 10.0, $U=0.6750$）在准确率和效用上均高于 `Graft Cascade`（68.2% @ 6.75, $U=0.6685$）。
- **Countercheck / 反证复核:** 核查 Section 5.3 第 2–3 段、Section 5.4（Table 2 历史 5 种子单专家基准，Graft 5/5 显著击败 DeOrch 并在 $\kappa \in \{10, 20\}$ 避免回退）及 Section 6。作者在 Section 5.3 诚实列出了上述 $p$ 值与 9/21 胜率，避免了刻意隐瞒；但 Abstract 与 Section 1 的强硬表述未充分反映统计不显著性与多数非零 $\lambda$ 格点劣势，且缺少真正的验证锁模 `Auto-Mode` 行使得多变体并列对比存在选择偏差。问题成立（按作者诚实披露的事实校准其严重度为 major）。
- **Judgment / 判断:** 显著削弱“Graft 在三大计费前沿全面超越 DeOrch 与商业旗舰”的实证说服力，使审稿人怀疑复杂执行时路由在真实多工作点部署中是否优于极简的验证选臂（`Best Last-New`）。
- **Criterion / 维度:** Evidence / 证据, Significance / 意义
- **Resolution / 解决或改判条件:** 严格按 Algorithm 1 报告单一验证锁定 `Graft (Auto-Mode)` 在 Table 1 与 Table 5 中的结果；补充 `nAUACC` 的配对 bootstrap 95% CI 与 $p$ 值；在 Abstract 与 Section 1 中将优势表述严格限定到经检验显著的工作区间与成本节省维度，避免用多变体事后最大值作为整体胜率。
- **Status / 状态:** unresolved

### C003: Token 计费下误用中位数估计期望成本导致 $\lambda \ge 0.015$ 全面退化至 `Base`，且 $c_{\text{ver}}=0.0302$ 的 RTT 计费严重低估真实 Prefill 计算与 Token 开销
- **Type / 类型:** confirmed_flaw
- **Severity / 严重程度:** major
- **Location / 位置:** Section 3.2 (p.3), Section 3.3 (p.3, definition of $c_m$), Section 5.1 (p.5), Section 5.3 item 3 (p.6), Section 6 Limitation (2) (p.8), Appendix B Table 5 (p.12), Appendix D Table 8 (p.12).
- **Evidence / 证据:**
  1. **中位数替代均值的建模错误：** 目标函数 $J_\lambda(g) = \mathbb{E}[R - \lambda C]$ 的贝叶斯最优决策边界依赖条件期望成本 $\mathbb{E}[C_m \mid z]$（至少应为训练**均值**），但 Section 3.3 却将 Token 计费下的 $c_m$ 定义为“全局训练**中位数**输出 token $\times$ 单价”。由于推理 LLM 输出长度高度右偏重尾（中位数 78/91 tokens 预测成本 `0.39/1.21`，实际均值达 `3.90/6.81`，低估 **$5.6\times$–$10\times$**），导致所有有限阈值 $\theta \le 0.10$ 在 $\mathcal{D}_{\text{val}}$ 过度升级并触发安全回退，使 `Graft Cascade` 与 `Graft Hybrid` 在 Token 计费 $\lambda \in \{0.015, 0.020, 0.030\}$ 全部锁死 $\theta=\infty$（退化为 `Base` 52.63%），落后 `Best Last-New` 达 `0.060`–`0.084` 效用，在 $\lambda=0.015, 0.020$ 落后 `DeOrch CA Tuned` 达 `0.028`–`0.046` 效用（且在 $\lambda=0.010$ 亦小幅落后两者）。
  2. **Prefill 计算与 Token 开销被低估一个数量级：** 1-token 跨家族互验需要把完整 `(question, answer)` 重新输入异构同伴模型（无法复用作者模型的 KV cache，且需在显存中常驻多个 24B–32B 模型）。Appendix D Table 8 显示，实测 1-token 互验的 **Token Ratio 高达 `0.2662`–`0.4492`**（中位数 `0.3813`，是 RTT Ratio `0.0302` 的 **$12.6\times$**！）。在批处理吞吐受限（compute-bound）的 GPU 服务或包含输入 prefill 的真实 token 计费模型中，2-peer 验证每次开销接近 $2 \times 0.38 = 0.76$ 次本地生成 token 量；即便按 `0.38` 计入，在 $\lambda=0.01$ 下 2-peer 验证额外增加约 `0.0070` 效用损耗，足以完全抹平 Table 1 中 `Graft Cascade`（`0.5670`）相对 `Tier1+2-Cascade`（`0.5599`）的 `+0.0071` 净优势。而 Appendix D 的敏感性扫参仅测至 $c_{\text{ver}}=0.2$，仍低于最低单个模型的实测 Token Ratio（`0.2662`）。
- **Countercheck / 反证复核:** 核查 Section 5.3 item 3、Section 6 Limitation (2) 与 Appendix D Table 8。作者诚实诊断了中位数低估错误（因遵守盲测锁未返工）并公开列出了 Table 8 的 `Token Ratio` 列，这是良好科研纪律的体现；同时 `Selective-Verify` 仅对不确定区间触发验证，可部分缓和 $c_{\text{ver}}$ 上升的冲击。但方法定义本身的统计错误导致最贴近现实的 Token 计费制度半数以上工作点失效，且“几乎免费（$c_{\text{ver}}=0.030$）”的核心卖点在真实算力/输入 token 成本模型下缺乏充分验证。问题成立。
- **Judgment / 判断:** 直接动摇方法在现实商业 API 计费场景（按输入+输出 token 计费及高并发批处理推理）中的实用性与前沿优势主张。
- **Criterion / 维度:** Soundness / 正确性, Evidence / 证据, Significance / 意义
- **Resolution / 解决或改判条件:** 将 Token 成本估计器修正为基于 $\mathcal{D}_{\text{train}}$ 拟合的（分簇/prompt 条件或至少全局）**均值** token 预测器，并在新的独立验证/测试集上证明 $\lambda \ge 0.015$ 不再坍缩；将 $c_{\text{ver}}$ 敏感性分析扩展至真实 Token/Prefill 计费区间（如 $c_{\text{ver}} \in [0.25, 0.45]$ 及批处理吞吐开销），明确界定“低延迟单并发”与“吞吐/token 计费”下 `Cascade` 与 `Selective-Verify` 的适用边界。
- **Status / 状态:** unresolved

### C004: Proposition 2 Claim (2) 存在数学反例，Proposition 1 证明存在未明示近似，且 Theorem 1 存在公式欠定义与认证高“影子税”/晋升后漂移盲区
- **Type / 类型:** confirmed_flaw
- **Severity / 严重程度:** major
- **Location / 位置:** Section 3.4 (p.4), Section 4 Proposition 1, Proposition 2, Theorem 1 (p.4–5), Appendix A.1–A.3 (p.11), Section 5.3 Table 1 (p.6), Section 5.5 Table 3 (p.8).
- **Evidence / 证据:**
  1. **Proposition 2 Claim (2) 确认反例：** Section 4 (p.4, lines 26–28) 断言：当 $\mathrm{EVOI} < \delta_{\text{loc}}(x) + \lambda c_{\text{ver}}^{\text{tot}}$ 时，`\textsc{Bypass}` 严格支配 `\textsc{Cascade}`。**反例：** 设执行前最优动作是 `\textsc{Keep}`，例如 $\max_m (U_m(X_{\text{pre}}) + \lambda c_{\text{loc}}(a_K)) = -0.5 < 0$，则 $V_{\text{pre}}^\star(x)=0$ 且 $\delta_{\text{loc}}(x)=0$；再取 $\mathrm{EVOI}=0.001 < \lambda c_{\text{ver}}^{\text{tot}}=0.002$。此时条件 $\mathrm{EVOI} < \delta_{\text{loc}}(x) + \lambda c_{\text{ver}}^{\text{tot}}$ 严格满足，但 `Bypass` 净收益为 $-0.5$，`Cascade` 净收益为 $V_{\text{casc}}^\star = -0.001$，`Keep` 净收益为 $0$——实际是 `Keep` 支配两者，而 **`Cascade` 反而比 `Bypass` 高出 0.499**！证明 A.2 实际仅推出了 $V_{\text{pre}}^\star(x) > V_{\text{casc}}^\star(x)$（即最优执行前路由 `Bypass/Keep` 优于 `Cascade`），若要断言 `Bypass` 严格支配 `Cascade`，必须附加前提 $V_{\text{pre}}^\star(x) > 0$。
  2. **Proposition 1 证明严谨性不足：** Proof A.1 直接写出 $\mathbb{E}[\Delta z_D] = \eta q \pi(D)\bar A(D)$，未处理事件 $\mathbb{I}[a_i=D]$ 与组内非零方差事件 $E_{\text{var}}$ 之间的统计相关性（应将系数写为 $\Pr(E_{\text{var}} \mid a_i=D)$），且在积分分离变量 ODE 时将 $q$ 与 $\bar A(D)$ 视作与 $\pi(D)$ 无关的常数并“固定竞争 logits”。然而在多臂 GRPO 中 $\sum_w \Delta z_w = 0$（竞争 logits 必然同步演化）且标准化优势 $\bar A(D; \pi)$ 随 $\pi(D)$ 增大而变化，仅当引入上界常数并说明竞争项界限时，$\Omega(\cdot)$ 下界才严格成立。
  3. **Theorem 1 欠定义与在线认证实用边界：** Eq. (12) 中的 `running variance sum V_{t,i-1}` 未给出数学公式（无法验证其是否严格 $\mathcal{G}_{t,i-1}$-可预测以及是否对应 Waudby-Smith & Ramdas Eq. 26 中的 $\frac{1}{4}+\sum_{j=1}^{i-1}(z_j-\hat\mu_j)^2$）；Figure 1 与 Table 3 中的下界数值 `LB`（如何由 $M_{t,n}(m)$ 反演得到）及各实验所用物理跨度 $S_t$ 均未定义；此外 Theorem 1 依赖认证期 i.i.d. 平稳性，且一旦在 $n_{\text{stop}}+1$ 晋升后停止影子对照，对**晋升后（post-promotion）**发生的静默端点退化没有任何统计保护。同时在主工作点 $\lambda=0.01$（Table 1），`Shadow-then-Promote` 需额外 `353`–`614` 条带真值标签的认证样本（叠加 600 条训练+验证共约 950–1,200 条标注任务），将 760 题总效用压低至 **`0.5314`**（低于 `Random Cascade` `0.5395`、`Single-glm-5.4` `0.5566` 与 `DeOrch CA Tuned` `0.5577`），而在 S4 R3（$n=254$）因检验力不足未能晋升正增益旗舰。
- **Countercheck / 反证复核:** 逐行复核 Appendix A.1–A.3、Section 3.4、Table 1、Table 3 与 Section 6 Limitation (3)。确认 Appendix A.3 关于 Theorem 1 超鞅性、Ville 不等式与望远镜级数联合界的主体证明在 $V_{t,i-1}$ 可预测的前提下是正确的，且 Limitation (3) 坦诚讨论了影子税需 $N \gg n_{\text{stop}}$ 摊薄与小流检验力限制；但 Proposition 2 Claim (2) 反例、Proposition 1 隐含近似、公式欠定义以及晋升后漂移边界均为明确未解决问题。问题成立。
- **Judgment / 判断:** 理论部分存在可直接被审稿人抓出的硬伤反例与欠定义公式，降低了理论贡献的可信度；同时 `Shadow-then-Promote` 的高样本税削弱了“轻量低成本适配”的实际部署叙事。
- **Criterion / 维度:** Soundness / 正确性, Reproducibility / 可复核性, Significance / 意义
- **Resolution / 解决或改判条件:** 修正 Proposition 2 Claim (2) 补充前提 $V_{\text{pre}}^\star(x) > 0$（或改述为最优执行前路由支配 `Cascade`）；重写 Proposition 1 条件，使用一致上界 $q_{\max}, A_{\max}$ 推导严格不等式并说明竞争 logits 影响（或限定为双臂/局部小 $\pi$ 定理）；补全 $V_{t,i-1}$、`LB` 反演公式及各场景 $S_t$ 数值；明确区分“锁后认证前退化”与“晋升后持续退化”的边界。
- **Status / 状态:** unresolved

### C005: 动机审计存在 7B/9B 模型错配、未验证“工作流结构遗忘”主张，且缺少强离线适配基线（Offline SFT/LoRA + `BettingLowerCS` 与暖启动 RL）
- **Type / 类型:** unsupported_claim
- **Severity / 严重程度:** major
- **Location / 位置:** Abstract (p.1), Section 1 (p.1, Failure Mode 1), Section 3.1 (p.3), Section 5.2 (p.5).
- **Evidence / 证据:**
  1. **“工作流结构遗忘”无任何证据支撑：** Abstract 断言继续 RL 会造成 *"high retraining cost, and forgetting of workflow structure"*，但全文及附录中没有任何指标或实验测量过继续训练前后 DAG 拓扑、步数分布或旧工人子任务准确率的遗忘幅度。
  2. **动机实验与主实验脱节且未收敛完成：** 50 步 GRPO 6.97% 采纳率来自一个 **7B** Conductor 单增模型旧实验；而在主实验所使用的 **9B** 四域 Conductor 上，成本感知 Dr.GRPO 仅运行 12 步就因 **HTTP 429 接口限流**中断——这属于 API 速率限制工程障碍，而非完整的 RL 算法失败对比。
  3. **缺少自然且公平的替代基线：** Graft 已经为 $\mathcal{D}_{\text{train}} \cup \mathcal{D}_{\text{val}}$ 采集了 600 道题在所有商业端点上的配对反事实结果（1,800 次商业 API 调用）。利用完全相同的 600 条离线反事实轨迹，可以直接对 Conductor 9B 做**离线 SFT / LoRA / RFT**（无需在线探索，彻底绕过选择锁定），再套用与 Graft 完全相同的 `BettingLowerCS` 门控即可获得同等非回退保证！Section 5.2 仅用一句括号（*"still alters $\pi_{\text{old}}$ weights without non-regression bounds"*）将其一笔带过，忽视了 `BettingLowerCS` 本身与策略参数化无关。此外也未测试极简 RL 修复（如对新工人 token 做 logit 偏置暖启动或施加熵正则/强制探索）。
- **Countercheck / 反证复核:** 全文检索 Section 1、3.1、5.2 与 Appendices A–F，确认不存在任何工作流遗忘定量数据、任何离线 SFT/LoRA 基线或 logit 暖启动 RL 对比。问题完全成立。
- **Judgment / 判断:** 论文第一大动机支柱（“必须完全冻结 $\pi_{\text{old}}$ 而不能微调编排器”）缺乏决定性实证对照，使审稿人质疑为何不在相同 600 条反事实数据上做离线 LoRA + 认证门控。
- **Criterion / 维度:** Evidence / 证据, Soundness / 正确性
- **Resolution / 解决或改判条件:** 删除或降调 Abstract 中未经证实的“causing forgetting of workflow structure”断言（或补充继续 RL 前后工作流结构变化与本地任务准确率退化测量）；在 9B 四域设定上补充（a）带退避重试和 logit 暖启动/熵正则的继续 RL 对照，以及（b）基于相同 600 条反事实轨迹训练并套用 `BettingLowerCS` 的离线 SFT/LoRA 基线。
- **Status / 状态:** unresolved

### C006: 前瞻基准局限于单一编排器、单一本地池与单一随机切分，且终步限定使 61.7% 任务退化为单步路由
- **Type / 类型:** unsupported_claim
- **Severity / 严重程度:** major
- **Location / 位置:** Section 3.1 (p.3), Section 5.1 (p.5), Section 5.3 (p.6), Section 6 Limitation (1) (p.8), Appendix C Table 7 (p.12).
- **Evidence / 证据:**
  1. **单一编排器、单一本地池与 S1–S4 单切分：** 所有前瞻实验（S1–S4）仅测试一个编排器（`Conductor 9B`）、一个特定的三家族 24B–32B 本地池，以及唯一一次随机切分（`seed=20261202`，验证集仅 $n=200$）。S1–S4 未提供跨切分方差，难以评估小验证集上阈值 $\theta$、校准参数与 Joint/Conditional 锁定的稳定性（这可能是 Table 4 中 `Fusion-1Peer` 在 $\lambda=0.01$ 反常下挫的根因之一）。
  2. **终步限定与 $K=1$ 占比偏高：** 61.7%（469/760）的盲测任务仅规划了单步工作流（$K=1$），而在 $K=1$ 上 Conductor 的提示词改写反使 `Last-glm-5.4`（67.4%）低于直接调用 `Single-glm-5.4`（69.5%），Graft 在 $\lambda=0.002$ 胜过 `Single-glm-5.4` 的收益几乎全部来自 37.8% 的多步任务（$K \ge 2$）。此外方法假设 $\mathcal{W}_{\text{old}}$ 天然包含 $\ge 2$ 个强且异构的本地家族，且无法修复多步工作流中前缀步骤 $1\dots K-1$ 的错误。
- **Countercheck / 反证复核:** 核查 Section 5.4（历史 985 题确实包含 5 个随机种子，但仍基于同一 Conductor 9B 与同一本地池，且仅加入单个弱商业模型 `glm-5.3-flash`）和 Section 6 Limitation (1)（作者诚实承认了单一编排器与终步限定）。因此该问题不构成隐瞒，但仍限制了论文对通用“LLM 编排器演化框架”的外部效度与 ICML 级实证广度。
- **Judgment / 判断:** 实证广度偏窄，缺乏跨编排器/跨池泛化与多专家 S1 设定下的跨切分方差验证。
- **Criterion / 维度:** Evidence / 证据, Significance / 意义
- **Resolution / 解决或改判条件:** 至少在 S1–S3 面板上补充多切分交叉验证或重复抽样锁定稳定性分析（检验 $n_{\text{val}}=200$ 下的方差）；如条件允许，补充第二个编排器架构（如不同规模或基于规则/SFT 的多步编排器）或显式探讨本地池同质/仅含 2 模型时的退化边界，并将全文主张限定为“异构本地池下的终步残差适配”。
- **Status / 状态:** unresolved

### C007: 使用非官方紧缩间距的自定义 `icml2027.sty` 模板，且存在多项关键实现与可复核性缺口
- **Type / 类型:** confirmed_flaw
- **Severity / 严重程度:** major
- **Location / 位置:** `icml2027.sty` (lines 1–3, 80–120), Section 3.2–3.4 (p.3–4, Eq. 6, Eq. 12), Section 5.1–5.6, Appendix C & F (p.11–13), Impact Statement (p.8–9).
- **Evidence / 证据:**
  1. **模板与格式合规风险：** `icml2027.sty` 为自定义编写的近似排版宏包（含自定 `\icmlauthorblock`、`fancyhdr`、`lineno`），并手动压紧了章节与浮动体间距（`\section` 间距 `-7pt`/`2.5pt`，`\textfloatsep 7pt`，`\floatsep 6pt`，`\intextsep 6pt`）。由于当前正文已占满第 8 页约 90%，换回官方 ICML 2027 模板极易超出 8 页硬限制；同时直接提交自制压距模板面临 Desk Reject 风险。此外需核验是否缺失 ICML 2027 要求的 AI Disclosure Statement。
  2. **多项未定义符号与缺失复现细节：** Eq. (6) 中的 $\Delta_{i,m}^{\text{oof}}$ 从未定义（无法判断是折外概率预测差还是真实奖励差）；Section 3.2 中的 `shift` 特征与 `+3 calibrated peer summary stats` 未给出定义；Eq. (12) 的 $V_{t,i-1}$、Table 3/Figure 1 的 `LB` 反演公式、各成本制度下的 $S_t$/$\Delta C_{\max,t}$ 数值均缺失；Appendix F 称 `has_yes`/`has_no` 传入“1D 校准器”（实际已成为多维逻辑回归）却未说明缺失 `Yes`/`No` 时 $\ell_w$ 的填充值及缺失率；所有 L2 逻辑回归正则系数、`DeOrch-Multi` 带宽搜索网格与 Online-TS 先验/特征、`Domain-Bandit` 与 `Static Pre-Exec` 精确规格、`Conductor 9B` 的 SFT+Dr.GRPO 训练配置均未给出；亦未附匿名代码压缩包。
- **Countercheck / 反证复核:** 完整核查 `icml2027.sty`、`main.tex` 与 Appendix F。Appendix F 提供了 1-token prompt、34 维 `z_tier` 名称、`nAUACC` 公式与 SHA-256 哈希，具有一定透明度，但上述公式定义、超参数细节与官方模板合规性确实缺失。问题完全成立。
- **Judgment / 判断:** 同时造成潜在格式预审风险与独立复现障碍。
- **Criterion / 维度:** Reproducibility / 可复核性, Clarity / 清晰度
- **Resolution / 解决或改判条件:** 立即切换至官方 ICML 2027 样式文件并精简排版确保正文严格 $\le 8$ 页（并补齐官方要求的 AI 声明）；在正文/附录补全 $\Delta_{i,m}^{\text{oof}}$、`shift`、3 维 peer 统计量、$V_{t,i-1}$、`LB`、$S_t$、缺失 token 处理、全部正则/带宽超参数与基线规格，并随稿提供匿名代码与锁文件复现脚本。
- **Status / 状态:** unresolved

---

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C008: Tables 2, 3, 7 存在误导性加粗、斜杠语义混用与未定义列指标
- **Type / 类型:** confirmed_flaw
- **Severity / 严重程度:** minor
- **Location / 位置:** Section 5.4 Table 2 (p.7), Section 5.5 Table 3 (p.8), Appendix C Table 7 (p.12).
- **Evidence / 证据:**
  - Table 7 在 $K \ge 2, \lambda=.01$ 加粗了 `Graft (Hybrid)` 的 `0.5405`，尽管同列上方 `Last-glm-5.4` 更高（`0.5453`）；在 $K=1, \lambda=.002$ 加粗了 `Graft (Cascade)` 的 `68.2@6.75`（$U=0.6685$），尽管 `Single-glm-5.4` 准确率与效用均更高（`69.5@10.0`, $U=0.6750$），而表注并未说明“仅在非固定路由方法中加粗”。
  - Table 3 Exp 2a 在 S2 加粗了 Graft 的 `52.63`，而同组 `DeOrch (CA Tuned)` 实际更高（`52.76`）；列头 `Reg. (%)` 全文未定义（据数字推断应为单题效用回退比例，而非准确率下降）；S3 两行中 `/` 符号语义突变（第 4 行 `DeOrch` 表示 $\kappa=1/4$，第 5 行 `Graft` 却表示 `Sel-V / Hyb.`）。
  - Table 2 列头 `ΔU` 未注明其减数是 `Best DeOrch`（而非 `Base` 或在 4/5 行高于 `Best DeOrch` 的 `Last-GLM`）。
- **Countercheck / 反证复核:** not needed（已直接对照 PDF 第 7、8、12 页及源码表注核实）。
- **Judgment / 判断:** 影响表格自洽性与快速阅读可信度，易引起审稿人对选择性强调的警觉。
- **Criterion / 维度:** Clarity / 清晰度
- **Resolution / 解决或改判条件:** 统一各表加粗规则并在表注中明示；在表注中精确定义 `Reg. (%)` 与 Table 2 `ΔU`；将 Table 3 S3 的 `Sel-V` 与 `Hyb.` 拆分为两行以保持 `/` 语义统一。
- **Status / 状态:** unresolved

### C009: Figure 1 存在流程语义错误，Figure 3(b) 出现标签重叠，Algorithm 1 误编号为 Figure 2，且多张表格过度缩放
- **Type / 类型:** confirmed_flaw
- **Severity / 严重程度:** minor
- **Location / 位置:** `figures/fig1_overview.tex` (p.2), `sections/03_method.tex` lines 76–91 (p.4), `figures/fig2_pareto.tex` line 155 (p.7), Tables 2, 3, 4, 6–9 (p.7–8, 12–13).
- **Evidence / 证据:**
  - Figure 1（p.2）中，`KEEP (local only)` 虚线直接从 `Pre-Exec Gate` 连向 `Certified Policy`，视觉上跳过了 `Incumbent Local Pool`（实际必须运行本地池才能产出 $y_{\text{base}}$）；`BYPASS (skip a_K)` 也表现为跳过整个本地池（对 $K \ge 2$ 实际仍需运行前缀 $1\dots K-1$）；且底行将单题在线推理（`Escalate m* -> New Pool`）与跨题流式离线认证（`Paired d_i -> Safety Gate`）串成单一条线，易造成概念混淆。
  - Algorithm 1 被包装在 `\begin{figure}[t]` 中（p.4），导致正文出现别扭的 `"Algorithm 1, Figure 2"` 双重编号，并使后续图片编号相对文件名顺移 +1。
  - Figure 3(b)（p.7）中的 `Last-5.4` 标签直接压在橙色虚线与青/蓝色前沿曲线上。
  - 7 张表格（Tables 2, 3, 4, 6, 7, 8, 9）均采用 `\scriptsize` + `\resizebox{\columnwidth}{!}`，字号缩得过小且各表不一致（以 p.8 Table 3 与 p.13 Table 9 最明显）。
- **Countercheck / 反证复核:** not needed（已在编译 PDF 第 2、4、7、8、12、13 页逐页目视核验）。
- **Judgment / 判断:** 降低论文视觉专业度，且 Figure 1 的误导性箭头会阻碍初读审稿人理解三动作执行路径与认证阶段分离。
- **Criterion / 维度:** Clarity / 清晰度
- **Resolution / 解决或改判条件:** 重绘 Figure 1，将“单题推理路径（明确经过前缀/本地池）”与“流式影子认证阶段”分区绘制；改用标准 `algorithm` 环境排版 Algorithm 1；微调 Figure 3(b) 中 `Last-5.4` 标注坐标消除碰撞；优化表格列设计以减少 `\resizebox` 缩字。
- **Status / 状态:** unresolved

### C010: 参考文献作者拼写错误、符号重载及 `AutoMix-style` 命名边界需澄清
- **Type / 类型:** clarification
- **Severity / 严重程度:** minor
- **Location / 位置:** `references.bib` line 164 (p.9), Abstract/Intro vs. Method (p.1–5), Section 5.1 & 5.6 (p.5, 8), Section 6 Limitation (4) (p.8).
- **Evidence / 证据:**
  - `references.bib` 第 164 行将 `GraphRouter`（ICLR 2025）第二作者 **Yanzhen Shen** 误拼为 `Yexen Shen`；此外仅 3 篇 arXiv 文献带 `url` 字段，格式不统一。
  - 符号 $t$ 在 Proposition 1（p.4）表示连续梯度流时间，在 Theorem 1（p.4–5）表示池演化轮次；验证费在摘要/引言/图 1 写 `0.030`，在方法与表格写 `0.0302`。
  - Exp 4 中称为 `AutoMix-style Self-Verify` 的基线实际为 1-token 零样本 $\mathrm{P}(\text{Yes})$ 自检，未使用原版 AutoMix（Aggarwal et al., 2024）的 few-shot 多次采样自一致性与 POMDP 路由，建议更准确地标注为 `1-token Self-Verify (inspired by AutoMix)` 以免引发基线不公质疑。
  - Section 6 Limitation (4) 提及 `Devstral-24B` 提取 Tier 2 logprob 时触发了未量化影响的 Transformers tokenizer regex 警告，建议在附录简述排查情况。
- **Countercheck / 反证复核:** not needed（已直接对照 `references.bib`、PDF 全文及 ICLR 2025 公开书目核实）。
- **Judgment / 判断:** 细节严谨度与术语清晰度的小幅扣分项，均易在修订中快速修正。
- **Criterion / 维度:** Clarity / 清晰度, Reproducibility / 可复核性
- **Resolution / 解决或改判条件:** 更正 `Yanzhen Shen` 拼写并统一 BibTeX URL 格式；区分连续时间符号 $\tau_{\text{opt}}$ 与轮次 $t$；统一 $c_{\text{ver}}$ 有效数字；明确 `Self-Verify` 与原版 AutoMix 的差异。
- **Status / 状态:** unresolved

### 7.1 写作质量评分表与 LaTeX 格式审计（Full Mode 补充诊断）

> 说明：下表遵循 `writing-review-rubric.md` 评估表达与审稿人可读性风险（权重和 = 100），独立于第 12 节科学评分卡，不代表录用概率。

| Writing Aspect | Weight | Score (1-5) | Evidence basis | Concrete repair |
| --- | ---: | ---: | --- | --- |
| Storyline and motivation | 10 | 4 | Section 1 两条失败模式主线清晰；但动机审计存在 7B/9B 错配与未证实遗忘 `[C005]` | 删除未证实的遗忘断言，补齐 9B 完整对照 |
| Contribution display | 10 | 3 | Abstract/Intro 列表清晰，但强宣称与不显著 $p$ 值及 12/18 `Best Last-New` 劣势脱节 `[C002]` | 校准摘要措辞并增补 `Auto-Mode` 统一表现 |
| Paragraph logic | 10 | 4 | 段落节奏紧凑、过渡自然；仅 Section 5.6 跳过 `Fusion-1Peer` 在 $\lambda=0.01$ 的反转 `[C001]` | 补全机理剖析，避免只提有利工作点 |
| Claim-evidence alignment | 12 | 2 | Table 1/4 矛盾 `[C001]`、Prop. 2 反例 `[C004]`、Token 坍缩 `[C003]`、未测遗忘 `[C005]` | 逐项消解矛盾与反例并重写边界声明 |
| Method readability | 9 | 3 | 主流程易懂，但 $\Delta_{i,m}^{\text{oof}}$、`shift`、3 维 peer 特征、$V_{t,i-1}$、`LB` 均未定义 `[C007]` | 逐一补齐数学定义与维度明细 |
| Experiment narration | 9 | 3 | 坦诚报告 $p$ 值与重尾失败，但未解释 Table 1/4 冲突 `[C001]` 且 Table 3/7 加粗与符号混乱 `[C008]` | 修正表注、统一 `/` 与加粗口径、补全 Table 4 列 |
| Related-work positioning | 8 | 4 | 对 Conductor/Fugu/DeOrch/Cascade Routing/AutoMix 定位准确；小瑕疵见 `[C010]` | 更正 `Yanzhen Shen` 与 `AutoMix-style` 界定 |
| Terminology and notation consistency | 8 | 3 | 符号 $t$ 重载、`0.030` vs `0.0302`、Algorithm 1 编作 Figure 2 `[C009]`, `[C010]` | 统一符号与算法环境编号 |
| Prose discipline and voice | 10 | 4 | 学术语气克制、自我剖析诚实；部分段落括号信息过密 | 适度拆解高密度括号句，提升可读性 |
| LaTeX and format discipline | 6 | 2 | 非官方压距 `icml2027.sty` `[C007]`、Fig. 1 语义错误、Fig. 3(b) 重叠、过小 `\resizebox` `[C009]` | 换回官方样式、重绘 Fig. 1、修复重叠与缩放 |
| Reviewer-facing risk | 8 | 2 | 存在多个一眼可触发低分的硬伤（Table 1/4 矛盾、Prop. 2 反例、无 `Auto-Mode`、自制 `.sty`） | 优先闭环 `[C001]`–`[C004]` 与 `[C007]` |

- **Writing Composite (1-5):** **3.12 / 5.00**（已评估权重覆盖率 100/100）
- **Writing Risk Band:** **high**

**LaTeX And Format Audit 摘要：**
- **Format verdict:** Fail（需换回官方 ICML 2027 模板并修复图表瑕疵）
- **Blocking compliance issues:** `icml2027.sty` 为非官方自制压距模板（`\section` `-7pt`、`\textfloatsep 7pt`），换官方模板后存在超出 8 页风险；需核实 ICML 2027 AI Disclosure 要求 `[C007]`。
- **LaTeX/source issues:** Algorithm 1 使用 `figure` 环境致编号混乱 `[C009]`；7 张表格使用 `\scriptsize` + `\resizebox` 缩字过小 `[C009]`；全文无 `TODO`/`??`/未定义引用。
- **Figure/table/caption issues:** Figure 1 `KEEP`/`BYPASS` 与认证流向语义有误；Figure 3(b) `Last-5.4` 与曲线重叠 `[C009]`；Tables 2, 3, 7 存在误导加粗与未定义列 `[C008]`。
- **Citation/reference issues:** `GraphRouter` 作者 `Yexen Shen` 拼写错误；arXiv `url` 字段格式不统一 `[C010]`。
- **Notation/equation issues:** $\Delta_{i,m}^{\text{oof}}$、$V_{t,i-1}$、`LB`、`shift` 未定义 `[C007]`；$t$ 重载 `[C010]`。
- **Suggested checks or build command:** 替换为官方 `icml2027.sty` 后执行 `pdflatex -> bibtex -> pdflatex -> pdflatex`，检查日志 overfull hbox 并确认正文严格止于第 8 页。

---

## 8. 新颖性与相关工作 / Novelty And Positioning

| Work / source | What it already establishes | Overlap and remaining difference | Consequence / concern ID |
| --- | --- | --- | --- |
| **Conductor** (Nielsen et al., 2025) & **Sakana Fugu** (Tang et al., 2026) (`searched`, `supplied`) | 用 RL（GRPO）训练自然语言多智能体编排器，通过匿名工人 ID 协调异构模型池并超越单体模型。 | 重叠：Graft 直接以冻结的 Conductor 为底座。差异：原工作假设固定工人池，Graft 研究池演化时的免重训残差适配与认证。 | 问题设定延伸清晰，但仅测单一 Conductor 9B `[C006]`。 |
| **DeOrch** (Wu & Lu, 2026) (`searched`, `supplied`) | 解耦规划与工人指派，利用密度校正嵌入匹配与在线 Thompson Sampling 实现免重训接入新模型池。 | 重叠：同样冻结上游规划器并通过轻量匹配接入新池。差异：DeOrch 在执行前承诺且无非回退认证；Graft 保留原编排器冻结前缀、引入执行时 1-token 跨家族互验及 `BettingLowerCS`。 | 最直接竞品；但在 S1 平衡点 $p=0.086$ 统计不显著，且 Token nAUACC 仅领先 `0.0006` `[C002]`。 |
| **Cascade Routing** (Dekoninck et al., ICML 2025) (`searched`, `supplied`) | 数学统一单步路由（Bypass）与级联（Cascade），证明最优策略并指出质量估计器是核心瓶颈。 | 重叠：Proposition 2 与 `Hybrid` 策略实质是将 Cascade Routing 从单模型扩展到冻结编排器终步残差并显式加入 $c_{\text{ver}}^{\text{tot}}$。差异：增加跨家族 1-token 校验与多轮认证。 | 理论增量温和，且 Proposition 2 Claim (2) 存在反例 `[C004]`。 |
| **AutoMix** (Aggarwal et al., NeurIPS 2024) & **P(True)** (Kadavath et al., 2022) & **Self-Preference** (Panickssery et al., NeurIPS 2024) (`searched`, `supplied`) | AutoMix 结合 few-shot 自验证与 POMDP 路由；Kadavath 提出 1-token 二元判断概率；Panickssery 揭示 LLM 评估器的自偏好偏差。 | 重叠：1-token `P(Yes)` 信号与自偏好动机均直接承接既有工作。差异：Graft 复用既有异构本地池做**零新增模型跨家族 1-token 互验**并做折内分家族尺度校准。 | 实用的系统组合创新，但 Exp 4 跨家族相对自验证的下游优势受矛盾与混杂影响 `[C001]`, `[C010]`。 |
| **GraphRouter** (Feng et al., ICLR 2025) & **RouteLLM** (Ong et al., ICLR 2025) (`searched`, `supplied`) | 面向新 LLM 的归纳式图路由或偏好数据执行前路由。 | 重叠：均面向多模型动态选路。差异：均为单步执行前路由，不处理多步 RL 编排工作流与执行时互验认证。 | 定位合理，仅需更正 `GraphRouter` 作者拼写 `[C010]`。 |
| **Betting CS** (Waudby-Smith & Ramdas, JRSS-B 2024) & **Softmax PG Slow Escape** (Mei et al., ICML 2020) (`searched`, `supplied`) | 分别建立了有界随机变量的投注置信序列（Thm. 3, Eq. 26）与 softmax 策略梯度的 $\Omega(1/\pi_0)$ 慢逃逸速率。 | 重叠：Theorem 1 与 Proposition 1 是这两篇理论在池演化场景中的直接应用（加标准 $\delta/(t(t+1))$ 联合界）。 | 属于稳健的理论借用而非原创理论突破；需补足推演细节与修正反例 `[C004]`。 |

**新颖性综合评定：** 论文的核心新颖性属于**面向具体系统痛点的优雅组件整合（Systems-ML Synthesis）**——特别是“零新增模型复用异构本地池做折内校准的 1-token 跨家族执行时互验”结合“冻结多步前缀 + anytime-valid 非回退门控”。各底层算法/理论模块分别有清晰前作基础，因此其录用成败高度依赖**无懈可击的实证分化与严谨机理验证**，而这恰恰是当前 `[C001]`–`[C003]` 尚未完全站稳之处。

---

## 9. 方法正确性与主张支撑 / Soundness And Claim Support

### 9.1 核心主张—证据映射矩阵（Claim-Evidence Matrix）

| Claim / location | Inspected support | Judgment | Consequence / concern ID |
| --- | --- | --- | --- |
| **主张 1（Abstract, §1, §5.2）：** 继续 RL 面临严重选择锁定（6.97% 采纳）并导致工作流结构遗忘，且高成本不可用。 | 7B Conductor 50 步 GRPO 6.97% 采纳；9B Dr.GRPO 12 步撞 HTTP 429 中断；Proposition 1 表格推导。**无任何工作流遗忘实验；无离线 SFT/LoRA+认证对照。** | **Weak**（遗忘主张为 **Absent**） | 削弱“必须完全冻结编排器”的排他性动机 `[C005]`, `[C004]`。 |
| **主张 2（Abstract, §1, §3.2, §5.6）：** 零新增模型 1-token 跨家族互验几乎免费（$c_{\text{ver}}=0.030$），显著提升检测 AUROC 并驱动远超 `Tier1+2` 与自验证的下游路由增益（$p \le 0.0002$）。 | 检测 AUROC $0.7305 \to 0.7623$–$0.7688$（$p \le 0.022$）属实；但 Table 1 vs Table 4 存在 `Tier1+2` 矛盾（`0.6316` vs `0.6168`），`Fusion-1Peer` 在 $\lambda=0.01$ 倒挂，15 vs 18 维混杂，且 Table 8 显示实测 prefill Token Ratio 为 `0.27–0.45`。 | **Weak / Contradicted**（检测 AUROC 提升 **Strong**，但下游路由归因与近免费主张 **Weak**） | 核心技术支柱在关键消融处出现矛盾与成本口径漏洞 `[C001]`, `[C003]`。 |
| **主张 3（Abstract, §1, §5.3）：** Graft 在 $\lambda=0.002$ 同时在准确率与成本上击败全部单旗舰与 `Last-glm-5.4`（67.37% @ 8.49）。 | 点估计 67.37% @ 8.49 属实，且 $K \ge 2$ 上领先 `Single-glm-5.4` `+6.97 pp`；但整体效用 $\Delta U$ 对比 `Single-glm-5.4`（$p=0.209$）与 `Last-glm-5.4`（$p=0.264$）均不显著，$K=1$ 上输给 `Single-glm-5.4`，且 `Hybrid` 在此点输给 `Last-glm-5.4`。 | **Weak / Mixed** | 标题式宣称超出统计显著性边界 `[C002]`。 |
| **主张 4（Abstract, §1, §5.3, §5.4）：** Graft 在异构、等权与 Token 加权前沿全面击败全部 8 种 DeOrch 变体。 | 历史 5 种子单专家基准 5/5 显著获胜（Table 2）；S1 点估计 nAUACC 略高（Token 仅 `+0.0006`），无 CI；缺少 `Auto-Mode`；$\lambda=0.01$ 对比 DeOrch $p=0.086$ 不显著；`Shadow-then-Promote` nAUACC（`0.6330`）反低于 DeOrch（`0.6416`）；Token $\lambda \ge 0.015$ 全部坍缩至 `Base`；12/18 非零 $\lambda$ 格点不敌 `Best Last-New`。 | **Weak / Mixed**（历史单专家 **Strong**；前瞻多专家 **Weak**） | 跨计费前沿全面占优的主张证据不足，Token 计费存在严重退化 `[C002]`, `[C003]`。 |
| **主张 5（§4 Prop. 1–2, Thm. 1, App. A）：** 给出 RL 锁定、EVOI/沉没成本边界与跨轮 anytime-valid 非回退的严格理论保证。 | Thm. 1 主证明结构成立（需补 $V_{t,i-1}$ 定义）；Prop. 2 EVOI 恒等式正确但 Claim (2) 存在明确反例；Prop. 1 证明隐含多项未证常值/固定 logits 近似。 | **Mixed**（Thm. 1 **Adequate**；Prop. 2 Claim 2 **Contradicted**） | 数学严谨性存在硬伤，需修订定理陈述与证明 `[C004]`。 |
| **主张 6（Abstract, §1, §5.5）：** 保持 0.00% 陷阱误路由并彻底防止锁后静默退化崩盘与序列化多轮回退。 | S2/S3 均 0/760 陷阱路由（vs DeOrch 0.13–13.55%）；Exp 2b 拦截 $-4.61$ 至 $-16.05$ pp 退化为零回退；S4 R1/R2 准确放行/阻断，R3 保守保留。边界：仅防**锁后认证前**退化，不防**晋升后**漂移，且需较大标注认证流。 | **Strong**（在其明确适用边界内） | 论文最具说服力的实证部分，仅需补清晋升后漂移边界与 `LB` 定义 `[C004]`。 |

### 9.2 方法正确性专项审查要点

- **核心设计逻辑：** Freeze-and-Graft 的工程主线逻辑清晰：本地工作流执行后利用异构同伴做轻量化验证，结合紧凑 6 簇能力头决策升级，最后用单侧投注鞅认证晋升。
- **三大内在技术漏洞：**
  1. `Hybrid` 规则 Eq. (6) 仅按 1 维标量 $p_0(x_{\text{pre}})$ 找 $k=48$ 近邻估计级联期望收益 $V_{\text{casc}}(x_{\text{pre}})$，丢失了专家特长与任务域条件信息（且未定义 $\Delta_{i,m}^{\text{oof}}$）`[C007]`，这可能部分解释为何 `Hybrid` 在 $\lambda=0.002$ 明显弱于 `Cascade`（`0.6409` vs. `0.6567`）。
  2. Token 计费采用全局训练中位数估计重尾期望成本违背线性期望原则，直接酿成 Token $\lambda \ge 0.015$ 全面失效 `[C003]`。
  3. Proposition 2 Claim (2) 混淆了“最优执行前策略（`Keep` 或 `Bypass`）优于 `Cascade`”与“`Bypass` 严格支配 `Cascade`” `[C004]`。

---

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

### 10.1 实验设计与统计严谨性评估

- **实验卫生（亮点）：** 四域任务（TACO 沙盒代码、MuSiQue 多跳问答、DAPO 竞赛数学、LogiQA 逻辑推理）覆盖面合理，零重叠去重、SHA-256 锁定、离线 CPU 评测与 10,000 次配对 bootstrap / McNemar 检验体现出高标准实证规范。
- **统计与协议短板：**
  1. **主面板单切分 + 无统一锁模行：** S1–S4 仅基于单个 `seed=20261202`（$n_{\text{val}}=200$），未检验验证集锁定（$\theta$、$[w_L,w_H]$、`mode`）的跨切分方差，且缺少 Algorithm 1 规定的 `Auto-Mode` 单一评测行 `[C002]`, `[C006]`。
  2. **前沿指标无显著性区间：** `nAUACC` 作为核心跨前沿汇总指标，在 Table 1 与 Appendix C 中完全缺少置信区间或统计显著性检验；Token nAUACC 的 `0.0006` 差值极可能处于采样噪声以内 `[C002]`。
  3. **核心消融（Table 4）口径冲突与混杂：** 必须查明 `Tier1+2` 在 Table 1（`0.6316`）与 Table 4（`0.6168`）的不一致，消除 15 vs. 18 维能力头混杂，并补报全部检测器的 `Acc`、`Cost`、锁定 $\theta$ 与 `nAUACC` `[C001]`。
  4. **成本体系与阴影认证税：** 需要对真实 prefill token/算力成本（$c_{\text{ver}} \approx 0.27$–$0.45$）进行敏感性压力测试，并诚实量化“400 训练 + 200 验证 + 353–614 标注认证”的总标注需求与 `Shadow-then-Promote` 在有限生命周期 $N$ 下的真实收益 `[C003]`, `[C004]`。
  5. **关键对照缺失（与核心主张绑定）：** 动机审计需要 9B 同构设定下的完整 RL 对照（含退避重试/logit 暖启动）及同数据预算的离线 SFT/LoRA + `BettingLowerCS` 对照，才能真正支撑“冻结优于权重微调”的中心论断 `[C005]`。

### 10.2 证明与可复核性核查

- **证明质量：** Appendix A.3（Theorem 1）核心概率论证扎实；Appendix A.2（Proposition 2）前半段代数推导干净但结论 Claim (2) 漏条件导致反例；Appendix A.1（Proposition 1）对 $q$、$\bar A(D)$ 及竞争 logits 的处理过于粗糙 `[C004]`。
- **可复核性缺口：** 尽管附录给出了 1-token prompt、34 维 `z_tier` 特征名与 SHA-256 指纹，但缺少 $\Delta_{i,m}^{\text{oof}}$、$V_{t,i-1}$、`LB`、$S_t$、`shift`、3 维 peer 特征、缺失 `Yes/No` 处理规则、所有逻辑回归正则系数与基线（`DeOrch-Multi`, `Domain-Bandit`, `Static Pre-Exec`）精确超参，且审稿阶段未附匿名代码包，目前**难以仅凭论文独立复现** `[C007]`。

---

## 11. 多视角评审与综合意见 / Reviewer Perspectives And Synthesis

> 注：以下为单评审主体基于不同科学审视透镜（Lens）构建的模拟多视角剖析，并非独立多人审稿或经验共识；所有批评均锚定上述规范化问题编号。

### 11.1 分视角细评（Simulated Multi-Lens Critiques）

- **Reviewer:** Lens 1 — 理论与数学严谨性审稿人（Method / Soundness）
  - **Lens:** 理论推导、决策方程建模与统计认证正确性
  - **Score / score tendency:** 4/10 (Weak Reject)
  - **Confidence:** 4/5
  - **Main positive signal:** Theorem 1 借助 Waudby-Smith & Ramdas 正鞅与 $\delta/(t(t+1))$ 联合界构造的跨轮 FWER 非回退保证优雅且模型无关；Proposition 2 的 EVOI 沉没成本分解直觉清晰。
  - **Main negative signal:** Proposition 2 Claim (2) 存在反例；Proposition 1 忽略 $E_{\text{var}}$ 相关性、竞争 logits 与 $\bar A(D;\pi)$ 依赖；Token 计费误用中位数估计期望成本违背贝叶斯最优性；Eq. (6) $\Delta_{i,m}^{\text{oof}}$ 与 Eq. (12) $V_{t,i-1}$/`LB` 欠定义（`[C003]`, `[C004]`, `[C007]`）。
  - **Evidence basis:** Section 3.3–3.4, Section 4, Appendix A.1–A.3.
  - **Score-change condition:** 修正 Proposition 1–2 的陈述与证明，补全 Eq. (6)/(12) 与 `LB` 定义，并以均值/条件期望替换 Token 中位数成本估计。

- **Reviewer:** Lens 2 — 实证评测与统计严谨性审稿人（Evidence / Evaluation）
  - **Lens:** 内部数值一致性、统计显著性、基线公平性与消融归因
  - **Score / score tendency:** 4/10 (Weak Reject)
  - **Confidence:** 5/5
  - **Main positive signal:** NFKC 零重叠前瞻面板、SHA-256 锁定、5 种子历史基准全胜 DeOrch、静态陷阱 0/760 拦截与锁后退化测试设计极具诚意与说服力。
  - **Main negative signal:** Table 1 与 Table 4 出现未解释的 `Tier1+2` 矛盾，Exp 4 存在 15 vs. 18 维混杂且 `Fusion-1Peer` 在 $\lambda=0.01$ 倒挂；未报告统一 `Auto-Mode`；S1 对旗舰与 DeOrch 效用差统计不显著（$p=0.086$–$0.264$），12/18 非零 $\lambda$ 格点不敌极简 `Best Last-New`；动机审计缺离线 SFT/LoRA+认证基线与工作流遗忘证据（`[C001]`, `[C002]`, `[C005]`, `[C006]`）。
  - **Evidence basis:** Section 5.1–5.6, Tables 1–4, Appendix B–E (Tables 5–9).
  - **Score-change condition:** 彻底排查并统一 Table 1/4 口径，提供对称特征与完整前沿的 Exp 4 消融，报告验证锁定 `Auto-Mode` 与 nAUACC 置信区间，并在同数据预算下补充离线 SFT/LoRA + `BettingLowerCS` 对照。

- **Reviewer:** Lens 3 — 机器学习系统与部署现实性审稿人（Domain / Systems & Reproducibility）
  - **Lens:** 推理成本核算、系统开销、泛化范围与投稿合规性
  - **Score / score tendency:** 4/10 (Weak Reject)
  - **Confidence:** 4/5
  - **Main positive signal:** 零新增本地模型即可复用异构池做 1-token 互验非常契合实际多模型集群部署；安全门控对静默退化的工程价值明确。
  - **Main negative signal:** 实测 prefill Token Ratio（`0.27`–`0.45`，Table 8）是所设 $c_{\text{ver}}=0.0302$ 的 $10\times$–$15\times$，在批处理吞吐或输入计费下显著侵蚀 2-peer 收益；Token 计费 $\lambda \ge 0.015$ 全部坍缩至 `Base`；`Shadow-then-Promote` 在主工作点 $\lambda=0.01$ 影子税极重（$U_{\text{tot}}=0.5314$）且不防晋升后漂移；仅测单一 Conductor 9B 终步；使用自制压距 `icml2027.sty`（`[C003]`, `[C004]`, `[C006]`, `[C007]`）。
  - **Evidence basis:** Section 3.2, Section 5.1, Section 6, Appendix D Table 8, `icml2027.sty`.
  - **Score-change condition:** 修复 Token 成本预测并在 $c_{\text{ver}} \in [0.25, 0.45]$ 证明 `Selective-Verify` 仍具正向收益，换回官方 `icml2027.sty` 并公开可复现代码与完整超参数。

### 11.2 三视角综合表（Three-View Synthesis）

| View | Decisive basis / concern IDs | Stance | What would change it |
| --- | --- | --- | --- |
| **Best-supported assessment** | 选题真实、防泄漏纪律强、陷阱/静默退化防护有效、检测 AUROC 提升显著；但被 Table 1/4 矛盾 `[C001]`、缺 `Auto-Mode` 与不显著主增益 `[C002]`、Token 坍缩与 prefill 成本低估 `[C003]`、Prop. 2 反例 `[C004]`、动机基线缺口 `[C005]` 及非官方 `.sty` `[C007]` 压至录用线以下。 | **Weak Reject (4/10)** | 彻底解决 `[C001]`、`[C003]`、`[C004]`、`[C007]`，补充 `[C002]` 统一 `Auto-Mode` 与 `[C005]` 离线适配对照，并校准全部主张。 |
| **Strongest favorable reading** | 若将论文定位为“防泄漏安全适配系统 + 跨家族 1-token 校验机制”，其在 5 种子历史基准上 5/5 击败 DeOrch、在 $K \ge 2$ 多步任务上较旗舰提升 `+6.97 pp`、对静态陷阱 0% 误路由且拦截 $-16$ pp 静默退化，是一篇诚实且实用的系统机器学习论文。 | **Borderline Positive (6/10)**（依赖的前提：Table 1/4 矛盾仅为轻微排版笔误而非脚本缺陷，且中位数改为均值即可恢复 Token 计费性能） | 需先证实上述假设在实测中成立，并补全统一 `Auto-Mode` 与理论修正。 |
| **Strongest critical reading** | 论文各模块均为既有方法的工程组合，核心消融存在内部数字矛盾与 `Fusion-1Peer` 倒挂 `[C001]`，S1 主收益对单旗舰和 DeOrch 均不显著，12/18 非零 $\lambda$ 格点不敌极简 `Best Last-New` `[C002]`，最现实的 Token 计费半数崩盘 `[C003]`，且缺少同数据预算的离线 LoRA+认证对比 `[C005]`。 | **Reject (3/10)** | 证明在真实均值 token 计费与更高 $c_{\text{ver}}$ 下，单一锁模 `Graft` 仍相对 `Best Last-New`、`DeOrch` 及离线 LoRA+认证具备统计显著的 Pareto 优势。 |

### 11.3 Panel Synthesis

- **Agreement:** 三个视角高度一致认为：问题设定有真实价值、防泄漏与安全门控设计扎实，但 `[C001]`（Table 1/4 矛盾与 Exp 4 混杂）、`[C002]`（无 `Auto-Mode` 与弱显著性/12/18 输给 `Best Last-New`）、`[C003]`（Token 中位数错误与 Prefill 成本低估）、`[C004]`（Prop. 2 反例与高影子税）及 `[C007]`（非官方 `.sty` 与公式欠定义）共同使稿件目前未达 ICML 2027 录用标准。
- **Disagreement:** 温和分歧在于若作者仅修复内部矛盾、理论反例与 Token 中位数错误，而 S1 上单点 $p$ 值仍处于边缘（$0.05$–$0.15$）时，其系统合成贡献是否足以跨过 ICML 录用线（取决于修订后 `Auto-Mode` 与跨切分显著性表现）。
- **Decisive accept axis:** 在统一验证锁模（`Auto-Mode`）与修正后的 Token 均值成本估计下，通过一致无矛盾的消融与跨切分统计检验，证明“冻结前缀 + 1-token 跨家族互验 + 认证门控”相对 `Best Last-New`、`DeOrch`、纯遥测/自验证以及离线 LoRA+认证具备稳定、可复核的净效用与安全优势。
- **Decisive reject axis:** 存在已证实的内部数值矛盾 `[C001]`、定理反例 `[C004]`、现实 Token 计费坍缩 `[C003]`，且未能证明相对极简 `Best Last-New` 与离线适配的显著优势 `[C002]`, `[C005]`。
- **Unresolved evidence:** Table 1 与 Table 4 中 `Tier1+2` 差异的底层来源、匿名代码及超参数细节、S1 跨切分方差、均值 token 预测修复后的盲测表现、以及同预算离线 LoRA+认证基线性能。
- **Final calibrated stance:** **Weak Reject（4/10），Scholarly Confidence 4/5。**

---

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
| :--- | :---: | :---: | :--- | :--- |
| Novelty / 新颖性 | 3 | 4 | Section 2–4, Appendix A（综合 Conductor、DeOrch、Cascade Routing、Kadavath P(True)、Waudby-Smith & Ramdas） | **扣分：** 各理论与路由模块紧贴前作，属于组件级系统合成，且相对 `Best Last-New`/`DeOrch` 的分化偏窄 `[C002]`。**改判条件：** 干净证实跨家族 1-token 互验在对称消融下的独特机理优势并拓展多编排器适用性 `[C001]`, `[C006]`。 |
| Soundness / 正确性 | 3 | 4 | Section 3.2–3.4, Section 4, Table 1 vs. Table 4, Appendix A & D | **扣分：** Table 1/4 `Tier1+2` 数值矛盾与 Exp 4 特征混杂 `[C001]`；Prop. 2 Claim (2) 反例与 Prop. 1 推导疏漏 `[C004]`；Token 计费中位数建模错误与 Prefill 成本低估 `[C003]`。**改判条件：** 全部修正矛盾、反例与中位数成本模型并补全理论前置条件。 |
| Evidence / 证据 | 2 | 5 | Section 5.1–5.6, Tables 1–4, Appendix B–E (Tables 5–9) | **扣分：** 中心主张多处支撑不足或冲突——Exp 4 矛盾与 `Fusion-1Peer` 倒挂 `[C001]`；缺 `Auto-Mode`、S1 对强基线 $p=0.086$–$0.264$、12/18 非零 $\lambda$ 格点输给 `Best Last-New` `[C002]`；Token $\lambda \ge 0.015$ 坍缩 `[C003]`；工作流遗忘零证据且缺离线 SFT/LoRA+认证基线 `[C005]`；单编排器单切分 `[C006]`。**改判条件：** 消除 `[C001]`、补报 `Auto-Mode` 与 nAUACC 显著性、修复 Token 计费并补齐 `[C005]` 关键对照。 |
| Significance / 意义 | 3 | 4 | Section 1, Section 5.3–5.5, Section 6, Table 1 & Table 8 | **扣分：** 问题本身价值高且安全门控实用，但现实意义受限于单编排器终步范围 `[C006]`、Token 计费高 $\lambda$ 失效与 Prefill 算力开销 `[C003]`、以及 $\lambda=0.01$ 下高昂的影子认证税（$U_{\text{tot}}=0.5314$）`[C004]`。**改判条件：** 在真实 Token 计费与更高 $c_{\text{ver}}$ 下展示稳定净收益，并证明认证税在典型部署尺度上的可行性。 |
| Clarity / 清晰度 | 3 | 5 | Full PDF (p.1–13), Figures 1–5, Tables 1–9 | **扣分：** 关键符号/列未定义（$\Delta_{i,m}^{\text{oof}}$, `shift`, $V_{t,i-1}$, `LB`, `Reg. (%)`）`[C007]`, `[C008]`；Figure 1 流向错误、Figure 3(b) 重叠、Algorithm 1 编作 Figure 2 `[C009]`；Tables 3 & 7 加粗误导 `[C008]`；摘要主张过强 `[C002]`, `[C005]`。**改判条件：** 补齐符号定义、重绘 Figure 1 并修正图表加粗与摘要表述。 |
| Reproducibility / 可复核性 | 3 | 4 | Section 3.2–3.4, Appendix C–F, `icml2027.sty`, Impact Statement | **扣分：** 虽具备出色的 SHA-256 数据审计与 prompt 清单，但缺失 $V_{t,i-1}$、`LB`、$S_t$、正则/带宽超参数、缺失 token 填充策略与基线配置，且审稿期无匿名代码；另存在非官方 `.sty` 合规风险 `[C007]`。**改判条件：** 补齐所有缺失公式与超参数、提供匿名复现代码并换回官方 `icml2027.sty`。 |
| Ethics / Limitations / 伦理与局限 | 4 | 4 | Section 6 (p.8), Impact Statement (p.8–9), Appendix F (p.13) | **扣分：** 局限性披露诚实充分，仅在晋升后（post-promotion）漂移盲区 `[C004]` 及 ICML 2027 AI 使用披露规范确认 `[C007]` 方面有轻微欠缺。**改判条件：** 增补晋升后监控边界讨论并按 CFP 补充合规披露。 |

**Overall:** 4/10 | **Scholarly Confidence:** 4/5

**Recommendation:** weak-reject
**Verdict:** 论文针对 RL 多模型编排器池演化提出了简洁的冻结互验与统计认证方案，防泄漏与安全门控执行严谨，但因 Table 1 与 Table 4 存在内部数值矛盾 `[C001]`、缺少统一 `Auto-Mode` 且主盲测对强基线统计不显著 `[C002]`、Token 计费中位数错误导致坍缩 `[C003]`、Proposition 2 Claim (2) 存在反例 `[C004]` 以及动机基线与模板合规缺口 `[C005]`, `[C007]`，当前未达 ICML 2027 录用门槛；若能彻底修复上述矛盾、理论与 Token 建模缺陷并补齐统一锁模及离线 LoRA+认证对照，有望推进至 Borderline Positive / Weak Accept 区间。

### Score-Change Conditions

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| **Raise score** | 解决 Table 1/4 `Tier1+2` 矛盾并给出对称特征 + 完整前沿的 Exp 4 消融 `[C001]`；按 Algorithm 1 报告单一 `Auto-Mode` 与 `nAUACC` CI `[C002]`；以均值/预测器修复 Token 计费并测试 $c_{\text{ver}} \in [0.25, 0.45]$ `[C003]`；修正 Prop. 1–2 证明并补全 $V_{t,i-1}$/`LB` `[C004]`；补齐 9B 离线 SFT/LoRA + `BettingLowerCS` 对照 `[C005]`；换用官方 `icml2027.sty` 并公开匿名代码 `[C007]`。 | Soundness, Evidence, Clarity, Reproducibility | 有望上移至 6–7/10（Borderline Positive / Weak Accept，视新实验的统计显著性而定；不作必然承诺） |
| **Lower score** | 若排查 Table 1/4 矛盾后证实跨家族 1-token 互验在对称 18 维特征或成本匹配前沿下相对 `Fusion-SelfVerify`/`Tier1+2` 无显著下游增益，或统一 `Auto-Mode` 进一步扩大对 `Best Last-New` 的劣势，或换回官方 `icml2027.sty` 后严重超页且无法删减。 | Soundness, Evidence, Significance | 可能下移至 3/10（Clear Reject） |
| **No quick change** | 将方法扩展到多步中间步骤（非仅终步 $K$）并在第二个异构编排器架构上完成完整验证 `[C006]`。 | Significance, Evidence | 需较大规模新增实验，较难在短期 rebuttal 窗口内完成 |

---

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. **Q1（核心澄清 + 必须核查，关联 `[C001]`）：** 为何同一 760 题盲测集上，`Tier1+2-Cascade (no peer verify)` 在 Table 1 为 `65.13% @ 9.87 (U=0.6316)`（$\lambda=0.002$）与 `0.5599`（$\lambda=0.01$），而在 Table 4 为 `63.03% (U=0.6168)` 与 `0.5613`？同时，为何 `Fusion-SelfVerify` 在 TS-ECE（`0.056`）和 TPR@20（`56.7%`）均优于 `Fusion-2Peer`（`0.058`, `54.5%`）的情况下，在 $\lambda=0.002$ 骤降 3.69 pp，而最高 AUROC 的 `Fusion-1Peer`（`0.7688`）在 $\lambda=0.01$ 反跌破 `Tier1+2` 与 `Fusion-SelfVerify`？请报告 Table 4 所有变体的 `Acc`、`Cost`、锁定 $\theta$、全前沿 `nAUACC`，以及在对称 $\phi_{\text{cap}}$ 维度下的消融结果。
   - *影响判定条件：* 若证明矛盾仅为可修复的口径说明/笔误，且在对称特征与完整前沿（`nAUACC`）下跨家族互验相对自验证保持一致优势，将显著提升 Soundness 与 Evidence。
2. **Q2（新增支持性结果，关联 `[C002]`）：** Algorithm 1 Step 2 明确在 $\mathcal{D}_{\text{val}}$ 上联合锁定 `(mode, \theta, [w_L, w_H])`。请报告严格按 Algorithm 1 运行的**单一验证锁定 `Graft (Auto-Mode)`** 在 Table 1（所有指标）与 Table 5（全部 21 格）的表现，并给出 Table 1 中各方法 `nAUACC` 的 10,000 次配对 bootstrap 95% CI 与 $p$ 值。
   - *影响判定条件：* 若单一 `Auto-Mode` 稳定保持前沿第一且不因验证集选模而大幅退化，可解除多变体事后择优质疑。
3. **Q3（实质方法修复，关联 `[C003]`）：** 为何在优化线性期望效用 $\mathbb{E}[R - \lambda C]$ 时采用全局训练**中位数**而非（条件/全局）**均值**估计 Token 成本？若改为基于 $\mathcal{D}_{\text{train}}$ 拟合的均值或 prompt 条件长度预测器，Token 计费 $\lambda \in \{0.010, 0.015, 0.020, 0.030\}$ 的性能如何变化？此外，若按 Table 8 的实际 Prefill `Token Ratio`（$c_{\text{ver}} \in [0.27, 0.45]$）计费，Graft（尤其是 `Selective-Verify` 与 `Cascade`）是否仍优于 `Tier1+2` 与 `DeOrch`？
   - *影响判定条件：* 能否在最贴近现实的 Token + Prefill 计费体系下恢复正向优势，是判断方法实际价值的关键分水岭。
4. **Q4（理论修订与公式补全，关联 `[C004]`, `[C007]`）：** 请回应 Proposition 2 Claim (2) 在 $V_{\text{pre}}^\star(x) = 0$ 且 $\mathrm{EVOI} < \lambda c_{\text{ver}}^{\text{tot}}$ 时的反例（此时 `Keep` 支配 `Cascade` 而 `Cascade` 优于 `Bypass`），并说明如何收紧 Proposition 1 证明中的 $E_{\text{var}}$ 相关性与常值假设；同时请给出 Eq. (6) $\Delta_{i,m}^{\text{oof}}$、Eq. (12) $V_{t,i-1}$、Table 3 `LB` 及各场景 $S_t$ 的精确公式。
   - *影响判定条件：* 给出严谨无漏洞的定理陈述与定义可直接修复理论正确性扣分。
5. **Q5（新增关键对照，关联 `[C005]`）：** 摘要声称继续 RL 导致“工作流结构遗忘”，请提供具体量化证据（若无则应删除该主张）。此外，既然 Graft 已在 600 道题上采集了全部商业端点的配对反事实标签，若直接在同样 600 条离线轨迹上对 Conductor 9B 做**离线 SFT / LoRA** 并套用相同的 `BettingLowerCS` 门控，其准确率、成本与安全性相对 Graft 如何？
   - *影响判定条件：* 对比同数据预算的离线 LoRA + 认证门控，将直接决定“必须冻结编排器”这一核心立论的强弱。
6. **Q6（合规与复核，关联 `[C007]`）：** 当前稿件使用的 `icml2027.sty` 为自定义压距样式文件，更换为官方 ICML 2027 模板后正文是否仍能严格控制在 8 页以内？能否提供匿名代码/锁文件与完整超参数表？
   - *影响判定条件：* 关系到格式合规与独立复核性底线。

---

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| `[C001]` | **P0 / Major (Decisive)** | 查清并统一 Table 1 与 Table 4 的 `Tier1+2` 口径矛盾；在 Table 4 补全 `Acc`、`Cost`、锁定 $\theta$、升级率与 `nAUACC`；在对称 $\phi_{\text{cap}}$ 维度下重做跨家族 vs. 自验证消融并解释 `Fusion-1Peer` 在 $\lambda=0.01$ 的反转。 | 直接决定“1-token 跨家族互验驱动下游路由增益”这一核心技术卖点能否成立。 | unresolved (v1) |
| `[C007]` | **P0 / Major (Compliance & Repro)** | 立即换用官方 ICML 2027 样式文件（取消手动压距）并核验正文严格 $\le 8$ 页及 AI 声明；补全 $\Delta_{i,m}^{\text{oof}}$、`shift`、3 维 peer 统计量、$V_{t,i-1}$、`LB`、$S_t$、缺失 token 填充与全部超参数，并附匿名复现代码。 | 消除 Desk Reject 风险，满足 ICML 可复核性基本门槛。 | unresolved (v1) |
| `[C004]` | **P0 / Major (Soundness)** | 修正 Proposition 2 Claim (2)（补充 $V_{\text{pre}}^\star(x) > 0$ 或改述为最优执行前路由支配 `Cascade`）；严格化 Proposition 1 推导条件；明确说明 Theorem 1 不覆盖晋升后漂移并客观评估 $\lambda=0.01$ 影子税。 | 消除可被一眼证伪的数学反例与理论边界漏洞。 | unresolved (v1) |
| `[C002]` | **P1 / Major (Decisive)** | 严格按 Algorithm 1 报告统一验证锁定 `Graft (Auto-Mode)` 在 Table 1 与 Table 5 的结果；补充 `nAUACC` 的 bootstrap 95% CI 与 $p$ 值；按实际显著性与 12/18 `Best Last-New` 表现校准 Abstract/Intro/Conclusion 措辞。 | 消除多变体事后择优嫌疑，使主主张与统计证据严格对齐。 | unresolved (v1) |
| `[C003]` | **P1 / Major (Decisive)** | 将 Token 计费成本估计器从训练中位数改为（条件/全局）均值预测器并独立验证 $\lambda \ge 0.015$ 不再坍缩；将 $c_{\text{ver}}$ 敏感性分析拓展至真实 Prefill Token Ratio（`0.25`–`0.45`）。 | 修复最贴近现实的商业计费制度下的严重失效与成本低估。 | unresolved (v1) |
| `[C005]` | **P1 / Major (Evidence)** | 删除摘要中未实证的“工作流结构遗忘”断言（或补充定量测量）；在 9B 主设定上补充离线 SFT/LoRA + `BettingLowerCS` 对照与带重试/logit 暖启动的继续 RL 对照。 | 补强“必须冻结编排器而非微调权重”的核心动机证据。 | unresolved (v1) |
| `[C006]` | **P2 / Major (Scope)** | 补充 S1–S3 的多切分锁定方差分析（验证 $n_{\text{val}}=200$ 稳定性），并在正文明确限定方法适用范围为“异构本地池下的终步残差适配”（如有条件扩展至第二套编排器）。 | 缓解单切分偶然性风险并诚实划定泛化边界。 | unresolved (v1) |
| `[C008]` | **P2 / Minor (Refinement)** | 修正 Tables 3 & 7 的误导性加粗，统一 Table 3 S3 的 `/` 语义（拆分行），在表注中定义 `Reg. (%)` 与 Table 2 的 `ΔU`。 | 消除表格阅读歧义，提升专业可信度。 | unresolved (v1) |
| `[C009]` | **P2 / Minor (Refinement)** | 重绘 Figure 1（修正 `KEEP`/`BYPASS` 路径并分离单题推理与流式认证）；用 `algorithm` 环境重排 Algorithm 1；修复 Figure 3(b) `Last-5.4` 标签重叠并减少 `\resizebox` 缩字。 | 消除视觉错误与图表理解障碍。 | unresolved (v1) |
| `[C010]` | **P3 / Minor (Refinement)** | 修正 `references.bib` 中 `Yanzhen Shen` 拼写与 URL 统一格式；消除 $t$ 符号重载与 `0.030`/`0.0302` 不一致；将 `AutoMix-style` 改标为更准确的 1-token 自检描述。 | 提升文献引用与符号表达的细节严谨度。 | unresolved (v1) |
