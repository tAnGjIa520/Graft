# ICML 2027 独立双盲学术评审报告：《Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression》

## 1. 评审信息与范围 / Review Information

- **Template:** `ccfa-review-1`
- **Mode:** `full`（科学评审 + 写作与 LaTeX/格式核查）
- **Detail:** `detailed`（14 节标准完整版）
- **Rubric:** `generic-7`（结合 ICML 1–10 总体分锚点与 ICML 2027 审稿导向进行校准）
- **Venue / Year / Track:** ICML 2027 Main Conference（盲审投稿，当前使用最新官方 `icml2026.sty` 模板）
- **Paper Title:** *Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression*
- **Contribution Type:** Empirical Method + Systems/Algorithmic Framework with Supporting Theory（系统/算法框架、实证评估与配套理论分析）
- **Field:** LLM Orchestration / Multi-Agent Routing & Cascading / Safe Policy Adaptation & Anytime-Valid Inference
- **Source Version:** 匿名投稿稿件 `papers/icml2027/main.pdf`（共 22 页：正文 8 页 + Impact Statement 与参考文献 2 页 + 附录 A–F 共 12 页）及完整 LaTeX 源码（`main.tex`, `icml2026.sty`, `references.bib`, `sections/01_intro.tex`–`06_discussion.tex`, `sections/appendix.tex`, `figures/fig1_overview.tex`–`fig4_safety_and_s4.tex`）
- **Materials Inspected:** 全文 22 页 PDF 逐页渲染图像与 OCR、全部 `.tex`/`.bib`/`.sty` 源码、全部 4 个理论命题/定理/推论的逐行证明（Appendix A）、全部 15 张表（Tables 1–15）与 4 幅图（Figures 1–4）的跨表数值核对；并通过公开安全关键词检索核查了最相近先驱文献（`Conductor`, `Sakana Fugu`, `DeOrch`, `Cascade Routing`, `Waudby-Smith & Ramdas`）及 ICML 页数/Impact Statement 规定。
- **Materials Missing / Coverage Limit:** 代码库、运行脚本与原始评估日志未随匿名补充材料提供（文中 Impact Statement 承诺录用后公开）；商业闭源接口（`glm-5.3-flash`, `glm-5.4`, `deepseek-v4-pro`）的供应商权重修订号（vendor weight revision IDs）网关未暴露（Appendix F Table 14）。上述缺失不影响对文稿内部逻辑、数学证明、实验协议及声称支撑度的完整独立评审，但限制了外部独立复现商业 API 原始轨迹的能力。
- **Privacy & Isolation Boundary:** 严格执行双盲隔离边界，仅读取 `papers/icml2027/` 下的匿名投稿文件；相关工作检索仅使用公开学术关键词，未泄露任何私有稿件内容。

---

## 2. 总体结论与关键理由 / Expected Review Outcome

- **Calibrated Stance:** **Borderline Negative（5/10，接近 6/10 录用边界，但当前版本倾向拒稿）**
- **Scholarly Confidence:** **4/5**（已逐行核验全部理论证明、跨表数值一致性与核心对照文献；仅缺少代码与原始轨迹附件，不足以改变当前主体判断）

**正向贡献价值（为何非 4 分弱拒）：**
1. **问题真实且实验纪律在同类工作中属上乘：** 论文切中了 RL 训练的多模型编排器（如 `Conductor`）在模型池动态演化时面临的真实部署痛点（策略锁死与静默退化），并采用了极具诚意的反泄漏评估协议（0 重叠 1,360 题前瞻集、SHA-256 事前锁定、`unshare --net` 离线评审、5 组独立重划分、200 次流排列认证与 5,000 次原假设 FWER 压测），且坦诚披露了不利区间与后锁定改进边界。
2. **零新模型 1-token 跨家族同伴校验与随时有效认证具备清晰机制价值：** 复用本地已有非作者模型进行 1-token prefill $\mathrm{P}(\text{Yes})$ 校验无需新增模型或训练校验器，注入了与作者遥测正交的错误信号（偏相关 $r=0.224, p<5\times 10^{-10}$），可即插即用提升 `Cascade Routing`；多轮 `BettingLowerCS` 与分歧条件非对称 ONS 认证（Theorem 1 & Corollary 1）数学推导严谨无误，在 200/200 排列上彻底阻断静默退化陷阱（5k 次 FWER $\le 2.54\%$）。

**决定当前停留在 5/10（未能进入 6–7 分录用区）的四大核心阻塞项：**
1. **主基准上的路由优势统计显著性弱、全网格与重划分表现不够稳健 `[C001]`：** 在 S1 主基准（Table 1 & §5.3）上，`Graft (Auto-Mode)` 在 Hetero nAUACC 上对 `DeOrch`（$p=.371$）、`CR (Tier1+2)`（$p=.079$）、`Pre-Exec PCA-32 L2`（$p=.177$）及 `CR+2Peer 18d`（$p=.221$）**均未达到统计显著**；在 Balanced Primary（$\lambda=.01$）上反落后于无同伴校验的 `CR (Tier1+2)`（$.5748$ vs $.5849$）与简单预执行基线 `Pre-Exec PCA-32`（$.5787$）；在全 21 格扫描（Table 5）中，在 13/18 个非零 $\lambda$ 格中败给极其简单的固定臂基线 `Best Last-New` 并在高 $\lambda$ Token 定价下全线退回 `Base`；在 5 组重划分（Table 7）上，Hetero 领先幅度仅 $0.0012$–$0.0024$（$\approx 0.1$–$0.25\,\sigma$），Equal 落后于 `CR+2P 18d`，Token 在非 `Base` 路由器中垫底（post-lock `Graft v2` 仍低于 `Pre-Exec PCA-32`）。此外，在多步工作流（$K\ge 2$，Table 9）上，$\lambda=.002$ 相对 `Single-glm-5.4` 的 $+6.97$~pp 增益中 95%（$+6.62$~pp）来自冻结前缀本身，路由仅贡献 $+0.35$~pp（$1/287$ 题），而 $\lambda=.01$ 下 `Graft` 甚至落后于 `Last-glm-5.4` 与 `CR (Tier1+2)`。
2. **Exp 4 对跨家族同伴校验的统计与校准主张存在过强表述及明确数值矛盾 `[C002]`：** §5.6 声称同伴校验将 ECE“减半至 `.058–.060`”（halving ECE to `.058–.060`），但全文唯一报告 ECE 的 Table 4 显示 `Tier1+2` 的 `TS-ECE` 为 `.067`（仅下降 10%–13%，远非减半），且 `Fusion-SelfVerify` 拥有全场最低的 `.056`；在检测器 AUROC 上，跨家族融合相对 `Fusion-SelfVerify` 并不显著（$p\ge .286$）；摘要强调的固定边界路由显著性（$p\le .037$）仅在未做多重检验校正的 $\lambda=.002, \theta\in\{.06,.10\}$ 子切片成立，在主平衡点 $\lambda=.01$ 上无一 $\theta$ 达到 $p<.05$。
3. **相对 `Cascade Routing`（Dekoninck et al., 2025）的算法增量偏薄且基线实现不完全对等 `[C003]`：** `Graft (Hybrid)` 在实现与结果上与估计器对齐的 `CR+2Peer 18d` **完全恒等**，而 `Auto-Mode` 相对 `CR+2Peer 18d` 无统计显著优势（$p=.221/.826/.306$），且论文将 `Cascade Routing` 实现为单次终端升级的 `Graft (Hybrid)`（未包含 Dekoninck et al. 原文的商业模型间多级级联）；对 `DeOrch` 仅移植了终端匹配器而未评估其原生解耦规划器；同时缺少热启动 RL（logit-bias）与离线 SFT/LoRA 的实证对照。
4. **实验覆盖面单一、对计算受限校验代价敏感且在线认证成本高昂 `[C004]`：** 全部核心与安全实验均基于单一冻结编排器（`Conductor 9B`）与单一三家族本地池（且 61.7% 任务为单步 $K=1$），未验证同质模型池或其他编排器；当校验代价从低批 RTT 比值（$c_{\text{ver}}=.0302$）升至计算受限/token 比值（$c_{\text{ver}}=.3813$–$.4492$，Table 10–11 & 7）时，2-Peer 优势基本消失（`Graft v1` 在 5 重划分 Hetero 落后于 `DeOrch`，$\lambda=.01$ 全面落后于 `Pre-Exec PCA-32`）；在线 `Shadow-then-Promote` 在 760 题尺度上损失 $-4.3$~pp 总效用（$.5314$ vs $.5748$），顺序演进 S4 的第 3 轮未能通过认证（`HOLD`），即便经 `DC-ONS` 优化后认证 $+.02$ 增益在 $\delta_3$ 下仍需 2,066–5,326 条带精确真值奖励的在线影子任务。

---

## 3. 预审与投稿适配 / Desk Rejection Assessment

### 预审门禁检查

- **Check:** Paper Length & Template Compliance
  - **Status:** pass
  - **Evidence:** `main.pdf` 正文严格止于第 8 页底部（Line 438，Section 6 结束）；`Impact Statement` 位于第 9 页开头（无编号节），随后为 References（第 9–10 页）及单栏 Appendix A–F（第 11–22 页）。采用未篡改边距的官方 `icml2026.sty`（`main.tex` 注释说明 ICML 2027 模板尚未发布），未引入 `geometry` 或 `savetrees`。
  - **Consequence:** 符合 ICML 严格 8 页正文上限与 Impact Statement 置放规范，无页数/版式桌拒风险。
  - **Required action:** 正式提交 ICML 2027 时替换官方发布的 `icml2027.sty` 并再次确认 8 页上限。

- **Check:** Topic Compatibility
  - **Status:** pass
  - **Evidence:** 聚焦 RL 编排器在模型池动态更新时的路由/级联适配与随时有效统计认证，属于 ICML 机器学习系统、基础模型推理决策与序列统计检验的核心议题。
  - **Consequence:** 领域高度契合。
  - **Required action:** 无。

- **Check:** Minimum Quality & Completeness
  - **Status:** pass
  - **Evidence:** 摘要、引言、相关工作、方法、理论（含完整附录证明）、实验、局限性与结论、Impact Statement 与参考文献完整齐全，无编译错误或 `??` 断链。
  - **Consequence:** 具备完整可审阅性。
  - **Required action:** 需修正正文局部数值矛盾 `[C002]` 与高密度压缩导致的可读性负担 `[C008]`。

- **Check:** Policy / Anonymity / Compliance
  - **Status:** pass
  - **Evidence:** `main.tex` 与 `main.pdf` 已匿名化（`Anonymous Authors` / `Anonymous Institution` / `anon.email@domain.com`），全文及附录 SHA-256 摘要、UTC 时间窗口中未发现作者姓名、机构、代码仓库链接或本地路径泄漏。
  - **Consequence:** 满足双盲政策要求。
  - **Required action:** 保持匿名至评审结束；建议在补充材料中提供匿名化离线评测与脚本包以提升可复核性。

- **Check:** Prompt Injection And Hidden Manipulation Detection
  - **Status:** pass
  - **Evidence:** 逐文件检查 `main.tex`、`sections/*.tex`、`figures/*.tex`、`references.bib` 及 22 页 PDF OCR，未发现任何隐藏白字、注释指令或面向 LLM/审稿人的操纵文本。
  - **Consequence:** 无合规安全风险。
  - **Required action:** 无。

- **Check:** Ethics And Reviewability
  - **Status:** pass
  - **Evidence:** 第 9 页包含规范的 `Impact Statement`，坦诚讨论了认证依赖程序化奖励代理偏差与升级后金丝雀监控需求；Appendix F 透明披露了 47 次 MuSiQue 内容过滤触发与 0 传输错误日志。
  - **Consequence:** 伦理披露充分。
  - **Required action:** 无阻断性修改。

### Desk Verdict

```text
Desk rejection risk: none
Reason: 正文严格控制在 8 页以内，Impact Statement 与参考文献不计入正文页数，双盲匿名合规，无隐藏提示注入，理论与实证结构完整。
Can be fixed before review? yes
```

### ICML Venue-Fit Summary

```text
Venue: ICML 2027
Venue family: Machine Learning (CCF-A)
Primary scoring dimensions: Soundness, Significance, Originality/Novelty, Presentation/Clarity, Reproducibility
Evidence package expected: 清晰的算法/理论增量界定、公平对等的主流强基线对照、跨编排器/跨池泛化证据、统计严谨的显著性与误差分析、可复现的协议细节
Likely reviewer taste: 欣赏反泄漏工程纪律、清晰的理论直觉与简洁有效的机制（如 1-token 同伴校验与随时有效认证），但对过度包装的微弱非显著增益、单模型池泛化局限以及与 Cascade Routing 的重叠会极为敏感
Likely AC concern: 论文实证主优势大多统计不显著、在平衡点/高 lambda/重划分下被简单基线打平或反超，且核心实验仅在单一 9B Conductor 与单一三家族本地池上完成，是否达到 ICML 录用门槛
Biggest mismatch risk: 摘要和引言的“全面击败所有基线”叙事与正文中大量非显著 p 值、13/18 输给 Best Last-New 及 CR+2Peer 等价性之间的张力
Writing moves that improve fit: 诚实降格并重新聚焦核心主张（冻结前缀保存 + 即插即用跨家族 1-token 校验 + 多轮随时有效防退化认证），修正 ECE 矛盾，解压正文 §5.3–§5.6 叙事并补齐跨池/跨编排器及原生基线对照
```

---

## 4. 论文摘要与贡献拆解 / Summary And Contributions

**研究问题：** 强化学习训练的多模型编排器（如 `Conductor`, `Fugu`）通过匿名 worker ID 调度固定本地模型池 $\mathcal{W}_{\text{old}}$，将任务分解与模型偏好深度耦合。当模型池演化为 $\mathcal{W}' = \mathcal{W}_{\text{old}} \cup \mathcal{W}_{\text{new}}$（新增更强商业旗舰、价格变化或出现静默降级端点）时，继续执行在线 RL 面临严重的 softmax **选择锁死（selection lock-in）** 与高昂在线 API 成本，而仅依赖输入提示的预执行路由器（如静态嫁接、监督克隆或 `DeOrch`）则受限于**预执行信息瓶颈**且缺乏防退化保证。

**核心机制（Graft）：** 论文提出一种**冻结-嫁接（freeze-and-graft）执行期残差适配框架**（Figure 1 & Algorithm 1）：
1. **结构保持残差适配（§3.1）：** 冻结已训练编排器 $\pi_{\text{old}}$ 与本地池 $\mathcal{W}_{\text{old}}$，保留原工作流拓扑 $\sigma$ 及前缀步骤 $1\dots K-1$，仅在终端步 $K$ 学习轻量残差路由器 $g$（保留本地答案 $y_{\text{base}}$ 或转交 $m \in \mathcal{W}_{\text{new}}$），通过 400 题离线配对反事实数据完全绕开在线 RL。
2. **零新模型 1-token 本地同伴校验与两阶段融合（§3.2）：** 本地执行后提取 34 维零调用遥测特征 `Tier1+2`（$z_{\text{tier}}$），并向同池非作者本地模型 $w \in \mathcal{W}_{\text{old}}\setminus\{a_K\}$ 发起 1-token prefill（`Yes`/`No`）查询计算对数几率 $\ell_w$（实测 RTT 比值 $c_{\text{ver}}=0.0302$），通过嵌套折内两阶段堆叠校准生成故障检测概率 $\hat p_{\text{det}}$ 与低维（15d/18d）专家能力头 $\hat p_m$。
3. **代价感知三动作混合路由（§3.3）：** 在 $U_\lambda = R - \lambda C$ 目标下提供 `Cascade`、`Selective-Verify` 与基于 $k=48$ 近邻 OOF VOI 估计的 `Hybrid`（统一 \textsc{Keep}/\textsc{Bypass}/\textsc{Cascade}），由验证集（$n=200$）联合锁定 `Auto-Mode`（若无正收益则回退 `Base`）。
4. **随时有效多轮非退化认证（§3.4 & §4）：** 在不交测试流上基于预承诺物理边界 $S_t = 1 + \lambda\Delta C_{\max,t}$ 运行单侧赌注置信序列 `BettingLowerCS`（跨轮预算 $\delta_t = \delta/(t(t+1))$，FWER $<\delta$），并提出分歧条件非对称 ONS 赌注改进（`DC-ONS-Betting`），跳过同路径重复影子调用并支持单调下界反演。

**贡献拆解与主要主张：**
- **主贡献（核心声称）：** (a) 提出无需重训 RL 的执行期残差编排器适配框架 `Graft`；(b) 提出零新增模型的跨家族 1-token 本地同伴校验及其折内堆叠融合，声称提供正交错误信号并显著提升故障检测与级联路由；(c) 提出配套多轮随时有效认证门控（`BettingLowerCS` + `DC-ONS`），声称阻断静默退化与商业陷阱并显著降低小效应检验样本量。
- **支撑成分：** 3 项理论分析（Prop. 1 解释表格 GRPO 锁死、Prop. 2 给出执行期 EVOI 与沉没成本边界、Thm. 1 / Cor. 1 证明 FWER 控制与单调反演）；1,360 题前瞻盲测集（S1–S4）、985 题 5 种子历史基准、5 组重划分及后锁定 `Graft v2` 诊断。

---

## 5. 主要优势 / Strengths

1. **高度自律的反泄漏前瞻盲测与可审计工程实践（§5.1, Appendix F pp. 20–22）：** 论文在 1,664 题未接触题库中严格去重（0 ID/NFKC 重叠）抽取 400/200/760 划分，在离线网络命名空间（`unshare --net`）内以 SHA-256 事前锁定所有模型与阈值后再执行一次性盲测，同时补做 5 组独立分层重划分（Table 7）与 200 次验证重采样/流排列审计，并明确区分事前锁定 `Graft v1` 与事后诊断 `Graft v2`，对不利结果（13/18 输给 `Best Last-New`、Token 回退、S4-R3 `HOLD`、47 次 MuSiQue 内容过滤）保持了难得的透明度。
2. **简洁巧妙的零新增模型跨家族 1-token 同伴校验机制（§3.2, §5.6, Figure 3b）：** 利用本地池中原本就已部署的非作者异构家族执行 1-token prefill $\mathrm{P}(\text{Yes})$ 判断，避免了额外训练或常驻专用校验器，且从经验上证实其相对作者遥测具有更低冗余（$r=.156$–$.326$ vs 自校验 $.426$）和强正交残差预测力（偏相关 $r=.224, p<5\times 10^{-10}$），将故障检测 AUROC 从 `.7305` 提升至 `.7623`–`.7688`（$p\le .022$），并能即插即用改善 `Cascade Routing`（Table 1 & §5.3）。
3. **数学严谨、安全防御效果清晰的多轮随时有效认证（§3.4, §4 Thm. 1 & Cor. 1, §5.5, Table 3 & 15, Appendix A.3–A.4）：** `Theorem 1` 与 `Corollary 1` 的超鞅构造、Ville 不等式联合界与分歧条件非对称 ONS 单调下界反演推导完全正确，不依赖分类器校准假设；实证上将静态陷阱误路由压至 `0.00%`（v1），在全部 4 组静默降级流上实现 `0/200` 误放行同时 `200/200` 通过干净流（对比 `DeOrch+BCS` 在 `glm-5.4` $\lambda=.01$ 跌至 `33/200`），5,000 次 3 轮零假设压测 FWER $\le 2.54\% < 5\%$，且 `DC-ONS` 将 80% 检验功效样本量压缩 11.6%–30.7%。
4. **清晰的问题诊断与边界刻画（§4 Prop. 1–2, §5.2, Table 9）：** 通过表格 softmax GRPO 锁死分析（Prop. 1）、执行期 EVOI 与本地沉没成本的精确差值恒等式（Prop. 2），以及 $K=1$ vs $K\ge 2$ 深度分层（Table 9）明确拆解了前缀保留与路由的各自贡献，为理解“何时该绕过、何时该级联”提供了直观且诚实的诊断框架。

---

## 6. 主要问题与严重程度 / Major Concerns

### C001: 主前瞻基准与五重划分上的路由增益统计显著性不足且在多体制/高成本下落后于简单基线

Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: Abstract (p. 1, ll. 40–48), §1 Empirical Highlights (p. 2, ll. 94–108), §5.3 (p. 6, ll. 297–329), Table 1 (p. 6), Appendix B Table 5 (p. 14) & Table 7 (p. 15), Appendix C Table 9 (p. 16)
Evidence / 证据:
1. 在 S1（$n=760$，Table 1 & §5.3）上，主平衡工作点 $\lambda=0.01$ 下 `Graft (Auto-Mode)`（$U=.5748$）**落后**于零同伴校验的 `Cascade Routing (Tier1+2)`（$.5849$）、`Graft (Hybrid)`（$.5795$）和简单预执行线性分类器 `Pre-Exec PCA-32 L2-LogReg`（$.5787$），对 `DeOrch`（$.5577$）亦不显著（$p=.202$）。在 Hetero nAUACC（$.6471$）上，`Auto-Mode` 相对 `DeOrch`（$p=.371$）、`CR (Tier1+2)`（$p=.079$）、`Pre-Exec PCA-32 L2`（$p=.177$）和 `CR+2Peer 18d`（$p=.221$）**全部未达 $p<.05$ 统计显著**；$\lambda=.002$ 下相对 `Single-glm-5.4`（$p=.209$）与 `Last-glm-5.4`（$p=.240$）同样不显著。
2. 在完整 21 格扫描（Table 5）中，事前锁定的 `Graft (Auto-Mode)` 仅在 **7/21** 格夺冠或并列（其中 3 格为无成本惩罚的 $\lambda=0$，即非零 $\lambda$ 仅 4/18 格），在 **13/18** 个非零 $\lambda$ 格中输给极简非上下文固定臂 `Best Last-New`，且在 Token $\lambda \ge .015$ 的全部 3 格崩溃回退到 `Base`（落后 `Best Last-New` 达 $6.0$–$8.4$ 个效用点）。
3. 在 5 组独立分层重划分（Table 7）上，`Graft v1 (Auto)` 在 Hetero（$.6124\pm .0093$）仅领先 `CR+2P 15d`（$.6112$）0.12 pp、领先 `DeOrch`（$.6100$）0.24 pp（不足 $0.25\,\sigma$）；在 Equal 上落后于 `CR+2P 18d`（$.6060$ vs $.6068$）且仅领先无同伴校验的 `CR (T1+2)`（$.6042$）0.18 pp；在 Token 上以 $.5952\pm .0129$ **垫底于全部非 `Base` 路由器**（显著落后于 `Pre-Exec PCA-32` $.6131\pm .0060$ 与 `Best Last-New` $.6122\pm .0088$）。即便后锁定改进的 `Graft v2` 在 Token 上仍略逊于 `Pre-Exec PCA-32`（$.6121$ vs $.6131$）与 `Best Last-New`（$.6122$），在 Hetero（$.0302$）低于 `DeOrch`（$.6098$ vs $.6100$），在 Equal 低于 `CR (T1+2)`（$.6035$ vs $.6042$）。
4. 在核心多步子集（$K\ge 2, n=287$，Table 9）中，$\lambda=.002$ 相对 `Single-glm-5.4` 的 $+6.97$~pp 增益中 $+6.62$~pp（95%）纯由冻结前缀（`Last-glm-5.4`）带来，路由仅增 $+0.35$~pp（1 题）；而在 $\lambda=.01$ 上，`Graft (Cascade)`（$.5238$）与 `Graft (Hybrid)`（$.5405$）均低于 `Last-glm-5.4`（$.5453$）、`Pre-Exec PCA-32`（$.5620$）和 `CR (T1+2)`（$.5704$）。
Countercheck / 反证复核: 复核了 §5.3、§5.4（Table 2）及 §6。作者确实在 §5.3 诚实列出了大部分非显著 $p$ 值、13/18 输给 `Best Last-New` 与 $+6.62/+0.35$~pp 拆分；同时在 985 题 5 种子历史基准（Table 2，单新模型 `glm-5.3-flash`）上 `Graft Casc.` 以 5/5 格全胜，尤其在 $\kappa\in\{10,20\}$ 获得 $+.021$ 而 `DeOrch` 退化。但历史基准仅测试单新模型、缺少 `Pre-Exec PCA-32` 与 `Auto-Mode` 且采用极低的 $c_{\text{ver}}=.0093$；在论文作为主证据的多模型前瞻基准（S1 与 5 重划分）上，摘要与引言将结果概括为“beats all eight DeOrch variants, Cascade Routing, and PCA-regularized pre-execution routing on heterogeneous and equal frontiers”，明显强于实际统计支撑，且掩盖了多步 $\lambda=.01$、高 $\lambda$ 与 Token 体制的明显短板。该问题完全成立。
Judgment / 判断: 直接削弱论文的核心实证主张（Evidence 与 Significance），使 ICML 审稿人质疑 `Graft` 相对简单预执行基线（`Pre-Exec PCA-32` / `Best Last-New`）或 `CR+2Peer` 是否具备足够稳健的净优势。
Criterion / 维度: Evidence / 证据; Significance / 意义
Resolution / 解决或改判条件: (1) 将摘要与引言主张严格校准至实际显著成立的区间（如 Equal 前沿显著优于 `DeOrch`/`Pre-Exec`、高 $\kappa$ 历史基准稳健防退化、插件式同伴校验提升 `CR`、零陷阱与认证安全），不再宣称泛化的全前沿压倒性优势；(2) 分析并修复 `Graft` 在 $K\ge 2, \lambda=.01$ 及 $\lambda\in[.005,.015]$ 落后于 `CR (T1+2)` / `Pre-Exec PCA-32` 的验证选参方差原因，或在新增独立盲测集上以配对检验建立统计显著增益。
Status / 状态: unresolved

### C002: Exp 4 中“ECE 减半”与 Table 4 直接矛盾，且跨家族同伴校验相对自校验的统计显著性被过度概括

Type / 类型: confirmed_flaw
Severity / 严重程度: major
Location / 位置: Abstract (p. 1, ll. 28–32), §1 (p. 1, ll. 43–48; p. 2, ll. 76–82), §5.6 (p. 7, ll. 375–384; p. 8, ll. 424–436), Table 4 (p. 8), Appendix D Table 12 (p. 18), Appendix E Table 13 (p. 19)
Evidence / 证据:
1. **明确数值矛盾（ECE）：** §5.6（p. 7, l. 379）明确写到同伴校验“halving ECE to `.058–.060`”。但全文及附录中**唯一**报告 ECE 的 Table 4 显示：`Tier1+2` 的 `TS-ECE` 为 `.067`（`Self-Verify` 为 `.069`），而 `Fusion-2Peer` / `Fusion-1Peer` 为 `.058` / `.060`——降幅仅为 **10.4%–13.4%**，绝非“减半（50%）”，且 `Fusion-SelfVerify` 的 `TS-ECE` 为 **`.056`（全场最佳）**。全文未报告任何原始未温度缩放 ECE。
2. **跨家族 vs 自校验的显著性局限与选择性报告：** 在检测器 AUROC（$n=756$）上，`Fusion-1Peer/2Peer`（`.7688/.7623`）相对 `Fusion-SelfVerify`（`.7575`）**不具统计显著性**（$p\ge .286$，§5.6 p. 7）。摘要强调“lifts ... routing over telemetry-only and self-verification cascades (paired $p \le 0.037$ at fixed margins)”，但核查 Table 12 可见：该 $p\le .037$ 仅在 $\lambda=.002$ 的 $\theta\in\{.06,.10\}$ 切片成立（未做 5 个 $\theta$ 或跨 $\lambda$ 的多重检验校正）；默认 `Fusion-2Peer (15d)` 在 $\lambda=.002, \theta=.04$ 即不显著（$p=.0586/.0927$），$\theta\in\{0,.02\}$ 未报告 $p$ 值；而在主平衡点 $\lambda=.01$ 上，`Fusion-2Peer (15d)` 在 $\theta\in\{0,.04\}$ 甚至低于 `Tier1+2`，在全部 5 个 $\theta$ 上相对 `Fusion-SelfVerify` **无一显著**（最佳 $p=.0815$，`1Peer` 最佳 $p=.0863$）。进一步对比 Table 4 与 Table 12 可知，Table 4 中 `Fusion-2Peer`（`.6567`）对 `Fusion-SelfVerify`（`.6228`）的 $+.0339$ 巨大差距中，超过一半来自单次验证划分给 `Fusion-SelfVerify` 选了过保守的 $\theta=.10$（同 $\theta\in\{0,.02,.04\}$ 下差距缩至 $+.0071$–$.0136$）。
3. **能力头 AUROC 归因错位：** §1 Failure Mode 2（p. 1, ll. 46–48）将“capability heads reach only `0.58–0.64` OOF AUROC on flagships”作为**预执行信息瓶颈**的证据；但 Appendix E Table 13 实际报告的是 `Graft` 自身**执行期**能力头（`Tier1+2` / `Fusion-1Peer` / `Fusion-2Peer` / `Fusion-All3`）的 OOF AUROC（同样只有 `.584–.639`），且加入 1–2 个同伴校验反而使 3 个干净商业模型的能力头 AUROC 略微下降（`.603/.606/.639` $\to$ `.597/.605/.624`）。
Countercheck / 反证复核: 复核了 §5.6、Table 4、Table 12、Table 13 及全部附录文本。确证了两点真实正向信号：(a) 非作者同伴对 $Y_{\text{old}} - \hat p_{\text{tier}}$ 残差的偏相关高度显著（$r=.224, p<5\times 10^{-10}$），相对 `Tier1+2` 的 AUROC 提升显著（$p\le .022$）；(b) 将同伴校验插入 `CR` 确实在多体制产生正向提升。但“halving ECE”在现有稿件数据下是明确的事实性矛盾（若作者原本指未报告的 raw ECE，则在正文指针直接指向 `.058–.060` 即 `TS-ECE` 时构成口径错配），且跨家族相对自校验的统计主张需要按 $(\lambda, \theta)$ 条件严格收窄。该问题确认为 Major。
Judgment / 判断: 损害审稿人对稿件核心创新点（跨家族同伴校验优于自校验）与数值严谨性的信任（Soundness 与 Evidence 同时扣分）。
Criterion / 维度: Soundness / 正确性; Evidence / 证据
Resolution / 解决或改判条件: (1) 核实并修正“halving ECE”表述（若确有 raw ECE 减半则在 Table 4 补列 raw ECE 并区分口径，否则据实改为 `.067 -> .058–.060` 并注明 `Fusion-SelfVerify` 达 `.056`）；(2) 在摘要与 §5.6 中如实限定相对 `Fusion-SelfVerify` 的显著性仅在 $\lambda=.002, \theta\in\{.06,.10\}$ 成立（补充 $\theta\in\{0,.02\}$ 的 $p$ 值及 Holm-Bonferroni 校正），并说明 $\lambda=.01$ 及 AUROC 上未达 $p<.05$；(3) 修正 §1 Failure Mode 2 对 Table 13 的引用口径，明确区分预执行头与执行期专家能力头。
Status / 状态: unresolved

### C003: 与 `Cascade Routing`（Dekoninck et al., 2025）算法区分度偏薄、基线改编非原生且缺少关键 RL/SFT 适配对照

Type / 类型: clarification
Severity / 严重程度: major
Location / 位置: §1 (p. 1, ll. 29–48), §2 (p. 2, ll. 113–129), §3.3 (pp. 3–4, Eqs. 3–5), §4 (p. 4, ll. 199–205), §5.1–§5.3 (pp. 5–6), §6 (p. 8, ll. 424–428), Appendix C (p. 16), Appendix F (p. 20, ll. 1080–1088)
Evidence / 证据:
1. **`Graft (Hybrid)` 与 `CR+2Peer` 恒等及 `Cascade Routing` 简化实现：** Table 1、Table 5 与 Table 9 多次注明 `Graft (Hybrid) [= CR+2Peer 18d]`，Appendix F（l. 1082）亦披露论文将 `Cascade Routing`（Dekoninck et al., 2025）实现为与 `Graft (Hybrid)` 相同的终端三动作规则（Eqs. 3–5，仅替换 `Tier1+2`/`Self-Verify`/`2Peer` 估计器）。这带来双重问题：(a) Dekoninck et al. 原文核心在于联合优化多模型间级联图（例如 `Base -> glm-5.3-flash -> glm-5.4` 的商业模型间二级级联），而非仅单次终端升级加 $k=48$ 1D kNN 近似；(b) 一旦估计器对齐（`CR+2Peer 18d`），`Graft (Auto-Mode)` 在 S1 上无一前沿显著胜出（$p=.221/.826/.306$），在 5 组重划分的 Equal（$.6060$ vs $.6068$）与 Token（$.5952$ vs $.5992$）上均落后于 `CR+2Peer 18d`，使得 §3.3 路由策略本身相对 `Cascade Routing` 的净算法增量十分有限。
2. **`DeOrch` 仅移植匹配器而非完整框架：** 原版 `DeOrch`（Wu & Lu, 2026）的核心贡献是两阶段 worker-agnostic 任务分解与协作规划器 + 轻量匹配器，而本文仅将其嵌入匹配器与线性 Thompson Sampling 移植到冻结 `Conductor` 的终端步（Appendix C l. 827）。虽然作为终端预执行对照有其控制变量意义，但摘要和正文表述“beats all eight DeOrch variants”容易误导读者以为已全面超越完整 `DeOrch` 编排范式。
3. **缺失热启动 RL 与离线 SFT/LoRA 实证对照：** §1 Failure Mode 2 将“offline SFT/LoRA”归为存在信息瓶颈的方法，§4 讨论了 open-weight logit-bias 热启动 RL 可打破小 $\pi_0(D)$ 但会带来在线调用成本与工作流漂移；然而 §6 Limitations 明确承认“warm-started RL, and GPU LoRA/SFT are future work”。且 §5.2 的锁死验证本身存在不一致：6.97% 采纳率测于不同的 **7B Conductor**，而 9B Conductor 的 Dr.GRPO 在第 12 步因外部网关 HTTP 429 限流中断，未能提供与 9B 冻结池严格同口径的受控 RL 对照（例如以少量离线探索或 logit-bias 热启动的 9B RL）。
Countercheck / 反证复核: 复核了 §2、§5.1、§5.2、§6、Appendix C 与 Appendix F。作者在 §2、Appendix C 和 §6 中对 `DeOrch` 终端适配和未测热启动 RL/LoRA 做了诚实标注，且估计器对齐的 `CR+2Peer` 消融本身是很好的科学拆解。然而，拆解结果恰恰暴露出路由层相对 Dekoninck et al. (2025) 缺乏显著增量，且 RL 动机实验（7B 锁死 + 9B 遇 429 中断）未能排除“简单 logit-bias 热启动或离线监督微调路由器（LoRA）”就能在合理预算内解决 9B 锁死的替代假设。该问题成立且影响 Novelty 与 Soundness。
Judgment / 判断: 限制了论文在 ICML 上的算法新颖性评价，并使“Graft 是替代 RL 续训与 DeOrch/Cascade Routing 的最优适配范式”这一宏大定位缺少关键对照支柱。
Criterion / 维度: Novelty / 新颖性; Soundness / 正确性; Evidence / 证据
Resolution / 解决或改判条件: (1) 在 §1–§3 明确重新界定贡献：承认路由层属于 `Cascade Routing` 在冻结多步编排器终端残差空间上的实例化，核心增量是前缀保留 + 零训练跨家族 1-token 同伴校验 + 随时有效多轮认证；(2) 补充与原版 `Cascade Routing`（至少允许 `Base -> flash -> glm-5.4` 两级商业级联）的对照；(3) 在 9B Conductor 上补充至少一项受控的热启动 RL（如初始化新 worker logit bias）或轻量离线 SFT/LoRA 对照（即便在子集或模拟成本预算下），以实证夯实动机审计。
Status / 状态: unresolved

### C004: 实验覆盖面局限于单一编排器与单三家族池、对计算受限校验代价敏感且认证在真实演化流中开销高昂

Type / 类型: unsupported_claim
Severity / 严重程度: major
Location / 位置: §3.1–§3.4 (pp. 3–4), §5.1 (p. 5), §5.3–§5.6 (pp. 6–8), Table 1 (p. 6), Table 3 (p. 8), Appendix B Table 7 (p. 15), Appendix C Table 9 (p. 16), Appendix D Table 10–11 (pp. 17–18), Appendix F Table 15 (p. 22)
Evidence / 证据:
1. **单编排器、单本地池与单步主导的泛化局限：** 除 §5.2 的 50 步 7B GRPO 审计外，全文所有实验均依赖单一冻结 9B `Conductor` 与单一 3 家族本地池（`Devstral-24B`, `Gemma-27B`, `Qwen3-32B`）。其中盲测集 61.7%（469/760）为单步 $K=1$ 计划（无多步前缀可保留），仅 37.8%（287/760）为 $K\ge 2$；既未验证其他编排器（如 `Fugu`、`Router-R1` 或另一规模 `Conductor`），也未检验**同质本地池**（例如同家族不同尺寸模型，此时跨家族正交校验前提可能失效）或非终端中间步出错场景。
2. **对计算受限校验代价高度敏感：** 论文主结果依赖极低的校验代价 $c_{\text{ver}}=0.0302$（历史基准甚至低至 $0.0093$），该数字取自低并发内存带宽受限服务下的墙钟 RTT 比值。然而 Table 10 自行测得的 **Token 比值高达 $0.2662$–$0.4492$（池中位数 $0.3813$，超 RTT 比值 12 倍）**。一旦进入计算受限或按 token 计费的真实高吞吐服务场景（$c_{\text{ver}}=.3813$–$.4492$），Table 11 与 Table 7 清楚显示：在 5 重划分 Hetero（$.4492$）上，`Graft v1 (Auto)` 跌至 $.6095$（**低于无校验 `DeOrch` $.6100$**），`CR+2P 18d` 跌至 $.6028$（**低于无校验 `CR (T1+2)` $.6076$**）；在 S1 $\lambda=.01$ 上，`Graft Auto/Hybrid` 在 Hetero 落后 `CR (T1+2)` 达 $1.7$~pp，且在 Hetero/Equal/Token **全部三个体制上落后于 `Pre-Exec PCA-32`**。
3. **在线认证的实用瓶颈（影子惩罚、S4 停滞与高样本量）：** (a) 在 Table 1（$\lambda=.01$）中，`Shadow-then-Promote` 在 760 题流上因 $n_{\text{stop}}=353$ 期间既付全额影子成本又仅提供 `Base` 准确率，总效用跌至 $.5314$（损失 $-.0434$，远低于未认证 `DeOrch` $.5577$）；(b) 在 3 轮顺序演进 S4（Table 3）中，第 3 轮引入两款旗舰模型（`glm-5.4` + `ds-pro`）却在 $\lambda\in\{.005,.01\}$ 下**双双被拦截为 `HOLD`**，全基准上未真正跑通一轮以上的连续晋升；(c) 即便采用改进的 `DC-ONS`（Table 15），在 $\delta_3=.0042$ 下以 80% 功效认证 $+.02$ 效用增益仍需 **2,066–5,326 条带有在线精确二值真值奖励 $R\in\{0,1\}$ 的任务**，在缺少自动单元测试/精确判题器的开放生成场景下实用性显著受限。
Countercheck / 反证复核: 复核了 §5.5、§5.6、§6、Table 7、Table 10–11 与 Table 15。作者十分坦诚地进行了 $c_{\text{ver}}\le .4492$ 敏感性扫描（发现 `1-Peer` 在 $c_{\text{ver}}\ge .2246$ 反超 `2-Peer`）、如实给出了 `Shadow-then-Promote` 的服务/总效用与 S4-R3 `HOLD`，并在 §6 写明了范围局限与 $N\gg n_{\text{stop}}$ 条件。但“坦诚披露”不能替代 ICML 层面对于一般机器学习方法所要求的**泛化证据与现实部署可行性**——当前验证过于集中在单一异构池 + 低批 RTT 体制 + 自动二值判题器这一窄交集上。该问题成立为 Major。
Judgment / 判断: 实质性限制了方法的外部有效性（Evidence）与实际部署价值（Significance）。
Criterion / 维度: Evidence / 证据; Significance / 意义
Resolution / 解决或改判条件: (1) 在至少第二个编排器或第二种本地池配置（如高多步占比任务集或同质/双模型本地池）上补充验证，明确同伴校验何时失效；(2) 将高吞吐/计算受限场景下默认切换 `1-Peer` 或 `Selective-Verify` 纳入事前策略，而非依赖事后 `v2`；(3) 评估认证机制在噪声代理奖励（如 LLM-as-a-judge 或部分标注缓冲）下的 FWER/功效表现，或在更长真实多轮流上验证 S4 第 3 轮能够成功完成连续晋升。
Status / 状态: unresolved

---

## 7. 次要问题与写作表达 / Minor And Presentation Concerns

### C005: 后锁定 `Graft v2` 在同一已启封题池上重划分评估、缺少 21 格支撑表且引入极端长度外推与陷阱泄漏

Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: §1 (p. 2, ll. 104–106), §5.3 (p. 6, ll. 322–329; p. 7, l. 357), §6 (p. 8, ll. 429–431), Appendix B Table 6–7 (pp. 14–15), Appendix F Table 14 (p. 21)
Evidence / 证据: 为修复事前锁定 `Graft v1` 在高 $\lambda$ Token 定价下 15/15 格全线退回 `Base` 的失效，论文在启封盲测集后设计了 `Graft v2`（`Orthogonal-1Peer` + 9 特征 `Len-Pred` + 14d EVOI + 原生 `Bypass` + 600 题 OOF+Val）。但：(1) `Graft v2` 仅在包含已启封 760 盲测题的同一 1,360 题池的 5 次重划分上评测，不再具备事前盲测独立性；(2) §5.3 与 Table 7 声称 `Graft v2` 在 21 个均值格中分别以 `12/15/18` 胜过 `Best Last-New`/`DeOrch`/`CR (T1+2)`，但全文与附录均未提供该 5 重划分 21 格明细表；(3) Table 14 与 §6 显示其未裁剪 log-Ridge 长度预测尾部飙升至 57,431 tokens（近硬上限 6,144 的 10 倍），且 OOF+Val 选择在 S3 引入了 `1/760 (0.13%)` 陷阱泄漏，破坏了 `v1` 的 `0.00%` 陷阱防线，同时使 S1 Trunc. nAUACC 从 `.6324` 降至 `.6212`。
Countercheck / 反证复核: 作者明确将 `Graft v2` 标注为“post-lock”并保留了未触动的 `v1` 锁定结果，学术诚实度高；但将 `v2` 结果置入 §1 Empirical Highlights 却缺少独立新盲测验证及 21 格支撑表，需作为次要方法与汇报问题处理。
Judgment / 判断: 略微模糊了事前盲测与事后调优的界线，且关键辅助数字缺少表格可核验性。
Criterion / 维度: Reproducibility / 可复核性; Evidence / 证据
Resolution / 解决或改判条件: 补充 `Graft v2` 的 5 重划分 21 格明细表，对 log-Ridge 预测施加上限裁剪（$\le T_{\max}$）与验证集陷阱门控，并在新独立留出集上验证 `v2` 或将其在 §1 中降格为误差诊断附录结果。
Status / 状态: unresolved

### C006: 跨表指标定义与基线列项存在局部不一致或未说明缺失

Type / 类型: confirmed_flaw
Severity / 严重程度: minor
Location / 位置: Table 1 (p. 6), Table 2 (p. 7), Table 3 (p. 8), §5.6 (p. 8, l. 428), Appendix B Table 7 (p. 15), Appendix D (p. 17, l. 901; p. 18 Table 12), Appendix F Table 15 (p. 22)
Evidence / 证据:
1. **Table 1 与 Table 7 的 `nAUACC` 上限 $c_{\max}$ 隐含不一致：** Table 1 采用 $c_{\max}=15.68$（导致 S1 完整前沿 `.6471` 截断到 $10.71$ 后大幅降至 `.6324`，差 `.0147`）；而 Table 7 的 5 重划分 `Het. (.0302)` 为 `.6124`，截断至 $10.71$ 为 `.6110`（仅差 `.0014`），说明 Table 7 5 重划分计算 `nAUACC` 时使用了与 Table 1 不同的未声明 $c_{\max}$。且 Table 7 中 `DeOrch CA Tuned` 在 `S1 Trunc. (10.71)` 列被留空（`---`），尽管其最大成本仅 `10.48 < 10.71`。
2. **关键对照列项缺失：** Table 1 未报告 `CR (Tier1+2)` 与 `Pre-Exec PCA-32` 的认证停止步数 `n_stop`；Table 2（历史基准）未报告 `Pre-Exec PCA-32` 与 `Graft Auto-Mode`；Table 3/Table 15 未报告 Exp 2b 各单端点流（`flash`, `glm-5.4`）下 `DeOrch` 与 `Graft` 的真实 $\Delta U$（难以判断 `DeOrch` 16.5% 通过率背后的效应量）。
3. **术语与对象未指明：** Table 3 中的 `Reg. (%)` 未定义（经反推应为逐题效用退化率 $\Delta U_i < 0$，否则无法解释 `DeOrch CA` 在 5 题路由陷阱、4 题 `Reg.` 下准确率反升至 `52.8%`）；§5.6（p. 8, l. 428）写“Across 200 $\mathcal{D}_{\text{val}}$ resamples, `2Peer (15d)` wins 100%/88.5%”但未说明比较对象且 Table 12 未列出对应胜率；Appendix D（p. 17, l. 901）的 $\lambda=.01$ 四域分解包含 69/190 TACO `Bypass`，却未说明该段数据对应 `Graft (Hybrid)` 而非锁定 `Selective-Verify` 的 `Auto-Mode`。
Countercheck / 反证复核: 逐表手工验算了全部均值、成本与整数题数（例如 Table 3 `DeOrch CA` 5/760 陷阱、4/760 效用退化、401/760=52.76% 准确率均完全自洽），确认并非数据错误，而是指标口径与表格列项披露遗漏。
Judgment / 判断: 增加审稿人核对成本，容易在快速审读中引发误判。
Criterion / 维度: Clarity / 清晰度; Reproducibility / 可复核性
Resolution / 解决或改判条件: 明确标出 Table 7 5 重划分所用的 $c_{\max}$ 并补全 `DeOrch CA Tuned` 的 `S1 Trunc.` 数值；在 Table 1 补齐 `CR (T1+2)`/`Pre-Exec PCA-32` 的 `n_stop`，在 Table 2 补入 `Pre-Exec PCA-32`，在 Table 3/15 注明 `Reg. (%)` 定义与 Exp 2b 真实 $\Delta U$，并在 §5.6 与 Appendix D 补全比较对象与策略名称。
Status / 状态: unresolved

### C007: Prop. 2 与 Token 计费模型存在轻微数学记号及建模简化瑕疵

Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: §3.4 (p. 4), §4 Prop. 2 (p. 4, Eqs. 7–9), §4 Thm. 1 (p. 5, l. 244), Appendix A.2 (pp. 11–12), Appendix F (p. 20, ll. 1089–1099)
Evidence / 证据:
1. Prop. 2（p. 4）为兼容随机 token 成本将 $U_m(\cdot)$ 推广为 $\mathbb{E}[Y_m - Y_{\text{old}} - \lambda C_m \mid \cdot]$，但对本地步代价仍写作确定性 $c_{\text{loc}}(a_K)$（以及确定性 $c_{\text{ver}}^{\text{tot}}$）；在 Token 计费下本地步 $a_K$ 的输出长度亦为随机变量，应写作 $\mathbb{E}[C_{\text{loc}}(a_K)\mid X_{\text{pre}}]$ 以保持记号自洽。
2. Appendix F（l. 1093）的 Token 定价仅按**输出 token**计费，忽略了输入/提示词 token 成本（而在多步工作流 $K\ge 2$ 中，将前缀上下文传入商业模型会带来显著输入 token 开销）。此外，虽然 Appendix F 中单轮对 `Base` 的 $\Delta C_{\max}=81.959924$（$=6144\times 0.01333 + 2\times 0.030202$）严格成立，但若在多轮 Token 认证中比较前一轮 `Bypass` 策略与新一轮 `Cascade` 策略，因本地步 $C_{\text{loc}}(a_K)\le 10.26$ 不再对消，$\Delta C_{\max,t}$ 需额外计入本地上限（文中 S4 仅运行于 Hetero，未触及此边界）。
3. Theorem 1 下界反演式（p. 5, l. 245）在 $m=0$ 处出现 $c_{\text{cap}}/m$，需注明 $m \in (0, 1]$ 或约定 $c_{\text{cap}}/0 := +\infty$。
Countercheck / 反证复核: 逐行复核了 Appendix A.1–A.4 全部证明与 Appendix F 全部 6 位小数边界值，确认上述问题均未导致文中所跑实验的任何数学错误或 FWER 违背。
Judgment / 判断: 属次要记号严谨性与计费模型现实性瑕疵，极易修正。
Criterion / 维度: Soundness / 正确性; Clarity / 清晰度
Resolution / 解决或改判条件: 修正 Prop. 2 中的条件期望记号与 Thm. 1 中 $m\in(0,1]$ 边界约定；在 Appendix F 说明输出 token 计费假设及多轮 Token 认证中 `Bypass` vs `Cascade` 的 $\Delta C_{\max,t}$ 计算公式（并在可能时补充计入输入 token 的敏感性检验）。
Status / 状态: unresolved

### C008: 正文 §5 极度压缩且重度依赖 12 页附录，并存在个别排版与参考文献细节待完善

Type / 类型: clarification
Severity / 严重程度: minor
Location / 位置: §5.3–§5.6 (pp. 6–8), Appendix F (pp. 21–22, Table 15), `references.bib` (ll. 8–13)
Evidence / 证据:
1. 为将 15 张表与 4 幅图的全部实验塞入 8 页正文，§5.3–§5.6 采用高度电报式斜杠串写（如 `$.6215/.6025/.6303$`、`$p=.221/.826/.306$`、`$.5952 \to .6121 \pm .0086$`、`12/15/18 of 21 mean cells`），且大量主结论（全 21 格扫参、5 重划分、深度分层、固定 $\theta$ 配对检验、计算受限扫参、能力头 AUROC、认证功效表）全部位于附录 Tables 5–15 与 Figure 4，导致仅阅读 8 页正文难以顺畅复核证据链。
2. 第 21–22 页的 `Table 15` 浮动到了第 22 页顶部，将 `Cryptographic receipts` 的 3 条 SHA-256 列表从中间截断（第 1 条在 p. 21 底部，第 2–3 条在 p. 22 中部）。
3. `references.bib` 中 `conductor`（`arXiv:2512.04388`）可核实并更新为其正式会议发表信息（ICLR）。
Countercheck / 反证复核: 逐页检查了 22 页 PDF 视觉渲染（Figure 1–4 清晰无遮挡、无越界公式、无断链引用），确认不存在阻断性格式问题。
Judgment / 判断: 降低正文可读性并增加审稿人定位核心证据的认知负担。
Criterion / 维度: Clarity / 清晰度
Resolution / 解决或改判条件: 精简正文冗余数字堆砌，将最具决策意义的 5 重划分核心行或深度分层结论可视化/结构化呈现，调整 Appendix F 浮动体放置防止截断列表，并核新参考文献会议信息。
Status / 状态: unresolved

### LaTeX 与格式核查摘要（Full Mode）

```text
Format verdict: pass_with_minor_polish（满足 ICML 8 页正文上限与双盲合规，无桌拒级格式错误）
Blocking compliance issues: none（正式提交 ICML 2027 时需替换为官方 icml2027.sty）
LaTeX/source issues: Appendix F 中 Table 15 浮动截断了 pp. 21–22 的 SHA-256 列表（建议添加 \FloatBarrier 或调整 [t]/[h] 位置）；§5.3–§5.6 文本过密（大量斜杠数字串）
Figure/table/caption issues: Figure 1–4 渲染清晰无重叠；Table 3 缺少 Reg.(%) 列定义；Table 7 缺少 DeOrch CA Tuned 的 S1 Trunc. 项且未标明 5 重划分所用 c_max；Table 4 与 §5.6 "halving ECE" 矛盾 [C002]
Citation/reference issues: 全文无缺失引用键或 ??；references.bib 共 28 条文献均真实存在，其中 conductor (arXiv:2512.04388) 可更新为正式 ICLR 会议条目
Notation/equation issues: Prop. 2 需统一 Token 体制下 C_loc(a_K) 的条件期望记号；Thm. 1 反演公式需注明 m in (0, 1] 避免 m=0 除零 [C007]
Suggested checks or build command: not compiled（仅审核所提供的 main.pdf 与源码；建议作者在替换为 icml2027.sty 后重新执行 pdflatex + bibtex 双遍编译确认 8 页严格不超页）
```

---

## 8. 新颖性与相关工作 / Novelty And Positioning

已通过公开学术检索核验了最相近的先驱文献（`Conductor`, `Sakana Fugu`, `DeOrch`, `Cascade Routing`, 以及动态模型池路由/跨模型校验/随时有效 LLM 评估等近期方向）。论文准确识别了 RL 匿名 ID 编排器演化的真实缺口，但其核心技术模块与已有文献存在较高结构重叠，实际创新主要体现在**问题组合、零训练同池异构 1-token 同伴校验复用及安全认证整合**，而非全新的路由或统计原语。

| Work / source | What it already establishes | Overlap and remaining difference | Consequence / concern ID |
| --- | --- | --- | --- |
| **Conductor** (Nielsen et al., 2025, `arXiv:2512.04388`, ICLR; `searched` & `supplied`) & **Sakana Fugu** (Tang et al., 2026, `arXiv:2606.21228`; `searched` & `supplied`) | 用 RL（GRPO）训练自然语言多模型编排器，输出动态多步 DAG 与匿名 worker ID，超越单模型。 | 提供本文的目标冻结对象 $\pi_{\text{old}}$。本文解决其未处理的“部署后模型池动态演化无痛适配与防退化”问题；但实验仅覆盖单一 9B `Conductor`，未测试 `Fugu` 或 `Router-R1`。 | 确立了合理的问题动机，但单编排器覆盖限制泛化 `[C004]` |
| **DeOrch** (Wu & Lu, 2026, `arXiv:2610.07556`; `searched` & `supplied`) | 通过两阶段 worker-agnostic 规划器 + 探测集嵌入匹配器与在线上下文老虎机，实现无需重训的新模型池迁移。 | 与本文定位最接近。差异在于 `DeOrch` 属预执行提交且无随时有效非退化保证，而 `Graft` 冻结原编排器并利用执行期同伴校验+认证。但本文仅移植了 `DeOrch` 的终端匹配器，未对比其完整解耦规划器。 | 需明确限定对比范围，避免夸大对完整 `DeOrch` 的超越 `[C003]` |
| **Cascade Routing** (Dekoninck et al., ICML 2025, `arXiv:2410.10347`; `searched` & `supplied`) | 提出统一路由与级联（\textsc{Keep}/\textsc{Bypass}/\textsc{Cascade}）的理论最优框架并证明质量估计器是核心瓶颈。 | **高度重叠：** 本文 Prop. 2 与 §3.3 `Hybrid` 路由直接延伸其框架，且在 S1 上 `Graft (Hybrid)` 与 `CR+2Peer 18d` **完全恒等**，在 5 重划分上 `Auto-Mode` 相对 `CR+2Peer` 无显著增量；同时未对比 Dekoninck et al. 原生的多级商业模型级联。 | 路由算法层新颖性较薄，实际核心增量收缩为 1-token 同伴校验信号与认证门控 `[C001, C003]` |
| **AutoMix** (Aggarwal et al., NeurIPS 2024; `supplied`) & **P(True)** (Kadavath et al., 2022; `supplied`) & **Self-Preference** (Panickssery et al., NeurIPS 2024; `supplied`) | `AutoMix` 用多采样自校验 + POMDP 做级联；`P(True)` 提出 1-token 正确性概率；`Panickssery et al.` 指出模型自评估存在自我偏好偏差。 | 本文将其组合为“零新模型的同池非作者 1-token prefill 校验 + 折内两阶段堆叠”，设计简洁巧妙；但在 AUROC 上相对 `Fusion-SelfVerify` 不显著（$p\ge .286$），路由显著性仅限特定 $(\lambda, \theta)$ 切片。 | 机制直观有价值，但相对自校验的经验优势弱于摘要宣称 `[C002]` |
| **Betting Confidence Sequences** (Waudby-Smith & Ramdas, JRSS-B 2024; `supplied`) & 近期随时有效 LLM 评估/排序（如 `SERPANT`, `e-RWSC` 等；`searched`） | 建立有界均值估计的随时有效赌注超鞅与 ONS 赌注算法；近期工作已将 e-process / 赌注超鞅用于 LLM 在线排序与推理早停。 | 本文将其引入多轮路由器升级的 `Shadow-then-Promote` 门控，补充了 telescoping $\delta_t$ 跨轮 FWER 界与分歧条件非对称 ONS 单调下界反演（`DC-ONS`）。工程适配严谨，但在基础统计学上属直接推论。 | 理论正确、安全实效强，但需在相关工作中适当补充随时有效 LLM 评估/选型工作并正视高样本量限制 `[C004]` |

---

## 9. 方法正确性与主张支撑 / Soundness And Claim Support

### 理论正确性逐项审查（Appendix A）

- **Proposition 1（Selection Lock-in，p. 4 & Appendix A.1 p. 11）：** 逐行核验通过。在未裁剪组均值 GRPO 下 $\sum_{i=1}^G \hat A_i = 0$ 消去基线项并导出精确零和恒等式 $\sum_v \Delta z_v \equiv 0$；对固定有限 $G$，标准化优势存在确定性上界 $A_{\max} \le \sqrt{G-1}$（Dr.GRPO 下 $\le 1$），独立于 $\pi(D)$；在收敛均衡邻域（假设 $\dot z_w \le 0, \forall w\neq D$）内，经完整 softmax Jacobian 导出 $\mathrm{d}\pi(D)/\mathrm{d}s \le 2\eta q_{\max} A_{\max}\pi(D)^2(1-\pi(D))$ 并通过部分分式积分得 $\Omega(1/\pi_0(D))$ 逃逸时间。数学无误，但属于连续时间表格 SGD 期望漂移的初等分析（与 Mei et al., 2020 一脉相承），并不直接覆盖 AdamW 或 logit-bias 热启动。
- **Proposition 2（Execution-Time VOI，p. 4 & Appendix A.2 pp. 11–12）：** 证明正确。由 $\sigma(Z_{\text{exec}})$ 包含 $X_{\text{pre}}$ 的塔性质与凸函数 $f(u)=\max(0,\max_m u_m)$ 的 Jensen 不等式即得 $\mathrm{EVOI}\ge 0$ 与 $V_{\text{casc}}^\star - V_{\text{pre}}^\star = \mathrm{EVOI} - \lambda c_{\text{ver}}^{\text{tot}} - \delta_{\text{loc}}(x)$，且 $\delta_{\text{loc}}\in[0,\lambda c_{\text{loc}}(a_K)]$ 精确成立。仅存在微小记号瑕疵：Token 随机成本下 $c_{\text{loc}}(a_K)$ 应为条件期望 $\mathbb{E}[C_{\text{loc}}(a_K)\mid X_{\text{pre}}]$ `[C007]`。
- **Theorem 1（Multi-Round Non-Regression，p. 5 & Appendix A.3 p. 12）：** 证明严谨无误。$V_{t,i-1}$ 仅依赖前 $i-1$ 步，故 $\eta_{t,i}\in[0,1]$ 可预测；结合 $z_{t,i}\in[0,1]$ 保证每项因子 $\ge \frac{1}{2}>0$ 且零假设下条件期望 $\le 1$；对 $\mathcal{F}_{t-1}$ 取条件后用 Ville 不等式加 $\sum_{t=1}^T \delta/(t(t+1)) < \delta$ 联合界，即便候选策略 $g_t$ 自适应依赖历史轮次仍严格保证跨轮 FWER $<\delta$。反演下界 $\mathrm{LB}_{t,n}$ 单调有效（仅需补充 $m\in(0,1]$ 边界约定 `[C007]`）。
- **Corollary 1（DC-ONS-Betting，p. 5 & Appendix A.4 pp. 12–13）：** 证明严谨无误。在同路径事件 $E_{t,i}^c$ 上 $d_{t,i}\equiv 0$，仅在分歧步更新 ONS 赌注 $\beta_k\in[0,c_{\text{cap}}]$ 并以 $|L_t|$ 归一化（$u_k = d_k/|L_t| \ge -1$），即使 $U_t/|L_t|>1$ 亦不影响非负超鞅性质与 FWER $<\delta$；单调反演分两支求导验证完全严密。已核验 Appendix F 全部 6 位小数 $S_t$ 数值均精确自洽（如 Token 单轮 $6144\times 0.01333 + 0.060404 = 81.959924$；仅多轮 Token `Bypass` vs `Cascade` 需额外计入本地步上限 `[C007]`）。

### 核心主张—证据映射表（Claim-Evidence Audit）

| Claim / location | Inspected support | Judgment | Consequence / concern ID |
| --- | --- | --- | --- |
| **Claim 1:** 继续 RL 存在严重选择锁死（6.97% 采纳率、601 次调用遇 429），而预执行路由器受限于提示信息瓶颈（0.58–0.64 OOF AUROC）（Abstract, §1, §5.2） | Prop. 1 理论正确；7B GRPO（6.97%）与 385 题 RLOO 过拟合实证清晰。但 9B Dr.GRPO 因外部 429 中断、未测试 logit-bias 热启动 RL 或 SFT/LoRA；且 `0.58–0.64` 实际取自 Table 13 `Graft` 自身执行期能力头而非预执行头。 | **adequate / weak（局部错配）** | 需修正 Table 13 归因并限定动机实验边界 `[C002, C003]` |
| **Claim 2:** 1-token 非作者同伴校验提供正交错误信号（$p<5\times 10^{-10}$），提升 AUROC（$.7305\to .7623$–$.7688, p\le .022$）、**ECE 减半至 `.058–.060`**，并在固定边界上显著优于遥测与自校验级联（$p\le .037$）（Abstract, §1, §5.6, Table 4, Table 12） | 偏相关 $r=.224$（$p<5\times 10^{-10}$）与相对 `Tier1+2` 的 AUROC 提升（$p\le .022$）证据扎实。但“halving ECE”与 Table 4（`.067 -> .058–.060`，且自校验 `.056` 最低）直接矛盾；AUROC 相对 `Fusion-SelfVerify` 不显著（$p\ge .286$）；固定边界 $p\le .037$ 仅限未校正的 $\lambda=.002, \theta\in\{.06,.10\}$，在主平衡点 $\lambda=.01$ 均不显著。 | **weak（含明确矛盾）** | 必须修正 ECE 矛盾并如实限定相对自校验的统计显著区间 `[C002]` |
| **Claim 3:** 锁定 `Graft` 在 Hetero 与 Equal 前沿击败全部 8 个 `DeOrch` 变体、`Cascade Routing` 与 `Pre-Exec PCA-32`，并在 5 重划分与历史基准中领先（Abstract, §1, §5.3–§5.4, Tables 1–2, 5, 7, 9） | 历史单模型 5/5 胜（Table 2）与 Equal 相对 `DeOrch`/`Pre-Exec`（$p\le .038$）有支撑。但 S1 Hetero 相对 `DeOrch`/`CR`/`Pre-Exec L2`/`CR+2P` 均不显著（$p=.079$–$.371$）；主平衡点 $\lambda=.01$ 落后于 `CR (T1+2)` 与 `Pre-Exec PCA-32`；全 21 格中 13/18 输给 `Best Last-New` 且 Token $\lambda\ge .015$ 崩溃回退 `Base`；5 重划分 Hetero 领先 $\le .0024$、Equal 落后 `CR+2P 18d`、Token 垫底；$K\ge 2, \lambda=.01$ 落后 `Last-glm-5.4` 与 `CR (T1+2)`。 | **weak** | 核心实证主张过度拔高，是导致总分停在 5/10 的首要因素 `[C001, C003]` |
| **Claim 4:** 后锁定 `Graft v2` 消除 5 重划分全部 15/15 Token 退化并在高 $c_{\text{ver}}=.4492$ 领跑 Hetero（§1, §5.3, Tables 6–7） | Table 7 显示 Token 从 `.5952` 升至 `.6121`、Hetero（$.4492$）达 `.6107`。但 `v2` 属事后设计并在同一未密封 1,360 题池重划分评估，仍低于 `Pre-Exec PCA-32`（`.6131`）与 `Best Last-New`（`.6122`），降低 S1 Trunc.（`.6324 -> .6212`），未附 21 格表，且有 57k token 外推与 0.13% S3 陷阱泄漏。 | **weak / adequate** | 应定位为诊断分析而非与事前盲测并列的亮点 `[C005]` |
| **Claim 5:** 随时有效认证在 S2/S3 保持 0.00% 陷阱路由、在 200/200 排列阻断静默降级、5k 次压测 FWER $\le 2.54\%$，且 `DC-ONS` 降低 80% 功效样本量 12%–31%（Abstract, §1, §5.5, Tables 3 & 15） | 数学证明严谨，Exp 2a/2b、5k FWER 压测与 `DC-ONS` 模拟结果扎实一致。但 `Shadow-then-Promote` 在 760 题上总效用损失 $-.0434$，S4-R3 在真实数据上未能晋升（`HOLD`），认证 $+.02$ 仍需 2.1k–5.3k 在线精确奖励标签。 | **strong（附带实用边界）** | 是论文最硬的亮点，但实际样本与奖励门槛限制了部署普适性 `[C004]` |

---

## 10. 实验、证明与可复核性 / Evaluation And Reproducibility

- **实验设计与反泄漏协议评价：** 作为一篇经验方法与系统论文，其反泄漏控制（0 重叠题库、SHA-256 事前锁、离线网络命名空间、23 项单元测试、200 次验证重采样与 200 次流排列审计）远高于同类投稿平均水准。跨表算数逐项校验（`Acc - \lambda Cost`、四域均值、S2 整数题数与 `Shadow-then-Promote` 服务/总成本）高度自洽。
- **统计严谨性评价：** 论文同时使用了 10k 点配对自助法、2k 前沿配对自助法、5 组独立重划分、5 种子历史划分和 5,000 次蒙特卡洛 FWER 检验，统计工具选型专业。但主要缺口在于：(1) Exp 4 固定 $\theta$ 网格多点测试未做多重比较校正，且摘要选择性引用最有利的 $(\lambda=.002, \theta\in\{.06,.10\})$ 切片 `[C002]`；(2) S1 原始盲测划分在 `Base` 准确率上比 5 次重划分均值高出 $+1.6\,\sigma$（`.5263` vs `.5103\pm .0100`），说明单次盲测存在一定顺风抽样波动，更应以 5 重划分统计为准（而在 5 重划分上各强基线非常接近）`[C001]`。
- **对比完整性与现实负载评估：**
  - **关键缺口（影响核心主张）：** (i) 缺少跨编排器/跨本地池（含同质池与更高 $K\ge 2$ 比例负载）测试 `[C004]`；(ii) 缺少 Dekoninck et al. 原生多级商业级联对照与 9B 受控热启动 RL/LoRA 对照 `[C003]`；(iii) 缺少计入提示词输入 token 的完整 Token 计费与高吞吐计算受限服务下的端到端验证 `[C004, C007]`；(iv) 缺少 Table 7 `DeOrch` 截断值、Table 1 `CR`/`Pre-Exec` 的 `n_stop` 与 Table 2 `Pre-Exec PCA-32` `[C006]`。
  - **可选扩展（非阻塞）：** 噪声奖励（LLM-as-a-judge）下的认证鲁棒性、中步（mid-step）残差编辑、以及端到端在线蒸馏巩固。
- **可复核性评价：** 实现细节披露非常详尽（Appendix F 提供精确 1-token 提示词模板、全部 34d/390d/15d/18d 特征列表、正则化网格、随机种子、6 位小数 $S_t$ 物理边界、UTC 调用窗口、内容过滤统计与 SHA-256 摘要）。主要限制为：(a) 匿名评审期未附带代码与日志压缩包；(b) 商业闭源模型未提供厂商版本号，存在外部时间漂移不可复现风险；(c) Table 7 5 重划分 $c_{\max}$ 与 `Graft v2` 21 格表缺失 `[C005, C006]`。

---

## 11. 多视角评审与综合意见 / Reviewer Perspectives And Synthesis

以下多视角综合由单一评审者在统一证据基础上从不同审稿透镜（方法/正确性、实证/评估、新颖性/定位、读者/可复核性）交叉检验形成，并非多个独立人类审稿人的投票或共识。

| View | Decisive basis / concern IDs | Stance | What would change it |
| --- | --- | --- | --- |
| **Best-supported assessment（最佳证据综合判断）** | 肯定反泄漏工程纪律、正交 1-token 同伴校验（$p<5\times 10^{-10}$）与严谨多轮认证（Thm. 1 / Cor. 1，200/200 拦截陷阱），但受限于 S1/5-重划分主路由优势大多不显著、13/18 输给 `Best Last-New`、ECE 矛盾、`Graft (Hybrid) = CR+2Peer` 及单池/计算受限敏感性 `[C001, C002, C003, C004]`。 | **Borderline Negative (5/10)** | 修正 ECE 错误并大幅校准主张至真实亮点 + 补齐跨池/跨编排器或强显著路由证据，可升至 6–7/10。 |
| **Strongest favorable reading（最强正向解读）** | 若将论文定位为“面向已部署 RL 编排器的安全无重训适配系统”（核心贡献为：① 零训练同池异构 1-token 校验作为即插即用插件稳定提升 `CR` 与多模型防退化；② 多轮随时有效 `BettingLowerCS` + `DC-ONS` 彻底杜绝静默降级；③ 透明诚实的反泄漏评测标杆），其工程与安全价值已接近 ICML 录用线。 | **Borderline Positive (6/10)** | 依赖前提：作者放弃“全面击败所有路由基线”的过强口径、修复 ECE 错误 `[C002]`，且审稿人接受单一 9B `Conductor` 三家族池的评估范围 `[C004]`。 |
| **Strongest critical reading（最强批判解读）** | 路由算法与 `Cascade Routing`（Dekoninck et al., 2025）高度同构（`Hybrid = CR+2Peer`），主平衡点 $\lambda=.01$ 输给无校验 `CR` 与简单 `Pre-Exec PCA-32`，Token 体制 5 重划分垫底，计算受限 $c_{\text{ver}}=.4492$ 下 2-Peer 失效，跨家族相对自校验在 AUROC 和 $\lambda=.01$ 上不显著且正文出现 ECE 减半硬伤，S4 第 3 轮在线认证无法晋升且全篇仅测一个编排器 `[C001, C002, C003, C004]`。 | **Weak Reject (4/10)** | 仅靠文字降格不足以完全消除该批评；需要跨编排器/多池实证、原生多级 `CR` 与热启动 RL 对照，以及修复 $\lambda\ge .01$/Token 短板的扎实新证据。 |

**综合决断逻辑：**
论文没有致命数学错误或数据泄漏（因此不应给 3 分及以下），也凭借反泄漏严谨性、真实正交同伴信号和 200/200 随时有效安全拦截明显好于典型的 4 分弱拒稿件。但在 **5 分（Borderline Negative）与 6 分（Borderline Positive）** 的关键分界线上，四个并存的实质短板——主前沿非显著且 13/18 输给 `Best Last-New` `[C001]`、Exp 4 明确的“ECE 减半”数值矛盾与选择性 $p$ 值表述 `[C002]`、与 `CR+2Peer` 恒等导致的算法增量偏薄 `[C003]`、以及单一编排器/三家族池与计算受限脆弱性 `[C004]`——共同决定了当前版本尚未达到 ICML 录用门槛，**综合评定为 5/10（Borderline Negative）**。

---

## 12. 维度评分与置信度 / Critical Reviewer Ratings

### Scorecard

| Dimension | Score (1-5) | Confidence (1-5) | Evidence basis | Deduction / score-change condition |
| :--- | :---: | :---: | :--- | :--- |
| Novelty / 新颖性 | 3 | 4 | §2–§4, Table 1 & 7, Appendix C/F `[C003]` | 扣分：冻结编排器演化的残差定位与同池 1-token 同伴校验组合有巧思，但路由层与 `Cascade Routing`（Dekoninck et al., 2025）高度重叠（`Hybrid = CR+2Peer 18d` 且 `Auto-Mode` 无显著增量），认证理论直接延伸 Waudby-Smith & Ramdas (2024)。升分条件：明确界定相对 `Cascade Routing` 的真实增量并证明在多级商业级联或跨编排器上具有不可替代机制价值。 |
| Soundness / 正确性 | 3 | 4 | §4, §5.6, Table 4, Appendix A & F `[C002, C003, C007]` | 扣分：四项理论证明本身严谨正确，但 §5.6“halving ECE to `.058–.060`”与 Table 4 直接矛盾、`Cascade Routing` 与 `DeOrch` 均为非原生简化实现、Token 定价忽略输入 token 且 `v2` 存在未裁剪 57k 外推与 Table 7 $c_{\max}$ 口径不清。升分条件：修正 ECE 矛盾与 Prop. 2/Token 记号，补做原生多级 `CR` 与受控 9B 热启动 RL/LoRA 对照。 |
| Evidence / 证据 | 3 | 4 | §5.2–§5.6, Tables 1–15 `[C001, C002, C004, C005]` | 扣分：反泄漏纪律优异且安全拦截扎实，但 S1 Hetero 相对强基线均不显著（$p=.079$–$.371$）、$\lambda=.01$ 落后于 `CR (T1+2)` 与 `Pre-Exec PCA-32`、13/18 输给 `Best Last-New`、5 重划分 Token 垫底且 Hetero 差 $\le 0.25\,\sigma$、跨家族相对自校验在 AUROC（$p\ge .286$）和 $\lambda=.01$ 不显著、全篇仅单编排器单池且计算受限 $c_{\text{ver}}=.4492$ 下优势瓦解。升分条件：校准核心主张，补足第二编排器/多池验证并在新独立盲测上确立稳健显著收益。 |
| Significance / 意义 | 3 | 4 | §1, §5.3–§5.6, Tables 1, 3, 7, 11, 15 `[C001, C004]` | 扣分：解决部署期编排器防退化演化的痛点重要，但实际增益高度受限于低批 RTT 体制（计算受限 $c_{\text{ver}}=.4492$ 下落后简单预执行基线）、严格依赖在线精确二值真值奖励 $R\in\{0,1\}$、760 题影子期效用折损 $-.0434$ 且 S4-R3 未能晋升（小效应需 2.1k–5.3k 标签）。升分条件：证明在更广服务成本、非精确代理奖励与多编排器场景下的净收益。 |
| Clarity / 清晰度 | 3 | 4 | §1, §5.3–§5.6, Tables 3–4, 7, 12, 15 `[C002, C006, C008]` | 扣分：整体动机与 Figure 1 清晰，但 §5.3–§5.6 过度电报式压缩并重度依赖 12 页附录，且存在多处局部界定缺失（Table 3 `Reg.(%)`、§5.6 `100%/88.5%` 对比对象、Table 7 $c_{\max}$、Appendix D `Hybrid` 归属、§1 误引 Table 13）。升分条件：修正上述歧义与矛盾，重构 §5 使核心证据自包含可读。 |
| Reproducibility / 可复核性 | 4 | 4 | §5.1, Appendix F Tables 14–15 `[C005, C006]` | 扣分：协议、提示词、特征、种子、边界与 SHA-256 审计非常详尽；仅扣 1 分于匿名期未附代码/日志、商业接口缺供应商权重修订号，以及缺失 `Graft v2` 21 格表与 Table 7 `c_max`/部分基线项。升分条件：补充匿名代码/离线评测日志包与缺失表项。 |
| Ethics / Limitations / 伦理与局限 | 4 | 4 | §6 (p. 8), Impact Statement (p. 9), Appendix F (p. 22) | 扣分：Limitations 与 Impact Statement 坦诚且覆盖核心风险（精确奖励依赖、升级后金丝雀监控、`v2` 陷阱泄漏、47 次内容过滤），表现良好；仅可简短补充跨供应商内容过滤差异对部署公平性与路由偏差的影响。 |

**Overall:** 5 | **Scholarly Confidence:** 4

**Recommendation:** borderline（Borderline Negative / 偏拒，ICML 1–10 分制下为 5 分）
**Verdict:** 论文在问题价值、反泄漏实验纪律、数学证明严谨性与防静默退化安全认证方面达到较高水准，但主前瞻基准与 5 重划分上相对强基线的路由优势大多统计不显著且多处落后于更简单的基线、Exp 4 存在“ECE 减半”明确数值矛盾、路由层相对 `Cascade Routing` 算法增量偏薄、且实证局限在单一 9B 编排器与低批 RTT 校验成本体制；只有当作者修正数值矛盾与过度主张，并补充跨编排器/多池及对等原生基线的稳健实证后，才可能改判为 6–7 分录用。

### Score-Change Conditions

| Change | Condition | Likely affected dimensions | Expected movement |
| --- | --- | --- | --- |
| Raise score | 修正 §5.6 “ECE 减半”矛盾与 §1 Table 13 归因；将摘要/引言主张诚实收窄至有强统计支撑的贡献（前缀保留 + 即插即用跨家族 1-token 校验 + 多轮随时有效防退化认证）；补齐 Table 1/2/7 缺失项与 `Graft v2` 21 格表，并对高密度 §5 做可读性重构 | Soundness, Clarity, Reproducibility | 有望上移至 6/10（Borderline Positive），但不保证自动过线 |
| Raise score | 在上述基础上，新增第二个冻结编排器或第二类本地池（含同质池或更高 $K\ge 2$ 比例任务）验证、补做原生多级商业 `Cascade Routing` 与 9B 热启动 RL/LoRA 对照，并在新独立盲测集上解决 $\lambda\ge .01$/Token 短板 | Evidence, Novelty, Significance | 若结果正面稳健，有望升至 7/10（Accept / Weak Accept） |
| Lower score | 若核查发现“ECE 减半”源于计算错误或实验管线存在未披露的选择性调优，或在新增编排器/同质本地池上 1-token 同伴校验失去正交性导致全面劣于 `Pre-Exec PCA-32` / `CR (T1+2)` | Soundness, Evidence, Significance | 可能下移至 4/10（Weak Reject） |
| No quick change | 在线认证对 $2.1$k–$5.3$k 精确二值真值标签的样本需求与无精确判题器开放任务泛化（属随时有效非参数界的信息论固有权衡） | Significance | 投稿截稿前短期内难以根本消除，需通过清晰的应用边界定位加以消化 |

---

## 13. 作者关键问题与改判条件 / Questions And Decision Conditions

1. **（实质纠错 / 对应 `[C002]`）关于“halving ECE to `.058–.060`”与跨家族显著性：** §5.6（p. 7）称同伴校验将 ECE 减半至 `.058–.060`，但 Table 4 报告的 `Tier1+2` `TS-ECE` 为 `.067`（仅降 10%–13%）且 `Fusion-SelfVerify` 达 `.056` 最低。请问“halving”所指的原始分母是什么？同时，请提供 Table 12 中 $\lambda=.002, \theta\in\{0,.02\}$ 的完整配对 $p$ 值，以及跨 $(\lambda, \theta)$ 网格做多重检验校正后的显著性结论。*改判条件：若为笔误/口径混用且作者据实修正并收窄自校验对比主张，可消除 Soundness 上的确定性事实扣分。*
2. **（实质定位与研究补充 / 对应 `[C001, C003]`）相对 `Cascade Routing` 的真实增量与多步 $\lambda=.01$ 表现：** 既然 `Graft (Hybrid)` 与 `CR+2Peer 18d` 完全恒等、且 `Auto-Mode` 相对 `CR+2Peer 18d` 在 S1（$p\ge .221$）与 5 重划分上并无显著优势，作者认为 §3.3 路由层相对 Dekoninck et al. (2025) 的不可替代算法贡献究竟是什么？如果允许 `Cascade Routing` 执行原生多级商业级联（如 `Base -> glm-5.3-flash -> glm-5.4`），对比格局如何变化？另外，为何在多步子集 $K\ge 2, \lambda=.01$（Table 9）上 `Graft (Cascade)`（`.5238`）与 `Hybrid`（`.5405`）均显著落后于 `CR (Tier1+2)`（`.5704`）和 `Last-glm-5.4`（`.5453`）？*改判条件：给出清晰机制解释、原生多级 `CR` 对照并重新校准方法定位，可显著改善 Novelty 与 Evidence。*
3. **（研究补充 / 对应 `[C003, C004]`）跨编排器、同质本地池与受控 9B 热启动 RL/LoRA 对照：** 1-token 同伴校验的正交收益高度依赖本地池恰好包含 3 个不同架构家族（`Devstral`/`Gemma`/`Qwen3`）。在同质本地池（例如同家族不同尺寸模型）或第二个编排器上，同伴校验的正交性（偏相关 $r$）与路由优势是否仍然成立？此外，对于开源权重 9B `Conductor`，给新 worker ID 施加简单 logit-bias 热启动后继续少量步数 RL（或离线 SFT/LoRA 微调）与 `Graft` 的成本-效用对比如何？*改判条件：哪怕在一个小规模受控对照上展示跨池边界与 9B 热启动 RL/LoRA 的真实权衡，即可大幅缓解单系统泛化顾虑。*
4. **（澄清与补充支撑 / 对应 `[C005, C006]`）Table 7 $c_{\max}$ 口径、缺失基线列项与 `Graft v2` 完整性：** Table 7 的 5 重划分 `Het. (.0302)` 与截断 $10.71$ 仅相差 `.0014`（远小于 S1 的 `.0147`），请问 5 重划分计算 `nAUACC` 时使用的确切 $c_{\max}$ 是多少？为何 Table 7 省略 `DeOrch CA Tuned` 的 `S1 Trunc.`、Table 1 省略 `CR`/`Pre-Exec` 的 `n_stop`、Table 2 省略 `Pre-Exec PCA-32`？同时请提供 `Graft v2` 的 5 重划分 21 格明细表，并说明若对 log-Ridge 施加合理上限裁剪且保留验证集陷阱门控，Token nAUACC 与 S3 陷阱率如何变化？*改判条件：补全表格并统一 $c_{\max}$ 口径可消除 Clarity 与 Reproducibility 疑虑。*
5. **（实用性澄清 / 对应 `[C004, C007]`）输入 token 计费与在线认证成本：** 若 Token 体制同时计入多步前缀传给商业模型的输入 token 成本，且运行于计算受限高吞吐服务（$c_{\text{ver}}\approx .38$–$.45$），`Graft` 相对 `Pre-Exec PCA-32` 与 `CR (T1+2)` 是否仍具正净收益？在缺乏精确程序化判题器（仅能使用带噪 LLM-as-a-judge）时，Theorem 1 的非退化保证会如何退化？*改判条件：提供带输入 token 的计费敏感性与噪声奖励边界讨论，可增强 Significance 说服力。*

---

## 14. 修改优先级与复审记录 / Action Priorities And Re-Review

| ID | Priority / severity | Required change | Why it matters | Status / version |
| --- | --- | --- | --- | --- |
| `[C002]` | **P0 / Major（必改硬伤）** | 核实并修正 §5.6“halving ECE to `.058–.060`”与 Table 4 的直接数值矛盾；补全 Table 12 缺失的 $\theta\in\{0,.02\}$ $p$ 值并做多重检验校正；在摘要与 §5.6 如实限定相对 `Fusion-SelfVerify` 的显著性范围；修正 §1 对 Table 13 执行期能力头的归因。 | 消除稿件中唯一的明确数值事实矛盾与选择性报告风险，直接恢复 Soundness 可信度。 | `unresolved` / ICML 2027 initial draft |
| `[C001]` | **P0 / Major（必改主张）** | 全面校准 Abstract、§1 与 §6 的结论强度，不再笼统宣称“全前沿击败所有基线”，而是如实聚焦于统计显著成立的区间（Equal 前沿、历史高 $\kappa$、即插即用同伴校验增益与安全认证），并深入诊断/改进 $K\ge 2, \lambda=.01$ 与 $\lambda\in[.005,.015]$ 验证选参方差。 | 消除强宣称与大量非显著 $p$ 值/13-of-18 败给 `Best Last-New` 之间的最大审稿人攻击面。 | `unresolved` / ICML 2027 initial draft |
| `[C003]` | **P1 / Major（核心对照）** | 清晰界定 §3.3 相对 `Cascade Routing`（Dekoninck et al., 2025）的实例化关系；补充原生多级商业级联 `Cascade Routing` 对照，以及 9B `Conductor` 上受控的 logit-bias 热启动 RL 或离线 SFT/LoRA 基线；在摘要和正文中明确 `DeOrch` 为终端匹配器适配。 | 确立清晰的方法定位与公平基线，避免被审稿人以“增量薄/稻草人对照”拒稿。 | `unresolved` / ICML 2027 initial draft |
| `[C004]` | **P1 / Major（泛化实证）** | 扩展至至少第二个冻结编排器或第二种本地池配置（如高多步占比或同质池）检验 1-token 同伴校验的适用边界；明确在计算受限高 $c_{\text{ver}}$ 下默认切换 `1-Peer`；补充计入输入 token 成本与噪声代理奖励下的认证讨论/敏感性测试。 | 突破“单一 9B 编排器 + 低批 RTT + 精确判题器”的窄范围限制，提升 ICML 层面意义。 | `unresolved` / ICML 2027 initial draft |
| `[C006]` | **P2 / Minor（表格补全）** | 统一并注明 Table 1 与 Table 7 的 `nAUACC` $c_{\max}$ 口径；补全 Table 7 `DeOrch` `S1 Trunc.`、Table 1 `CR`/`Pre-Exec` `n_stop`、Table 2 `Pre-Exec PCA-32`；在 Table 3 定义 `Reg.(%)` 并补充 Exp 2b 真实 $\Delta U$；明确 §5.6 `100%/88.5%` 对比对象与 Appendix D `Hybrid` 归属。 | 消除跨表核对障碍与局部口径缺失，提升可复核性。 | `unresolved` / ICML 2027 initial draft |
| `[C005]` | **P2 / Minor（诊断收口）** | 为 `Graft v2` 补附 5 重划分 21 格明细表，修复未裁剪 log-Ridge 57k 尾部外推与 OOF+Val 0.13% 陷阱泄漏，并在新独立盲测集验证或将其在 §1 中明确降格为事后诊断。 | 保持事前盲测协议的纯粹性并消除 `v2` 引入的新回归。 | `unresolved` / ICML 2027 initial draft |
| `[C007]` | **P3 / Minor（数学精修）** | 修正 Prop. 2 中随机本地步代价记号（$\mathbb{E}[C_{\text{loc}}(a_K)\mid X_{\text{pre}}]$）、Thm. 1 反演公式 $m\in(0,1]$ 边界，以及 Appendix F 中多轮 Token `Bypass` vs `Cascade` 跨度说明。 | 使理论表述与所有计费体制严丝合缝。 | `unresolved` / ICML 2027 initial draft |
| `[C008]` | **P3 / Minor（写作与排版）** | 解压 §5.3–§5.6 过度密集的斜杠数字文本以增强主文自包含可读性；修复 Appendix F 中 Table 15 截断 SHA-256 列表的浮动体布局；更新 `conductor` 参考文献的 ICLR 正式出处，并在正式投稿时切换 `icml2027.sty`。 | 改善审稿人阅读体验与最终投稿版面完成度。 | `unresolved` / ICML 2027 initial draft |
