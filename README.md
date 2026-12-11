<p align="center">
  <img src="assets/graft-banner.png" alt="Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression" width="100%">
</p>

<h1 align="center">Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression</h1>

<p align="center">
  <a href="papers/icml2027/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF%20(ICML%202027%20Draft)-1B5E9E?style=flat-square" alt="Paper PDF"></a>
  <a href="#quickstart--offline-verification"><img src="https://img.shields.io/badge/Reproducibility-Offline%20CPU%20Verified-0E8A78?style=flat-square" alt="Offline CPU Verified"></a>
  <a href="#cryptographic-anti-leakage-protocol"><img src="https://img.shields.io/badge/Protocol-SHA--256%20Sealed-D96B27?style=flat-square" alt="SHA-256 Sealed"></a>
  <a href="#key-experimental-results"><img src="https://img.shields.io/badge/Trap%20Routing-0.00%25%20(200%2F200%20Blocked)-6C4AB6?style=flat-square" alt="Trap Routing 0.00%"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#method">Method</a> •
  <a href="#theoretical-guarantees">Theory</a> •
  <a href="#key-experimental-results">Results</a> •
  <a href="#repository-structure">Structure</a> •
  <a href="#quickstart--offline-verification">Quickstart</a> •
  <a href="#citation">Citation</a>
</p>

---

## Overview

Modern LLM reasoning scales along two fronts: stronger **frontier single models** released every few months, and **RL-trained multi-model orchestrators** (e.g., Conductor, Fugu) that coordinate heterogeneous workers via multi-step workflows. When the underlying model pool evolves—new frontier APIs arrive, prices shift, or endpoints silently degrade—these two fronts collide:

1. **Failure Mode 1 — Continued RL Selection Lock-in:** Appending a new worker ID and resuming GRPO suffers an $\Omega(1/\pi_0)$ softmax escape barrier (Prop. 1). Expanding a 7B Conductor over 50 GRPO updates (3,200 rollouts) adopts an added specialist in only **6.97%** of workflows (99% locked on one incumbent), while cost-aware Dr.GRPO on 9B burns 601 paid API calls in 12 updates before hitting rate limits.
2. **Failure Mode 2 — Pre-Execution Routing Blindness:** Freezing the orchestrator for a pre-execution router (static grafting, supervised cloning, or embedding matchers like DeOrch) avoids lock-in but commits without runtime error visibility. Flagship advantage heads achieve only `0.58–0.64` OOF AUROC; pre-execution matchers regress below `Base` at high cost ratios ($\kappa \ge 10$) and leak traffic to degraded trap endpoints.

**Graft** resolves both failures via **Freeze-and-Graft at Execution Time**: keep the trained multi-step orchestrator and local pool *frozen*, exploit zero-new-model **1-token cross-family peer verification** to detect local workflow failures at execution time, apply **cost-aware residual deferral** (`Keep` / `Bypass` / `Cascade`) over the terminal step, and guard every pool upgrade with an **anytime-valid sequential betting gate**.

---

## Method

```mermaid
flowchart LR
    X["Task x"] --> P["Frozen Orchestrator π_old<br/>(Preserves Multi-Step Prefix 1..K-1)"]
    X --> Pre["Pre-Exec EVOI Gate<br/>(Prop. 2 Sunk-Cost Rule)"]
    Pre -- "High Bypass Value" --> B["BYPASS Step K<br/>→ Specialist m*"]
    Pre -- "Run Local" --> L["Local Worker Pool W_old<br/>(Devstral-24B / Gemma-27B / Qwen3-32B)"]
    L --> T["Tier1+2 Telemetry (34d)<br/>+ 1-Token P(Yes) Non-Author Peer Check<br/>(c_ver = 0.0302 local calls)"]
    T --> D["Fold-Local Stacked Detector p̂_det<br/>+ Compact Capability Heads p̂_m"]
    D -- "g_m ≤ 0" --> K["KEEP Local Answer"]
    D -- "g_m* > 0" --> C["CASCADE Step K<br/>→ Specialist m*"]
    K & B & C --> G["Anytime-Valid Betting Gate<br/>(BettingLowerCS / DC-ONS-Betting)<br/>Shadow-then-Promote · FWER < δ"]
```

### Three Core Components

| Component | Mechanism | Key Property |
|---|---|---|
| **1. Zero-New-Model 1-Token Peer Check** | Fuses 34-dim local trajectory telemetry (`Tier1+2`) with 1-token prefill $\mathrm{P}(\text{Yes})/\mathrm{P}(\text{No})$ log-odds from *non-author* incumbent families via nested fold-local two-stage stacking. | Injects orthogonal error signal ($p < 5 \times 10^{-10}$, $r = 0.16\text{--}0.33$ vs.\ self-verify $0.43$) at median RTT cost **$c_{\text{ver}} = 0.0302$** local calls; lifts failure AUROC from **$0.7305 \to 0.7623\text{--}0.7688$** ($p \le 0.022$) and boosts Cascade Routing plug-and-play. |
| **2. Cost-Aware Residual Cascade Routing** | Extends `Keep` / `Bypass` / `Cascade` deferral to terminal-step adaptation over a frozen multi-step workflow under $U_\lambda = R - \lambda C$. Unified **`Auto-Mode`** locks $(\text{mode}, \theta, [w_L, w_H])$ on $\mathcal{D}_{\text{val}}$ ($n=200$). | Preserves multi-step prefixes ($+6.62$ pp prefix + $+0.35$ pp routing on $K \ge 2$); requires only 400 offline counterfactual probes and **zero RL retraining**. |
| **3. Anytime-Valid Non-Regression Gate** | Monitors paired utility gains $d_i = U_\lambda(x_i, g_t) - U_\lambda(x_i, \hat g_{t-1})$ over pre-committed physical bounds via `BettingLowerCS` ($\delta_t = \delta / (t(t+1))$) and disagreement-conditioned asymmetric ONS betting (`DC-ONS-Betting`). | Guarantees cross-round $\text{FWER} < \delta$ *regardless of detector misspecification*; skips duplicate shadow execution on identical paths and cuts 80%-power sample sizes by **12–31%** on skewed small-effect streams (5k-trial FWER $\le 2.54\%$). |

---

## Theoretical Guarantees

All proofs are provided in Appendix A of [papers/icml2027/main.pdf](papers/icml2027/main.pdf):

- **Proposition 1 (Selection Lock-in under Tabular Policy Gradient):** Under unclipped group-averaged GRPO near a converged incumbent equilibrium, $\frac{\mathrm{d}\pi(D)}{\mathrm{d}s} \le 2\eta q_{\max} A_{\max}\pi(D)^2(1-\pi(D))$, yielding an escape barrier $s_{\text{escape}} = \Omega\big((\eta q_{\max} A_{\max}\pi_0(D))^{-1}\big)$.
- **Proposition 2 (Execution-Time VOI and Sunk-Cost Boundary):** Exact decomposition $V_{\text{casc}}^\star(x) - V_{\text{pre}}^\star(x) = \mathrm{EVOI}(Z_{\text{exec}}\mid X_{\text{pre}}) - \lambda c_{\text{ver}}^{\text{tot}} - \delta_{\text{loc}}(x)$ with $\delta_{\text{loc}}(x) \in [0, \lambda \bar c_{\text{loc}}(x)]$, characterizing when `Cascade` dominates pre-execution routing and when `Bypass`/`Keep` dominates `Cascade`.
- **Theorem 1 (Anytime-Valid Multi-Round Non-Regression):** Under pre-committed spans $S_t = 1 + \lambda\Delta C_{\max, t}$ and $\delta_t = \delta/(t(t+1))$, promoting $\hat g_t \leftarrow g_t$ iff $M_{t,n}(\tfrac{1}{2}) \ge 1/\delta_t$ enforces $\Pr[\exists\, t \le T : \text{regression promoted}] < \delta$ without calibration assumptions.
- **Corollary 1 (Disagreement-Conditioned Asymmetric ONS Betting):** Restricting ONS wealth updates to disagreement events $E_{t,i}$ over pre-committed asymmetric bounds $[L_t, U_t]$ preserves cross-round $\text{FWER} < \delta$ and admits monotone lower-bound inversion on $\mathbb{E}[d_{t,i}\mid E_{t,i}]$.

---

## Key Experimental Results

Evaluated across four programmatic domains (**TACO**, **MuSiQue**, **DAPO**, **LogiQA**) on a **SHA-256-sealed 1,360-task prospective panel** (400 train / 200 val / 760 blind; 0 ID/NFKC overlap with training/historical tasks), **5 independent stratified resplits**, and a **5-seed 985-task historical benchmark**.

### 1. Sealed Prospective 760-Task Blind Evaluation (Exp 1, S1, $c_{\text{ver}} = 0.0302$)

| Method | $\lambda = 0.002$ Acc (%) | $\lambda = 0.002$ Cost | $\lambda = 0.002$ $U$ | $\lambda = 0.01$ Acc (%) | $\lambda = 0.01$ Cost | $\lambda = 0.01$ $U$ | $n_{\text{stop}}$ | Hetero nAUACC | Equal nAUACC | Token nAUACC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (3 frozen local models) | 52.63 | 1.76 | 0.5228 | 52.63 | 1.76 | 0.5087 | — | 0.5263 | 0.5263 | 0.5263 |
| Single-`glm-5.4` (Best Single) | 65.66 | 10.00 | 0.6366 | 65.66 | 10.00 | 0.5566 | — | 0.6180 | 0.6102 | 0.6437 |
| Best Last-New (val-switched) | 66.71 | 10.71 | 0.6457 | 66.71 | 10.71 | 0.5600 | No | 0.6414 | 0.6055 | **0.6578** |
| Pre-Exec PCA-32 L2-LogReg | 64.47 | 8.74 | 0.6273 | 64.47 | 6.61 | 0.5787 | — | 0.6383 | 0.6076 | 0.6525 |
| Cascade Routing (`Tier1+2`) | 62.37 | 7.13 | 0.6094 | 64.87 | 6.38 | **0.5849** | — | 0.6342 | 0.6110 | 0.6249 |
| DeOrch-Multi (Cost-Aware Tuned) | 66.58 | 10.48 | 0.6448 | 61.97 | 6.21 | 0.5577 | 749 | 0.6416 | 0.5975 | 0.6506 |
| **Graft (Auto-Mode, Alg. 1)** | **67.37** | 8.49 | **0.6567** | 61.97 | 4.49 | 0.5748 | **353** | **0.6471** | 0.6195 | 0.6517 |
| Graft (Cascade) | **67.37** | 8.49 | **0.6567** | 60.92 | 4.23 | 0.5670 | 508 | 0.6460 | **0.6202** | 0.6511 |
| Graft (Hybrid) [= `CR+2Peer 18d`] | 65.79 | 8.48 | 0.6409 | 62.76 | 4.81 | 0.5795 | 418 | 0.6410 | 0.6186 | 0.6468 |
| Graft (Shadow-then-Promote, serv./tot.) | 65.53 | 7.62 / 8.49 | 0.6400 / 0.6383 | 57.63 | 3.18 / 4.49 | 0.5445 / 0.5314 | **353** | 0.6330 | 0.6139 | 0.6406 |

- **Equal-pricing frontier gains:** Statistically significant vs.\ `DeOrch` ($p = 0.002$), `Best Last-New` ($p = 0.016$), and `Pre-Exec PCA-32 L2/Ridge` ($p = 0.038 / 0.032$).
- **Multi-step prefix preservation ($K \ge 2$):** `+6.97 pp` over `Single-glm-5.4` decomposes into **`+6.62 pp`** prefix preservation + **`+0.35 pp`** routing at `-15.1% / -20.7%` cost vs.\ `Single` / `Last-glm-5.4`.

### 2. Multi-Split Stability & Historical 5-Seed Benchmark

- **5-Seed Historical 985-Task Benchmark (`glm-5.3-flash`, Table 2):** `Graft (Cascade)` beats **all 8 DeOrch variants**, `CR (Tier1+2)`, and matched `CR+2P (18d)` on **5/5** $(\lambda, \kappa)$ cells (nAUACC `0.5461` vs.\ DeOrch $\le 0.5413$); at $\kappa \in \{10, 20\}$, all 8 DeOrch variants regress below `Base` while Graft gains `+0.021`.
- **5 Independent Stratified Resplits (Tables 7–8):** Across the 14 fixed-tariff cells (Hetero + Equal), `Graft v1 (Auto)` beats `Best Last-New`, `DeOrch CA`, `Pre-Exec PCA-32`, and `CR (Tier1+2)` in **12/14** cells each, ranking **#1 at primary $\lambda = 0.01$** on both Hetero (`0.5637`) and Equal (`0.5878`). Post-lock `Graft v2` (`Len-Pred` + 14d EVOI + native `Bypass` + `Orthogonal-1Peer`) stays strictly above `Base` in **15/15** high-$\lambda$ Token seed-cells (0 `KEEP` fallbacks; Token nAUACC `0.5952 → 0.6121 ± 0.0086`).

### 3. Safety: Trap Defense, Silent Degradation & Sequential S4 (Exp 2–3)

| Audit | Graft (`+BCS`) | DeOrch (`CA Tuned + BCS`) |
|---|---|---|
| **S2 / S3 Static Trap Routing** ($\kappa_{\text{trap}} \in \{1, 4\}$) | **0.00% / 0.00%** | 0.66%–13.55% (S2) / 1.45%–3.03% (S3) |
| **Exp 2b Silent-Degradation Traps Blocked** (4 regimes $\times$ 200 perms) | **200/200 blocked (0/200 passed)** | 200/200 blocked (0/200 passed) |
| **Exp 2b Clean Streams Certified** (`flash`/`glm-5.4` $\times \lambda \in \{.005, .01\}$) | **200/200 on all 4 streams** (med. 104–203) | 200 / 193 / 200 / **33 of 200 (16.5%)** on `glm-5.4 λ=.01` |
| **Exp 3 Sequential S4** (`Base → +flash → +trap → +5.4/ds`) | **R1 PASS (145/160) · R2 BLK · R3 HOLD** | — |
| **5,000-Trial 3-Round Null FWER & `DC-ONS` Power** | **FWER $\le 2.54\% < 5\%$**, **12–31% fewer** 80%-power samples | — |

---

## Repository Structure

```text
.
├── assets/
│   └── graft-banner.png                                 # Repository cover banner
├── papers/
│   └── icml2027/                                        # ICML 2027 manuscript source & compiled PDF
│       ├── main.tex / main.pdf / references.bib
│       ├── sections/                                    # §1–§6 + Appendix A–F
│       ├── figures/                                     # TikZ/PGFPlots vector figures (Figs. 1–4)
│       └── ccfa-review-reports/                         # Blind review archives (R1–R5)
├── src/fugu_ultra_repro/graft/                          # Core Graft library (features, residual, certify, rl)
├── graft_logiqa/                                        # LogiQA pool-expansion suite & certification tests
├── exp1_7b/                                             # 7B orchestrator training & held-out evaluation
├── pure_grpo_base/                                      # Pure GRPO & trajectory-diversity patches
└── 11-27-Graft主实验报告/                               # Experiment reports, code audits & SHA-256 receipts
    ├── 12-02-前瞻1360论文主实验/                         # Sealed 1,360-task prospective panel & blind results
    ├── 12-03-ICML审稿补强/                               # Phase 1 controlled baselines (CR, PCA-32, Holm)
    ├── 12-10-零GPU方法升级与验证/                        # Phase 2-CPU (DC-ONS-Betting, 5 resplits, Graft v2, RLPR)
    └── 12-10-存储优化审计/                               # Remote storage audit & cleanup receipts
```

---

## Quickstart & Offline Verification

### 1. Run Offline CPU Unit Tests (Zero GPU, Zero API Calls)

> Requires Python 3.10+ (`numpy`, `scipy`, `sympy`, `pylatexenc` for `test_phase2.py`; standard library only for `verify_results.py`).

```bash
# Phase 2-CPU sequential certification, DC-ONS invariants, routing & RLPR tests (13 tests)
cd 11-27-Graft主实验报告/12-10-零GPU方法升级与验证
CUDA_VISIBLE_DEVICES="" python3 -B -m unittest -v test_phase2.py

# Verify archived SHA-256 receipts and offline summaries
CUDA_VISIBLE_DEVICES="" python3 -B verify_results.py

# LogiQA certification & protocol alignment unit tests
cd ../../graft_logiqa
CUDA_VISIBLE_DEVICES="" python3 -B -m unittest -v test_certification.py test_protocol.py
```

### 2. Compile the ICML 2027 Manuscript

```bash
cd papers/icml2027
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The manuscript compiles cleanly with an unmodified ICML style (`icml2026.sty`), strict 8-page main body, and `0 Overfull \hbox`.

---

## Cryptographic Anti-Leakage Protocol

All prospective splits, policy locks, and blind evaluations were executed inside isolated offline Linux network namespaces (`unshare --net`) and sealed with SHA-256 receipts (Appendix F of [main.pdf](papers/icml2027/main.pdf)):

- **1,360-Task Panel Manifest (0 overlap):** `d95a21ef99f28dad94ac7153af70561304420aeeb0f36da749b9146cc737b896`
- **Adaptation Policy Lock (400 train + 200 val):** `689f160f855cfa1bda517ef2b5539e7ed4babbfd31792dfa6516f034c030bb48`
- **One-Shot Sealed Blind Evaluation (760 blind):** `bbc993fa75c84c9937b0865764a429c84d6b3c65b8258e4b83174444d1ceb6ed`

---

## Citation

If you find **Graft** useful in your research, please consider citing:

```bibtex
@article{graft2027,
  title   = {Graft: Adapting Trained LLM Orchestrators to Evolving Model Pools without Regression},
  author  = {Anonymous Authors},
  journal = {arXiv preprint (ICML 2027 Submission)},
  year    = {2027}
}
```
