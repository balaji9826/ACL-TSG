# ACL-TSG — Final Presentation Speaker Notes (NHCE 22CSE74 Phase-II)

- **Title:** Adaptive Conflict-Aware Logic-Guided Time-Series Generator (ACL-TSG)
- **Team:** Aaliya Khan (`1NH23CS005`), Balaji GS (`1NH23CS039`), B Dhanush (`1NH23CS052`), Aditya V Tiley (`1NH23CS017`)
- **Guide:** Ms. Bhavya R, Senior Assistant Professor, Department of CSE, New Horizon College of Engineering

---

## Slide 1: Title and Team Details
Good morning respected panel members and our guide Ms. Bhavya R. We present our 22CSE74 Project Phase-II work on ACL-TSG: Adaptive Conflict-Aware Logic-Guided Time-Series Generator, carried out in the Department of Computer Science and Engineering at New Horizon College of Engineering.

## Slide 2: Outline of the Presentation
This roadmap follows our department Phase-II evaluation rubric cleanly: first covering the domain problem, existing TimeGAN limitations, conflict-aware architecture, and projection algorithms; and second presenting verified Stage E multi-seed results, honest negative findings, conclusion, and references. We omit submission proof slides since formal IEEE, KSCST, or patent documents do not yet exist.

## Slide 3: Abstract
In summary, traditional synthetic data generators can break basic financial rules such as OHLCV ordering. To solve this, we built ACL-TSG on top of TimeGAN to check rule conflicts before training, apply logical guidance during training, and repair invalid values afterward inside an interactive web application. Testing on historical stock data showed that repair eliminated built-in OHLCV violations, while improvements in other statistical quality measures were limited.

## Slide 4: Introduction & Problem Statement
Synthetic financial bars must satisfy strict candlestick inequalities shown on the right: Low must stay below Open and Close, and High must cap them, with positive prices and nonnegative volume. Unconstrained TimeGAN violates these invariants and suffers both undertraining duplicate collapse and structural rank contraction.

## Slide 5: Motivation & Research Objectives
Our motivation stems from separating hard rule feasibility from synthetic statistical realism. Five concrete objectives map directly to codebase modules: conflict checking, return preprocessing, smooth-hinge loss, 15-partition projection, and Stage E statistical validation.

## Slide 6: Social Relevance, Applications & Scope
Practically, ACL-TSG helps financial research teams run reproducible offline experiments on CPU laptops without leaking sensitive series. Equally important is defining scope honestly: we support OHLCV scalar bounds with fixed weights, while adaptive Lagrange schedules, full SMT solving, and non-OHLCV energy telemetry stay outside scope.

## Slide 7: Literature Survey & Research Gap
Our literature survey builds directly on Yoon et al. NeurIPS 2019 and the MIT PyTorch 2 TimeGAN adaptation, alongside the public GOOG OHLCV and UCI energy datasets. Inspecting those baselines revealed four concrete gaps: missing rule conflict checks, non-stationary level scaling, conflated collapse types, and lack of multi-seed paired evidence.

## Slide 8: Existing System & Limitations
Before ACL-TSG, vanilla TimeGAN produced 14,196 violations in price-level Stage 1–9 runs. Furthermore, our Stage D and Phase 4.2–4.7 diagnostics proved two distinct issues: extreme 1-epoch amplitude collapse fixed by increasing budget to 5 epochs, and a deeper structural rank ceiling near 4.0 caused by two-moment diagonal loss matching.

## Slide 9: Proposed ACL-TSG System
Our proposed system preserves TimeGAN's baseline computation graph unchanged at weight zero while introducing three modular guardrails: a pre-training interval conflict gate, chronological return preprocessing with validation-selected smooth-hinge soft penalties, and deterministic 15-partition Euclidean repair.

## Slide 10: Complete System Architecture
The complete software spans three clean tiers: an offline Chart.js frontend served by FastAPI, a 31-route API backed by 8 SQLite tables with strict path-traversal and error sanitization, and the isolated timegan and acl_tsg Python modules.

## Slide 11: Design & Data Methodology
To ensure fair baseline comparison without data leakage, all scalers and close anchors come exclusively from the 70% training split. Candidate penalty weight selection touches only the 15% validation split, leaving the final 15% test split untouched until final evaluation.

## Slide 12: TimeGAN and Logical Loss
Here we show the exact joint generator objective alongside the C1 smooth-hinge penalty curve. Crucially, logical_loss_weight is zero by default so baseline parity is untouched, and any non-zero weight uses fixed discrete candidates rather than an adaptive primal-dual schedule.

## Slide 13: Conflict Detection and OHLCV Repair
Our conflict checker is a conservative interval propagator—not a general SMT solver—so any unsupported operator returns UNKNOWN instead of failing silently. For built-in OHLCV invariants, deterministic repair enumerates all 15 equality-block partitions of the four OHLC variables to guarantee globally optimal L2 feasibility.

## Slide 14: Implementation & Workbench UI
The live screenshots on this slide come directly from our verified local FastAPI server. Users can configure datasets, inspect conflicts, launch reproducible generation jobs, preview rows cleanly without browser freeze, download 9 JSON/CSV artifacts, and inspect multi-seed Stage E tables alongside Chart.js visualizations.

## Slide 15: Experimental Setup & Datasets
Every Baseline vs ACL-TSG comparison uses identical RNG initialization streams, chronological 70/15/15 splits, and CPU threading. Crucially, with N=5 paired seeds, one seed-run equals one independent sample, making inferential tests strictly exploratory.

## Slide 16: Results I — Fidelity & Diversity
Figure 1 shows per-seed results across all 5 seeds. Training for 5 epochs with hidden_dim 8 completely eliminates 1-epoch near-duplicate collapse (0% near-duplicates). However, ACL-TSG does not improve marginal W1 or cure TimeGAN's covariance rank contraction (~3.99 vs 19.94 real test).

## Slide 17: Results II — Rule Compliance, TSTR & Runtime
Figures 2 and 3 illustrate two key takeaways: first, deterministic repair eliminates every built-in violation for both Baseline and ACL-TSG while soft guidance reduces target soft volume breaches slightly on active seeds; second, downstream TSTR predictive utility remains unchanged while ACL-TSG adds roughly 6.9% per-fit training overhead.

## Slide 18: Results III — Robustness & Exploratory Statistics
Because N=5 pairs permit a minimum exact Wilcoxon p-value of 0.125 when a tie exists, none of our paired differences reach statistical significance. In Stage E5 robustness testing, validation reverted to baseline weight 0.0 in 5 out of 6 perturbations, showing sensitivity to raw share-unit volume penalties.

## Slide 19: Baseline Comparison, Limitations & Negative Findings
This table contrasts Vanilla TimeGAN against ACL-TSG side by side. The primary advantages of ACL-TSG are pre-training conflict gating, transparency, deterministic 100% OHLCV repair—which benefits baseline outputs equally—and modest soft-rule reductions, while statistical fidelity, rank, and TSTR utility show an honest null result.

## Slide 20: Conclusion, Future Scope & References
To conclude, ACL-TSG is a verified, reproducible research workbench passing all 129 automated tests. Our negative results chart a clear path forward: normalizing validation scores across scales, adding covariance/spectral diversity regularizers, and benchmarking multiple financial datasets on GPU.

## Slide 21: Thank You & Q&A
Thank you for your attention. Our team is ready for your questions and can run a live local demonstration on port 8000 following our demonstration guide.
