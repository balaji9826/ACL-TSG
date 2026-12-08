# ACL-TSG Phase 4.4 — Joint Training Objective Ablation Design

**Status: design only.** This document audits the current `timegan.py` implementation and the corrected Phase 4.3 report, then specifies a paired-seed ablation. No source, test, dataset, configuration, or existing experiment output was changed. No model was trained, and no held-out test rows were loaded.

## 1. Recommendation

**GO for implementation after approval of this design.** The experiment should use the exact existing coefficients and change terms only through explicit zero/one masks. It must add term-specific gradient diagnostics, because Phase 4.3 recorded total Generator/Supervisor/Embedder/Recovery/Discriminator gradient norms but did not record gradients attributable to each loss component.

Phase 4.3 establishes two distinct observations:

1. Output diversity is already low at the initial untrained checkpoint, so joint-loss ablations cannot explain or remove the entire initial deficit.
2. Generator projected-state effective rank decreases in all three seeds during joint training, from 4.65–5.44 after Supervisor pretraining to 1.35–1.44 at epoch 10. The ablation should estimate which joint terms contribute to this *additional* contraction.

The Phase 4.3 study used 2,579 chronological training rows, 553 validation rows, 2,572 length-8 training windows, seeds 17/42/73, 10 epochs per phase, batch size 128, hidden dimension 4, Adam at 0.001, CPU and one Torch thread. Its corrected output directory is `results/phase43_training_stage_diversity_20261203_201257_689645/`. The report finds final generated output rank 1.28–1.92 versus 16.87 for training chunks and 12.55 for validation chunks; mean within-sequence Close-return standard deviation is 0.0233 of training SD across seeds. These are the reference observations, not claims about the causes.

## 2. Exact joint-objective audit

### Notation and helper losses

For a training batch `x` and uniform noise `z`, the code computes:

```text
h       = Embedder(x)
e_hat   = Generator(z)
h_hat   = Supervisor(e_hat)
h_sup   = Supervisor(h)
x_hat   = Recovery(h_hat)
x_tilde = Recovery(h)
```

Let `D(v)` denote the Discriminator logits for latent sequence `v`. The implementation uses `BCEWithLogitsLoss` with full-tensor mean reduction and `MSELoss` with mean reduction.

The shared helper definitions are:

```text
L_rec(x, x_tilde) = 10 * sqrt(MSE(x_tilde, x))
L_sup(h, h_sup)    = MSE(h_sup[:, :-1, :], h[:, 1:, :])
```

There is no detach on `h`, `h_sup`, `e_hat`, or `x_hat`. Gradients can therefore flow through inputs that are not in the optimizer being stepped. Only parameters in that optimizer are updated; accumulated gradients on other modules are cleared before those modules' next optimizer step.

### Generator/Supervisor optimizer step

The exact active terms are:

```text
L_adv_sup = BCEWithLogits(D(h_hat), 1)
L_adv_raw = BCEWithLogits(D(e_hat), 1)
L_sup_G   = MSE(h_sup[:, :-1, :], h[:, 1:, :])
L_std     = mean_{time,feature} | sqrt(std_batch(x_hat)) - sqrt(std_batch(x)) |
L_mean    = mean_{time,feature} | mean_batch(x_hat) - mean_batch(x) |

L_G = L_adv_sup + L_adv_raw + 100 * sqrt(L_sup_G)
     + 100 * L_std + 100 * L_mean
```

`torch.std(..., dim=0)` uses PyTorch's default sample correction (correction 1). Thus `L_std` compares the square roots of sample standard deviations, not variances. `L_mean` and `L_std` are calculated at each batch time position and feature; they do not match the full sequence covariance. The fixed coefficient for each moment term is 100, and the supervised MSE is passed through a square root before its coefficient 100.

| Term | Forward path / gradients generated | Parameters stepped by `optimizer_g` |
|---|---|---|
| `L_adv_sup` | `D(S(G(z)))`; gradients reach Discriminator, Supervisor, Generator | Generator and Supervisor only; Discriminator is not stepped here |
| `L_adv_raw` | `D(G(z))`; gradients reach Discriminator and Generator | Generator only among this path's trainable modules |
| `100*sqrt(L_sup_G)` | `S(E(x))` against the next-step `E(x)` target; gradients reach Supervisor and Embedder; Generator is not on this path | Supervisor; Generator has no gradient from this term |
| `100*L_std` | `R(S(G(z)))` compared with `x`; gradients reach Recovery, Supervisor, Generator | Generator and Supervisor; Recovery is not in `optimizer_g` |
| `100*L_mean` | Same generated-data path as `L_std` | Generator and Supervisor; Recovery is not in `optimizer_g` |

`optimizer_g` contains Generator and Supervisor parameters. Each joint batch calls `optimizer_g.zero_grad()`, backpropagates the complete `L_G`, then steps this optimizer. The Discriminator and Recovery may receive gradients from some terms, but they are not updated by this step. Embedder can receive gradient through the non-detached supervised target; that gradient is not stepped and is cleared by `optimizer_e.zero_grad()` before the Embedder/Recovery update.

### Embedder/Recovery optimizer step

Immediately after each Generator/Supervisor update, the code recomputes `h`, `h_sup`, and `x_tilde`, then uses:

```text
L_E_joint = L_rec(x, x_tilde) + 0.1 * L_sup(h, h_sup)
```

The reconstruction term gives gradients to Embedder and Recovery. The `0.1*L_sup` term gives gradients to Embedder and Supervisor, but `optimizer_e` contains only Embedder and Recovery; Supervisor is not updated on this step. The next Generator/Supervisor update clears its own optimizer gradients. The joint autoencoder optimizer steps twice per batch in each joint epoch because the outer Generator loop runs twice.

### Discriminator terms and gradient routes

| Term | Mathematical term | Parameters receiving gradients | Parameters stepped |
|---|---|---|---|
| `L_D_real` | `BCEWithLogits(D(E(x)), 1)` | Discriminator and Embedder | Discriminator only |
| `L_D_sup` | `BCEWithLogits(D(S(G(z))), 0)` | Discriminator, Supervisor and Generator | Discriminator only |
| `L_D_raw` | `BCEWithLogits(D(G(z)), 0)` | Discriminator and Generator | Discriminator only |

The two fake branches are the Discriminator counterparts of `L_adv_sup` and `L_adv_raw`. The Discriminator is updated once per shuffled batch only if the *sum* `L_D` exceeds 0.15; the update decision is not made separately for each term. Any generated gradients on E/G/S during this phase do not update those modules and are cleared before their next optimizer steps.

### Discriminator optimizer step

For `h=Embedder(x)`, `e_hat=Generator(z)`, and `h_hat=Supervisor(e_hat)`, the exact loss is:

```text
L_D_real = BCEWithLogits(D(h), 1)
L_D_sup  = BCEWithLogits(D(h_hat), 0)
L_D_raw  = BCEWithLogits(D(e_hat), 0)
L_D      = L_D_real + L_D_sup + L_D_raw
```

All coefficients are one (`gamma=1`). Gradients can flow into Embedder/Generator/Supervisor through these forwards, but `optimizer_d` steps only Discriminator. The code steps Discriminator only when `L_D > 0.15`. Phase 4.3 recorded 21/21 Discriminator updates per epoch for all three seeds; the threshold and actual update count must be retained and reported for every Phase 4.4 arm.

### Phase boundaries and update schedule

The requested ablation concerns the third phase only. The first two phases must remain unchanged in all arms:

| Phase | Loss and update | Settings at Phase 4.3 | Updates per epoch |
|---|---|---|---:|
| Embedder/Recovery pretraining | `10*sqrt(MSE(Recovery(Embedder(x)),x))`; `optimizer_e` updates Embedder and Recovery | 10 epochs; 2,572 windows; batch 128 | 21 E/R steps |
| Supervisor pretraining | `MSE(S(E(x))[:, :-1], E(x)[:, 1:])`; `optimizer_g` is called, but only Supervisor has gradients | 10 epochs; same data/batches | 21 Supervisor steps; Generator has no gradient |
| Joint phase | Two shuffled passes for Generator/Supervisor and Embedder/Recovery, then one shuffled Discriminator pass | 10 epochs; Adam 0.001 | 42 G/S steps; 42 E/R steps; up to 21 D steps |

With 2,572 windows and batch size 128, each shuffled pass has 21 batches. Each joint epoch draws three full noise tensors (`torch.rand(data_train.shape)`): one for each of the two Generator passes and one for the Discriminator pass. Every ablation must keep those draws and DataLoader iterations in the same order, including the no-adversarial arm, so subsequent random noise and shuffles stay paired.

The default `logical_loss_weight` is zero, so the ACL logical loss is not evaluated. No ACF or other temporal loss is part of the audited objective. The optional Phase 4.3 observer records diagnostics; it does not change the objective.

## 3. Ablation matrix

Use the original coefficients without renormalizing the surviving terms. A term is either active at its original coefficient or omitted. The matrix includes one-sided adversarial removals to locate which side of a pathway matters, plus paired-path removals to preserve a more interpretable adversarial game.

| Arm | Change from original joint objective | Purpose and interpretation |
|---|---|---|
| A00 | Original objective, all terms active | Reference arm |
| A01 | Remove `L_adv_sup` from `L_G`; keep all `L_D` terms | Generator-side supervised-latent adversarial term only; deliberately mismatched game because D still trains on this fake path |
| A02 | Remove `L_adv_raw` from `L_G`; keep all `L_D` terms | Generator-side raw-latent adversarial term only; deliberately mismatched game |
| A03 | Remove `L_D_sup`; keep both Generator adversarial terms | Discriminator-side supervised-latent fake term only; deliberately mismatched game |
| A04 | Remove `L_D_raw`; keep both Generator adversarial terms | Discriminator-side raw-latent fake term only; deliberately mismatched game |
| A05 | Remove `L_adv_sup` and paired `L_D_sup` | Disable the `D(S(G(z)))` adversarial pathway as a matched pair; retain real and raw-fake D terms and the raw-fake G term |
| A06 | Remove `L_adv_raw` and paired `L_D_raw` | Disable the `D(G(z))` adversarial pathway as a matched pair; retain real and supervised-fake D terms and the supervised-fake G term |
| A07 | Remove both Generator adversarial terms; skip Discriminator backward/step | No-adversarial joint arm. Do not retain a `D_real`-only objective, which would train D to call every input real |
| A08 | Remove `100*sqrt(L_sup_G)` from `L_G`; keep `0.1*L_sup` in E/R update | Isolate Generator/Supervisor objective's temporal term |
| A09 | Remove `100*L_std` only | Isolate the existing standard-deviation matching term |
| A10 | Remove `100*L_mean` only | Isolate the existing mean matching term |
| A11 | Remove both moment terms | Interaction/reference for A09 and A10; tests whether one term's effect depends on the other |
| A12 | Remove `L_rec` from `L_E_joint`; retain `0.1*L_sup` | Recovery receives no joint E/R optimizer gradient from this update; this is a procedure-changing mechanistic arm |
| A13 | Remove `0.1*L_sup` from `L_E_joint`; retain `L_rec` | Isolate the E/R update's supervised term |
| A14 | Remove both `100*sqrt(L_sup_G)` and `0.1*L_sup` in joint training | Interaction arm for the two differently weighted supervision paths; Supervisor pretraining remains intact |

This is 15 arms total, including the original. Do not remove `L_D_real` in the primary matrix: without a real-positive term, fake-negative BCE alone gives the Discriminator no real/fake boundary and its optimum is degenerate. A D-real-only arm is likewise not valid, so A07 disables D updates rather than using D-real-only training.

The one-sided arms A01–A04 are intentionally asymmetric and should be labeled **mechanistic, objective-mismatch ablations**. They can identify sensitivity to a single side of a loss path but are not alternative TimeGAN configurations. The paired arms A05–A07 are the more interpretable tests of adversarial-path contributions. A12 changes the joint training of Recovery; none of these arms should be described as a valid baseline TimeGAN model or as an improved generator.

## 4. Gradient-scale calibration and diagnostics

Phase 4.3 saved scalar values for Generator adversarial, supervised and moment terms, plus total module gradient norms. It did **not** save the gradient norm attributable to each component. Therefore, do not infer that a component dominates training from its loss scalar or from the total gradient norm.

Before the ablation runs, add a diagnostic-only gradient decomposition on fixed training batches at joint epochs 1, 2, 5 and 10 (or equivalent checkpoint states). For each active and ablated component, compute its gradient on the parameters actually stepped by that optimizer:

```text
g_i = autograd.grad(weighted_component_i, optimizer_parameter_group,
                    retain_graph=True, allow_unused=True)
norm_i = sqrt(sum_p ||g_i[p]||_2^2)
cos_i,total = <g_i, g_total> / (||g_i|| * ||g_total||)
```

Use the original applied weights in `weighted_component_i`: 1 for each adversarial term; `100*sqrt(L_sup_G)`; `100*L_std`; `100*L_mean`; `10*sqrt(MSE)`; `0.1*L_sup`; and 1 for each Discriminator BCE. Record raw scalar component values and weighted scalar values too. Record norms by update group (G/S, E/R, D); if an individual module is not reached by a term, mark its norm `null`, not zero. The cosine matters because component gradients can oppose or reinforce one another.

Run these probes only on a small pre-registered set of representative batches per epoch/checkpoint, not every batch. `autograd.grad` must not populate or alter `.grad`, optimizer state, parameters, or RNG state; a parity test is required. Apply the same diagnostic workload to A00 and every ablation so runtime and observation do not depend on arm. Keep ordinary total-loss gradients and update-aligned module norms for every training batch or epoch as in Phase 4.3.

## 5. Fixed-input and paired-seed protocol

### Shared training trajectory

- Use seeds 17, 42 and 73 as paired blocks. Start each arm from the same seed before model construction and use the Phase 4.3 settings: 10 epochs per phase, GRU, hidden 4, configured layers 2, length 8, batch 128, Adam 0.001, CPU, one Torch thread.
- Reuse exactly the 2,579 training rows and 553 validation rows. Reuse the Phase 4.1/4.3 training-only MinMax return scaler and the same 2,572 overlapping stride-1 training windows. Validation is never included in the fitting DataLoader or scaler fit.
- Run each arm from the same seed through the unchanged Embedder/Recovery and Supervisor pretraining. For a given seed, initial and post-pretraining checkpoints must match exactly across arms before their joint objectives diverge. This directly checks that the ablations do not contaminate the common starting state.
- In the joint phase, preserve all three `torch.rand` tensor draws, shuffled DataLoader creation, sampler iteration count, batch size, and order. Even A07 must construct and exhaust the Discriminator loader so the RNG stream remains matched, while skipping only D forward/backward/optimizer updates.
- Save a hash per training noise tensor and per batch's `(x,z)` payload. The same seed must produce the same hash sequence in all arms. Also save Python, NumPy, and Torch RNG states at the end of each phase. Fail the paired comparison if batch/noise hashes differ unexpectedly.
- The model has no dropout or batch-normalization layers. Still verify exact parameter, optimizer, history and RNG parity for A00 when the ablation/diagnostic machinery is present but all masks are enabled.

### Fixed inference inputs

For each seed create once, using private local RNGs, and store:

- `noise_bank_A` and independent `noise_bank_B`, each `(546, 8, 5)`; use the same saved bank at every checkpoint and in every arm.
- One 546-value initial-Close anchor vector per bank sampled only from the 2,579 training Close values. Reuse it at every checkpoint/arm.
- The fixed Recovery latent probe `(546, 8, 4)` and the same 546 training-window Embedder probe used in Phase 4.3.

Do not call `TimeGAN.transform()` during checkpoint capture; it draws from global Torch RNG. Use private saved noise tensors and deterministic inference, then assert global RNG state and training/eval mode are restored. Save both model-scaled outputs and inverse-scaled raw OHLCV arrays. Do not project/repair before primary measurements.

Identical bank A inputs across checkpoints/arms make changes in bank A outputs attributable to changed parameters, conditional on the paired training trajectory. Bank A versus independent bank B measures sensitivity to a different noise draw at the same checkpoint. Do not pair sequence `i` in A against sequence `i` in B as a matched observation; their noise draws are independent.

## 6. Measurements and analysis

Use the corrected Phase 4.3 definitions and training-only statistics for every arm/checkpoint. Generate the same 546 sequences per bank at initial, post Embedder/Recovery, post Supervisor, and joint epochs 1, 2, 5 and 10/final.

### Diversity and temporal statistics

- **Cross-sequence distances:** convert each generated length-8 raw OHLCV sequence into seven within-sequence transition vectors; standardize the five transition features using training-only mean/std; flatten to 35 coordinates. Report all pairwise and nearest-neighbor Euclidean RMS distances, exact unique count, and near-neighbor percentages at 0.005, 0.01, 0.02 and 0.05.
- **Cross-sequence rank/variance:** covariance entropy effective rank across flattened sequences; seven-position-by-five-feature variance table; eigenvalue spectrum. Mark zero pooled variance `UNDEFINED`.
- **Within-sequence Close variation:** per-sequence Close-return SD and ratio to the training Close-return SD; position-wise mean/variance; rolling population SD over five-transition windows.
- **Temporal covariance:** for each sequence standardize the 7×5 transitions with training-only feature mean/std, center each feature across the seven positions, and calculate `C_time = Z Zᵀ / 5`. Report per-sequence entropy effective rank, covariance/eigenvalues and mean matrix; use the same `1e-12` variance tolerance and explicit undefined status as Phase 4.3.
- **ACF lags 1–5:** pool only within-sequence Close-return pairs, center left and right pooled vectors separately, and report covariance/variance diagnostics and pair counts. Per bank counts are `546*(7-lag)`: 3,276; 2,730; 2,184; 1,638; 1,092. No generated boundary pair is allowed.
- **Internal representations:** Generator recurrent and projected states, Supervisor recurrent and projected states, Recovery recurrent and recovered scaled output, the fixed Recovery latent probe, and Recovery(Embedder(training-window probe)). Save per-position/per-dimension variance, within/cross-bank distance distributions, covariance spectra and effective ranks. Compare both raw variance and rank; a high rank at negligible variance is not useful variation.

### Feasibility, fidelity and predictive utility

- Evaluate raw generated OHLCV with the existing ACL validator at every checkpoint. Report invalid rows and per-rule counts before any repair. Feasibility is not a substitute for fidelity.
- Compare generated source-unit OHLCV levels and within-sequence return features to both real training and validation chunks using the existing Wasserstein-1 and KS distance helpers. Keep the 7×5 transition definition and source feature order fixed. Do not compute metrics over concatenated generated sequence boundaries.
- Report return and level cross-feature correlation matrices and mean absolute off-diagonal correlation differences; report five-lag autocorrelation and rolling-volatility distributions using the shared estimators.
- Predictive utility: use the existing fixed Ridge one-step evaluator (`alpha=1`, context 3) with TSTR trained on generated transition groups and evaluated only on the 69 disjoint real validation chunks. Include a TRTR real-training-to-validation reference and a zero-transition reference. Fit input/target scalers on each training source only. Report MAE, RMSE, normalized RMSE and R². This is a validation diagnostic, not final test utility; do not tune the arm on validation.
- Keep the same output count, anchor policy, evaluator, feature order and scaling policy across every arm and checkpoint. Report arm-wise sample sizes.

### Primary comparisons and interpretation

Pre-register the primary contrast as each arm's paired-seed change from post-Supervisor to joint epoch 10 in:

1. Generator projected-state effective rank.
2. Generated flattened-sequence rank and nearest-neighbor rate at 0.01.
3. Within-sequence Close-return SD/train-SD ratio and temporal covariance rank.

Use cross-seed distributions and show all three seed-level contrasts. Treat 148,785 pair distances within one bank as descriptive distances, not 148,785 independent statistical replicates. Fidelity, predictive utility and constraint counts are required guardrails; a change in one diversity metric alone is not an overall quality improvement.

Interpretation map:

- A05/A06 and A07 test the contribution of matched adversarial pathways and the adversarial family. A01–A04 identify Generator-side versus Discriminator-side sensitivity, but their unbalanced game means they support mechanism diagnosis only.
- A08 isolates the Generator/Supervisor next-step term while keeping the E/R `0.1*L_sup` term; A13 removes only that E/R term; A14 checks their joint effect. Supervisor pretraining remains present in all arms.
- A09/A10 estimate the separate mean and standard-deviation matching effects; A11 tests their interaction.
- Low diversity at initial/post-pretraining checkpoints across arms means a component-independent baseline deficit remains. Only the paired post-Supervisor-to-joint contrasts estimate additional joint-phase effects.
- An effect that appears in only one seed or changes fidelity/utility adversely is not a reliable general improvement. With three seeds, results are descriptive; do not claim statistical significance or superiority.

## 7. Required implementation changes

Design only; no changes are made in this phase.

| File | Planned work |
|---|---|
| `timegan.py` | Add an opt-in joint-objective mask/spec for the named components. Preserve the current `None`/default path and operation order exactly. Continue computing fixed-shape noise and iterating loaders in every arm. Log raw and weighted loss components; gate D updates only as specified by the arm. Keep architecture and pretraining losses unchanged. |
| `acl_tsg/training_diagnostics.py` | Extend the Phase 4.3 observer with shared fixed banks/anchors, batch/noise hashes, per-component `autograd.grad` norms/cosines, per-stage checkpoints, and the same diversity/fidelity metrics. Assert no RNG, `.grad`, parameter or optimizer-state change from diagnostic-only probes. |
| `scripts/run_phase44_joint_objective_ablation.py` (new) | Load the established train/validation split via the existing Phase 4.1 loader; execute the fixed arm × seed matrix; refuse existing output paths; save manifests, per-arm checkpoints, component traces, metrics, paired contrasts and a report. Do not read rows after row 3,132. |
| `tests/test_phase44_joint_objective_ablation.py` (new) | Test exact baseline parity; term formulas and masks; gradient routing; no-op/default exactness; RNG/order hash matching; checkpoint immutability; fixed-input reuse; metric formulas and pair counts; tiny CPU run output contract; held-out-read guard. |

Reuse `acl_tsg/fidelity.py`, `acl_tsg/rules.py`, `acl_tsg/return_preprocessing.py`, and the existing Phase 4.3 loader. Do not modify model architecture, data-loading semantics, the repair operator, or previous experiment outputs.

## 8. Test and execution gates

Before the 45-run paired experiment:

1. Run the full current suite; the Phase 4.3 status was 72 passing tests.
2. Unit-test the five Generator terms, two E/R terms and three D terms against formulas computed from fixed tensors. Test original weights and zero/one masks without renormalization.
3. Verify each masked term contributes no gradient to that optimizer's update while all retained terms preserve expected finite gradients. Check D-real-only rejection/skip behavior rather than silently accepting a degenerate loss.
4. Verify component-wise `autograd.grad` probes leave `.grad`, parameters, optimizer state, RNG and training mode unchanged. Compare instrumented A00 against uninstrumented baseline exactly.
5. Verify same-seed initialization, pretraining checkpoints, batch/noise hashes and saved fixed noise/anchor arrays across arms.
6. Run a tiny two-arm CPU integration test; verify each stage produces expected checkpoint and metric files without accessing a test partition.
7. Run the full suite again. Start the 3-seed × 15-arm experiment only if all parity and RNG gates pass.

If a parity/hash check fails, stop before the full experiment and diagnose the divergence. Do not compensate by changing model initialization or silently reseeding between phases.

## 9. Runtime and storage estimates

These are estimates from the Phase 4.3 run, not new measurements. The corrected Phase 4.3 output is 32,174,668 bytes for three seeds and one arm, with 21 snapshots. It took 67.12 seconds wall time in total (about 21.7–22.1 seconds per seed) including its checkpoint inference and metrics.

- **Training and normal diagnostics:** 15 arms × 67.12 seconds is about 1,007 seconds, or 16.8 minutes, for three seeds if arm cost matches Phase 4.3.
- **Component gradient probes and predictive evaluation:** repeated per-term autograd probes add cost. Budget approximately **25–40 minutes** on the same one-thread CPU; this range is an estimate and should be refined by the tiny integration run.
- **Checkpoints:** 15 arms × 3 seeds × 7 stages = 315 checkpoints.
- **Storage:** linear scaling from the Phase 4.3 artifact gives roughly 483 MB for 15 arms before compression; component gradient traces, manifests and summaries may bring the total to about **0.5–0.7 GB**. Sharing immutable noise banks may reduce it. Do not overwrite old output directories.

## 10. Risks and limitations

- The low-diversity initialization is already observed. Ablations only estimate incremental effects after Supervisor pretraining.
- Generator/Discriminator one-sided removals change the adversarial game. Their results must be labeled asymmetric mechanistic probes, not viable TimeGAN alternatives.
- Removing E/R reconstruction freezes Recovery during the joint E/R step; the arm then tests absence of joint Recovery updates as well as absence of that scalar term.
- The `d_loss > 0.15` gate can produce arm-specific Discriminator update counts. Preserve and report counts; do not force updates to make arms look balanced.
- Loss terms have different units and nonlinear transformations. Total component gradient norms and cosines are needed; loss magnitudes alone do not establish dominance.
- Gradient probes add computation and may retain graphs. Test memory use and exact optimizer/RNG parity before scaling.
- The square-rooted MSE/std terms have a singular derivative at exactly zero. Do not silently add epsilon or change the training formula for gradient measurement; flag a non-finite component gradient and investigate it under a separately approved methodology.
- Three seeds and a 10-epoch-per-phase budget remain preliminary. Phase 4.3 losses were still changing at the final epoch.
- Validation metrics do not replace a final held-out evaluation. This design forbids using the held-out set for tuning or analysis.
- Many arms and metrics increase false-discovery and cherry-picking risk. Pre-register primary contrasts and report every arm, including adverse outcomes.

## 11. Decision and integrity

**GO for implementation after design approval, subject to the parity and RNG gates.** The paired adversarial-path arms and the mean/std/supervision component arms are sufficiently targeted to identify whether particular joint terms are associated with additional diversity contraction. Any causal interpretation should be limited to the controlled objective-mask intervention under the matched training protocol; the one-sided arms remain mechanistic diagnostics.

- Design report: `results/phase44_joint_objective_ablation_design_20261203_203041/phase44_joint_objective_ablation_design.md`
- Existing Phase 4.3 report inspected: `results/phase43_training_stage_diversity_20261203_201257_689645/report.md`
- No source files, tests, datasets, configurations or existing experiment outputs were modified.
- No training was run and no held-out test data was accessed.
