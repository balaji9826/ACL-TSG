# ACL-TSG Phase 4.3 — Training-Stage Diversity Diagnosis Design

**Status: design only.** This report audits the original TimeGAN training flow and the saved Phase 4.1 artifacts, then specifies instrumentation for a later approved experiment. No source code, test, dataset, configuration, checkpoint, or existing experiment output was changed. No model was trained and no held-out test rows were loaded.

## 1. Recommendation

**GO for implementing the diagnostic instrumentation after approval. NO-GO for additional ACF-loss experiments until the stage where diversity falls is located.** Phase 4.2 establishes that the final output has low cross-sequence and within-sequence diversity, but Phase 4.1 saved only final model checkpoints. The available histories cannot show whether the loss occurs during autoencoder training, Supervisor training, or joint training.

Use Phase 4.1’s CPU configuration as a matched diagnostic pilot: seeds 17, 42, and 73; 10 epochs in each TimeGAN phase; sequence length 8; batch size 128; hidden dimension 4; two nominal layers; learning rate 0.001; one Torch thread; original TimeGAN objective; no logical or ACF loss. Ten epochs are sufficient to match the existing trajectory, but Phase 4.1 showed losses still changing, so this pilot must not be described as converged training. Any later fixed duration should be selected from training/validation evidence alone.

## 2. Existing training pipeline

The implementation is in [timegan.py](../../timegan.py). The fit stages and final generator are at `TimeGAN.fit` (approximately lines 432–798) and `TimeGAN.transform` (approximately lines 798–824). Optimizer parameter groups are defined in the constructor.

| Stage | Forward path and loss | Parameters actually updated | Optimizer and cadence |
|---|---|---|---|
| Initial state | Constructor initializes Embedder, Recovery, Generator, Supervisor, and Discriminator. | None yet. | Initial snapshot belongs after construction and seeding, before `fit`. |
| 1. Embedding/Recovery pretraining | `h = Embedder(x)`; `x_tilde = Recovery(h)`; `10 × sqrt(MSE(x_tilde, x))`. | Embedder and Recovery. | `optimizer_e`; one update per training batch for `epochs` passes. |
| 2. Supervisor pretraining | `h = Embedder(x)`; `h_hat = Supervisor(h)`; `MSE(h_hat[:, :-1], h[:, 1:])`. | Supervisor. Generator is part of `optimizer_g` but is absent from this loss graph, so its gradients are `None` and Adam does not update its parameters. Embedder is used as a fixed encoder and is not stepped. | `optimizer_g`; one call per batch for `epochs` passes, with actual parameter updates only to Supervisor. |
| 3. Joint training — generator/autoencoder steps | Two passes per joint epoch. Noise enters Generator; Supervisor and Recovery decode it; the generator objective combines adversarial, supervised, and two-moment losses. A following autoencoder update uses reconstruction loss plus `0.1 ×` supervised loss. | Generator and Supervisor are stepped by the generator objective. Embedder and Recovery are then stepped by the autoencoder objective. Recovery is in the generated-output gradient path but is not stepped by `optimizer_g`. | `optimizer_g` then `optimizer_e`, for each batch in each of two passes. |
| 3. Joint training — discriminator step | Real embeddings, generated supervised latents, and generated raw latents are evaluated by Discriminator. | Discriminator only, and only when `d_loss > 0.15`. | `optimizer_d`; one shuffled pass after the two generator/autoencoder passes. |
| 4. Final generation | `z ~ Uniform(0,1)`; `Generator(z) → Supervisor → Recovery`; `eval()` and no-grad inference. | No model parameters or optimizer states. | `transform()` draws from the global Torch RNG and returns synthetic sequences. |

The optimizer groups are: `optimizer_e = Embedder + Recovery`, `optimizer_g = Generator + Supervisor`, and `optimizer_d = Discriminator`. In the joint phase, the discriminator’s threshold can skip a parameter update even though its loss is logged. Thus the history’s discriminator mean is not an update count.

The original generator objective in `generator_loss` is:

`BCE(D(S(G(z))), 1) + BCE(D(G(z)), 1) + 100 sqrt(L_supervised) + 100 (L_std + L_mean)`

where `L_supervised` predicts the next encoded state, and `L_std`/`L_mean` match generated and real batch standard deviations/means separately at each time position. It does not match full sequence covariance or explicitly reward sequence diversity. The discriminator objective is the sum of BCE losses for real latent, generated supervised latent, and generated raw latent scores. No ACF or logical loss is used in the proposed primary diagnostic.

## 3. What Phase 4.1 saved

Authoritative artifacts are under `results/phase41_acf_calibration_20261203_164955_811237/`:

- `training_duration/seed_{17,42,73}/original_baseline/` contains one final checkpoint, generated raw/repaired arrays, configuration, training history, and evaluation for each baseline seed.
- `calibration/seed_{17,42,73}/target_gradient_ratio_{0.01,0.1}/` contains the equivalent final artifacts for the two ACF arms.
- `parity/` contains one-epoch original-baseline and zero-loss ACL comparison artifacts.
- `phase41_report.json` records CPU settings and confirms zero held-out test rows read.

The 10-epoch baseline training wall times were 30.12, 26.60, and 29.34 seconds for seeds 17, 42, and 73 (86.06 seconds total). One example final checkpoint is 65,481 bytes; a 546×8×5 raw OHLCV array is 174,848 bytes; a history is about 228,549 bytes. Baseline per-epoch curves track ACF and selected distribution/volatility metrics. The ACF arms do not have validation curves. No checkpoint is saved between training phases, and no hidden-state activations or per-epoch sequence-diversity metrics are present.

The saved scaler is fitted on training-only MinMax-scaled return features. Generated source-unit OHLCV reconstruction uses Close anchors sampled from training data. The design below retains those policies and uses no repair in diversity measurements.

## 4. Checkpoint and sample schedule

With a fixed training budget of `E` epochs per phase, emit immutable snapshots at:

1. `initial_untrained` — after model construction and seed setup, before `fit`.
2. `after_embedding_recovery` — after all Stage 1 epochs.
3. `after_supervisor` — after all Stage 2 epochs.
4. `joint_epoch_0001`, `joint_epoch_0002`, `joint_epoch_0005`, and `joint_epoch_0010` when those epochs exist.
5. `joint_epoch_final` at `E` if it is not already one of the listed epochs.

For the Phase 4.1 matched pilot (`E=10`), there are seven unique checkpoint states: initial, after each pretraining stage, and joint epochs 1, 2, 5, and 10. Epoch 10 is also the final checkpoint; do not write a duplicate. If a later validation-selected budget differs, retain checkpoints at valid requested epochs and always add its final epoch.

At every state, run two fixed banks of 546 independent sequences of length 8:

- `noise_bank_A` is reused unchanged at every checkpoint for direct stage-to-stage comparisons.
- `noise_bank_B` is a second independent, fixed bank of the same size to measure sensitivity to fresh generator noise.

Use one training-only anchor vector per bank, reused at every checkpoint for that seed. Save scaled model outputs, inverse-scaled raw OHLCV, anchors, and the fixed noise banks. Do not apply feasibility repair before diversity measurement; report raw feasibility separately. The two banks keep the per-checkpoint generated sample count fixed at 1,092 and let the measurements distinguish a stable mapping from a model that responds to different noise.

Because Generator and Supervisor are still untrained after Stage 1, generated samples at that boundary do not isolate the effect of Embedder/Recovery training. Also evaluate Recovery at every checkpoint on a fixed, private-generator latent probe bank (shape 546×8×4), and evaluate `Recovery(Embedder(x))` on the same fixed subset of 546 training windows. Save both probe inputs. Mark both as diagnostic probes rather than synthetic samples. The first isolates Recovery's response to identical latent inputs across its pretraining; the second tracks reconstruction behavior on real training inputs.

### RNG preservation

`TimeGAN.transform()` calls global `torch.rand`; calling it during training would alter the next training noise and DataLoader shuffles. The diagnostic must not call it from a checkpoint callback.

- Create fixed noise with a private `torch.Generator(device="cpu")`, manually seeded from a documented diagnostic seed. Never call unqualified global `torch.rand` for diagnostic sampling.
- Create anchors with a private `numpy.random.default_rng`, sampled only from training Close values.
- Use deterministic, non-shuffled batched inference under `torch.inference_mode()`. The GRU models have no batch normalization or dropout, so this does not create a batch-statistic training difference. Use the same batch policy at every checkpoint.
- Save the current train/eval mode, switch to `eval`, and restore the original mode in `finally`.
- Capture Python, NumPy, and Torch CPU RNG states immediately before and after each diagnostic callback and assert they are identical. Keep training DataLoader and noise creation code unchanged.
- Checkpoint serialization must copy state tensors to CPU and save model, all three optimizer states, loss history, configuration, and RNG states. Serialization itself must not sample randomness.

This design keeps training’s global RNG sequence and optimizer updates unchanged. A required parity test will compare an observer-disabled run and an observed run under identical seeds, checking exact batch order, loss history, model parameters, optimizer states, post-fit RNG state, and final output from a separately supplied identical noise bank.

## 5. Diversity measurements

Compute real reference statistics from the 2,579 training rows and 553 validation rows only. Keep training-fitted return means and standard deviations fixed across all checkpoints and seeds. Validation is a diagnostic reference, not a fitting or checkpoint-selection source in this stage.

### Cross-sequence diversity

For each generated OHLCV sequence, compute seven internal OHLCV transition vectors, standardize using training statistics, and flatten the resulting 7×5 matrix to `x_i ∈ R^35`.

- **Pairwise sequence distance:** `d(i,j) = ||x_i - x_j||₂ / sqrt(35)`. Save the full nearest-neighbor distance distribution and pair-distance median, mean, 5th, and 95th percentiles.
- **Near-duplicate percentages:** report nearest-neighbor and pair percentages at RMS thresholds `0.005`, `0.01`, `0.02`, and `0.05` training-SD units. These thresholds are descriptive; report all of them rather than treating one as ground truth.
- **Position variance:** for each time position and feature, compute variance across sequences; retain the complete 7×5 table and per-feature summaries.
- **Flattened covariance effective rank:** compute covariance `C` across the sequence vectors, eigenvalues `λ_k`, probabilities `p_k = λ_k / Σλ`, and `r_eff = exp(-Σ p_k log p_k)`. If total variance is below a declared tolerance, report `UNDEFINED` with the variance value; do not substitute zero.
- **Exact and approximate uniqueness:** count exact unique vectors and near neighbors separately. A nonzero exact-unique count does not imply useful diversity.

Use the same definitions as Phase 4.2 for reference values where possible; explicitly label differences caused by independent versus overlapping windows.

### Within-sequence temporal diversity

For each sequence use only its seven Close returns and never join adjacent generated sequences.

- Save per-sequence Close-return standard deviation and its ratio to the training Close-return standard deviation.
- Save the seven-position Close-return mean and variance across sequences, and the within-sequence variation across positions.
- **Temporal covariance:** standardize each sequence’s 7×5 transitions by training parameters, center each feature over the seven positions, compute `C_time = Z Zᵀ / 5` (7×7), and calculate its eigenvalue entropy rank per sequence. Also retain per-feature 5×5 covariance for interpretation.
- **ACF lags 1–5:** for each lag `ℓ`, pool `r[t]` and `r[t+ℓ]` only for `t+ℓ < 7` within each sequence. Center pooled left and right arrays separately and compute Pearson correlation. Save pair counts and pooled variances. Lag 5 has only two pairs per sequence and should be marked high-uncertainty.
- **Rolling volatility:** compute population Close-return SD over each within-sequence five-transition window (three windows per length-8 sequence). Report the distribution, not only its mean.

### Internal representation diversity

Collect representations only during diagnostic inference, not throughout training. Forward hooks on the recurrent submodules can read their outputs without changing return values; install them only around an inference call and always remove them in `finally`.

At each checkpoint and noise bank, distinguish:

1. Embedder output `h` on a fixed sample of training windows, to track the representation learned during Stage 1.
2. Generator GRU recurrent output before its projection.
3. Generator projected latent output `e_hat`.
4. Supervisor GRU recurrent output before its projection.
5. Supervisor projected output `h_hat`.
6. Recovery GRU output before its final feature projection.
7. Recovered five-feature output, both model-scaled and source-unit OHLCV.

Also summarize Recovery outputs for both fixed probes described above: controlled latent input and `Embedder(x)` reconstruction input.

For each representation, save per-time-position variance across samples, per-dimension variance, covariance eigenvalue spectrum, effective rank, and within-bank and cross-bank pair-distance distributions. Do not subtract bank A's sequence 1 from bank B's sequence 1; their noise inputs are independent and that pairing has no interpretation. Report the sequence and feature dimensions alongside each value. Internal latent rank is not a substitute for final OHLCV diversity: high latent rank with low recovered-output rank would implicate decoding; low Generator rank would locate collapse earlier.

## 6. Loss and gradient diagnostics

### Available now

`TimeGAN.history` stores epoch means for Stage 1 embedding loss, Stage 2 supervised loss, and joint generator/embedder/discriminator losses. It does not expose separate reconstruction and supervisor components inside joint training. Phase 4.1’s runner additionally stores ACF records, but the proposed primary arm disables ACF.

### Instrument in the diagnostic run

- Stage 1: reconstruction MSE and the existing scaled `10 × sqrt(MSE)`; separate Embedder and Recovery gradient norms before `optimizer_e.step()`.
- Stage 2: supervised MSE; Supervisor gradient norm before the `optimizer_g.step()`. Record Generator as “no gradient” rather than as a numeric zero when its gradient is `None`.
- Joint generator update: both adversarial BCE terms, supervised term, mean-matching term, standard-deviation-matching term, and exact weighted total; Generator and Supervisor gradient norms before `optimizer_g.step()`.
- Joint autoencoder update: reconstruction MSE, scaled reconstruction loss, `0.1 ×` supervised term, and total; Embedder and Recovery gradient norms before `optimizer_e.step()`.
- Joint discriminator update: real/fake-supervised/fake-raw BCE components, total, gradient norm, whether `d_loss > 0.15` caused an update, and update count.

Gradient norm for module `M` is `sqrt(Σ_p ||grad(p)||₂²)` over parameters belonging to that module. Measure update-aligned norms before each optimizer step. This avoids reporting stale gradients: in the joint phase, `optimizer_g.zero_grad()` does not clear Embedder/Recovery gradients from the preceding autoencoder step, while `optimizer_e.zero_grad()` does not clear Generator/Supervisor gradients. Do not mix those stale values into the recorded norm. If separately measuring a non-updated module’s gradient path through a loss, label it as a path-gradient diagnostic and compute it with `autograd.grad` on a retained graph; do not present it as an optimizer update.

The current generator loss is one scalar expression. Adding component recording should reuse the existing tensors and expression order, with an opt-in observer, rather than independently recomputing approximations of the terms. A parity test must confirm that opt-in recording does not change parameter values.

## 7. Experimental controls

| Control | Setting |
|---|---|
| Paired seeds | 17, 42, 73 |
| Primary objective | Original TimeGAN objective; logical and temporal loss weights zero; no ACL repair in diversity measurement |
| Data | `stock_data.csv`, source order, first 2,579 rows train and next 553 rows validation; never read subsequent rows |
| Features and transform | Open/High/Low/Close log returns and `log1p(Volume)`; same training-only MinMaxScaler and original sigmoid Recovery as Phase 4.1 |
| Windows | Length 8, stride 1 training windows; 2,572 saved train windows |
| Model | GRU, hidden dimension 4, two configured layers, five input features |
| Optimizer | Adam at 0.001; retain original optimizer groups and discriminator `0.15` update threshold |
| CPU | CPU device, one Torch thread |
| Batch size | 128 |
| Duration | Diagnostic pilot: 10 epochs per phase to match Phase 4.1; final budget remains a validation-only decision and 10 epochs is not a convergence claim |
| Generated samples | 546 sequences per fixed noise bank, length 8, same A/B banks and training anchors at every checkpoint |

With 2,572 windows and batch size 128, there are 21 batches per epoch. At 10 epochs: Stage 1 has 210 Embedder/Recovery updates; Stage 2 has 210 Supervisor updates; joint training has 420 Generator/Supervisor and 420 Embedder/Recovery update opportunities; Discriminator has up to 210 updates, subject to its loss threshold.

Seed each model exactly as in Phase 4.1 before construction. Diagnostic noise and anchors use private local generators; do not reseed global RNG or replace the original shuffled DataLoaders. Save identical train/validation indices, scaler parameters, anchors, noise banks, package/device details, and model configuration in every run manifest.

## 8. Root-cause hypotheses and discriminating evidence

| Hypothesis | Evidence that would support it | Evidence that would weaken it |
|---|---|---|
| 1. Diversity disappears during Embedder/Recovery pretraining. | Recovery's output variance/rank on the same controlled latent probe changes sharply from initial to post-Stage-1; reconstruction loss and Embedder representation metrics provide context. | Recovery probe response remains broad and similar across the stage, with the decline appearing after Supervisor or joint training. Generated output alone at post-Stage-1 is confounded because Generator and Supervisor are still untrained. |
| 2. Supervisor pretraining encourages excessive temporal dependence. | A clear loss of `e_hat` diversity or rise in within-sequence ACF occurs from post-Stage-1 to post-Stage-2; Supervisor output rank drops relative to Generator output rank. | Generator and Supervisor output statistics remain comparable after Stage 2; collapse appears later. |
| 3. Generator noise is not used effectively. | At a fixed checkpoint, independent noise banks map to near-identical Generator latents; output distances and variance are tiny relative to input noise, with low generator latent rank. | Distinct noise banks produce broad Generator latent variation and output differences, while collapse first appears in Supervisor or Recovery. |
| 4. Joint adversarial training causes collapse. | Diversity is retained after Stage 2 but drops over specific joint epochs, paired with parameter/loss changes; the trajectory is consistent across seeds. | Collapse is already present before joint training or remains stable throughout joint epochs. |
| 5. Recovery maps different latent states to nearly identical outputs. | Generator/Supervisor states have high variance and rank, while Recovery outputs lose them; local output sensitivity to latent perturbations is small. | Recovery outputs preserve the rank and between-sample differences of its input; collapse predates Recovery. |
| 6. Sequence length 8 limits learned temporal structure. | This cannot be confirmed by the proposed fixed-length stage diagnosis alone. It would require a later controlled sequence-length comparison, with all other variables and effective training data held fixed. | A length-8 run already retains adequate within-sequence diversity would weaken the claim, but does not establish performance at longer horizons. |

No hypothesis is confirmed by current artifacts. Final output metrics do not reveal when collapse occurred.

## 9. Required code changes for a later implementation

No changes are made in this design stage. The smallest implementation would be:

1. **`timegan.py`** — add an optional observer argument to `fit` with callbacks at initialization, the two phase boundaries, and completed joint epochs. When observer is absent, retain the current code path and operation order. Add opt-in named scalar loss recording while keeping the original generator/discriminator expressions unchanged. Do not change noise sampling, DataLoader construction, optimizers, or update order.
2. **`acl_tsg/training_diagnostics.py`** *(new)* — isolated noise/anchor banks, RNG-state guard, inference hooks, diversity formulas, covariance/degeneracy handling, and per-checkpoint summaries.
3. **`scripts/run_phase43_training_stage_diagnosis.py`** *(new)* — paired-seed CPU driver, timestamped output tree, checkpoint schedule, manifests, and safe train/validation loading.
4. **`tests/test_training_diagnostics.py`** *(new)* — metric, RNG, observer, and output contract tests described below.

Do not change `projection.py`, return preprocessing, old experiment scripts, or previous output directories for this diagnostic.

## 10. Test plan before running the diagnostic

1. Unit-test pairwise and nearest-neighbor distances on hand-constructed identical, shifted, and orthogonal sequences.
2. Unit-test each near-duplicate threshold and exact uniqueness independently.
3. Unit-test position variance, covariance eigenvalues/effective rank, zero-variance `UNDEFINED` behavior, and finite input validation.
4. Unit-test within-sequence returns, temporal covariance rank, ACF lags 1–5 pair counts (no boundary pairs), and rolling volatility on small sequences.
5. Unit-test internal representation hook capture/removal and verify output shapes for all six representation points.
6. Unit-test local noise-bank reproducibility and assert Python, NumPy, and Torch global RNG states are byte-identical before and after diagnostics.
7. Unit-test observer callback order and checkpoint round-trip for model, optimizer, history, config, and RNG state.
8. Paired-seed baseline parity test: observer-disabled and observer-enabled runs must have identical batch ordering, losses, optimizer/model states, and post-training RNG state. Diagnostic samples must not affect training.
9. Tiny CPU integration test verifies snapshot schedule and output layout without loading test rows. Run the full suite before any real diagnostic experiment.

## 11. Runtime and storage estimates

These are estimates, not measured Phase 4.3 results.

- **Training:** Phase 4.1 required 86.06 seconds total for three 10-epoch-per-phase baseline fits. Training remains about 1.5 minutes at that setting.
- **Checkpoint inference and diagnostics:** seven states per seed, two 546-sequence banks per state, forward hooks, pairwise distances, and rank calculations add an estimated 30–150 seconds on the same one-thread CPU. Expected full run: approximately **2–4 minutes**, depending on inference batching and serialization.
- **Generated arrays/noise:** two raw OHLCV arrays per checkpoint at the existing 174,848-byte size are about 7.3 MB across 21 checkpoint states; two float32 noise banks add about 3.7 MB.
- **Model/optimizer checkpoints:** at the observed 65,481 bytes per final checkpoint, 21 snapshots are about 1.4 MB; actual stage checkpoint sizes vary with populated optimizer state.
- **Total:** approximately **15–20 MB** if hidden activations are reduced to metrics and not retained as arrays; approximately **25–35 MB** if all internal representation tensors are saved for audit. Store only metrics plus reproducible noise banks by default; retain latent arrays only if a specific hypothesis requires reviewing them.

## 12. Expected experiment layout

```text
results/phase43_training_stage_diversity_<timestamp>/
  report.md
  manifest.json
  seed_17/
    configuration.json
    training_history.json
    checkpoints/
      initial_untrained.pt
      after_embedding_recovery.pt
      after_supervisor.pt
      joint_epoch_0001.pt
      joint_epoch_0002.pt
      joint_epoch_0005.pt
      joint_epoch_0010.pt
    noise/
      bank_A.npy
      bank_B.npy
      anchors_A.npy
      anchors_B.npy
    samples/
      <checkpoint>_bank_A_scaled.npy
      <checkpoint>_bank_A_raw_ohlcv.npy
      <checkpoint>_bank_B_scaled.npy
      <checkpoint>_bank_B_raw_ohlcv.npy
    metrics/
      <checkpoint>_diversity.json
      <checkpoint>_representations.json
  seed_42/ ...
  seed_73/ ...
```

For budgets other than 10, checkpoint names follow the schedule in Section 3. The final checkpoint is saved once and marked as both the relevant joint epoch and `final` in the manifest.

## 13. Risks and limitations

- The pilot’s 10 epochs per phase are preliminary; a diagnosed collapse point is specific to that schedule and does not prove converged behavior.
- Training windows overlap at stride 1, so nominal window count overstates independent training contexts.
- Length 8 gives only seven returns and very few lag-5 pairs.
- Effective rank depends on feature scaling and sample count. Fix training-only scales and report sample counts, covariance spectra, and degeneracy thresholds.
- Batch inference and single-sequence inference can differ slightly in floating-point kernels. Use one fixed inference batching policy for every checkpoint; training behavior remains unaffected.
- Forward hooks must be disabled outside diagnostic calls and removed even on exceptions. Keeping graph-connected activations would increase memory and could change training resource behavior; retain detached values only during inference.
- Checkpoint callbacks perform disk I/O. They must run only at completed optimizer boundaries and must not change optimizer states, mode, or global RNG.
- A high latent effective rank does not guarantee useful financial variation; judge internal and output diversity separately.
- The report is diagnostic, not evidence of generalization or improved synthetic quality. Held-out test remains untouched.

## 14. Completion status

Created this new design report only. No source files, tests, datasets, configurations, or existing Phase 2/3.5/4.1 experiment outputs were modified. No tests were run, no model training occurred, and no held-out test rows were read.
