# Phase 4.6 ? Latent Noise Utilization and Targeted Intervention

**Status: inference-only diagnosis and design. No model training was performed.**

## Executive summary

The saved latent inputs are varied, and changing them measurably changes Generator and Supervisor states. That rules out complete Generator noise disregard. The more specific failure is two-part: Generator/Supervisor sequence covariance rank contracts during joint training, while Recovery strongly attenuates the amplitude of the variation that reaches its output. The Recovery response is similarly small for generated states and training-encoded states, so this is not evidence of a generated-input-only mismatch.

The proposed next experiment is one opt-in **Recovery input skip in the output logits**, initialized to preserve the baseline exactly. It directly tests the measured Recovery attenuation without adding a diversity loss. This is a narrow mechanistic test, not a proposed fix for the upstream rank contraction and not a claim of improved generation quality.

## 1. Inputs, artifacts, and method

- Phase 4.3 checkpoints: `phase43_training_stage_diversity_20261203_201257_689645`; seeds 17, 42, 73; seven stages per seed.
- Phase 4.5 checkpoints: `phase45_joint_objective_ablation_20261203_211026_151390`; six objective arms A?F, three seeds; final joint epoch 10 compared.
- Fixed latent banks A and B each contain 546 independent sequences of length 8 with 5 features. The same fixed banks were run through saved model checkpoints in eval/inference mode.
- Perturbation arm: Gaussian input perturbation with requested sigma 0.01, clipped to the latent range [0, 1]. Repeated-input control: one fixed input repeated 32 times.
- Direct Recovery probe perturbed Recovery inputs by sigma 0.01 at fixed model weights, separately for generated Supervisor states and saved training-only Embedder states. No optimizer or dataset-fitting operation was performed.
- Output covariance matrices by time position and all per-checkpoint/per-seed measurements are retained in the companion JSON.

## 2. Latent-noise utilization

The latent bank A variance averaged **0.08363** (uniform [0,1] has variance 1/12 ? 0.08333). The independent bank input RMS difference averaged **0.4080**. The sigma 0.01 perturbations had realized RMS **0.00997**; about **0.81%** of entries were clipped at the latent bounds.

Across Phase 4.3 checkpoints, the final epoch-10 output changes by a measurable amount under both independent and small perturbation inputs. Small perturbation output change normalized by each stage?s own output standard deviation is shown below (mean across three seeds):

| Checkpoint | G hidden | G projected | S hidden | S projected | Recovery hidden | Recovery projected |
|---|---:|---:|---:|---:|---:|---:|
| after supervisor | 0.006764 | 0.003168 | 0.000155 | 0.000088 | 0.000002 | 0.000001 |
| joint epoch 0010 | 0.071319 | 0.083498 | 0.046494 | 0.067157 | 0.003004 | 0.000879 |

Thus the model is not invariant to latent input. By epoch 10 the small perturbation reaches G and S outputs more strongly than after Supervisor pretraining. The final Recovery output response remains much smaller than the upstream response.

Repeated identical latent inputs produced at most **1.4e-06** absolute spread across repetitions, consistent with deterministic inference up to floating point effects. The fixed bank A reconstruction matched the stored generated output exactly in **39/39** saved comparisons.

## 3. Checkpoint comparisons

Mean flattened-sequence covariance effective rank across Phase 4.3 seeds:

| Checkpoint | Generator projected | Supervisor projected | Recovery projected |
|---|---:|---:|---:|
| initial untrained | 5.090 | 2.535 | 1.506 |
| after embedding recovery | 5.090 | 2.535 | 1.640 |
| after supervisor | 5.090 | 3.778 | 1.930 |
| joint epoch 0001 | 3.726 | 2.452 | 1.700 |
| joint epoch 0002 | 2.744 | 2.302 | 1.685 |
| joint epoch 0005 | 1.600 | 1.524 | 1.569 |
| joint epoch 0010 | 1.383 | 1.346 | 1.384 |

The Generator/Supervisor rank contraction is first visible at joint epoch 1 and continues through epochs 2, 5, and 10. Across seeds, mean Generator rank falls from **5.09** after Supervisor pretraining to **1.38** at epoch 10; Supervisor rank falls from **3.78** to **1.35**. Recovery output rank also falls, from **1.93** to **1.38**, but it does not show a uniquely large additional rank collapse relative to the low-rank Supervisor representation.

Per-seed final Phase 4.3 ranks:

| Seed | Generator projected | Supervisor projected | Recovery projected |
|---:|---:|---:|---:|
| 17 | 1.347 | 1.375 | 1.229 |
| 42 | 1.445 | 1.349 | 1.352 |
| 73 | 1.356 | 1.312 | 1.571 |

Phase 4.5 final ranks by arm (mean across seeds):

| Arm | Generator projected | Supervisor projected | Recovery projected |
|---|---:|---:|---:|
| A | 1.383 | 1.346 | 1.384 |
| B | 1.362 | 1.349 | 1.378 |
| C | 1.364 | 1.354 | 1.382 |
| D | 1.378 | 1.340 | 1.374 |
| E | 1.051 | 1.067 | 1.032 |
| F | 1.594 | 1.373 | 1.308 |

The objective ablations did not produce a consistent recovery of rank. Arm E and F differ from A in some representations, but these are mechanistic ablations and do not establish an overall quality improvement.

## 4. Controlled Recovery perturbation

For a direct input perturbation with sigma 0.01, mean finite-difference gains across the three Phase 4.3 seeds were:

| Checkpoint | Recovery input source | Recurrent hidden gain | Projected output gain |
|---|---|---:|---:|
| after supervisor | Generated Supervisor state | 0.05602 | 0.00896 |
|  | Training Embedder state | 0.05257 | 0.00833 |
| joint epoch 0010 | Generated Supervisor state | 0.04700 | 0.00665 |
|  | Training Embedder state | 0.04665 | 0.00643 |

At epoch 10, the output-head gain is about 0.00665 for generated states and 0.00643 for training-encoded states, versus recurrent hidden gains near 0.047. This supports attenuation inside the Recovery mapping/output head. The similarity between input sources weakens the hypothesis that the problem is only a mismatch between generated and real latent states.

The saved output values are not concentrated at the sigmoid endpoints (no values below 0.001 or above 0.999 in the inspected scaled samples). Therefore, endpoint sigmoid saturation is not supported as the explanation. Low local gain may instead arise from learned recurrent/projection weights and feature mapping; this probe does not isolate a single parameter as causal.

## 5. Root-cause assessment

### CONFIRMED

- Latent noise has variance near the expected uniform-input variance and changing the fixed noise changes Generator/Supervisor outputs.
- Repeated fixed inputs produce the same outputs up to at most 1.4e-6 floating-point spread.
- G/S covariance effective rank contracts during joint training in all three Phase 4.3 seeds.
- Recovery substantially reduces perturbation amplitude at its projected output, and the effect is present for both generated and training-encoded input states.
- Saved checkpoint replay is exact for all 39 recorded bank-A parity comparisons.

### SUPPORTED BUT INCONCLUSIVE

- Joint training is associated with G/S rank contraction; these checkpoints do not establish which objective term or optimizer update causes it.
- Recovery is an additional amplitude/sensitivity bottleneck, but it does not account for the onset of G/S rank contraction.
- Recovery output variation may be recoverable through an alternate information path; no intervention has tested that claim.

### NOT TESTABLE IN THIS READ-ONLY STUDY

- Whether the proposed intervention increases output diversity without hurting distributional fidelity, predictive utility, or feasibility.
- Whether a Recovery output skip changes effective rank or only output variance.
- Which joint objective component causes the upstream rank contraction.

## 6. One proposed intervention

**Opt-in Recovery input skip in the output logits.** Let `s_t = Supervisor(Generator(z))_t` be the input to Recovery and `h_t^R` its recurrent state. Replace the existing output logit with:

```text
x_hat_t = sigmoid(W_r h_t^R + b_r + U s_t)
```

Initialize `U = 0`, so the initial model is exactly the existing Recovery mapping. Train `U` using the existing Recovery objective only; add no diversity loss, no ACF term, and no adaptive weighting. The skip creates a direct trainable path from the latent sequence entering Recovery to the output logits.

This intervention is narrowly justified by the measured Recovery input-to-projected-output attenuation. It does **not** directly address the G/S rank decrease and may fail if upstream sequence states already lack useful dimensions. It also changes the model architecture for the experimental arm, so that arm must be labeled as an architecture intervention; the original TimeGAN baseline remains separately reproducible.

## 7. Proposed implementation changes (only after design approval)

- `timegan.py`: add the opt-in zero-initialized Recovery skip parameter and route it into the output logits. Construct `U` with an explicit zero tensor after existing random-initialized layers so it consumes no RNG; keep the default path and Arm A expression order unchanged.
- `tests/test_phase46_recovery_skip.py` (new): verify exact default/baseline parity, zero-init parity, gradient flow into `U`, finite gradients, shape handling, and deterministic inference.
- `scripts/run_phase46_recovery_skip.py` (new): paired-seed baseline/intervention experiment, fixed saved noise and batch ordering, checkpoints and evaluation outputs in a new experiment directory.
- Existing tests and Phase 4.3/4.5 outputs remain untouched.

## 8. Test plan

1. Run all existing tests before and after the implementation.
2. Assert the default model and `U=0` intervention produce bitwise-identical outputs and losses under identical state and inputs.
3. Assert gradients reach `U` and Recovery parameters, remain finite, and do not alter unrelated optimizer states when diagnostics execute.
4. Verify fixed-seed RNG/batch-order parity between baseline and intervention setup before the new parameter is trained; record the intentional parameter/optimizer difference after intervention training begins.
5. Recompute all primary metrics from raw outputs independently of repair; test raw feasibility and repaired feasibility separately.

## 9. Experimental protocol and guardrails

- Paired seeds: **17, 42, 73**. Use established training/validation data only; same train-only scaling, chronological split, sequence length 8, hidden dimension 4, batch 128, 10 epochs, Adam settings, and CPU thread count as Phase 4.5.
- Compare original objective baseline against the single Recovery-skip arm. Use the same fixed latent banks at every checkpoint; keep training RNG isolated from diagnostic generation.
- **Primary endpoint:** final Recovery-output mean per-time-position cross-sequence covariance trace, paired by seed against baseline and averaged across time positions. Report relative change per seed and the paired mean. Treat flattened-sequence covariance effective rank as a key secondary measure because upstream G/S rank contraction is outside this intervention?s target; an amplitude increase alone is not evidence of broader temporal diversity.
- **Statistical guardrails:** validation return and feature distributions, rolling volatility, cross-feature correlations, and temporal autocorrelation. Define non-inferiority margins before running; do not select on the held-out test split.
- **Predictive utility guardrail:** same fixed TSTR/Ridge evaluation on validation only, compared paired by seed; pre-register an acceptable relative degradation margin.
- **Feasibility:** count raw OHLCV violations before repair; report deterministic repair results separately, including movement. Repair is not part of training and cannot be used to hide raw failures.
- **Gradient diagnostics:** Recovery recurrent and skip-parameter gradient norms; generator/supervisor/recovery norms by stage; record whether the skip receives a material gradient and its contribution to output perturbation response.
- **Runtime/storage estimate:** roughly one additional three-seed arm, about 2?3 CPU minutes based on Phase 4.5?s observed ~47 seconds per seed/arm; budget 5 minutes plus evaluation overhead. Estimate 50?70 MB for three seeds including checkpoints, fixed noise, outputs, metrics, and histories. These are estimates, not measured Phase 4.6 experiment results.

## 10. Recommendation

**GO for a narrow, controlled Recovery information-path experiment after approval; NO-GO for claiming that latent noise is ignored or that this intervention will restore overall sequence diversity.** The evidence shows Generator/Supervisor respond to latent noise, while the Recovery mapping attenuates perturbation amplitude. The experiment should proceed only with the explicit expectation that it tests Recovery transmission; if Recovery-output variance rises but effective rank, fidelity, or utility do not improve, the intervention has not solved temporal diversity collapse.

## Reproducibility and scope statement

- The Phase 4.6 analysis is inference-only and uses saved checkpoints, fixed noise banks, saved training-only windows for the direct Recovery probe, and saved generated samples.
- No held-out test rows were accessed. No model training or test execution occurred.
- No source files, tests, datasets, configurations, or prior Phase 4.3/4.5 experiment outputs were modified. The new directory contains this report and its machine-readable diagnostic JSON.
