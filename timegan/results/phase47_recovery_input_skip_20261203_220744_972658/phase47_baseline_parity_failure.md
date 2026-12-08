# Phase 4.7 ? Stopped at Baseline Parity Gate

## Result

The experiment stopped after the first baseline control, seed 17, failed exact parity against the saved Phase 4.3 reference. No Recovery input-skip training started. The runner did not proceed to seeds 42 or 73.

Failed checks: final model parameters, Embedder/Recovery optimizer state, Generator/Supervisor optimizer state, Discriminator optimizer state, training history, legacy loss history, fixed output bank A, and fixed output bank B.

Seed 17 baseline training completed the established ten epochs in each TimeGAN stage: **39.10 seconds wall time** and **37.75 seconds process CPU time**. The partial directory contains its seven stage checkpoints, outputs, metrics, diagnostics, and configuration.

## Pre-training zero-skip verification

Before the experiment, seeds 17, 42, and 73 each passed checks that the opt-in zero skip preserved shared initial parameters, global RNG state, and fixed-input outputs bitwise. The skip parameter was all zeros.

## Data and configuration

- Dataset rows read: 3,132 (2,579 training; 553 validation); held-out rows read: 0.
- Train-only MinMax scaling, 8-step sequences, hidden dimension 4, two layers, batch 128, 10 epochs per stage, CPU, one Torch thread.
- Baseline reference: `phase43_training_stage_diversity_20261203_201257_689645`.
- The intervention gate failure means no baseline-versus-intervention evaluation is available. No quality or intervention conclusion can be drawn.

## Tests

`..\.venv\Scripts\python.exe -m pytest -q` completed with **86 passed, 1 warning, and 3 subtests passed**. The warning is a `PytestRemovedIn10Warning` from the installed AnyIO pytest plugin.

## Git status and change attribution

At the start of Phase 4.7, `timegan.py` and the ACL rule/backend files were already marked modified; ACL-TSG modules, prior result directories, `scripts/`, and existing tests were already untracked. This phase adds the opt-in Recovery input skip in `timegan.py`, plus `scripts/run_phase47_recovery_input_skip.py` and `tests/test_phase47_recovery_input_skip.py`. The new partial run and this gate report are in this directory. Existing Phase 4.3, 4.5, and 4.6 outputs were not modified.

No held-out test rows were accessed. The experiment stopped at the required parity gate.
