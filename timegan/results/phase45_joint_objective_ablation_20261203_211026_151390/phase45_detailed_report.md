# Phase 4.5 — Reduced Joint-Objective Ablation

## Design and controls

- Dataset rows read: 3132 (training 2579, validation 553); held-out rows read: 0.
- Seeds: 17, 42, 73; epochs per phase: 10; sequence length: 8; hidden dimension: 4; batch size: 128; CPU threads: 1.
- The scaler was fit on training return features only. Validation metrics are diagnostic references, not model-selection targets. No held-out test data was read.
- Fixed diagnostic noise and training-only price anchors were reused across arms and checkpoints.

## Arms

- **A:** Original TimeGAN joint objective.
- **B:** Remove both Generator-side adversarial terms; retain the full Discriminator objective.
- **C:** Remove the raw-latent adversarial path from Generator and Discriminator; retain Discriminator real-positive and supervised-latent paths.
- **D:** Remove mean matching only.
- **E:** Remove standard-deviation matching only.
- **F:** Remove both joint supervised terms; retain Supervisor pretraining.

Arm B is an asymmetric mechanistic ablation: the Discriminator keeps its full objective while the Generator receives no adversarial term. Arm C is a matched raw-latent path ablation. Arms D–F remove existing terms only. None is presented as an improved or generally viable alternative TimeGAN method.

## Exact Arm A parity gate

- Status: **PASS** against saved Phase 4.3 checkpoints and fixed outputs for seeds 17, 42, 73.
- Compared model parameters, all optimizer states, training history, legacy losses, post-training RNG, and both fixed-noise generated output banks.

## Final joint checkpoint summary

Metrics below use unprojected generated data. Full per-checkpoint JSON metrics, generated samples, loss traces, gradient decomposition, hashes and checkpoints are saved under the experiment directory.

| Arm | Seed | Bank | Flat sequence rank | Close-return SD ratio | Close-return W1 vs validation | Raw violations | TSTR mean feature RMSE | Runtime (s) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | 17 | bank_A | 1.3012472624780642 | 0.0544671 | 0.00880636 | 0 | 0.16452791902941372 | 42.679 |
| A | 17 | bank_B | 1.2988645188625623 | 0.0545838 | 0.00882287 | 0 | 0.1574596639119434 | 42.679 |
| A | 42 | bank_A | 1.2813976799584417 | 0.0136994 | 0.00993298 | 0 | 0.13884668122375882 | 43.178 |
| A | 42 | bank_B | 1.3035202750374488 | 0.0137372 | 0.00993308 | 0 | 0.13880731872597712 | 43.178 |
| A | 73 | bank_A | 1.9205982665555605 | 0.0016585 | 0.0101599 | 0 | 0.5809345156215711 | 46.585 |
| A | 73 | bank_B | 1.9835373874811444 | 0.00162907 | 0.0101554 | 0 | 0.5645172163944612 | 46.585 |
| B | 17 | bank_A | 1.2802933715418232 | 0.0549058 | 0.00878261 | 0 | 0.16512203069025103 | 48.115 |
| B | 17 | bank_B | 1.299665016304308 | 0.0560565 | 0.00877088 | 0 | 0.15345954456422506 | 48.115 |
| B | 42 | bank_A | 1.3170574418289698 | 0.0135217 | 0.00992266 | 0 | 0.15362944495903416 | 40.330 |
| B | 42 | bank_B | 1.3280818891133976 | 0.0135631 | 0.00992246 | 0 | 0.15321976188623257 | 40.330 |
| B | 73 | bank_A | 1.8778010339037434 | 0.00202416 | 0.0101213 | 0 | 0.27186469026835397 | 40.395 |
| B | 73 | bank_B | 1.954671540384568 | 0.00200642 | 0.0101274 | 0 | 0.4053565020547433 | 40.395 |
| C | 17 | bank_A | 1.3042376688202622 | 0.0543577 | 0.00880771 | 0 | 0.16259646626392224 | 43.989 |
| C | 17 | bank_B | 1.3003198551708537 | 0.0545517 | 0.0088224 | 0 | 0.15268934071747775 | 43.989 |
| C | 42 | bank_A | 1.3137151639531492 | 0.01354 | 0.00992329 | 0 | 0.15194763882756804 | 39.756 |
| C | 42 | bank_B | 1.3250262676850655 | 0.013575 | 0.00992329 | 0 | 0.15115235848740965 | 39.756 |
| C | 73 | bank_A | 1.8798988032938955 | 0.00198203 | 0.0101235 | 0 | 0.19099295387241685 | 41.318 |
| C | 73 | bank_B | 1.9670940265398662 | 0.001979 | 0.0101279 | 0 | 0.3678990095001805 | 41.318 |
| D | 17 | bank_A | 1.2846055211716496 | 0.0548558 | 0.00876333 | 0 | 0.16741764308036042 | 43.679 |
| D | 17 | bank_B | 1.2915781583781327 | 0.0553522 | 0.00877095 | 0 | 0.15332861483086233 | 43.679 |
| D | 42 | bank_A | 1.2839328851386733 | 0.0136956 | 0.00993251 | 0 | 0.13965894048370284 | 45.212 |
| D | 42 | bank_B | 1.3062111808059795 | 0.0137328 | 0.00993267 | 0 | 0.1369234644376977 | 45.212 |
| D | 73 | bank_A | 1.8665014304519187 | 0.00169114 | 0.0101556 | 0 | 0.5451076048754977 | 50.809 |
| D | 73 | bank_B | 1.9035430179416108 | 0.00166188 | 0.0101503 | 0 | 0.49426891826702885 | 50.809 |
| E | 17 | bank_A | 1.14733394481817 | 0.0472013 | 0.00948964 | 0 | 0.08176279654004528 | 42.391 |
| E | 17 | bank_B | 1.1685821213751393 | 0.0472013 | 0.00948964 | 0 | 0.08176157700971837 | 42.391 |
| E | 42 | bank_A | 1.0280578308263348 | 0.0134922 | 0.00994896 | 0 | 0.08705989550745329 | 42.605 |
| E | 42 | bank_B | 1.030996657851291 | 0.0134923 | 0.00994896 | 0 | 0.08706020478822764 | 42.605 |
| E | 73 | bank_A | 1.0020895176674092 | 0.0015749 | 0.0101791 | 0 | 0.1865917673398354 | 48.451 |
| E | 73 | bank_B | 1.001997306029843 | 0.00157485 | 0.0101791 | 0 | 0.18875591802801306 | 48.451 |
| F | 17 | bank_A | 1.519790621028141 | 0.0573249 | 0.00795029 | 0 | 0.18509359328685704 | 44.680 |
| F | 17 | bank_B | 1.5708489208491683 | 0.0575249 | 0.00798034 | 0 | 0.1806531786022743 | 44.680 |
| F | 42 | bank_A | 1.3623467214879912 | 0.0174782 | 0.00904513 | 0 | 0.5408689004998319 | 42.267 |
| F | 42 | bank_B | 1.3966281786767667 | 0.0181106 | 0.00906996 | 0 | 0.5820480521741267 | 42.267 |
| F | 73 | bank_A | 1.5014007153917968 | 0.00219093 | 0.0100382 | 0 | 0.24106272416723948 | 61.613 |
| F | 73 | bank_B | 1.5317087052770122 | 0.00219843 | 0.0100178 | 0 | 0.18491569460850807 | 61.613 |

## Interpretation limits

- The table is descriptive; three paired seeds and a fixed short training budget do not establish general superiority or causality beyond the specified objective interventions.
- Raw feasibility is reported before repair. Feasibility does not establish distributional fidelity.
- Validation predictive utility is a fixed Ridge diagnostic and is not held-out test utility.
- Results are not used to tune weights or choose a production model.

## Reproducibility and artifacts

- Output directory: `C:\Users\balaj\ACL-TSG\timegan\results\phase45_joint_objective_ablation_20261203_211026_151390`
- Total wall seconds: 846.737; total process CPU seconds: 781.078.
- Each arm/seed directory contains stage checkpoints, raw/scaled generated samples, fixed diagnostic banks, per-stage metrics, loss/gradient diagnostics, batch/noise hashes, and run metadata.
