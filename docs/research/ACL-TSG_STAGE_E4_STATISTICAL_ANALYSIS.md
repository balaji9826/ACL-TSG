# ACL-TSG Stage E4 — Exploratory Paired Statistical Analysis

**Date:** 2026-12-09
**Experimental Unit:** `N = 5` independent matched RNG seeds (`[17, 42, 73, 101, 202]`), pairing `ACL-TSG` (validation-selected `w in {0.0, 0.1}`) against `Baseline TimeGAN` (`w = 0.0`) on identical data splits, scalers, initialization streams, and evaluation settings. Generated rows (`4,368` per run) are **never** treated as independent observations.

---

## 1. Methodological Scope & Exploratory Classification

- **Assumption Checks (`Shapiro-Wilk` on paired differences `d_i = ACL_i - Base_i`):** For every metric with non-zero variance across the `5` pairs (`14` of `16` metrics), Shapiro-Wilk `p`-values ranged from `0.0660` (`total_variance`) to `0.9294` (`effective_covariance_rank`), failing to reject normality at `alpha = 0.05` (while acknowledging low normality-test power at `N = 5`). Paired two-sided Student's *t*-tests (`df = 4`) and 95% *t*-intervals are therefore reported alongside exact two-sided Wilcoxon signed-rank *p*-values.
- **Strictly Exploratory Classification:** Because `N = 5` yields a minimum exact two-sided Wilcoxon *p*-value of `2 / 2^5 = 0.0625 > 0.05` and includes one tie (`seed = 17` where validation selected `w = 0.0`, reducing effective non-zero differences to `n_eff = 4` -> minimum exact Wilcoxon `p = 0.125`), **no result in Stage E4 establishes confirmatory statistical significance at `p < 0.05`**.

---

## 2. Complete Paired Statistical Table (`ACL-TSG - Baseline`, Repaired Unless Noted)

| Metric | Base Med (IQR) | ACL Med (IQR) | Mean Delta `d_bar ± s_d` | 95% Paired *t*-CI (`df=4`) | Shapiro *p* | Exploratory *t*-p | Exploratory Wilcoxon *p* | W/L/T (`imp/wors/eq`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Raw Built-in Viol. | `485.0 (571.0)` | `485.0 (567.0)` | `-5.000 ± 7.141` | `[-13.867, +3.867]` | `0.0759` | `0.1925` | `0.2500` | `3 / 0 / 2` |
| Repaired Built-in Viol. | `0.0 (0.0)` | `0.0 (0.0)` | `+0.000 ± 0.000` | *Zero diff* | — | *Omitted* | *Omitted* | `0 / 0 / 5` |
| Soft Vol Viol. (`<2M`) | `96.0 (89.0)` | `92.0 (87.0)` | `-2.800 ± 2.280` | `[-5.631, +0.031]` | `0.8140` | `0.0516` | `0.1250` | `4 / 0 / 1` |
| Return Mean W1 | `0.02042 (0.00598)` | `0.02040 (0.00606)` | `-0.000003 ± 0.000064` | `[-0.000083, +0.000077]` | `0.6725` | `0.9304` | `1.0000` | `2 / 2 / 1` |
| Close Log-Return W1 | `0.00703 (0.00043)` | `0.00703 (0.00040)` | `+0.000008 ± 0.000012` | `[-0.000006, +0.000022]` | `0.6818` | `0.1965` | `0.2500` | `1 / 3 / 1` |
| Close Level W1 | `755.25 (5.92)` | `755.18 (6.28)` | `-0.0071 ± 0.1327` | `[-0.1719, +0.1577]` | `0.6859` | `0.9105` | `1.0000` | `2 / 2 / 1` |
| Return Corr MAE | `0.51890 (0.03096)` | `0.51868 (0.03124)` | `-0.000172 ± 0.000133` | `[-0.000336, -0.000007]` | `0.3618` | `0.0444` *(expl.)* | `0.1250` | `4 / 0 / 1` |
| Rolling Vol W1 | `0.00138 (0.00023)` | `0.00141 (0.00023)` | `+0.000009 ± 0.000017` | `[-0.000013, +0.000030]` | `0.6874` | `0.3206` | `0.3750` | `1 / 3 / 1` |
| Close ACF(1) Abs Err | `0.77900 (0.03732)` | `0.77900 (0.04105)` | `-0.000437 ± 0.001396` | `[-0.002170, +0.001297]` | `0.8242` | `0.5229` | `0.8750` | `2 / 2 / 1` |
| Effective Rank | `3.8966 (0.3086)` | `3.8840 (0.3288)` | `+0.00322 ± 0.01255` | `[-0.01236, +0.01880]` | `0.9294` | `0.5967` | `0.8750` | `2 / 2 / 1` |
| Total Variance | `23.285 (1.609)` | `23.255 (1.521)` | `+0.0104 ± 0.0457` | `[-0.0464, +0.0671]` | `0.0660` | `0.6388` | `1.0000` | `2 / 2 / 1` |
| Top-1 Eig Share | `0.4773 (0.0687)` | `0.4773 (0.0727)` | `-0.00017 ± 0.00144` | `[-0.00196, +0.00161]` | `0.7549` | `0.8025` | `0.8750` | `2 / 2 / 1` |
| Pairwise RMS Dist | `1.0864 (0.0604)` | `1.0856 (0.0610)` | `+0.00029 ± 0.00105` | `[-0.00101, +0.00159]` | `0.3454` | `0.5708` | `0.8750` | `2 / 2 / 1` |
| Near-Dup `@0.01` | `0.0000 (0.0000)` | `0.0000 (0.0000)` | `+0.00000 ± 0.00000` | *Zero diff* | — | *Omitted* | *Omitted* | `0 / 0 / 5` |
| TSTR Close RMSE | `0.02173 (0.00174)` | `0.02169 (0.00170)` | `-0.000001 ± 0.000034` | `[-0.000044, +0.000041]` | `0.4374` | `0.9308` | `1.0000` | `2 / 2 / 1` |
| TSTR Mean RMSE | `0.12893 (0.00892)` | `0.12828 (0.00926)` | `-0.000137 ± 0.000395` | `[-0.000628, +0.000353]` | `0.7871` | `0.4808` | `0.6250` | `2 / 2 / 1` |

---

## 3. Interpretation: Exploratory Patterns vs. Confirmed Null Effects

1. **Directional Soft-Rule Benefit (Consistent on Active Seeds, Small Effect Size):** Every active `w=0.1` run (`4/4`: seeds `42, 73, 101, 202`) lowered soft volume `< 2M` violations (`d_bar = -2.80`, `-3.6%` relative reduction; exploratory `t_p = 0.0516`, exact Wilcoxon `p = 0.125`). Raw pre-repair built-in OHLCV violations also decreased or tied in `5/5` seeds (`-5.00` mean delta), while deterministic `repair_ohlcv` removed all remaining built-in violations in both models (`0.00 ± 0.00`).
2. **Return Correlation MAE (`-0.034%`, Exploratory Parametric `t_p = 0.0444`, Non-Significant Exact Wilcoxon `p = 0.125`):** While `return_correlation_mae` decreased slightly in all `4/4` `w=0.1` seeds (`-0.000172 ± 0.000133`), the effect magnitude (`0.034%`) is negligible compared to inter-seed variance (`SD = 0.0396`, `~230x` larger than the mean difference), and exact non-parametric Wilcoxon testing (`p = 0.125`) does not confirm significance.
3. **Null Effect on Diversity, Temporal ACF, Marginal W1, and TSTR Utility (`H1` & `H2` Confirmed):** Across all `5` seeds, effective covariance rank (`d_bar = +0.0032`, `t_p = 0.597`), close `ACF(1)` error (`t_p = 0.523`), marginal return W1 (`t_p = 0.930`), and `TSTR` RMSE (`t_p = 0.931`) show zero practical separation between Baseline and ACL-TSG at `lambda = 0.1`.
