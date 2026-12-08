# ReleasePFN — Complete Paper Results & Verification Summary

**Date:** 2026-12-03 IST  
**Hardware / Environment:** 1× NVIDIA A100-SXM4-80GB (`torch 2.15.0+cu132`, CUDA 13.2, cuDNN 92600, eager BF16, `prefetch_workers=8`, `dev_4m` = `4,974,436` parameters)  
**Pre-training Compute Lock:** `S = 22,000` optimizer steps/arm (`704,000` synthetic episodes/arm, `2.82M` episodes total; `batch_size=32`, `warmup=1,320`, `eval_every=1,100`, `seed=20261202`; wall time `7h 37m` total for all 4 matched factorial arms + primary evals + `bag8` + salt sensitivities + aggregation)  
**Zero Real-Data Pretraining & Audited Split Boundaries:** Pretrained 100% on synthetic trajectories (`priors.py`). Frozen benchmark splits (`eval_splits.json`, `1,808` splits = `899` LODGO + `899` LOFO + `10` external) pass all index-disjointness audits (`curve_id_overlap=0`, `lodgo_group_id_overlap=0`, `valid=true`, while flagging `869/899` eligible / `367/899` packed permitted LOFO siblings and `6` distinct LOFO static-descriptor hash-collision pairs for transparency) and completeness audits (`3,616` curve rows × `16` models = `57,856` primary rows, `all_complete=true`).

---

## 1. Headline Finding — 2×2 Matched Factorial Prior Ablation (RQ2)

All four arms share bitwise-identical episode scaffolds, covariates, sampling times, `K_early`, and optimizer step budget (`S = 22,000`). Metrics are **group-macro averages** (averaged across future timepoints within each curve, then across curves within each of `34` `DP_Group`s, with `1,000` group-clustered bootstrap resamples and two-sided paired Wilcoxon tests across groups).

### Table 1 · LODGO (Leave-One-Drug-Polymer-Group-Out, 34 groups, 899 splits, Bounded PAVA `[0, 1]`)

| Arm (`Kinetics / Assay Shift`) | MAE `K=0` | MAE `K=1` | MAE `K=2` | MAE `K=3` | MAE `K=5` | $f_2$ `K=5` | `cov90` `K=5` (raw) | `CRPS` `K=5` (raw) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `generic` (Off / Off) | 0.2746 | 0.2819 | 0.2512 | 0.2410 | 0.2323 | 33.41 | 0.4759 | 0.1892 |
| `kinetics_only` (On / Off) | 0.3073 | 0.3403 | 0.3161 | 0.3040 | 0.2862 | 28.08 | 0.4464 | 0.2333 |
| **`assay_shift_only` (Off / On)** | **0.2608** | **0.2675** | **0.2162** | **0.2049** | **0.1856** | **38.88** | 0.6166 | **0.1438** |
| `full` (On / On) | 0.2869 | 0.2901 | 0.2415 | 0.2329 | 0.2058 | 35.23 | **0.6342** | 0.1560 |

### Table 2 · 2×2 Factorial Contrasts on LODGO (Bounded PAVA, 34 groups, `seed = 20261202`; all $p$-values nominal)

| `K_early` | Metric | Contrast | Estimate | 95% Group-Bootstrap CI | Nominal Paired Wilcoxon $p$ |
|---:|---|---|---:|---|---:|
| 0 | MAE | `assay_shift_main` | −0.0171 | `[−0.0342, −0.0009]` | 0.1126 |
| 2 | MAE | `assay_shift_main` | **−0.0548** | `[−0.0724, −0.0391]` | **$8.9 \times 10^{-8}$** |
| 2 | MAE | `kinetics_main` | +0.0451 | `[+0.0217, +0.0674]` | $9.7 \times 10^{-4}$ |
| 2 | MAE | `interaction` (A×B, exploratory) | −0.0396 | `[−0.0748, −0.0061]` | 0.0408 |
| 3 | MAE | `assay_shift_main` | **−0.0536** | `[−0.0732, −0.0354]` | **$1.7 \times 10^{-6}$** |
| 5 | MAE | `assay_shift_main` | **−0.0636** | `[−0.0841, −0.0448]` | **$2.8 \times 10^{-7}$** |
| 5 | MAE | `kinetics_main` | +0.0370 | `[+0.0088, +0.0670]` | 0.0313 |
| 5 | MAE | `interaction` (A×B, exploratory) | −0.0337 | `[−0.0654, −0.0017]` | 0.0526 (suggestive) |
| 5 | `f2_all` | `assay_shift_main` | **+6.31** | `[+4.18, +8.71]` | **$1.7 \times 10^{-6}$** |
| 5 | `CRPS` | `assay_shift_main` | **−0.0613** | `[−0.0795, −0.0441]` | **$8.9 \times 10^{-8}$** |
| 5 | `cov90` | `assay_shift_main` | **+0.1643** | `[+0.1020, +0.2265]` | **$2.8 \times 10^{-5}$** |

- **Takeaway:** Simulated group/assay shift (Factor B) is the dominant driver of early-timepoint pharmaceutical transfer: while the literal zero-shot (`K=0`) main effect was smaller (`−0.0171` MAE, nominal $p = 0.1126$), by `K=5` it cut LODGO MAE by **6.36 percentage points of fractional release** (nominal $p = 2.8 \times 10^{-7}$), raised $f_2$ by **+6.31**, cut CRPS by **−0.0613**, and lifted raw 90% coverage by **+16.4 percentage points**. The kinetics-prior main effect (averaged across both assay-shift settings; kinetics-on arms retain a 20% generic family mixture in `priors.py`) increased LODGO `K=5` MAE by **+3.70 percentage points** (nominal $p = 0.0313$), with the direct `kinetics_only − generic` contrast reaching **+5.39 percentage points** (nominal paired $p = 0.0041$). The A×B interaction (`K=5`: `−0.0337`, 95% CI excluding zero, nominal $p = 0.0526$; `K=2`: `−0.0396`, nominal $p = 0.0408$) is treated as exploratory/suggestive amid multiple contrasts, metrics, and `K` under **one training seed (`seed = 20261202`)**.

---

## 2. Comparison Against Mechanistic & Tabular Baselines + `K=2` Crossover (RQ1, RQ3)

### Table 3 · Group-Macro MAE & `f2_all` vs. Matched-Context and All-Source Baselines (Bounded PAVA)

| Regime | Model | MAE `K=0` | MAE `K=2` | MAE `K=3` | MAE `K=5` | $f_2$ `K=2` | $f_2$ `K=5` |
|---|---|---:|---:|---:|---:|---:|---:|
| **LODGO** | `ReleasePFN (assay_shift_only)` | 0.2608 | **0.2162** | **0.2049** | 0.1856 | 33.71 | 38.88 |
| **LODGO** | `ReleasePFN (full)` | 0.2869 | 0.2415 | 0.2329 | 0.2058 | 30.90 | 35.23 |
| **LODGO** | `ReleasePFN (full_bag8, exploratory)` | 0.2511 | 0.2202 | 0.2117 | 0.1948 | 32.89 | 36.32 |
| **LODGO** | Matched `XGBoost` | **0.2256** | 0.2268 | 0.2177 | 0.2145 | 32.51 | 34.52 |
| **LODGO** | Matched `LightGBM` | 0.2258 | 0.2514 | 0.2225 | 0.2215 | 30.91 | 33.98 |
| **LODGO** | Matched `Ridge` | 0.2828 | 0.2259 | 0.2179 | 0.2020 | **33.80** | 36.82 |
| **LODGO** | Matched `Mechanistic Fit (Weibull)` | 0.2673 | 0.3175 | 0.2064 | **0.1519** | 26.13 | **42.91** |
| **LODGO** | All-Source `LightGBM` (sensitivity) | *0.1621* | *0.1435* | *0.1346* | *0.1188* | *41.41* | *47.04* |
| **LOFO** | `ReleasePFN (assay_shift_only)` | 0.2436 | **0.2005** | **0.1864** | 0.1733 | 35.72 | 41.05 |
| **LOFO** | Matched `XGBoost` | 0.2104 | 0.2055 | 0.1901 | 0.1847 | **36.05** | 39.33 |
| **LOFO** | Matched `LightGBM` | **0.2085** | 0.2278 | 0.1983 | 0.1977 | 34.19 | 37.73 |
| **LOFO** | Matched `Mechanistic Fit (Weibull)` | 0.2597 | 0.3176 | 0.2065 | **0.1520** | 26.12 | **42.91** |
| **LOFO** | All-Source `LightGBM` (sensitivity) | *0.0946* | *0.0921* | *0.0898* | *0.0739* | *51.43* | *58.10* |

### Honest Paired-Test Qualifications & Actionable `K=2` Crossover
- **Matched ML baselines (`K ∈ {2, 3, 5}`):** `assay_shift_only` achieved lower mean MAE than matched `XGBoost`, `LightGBM`, and `Ridge` in **all 18/18 comparisons** across LODGO and LOFO, though **none reached nominal two-sided Wilcoxon $p < 0.05$** (smallest $p = 0.0570$ vs. `Ridge` at LOFO `K=3`; `p = 0.0752` vs. `LightGBM` at LODGO `K=2`).
- **Actionable `K=2` Crossover vs. Mechanistic Weibull Fit:**
  - At **`K=2`**, `assay_shift_only` significantly outperformed matched `Mechanistic Fit` by **−0.1014 MAE** (`95% CI [−0.1584, −0.0424]`, Wilcoxon **$p = 0.0020$**; $+7.58$ $f_2$, $p = 0.0015$) on LODGO and **−0.1171 MAE** ($p = 0.0008$; $+9.60$ $f_2$, $p < 0.0001$) on LOFO, winning on **22 / 34 held-out drug–polymer groups** ([table_lodgo_k2_group_crossover.csv](results/paper_tables/table_lodgo_k2_group_crossover.csv)).
  - The largest gains occur on **long-horizon depots sampled within 4–24 hours** (`t_2 = 0.17–0.96 d`, remaining horizon `29–97 d`), where two-point Weibull fitting is ill-conditioned: `PTX-PLA-co-PALA` (`0.173` vs `0.731`), `TAA-PLGA-co-PALA` (`0.311` vs `0.856`), `QRC-PCL` (`0.121` vs `0.414`), `LTZ-PLGA` (`0.101` vs `0.360`), `PTX-PLGA` (`0.231` vs `0.479`), and `CBD-PLGA` (`0.081` vs `0.294`).
  - By **`K=5`**, direct Weibull fitting overtakes `assay_shift_only` on LODGO (`0.1519` vs `0.1856`, $\Delta = +0.0336$, nominal $p = 0.0343$).
- **All-source context-window gap:** All-source `LightGBM` substantially outperforms all matched-context models (e.g., LODGO `K=5` MAE `0.1188` vs `0.1856`, nominal $p < 10^{-4}$; LOFO `K=0` MAE `0.0946` vs `0.2085` matched `LightGBM`), reflecting full-corpus training size and—in LOFO—co-occurring higher packed sibling exposure (`40.9%` in the frozen 251-row context vs `96.7%` eligible in the full corpus; [table_lofo_sibling_stratified.csv](results/paper_tables/table_lofo_sibling_stratified.csv)).

---

## 3. Distributional Calibration, 8-Bag Context Mixture & Conformal $f_2$ Audit (RQ4)

### Table 4 · Raw Marginal Uncertainty & Exploratory 8-Bag Mixture (`full_bag8`, `<= 251` rows/bag)

| Regime | Model | `K=0` `cov90` / `width90` / `CRPS` / `NLL` | `K=5` `cov90` / `width90` / `CRPS` / `NLL` | Source Row Coverage / Sibling Exposure |
|---|---|---|---|---|
| **LODGO** | `assay_shift_only` (single) | `0.645` / `0.625` / `0.203` / `+0.519` | `0.617` / `0.418` / `0.144` / `+0.257` | `7.27%` / `0.0%` |
| **LODGO** | `full` (single) | `0.622` / `0.612` / `0.231` / `+0.776` | `0.634` / `0.459` / `0.156` / `+0.367` | `7.27%` / `0.0%` |
| **LODGO** | **`full_bag8` (8 bags)** | **`0.853`** / `0.870` / **`0.169`** / **`+0.015`** | **`0.869`** / `0.654` / **`0.126`** / **`−0.319`** | **`58.0%`** / `0.0%` |
| **LOFO** | `full` (single) | `0.630` / `0.584` / `0.218` / `+0.675` | `0.642` / `0.446` / `0.150` / `+0.288` | `6.64%` / `40.9%` |
| **LOFO** | **`full_bag8` (8 bags)** | **`0.867`** / `0.861` / **`0.156`** / **`−0.082`** | **`0.875`** / `0.653` / **`0.119`** / **`−0.373`** | **`53.0%`** / **`96.7%`** |

- **8-Bag Mixture Scope Note:** `full_bag8` averages predictive distributions across 8 disjoint/resampled source contexts evaluated with the **same single checkpoint**, widening intervals through between-context disagreement alongside higher source-row exposure (`58.0%` LODGO / `53.0%` LOFO) and `96.7%` LOFO sibling exposure; it therefore reflects context-sampling variability and expanded source coverage rather than isolated parameter/epistemic uncertainty.
- **Conformal $f_2$ Lower Bounds (Explicit Qualification):** With `34` `DP_Group`s (`17` calibration / `17` test), the finite-sample 90% group-level conformal quantile takes the **maximum** (`17th` of `17`) calibration group residual. Across `40` valid bounded-PAVA Bannigan strata ([conformal_f2_audit.json](results/final_stats/conformal_f2_audit.json), [table_conformal_f2_summary.csv](results/paper_tables/table_conformal_f2_summary.csv)), empirical whole-group coverage ranged from **`76.5%` to `100.0%`** (`17/17` in 25 strata, `16/17` in 6, `15/17` in 8, and `13/17 = 76.5%` in 1 stratum: `generic`, LODGO, `K=0`, `q_hat = 29.10`; `11/17 = 64.7%` raw). Across those strata, `q_hat` ranged from **`29.10` to `67.52`**, **2,441 / 3,056 (`79.9%`)** repeated curve evaluations (across models and `K`) had negative lower bounds, the maximum lower bound was **`43.83`**, and **0 / 3,056 (`0.0%`) certified $f_2 \ge 50$**. Coverage is reported strictly as empirical performance on one post-forecast group partition (where calibration and test target groups can share overlapping labeled source contexts, so a prospective deployment guarantee would require an exchangeability argument for that design), and improved mean $f_2$ demonstrates improved trajectory forecasting rather than regulatory bioequivalence certification. External 3-group conformal bounds are properly flagged `valid=False`.

---

## 4. Physical Bounds, Long-Horizon Extrapolation (`> 120 d`), Salt Stability & External Transfer (RQ5)

- **Raw vs. Unbounded PAVA vs. Bounded PAVA (`[0, 1]`):** On LODGO `K=0`, `assay_shift_only` MAE progressed `0.2719` (raw) → `0.2717` (upper-unbounded PAVA, which already enforces `clip_low = 0.0`) → `0.2608` (bounded PAVA `[0, 1]`), isolating the added **upper cap of `1.0`** after isotonic projection as the primary source of post-processing MAE reduction ([table_pointwise_pava_and_horizon_sensitivity.csv](results/paper_tables/table_pointwise_pava_and_horizon_sensitivity.csv)).
- **Mechanistic Saturation Beyond Synthetic Horizon (`t > 120 d`, Single-Group Case Study) vs. Full-Cohort `> 1.0` Rate:**
  - *Within `t > 120 d` (`114` query observations across `6` curves [`138`–`143`], all in a single `DP_Group`, `PTX-PVL-co-PAVL`):* Point-weighted bounded-PAVA MAE for `full` vs. `assay_shift_only` was **`0.1094` vs. `0.2099`** at `K=0` (raw: `0.1094` vs. `0.3202`) and **`0.1114` vs. `0.2160`** at `K=5` (raw: `0.1114` vs. `0.4020`). Within these `114` long-horizon points at `K=5`, `assay_shift_only` exceeded `1.0` on **`55/114` (`48.25%`, max `1.6584`)** whereas `full` exceeded `1.0` on **`0/114` (`0.00%`, max `0.9020`)**. Because all `6` curves belong to one drug–polymer group, this is reported as a single-group extrapolation case study.
  - *Across all `2,693` LODGO `K=5` query points (entire 34-group cohort):* Raw `> 1.0` exceedance dropped from **`10.10%` (`272/2,693`, max `1.6584`)** under `assay_shift_only` to **`0.82%` (`22/2,693`, max `1.0410`, within Bannigan's `1.07` observed ceiling)** under `full`.
- **Curve-Code Salt Stability (`full` arm, LODGO bounded PAVA):** `salt=0` vs `salt=101` vs `salt=202` varied by **< 0.0015 MAE** across every `K` (`K=0`: `0.2869 / 0.2868 / 0.2866`; `K=5`: `0.2058 / 0.2062 / 0.2067`).
- **Sparse-Metadata External Transfer (`microsphere_lit_ext`, 4 curves in 3 DOI groups, `95.60%` missing feature entries; `K=2` has `2` curves in `1` DOI):** Results vary sharply across `K_early ∈ {0, 1, 2}` ([final_stats/summary_by_regime.csv](results/final_stats/summary_by_regime.csv), [table_microsphere_lit_ext_mae_ci.csv](results/paper_tables/table_microsphere_lit_ext_mae_ci.csv), [table_external_per_curve.csv](results/paper_tables/table_external_per_curve.csv)): at **`K=0`** (`n=4`), `MeanCurve` (`0.2598`) and matched `XGBoost` (`0.2693`) beat `full` (`0.3436`, `full_bag8` `0.2935`); at **`K=1`** (`n=4`), `full` achieved group-macro MAE **`0.2196`** ($f_2$ `41.98`, `full_bag8` `0.1831`) vs. `assay_shift_only` **`0.4088`** ($f_2$ `20.81`), `MeanCurve` `0.2911`, and matched `XGBoost` `0.3633` (while all-source `XGBoost` reached `0.1545` in `final_stats/summary_by_regime.csv`); and at **`K=2`** (`n=2` curves in `1` DOI), `full` (`0.3913`, $f_2$ `21.48`) ranked last behind `MeanCurve` (`0.0216`), `Weibull` (`0.0269`), `kinetics_only` (`0.1701`), and `assay_shift_only` (`0.1799`). Because `n ≤ 4` curves across `≤ 3` DOIs and Bannigan row-level DOIs are unavailable, this is reported strictly as an exploratory sparse-metadata stress test.
- **Curve `100` (`PTX-PLGA`) Tail-Bin Failure Trace (`generic`, LODGO `K=0`, `t = 92.69 d`):** Raw `SA-V = 7,058.82` vs. context mean `50.5 ± 66.9` produced `z = +104.83` (clamped to `+100`), saturating bin 99 (`p = 0.846`, raw predicted mean `2.490`, 90% PI `[1.473, 4.118]`, observed `0.27`). See Section 5 below for the 4-arm `log1p(MW, SA-V, Drug_Mw, TPSA)` test across all 34 groups and with `PTX-PLGA` omitted.

---

## 5. Post-Hoc 4-Arm `log1p(Polymer_MW, SA-V, Drug_Mw, Drug_TPSA)` Sensitivity (LODGO `K ∈ {0, 5}`)

Applying `log1p` to the four positive heavy-tailed physical descriptors at inference time (retrospectively selected post-hoc transform evaluated on identical frozen contexts and locked `S=22,000` weights; [table_log1p_descriptor_sensitivity.csv](results/paper_tables/table_log1p_descriptor_sensitivity.csv)) is associated with lower MAE across all four arms at `K=5` **both across all 34 groups (`−0.0032` to `−0.0125` bounded-PAVA MAE) and with `PTX-PLGA` omitted (`−0.0015` to `−0.0125` across 33 groups)**, indicating the observed sensitivity extends beyond the single group that motivated the trace:

| Arm | `K` | Variant | Scope | Locked MAE | `log1p` MAE | $\Delta\text{MAE}$ | Nominal Wilcoxon $p$ | $\Delta f_2$ | `cov90` (Base → `log1p`) |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `generic` | 0 | `raw` | All 34 groups | 0.3004 | 0.2724 | **−0.0280** | **0.0153** | +1.07 | `0.612 → 0.639` |
| `generic` | 0 | `raw` | Excl. `PTX-PLGA` (33) | 0.2943 | 0.2704 | **−0.0239** | **0.0253** | +1.05 | `0.609 → 0.636` |
| `kinetics_only` | 0 | `pava_mono` | All 34 / Excl. `PTX-PLGA` | 0.3073 / 0.3055 | 0.2955 / 0.2936 | −0.0118 / −0.0120 | 0.736 / 0.724 | +0.73 / +0.79 | `0.515 → 0.560` |
| `assay_shift_only` | 5 | `pava_mono` | All 34 groups | 0.1856 | **0.1731** | **−0.0125** | 0.0643 | **+1.78** | **`0.617 → 0.691`** |
| `assay_shift_only` | 5 | `pava_mono` | Excl. `PTX-PLGA` (33) | 0.1865 | **0.1740** | **−0.0125** | 0.0767 | **+1.89** | **`0.613 → 0.688`** |
| `full` | 5 | `pava_mono` | All 34 / Excl. `PTX-PLGA` | 0.2058 / 0.2045 | 0.1984 / 0.1965 | −0.0073 / −0.0081 | 0.589 / 0.537 | +1.32 / +1.45 | `0.634 → 0.629` |

- **Interpretation:** Under this post-hoc transform, `generic` raw `K=0` MAE fell by `−0.0280` (nominal $p = 0.0153$; `−0.0239`, $p = 0.0253$ excluding `PTX-PLGA`) and `assay_shift_only` `K=5` raw `cov90` rose by **+7.4 percentage points** (`0.617 → 0.691`) with $+1.78$ $f_2$ (`MAE 0.1731`, nominal $p = 0.0643$), whereas `full` `K=5` raw `cov90` slipped slightly (`0.6342 → 0.6289`) and `kinetics_only` `K=5` bounded MAE moved by `−0.0032` (`−0.0015` excl. `PTX-PLGA`). Overall, the observed sensitivity (`0.0032–0.0125` bounded-PAVA MAE at `K=5`, `0.0015–0.0125` excl. `PTX-PLGA`) is secondary in magnitude to Factor B assay-shift pretraining (`−0.0636` MAE) and multi-context bagging (`bag8`).

---

## 6. Reproducibility & Artifact Manifest

- **Checkpoints (all 4 locked arms, `S = 22,000`, `seed = 20261202`):** `checkpoints/dev_4m_{generic,kinetics_only,assay_shift_only,full}_s20261202/checkpoint_final.pt` + `train_metrics.jsonl` (plus `full/checkpoint_best.pt`)
- **Primary Predictions & Pointwise Exports:** `results/release_pfn/*_predictions.csv` (`3,616` rows × 4) & `*_pointwise.csv.gz` (`32,048` rows × 4)
- **Aggregated Statistics & Audits:** `results/final_stats/{summary_by_regime,paired_stats_vs_baselines,factorial_ablation_2x2}.csv`, `{conformal_f2_audit,leakage_audit,completeness_audit}.json`
- **Sensitivities:** `results/bagged_sensitivity/`, `results/bagged_stats/`, `results/salt_sensitivity/`, `results/log1p_sensitivity/`
- **Paper Tables (`26` CSVs + `final_analysis_manifest.json`) & 300-DPI Figures (`8` PNGs):** `results/paper_tables/` and `results/paper_tables/figures/`
- **Pilot & Compute Provenance:** `results/pilot/{env_provenance,dev_full_a100_serial,dev_full_a100_prefetch4,dev_full_a100_prefetch8,budget_decision}.json`, `logs/master_22k.log`
