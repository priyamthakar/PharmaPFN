# PROTOCOL LOCK — ReleasePFN

**Status:** Amended per pre-implementation methodology review and locked prior to implementation/GPU execution (2026-12-02 IST).  
**Compute budget:** 6–10 hours on 1× NVIDIA A100 80 GB. Exact optimizer step budget `S` is derived from measured wall time via `06_a100_pilot_and_budget.py`.  
**Pre-training A100 step-budget lock (2026-12-03 IST, locked prior to Arm 1 step 1):** Measured on NVIDIA A100-SXM4-80GB (`torch 2.15.0+cu132`, eager BF16, `batch_size=32`, `grad_accum=1`, `prefetch_workers=8`): median `0.3016 s/step`, conservative `1.15 × max = 0.3518 s/step`, peak memory `23.97 GB` ([dev_full_a100_prefetch8.json](results/pilot/dev_full_a100_prefetch8.json)). The initial pilot JSON used a pre-measurement `1.50 h` eval placeholder (`recommended_max_steps = 20,408`); the subsequent 50-split representative GPU eval timed at `0.0839 s/split` (~2.5 min per 1,808-split checkpoint; actual Arm 1 eval was `55.8 s`), yielding an estimated `0.60 h` eval + sensitivity duration (`results/pilot/budget_decision.json`) and revising the post-training eval + sensitivity + transfer reserve to `0.75 h` out of `9.50 h` (`available = 31,500 s`, budget formula ceiling `floor((31,500 - 81.75) / (4 × 0.351793)) = 22,327`). All four matched factorial arms (`generic`, `kinetics_only`, `assay_shift_only`, `full`) were therefore locked identically to **`S = 22,000`** (`warmup_steps = 1,320`, `eval_every = 1,100`, `seed = 20261202`; recorded in `results/pilot/budget_decision.json`).  
**Target venues:** *Journal of Controlled Release*, *Molecular Pharmaceutics*, *International Journal of Pharmaceutics*.

---

## 1. Pre-Registered Research Questions (RQs)

1. **RQ1 · Early-Timepoint & Zero-Shot Trajectory Forecasting:**
   On locked **LODGO** (Leave-One-Drug-Polymer-Group-Out, 34 `DP_Group`s) and **LOFO** (Leave-One-Formulation-Out, 181 `Experimental_index` formulations) splits across `K_early ∈ {0, 1, 2, 3, 5}` revealed positive-time target points ($t > 0$), does synthetic-pretrained `ReleasePFN` outperform mechanistic curve fits and K-aware GBDT/linear baselines on MAE, RMSE, Spearman rank correlation, and trajectory $f_2$ similarity?
2. **RQ2 · 2×2 Matched Factorial Prior Ablation:**
   Train four parameter-matched arms (`configs/dev_4m.json`) under identical immutable episode scaffolds, common random numbers, effective batch size, and common final step `S`:
   - `generic`: Kinetics OFF, Simulated Group/Assay Shift OFF
   - `kinetics_only`: Kinetics ON, Simulated Group/Assay Shift OFF
   - `assay_shift_only`: Kinetics OFF, Simulated Group/Assay Shift ON
   - `full`: Kinetics ON, Simulated Group/Assay Shift ON
   Evaluate the **common final step `S`** across all four arms for the primary factorial contrast (plus a second paired training seed if A100 budget remains; secondary 13M flagship is contingent on spare compute).
3. **RQ3 · Comparison vs. Mechanistic & Tabular Baselines (Matched-Context Primary + All-Source Sensitivity):**
   Compare `ReleasePFN` on identical frozen `eval_splits.json` manifests (identical sampled source rows, `K_early` rows, and future query grid) against:
   - `MeanCurveBaseline` (interpolated source-cohort mean curve over `log1p(t)` with flat tails)
   - `MechanisticCurveFitBaseline` (zero-origin 2-parameter Weibull `1 - exp(-(t/tau)^beta)` bounded via source-pooled priors for `K_early >= 2`; falls back cleanly to `MeanCurveBaseline` when `K_early < 2`)
   - `RidgeBaseline` and `ResidualRidgeBaseline` (source Ridge adjusted solely by shrunk early observed residuals)
   - `LightGBMBaseline` and `XGBoostBaseline` (K-aware gradient boosting trained on pseudo-target source curves with identical early-prefix summaries `[last_obs_t, last_obs_y, early_slope, k_obs]`)
   Also run an explicit **`--all-source` sensitivity** for conventional baselines so the PFN context window never masks conventional models' full-data performance.
4. **RQ4 · Similarity Forecast Endpoints & Group-Level Conformal Bounds:**
   Report raw pointwise forecasts vs. separate whole-curve PAVA monotonic-projected forecasts (`project_monotonic_release`) on:
   - **`f2_all` (Primary similarity score):** All future target query points on explicit `[0, 100]` scale.
   - **`f2_ema85` (Secondary EMA-style sensitivity):** Distinct sorted positive times up to and including the first timepoint where **either** observed or predicted exceeds `85.0` (strict `>`), returning `NaN` if `< 3` points remain and logging eligible denominators per model and `K`.
   - **`f2_ge_50_rate` (Forecast success rate):** Fraction of eligible curves with `f2 >= 50.0` (explicitly reported as a trajectory forecast metric, never conflated with regulatory bioequivalence "FDA decision accuracy").
   - **Calibration & group-level split-conformal `f2` lower bound:** Empirical 90% pointwise coverage, width, Winkler score, CRPS, NLL, and a finite-sample 90% group-level conformal lower bound ($m \ge 9$ disjoint calibration groups taking group-max score $S_g = \max_{i \in g}(b_i - f_{2,\text{obs},i})$, subtracting the $\lceil 0.9(m+1)\rceil$-th order statistic; returning `-inf` / invalid if $m < 9$).
5. **RQ5 · Zero-Leakage, Descriptor Collisions & Cross-Corpus External Transfer:**
   - **Zero real data in pretraining:** All synthetic training and validation shards come purely from `priors.py`.
   - **No pre-baked summary leakage:** Strip `T=0.25`, `T=0.5`, and `T=1.0` summary columns from `Dataset_17_feat.csv` prior to any preprocessing; genuine measurements at those times appear solely via the causal `K_early` reveal rule.
   - **Duplicate & collision auditing:** Resolve duplicate `(Experimental_index, Time)` records cleanly before indexing, report exact zero `curve_id` / LODGO `group_id` overlaps, record LOFO `n_same_group_siblings`, and report SHA-256 static formulation vector hash collisions via `audit_split_leakage()`.
   - **External transfer audit (`microsphere_lit_ext.npz`):** Verified cumulative drug-release curves extracted read-only from `E:\Microsphere model`, requiring `is_cumulative is True`, explicit convertible units, deduplication by `(doi, formulation_label, condition, time_days)`, non-fabricated missing features (`NaN`), and explicit DOI overlap audit against Bannigan et al.

---

## 2. Locked Data, Splitting, and Scoring Rules

1. **Duplicate resolution & scale:** Deduplicate `(curve_id, time_days)` prior to assigning row IDs. Preserve real release observations above `1.0` (up to `1.07` in Bannigan) as primary targets, with `[0, 1]` label clipping evaluated only as a sensitivity check. Track `scale="fraction"` / `"percent"` explicitly in metadata—never infer scale heuristically.
2. **Curve-level frozen source context:** Reserve **`k_max = 5`** context slots for target early observations so `max_src_rows = max_ctx_len - 5` (`155` smoke, `251` dev, `315` full). Freeze a `sha256`-seeded `group_id`-stratified round-robin ordering of eligible source curves and pack **whole trajectories** while they fit within `max_src_rows`. Keep the exact `src_row_ids` frozen identically across all `K_early ∈ {0, 1, 2, 3, 5}` and model arms, and mask unused target slots with `ctx_valid=False`.
3. **Positive-time `K_early` reveal:** Exclude `t == 0` from evaluation targets. For distinct sorted positive times `pos_times` (`t > 0`), reveal the first `K_early` distinct positive timepoints when `n_pos >= K + 2` (for `K > 0`, or `n_pos >= 3` for `K == 0`) and evaluate strictly on future times `pos_times[K:]`.
4. **Raw query invariance vs. whole-curve PAVA:** Raw `ReleasePFN` predictions depend strictly on context + single query point (via `log1p(time_days)`, zero query-horizon leakage). Whole-curve PAVA isotonic projection is evaluated and reported separately as a trajectory post-processor because pooling depends on the full future query grid.
5. **Statistical inference:** Average metrics across future points within each curve, then across curves within each `group_id`. Use common eligible denominators for every paired contrast, reporting 95% group-clustered bootstrap intervals (`1,000` resamples) and two-sided paired Wilcoxon tests across groups.
