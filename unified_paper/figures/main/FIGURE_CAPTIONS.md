# PharmaPFN main figures: captions and build notes

The main figures are built by `unified_paper/scripts/build_main_figures.py`. That script writes PDF (fonts embedded as TrueType), SVG (live text) and 300-dpi PNG files. Every figure is 180 mm wide, and every label is 7–8 pt Arial. The same Okabe–Ito colour stands for the same factorial arm in every figure:

- generic: grey
- structural bundle (mixture only or kinetics only): orange
- shift bundle (batch only or assay-shift only): blue
- full: vermilion
- 8-bag ensemble or 3-seed ensemble: purple

PFN arms use solid lines, matched baselines dashed lines, and all-source baselines dotted lines.

Every plotted number comes from disk. Before saving, the script checks 98 headline values against expected values hard-coded from `UNIFIED_RESULTS_SUMMARY.md`, `MANUSCRIPT_BLUEPRINT.md` and the audited tables, and the build stops if any check fails.

Abbreviations:

- **PAVA**: pool-adjacent-violators isotonic projection of a predicted release curve, bounded to [0, 1].
- **EE**: encapsulation efficiency.
- **PDI**: polydispersity index.
- **LODGO**: leave-one-drug–polymer-group-out.
- **LOFO**: leave-one-formulation-out.
- **PI**: prediction interval.
- **BH**: Benjamini–Hochberg.

---

## Figure 1. Two independently pretrained alternating-attention PFNs and their paired 2 × 2 synthetic-prior factorial

**(A) Static cross-lab transfer.** FormulationPFN (4,110,948 parameters, FFN width 512) takes labelled rows from other publications plus *K* ∈ {0, 1, 3, 5, 10} labelled formulations from a held-out target study, and predicts a distribution for every remaining query formulation of that study. Each row token holds the descriptors plus two metadata fields: a target-study flag and a study code. The benchmark has 4 corpora, 9 endpoints and 1,965 study-disjoint folds.

**(B) Longitudinal release forecasting.** ReleasePFN (4,974,436 parameters, FFN width 768) takes source release curves from other drug–polymer groups plus the first *K*_early ∈ {0, 1, 2, 3, 5} timepoints of the target curve, and forecasts the rest of that curve. Each token holds the descriptors, log1p(*t*) and three metadata fields: a target-curve flag, a target-group flag and a curve code. Forecasts are projected with bounded [0, 1] isotonic PAVA. The benchmark has 34 drug–polymer groups and 1,798 LODGO + LOFO splits, plus a 4-curve external microsphere test.

- The curves in panel B are real data, not drawings. They are the packed source context and the target curve of LODGO split 122 (PRC-PLGA, curve 120, *K*_early = 3).
- That curve is the one with the highest final observed release among the four curves in Fig. 4C.

**(C) Shared backbone and factorial design.** Both networks use the same backbone, but each was pretrained separately:

- 8 pre-LN residual blocks, width *d* = 192, *H* = 6 heads.
- Feature self-attention runs within each row.
- Row attention lets every row read context rows only. Query rows never attend to other query rows.
- The output head is a 100-bin bar distribution with half-normal tails.

Each modality was pretrained in four arms that cross two prior bundles:

- **Factor A, structural bundle:** mixture families (FormulationPFN) or release-kinetic families (ReleasePFN).
- **Factor B, between-group shift bundle:** batch shifts (FormulationPFN) or assay shifts (ReleasePFN).

Pretraining used synthetic data only, with 30,000 optimiser steps per arm for FormulationPFN and 22,000 for ReleasePFN.

*Note.* The token grids, attention mask, bar-distribution shape and card stacks are schematic glyphs, not data.

## Figure 2. Factorial prior effects across both networks, physical regularity, and a long-horizon case study

**(A) FormulationPFN arms across K.** The y-axis is relative MAE: each fold's MAE divided by the DummyMedian MAE on the same fold.

- Values are task-balanced means over publication × task clusters, with 95% cluster-bootstrap CIs (1,000 resamples, seed 42).
- Each *K* has 393 folds from 78 publications.
- The dashed line marks the dummy median (relative MAE = 1).

**(B) Paired main effects at K = 10, per endpoint.** Each point is a main effect on MAE as a percentage of the factor-off MAE, with its 95% CI. Filled markers have BH *q* < 0.05.

- The shift bundle lowers MAE on 9/9 endpoints (5/9 with BH *q* < 0.05).
- The structural bundle lowers MAE on 1/9 endpoints (0/9 with BH *q* < 0.05).

**(C) ReleasePFN arms on LODGO.** The y-axis is group-macro bounded-PAVA MAE, with 95% group-bootstrap CIs over 34 groups.

- All four arms come from a single training seed (20261202).
- The forest plot shows paired main effects at *K*_early = 5 with nominal Wilcoxon *p*-values, which are not adjusted for multiplicity:
  - shift bundle: −0.0636 (*p* = 2.8 × 10⁻⁷)
  - kinetics bundle: +0.0370 (*p* = 0.031)

**(D) Physical regularity at LODGO, K_early = 5.** The panel shows two measures computed before PAVA:

- the share of raw predictions above 1.0, out of 2,693 query points;
- the share of adjacent query pairs that violate monotonicity.

Full lowers overshoot from 10.10% (assay-shift only) to 0.82%, but raises raw monotonicity violations from 0.91% to 4.93%.

*t* > 120 d case study: one group (PTX-PVL-co-PAVL; 6 curves, 114 points). Bounded-PAVA MAE is 0.1114 for full and 0.2160 for assay-shift only (raw MAE 0.4020 for assay-shift only). With n = 6 curves in one group, this is a case study, not a population estimate.

## Figure 3. FormulationPFN against strong baselines: accuracy, within-study ranking, metadata reliance and cost

**(A) Relative MAE across K (aggregation as in Fig. 2A).** The panel shows six series against the dummy-median reference (relative MAE = 1).

- **3-seed ensemble curve:** recomputed from per-fold results. The same code reproduces the archived full curve exactly at every *K*.
- **Single-seed spread at K = 10:** full ranges from 0.785 to 0.843 across seeds 42, 43 and 44. This spread is wider than the 0.010 gap between batch only and full.

**(B) Accuracy against within-study ranking at K = 10.** The x-axis is relative MAE. The y-axis is the mean within-study Spearman ρ over the same 278 matched folds for every model.

- The 278 folds exclude the 115 of 393 folds whose query descriptors are constant. On those folds Spearman ρ is undefined for full.
- Within those 115 folds, TabICLv2 returns a finite ρ on 18, but only because of float32 rounding noise in its predictions. The matched mask excludes these folds as well.
- ResidualCatBoost has a finite ρ on 277 of the 278 folds.
- Open circles connect single-seed full models (seeds 42, 43, 44).
- ResidualCatBoost reaches near-parity MAE through a scalar offset (ρ = 0.106). ResidualRidge has the highest ρ (0.285).

**(C) Metadata masking at K = 10.** Bars show the change in relative MAE when one metadata field is masked, with 95% CIs and BH *q*-values.

- Masking the target-study flag costs +0.195 for full and +0.178 for batch only.
- Masking the study code changes relative MAE by at most +0.005 (not significant).

**(D) Latency.** Bars show median seconds per fold over the 393 folds at *K* = 10, for prediction only (filled) and for fit + predict (open). Log scale.

- TabICLv2 / FormulationPFN latency ratio: 21.36× for prediction (0.0265 s vs 0.5669 s) and 45.98× for fit + predict.
- FormulationPFN and TabICLv2 ran on a CUDA GPU; the gradient-boosting models and Ridge ran on CPU. The device differs between groups, so the comparison is not like-for-like.

## Figure 4. ReleasePFN against kinetic and tabular baselines, with group crossover and examples of held-out trajectories

**(A) Bounded-PAVA MAE across revealed early timepoints, for LODGO and LOFO.** Error bars are 95% group-bootstrap CIs.

- **Matched baselines** (XGBoost, Ridge; dashed lines) see the same packed source context as ReleasePFN.
- **All-source LightGBM** (dotted line) sees every source row, and is the most accurate model at *K*_early = 5 (0.119 vs 0.186 for assay-shift only).
- **Shrinking query grids:** each *K*_early is scored on the timepoints left after the revealed ones (the `pos_ids[k:]` grid). Values at different *K*_early are therefore not measured on one fixed query set.
- **LOFO context:** same-group sibling formulations may sit in the context. They are eligible in 869/899 LOFO splits and packed in 367/899.

**(B) Per-group crossover at LODGO, K_early = 2.** Bars show the mean per-group ΔMAE (assay-shift only − Weibull fit, bounded PAVA) for each of 34 groups. Diamonds show the matched XGBoost − Weibull difference.

- 22/34 groups favour ReleasePFN.
- Mean Δ = −0.1014, nominal Wilcoxon *p* = 0.0020.
- On 4 splits the Weibull fit fell back to the mean curve: TMZ-PLGA (2), LDC-PLGA (1) and TTD-PLGA (1). Without those splits, mean Δ = −0.0979.

**(C) Example trajectories at LODGO, K_early = 3.** The curves were chosen by a fixed, performance-spanning rule:

1. Candidates are one curve per group, the first in the frozen split order, with ≥ 6 future points spanning ≥ 14 days. This gives 30 candidates.
2. The four curves shown have full-model MAE nearest the 20th, 40th, 60th and 80th percentiles of the candidates' MAE.

The shown MAEs are 0.140, 0.230, 0.289 and 0.364. The best and worst fits (the tails outside the 20th–80th percentiles) are never shown. Across all 30 candidates, full-model MAE ranges from 0.062 to 0.635, with a median of 0.239.

Plot elements:

- **Stars:** revealed points.
- **Open circles:** observed future points.
- **Dotted line:** conditioning cutoff.
- **Lines:** full and assay-shift only (bounded PAVA).
- **Shading:** full's raw nominal 90% PI.
- **Dashed purple:** full 8-bag nominal 90% PI.
- **Black dashed:** Weibull fit. It was recomputed with the project's MechanisticCurveFitBaseline on each split's exact context, and checks against the stored per-curve MAE to within 10⁻⁶.

## Figure 5. Nominal interval coverage, context scaling, active learning and audits

**(A) Static coverage at K = 10.** Points show the empirical coverage of nominal 90% PIs per endpoint, with 95% CIs. Full covers 88.1%–96.7% across endpoints.

**(B) Context scaling.** These are two separate observations, one per modality; the design is not crossed (bagging was not run on static data, and the context cap was not expanded on release data).

- **Static:** raising the source cap from 256 to 1,500 rows changes relative MAE by Δ (cap 1,500 − cap 256), shown with BH *q*. Attention PFNs get worse (full +0.1246, *q* = 0.0036; generic +0.2876, *q* = 0.0047).
- **Release, LODGO K_early = 5:** eight bounded source bags (full 8-bag, ≤ 251 source rows per bag) are compared with a single packed context:
  - unique source rows seen: 7.3% → 58.0%
  - MAE: 0.2058 → 0.1948
  - raw nominal-90% PI coverage: 63.4% → 86.9%

**(C) Fixed-test active learning.** The panel covers 285 paired episodes per learner.

- **Metric:** MAE-AUC relative to full, on a log axis.
- **Locked learners:** full, generic, GP and ExtraTrees. Large orange dots mark endpoints where full has the lowest MAE-AUC of the four: 5/9 with uncertainty sampling and 6/9 with random sampling.
- **Batch only:** exploratory, outside the locked set. Its MAE-AUC is lower than full's on 7/9 (uncertainty) and 6/9 (random) endpoints.
- **Uncertainty vs random sampling:** none of the 36 within-learner comparisons (4 locked learners × 9 endpoints) reaches BH *q* < 0.05. The smallest *q* is 0.75.

**(D) Audits.**

- **Top: group-split conformal f₂ audit.** Each point is one of 40 valid bounded-PAVA strata (regime × arm × *K*_early), placed in its own slot so that no marker hides another. The y-axis is whole-group coverage of the conformal f₂ lower bound; coverage spans 76.5%–100.0%. None of the 3,056 test evaluations certifies f₂ ≥ 50.
- **Bottom: full-context deduplication at K = 10.** Points show relative MAE after deduplication, with 95% CIs. Ticks show the original value. After deduplication, full scores 0.8324, ResidualCatBoost 0.8379 and TabICLv2 0.9403.

Statistics conventions: FormulationPFN tests report BH-adjusted *q*-values. ReleasePFN tests report nominal Wilcoxon *p*-values from a single training seed (20261202). Neither figure claims zero leakage; index-disjointness and collision counts are reported in the text.
