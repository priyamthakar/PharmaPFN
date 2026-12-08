# PROTOCOL LOCK — FormulationPFN Cross-Lab Few-Shot Benchmark

**Status** Locked before GPU execution on 2026-12-02 IST.  
**Compute budget** Approximately 8–10 hours on one NVIDIA A100 80 GB, including evaluation.  
**Target venues** Digital Discovery, Journal of Chemical Information and Modeling, Molecular Pharmaceutics, Journal of Controlled Release.

## Pre-Execution Protocol Amendments (v2, frozen prior to GPU run)

- Train the four primary factorial arms (`generic`, `mixture_only`, `batch_only`, `full`) with the same 4.11M-parameter architecture, optimizer, batch size, synthetic validation set, seed, and optimizer-step count `S`. Determine `S` from measured throughput with `07_a100_pilot_and_budget.py` before training and reserve time for evaluations. Evaluate the same training step for each primary arm. The 13.01M full-prior flagship (`L=12, d=256, H=8, d_ff=1024`) is a secondary run contingent on spare budget after evaluations.
  - *Execution-time compiled-throughput disclosure (2026-12-02 IST, recorded prior to primary real-benchmark evaluation):* The archived eager `bf16` pilot (`results/pilot_budget_report.json`) measured `0.3098 s/update` (`33.60 GiB` peak VRAM) and recommended `S = 19,900` steps/arm. A subsequent A100 `torch.compile(dynamic=False)` throughput check measured `0.2003 s/update` (`1.55×` speedup, `25.08 GiB` peak VRAM), allowing all four primary factorial arms (`generic`, `mixture_only`, `batch_only`, `full`) to be trained identically to `S = 30,000` matched optimizer steps (`960,000` episodes/arm, `~1.90 h/arm`) within the 8–10 h compute budget while preserving strict four-way parity. Every primary arm is evaluated at the fixed endpoint `step_30000.pt`.
- Pair the four arms by episode key and batch schedule. Each pair shares source rows count `N_src`, target support count `K`, source lab count `M`, query count, lab assignments, study metadata, active feature permutation, and missingness. Turning off batch shift preserves the underlying mechanism draws and row innovations within each mixture setting.
- Freeze mixture-enabled weights at 28% simplex nanoparticle, 22% mAb rheology, 22% biphasic potency, and 28% generic SCM. Both mixture-disabled arms use the generic SCM for every episode. Source labs use bands 2–8, 9–32, and 33–128, bounded by available source rows. The three missingness regimes draw active-feature rates in 0–10%, 10–50%, and 50–80%. The batch-shared context length `S ∈ {128, 192, 256, 320}` denotes `N_src + K` here. The optimizer step budget above uses `S` in a separate context.
- Use `FullSupportBarDistribution` (`full_support_half_normal_v2`) with uniform interiors, true half-normal tails, and exact $O(J)$ CRPS for $J$ components. Score NLL and CRPS in original target units.
- Freeze study-disjoint manifests with study-stratified source subsampling at `max_source_rows=256` for primary analyses. A cap of 1,500 is optional long-context sensitivity. For active learning, reserve an immutable target test set of `floor(n/2)` rows per study and seed. Compare acquisition policies on that test set via paired trapezoidal MAE-vs-`K` AUC.
- For RQ5, count row-ID intersections and raw-formulation versus packed-feature hash matches across source–support, source–test, and support–test boundaries. Report no row-ID overlap, hash agreement and disagreement, indeterminate raw hashes, and the denominators. Run the secondary mAb unseen-antibody holdout by removing source rows with known antibody IDs present in the target study. Report retained and excluded folds and the policy for unknown source IDs.

The evaluation, baseline, active-learning, and aggregation scripts support all nine packed tasks across all four pharmaceutical corpora (with `--task-filter` for targeted runs and `--antibody-disjoint` for the secondary `mAbViscFormDB` unseen-antibody holdout).

## 1. Pre-registered research questions

1. **RQ1 · Cross-lab transfer.** Compare synthetic-pretrained FormulationPFN with DummyMedian and classical baselines on study-held-out LiposomeDB v0.2, mAbViscFormDB, LNP-Atlas-712, and LNPDB for `K ∈ {0, 1, 3, 5, 10}`. Report MAE, RMSE, Spearman correlation, and failure rates.
2. **RQ2 · Prior factorial ablation.** Compare the four matched 4.11M arms on their shared manifests. `generic` has both factors off, `mixture_only` enables mixture physics, `batch_only` enables lab shifts, and `full` enables both.
3. **RQ3 · General tabular foundation models.** Compare the primary full-prior checkpoint with TabICLv2 and, where available, MITRA v2 or academic TabPFN v2 using the same manifests. Report predictive accuracy and inference latency.
4. **RQ4 · Uncertainty and acquisition.** Report empirical 90% interval coverage, interval width, Winkler score, CRPS, and NLL at each evaluation K. Compare maximum 90% interval-width acquisition with random acquisition on target studies with at least 20 rows. Pair the policies by study and seed, sharing the initial support and fixed test rows.
5. **RQ5 · Leakage and formulation collisions.** Use synthetic data for pretraining and model selection. Verify study and row isolation, quantify both kinds of exact hash matches, report the nonduplicate sensitivity, and evaluate the secondary antibody holdout.

## 2. Split and preprocessing rules

1. Keep real benchmark rows out of pretraining, hyperparameter selection, and early stopping. Use fixed synthetic validation shards for training diagnostics.
2. Group by canonical LiposomeDB source DOI, mAbViscFormDB source family, LNP-Atlas-712 paper DOI or study, and LNPDB publication PMID within a homogeneous assay scale.
3. Query rows attend only to valid context rows. Feature and target moments use observed context entries. The regressor falls back to unit target scale for near-constant labels.
4. Freeze a v2 `eval_splits.json` with task fingerprints, `src_indices`, `support_indices`, and `query_indices`. Within each task, study, and seed, reserve the maximum K support pool, use nested support prefixes, and keep query and source indices fixed across K. Validate the manifest before evaluating each model.
5. Use source-context preprocessing for baselines. Guard near-zero scale and extreme standardized features in Ridge and applicable baselines. Include ResidualRidge, which fits on source rows and estimates a shrinkage adjustment from target support residuals.

## 3. Statistical inference

Average seed measurements within each held-out study. Report 95% study-clustered bootstrap intervals from 1,000 resamples and two-sided Wilcoxon signed-rank tests on common study means. Use the same pairing for acquisition AUC. Interpret full-versus-generic ablation effects alongside baseline comparisons, interval calibration, and acquisition efficiency across corpora.
