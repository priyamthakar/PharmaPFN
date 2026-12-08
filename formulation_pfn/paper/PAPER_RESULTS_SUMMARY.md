# FormulationPFN results

The frozen benchmarks cover 9 endpoints from 4 corpora and 1,965 study-disjoint evaluation folds. [Cohorts and benchmark splits](table_s1_cohort_and_benchmarks.csv)

## RQ1. Cross-lab transfer

Full-prior task-balanced MAE relative to DummyMedian was 1.143 at K=0 and 0.785 at K=10. The lowest relative MAE at K=10 was 0.775 for batch_only. At K=10, **lnpdb_luminescence_norm** remained a weak-signal endpoint for the full prior (Spearman ρ=0.173, CI [0.087, 0.256]). [Overall scores](table1_overall_by_k.csv) · [Endpoint scores](table1_main_by_task_k.csv)

## RQ2. Prior factorial ablation

At K=10, paired MAE contrasts varied across endpoints for the batch shift main effect (9 of 9 negative, 5 after FDR correction), mixture main effect (1 of 9 negative, 0 after FDR correction), interaction (7 of 9 negative, 1 after FDR correction), full vs generic (7 of 9 negative, 3 after FDR correction). [Factorial ablation](table2_rq2_factorial_ablation.csv)

## RQ3. General tabular foundation models

At K=10, full and TabICLv2 reached relative MAE 0.785 and 0.898, respectively, with Spearman ρ 0.179 and 0.223. Full had lower paired MAE on 3 of 9 endpoints after FDR correction. Median endpoint prediction times were 0.02857 s and 0.55399 s per fold, respectively. [Overall scores](table1_overall_by_k.csv) · [Paired tests](table3_paired_wilcoxon_vs_baselines.csv) · [Timing](table1_main_by_task_k.csv)

## RQ4. Uncertainty and active learning

At K=10, full-prior empirical prediction interval coverage ranged from 0.881 to 0.967 across endpoints. Within the full learner, uncertainty sampling had lower MAE-AUC on 4 tasks and random sampling had lower MAE-AUC on 5 tasks over 285 paired episodes, with 0 policy differences surviving FDR correction. Across learners, the full prior led on absolute fixed-test MAE-AUC under uncertainty (5 of 9 tasks with the lowest absolute MAE-AUC) and random (6 of 9 tasks with the lowest absolute MAE-AUC). [Calibration and active learning](table4_rq4_calibration_and_al.csv)

## RQ5. Leakage and formulation collisions

The boundary audit counted 0 row-ID intersections, 356,122 packed-only and 15 raw-only matching pairs across audited folds. At K=10, full-context deduplication gave higher MAE than source-only deduplication on 7 of 9 evaluated endpoints. The unseen-antibody zero-shot MAE was 0.304 across 11 studies. **SF_S0035** had MAE 0.275 in the same regime and is a single-study descriptive result. [Collision audit](table_s5_rq5_collisions_summary.csv) · [Antibody-disjoint sensitivity](table_s6_mab_antibody_disjoint.csv)

## Secondary analyses

At K=10, relative MAE by checkpoint was 7,500 steps (0.812), 15,000 steps (0.786), 22,500 steps (0.781), 30,000 steps (0.785).

For metadata masking at K=10, paired Δ relative MAE (with confidence intervals) was full study code 0.002 [-0.000, 0.003] (BH-adjusted p=0.169), full target flag 0.195 [0.144, 0.250] (BH-adjusted p=5e-06), batch only study code 0.005 [-0.002, 0.013] (BH-adjusted p=0.386), batch only target flag 0.178 [0.120, 0.234] (BH-adjusted p=2.02e-05).

For mixture ensemble versus reference seed at K=10, paired Δ relative MAE (with confidence intervals) was matched ensemble minus seed42 0.003 [-0.013, 0.018] (BH-adjusted p=0.296), final ensemble minus seed42 -0.003 [-0.014, 0.006] (BH-adjusted p=0.0455), matched 30k ensemble minus seed42 0.013 [-0.005, 0.031] (BH-adjusted p=0.81).

For long-context sensitivity at K=10, paired Δ relative MAE (with confidence intervals) was full 0.125 [0.079, 0.171] (BH-adjusted p=0.0036), generic 0.288 [0.152, 0.442] (BH-adjusted p=0.00467), ResidualCatBoost 0.005 [-0.018, 0.033] (BH-adjusted p=0.0321), TabICLv2 0.091 [0.021, 0.172] (BH-adjusted p=0.552).

In the matched checkpoint comparison at K=10, relative MAE was seed42 0.781, seed43 0.808, ensemble 0.784.

In the final checkpoint comparison at K=10, relative MAE was seed42 0.785, seed43 0.797, ensemble 0.782.

In the matched 30k checkpoint comparison at K=10, relative MAE was seed42 0.785, seed43 0.802, seed44 0.843, ensemble 0.798.

Exploratory active learning (random batch only minus full) had lower MAE-AUC for the first condition on 6 of 9 tasks across 285 paired episodes.

Exploratory active learning (uncertainty batch only minus full) had lower MAE-AUC for the first condition on 7 of 9 tasks across 285 paired episodes.

Exploratory active learning (uncertainty minus random) had lower MAE-AUC for the first condition on 4 of 9 tasks across 285 paired episodes.

Paired contrasts use shared folds with finite scores. Confidence intervals resample studies, or publications for overall task-balanced estimates. [Secondary analyses](table_s7_secondary_analyses.csv)
