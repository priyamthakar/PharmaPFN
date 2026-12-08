# ReleasePFN

**Physics-Prior Functional Prior-Fitted Network for In-Context Drug Release Trajectory Forecasting and FDA $f_2$ Conformal Bounds**

`ReleasePFN` pretrains an alternating-attention Prior-Fitted Network (PFN) purely on synthetic drug-release trajectories (zero real experimental rows in pretraining, with mechanistic kinetic families ablated across the 2×2 factorial design) and evaluates zero-shot and early-timepoint ($K_{\text{early}} \in \{0, 1, 2, 3, 5\}$) trajectory forecasting on polymeric long-acting injectables (PLGA/PLA microspheres and depots) with distributional uncertainty and FDA $f_2$ conformal bounds.

---

## Core Capabilities

1. **Zero Real-Data Pretraining:** Pretrained exclusively on a 2×2 matched factorial suite of synthetic functional release episodes (`generic`, `kinetics_only`, `assay_shift_only`, `full`).
2. **Dual-Level Functional Tokenization:** Jointly conditions each future timepoint query on historical formulations/curves in the cohort **plus** optional early target timepoints ($K_{\text{early}} \in \{0, 1, 2, 3, 5\}$) from the target formulation itself, while enforcing strict block-causal raw row attention (zero query-to-query label leakage).
3. **Full-Support Distributional & Regulatory Endpoints:** `FullSupportBarDistribution` (`full_support_half_normal_v2`) yields exact $O(J)$ CRPS, exact NLL, nominal 90% prediction intervals (with empirical coverage and multi-context bagging audited per regime), bounded isotonic PAVA monotonic curve projection, and FDA/EMA $f_2$ similarity factor evaluation (`>= 50` regulatory threshold, including the one-point `> 85%` rule).
4. **Packed Benchmarks (`00_fetch_and_pack_benchmarks.py`, shipped as frozen `.npz` for offline replay):**
   - **Bannigan et al. (*Nat. Commun.* 2023)** PLGA Long-Acting Injectables (`Dataset_17_feat.csv`, leak-free static formulation subset with pre-baked `T=0.25/0.5/1.0` summary columns stripped; curve/group identities cross-checked against `Dataset_14_feat.tsv` from `the-matter-lab/long-acting-injectables` / Zenodo `7309021`).
   - **External Microsphere Literature Corpus (`microsphere_lit_ext.npz`):** `4` multi-timepoint release curves (`3` DOIs, `14` observations) shipped in packed `.npz` form for offline replay (originally parsed read-only from a local curated CSV not redistributed in raw form).

---

## Quickstart (Local CPU)

```powershell
Set-Location E:\PharmaPFN\release_pfn
$env:PYTHONPATH = "$PWD\src"
pytest tests -q
```

See [PROTOCOL_LOCK.md](./PROTOCOL_LOCK.md) for pre-registered research questions and split rules, [ARCHITECTURE_AND_PRIORS.md](./ARCHITECTURE_AND_PRIORS.md) for mathematical definitions, [PROCEDURE.md](./PROCEDURE.md) for the end-to-end CPU → 1× A100 80 GB runbook, [PAPER_RESULTS_SUMMARY.md](./PAPER_RESULTS_SUMMARY.md) for full modality-level results, and [../README.md](../README.md) / [../unified_paper/MANUSCRIPT.md](../unified_paper/MANUSCRIPT.md) for the consolidated submission package.

---

## Repository Map

```text
release_pfn/
├── configs/
│   ├── smoke.json                  # Fast CPU/GPU smoke config (~0.66M-0.85M params)
│   ├── dev_4m.json                 # Primary 2x2 matched factorial arm config (1x A100)
│   └── full_13m_10h.json           # Secondary flagship full-prior config (1x A100)
├── data/benchmarks/                # Packed allow_pickle=False .npz corpora + eval_splits.json
├── scripts/
│   ├── 00_fetch_and_pack_benchmarks.py
│   ├── 01_generate_prior_shards.py
│   ├── 02_train_release_pfn.py
│   ├── 03_eval_release_pfn.py
│   ├── 04_eval_baselines.py
│   ├── 05_aggregate_and_stats.py
│   ├── 06_a100_pilot_and_budget.py
│   ├── 07_eval_pfn_bagged_sensitivity.py
│   ├── 08_build_paper_tables_and_figures.py
│   ├── 09_eval_log1p_feature_sensitivity.py
│   └── 10_manuscript_crossover_and_audit.py
├── src/release_pfn/
│   ├── bar_distribution.py         # FullSupportBarDistribution + PAVA monotonic projection
│   ├── priors.py                   # Paired 2x2 factorial functional release prior generator
│   ├── model.py                    # ReleasePFN + ReleasePFNRegressor (curves + FDA f2 bounds)
│   ├── datasets.py                 # allow_pickle=False archives, LODGO/LOFO split builder, audits
│   ├── metrics.py                  # FDA f2 (85% rule & all-pts), CRPS, NLL, bootstrap/Wilcoxon
│   └── baselines.py                # MeanCurve, Korsmeyer-Peppas/Weibull fit, Ridge, LightGBM, XGBoost
└── tests/
    ├── test_core_model.py
    ├── test_data_metrics_baselines.py
    ├── test_pipeline_e2e.py
    └── test_priors.py
```
