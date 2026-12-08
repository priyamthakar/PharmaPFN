# FormulationPFN — Hierarchical Prior-Data Fitted Network for Cross-Lab Few-Shot Formulation Prediction & Calibrated Active Learning

**Target Venue Tier:** Q1 (*Digital Discovery*, *JCIM*, *Molecular Pharmaceutics*, *Journal of Controlled Release*)  
**Compute Target:** **~8–10 hours on 1× NVIDIA A100 80GB** (full pretraining + 3 prior ablations + cross-lab evaluation)  
**License Goal:** **Apache-2.0** (100% open code, synthetic priors, and pretrained checkpoints)  
**Read-Only Reference Corpora:** `E:\Liposome Model`, `E:\mAbViscFormDB`, `D:\Python Projects\LNP-Atlas-New-Submission`, `D:\Python Projects\LNPDB-WSP` *(NEVER modify files in source repositories)*

---

## 1. Scientific Problem & Core Hypothesis

Across pharmaceutical formulation datasets (liposomes, lipid nanoparticles, high-concentration monoclonal antibodies), machine learning faces two linked failures:
1. **Cross-Lab Zero-Shot Collapse:** Study-to-study protocol shifts (mixing geometry, analytical instrument calibration, buffer/pH baselines, cell-line luminescence scales) cause standard ML models (`XGBoost`, `CatBoost`, `RandomForest`, `PyTorchResMLP`) trained on historical papers to perform **worse than predicting the constant `DummyMedian`** on unseen DOIs (observed across 168–203 held-out DOIs in `LiposomeDB v0.2`).
2. **Small-N Calibration Instability (`K = 3–10`):** When a lab measures `K = 3–10` pilot formulations on a new instrument or biological assay, naive local linear/neural refits blow up numerically (`StandardScaler` division by near-zero variance on constant process columns), whereas simple residual ridge calibration dramatically improves ranking (`Spearman ρ: −0.439 → +0.459` in `LiposomeDB v0.2` Track 4).

**Hypothesis (`FormulationPFN`):**  
An amortized Bayesian **Prior-Data Fitted Network (PFN)** (`4.11M` parameters across the matched 2×2 factorial study; optional `13.01M` config retained in `configs/full_14m_10h.json`) pretrained purely on **synthetic mechanistic formulation priors + explicit hierarchical multi-lab batch-shift priors** performs **`K`-shot (`K ∈ {1, 3, 5, 10}`) cross-lab transfer with nominal 90% predictive intervals** in a single forward pass—without touching real benchmark labels during pretraining (evaluated alongside `K=0` zero-shot, where neither PFN beats `DummyMedian`, and compared against `TabICLv2` and 10 classical/residual baselines including `ResidualCatBoost` and `ResidualRidge`).

---

## 2. Verified 4-Corpus Evaluation Suite (Local Real Data, Read-Only)

| Corpus | Verified Local File | Observed Size | Study / Lab Group Key | Primary Endpoints |
|---|---|---:|---|---|
| **LiposomeDB v0.2** | `E:\Liposome Model\data\liposomedb_v0_2\public_cc_by\liposomedb_v0_2_public.csv` | **2,728 rows** / **291 DOIs** | `source_doi` | `particle_size_nm` (`2,139`), `pdi` (`1,848`), `zeta_potential_mv` (`1,374`), `encapsulation_efficiency_pct` (`888`) |
| **mAbViscFormDB** | `E:\mAbViscFormDB\data\exports\viscosity_benchmark.csv` *(+ `data\model_inputs\sequence_viscosity.csv`)* | **1,098 rows** (`1,077` baseline-included) / **36 source families** / **407 mAbs** | `source_family_id` (and `antibody_id`) | `log10_viscosity_cP` |
| **LNP-Atlas-712** | `D:\Python Projects\LNP-Atlas-New-Submission\lnp-cross-lab-benchmark\01_data_and_curation\LNP_Atlas_Clean_Cohort_712.csv` | **712 rows** / **52 studies / 52 DOIs** | `study` / `paper_doi` | `size_nm_clean` (`712`), `pdi_std` (`486`), `encapsulation_efficiency_percent_std` (`503`), `zeta_potential_mv_std` (`208`) |
| **LNPDB** | `D:\Python Projects\LNPDB-WSP\data\LNPDB.csv` | **19,797 rows** / **42 PMIDs / 43 Exps** | `Publication_PMID` | `Experiment_value` (stratified cleanly by `Experiment_method`, e.g. `14,630` `luminescence_normalized`) |

*(Note: `LiposomeDB v0.2` has 2,728 rows in `liposomedb_v0_2_public.csv`; all counts are re-audited automatically into `data/benchmarks/benchmark_inventory.json` by `scripts/00_audit_and_pack_benchmarks.py`.)*

---

## 3. Repository Structure

```text
formulation_pfn/
├── README.md                           # Project summary, 4-corpus inventory, directory map
├── PROTOCOL_LOCK.md                    # Pre-registered RQ1-RQ5, 4-arm ablation & anti-leakage contract
├── ARCHITECTURE_AND_PRIORS.md          # Exact model equations, FlashAttention blocks & 5 synthetic priors
├── PROCEDURE.md                        # Complete 6-phase execution runbook (local CPU + 10h A100 80GB)
├── NEXT_SESSION_HANDOFF.md             # Historical pre-run state checklist
├── pyproject.toml / requirements.txt   # Package metadata & pinned dependencies
├── configs/
│   ├── smoke.json                      # ~1.2M PFN (1-2 min local/A100 sanity check)
│   ├── dev_4m.json                     # 4.11M PFN (matched primary 2×2 factorial architecture)
│   └── full_14m_10h.json               # 13.01M PFN (optional flagship config)
├── docs/
│   └── small_foundation_models_a100_guide.md
├── src/formulation_pfn/
│   ├── bar_distribution.py             # 100-bin FullSupportBarDistribution (NLL, mean, std, quantiles, CRPS)
│   ├── model.py                        # NaN-aware FormulationPFNModel + FormulationPFNRegressor sklearn API
│   ├── priors.py                       # 5 mechanistic/batch-shift priors + 4-arm ablation flags + shard loader
│   ├── datasets.py                     # Unified read-only 4-corpus loaders + RDKit mixture descriptors + K-shot splits
│   └── metrics.py                      # Regression, 90% PI coverage/width/Winkler & study-clustered bootstrap CIs
├── scripts/
│   ├── 00_audit_and_pack_benchmarks.py # Audits & packs all 4 real benchmarks into compact data/benchmarks/
│   ├── 01_generate_prior_shards.py     # Multi-worker CPU HDF5/NPZ prior generator
│   ├── 02_pretrain_formulation_pfn.py  # BF16 A100 pretraining loop (supports --ablation & resume)
│   ├── 03_eval_cross_lab_kshot.py      # Evaluates PFN checkpoints across K in {0,1,3,5,10} & freezes splits
│   ├── 04_run_baselines.py             # Paired baselines (DummyMedian, Ridge, ResidualRidge, ExtraTrees, GBDTs, GP, MLP, TabICLv2)
│   ├── 05_active_learning_sim.py       # Sequential K=1->10 acquisition simulation (Uncertainty vs Random)
│   ├── 06_aggregate_and_stats.py       # Aggregates publication tables, BH-FDR tests & primary figures
│   ├── 07_a100_pilot_and_budget.py     # A100 throughput pilot & matched step-budget lock
│   ├── 08_eval_seed_ensemble.py        # Multi-seed mixture-CDF ensemble evaluation
│   └── 09_build_complete_paper_package.py # Builds SI tables, provenance snapshots & PAPER_RESULTS_SUMMARY.md
├── tests/                              # 80 unit & contract tests across 4 test modules
├── data/                               # Packed benchmarks & frozen split manifests
├── results/                            # Checkpoints, ablations & evaluation CSVs
└── paper/                              # Audited tables, figures, provenance_snapshot.json & PAPER_RESULTS_SUMMARY.md
```

---

## 4. Quick Start

Run the full 80-test suite locally from `E:\PharmaPFN\formulation_pfn` (`pytest tests -q`), or inspect the consolidated results in [paper/PAPER_RESULTS_SUMMARY.md](./paper/PAPER_RESULTS_SUMMARY.md) and the unified workspace handoff [../NEXT_SESSION_HANDOFF.md](../NEXT_SESSION_HANDOFF.md).
