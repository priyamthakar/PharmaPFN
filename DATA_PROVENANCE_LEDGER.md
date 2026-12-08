# PharmaPFN Data Provenance & Claim-to-Source Ledger

- **Generated (UTC):** `2026-12-08T09:18:31Z`
- **Audited Manuscript:** `ReleasePFN_and_FormulationPFN_Manuscript.docx`
- **Manuscript SHA-256:** `3008d56cc29763c31cfb18ae2f4da025b7ad37de9fc5b567d7342210f48429a9`
- **Abstract Word Count:** `230` (≤ 250 limit)
- **Verified Registry Claims:** `216/216`
- **Machine-Readable Companion CSV:** `DATA_PROVENANCE_LEDGER.csv`

## 1. Benchmark Corpora & Upstream Data Provenance

| Modality | Corpus | Endpoint | Size | Features (Missing) | Grouping & Eligible Targets | Evaluation Splits | Packed Archive (`.npz`) | Archive SHA-256 (first 12) | Upstream Origin |
|---|---|---|---|---|---|---|---|---|---|
| Static (FormulationPFN) | LiposomeDB v0.2 | Particle size (nm) | 2,139 rows | 24 (67.21%) | 205 (18 eligible; `source_doi`) | 270 study-disjoint folds | `formulation_pfn/data/benchmarks/liposomedb_size_nm.npz` | `2848e3568d74` | Local curated LiposomeDB v0.2 corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; study-grouped by `source_doi`; no peer-reviewed archival description shipped in frozen repo) |
| Static (FormulationPFN) | LiposomeDB v0.2 | Polydispersity index (unitless) | 1,848 rows | 24 (68.98%) | 181 (17 eligible; `source_doi`) | 255 study-disjoint folds | `formulation_pfn/data/benchmarks/liposomedb_pdi.npz` | `9d349e6d5e5a` | Local curated LiposomeDB v0.2 corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; study-grouped by `source_doi`; no peer-reviewed archival description shipped in frozen repo) |
| Static (FormulationPFN) | LiposomeDB v0.2 | Zeta potential (mV) | 1,374 rows | 24 (73.84%) | 170 (15 eligible; `source_doi`) | 225 study-disjoint folds | `formulation_pfn/data/benchmarks/liposomedb_zeta_mv.npz` | `ec6848aa79b0` | Local curated LiposomeDB v0.2 corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; study-grouped by `source_doi`; no peer-reviewed archival description shipped in frozen repo) |
| Static (FormulationPFN) | LiposomeDB v0.2 | Encapsulation efficiency (%) | 888 rows | 24 (72.95%) | 160 (10 eligible; `source_doi`) | 150 study-disjoint folds | `formulation_pfn/data/benchmarks/liposomedb_ee_pct.npz` | `8d242ce739f5` | Local curated LiposomeDB v0.2 corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; study-grouped by `source_doi`; no peer-reviewed archival description shipped in frozen repo) |
| Static (FormulationPFN) | mAbViscFormDB | Log viscosity (log10(cP)) | 1,077 rows | 21 (28.12%) | 33 (11 eligible; `source_family_id`) | 165 study-disjoint folds | `formulation_pfn/data/benchmarks/mabvisc_log10_cp_by_source.npz` | `4d7f01834234` | Local curated mAbViscFormDB corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; grouped by `source_family_id`; antibody IDs preserved for secondary antibody-disjoint split) |
| Static (FormulationPFN) | LNP-Atlas-712 | Particle size (nm) | 712 rows | 32 (4.98%) | 52 (12 eligible; `paper_doi, fallback to study`) | 180 study-disjoint folds | `formulation_pfn/data/benchmarks/lnp_atlas_size_nm.npz` | `51134edc9c88` | Local curated LNP-Atlas-712 corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; grouped by `paper_doi` with fallback to `study`) |
| Static (FormulationPFN) | LNP-Atlas-712 | Polydispersity index (unitless) | 394 rows | 32 (6.88%) | 26 (9 eligible; `paper_doi, fallback to study`) | 135 study-disjoint folds | `formulation_pfn/data/benchmarks/lnp_atlas_pdi.npz` | `187f1d678b62` | Local curated LNP-Atlas-712 corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; grouped by `paper_doi` with fallback to `study`) |
| Static (FormulationPFN) | LNP-Atlas-712 | Encapsulation efficiency (%) | 361 rows | 32 (5.61%) | 27 (9 eligible; `paper_doi, fallback to study`) | 135 study-disjoint folds | `formulation_pfn/data/benchmarks/lnp_atlas_ee_pct.npz` | `3ec2c43bc322` | Local curated LNP-Atlas-712 corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; grouped by `paper_doi` with fallback to `study`) |
| Static (FormulationPFN) | LNPDB | Normalized luminescence (unitless) | 14,302 rows | 30 (3.30%) | 31 (30 eligible; `Publication_PMID`) | 450 study-disjoint folds | `formulation_pfn/data/benchmarks/lnpdb_luminescence_norm.npz` | `2aaee4484502` | Local curated LNPDB corpus (packed via `formulation_pfn/scripts/00_audit_and_pack_benchmarks.py`; grouped by `Publication_PMID`) |
| Longitudinal (ReleasePFN) | Bannigan LAI | Cumulative release fraction (0–1) | 3,782 rows / 181 curves | 13 (0.00%) | 34 drug-polymer groups | 899 LODGO + 899 LOFO = 1,798 splits | `release_pfn/data/benchmarks/lai_bannigan.npz` | `95873b8cc23c` | Bannigan et al., Nat. Commun. 2023 (DOI: `10.1038/s41467-022-35343-w`); fetched from `github.com/the-matter-lab/long-acting-injectables` (`Dataset_17_feat.csv`, SHA-256 `caf14ea5c7c0...`, cross-checked against `Dataset_14_feat.tsv` / Zenodo 7309021; 1 duplicate row at curve 73 `t=0` averaged -> 3,782 rows; milestone columns `T=0.25, 0.5, 1.0` excluded) |
| Longitudinal (ReleasePFN) | External microsphere stress test | Cumulative release fraction (0–1) | 14 rows / 4 curves | 13 (95.60%) | 3 DOIs | 10 external splits (4 at K=0,1; 2 at K=2) | `release_pfn/data/benchmarks/microsphere_lit_ext.npz` | `225912260a55` | External microsphere literature curves curated locally (`microsphere_llm_release_rows.csv`, input SHA-256 `e49aa2052b71...`; 4 verified curves / 14 rows across 3 DOIs; packed via `release_pfn/scripts/00_fetch_and_pack_benchmarks.py`; row-level Bannigan DOI overlap unverified) |

## 2. Frozen Split Manifests

| Split Regime | Manifest Path | Scope | SHA-256 |
|---|---|---|---|
| Static primary study-disjoint | `formulation_pfn/data/benchmarks/eval_splits.json` | 1,965 folds (393/K × 5 K values; 78 publications; 3 seeds; source cap 256) | `6af75507d065e2dea9c700c50bc039c55eaa828b84e21b8d80dffbadeaa5615d` |
| Static secondary antibody-disjoint | `formulation_pfn/data/benchmarks/eval_splits_antibody_disjoint.json` | 165 folds on mAbViscFormDB (11 source families; shared-antibody source rows removed) | `74810b4e249a19faa9deb55ae01dbfdba06360a04869b4b117e0d9a0aad5acda` |
| Static long-context sensitivity | `formulation_pfn/data/benchmarks/eval_splits_cap1500.json` | 1,965 folds with source cap raised from 256 to 1,500 rows | `d114424e2fd78f4ecba85ff95c4d18fd0bf3b4d85e3666539d99a94bfce9f081` |
| Static fixed-test active learning | `formulation_pfn/data/benchmarks/al_splits.json` | 285 paired episodes per learner (studies with >=20 rows; immutable floor(n/2) test set) | `5613c9a4b44aa5fc1d7f9ca34467812c411f16097271001e6082cb237885f210` |
| Longitudinal release splits | `release_pfn/data/benchmarks/eval_splits.json` | 1,798 Bannigan splits (899 LODGO + 899 LOFO) + 10 external microsphere splits | `91eedbb53a3de9710a012d050a842ff146b66070edbaf98d2bb5b8385a313947` |

## 3. Trained Models, Configs & Checkpoints

| Model / Arm | Config | Checkpoint Path | Training Budget & Role | Checkpoint SHA-256 (first 16) |
|---|---|---|---|---|
| FormulationPFN generic (seed 42) | `formulation_pfn/configs/dev_4m.json` | `formulation_pfn/results/ablation_generic_4m/step_30000.pt` | 30,000 steps (960,000 synthetic episodes); 4,110,948 params | `1eab761546cfda60` |
| FormulationPFN mixture-only (seed 42) | `formulation_pfn/configs/dev_4m.json` | `formulation_pfn/results/ablation_mixture_only_4m/step_30000.pt` | 30,000 steps; structural bundle on, shift off | `a367057518adc1a4` |
| FormulationPFN batch-only (seed 42) | `formulation_pfn/configs/dev_4m.json` | `formulation_pfn/results/ablation_batch_only_4m/step_30000.pt` | 30,000 steps; shift bundle on, structural off | `2e45863a5e465b11` |
| FormulationPFN full (seed 42) | `formulation_pfn/configs/dev_4m.json` | `formulation_pfn/results/ablation_full_4m/step_30000.pt` | 30,000 steps + intermediate ckpts at 7.5k/15k/22.5k | `49e26c8e8c89cad0` |
| FormulationPFN full (seed 43) | `formulation_pfn/configs/dev_4m.json` | `formulation_pfn/results/secondary_full_4m_seed43/step_30000.pt` | 30,000 steps; 3-seed stability & mixture-CDF ensemble | `f08a2666c1ef0df9` |
| FormulationPFN full (seed 44) | `formulation_pfn/configs/dev_4m.json` | `formulation_pfn/results/secondary_full_4m_seed44/step_30000.pt` | 30,000 steps; 3-seed stability & mixture-CDF ensemble | `a787680fc14c8dbb` |
| ReleasePFN generic (seed 20261202) | `release_pfn/configs/dev_4m.json` | `release_pfn/checkpoints/dev_4m_generic_s20261202/checkpoint_final.pt` | 22,000 steps (704,000 synthetic episodes); 4,974,436 params | `530746f8c2b79e90` |
| ReleasePFN kinetics-only (seed 20261202) | `release_pfn/configs/dev_4m.json` | `release_pfn/checkpoints/dev_4m_kinetics_only_s20261202/checkpoint_final.pt` | 22,000 steps; kinetic bundle on, assay shift off | `2d156ca6f081c7ce` |
| ReleasePFN assay-shift-only (seed 20261202) | `release_pfn/configs/dev_4m.json` | `release_pfn/checkpoints/dev_4m_assay_shift_only_s20261202/checkpoint_final.pt` | 22,000 steps; assay shift on, kinetic bundle off | `8a3dae3aa3ea37e2` |
| ReleasePFN full (seed 20261202) | `release_pfn/configs/dev_4m.json` | `release_pfn/checkpoints/dev_4m_full_s20261202/checkpoint_final.pt` | 22,000 steps; also scored with 8 disjoint source-context bags | `8ba0c8f7b8ab0a3f` |

## 4. Manuscript Tables 1–5 & Figures 1–5 Lineage

| Item | Description | Generator Script | Primary Data / Result Sources |
|---|---|---|---|
| **Table 1** | Benchmark corpora, endpoints, grouping keys and splits | `unified_paper/scripts/manuscript_values.py -> build_manuscript_docx.py` | `unified_paper/tables/formulation_pfn/table_s1_cohort_and_benchmarks.csv; unified_paper/tables/release_pfn/table1_dataset_provenance.csv; unified_paper/tables/release_pfn/table1b_split_context_audit.csv` |
| **Table 2** | Paired 2×2 synthetic-prior factorial (both modalities) | `unified_paper/scripts/manuscript_values.py` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv; unified_paper/tables/formulation_pfn/table2_rq2_factorial_ablation.csv; unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv; unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv; unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` |
| **Table 3** | Static cross-lab transfer at K=10 vs baselines | `unified_paper/scripts/manuscript_values.py` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv; unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv; formulation_pfn/results/eval_*/per_split_metrics.csv` |
| **Table 4** | Release forecasting on Bannigan & external corpora | `unified_paper/scripts/manuscript_values.py` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv; release_pfn/results/bagged_stats/summary_by_regime.csv; unified_paper/tables/release_pfn/table_external_per_curve.csv` |
| **Table 5** | Map of Supplementary Tables S1–S10 and Figures S1–S6 | `unified_paper/scripts/build_manuscript_docx.py` | `67 audited files under unified_paper/tables/{formulation_pfn,release_pfn}/ and unified_paper/figures/{formulation_pfn,release_pfn}/ + unified_paper/table_unified_cross_modality_synthesis.csv (68/68 verified on disk)` |
| **Figure 1** | Architecture, tokenization & 2×2 factorial + real split 122 curve 120 | `unified_paper/scripts/build_main_figures.py` | `release_pfn/data/benchmarks/lai_bannigan.npz; release_pfn/data/benchmarks/eval_splits.json; release_pfn/results/release_pfn/release_pfn_4m_full_s20261202_final_pointwise.csv.gz` |
| **Figure 2** | Cross-modality factorial ablation, physical regularity & t>120 d case study | `unified_paper/scripts/build_main_figures.py` | `unified_paper/tables/formulation_pfn/{table1_overall_by_k,table2_rq2_factorial_ablation}.csv; unified_paper/tables/release_pfn/{final_stats_summary_by_regime,final_stats_factorial_ablation_2x2,table_pointwise_pava_and_horizon_sensitivity}.csv` |
| **Figure 3** | Static transfer baselines, 278-fold Spearman rho, metadata masking & latency | `unified_paper/scripts/build_main_figures.py` | `unified_paper/tables/formulation_pfn/{table1_overall_by_k,table_s7_secondary_analyses}.csv; formulation_pfn/results/eval_*/per_split_metrics.csv` |
| **Figure 4** | Release trajectories, LODGO K_early=2 group crossover & 4 percentile curves | `unified_paper/scripts/build_main_figures.py` | `unified_paper/tables/release_pfn/{final_stats_summary_by_regime,table_lodgo_k2_group_crossover}.csv; release_pfn/results/release_pfn/*_pointwise.csv.gz; release_pfn/results/bagged_sensitivity/*_pointwise.csv.gz` |
| **Figure 5** | Nominal 90% coverage, context scaling, active learning, conformal f2 & deduplication | `unified_paper/scripts/build_main_figures.py` | `unified_paper/tables/formulation_pfn/{table4_rq4_calibration_and_al,table_s7_secondary_analyses}.csv; formulation_pfn/results/eval_*/per_split_metrics.csv; release_pfn/results/bagged_stats/summary_by_regime.csv; release_pfn/results/final_stats/conformal_f2_audit.json` |

## 5. Complete 216-Value Manuscript Claim-to-Primary-Source Ledger

Every value below was recomputed directly from frozen CSV/JSON/prediction files via `unified_paper/scripts/manuscript_values.py` and verified against `ReleasePFN_and_FormulationPFN_Manuscript.docx`.

| ID | Claim / Metric | Audited Value | Primary Source Path | Final DOCX Status |
|---|---|---|---|---|
| C001 | static folds | `1,965` | `unified_paper/tables/formulation_pfn/table_s1_cohort_and_benchmarks.csv` | **VERIFIED** |
| C002 | K10 folds | `393` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C003 | K10 publications | `78` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C004 | release splits | `1,798` | `unified_paper/tables/release_pfn/table1b_split_context_audit.csv` | **VERIFIED** |
| C005 | total splits | `3,773` | `unified_paper/tables/formulation_pfn/table_s1_cohort_and_benchmarks.csv + unified_paper/tables/release_pfn/table1b_split_context_audit.csv` | **VERIFIED** |
| C006 | LODGO K5 curves | `176` | `unified_paper/tables/release_pfn/table1b_split_context_audit.csv` | **VERIFIED** |
| C007 | LOFO eligible siblings | `869/899` | `release_pfn/data/benchmarks/eval_splits.json + release_pfn/data/benchmarks/lai_bannigan.npz` | **VERIFIED** |
| C008 | LOFO packed siblings | `367/899` | `release_pfn/data/benchmarks/eval_splits.json + release_pfn/data/benchmarks/lai_bannigan.npz` | **VERIFIED** |
| C009 | collisions | `16,692 of 273,840` | `formulation_pfn/results/manifest_audit_primary/rq5_audit/rq5_collision_summary.json` | **VERIFIED** |
| C010 | collision pct | `6.10%` | `formulation_pfn/results/manifest_audit_primary/rq5_audit/rq5_collision_summary.json` | **VERIFIED** |
| C011 | raw hash matches | `7,552` | `formulation_pfn/results/manifest_audit_primary/rq5_audit/rq5_collision_summary.json` | **VERIFIED** |
| C012 | fold boundaries | `5,895` | `unified_paper/tables/formulation_pfn/table_s5_rq5_collisions_summary.csv` | **VERIFIED** |
| C013 | row-id intersections | `0` | `unified_paper/tables/formulation_pfn/table_s5_rq5_collisions_summary.csv` | **VERIFIED** |
| C014 | rel full K0 | `1.1429` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C015 | rel full K10 | `0.7849` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C016 | rel batch_only K10 | `0.7745` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C017 | rel batch_only K0 | `1.4169` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C018 | rel TabICLv2 K10 | `0.8980` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C019 | rel ResidualCatBoost K10 | `0.7809` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C020 | rel ResidualRidge K10 | `0.8151` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C021 | rel generic K10 | `1.0016` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C022 | rel mixture_only K10 | `0.9762` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C023 | rel CatBoost K10 | `0.8611` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C024 | rel CatBoost K0 | `1.1333` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C025 | ResidualCatBoost rho K0 | `0.1059` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C026 | TabICLv2 unpaired rho | `0.2234` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C027 | TabICLv2 unpaired folds | `296` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C028 | rho278 ResidualRidge | `0.2854` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C029 | rho278 TabICLv2 | `0.2582` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C030 | rho278 batch_only | `0.2469` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C031 | rho278 ensemble3 | `0.2296` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C032 | rho278 full | `0.1790` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C033 | rho278 ResidualCatBoost | `0.1059` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C034 | rho278 seed43 | `0.1727` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C035 | rho278 seed44 | `0.2124` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C036 | rho278 CatBoost | `0.2442` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C037 | rho278 XGBoost | `0.2440` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C038 | constant folds | `115` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C039 | ensemble rel | `0.7983` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C040 | seed43 rel | `0.8023` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C041 | seed44 rel | `0.8427` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C042 | ensemble rho CI | `[0.1363, 0.3227]` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C043 | ensemble K3 NLL | `−0.0088` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C044 | ensemble K3 NLL q | `q = 0.040` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C045 | cov matched_30k_seed42 | `92.2%` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C046 | cov matched_30k_seed43 | `93.0%` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C047 | cov matched_30k_seed44 | `92.1%` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C048 | mask full_target_flag | `+0.1949` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C049 | mask full_study_code | `+0.0015` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C050 | mask batch_only_target_flag | `+0.1779` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C051 | mask batch_only_study_code | `+0.0047` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C052 | mask full target CI | `[+0.1437, +0.2502]` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C053 | cap1500 full | `+0.1246` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C054 | cap1500 generic | `+0.2876` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C055 | cap1500 TabICLv2 | `+0.0905` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C056 | cap1500 ResidualCatBoost | `+0.0054` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C057 | latency full predict | `0.0265 s` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C058 | latency TabICLv2 predict | `0.5669 s` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C059 | latency ratio predict | `21.36×` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C060 | latency ratio total | `45.98×` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C061 | dedup full | `0.8324` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C062 | dedup batch | `0.7888` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C063 | dedup rcat | `0.8379` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C064 | dedup tabicl | `0.9403` | `formulation_pfn/results/eval_*/per_split_metrics.csv` | **VERIFIED** |
| C065 | static coverage range | `88.1%–96.7%` | `unified_paper/tables/formulation_pfn/table4_rq4_calibration_and_al.csv` | **VERIFIED** |
| C066 | AL full uncertainty | `5/9` | `unified_paper/tables/formulation_pfn/table4_rq4_calibration_and_al.csv` | **VERIFIED** |
| C067 | AL full random | `6/9` | `unified_paper/tables/formulation_pfn/table4_rq4_calibration_and_al.csv` | **VERIFIED** |
| C068 | AL BH family | `36` | `unified_paper/tables/formulation_pfn/table4_rq4_calibration_and_al.csv` | **VERIFIED** |
| C069 | AL min q | `0.75` | `unified_paper/tables/formulation_pfn/table4_rq4_calibration_and_al.csv` | **VERIFIED** |
| C070 | BH family table2 | `1,620` | `unified_paper/tables/formulation_pfn/table2_rq2_factorial_ablation.csv` | **VERIFIED** |
| C071 | BH family table3 | `2,295` | `unified_paper/tables/formulation_pfn/table3_paired_wilcoxon_vs_baselines.csv` | **VERIFIED** |
| C072 | LODGO K5 generic | `0.2323` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C073 | LODGO K5 kinetics_only | `0.2862` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C074 | LODGO K5 assay_shift_only | `0.1856` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C075 | LODGO K5 full | `0.2058` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C076 | LODGO K0 assay | `0.2608` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C077 | LODGO K0 xgb | `0.2256` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C078 | LODGO K0 lgbm | `0.2258` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C079 | shift main K5 | `−0.0636` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C080 | shift main K5 p | `2.8 × 10−7` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C081 | shift main K2 | `−0.0548` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C082 | shift main K2 p | `8.9 × 10−8` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C083 | shift main K0 | `−0.0171` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C084 | kinetics main K5 | `+0.0370` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C085 | kinetics main K5 p | `p = 0.0313` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C086 | shift f2 K5 | `+6.31` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C087 | interaction K5 | `−0.0337` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C088 | K2 assay | `0.2162` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C089 | K2 weibull | `0.3175` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C090 | K2 crossover diff | `−0.1014` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C091 | K2 crossover CI | `[−0.1584, −0.0424]` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C092 | K2 crossover p | `p = 0.0020` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C093 | K2 crossover f2 | `+7.58` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C094 | K2 LOFO diff | `−0.1171` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C095 | K2 LOFO p | `p = 0.0008` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C096 | K2 group wins | `22/34` | `unified_paper/tables/release_pfn/table_lodgo_k2_group_crossover.csv` | **VERIFIED** |
| C097 | K5 weibull | `0.1519` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C098 | K5 weibull vs assay | `by 0.0336` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C099 | K5 weibull vs assay p | `p = 0.0343` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C100 | K5 lgbm all | `0.1188` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C101 | matched ML min p | `0.0570` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C102 | matched ML all lower | `18/18` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C103 | top group xgb 1 | `0.0866 versus 0.1734` | `unified_paper/tables/release_pfn/table_lodgo_k2_group_crossover.csv` | **VERIFIED** |
| C104 | top group xgb 2 | `0.1327 versus 0.3115` | `unified_paper/tables/release_pfn/table_lodgo_k2_group_crossover.csv` | **VERIFIED** |
| C105 | overshoot assay | `10.10%` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C106 | overshoot full | `0.82%` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C107 | overshoot assay n | `272/2,693` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C108 | overshoot full n | `22/2,693` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C109 | max pred assay | `1.658` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C110 | max pred full | `1.041` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C111 | mono assay | `0.91%` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C112 | mono full | `4.93%` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C113 | mono pairs | `2,517` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C114 | t>120 full | `0.1114` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C115 | t>120 assay | `0.2160` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C116 | t>120 assay raw | `0.4020` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C117 | bag8 K5 mae | `0.1948` | `release_pfn/results/bagged_stats/summary_by_regime.csv` | **VERIFIED** |
| C118 | bag8 K5 cov | `86.9%` | `release_pfn/results/bagged_stats/summary_by_regime.csv` | **VERIFIED** |
| C119 | full K5 cov | `63.4%` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C120 | release single cov range | `61.7%–64.2%` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C121 | bag8 cov range | `86.9%–87.5%` | `release_pfn/results/bagged_stats/summary_by_regime.csv` | **VERIFIED** |
| C122 | bag8 width | `0.459 to 0.654` | `release_pfn/results/bagged_stats/summary_by_regime.csv` | **VERIFIED** |
| C123 | ext release_pfn_4m_full_s20261202_final K0 | `0.3436` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C124 | ext release_pfn_4m_full_s20261202_final K1 | `0.2196` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C125 | ext release_pfn_4m_full_s20261202_final K2 | `0.3913` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C126 | ext mean_curve K0 | `0.2598` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C127 | ext xgboost K0 | `0.2693` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C128 | ext release_pfn_4m_assay_shift_only_s20261202_final K1 | `0.4088` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C129 | ext xgboost_all_source K1 | `0.1545` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C130 | ext xgboost K1 | `0.3633` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C131 | ext mean_curve K2 | `0.0216` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C132 | ext mechanistic_fit K2 | `0.0269` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C133 | ext release_pfn_4m_assay_shift_only_s20261202_final K2 | `0.1799` | `unified_paper/tables/release_pfn/final_stats_summary_by_regime.csv` | **VERIFIED** |
| C134 | ext bag8 K1 | `0.1831` | `release_pfn/results/bagged_stats/summary_by_regime.csv` | **VERIFIED** |
| C135 | conformal strata | `40 valid bounded-PAVA strata` | `unified_paper/tables/release_pfn/table_conformal_f2_summary.csv` | **VERIFIED** |
| C136 | conformal coverage | `from 76.5% to 100.0%` | `unified_paper/tables/release_pfn/table_conformal_f2_summary.csv` | **VERIFIED** |
| C137 | conformal certify | `0 of 3,056` | `release_pfn/results/final_stats/conformal_f2_audit.json` | **VERIFIED** |
| C138 | fixed grid assay_shift_only K0 | `0.3079` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C139 | fixed grid assay_shift_only K1 | `0.3058` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C140 | fixed grid assay_shift_only K2 | `0.2411` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C141 | fixed grid assay_shift_only K5 | `0.1891` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C142 | fixed grid full K0 | `0.3207` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C143 | fixed grid full K1 | `0.3415` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C144 | fixed grid full K2 | `0.2732` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C145 | fixed grid full K5 | `0.2096` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C146 | synth TabICLv2 matched rho | `0.2582` | `unified_paper/table_unified_cross_modality_synthesis.csv` | **VERIFIED** |
| C147 | rel full K1 | `0.9665` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C148 | rel full K3 | `0.8695` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C149 | rel full K5 | `0.8294` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C150 | rel batch_only K1 | `1.0779` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C151 | rel batch_only K3 | `0.9097` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C152 | rel batch_only K5 | `0.8407` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C153 | rel generic K0 | `1.3327` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C154 | rel mixture_only K0 | `1.0748` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C155 | rel GP K0 | `1.1387` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C156 | rel TabICLv2 K0 | `1.1993` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C157 | rel XGBoost K10 | `0.8736` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C158 | rel GP K10 | `0.9747` | `unified_paper/tables/formulation_pfn/table1_overall_by_k.csv` | **VERIFIED** |
| C159 | ensemble K0 | `1.1405` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C160 | ensemble rel CI | `0.7983 [0.7462, 0.8522]` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C161 | static coverage TabICLv2 | `85.3%–95.3%` | `unified_paper/tables/formulation_pfn/table4_rq4_calibration_and_al.csv` | **VERIFIED** |
| C162 | static coverage GP | `82.4%–98.6%` | `unified_paper/tables/formulation_pfn/table4_rq4_calibration_and_al.csv` | **VERIFIED** |
| C163 | checkpoint 7500 | `0.8122` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C164 | checkpoint 15000 | `0.7860` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C165 | checkpoint 22500 | `0.7813` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C166 | ensemble rel diff | `+0.0134` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C167 | ensemble rel diff q | `q = 0.81` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C168 | ensemble cov diff | `+0.0078` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C169 | ensemble cov diff q | `q = 0.0079` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C170 | mask q full_study_code | `q = 0.169` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C171 | mask q batch_only_study_code | `q = 0.386` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C172 | mask q full_target_flag | `q = 5.0 × 10−6` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C173 | mask q batch_only_target_flag | `q = 2.0 × 10−5` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C174 | mask batch target CI | `[+0.1204, +0.2340]` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C175 | cap1500 CI full | `[0.0787, 0.1713]` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C176 | cap1500 CI generic | `[0.1518, 0.4421]` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C177 | cap1500 q full | `q = 0.0036` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C178 | cap1500 q generic | `q = 0.0047` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C179 | cap1500 q TabICLv2 | `q = 0.552` | `unified_paper/tables/formulation_pfn/table_s7_secondary_analyses.csv` | **VERIFIED** |
| C180 | TabICLv2 wins | `full had 9 endpoint-level MAE wins with BH q < 0.05 across all K and TabICLv2 had 4 (3/9 wins for full at K = 10)` | `unified_paper/tables/formulation_pfn/table3_paired_wilcoxon_vs_baselines.csv` | **VERIFIED** |
| C181 | summary 0.8512 | `0.8512` | `formulation_pfn/results/ablation_full_4m/train_log.jsonl` | **VERIFIED** |
| C182 | summary 0.8443 | `0.8443` | `formulation_pfn/results/secondary_full_4m_seed43/train_log.jsonl` | **VERIFIED** |
| C183 | summary 0.8459 | `0.8459` | `formulation_pfn/results/secondary_full_4m_seed44/train_log.jsonl` | **VERIFIED** |
| C184 | summary −0.0979 | `−0.0979` | `release_pfn/results/release_pfn/release_pfn_4m_assay_shift_only_s20261202_final_predictions.csv + release_pfn/results/baselines/mechanistic_fit_predictions.csv` | **VERIFIED** |
| C185 | summary −0.1148 | `−0.1148` | `release_pfn/results/release_pfn/release_pfn_4m_assay_shift_only_s20261202_final_predictions.csv + release_pfn/results/baselines/mechanistic_fit_predictions.csv` | **VERIFIED** |
| C186 | LiposomeDB constant folds | `109 of the 180` | `formulation_pfn/results/eval_ablation_full/per_split_metrics.csv` | **VERIFIED** |
| C187 | long-horizon overshoot | `48.25%` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C188 | long-horizon points | `6 curves, 114 points` | `unified_paper/tables/release_pfn/table_pointwise_pava_and_horizon_sensitivity.csv` | **VERIFIED** |
| C189 | antibody folds | `165 folds from 11 studies` | `formulation_pfn/data/benchmarks/eval_splits_antibody_disjoint.json` | **VERIFIED** |
| C190 | bag source rows | `from 7.3% to 58.0%` | `release_pfn/data/benchmarks/eval_splits.json + release_pfn/results/bagged_sensitivity/release_pfn_4m_full_s20261202_bag8_bag_coverage.json` | **VERIFIED** |
| C191 | salt | `less than 0.0015` | `release_pfn/results/salt_sensitivity/release_pfn_4m_full_s20261202_salt{101,202}_predictions.csv` | **VERIFIED** |
| C192 | log1p range | `by 0.0032 to 0.0125` | `unified_paper/tables/release_pfn/table_log1p_descriptor_sensitivity.csv` | **VERIFIED** |
| C193 | shift main K1 | `−0.0323` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C194 | shift main K5 LOFO | `−0.0653` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C195 | shift main K5 crps | `−0.0613` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C196 | shift main K5 cov | `+0.1643` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C197 | shift main K0 p | `p = 0.1126` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C198 | interaction K5 p | `p = 0.0526` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C199 | kinetics f2 K5 | `lowered f2 by 4.48` | `unified_paper/tables/release_pfn/final_stats_factorial_ablation_2x2.csv` | **VERIFIED** |
| C200 | K3 vs weibull | `−0.0015` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C201 | K3 vs weibull p | `p = 0.8132` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C202 | K5 lgbm all diff | `+0.0668` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C203 | K0 xgb diff | `+0.0352` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C204 | K0 xgb p | `p = 0.0034` | `unified_paper/tables/release_pfn/final_stats_paired_stats_vs_baselines.csv` | **VERIFIED** |
| C205 | top groups | `(PTX-PLA-co-PALA and TAA-PLGA-co-PALA), matched XGBoost was more accurate still (0.0866 versus 0.1734 and 0.1327 versus 0.3115)` | `unified_paper/tables/release_pfn/table_lodgo_k2_group_crossover.csv` | **VERIFIED** |
| C206 | fixed grid assay_shift_only K3 | `0.2287` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C207 | fixed grid full K3 | `0.2509` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C208 | fixed grid n | `2,693 points in 176 curves` | `release_pfn/results/release_pfn/release_pfn_4m_{full,assay_shift_only}_s20261202_final_pointwise.csv.gz` | **VERIFIED** |
| C209 | bag8 nll | `from +0.367 to −0.319` | `release_pfn/results/bagged_stats/summary_by_regime.csv` | **VERIFIED** |
| C210 | bag8 cov change | `from 63.4% to 86.9%` | `release_pfn/results/bagged_stats/summary_by_regime.csv` | **VERIFIED** |
| C211 | external timepoints | `only three or four positive timepoints per curve` | `unified_paper/tables/release_pfn/table_external_per_curve.csv` | **VERIFIED** |
| C212 | antibody full | `(0.2504 versus 0.2506 log10 cP)` | `unified_paper/tables/formulation_pfn/table_s6_mab_antibody_disjoint.csv` | **VERIFIED** |
| C213 | antibody TabICLv2 | `(0.2308)` | `unified_paper/tables/formulation_pfn/table_s6_mab_antibody_disjoint.csv` | **VERIFIED** |
| C214 | conformal n | `0 of 3,056 test evaluations had a lower bound of f2 ≥ 50` | `release_pfn/results/final_stats/conformal_f2_audit.json` | **VERIFIED** |
| C215 | conformal max | `the largest lower bound was 43.83` | `release_pfn/results/final_stats/conformal_f2_audit.json` | **VERIFIED** |
| C216 | conformal negative | `2,441 of 3,056 (79.9%) were negative` | `release_pfn/results/final_stats/conformal_f2_audit.json` | **VERIFIED** |
