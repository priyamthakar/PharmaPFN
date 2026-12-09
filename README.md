# PharmaPFN (`FormulationPFN` + `ReleasePFN`)

**Manuscript Title:**
*ReleasePFN and FormulationPFN: Pretrained Prior-Fitted Models for Few-Shot Cross-Lab Formulation Transfer and Drug-Release Forecasting*

**Authors:** Priyam Thakar, Tejal Mehta\*
*Department of Pharmaceutics, Institute of Pharmacy, Nirma University, Ahmedabad, India*

---

## Overview

This repository provides the complete code, protocol locks, frozen split manifests, packed benchmark archives (`allow_pickle=False`), audited evaluation tables, main and supplementary figures, data provenance ledgers, and offline test suites for **FormulationPFN** (`4,110,948` parameters) and **ReleasePFN** (`4,974,436` parameters):

- **[`formulation_pfn/`](./formulation_pfn/)** — Cross-lab few-shot (`K ∈ {0, 1, 3, 5, 10}` labeled formulations in a held-out study) static formulation property transfer across **4 primary pharmaceutical corpora / 9 endpoints / 1,965 study-disjoint folds** (`LiposomeDB v0.2`, `LNP-Atlas-712`, `LNPDB`, `mAbViscFormDB`), 11 baselines including `TabICLv2` (8 estimators, batch size 2), `ResidualCatBoost`, and `ResidualRidge`, 5-learner paired fixed-test active learning (`285` episodes), metadata masking, checkpoint scaling, 3-seed matched-`30k` mixture-CDF ensembling, `cap=1500` long-context sensitivity, and descriptor-collision deduplication audits.
- **[`release_pfn/`](./release_pfn/)** — Early-timepoint (`K_early ∈ {0, 1, 2, 3, 5}` early observations on the target formulation) longitudinal drug-release trajectory forecasting for polymeric long-acting injectables (**Bannigan *Nat. Commun.* 2023**: `34` `DP_Group`s, `1,798` primary LODGO/LOFO splits, plus `10` splits on a `4`-curve external microsphere stress test = `1,808` release splits total), bounded isotonic PAVA projection, FDA $f_2$ similarity factor & split conformal bounds, `bag8` multi-context mixture uncertainty, `t > 120 d` long-horizon extrapolation, and post-hoc `log(1 + x)` descriptor-scaling and curve-code hash-salt checks.
- **[`unified_paper/`](./unified_paper/)** — All **`5` main figures** (`.pdf`, `.svg`, 300-DPI `.png` + [`FIGURE_CAPTIONS.md`](./unified_paper/figures/main/FIGURE_CAPTIONS.md)), all **`41` audited main + SI CSV tables** (`11` FormulationPFN + `29` ReleasePFN + `1` cross-modality synthesis CSV, plus `1` ReleasePFN JSON analysis manifest), all **`26` archived supplementary figure exports** (Tables S1–S10 & Figures S1–S6 matching Manuscript Table 5), and reproducible figure/value scripts (`scripts/`).

---

## Key Provenance & Summary Documents

- **[`Supporting_Information_PharmaPFN.pdf`](./Supporting_Information_PharmaPFN.pdf)** — Compiled Supporting Information PDF (Tables S1–S10 inventory & formatted key summary tables, plus all 14 panels of Supplementary Figures S1–S6).
- **[`DATA_PROVENANCE_LEDGER.md`](./DATA_PROVENANCE_LEDGER.md)** & **[`DATA_PROVENANCE_LEDGER.csv`](./DATA_PROVENANCE_LEDGER.csv)** — Complete claim-to-primary-source ledger (`216/216` verified manuscript claims) with SHA-256 digests for all 11 packed `.npz` benchmark archives, 5 frozen split manifests, and 10 trained model checkpoints.
- **[`UNIFIED_RESULTS_SUMMARY.md`](./UNIFIED_RESULTS_SUMMARY.md)** — Audited numerical summary and boundary conditions across both static formulation transfer and longitudinal drug-release forecasting.
- **[`provenance_manifest.json`](./provenance_manifest.json)** — Machine-readable SHA-256 checksum manifest covering tracked root documents, frozen split manifests, packed benchmark archives, core source/config files, and all `unified_paper/` tables, figures, and scripts.
- **Protocol Locks & Architecture Specs:**
  - [`formulation_pfn/PROTOCOL_LOCK.md`](./formulation_pfn/PROTOCOL_LOCK.md) · [`formulation_pfn/ARCHITECTURE_AND_PRIORS.md`](./formulation_pfn/ARCHITECTURE_AND_PRIORS.md)
  - [`release_pfn/PROTOCOL_LOCK.md`](./release_pfn/PROTOCOL_LOCK.md) · [`release_pfn/ARCHITECTURE_AND_PRIORS.md`](./release_pfn/ARCHITECTURE_AND_PRIORS.md)
- **[`LICENSE`](./LICENSE)** — Apache-2.0 for original code and documentation; third-party benchmark datasets retain their original licenses and terms of use.

---

## Model Checkpoints, Logits & Raw Prediction Archives (`v1.0.0` Release)

To keep `git clone` fast and lightweight, large binary model weights (`*.pt`, `35` checkpoints), raw per-row prediction dumps (`predictions.csv.gz`, `33` files), and saved distribution logits (`logits.npz`, `7` files) are distributed as versioned release archives on the **[`v1.0.0` GitHub Release](https://github.com/priyamthakar/PharmaPFN/releases/tag/v1.0.0)** alongside `SHA256SUMS.txt`:

1. `formulation_pfn_checkpoints.tar.gz` — All `FormulationPFN` 2×2 factorial, checkpoint-scaling, and multi-seed `.pt` checkpoints.
2. `release_pfn_checkpoints.tar.gz` — All `ReleasePFN` 2×2 factorial arm final checkpoints (`full`, `assay_shift_only`, `kinetics_only`, `generic`) plus the `full` arm `checkpoint_best.pt` (`5` `.pt` files; `log1p` and curve-code hash-salt checks are inference-time sensitivities on the frozen weights).
3. `predictions_and_logits.tar.gz` — All archived per-split `predictions.csv.gz` (`33` files) and `logits.npz` (`7` files) evaluation outputs across primary, secondary, and external evaluations (including the archived predictions and logits for `eval_secondary_full_seed43_best`).
4. `SHA256SUMS.txt` — Exact SHA-256 checksums for all `3` release archives and all `75` individual archived files, matching all `10/10` checkpoints in `DATA_PROVENANCE_LEDGER.csv` and `11/12` unique checkpoints in Table S3 (`secondary_full_4m_seed43/best.pt` reflects the final saved best checkpoint after completion of the 30,000-step run, while the archived `eval_secondary_full_seed43_best` predictions and logits are included in `predictions_and_logits.tar.gz`).

To restore all checkpoints and raw predictions into their exact repository paths:

```bash
gh release download v1.0.0 --repo priyamthakar/PharmaPFN --dir release_assets
tar -xzf release_assets/formulation_pfn_checkpoints.tar.gz
tar -xzf release_assets/release_pfn_checkpoints.tar.gz
tar -xzf release_assets/predictions_and_logits.tar.gz
```

---

## Directory Layout

```text
PharmaPFN/
├── README.md
├── LICENSE
├── CITATION.cff
├── DATA_PROVENANCE_LEDGER.md
├── DATA_PROVENANCE_LEDGER.csv
├── UNIFIED_RESULTS_SUMMARY.md
├── provenance_manifest.json
├── formulation_pfn/        # FormulationPFN package (src, scripts, configs, data/benchmarks, results, paper, tests)
├── release_pfn/            # ReleasePFN package (src, scripts, configs, data/benchmarks, results, tests)
└── unified_paper/
    ├── table_unified_cross_modality_synthesis.csv
    ├── scripts/               # build_main_figures.py, manuscript_values.py, verify_manuscript.py, build_manuscript_docx.py
    ├── tables/
    │   ├── formulation_pfn/   # 11 audited main + SI CSVs (Tables S1, S3–S7)
    │   └── release_pfn/       # 29 audited main + SI CSVs + final_analysis_manifest.json (Tables S2–S3, S8–S10)
    └── figures/
        ├── main/              # 5 publication main figures (.pdf/.svg/.png = 15) + FIGURE_CAPTIONS.md
        ├── formulation_pfn/   # 6 archived SI figures (.pdf/.svg/.png = 18; Figures S1–S5)
        └── release_pfn/       # 8 archived SI figures (300-DPI .png; Figures S1, S3, S6)
```

---

## Offline Verification & Reproducibility Quickstart

Run both independent offline test suites (`140` tests total: `80` in `formulation_pfn` + `60` in `release_pfn`), recompute all `216` manuscript registry values, and rebuild all `5` main figures directly from the shipped frozen `.npz` archives and audited CSV tables:

```bash
# 1. Run all 140 offline unit tests
pytest formulation_pfn/tests -q
PYTHONPATH=release_pfn/src pytest release_pfn/tests -q

# 2. Rebuild all 5 publication main figures (.pdf, .svg, 300-DPI .png)
python unified_paper/scripts/build_main_figures.py

# 3. Verify SHA-256 digests in provenance_manifest.json
python -c "import json, hashlib, pathlib; m=json.loads(pathlib.Path('provenance_manifest.json').read_text()); bad=[f for s in m.values() if isinstance(s,dict) for f,h in s.items() if hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()!=h]; print('Mismatches:', len(bad))"
```

*Note on raw reconstruction vs. offline replay:* Both subpackages ship frozen, `allow_pickle=False` packed `.npz` benchmark archives and frozen split manifests for deterministic offline replay. Rebuilding the `.npz` archives from raw source corpora requires obtaining `LiposomeDB v0.2`, `LNP-Atlas-712`, `LNPDB`, `mAbViscFormDB`, the Bannigan *Nat. Commun.* (2023) dataset, and the external microsphere curves from their original publications.
