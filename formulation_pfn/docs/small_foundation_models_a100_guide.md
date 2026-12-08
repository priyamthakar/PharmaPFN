# Small Foundation Models (SFMs) Trainable in a Few Hours on 1× NVIDIA A100 80GB

> **Scope & Evidence Labeling:** Synthesized from 5 parallel specialist reports covering 2024–2026 models, codebases, and scaling math. Every Hugging Face ID, GitHub repo, parameter count, and license is verified against retrieved sources; **1× A100 80GB** wall-clock runtimes and VRAM budgets explicitly distinguish **[Verified]** benchmarks from **[Est.]** single-GPU engineering calculations.

---

## 1. 1× NVIDIA A100 80GB Few-Hour Compute Envelope

### Hardware Ceiling & 2025–2026 Single-GPU Speed Stack
* **Peak Compute:** **312 TFLOPS** dense BF16/FP16 (`624 TFLOPS` only with 2:4 structured sparsity; **no native FP8 Tensor Cores** unlike H100's 1,979 TFLOPS FP8).
* **Memory:** **80 GB HBM2e** (`2,039 GB/s` SXM4 / `1,935 GB/s` PCIe).
* **Realistic MFU:** **35%–55% MFU** (`109.2–171.6 effective TFLOP/s`, or **`3.93×10¹⁷ – 6.18×10¹⁷` FLOPs/hour**) using:
  * **`bf16` + FlashAttention-2** (varlen sequence packing / unpadding)
  * **`torch.compile`** + **Liger-Kernel** (fused Triton RMSNorm/RoPE/SwiGLU/CrossEntropy: +15–20% throughput, −40–60% peak activation memory)
  * **`Muon` / `NorMuon`** optimizer on 2D hidden weights (orthogonalized BF16 Newton-Schulz updates cut tokens-to-loss cleanly on A100 without needing FP8)
  * **Modern frameworks:** `modded-nanogpt`, `nanochat`, `LitGPT`, `Unsloth` (~1.9–2× faster LoRA/CPT, 80–90% less GRPO VRAM), `TRL` (`GRPOTrainer` with `vllm_mode="colocate"`). *(Avoid starting new stacks on `torchtune`, whose active development wound down July 2025 in favor of `torchtitan`.)*

### What Fits on 1× A100 80GB by Time Budget **[Est. via $C \approx 6ND$ @ 35%–55% MFU]**

| Wall-Clock Budget | Total Compute $C$ | **Train From Scratch** (`20×` Chinchilla → `200×` Overtrained) | **Full-Weight Domain CPT** (Existing SFM) | **LoRA / QLoRA SFT & GRPO RLVR** |
| :--- | :--- | :--- | :--- | :--- |
| **1–2 Hours** | `3.9e17 – 1.2e18` FLOPs | **18M–102M params** (`1.1B–6.4B` tokens); **1M–15M PFNs** (`0.5M–2M` synthetic tasks); **0.5M–3.3M MLIPs** | **15M–150M** encoders/SMILES/scRNA (`0.2B–1.2B` tok); **200M–600M** protein/mAb (`50M–250M` tok) | **4B–9B** 16-bit LoRA SFT (e.g., `CellGemma-E4B`, `Qwen3.5-4B/9B`); **0.8B–4B** GRPO; **≤32B** 4-bit QLoRA |
| **3–6 Hours** | `1.2e18 – 3.7e18` FLOPs | **31M–176M params** (`2.0B–11.1B` tokens); **4M–25M domain PFNs** (`1M–4M` synthetic tasks); **20M–50M** specialists (`AbLang2`-scale, `scPRINT` subset, `STATE-ST`) | **150M–395M** `ModernBERT`/`BioModernBERT` (`0.5B–4.0B` tok); **0.6B–1.7B** `Qwen3`/`SmolLM2` (`0.1B–0.8B` tok) | Multi-epoch **4B–9B** LoRA CPT/SFT (`CellGemma`, `MedGemma-4B`, `TxGemma-9B`) + full GRPO runs (`0.8B–8B`) |
| **6–12 Hours** | `2.4e18 – 7.4e18` FLOPs | **44M–249M params** (`2.8B–15.7B` tokens, e.g. `124M GPT-2` / `nanochat d8–d12` / `nanoVLM ~222M`) | **1.0B–1.7B** full CPT (`0.4B–1.0B` tok); **3B–4B** 8-bit AdamW + Liger CPT (`100M–350M` tok) | Full multi-stage SFT + GRPO pipelines (e.g., finishing `Bio Writing Paraphraser` `Qwen3-14B-Base` SFT + RLVR) |

---

## 2. Domain-by-Domain Small Foundation Model Catalog

### 2.1 Chemical, Polymer & Lipid/Formulation Foundation Models

| Model | Params | License | Exact HF ID / Repo | Training Mode in ≤6h (1× A100) | Best Use Case & Portfolio Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ChemBERTa-2** (`-77M-MLM/MTR`, `-10M`) | **~3.4M** *(77M = corpus size)* | **MIT** | `DeepChem/ChemBERTa-77M-MLM` ([GH](https://github.com/deepchem/deepchem)) | **Scratch** on 5M–10M SMILES (~1–3h); CPT/FT (<20m) | Ultra-fast baseline SMILES encoder (`ADMET`, `LiposomeDB`) |
| **ChemBERTa-3** (`ChemBERTa-100M-MLM`) | **92.1M** | **MIT** | `DeepChem/ChemBERTa-100M-MLM` ([GH](https://github.com/deepforestsci/chemberta3)) | **CPT** (1–5M mols, ~2–6h); Full FT (~15–45m) | 2026 ZINC20-pretrained encoder for `JCIM` Project 2 ADMET |
| **MoLFormer-XL** | **46.8M** | **Apache-2.0** | `ibm-research/MoLFormer-XL-both-10pct` ([GH](https://github.com/IBM/molformer)) | **CPT** (1–10M mols, ~1–6h); Full FT (~5–30m) | Linear-attn RoPE SMILES encoder for `JCIM` Project 2 & `LNPDB` |
| **MolEncoder** *(2025)* | **~15.2M** | **MIT** | `fabikru/MolEncoder` ([HF](https://huggingface.co/fabikru/MolEncoder)) | **Scratch** on 1M–10M SMILES (~0.5–3h); FT (<20m) | Cleanest ModernBERT + 30% MLM template for scratch chemical pretraining |
| **ModernMolBERT** (`small` / `base`, 2026) | **34.1M** / **~114M** | **MIT** | `HauserGroup/ModernMolBERT-small-v0` ([HF](https://huggingface.co/HauserGroup/ModernMolBERT-small-v0)) | **Scratch** (`small`, 2.4M–10M SELFIES, ~1.5–5h); FT (~5–30m) | Atom-Pair-Encoded SELFIES ModernBERT; high-validity chemical modeling |
| **ModChemBERT** | **~110M–149M** | **Apache-2.0** | `Derify/ModChemBERT-MLM` (`-DAPT`, `-TAFT`) ([GH](https://github.com/emapco/ModChemBERT)) | **CPT / DAPT** (1–5M SMILES, ~2–6h); FT (~10–40m) | ModernBERT-base 8K-ctx chemistry with DAPT + multi-task alignment |
| **SELFormer / -Lite** | **86.7M** / **58.3M** | **GPL-3.0** *(copyleft)* | `HUBioDataLab/SELFormer-Lite` ([HF](https://huggingface.co/HUBioDataLab/SELFormer-Lite)) | **Scratch** (~2.1M ChEMBL SELFIES, ~3–8h); FT (~10–30m) | Academic SELFIES baseline (watch GPL-3.0) |
| **MiniMol** | **10M** | **MIT** | `graphcore-research/minimol` ([GH](https://github.com/graphcore-research/minimol)) | **CPT / Full FT** (~5–45m; scratch >12h on 500M labels) | LargeMix-pretrained 2D MPNN for `JCIM` Project 2 |
| **CheMeleon** *(Chemprop v2, 2025)* | **8.7M** (MPNN) / **12.9M** | **MIT** | `JacksonBurns/chemeleon` ([GH](https://github.com/JacksonBurns/chemeleon)) | **Full FT** via `chemprop --from-foundation chemeleon` (<20m) | 1,613-Mordred-distilled D-MPNN; fast strong baseline for `LiposomeDB`/`ADMET` |
| **Uni-Mol / Uni-Mol2** | **47.6M** / **84M–164M** | **MIT** | `dptech/Uni-Mol-Models` · `dptech/Uni-Mol2` ([GH](https://github.com/dptech-corp/Uni-Mol)) | **CPT** (10k–200k 3D confs, ~1–8h); Full FT (~10–60m) | 3D conformer encoder for `JCIM` Project 2 & `COMET`/`TransLNP` |
| **MMELON** (`biomed.sm.mv-te-84m`) | **84.6M** | **Apache-2.0** | `ibm/biomed.sm.mv-te-84m` ([HF](https://huggingface.co/ibm/biomed.sm.mv-te-84m)) | **Full FT / LoRA** (~15–60m) | Multi-view (SMILES + 2D Graph + 2D Image) ADMET FM |
| **TransPolymer** / **polyBERT** | **~43–46M** / **25.2M** | **MIT** / **Non-Commercial (GTRC)** | `ChangwenXu98/TransPolymer` · `kuelumbus/polyBERT` | **Scratch** (`TransPolymer` ~5M PSMILES, ~2–6h); FT (<30m) | Excipient/PEG/PBAE polymer chains (`TransPolymer` is MIT) |
| **AGILE / TransLNP / LipoBART / COMET** | **<10M** / **~48M** / **45M** / **~50M+** | MIT / MIT / Apache-2.0 (base) / CC-BY+IP | `bowang-lab/AGILE` · `wklix/TransLNP` · `Sanofi-Public/LipoBART` · `alvinchangw/COMET` | **Scratch/CPT** (`AGILE` 60k–500k lipids <3h); **FT** (~10–60m) | Direct formulation/LNP baselines for `LiposomeDB v0.2` & `LNPDB` |
| **STR-Bamba / SMI-SSED / MOL-Mamba** | **426M** / **336M** / compact | **Apache-2.0** / **Apache-2.0** / **MIT** | `ibm-research/materials.str-bamba` · `xian-sh/MOL-Mamba` | **CPT / LoRA / Full FT** (~15m–6h) | `STR-Bamba` natively handles multimodal formulations, SPG polymers & SMILES |

---

### 2.2 Single-Cell, Transcriptomic & Virtual-Cell Perturbation Foundation Models

| Model | Params | License | Exact HF ID / Repo | Training Mode in ≤6h (1× A100) | Best Use Case & Portfolio Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CellGemma** *(Dec 2026)* | **~4.5B active** (~8B total; Gemma 4 E4B) | **Apache-2.0** | `google/cellgemma-e4b` ([HF](https://huggingface.co/google/cellgemma-e4b)) | **Stage 2 MLP Decoder** (<45m, <8GB); **Stage 1 LoRA/QLoRA** (~2–6h, 14–45GB) | Day-0 `cmonge-audit` on `OP3`/`Parse-10M`/`SciPlex3` + NSCLC ADC antigen priming |
| **Tahoe-x1 (`Tx1`)** *(2025/2026)* | **70M** (`Tx1-70M`), 1.3B, 3B | **Apache-2.0** | `tahoebio/Tahoe-x1` ([HF](https://huggingface.co/tahoebio/Tahoe-x1)) | **CPT / Full FT** (`Tx1-70M` <24GB VRAM, ~1–6h); `1B` LoRA | 266M-cell + Tahoe-100M drug-perturbation FM; ideal Apache-2.0 competitor to CellGemma |
| **Geneformer V1 / V2** | **10M** / **38M** / **104M** / **316M** | **Apache-2.0** | `ctheodoris/Geneformer` ([HF](https://huggingface.co/ctheodoris/Geneformer)) | **CPT** (100k–2M cells, `10M`/`38M`/`104M`, ~2–5h); **QLoRA/FT** (~0.5–3h) | Includes `V2-104M_CLcancer`; QLoRA runs in ~15% of FP32 time |
| **scGPT (`whole-human`)** | **~51.3M–53M** | **MIT** | `bowang-lab/scGPT` ([GH](https://github.com/bowang-lab/scGPT)) | **CPT / Full FT** on Norman/SciPlex3/OP3 (~1–6h; pin perturbed gene token!) | Classic MIT transformer perturbation baseline |
| **scPRINT / scPRINT-2** | **20M core** (~100M total) | **GPL-3.0** *(copyleft)* | `jkobject/scPRINT` ([GH](https://github.com/cantinilab/scPRINT-2)) | **Scratch** (subset ~200k–1M cells, ~4–8h); **CPT/FT** (~1–6h) | GRN inference + counterfactual cell generation (350M-cell v2) |
| **STATE (`SE-600M` + `ST`)** | `SE`: ~0.7B · `ST`: compact set-transformer | **Non-Commercial** | `arcinstitute/SE-600M`, `ST-HVG-*` ([GH](https://github.com/ArcInstitute/state)) | **Train `ST` from scratch** (`state tx train`, ~2–6h); `SE` frozen | Perturbation set-transition baseline (`Virtual Cell Paper` comparisons, academic only) |
| **TranscriptFormer (`TF-Sapiens`)** | **368M** train (+61M ESM2) | **MIT** (code) | `czi-ai/transcriptformer` ([GH](https://github.com/czi-ai/transcriptformer)) | **LoRA / Head FT** (~1–6h on 40/80GB A100) | Cross-species / human generative transcriptomic modeling |
| **Nicheformer** | **~49M** | **MIT** | `theislab/Nicheformer` ([HF](https://huggingface.co/theislab/Nicheformer)) | **CPT / FT** (~1–4h) | Spatial + dissociated tumor microenvironment (relevant to ADC/GBM) |
| **GENESIS / CellFlow / GEARS / biolord** | **<1M–20M** | **MIT / BSD** | `rickconci/GENESIS` · `theislab/CellFlow` · `altoslabs/perturbench` | **Train from scratch** (~15m–4h) | Distribution-level OT flow / Energy Score baselines on `Parse-10M`/`OP3`/`SciPlex3` |

---

### 2.3 Compact Protein, Antibody (mAb/ADC) & MLIP Foundation Models

| Model | Params | License | Exact HF ID / Repo | Training Mode in ≤6h (1× A100) | Best Use Case & Portfolio Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ESM-C** *(ESM Cambrian)* | **~300M** / **~600M** | **MIT** *(via `biohub/`)* | `biohub/esmc-300m-2024-12` ([GH](https://github.com/Biohub/esm)) | **LoRA CPT / Full FT** (`300M` ~1–6h); embedding extraction (<15m) | Faster/stronger MIT replacement for ESM-2 (`ADC` target & peptide encoders) |
| **ESM-2** (`8M`/`35M`/`150M`/`650M`) | **8M–650M** | **MIT** | `facebook/esm2_t30_150M_UR50D` (`_t33_650M_`) | **Full CPT** (`35M`/`150M`, ~2–6h); **LoRA** (`650M`, ~1–4h) | Standard MIT protein/antigen backbone |
| **AMPLIFY** | **120M** / **350M** | **MIT** | `chandar-lab/AMPLIFY_120M` / `_350M` ([GH](https://github.com/chandar-lab/AMPLIFY)) | **Full CPT** (`120M`, ~2–6h); **LoRA** (`350M`, ~1–5h) | Pretrained on UniRef100 + OAS + SCOP; natively OAS-aware |
| **SaProt** | **35M** / **650M** | **MIT** | `westlake-repl/SaProt_35M_AF2` / `_650M_AF2` ([GH](https://github.com/westlake-repl/SaProt)) | **LoRA FT** (`35M` **5–15m**, `650M` **15–45m** **[Verified]**) | Structure-aware (3Di Foldseek tokens) mutation & affinity $\Delta\Delta G$ |
| **AbLang2** | **44.8M** | **BSD-3-Clause** | `oxpig/AbLang2` ([GH](https://github.com/oxpig/AbLang2); HF `hemantn/ablang2`) | **Scratch** (150k–500k paired OAS, ~2–6h); **Full CPT/FT** (~15m–3h) | Fast paired VH/VL mAb encoder without germline bias |
| **AntiBERTy / p-IgGen** | **26M** / **22.1M** | **MIT** / **BSD-3-Clause** | `jeffruffolo/AntiBERTy` · `ollieturnbull/p-IgGen-developable` | **Scratch** (~2–6h on OAS subsets); **CPT/FT** (<1h) | Paired mAb developability generation (`p-IgGen`) & fast CDR embeddings |
| **IgBert / BALM-paired / Ab-RoBERTa** | **420M** / **~300M** / **125M** | **MIT** | `Exscientia/IgBert` · `brineylab/BALM-paired` · `mogam-ai/Ab-RoBERTa` | **Full FT / LoRA CPT** on paired OAS / `AbDev` (~15m–6h) | Commercial-safe mAb developability & ADC target/linker co-modeling (`GDPa1`–`GDPa5`) |
| **DPLM / DPLM-2** | **150M** / **650M** | **Apache-2.0** | `airkingbd/dplm_150m` · `dplm2_150m` ([GH](https://github.com/bytedance/dplm)) | **LoRA / Full FT** (`150M` ~1–5h) | Discrete sequence+structure diffusion for CDR/peptide redesign |
| **AIMNet2** *(2025)* | **~2.2M** (×4 ensemble) | **MIT** | `isayevlab/aimnet2-2025` ([GH](https://github.com/isayevlab/aimnetcentral)) | **Scratch** (5k–30k DFT, ~1.5–7h); **FT** (<1h; `torch.compile` 5×) | MIT universal organic + charged/radical MLIP (`JCIM` Project 1 & ADC payloads) |
| **Orb-v3 / OrbMol** | **~25.5M** | **Apache-2.0** | `orbital-materials/orb-models` ([GH](https://github.com/orbital-materials/orb-models)) | **FT** via `finetune.py` (<1–3h; ~216 steps/s direct eval) | High-throughput Apache-2.0 MLIP for ligands/solvated organics (`OrbMol-v2`) |
| **UMA (`uma-s-1p1`) / SevenNet-Omni / MatterSim** | **6.6M act** (`150M` tot) / **26M** / **0.9–4.5M** | Gated FAIR / **MIT** / **MIT** | `facebook/UMA` · `MDIL-SNU/SevenNet` · `microsoft/mattersim` | **Scratch** (`MatterSim-1M`, ~1.5–7h); **Replay FT** (**10–60m** `uma-s-1p1` **[Verified]**) | Continual-learning MLIPs with replay/EWC (`SevenNet-Omni`, `MatterSim`) |
| **MACE-OFF23 / -OFF24** | **~0.5M (S) / ~2M (M)** | **ASL** *(non-commercial)* | `ACEsuit/mace-off` ([GH](https://github.com/ACEsuit/mace)) | **Multi-head Replay FT / LoRA** (**4–10m** small, ~0.5–2.5h med **[Verified]**) | Academic gold-standard organic MLIP (`JCIM` Project 1 follow-ups) |

---

### 2.4 Tabular PFNs & Time-Series Foundation Models

| Model | Params | License (Weights) | Exact HF ID / Repo | Training Mode in ≤6h (1× A100) | Best Use Case & Portfolio Fit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NanoTabPFN** | **~1.13M** *(scale 4M–25M)* | **Apache-2.0** | `automl/nanoTabPFN` ([GH](https://github.com/automl/nanoTabPFN)) | **Train domain PFN from scratch** (<500 LOC: **~1 min** toy → **2–6h** for 4M–15M) | Primary codebase to build a **Formulation/PK/ADMET PFN from scratch** |
| **SurvPFN / SurvivalPFN** *(2026)* | **~4.4M** / **13.2M** | **Apache-2.0** (`SurvivalPFN`) | `samuelboehm/SurvPFN` · `rgklab/SurvivalPFN` ([GH](https://github.com/rgklab/SurvivalPFN)) | **Scratch** (~2–6h; `SurvPFN` = **48k steps / 6.14M tasks on 1× H100** **[Verified]**) | Exact blueprint for survival (`CoxRTL`) & right-censored bioassays |
| **TabICLv2** *(ICML 2026)* | **~27.5M** | **BSD-3-Clause** | `jingang/TabICL` ([GH](https://github.com/soda-inria/tabicl)) | **Full FT** (`FinetunedTabICLClassifier`/`Regressor`, **minutes**); scratch ~24.5 H100-days | Best commercial-safe tabular FM baseline (`LiposomeDB v0.2`, `ADMET`) |
| **MITRA v2** | **~75.7M–76.7M** | **Apache-2.0** | `autogluon/mitra-regressor-2` ([HF](https://huggingface.co/autogluon/mitra-regressor-2)) | **Full FT** (50-step recipe / 8-fold bag **~0.3–1.4h** **[Verified]**) | Strong Apache-2.0 tabular baseline for `LiposomeDB` Track 4 few-shot |
| **TabDPT v1.3 / CARTE / TabSTAR / Orion-MSP** | **78M** / **9.3M** / **47.3M** / ~128d ISAB | **Apache-2.0 / BSD-3 / MIT** | `Layer6/TabDPT` · `soda-inria/carte` · `alana89/TabSTAR` · `Lexsi/Orion-MSP` | **Zero-shot ICL / Fast FT** (<1h) | `TabSTAR` excels on text+numeric tables (lipid names + formulation ratios) |
| **TabPFN v2 / TabPFN-2.5** | **~7.2M–11M** / 18L–24L | Prior Labs / **Non-Commercial (2.5)** | `Prior-Labs/TabPFN-v2-reg` · `Prior-Labs/tabpfn_2_5` | **Full FT** on 1× 80GB (v2.5 50k ctx **explicitly targets 1× 80GB** **[Verified]**) | Academic baseline; use `TabICLv2` / `MITRA` / custom PFN for commercial |
| **Chronos-2** *(+ Chronos-Bolt)* | **~28M** (`small`), **120M** | **Apache-2.0** | `autogluon/chronos-2-small` · `amazon/chronos-2` ([GH](https://github.com/amazon-science/chronos-forecasting)) | **LoRA / Full FT** (<1h) | **Best TS FM for PK/PD:** native multivariate + past/future dosing covariates (8K ctx) |
| **Toto 2.0 / TimesFM 2.5 / MOMENT-1 / TiRex-2** | **4M–22M** / **200M** / **38M–125M** / **82.5M** | **Apache-2.0 / MIT** | `Datadog/Toto-2.0-22m` · `google/timesfm-2.5-200m-pytorch` · `AutonLab/MOMENT-1-small` | **LoRA / Full FT** (<1–2h) | `MOMENT` handles longitudinal assay classification; `Toto-2.0-22m` & `TimesFM 2.5` handle long multivariate/exogenous curves *(stay ≤2.5 on TimesFM for Apache-2.0)* |
| **TabPFN-TS** | **~11M** | **Non-Commercial** | `PriorLabs/tabpfn-time-series` ([GH](https://github.com/PriorLabs/tabpfn-time-series)) | Tabularized time+lags ICL (adapt pattern to `TabICLv2`) | Best paradigm for **irregular sparse PK sampling** + static LNP covariates |

---

### 2.5 General & Biomedical Small Language Models (Encoders & Decoders)

| Model | Params | Context | License | Exact HF ID | 1× A100 80GB Role (≤6h) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **ModernBERT-base / -large** | **149M** / **395M** | 8,192 | **Apache-2.0** | `answerdotai/ModernBERT-base` / `-large` | **Full CPT** (`0.5B–4.0B` tokens in 3–6h) & fast custom domain encoder template |
| **BioClinical-ModernBERT / ModernBERT-bio** | **150M** / **396M** | 8,192 | **MIT** / **Apache-2.0** | `thomas-sounack/BioClinical-ModernBERT-base` · `almanach/ModernBERT-bio-base` | Already CPT'd on **>53.5B–55B** PubMed/PMC/clinical tokens; best 8K bio-text base |
| **EuroBERT** | **210M** / **610M** | 8,192 | **Apache-2.0** | `EuroBERT/EuroBERT-210m` / `-610m` | Multilingual long-context encoder CPT |
| **Qwen3** (`0.6B` / `1.7B` / `4B`) | **0.6B / 1.7B / 4.0B** | 32K (`4B-2507`: 256K) | **Apache-2.0** | `Qwen/Qwen3-0.6B` / `-1.7B` / `-4B` | `0.6B–1.7B`: **Full CPT**; `4B`: **Full SFT & GRPO** |
| **Qwen3.5** *(Mar 2026)* | **0.8B / 2B / 4B / 9B** | **262,144** | **Apache-2.0** | `Qwen/Qwen3.5-0.8B` / `-2B` / `-4B` / `-9B` | Hybrid Gated DeltaNet + native multimodal; `0.8B–2B` **Full CPT**, `4B–9B` **LoRA/GRPO** |
| **Gemma 4 E2B / E4B** *(Apr 2026)* | **~2.3B eff** (5.1B tot) / **~4.5B eff** (8.0B tot) | **128K** | **Apache-2.0** | `google/gemma-4-E2B` / `google/gemma-4-E4B` | Text+image+audio + thinking modes; `E2B` **Full SFT/GRPO**, `E4B` **LoRA/GRPO** |
| **Gemma 3** (`270M` / `1B` / `4B`) | **270M / 1B / 4B** | 32K / 128K | Gemma Terms | `google/gemma-3-270m` / `-1b-pt` / `-4b-pt` | Ultra-fast task classifier/extractor (`270M` runs in minutes) |
| **SmolLM2 / SmolLM3-3B** | **135M / 360M / 1.7B / 3.08B** | 8K / 64K–128K | **Apache-2.0** | `HuggingFaceTB/SmolLM2-360M` · `SmolLM3-3B` | Clean open recipes for small CPT (`135M–1.7B`) & reasoning (`SmolLM3-3B`) |
| **MedGemma 1.5 4B / TxGemma 2B & 9B** | **~4.3B** / **2.6B & 9.2B** | 128K / 8K | HAI-DEF (gated) | `google/medgemma-1.5-4b-it` · `google/txgemma-2b-predict` / `-9b-chat` | Biomedical multimodal (`MedGemma`) & TDC molecule/protein reasoning (`TxGemma`) |
| **nanoVLM** | **~222M** | Configurable | **Apache-2.0** | `huggingface/nanoVLM` | ~750 LOC VLM (`SigLIP` + `SmolLM2-135M`) — **scratch/VLM adaptation** in 1–8h |

---

## 3. Top 5 Concrete "Train This Today" Recipes (2–6 Hours on 1× A100 80GB)

### Recipe #1: **Formulation & Pharmacokinetic Domain PFN From Scratch (`FormulationPFN` / `PK-PFN`)**
* **Why This Is #1:** Directly targets the **smoking-gun failure** uncovered in `E:\Liposome Model` (`LiposomeDB v0.2` Track 1: every ML/DL baseline lost to `DummyMedian` zero-shot across 168–203 DOIs, whereas `K=3–10` few-shot calibration drove Spearman $\rho$ from `−0.439` to `+0.459`). Training a specialized 4M–15M PFN from scratch on **mechanistic formulation + PK priors** is genuinely novel, completely Apache-2.0/BSD-3, and runs comfortably in **2–6 hours on 1× A100 80GB**.
* **Base / Codebase:** Fork [`automl/nanoTabPFN`](https://github.com/automl/nanoTabPFN) (Apache-2.0) + censored/distributional head patterns from [`rgklab/SurvivalPFN`](https://github.com/rgklab/SurvivalPFN) (`13.2M`, Apache-2.0) or [`genepi-freiburg/SurvPFN`](https://github.com/genepi-freiburg/SurvPFN) (`4.4M`; verified 48k steps / 6.14M tasks on 1× H100).
* **Architecture & Budget:** **6–8 alternating-attention layers**, `d=192–256`, `4–8 heads` (**~4.5M–13M params**), Riemann/BarDistribution quantile head. Pre-generate synthetic HDF5 chunks on CPU (`≥16 workers`) to avoid bottlenecking the A100: **~1M–3.5M synthetic tasks** (`N = 100–3,500` rows × `5–64` features) in **2–6 hours** (`~12–25 GB VRAM` in `bf16` + `torch.compile`).
* **Synthetic Prior Mix:** `25%` generic MLP/DAG tabular SCMs + `75%` domain mechanistic priors: (a) Dirichlet-simplex molar ratios + physicochemical latent factors + lab/batch random effects; (b) 1/2/3-compartment nonlinear Michaelis–Menten PK ODEs with allometric scaling & LLOQ censoring; (c) Hill dose–response + biphasic toxicity curves.
* **Publishable Angle:** Zero-shot & `K=3/5/10` few-shot benchmark against `TabICLv2` (BSD-3), `MITRA v2` (Apache-2.0), `CatBoost`, and `XGBoost` across `LiposomeDB v0.2`, `LNPDB`, `Biogen ADME`, and PK cohorts (*Digital Discovery* / *JCIM* / *NeurIPS AI4Science*).

---

### Recipe #2: **Multi-Component Lipid & Formulation `ModernBERT` Encoder From Scratch (`LipoModernBERT-42M`)**
* **Why This Stands Out:** `LipidBERT` (2024) has **no public open weights**, and standard SMILES encoders (`ChemBERTa-2`, `MoLFormer-XL`) were trained only on single drug-like molecules—never **4-component lipid formulations + ratios + RDKit lipophilicity targets**.
* **Architecture:** **~42M-parameter `ModernBERT`-style bidirectional encoder** (`12L`, `d=512`, `8H`, `GeGLU FFN=1536`, RoPE, alternating local/global FlashAttention-2 with **varlen unpadding/packing**, zero-bias linears, chemical BPE vocab = `1,024` + special formulation tokens `[ION]`, `[HELP]`, `[CHOL]`, `[PEG]`, `[POLY]`, `[MOL_RATIO]`, `[NP]`, `[PH]`).
* **Objective:** **30% MLM** (per `MolEncoder` *Digital Discovery* 2025) + **Multi-Task Regression (MTR)** auxiliary head predicting ~50–200 offline RDKit physicochemical descriptors (`cLogP`, `TPSA`, `HBD/HBA`, `Fsp3`, `QED`).
* **Dataset Curriculum & Throughput:**
  * Stage 1 (`~3.5–4.5h`): **25M–50M** unique small molecules (`PubChem` + `ZINC` + `ChEMBL 36`) at `max_len=256`.
  * Stage 2 (`~1–1.5h`): `max_len=512` curriculum heavily upsampling **`LIPID MAPS LMSD` (`50.6k`) + `LNPDB` (`19,528`) + `LANCE` (`>3,000`) + `LiposomeDB v0.2` (`3,472`) + enumerated virtual ionizable lipids**.
  * **Throughput & Budget [Est. anchored to MosaicBERT A100-80GB]:** **~350k–480k tok/s** (`~20–32 GB VRAM`, `bf16` + FA-2 unpadding) = **~2.5B–3.5B tokens in 2h** or **~5.0B–10.4B tokens in 4–6h** (**3×–12× Chinchilla-optimal** for 42M params!).
* **Publishable Angle:** Open Apache-2.0 formulation/lipid foundation encoder + study-disjoint ablation for `LiposomeDB v0.2` Path A (*Digital Discovery* / *JCIM*).

---

### Recipe #3: **`CellGemma-E4B` Stage-2 `ExpressionDecoder` + QLoRA Perturbation Adaptation (Plus `Tx1-70M` Baseline)**
* **Why This Is High-Leverage:** `google/cellgemma-e4b` (Apache-2.0, Dec 2026) and `tahoebio/Tahoe-x1` (`Tx1-70M`, Apache-2.0) allow a same-day virtual-cell benchmark and domain adaptation on your **frozen `E:\Virtual Cell Paper` splits (`OP3`, `Parse-10M`, `SciPlex3`)** or your **NSCLC ADC surface-antigen priming** screen.
* **Concrete Steps (2–6h, 1× A100 80GB):**
  1. **Custom Stage-2 `ExpressionDecoder` (~15–45m, <8 GB VRAM):** Run frozen `cellgemma-e4b` inference (`vLLM` / `transformers` BF16) on `OP3` or a curated NSCLC assay to emit ranked `+GENE`/`-GENE` residual tokens, then train a dataset-specific MLP decoder mapping `(baseline_expr, mean_shift, Stage1_residuals)` → continuous LFC.
  2. **Stage-1 QLoRA / BF16 LoRA Fine-Tuning (~2–5h, ~16–42 GB VRAM):** LoRA-adapt attention/MLP projections on 50k–300k perturbation "cell sentences" to specialize on unseen primary human donors (`OP3` / `Parse-10M`) or lung cancer (`A549`/`PC9`/`H1975`).
  3. **70M Scratch/CPT Control (~1–4h, <24 GB VRAM):** Run `Tx1-70M` (`tahoebio/Tahoe-x1`) + `GENESIS` (MIT energy-score MLP) on the identical splits.
* **Publishable Angle:** Day-0 independent audit (`cmonge-audit` Own-Mean Counterfactual $B$ + 3-way residual decomposition) testing whether CellGemma avoids variance collapse and beats `Tx1-70M`, `GENESIS`, and `GroupedCV_Ridge` under unseen-donor/scaffold shift (*Nature Machine Intelligence* Reusability Report booster or rapid *bioRxiv* brief).

---

### Recipe #4: **Commercial-Safe Antibody / ADC Co-Modeling & Developability FM (`AbLang2` / `IgBert` + `ModChemBERT` on `AbDev`)**
* **Why This Fits Your ADC Goal:** Both `ADCNet` (no OSI license) and `ABFormer` (non-commercial) have licensing blockers, while Ginkgo Bioworks' **`AbDev` (`GDPa1`–`GDPa5`)** now provides open biophysical IgG, bispecific, and VHH-Fc measurements (aggregation, HIC, polyreactivity, Tm, titer).
* **Concrete Steps (1.5–5h, 1× A100 80GB):**
  1. **Antibody CPT (optional, ~2–4h):** Continual-pretrain **`AbLang2` (45M, BSD-3)** or LoRA-adapt **`IgBert` (420M, MIT)** / **`biohub/esmc-300m-2024-12` (MIT)** on targeted paired OAS VH/VL or VHH subsets. *(Or train an `AbLang2`/`AntiBERTy` 26M–45M specialist from scratch on 150k–500k curated paired mAbs in ~2–6h.)*
  2. **Multi-Task Developability & ADC Linker-Payload Head (~20–90m, ~16–32 GB VRAM):** Fuse frozen/LoRA mAb+antigen embeddings with fine-tuned **`ModChemBERT`** / **`MolEncoder`** linker-payload SMILES embeddings + DAR scalar features via cross-attention, fine-tuned on `GDPa1`–`GDPa5` + public ADC potency/bystander datasets.
* **Publishable Angle:** Fully permissive (MIT/BSD-3/Apache-2.0) unified ADC & mAb developability predictor + lung cancer target/payload prioritization.

---

### Recipe #5: **Biomedical Domain CPT (`ModernBERT-bio`) or Verifiable-Reward GRPO (`Qwen3.5-0.8B/2B/4B`)**
* **Option A — Continual Pretrain a 150M Biomedical Encoder (`2–5h`, ~24–40 GB VRAM):**
  * Start from `almanach/ModernBERT-bio-base` (149M, Apache-2.0) or `thomas-sounack/BioClinical-ModernBERT-base` (150M, MIT) with 8,192 context.
  * Continually pretrain on **0.5B–2.5B tokens** of focused full-text PMC nanomedicine, LNP formulation, and ADMET assay extraction papers (`~121k–175k tok/s` w/ unpadding + Liger) to create a specialized long-context retrieval/NER/table-extraction encoder.
* **Option B — `Unsloth` / `TRL` GRPO RLVR on `Qwen3.5-0.8B/2B/4B` (or finish `Bio Writing Paraphraser`, `2–6h`):**
  * Using `Unsloth` (or `TRL` `vllm_mode="colocate"` + Liger), run GRPO with deterministic verifiable rewards: RDKit SMILES validity + property/scaffold constraints (for `JCIM` / molecule generation) or your remaining Phase 2 SFT + GRPO readability/factuality/anti-AI-tells reward on `E:\Bio Writing Paraphraser`.

---

## 4. Reference Links Index
* **Speedruns & SLMs:** [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) · [nanochat](https://github.com/karpathy/nanochat) · [ModernBERT](https://github.com/AnswerDotAI/ModernBERT) · [Unsloth](https://github.com/unslothai/unsloth) · [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) · [nanoVLM](https://github.com/huggingface/nanoVLM) · [BioClinical-ModernBERT](https://huggingface.co/thomas-sounack/BioClinical-ModernBERT-base) · [ModernBERT-bio](https://huggingface.co/almanach/ModernBERT-bio-base) · [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B) · [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B)
* **Chemical / Lipid:** [MolEncoder](https://huggingface.co/fabikru/MolEncoder) · [ModernMolBERT](https://huggingface.co/HauserGroup/ModernMolBERT-small-v0) · [ModChemBERT](https://huggingface.co/Derify/ModChemBERT-MLM) · [ChemBERTa-3](https://github.com/deepforestsci/chemberta3) · [CheMeleon](https://github.com/JacksonBurns/chemeleon) · [Uni-Mol2](https://huggingface.co/dptech/Uni-Mol2) · [LNPDB](https://github.com/evancollins1/LNPDB) · [COMET](https://github.com/alvinchangw/COMET) · [AGILE](https://github.com/bowang-lab/AGILE) · [STR-Bamba](https://huggingface.co/ibm-research/materials.str-bamba)
* **Single-Cell / Perturbation:** [CellGemma](https://huggingface.co/google/cellgemma-e4b) · [Tahoe-x1](https://huggingface.co/tahoebio/Tahoe-x1) · [Geneformer](https://huggingface.co/ctheodoris/Geneformer) · [scGPT](https://github.com/bowang-lab/scGPT) · [scPRINT-2](https://github.com/cantinilab/scPRINT-2) · [STATE](https://github.com/ArcInstitute/state) · [GENESIS](https://github.com/rickconci/GENESIS) · [PerturBench](https://github.com/altoslabs/perturbench)
* **Proteins / Antibodies / MLIPs:** [Biohub ESM](https://github.com/Biohub/esm) · [AMPLIFY](https://github.com/chandar-lab/AMPLIFY) · [SaProt](https://github.com/westlake-repl/SaProt) · [AbLang2](https://github.com/oxpig/AbLang2) · [IgBert](https://huggingface.co/Exscientia/IgBert) · [AbDev](https://github.com/ginkgobioworks/abdev-benchmark) · [AIMNet2](https://github.com/isayevlab/aimnetcentral) · [OrbMol/Orb-v3](https://github.com/orbital-materials/orb-models) · [UMA](https://huggingface.co/facebook/UMA)
* **Tabular PFNs & Time-Series:** [NanoTabPFN](https://github.com/automl/nanoTabPFN) · [SurvPFN](https://huggingface.co/samuelboehm/SurvPFN) · [SurvivalPFN](https://github.com/rgklab/SurvivalPFN) · [TabICLv2](https://github.com/soda-inria/tabicl) · [MITRA v2](https://huggingface.co/autogluon/mitra-regressor-2) · [Chronos-2](https://huggingface.co/amazon/chronos-2) · [Toto 2.0](https://github.com/DataDog/toto) · [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch)
