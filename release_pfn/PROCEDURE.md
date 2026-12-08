# PROCEDURE — End-to-End Local CPU → Qualia A100 80 GB Runbook

Follow these exact steps sequentially. Never skip `Step 1` or `Step 3` (wall-time step budgeting) before committing GPU hours.

---

## Step 0: Local Environment & Unit Gate (CPU)

```powershell
cd E:\ReleasePFN
pip install -e . --no-build-isolation --no-deps
python -m py_compile src\release_pfn\*.py scripts\*.py tests\*.py
pytest tests\ -v
```

Confirm all unit tests pass (`test_core_model.py`, `test_priors.py`, `test_data_metrics_baselines.py`).

---

## Step 1: Fetch & Pack Public Benchmarks + Audited External Corpus (CPU)

```powershell
python scripts\00_fetch_and_pack_benchmarks.py
```

Produces strictly `allow_pickle=False` artifacts under `data/benchmarks/`:
- `lai_bannigan.npz` (`Dataset_17_feat.csv`, deduplicated on `(Experimental_index, Time)`, `T=0.25/0.5/1.0` stripped before indexing, real values `> 1.0` preserved)
- `microsphere_lit_ext.npz` (only if verified `is_cumulative is True` multi-timepoint drug curves exist from `E:\Microsphere model`, with non-fabricated missing features)
- `benchmark_inventory.json` (SHA-256 checksums, deduplication & exclusion logs, DOI overlap audit)
- `eval_splits.json` (`lai_bannigan_lodgo`, `lai_bannigan_lofo` with same-group sibling counts, optional `microsphere_lit_ext`; fixed `max_src_rows = max_ctx_len - 5` curve-level source packing identical across `K_early ∈ {0, 1, 2, 3, 5}`)

Run matched-context baselines AND `--all-source` sensitivity on CPU immediately:

```powershell
python scripts\04_eval_baselines.py --splits data\benchmarks\eval_splits.json --out-dir results\baselines
python scripts\04_eval_baselines.py --splits data\benchmarks\eval_splits.json --out-dir results\baselines_all_source --all-source
```

---

## Step 2: Generate Paired Fixed Synthetic Validation Shards (CPU)

```powershell
python scripts\01_generate_prior_shards.py --config configs\dev_4m.json --arms generic kinetics_only assay_shift_only full --num-episodes 128 --seed 99991 --out-dir data\shards\val_dev4m
```

---

## Step 3: Timed A100 Throughput Pilot & Step Budget Lock (GPU, ~5 min)

Never use nominal step counts blindly. Measure actual A100 forward + backward + optimizer + prior-generator + BF16 wall time on longest supported context shapes (`max_ctx_len = 256`), subtract validation/checkpoint reserve, and compute the exact common step count $S$ for all 4 factorial arms:

```bash
python scripts/06_a100_pilot_and_budget.py --config configs/dev_4m.json --bf16 --hours-total 8.0 --reserve-eval-hours 1.2
```

Use the printed `recommended_max_steps` (`S`) identically for all 4 arms, with warmup and eval cadence rescaled proportionally to `S`.

---

## Step 4: Train All 4 Matched Factorial Arms (`common final step S`, GPU)

```bash
for ARM in generic kinetics_only assay_shift_only full; do
  python scripts/02_train_release_pfn.py \
    --config configs/dev_4m.json \
    --arm "$ARM" \
    --max-steps "$S" \
    --val-shard "data/shards/val_dev4m/val_${ARM}.npz" \
    --out-dir "checkpoints/dev_4m_${ARM}" \
    --bf16 \
    --seed 20261202
done
```

Evaluate **`checkpoint_final.pt`** (common final step `S` across all 4 arms) as the primary factorial contrast. If compute budget remains, prioritize a **second paired 4-arm training seed** (`--seed 20261203`) before spending compute on a single `full_13m_10h` run.

---

## Step 5: Frozen Benchmark Evaluation (`ReleasePFN`)

```bash
for ARM in generic kinetics_only assay_shift_only full; do
  python scripts/03_eval_release_pfn.py \
    --checkpoint "checkpoints/dev_4m_${ARM}/checkpoint_final.pt" \
    --tag "release_pfn_4m_${ARM}" \
    --splits data/benchmarks/eval_splits.json \
    --out-dir results/release_pfn \
    --device cuda
done
```

---

## Step 6: Aggregate Results, Group-Clustered Bootstrap, Wilcoxon & Leakage Audit (CPU)

```bash
python scripts/05_aggregate_and_stats.py \
  --splits data/benchmarks/eval_splits.json \
  --pred-dirs results/release_pfn results/baselines results/baselines_all_source \
  --out-dir results/final_stats
```

Inspect `results/final_stats/summary_by_regime.csv`, `results/final_stats/factorial_ablation_2x2.csv`, `results/final_stats/paired_stats_vs_baselines.csv`, and `results/final_stats/leakage_audit.json`.
