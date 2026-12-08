#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/FormulationPFN
cd "$ROOT"

export PYTHONUNBUFFERED=1
export TRITON_DEFAULT_FP_FUSION=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] Colab GPU Finish Pipeline Starting"
nvidia-smi --query-gpu=name,memory.total,utilization.gpu --format=csv,noheader
echo "=================================================================="

# 1. Install only missing packages cleanly (fast, idempotent)
python3 -c "import rdkit, catboost, tabicl, pyarrow, scipy, sklearn" 2>/dev/null || {
  echo "[$(date -u +%FT%TZ)] Installing missing Python deps (rdkit, catboost, tabicl, pyarrow, xgboost, lightgbm)..."
  pip install -q --no-input rdkit catboost tabicl pyarrow xgboost lightgbm
}

# Pick VRAM-safe micro-batch-size while keeping exact effective batch size = 32 identical
VRAM_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${VRAM_MIB:-0}" -ge 38000 ]; then
  MICRO=32
else
  MICRO=16
fi
STEPS=30000
SAVE_STEPS="7500,15000,22500,30000"
WORKERS=4
echo "[$(date -u +%FT%TZ)] Detected VRAM=${VRAM_MIB} MiB -> micro-batch-size=${MICRO} (exact effective batch 32)"

# 2. Regenerate exact deterministic fixed synthetic val_shards_full (seed 99999)
if [ ! -f "data/val_shards_full/manifest.json" ]; then
  echo "[$(date -u +%FT%TZ)] Generating val_shards_full (1024 episodes, seed 99999)..."
  python3 -u scripts/01_generate_prior_shards.py \
    --config configs/dev_4m.json --ablation full \
    --out-dir data/val_shards_full --num-episodes 1024 --shard-size 512 --seed 99999
fi

# 3. Finish Seed 44 (resume from step_22500.pt -> 30,000)
OUT_S44="results/secondary_full_4m_seed44"
DONE_S44="no"
if [ -f "$OUT_S44/step_${STEPS}.pt" ] && [ -f "$OUT_S44/train_provenance.json" ]; then
  DONE_S44=$(python3 -c "import json; d=json.load(open('$OUT_S44/train_provenance.json')); print('yes' if d.get('total_steps')==$STEPS else 'no')" 2>/dev/null || echo "no")
fi
if [ "$DONE_S44" != "yes" ]; then
  if [ ! -f "$OUT_S44/latest.pt" ] && [ -f "$OUT_S44/step_22500.pt" ]; then
    cp "$OUT_S44/step_22500.pt" "$OUT_S44/latest.pt"
    cp "$OUT_S44/step_22500.pt" "$OUT_S44/best.pt"
  fi
  echo "[$(date -u +%FT%TZ)] [STEP 1/4] Resuming Seed 44 -> step ${STEPS} (bf16 + compile, micro=${MICRO}, effective=32)..."
  python3 -u scripts/02_pretrain_formulation_pfn.py \
    --config configs/dev_4m.json \
    --ablation full \
    --online \
    --val-shard-dir data/val_shards_full \
    --out-dir "$OUT_S44" \
    --bf16 \
    --compile \
    --num-workers "$WORKERS" \
    --seed 44 \
    --max-steps "$STEPS" \
    --micro-batch-size "$MICRO" \
    --save-steps "$SAVE_STEPS" \
    --allow-microbatch-change \
    --resume
fi

# 4. Evaluate Seed 44 step_30000.pt (with --save-predictions --save-logits)
EVAL_S44="results/eval_secondary_full_seed44"
if [ ! -f "$EVAL_S44/per_split_metrics.csv" ] || [ ! -f "$EVAL_S44/logits.npz" ]; then
  echo "[$(date -u +%FT%TZ)] [STEP 2/4] Evaluating Seed 44 step_30000.pt (--save-logits)..."
  python3 -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "${OUT_S44}/step_${STEPS}.pt" \
    --run-name "full_seed44" \
    --splits-in data/benchmarks/eval_splits.json \
    --out-dir "$EVAL_S44" \
    --save-predictions \
    --save-logits \
    --fail-on-error
fi

# 5. Long-Context Sensitivity (cap=1500: full, generic, ResidualCatBoost, TabICLv2)
for ARM in full generic; do
  OUT="results/eval_secondary_cap1500_${ARM}"
  if [ ! -f "$OUT/per_split_metrics.csv" ] || [ ! -f "$OUT/eval_provenance.json" ]; then
    echo "[$(date -u +%FT%TZ)] [STEP 3/4] Evaluating ${ARM} on cap=1500..."
    python3 -u scripts/03_eval_cross_lab_kshot.py \
      --benchmark-dir data/benchmarks \
      --checkpoint "results/ablation_${ARM}_4m/step_${STEPS}.pt" \
      --run-name "${ARM}_cap1500" \
      --splits-in data/benchmarks/eval_splits_cap1500.json \
      --query-chunk-size 128 \
      --out-dir "$OUT" \
      --no-save-predictions \
      --fail-on-error
  fi
done

if [ ! -f "results/eval_secondary_cap1500_baselines/per_split_metrics.csv" ] || [ ! -f "results/eval_secondary_cap1500_baselines/baselines_provenance.json" ]; then
  echo "[$(date -u +%FT%TZ)] [STEP 4/4] Evaluating ResidualCatBoost + TabICLv2 on cap=1500..."
  python3 -u scripts/04_run_baselines.py \
    --benchmark-dir data/benchmarks \
    --splits-in data/benchmarks/eval_splits_cap1500.json \
    --models ResidualCatBoost TabICLv2 \
    --tabicl-batch-size 2 \
    --n-jobs 4 \
    --resume \
    --out-dir results/eval_secondary_cap1500_baselines
fi

echo "[$(date -u +%FT%TZ)] COLAB_FINISH_DONE: Seed 44 (30k) + Seed 44 eval + cap=1500 ALL DONE!" | tee results/FINISH_A100_COMPLETE.txt

# 6. Pack compact verified output archive for single-shot download
echo "[$(date -u +%FT%TZ)] Packing /content/formulation_colab_outputs.tar.gz..."
tar -czf /content/formulation_colab_outputs.tar.gz \
  results/secondary_full_4m_seed44/step_30000.pt \
  results/secondary_full_4m_seed44/best.pt \
  results/secondary_full_4m_seed44/latest.pt \
  results/secondary_full_4m_seed44/train_log.jsonl \
  results/secondary_full_4m_seed44/train_provenance.json \
  results/eval_secondary_full_seed44 \
  results/eval_secondary_cap1500_full \
  results/eval_secondary_cap1500_generic \
  results/eval_secondary_cap1500_baselines \
  results/FINISH_A100_COMPLETE.txt
ls -lh /content/formulation_colab_outputs.tar.gz
echo "[$(date -u +%FT%TZ)] ALL DONE AND PACKED!"
