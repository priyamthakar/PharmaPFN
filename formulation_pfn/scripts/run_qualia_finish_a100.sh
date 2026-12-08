#!/usr/bin/env bash
set -euo pipefail

PY=/home/user/FormulationPFN/.venv/bin/python
ROOT=/home/user/FormulationPFN
JFS_BACKUP="${JFS_BACKUP:-/jfs/workspaces/YOUR_WORKSPACE_ID/FormulationPFN_backup}"
STEPS=30000
MICRO=32
SAVE_STEPS="7500,15000,22500,30000"
WORKERS=6

cd "$ROOT"
mkdir -p results "$JFS_BACKUP/results"

# Persistent JuiceFS sync watcher (mirrors every 120s, Wi-Fi independent)
pkill -f "[f]ormulation_jfs_sync.sh" 2>/dev/null || true
cat > /tmp/formulation_jfs_sync.sh << 'EOF'
#!/usr/bin/env bash
SRC=/home/user/FormulationPFN/results
DST="${JFS_BACKUP:-/jfs/workspaces/YOUR_WORKSPACE_ID/FormulationPFN_backup}/results"
mkdir -p "$DST"
while true; do
  if [ -d "$SRC" ]; then
    tar -cf - --exclude='*.tmp' -C "$SRC" . 2>/dev/null | tar -xf - -C "$DST" 2>/dev/null || true
  fi
  sleep 120
done
EOF
chmod +x /tmp/formulation_jfs_sync.sh
nohup /tmp/formulation_jfs_sync.sh </dev/null >/tmp/formulation_jfs_sync.log 2>&1 &
echo "[$(date -u +%FT%TZ)] Persistent /jfs sync watcher PID=$!"

sync_jfs_now() {
  tar -cf - --exclude='*.tmp' -C "$ROOT/results" . | tar -xf - -C "$JFS_BACKUP/results"
  echo "[$(date -u +%FT%TZ)] Synced results -> $JFS_BACKUP"
}

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1

# 0. Regenerate fixed synthetic validation shards (exact deterministic seed 99999)
if [ ! -f "data/val_shards_full/manifest.json" ]; then
  echo "[$(date -u +%FT%TZ)] Generating fixed synthetic val_shards_full (1024 episodes, seed 99999)..."
  "$PY" -u scripts/01_generate_prior_shards.py \
    --config configs/dev_4m.json --ablation full \
    --out-dir data/val_shards_full --num-episodes 1024 --shard-size 512 --seed 99999
fi

SPLITS_PRIMARY="data/benchmarks/eval_splits.json"
SPLITS_CAP1500="data/benchmarks/eval_splits_cap1500.json"

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STEP 1: Finish Seed 43 (25k -> 30k) & Train Seed 44 (0 -> 30k) [micro=$MICRO, grad_accum=2 -> eff=32]"
echo "=================================================================="
for SEED in 43 44; do
  OUT_DIR="results/secondary_full_4m_seed${SEED}"
  DONE="no"
  if [ -f "$OUT_DIR/step_${STEPS}.pt" ] && [ -f "$OUT_DIR/train_provenance.json" ]; then
    DONE=$("$PY" -c "import json; d=json.load(open('$OUT_DIR/train_provenance.json')); print('yes' if d.get('total_steps')==$STEPS else 'no')" 2>/dev/null || echo "no")
  fi
  if [ "$DONE" != "yes" ]; then
    RESUME_FLAG=""
    [ -f "$OUT_DIR/latest.pt" ] && RESUME_FLAG="--resume"
    echo "[$(date -u +%FT%TZ)] [TRAIN] full 4.11M seed=${SEED} (${RESUME_FLAG:-fresh}) -> $OUT_DIR"
    "$PY" -u scripts/02_pretrain_formulation_pfn.py \
      --config configs/dev_4m.json \
      --ablation full \
      --online \
      --val-shard-dir data/val_shards_full \
      --out-dir "$OUT_DIR" \
      --bf16 \
      --compile \
      --num-workers "$WORKERS" \
      --seed "$SEED" \
      --max-steps "$STEPS" \
      --micro-batch-size "$MICRO" \
      --save-steps "$SAVE_STEPS" \
      $RESUME_FLAG
    sync_jfs_now
  else
    echo "[$(date -u +%FT%TZ)] [SKIP] Seed ${SEED} already completed $STEPS steps"
  fi

  EVAL_DIR="results/eval_secondary_full_seed${SEED}"
  if [ ! -f "$EVAL_DIR/per_split_metrics.csv" ] || [ ! -f "$EVAL_DIR/logits.npz" ]; then
    echo "[$(date -u +%FT%TZ)] [EVAL] full seed=${SEED} step_30000.pt (with --save-logits) -> $EVAL_DIR"
    "$PY" -u scripts/03_eval_cross_lab_kshot.py \
      --benchmark-dir data/benchmarks \
      --checkpoint "${OUT_DIR}/step_${STEPS}.pt" \
      --run-name "full_seed${SEED}" \
      --splits-in "$SPLITS_PRIMARY" \
      --out-dir "$EVAL_DIR" \
      --save-predictions \
      --save-logits \
      --fail-on-error
    sync_jfs_now
  fi
done

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STEP 2: Long-Context Sensitivity (cap=1500: full, generic, ResidualCatBoost, TabICLv2)"
echo "=================================================================="
for ARM in full generic; do
  OUT="results/eval_secondary_cap1500_${ARM}"
  if [ ! -f "$OUT/per_split_metrics.csv" ] || [ ! -f "$OUT/eval_provenance.json" ]; then
    echo "[$(date -u +%FT%TZ)] [CAP1500] Evaluating $ARM on cap=1500 -> $OUT"
    "$PY" -u scripts/03_eval_cross_lab_kshot.py \
      --benchmark-dir data/benchmarks \
      --checkpoint "results/ablation_${ARM}_4m/step_${STEPS}.pt" \
      --run-name "${ARM}_cap1500" \
      --splits-in "$SPLITS_CAP1500" \
      --query-chunk-size 128 \
      --out-dir "$OUT" \
      --no-save-predictions \
      --fail-on-error
    sync_jfs_now
  fi
done

if [ ! -f "results/eval_secondary_cap1500_baselines/per_split_metrics.csv" ]; then
  echo "[$(date -u +%FT%TZ)] [CAP1500] Evaluating ResidualCatBoost + TabICLv2 on cap=1500"
  "$PY" -u scripts/04_run_baselines.py \
    --benchmark-dir data/benchmarks \
    --splits-in "$SPLITS_CAP1500" \
    --models ResidualCatBoost TabICLv2 \
    --tabicl-batch-size 2 \
    --n-jobs 4 \
    --resume \
    --out-dir results/eval_secondary_cap1500_baselines
  sync_jfs_now
fi

echo "[$(date -u +%FT%TZ)] FINISH_A100_COMPLETE: Seed 43 (30k), Seed 44 (30k), and cap=1500 DONE!" | tee results/FINISH_A100_COMPLETE.txt
sync_jfs_now
