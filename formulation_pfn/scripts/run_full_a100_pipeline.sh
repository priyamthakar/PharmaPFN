#!/usr/bin/env bash
set -euo pipefail

PY=/home/user/FormulationPFN/.venv/bin/python
ROOT=/home/user/FormulationPFN
JFS_BACKUP=/jfs/workspaces/workspace-4f5483a9-5c5a-48b2-98fb-f3fbb79bd561/FormulationPFN_backup
STEPS=30000
MICRO=32
SAVE_STEPS="7500,15000,22500,30000"
WORKERS=6

cd "$ROOT"
mkdir -p results "$JFS_BACKUP/results" "$JFS_BACKUP/data/benchmarks"

# Ensure persistent JuiceFS sync watcher is alive (mirrors every 120s, excludes *.tmp)
pkill -f "formulation_jfs_sync.sh" 2>/dev/null || true
cat > /tmp/formulation_jfs_sync.sh << 'EOF'
#!/usr/bin/env bash
SRC=/home/user/FormulationPFN/results
DST=/jfs/workspaces/workspace-4f5483a9-5c5a-48b2-98fb-f3fbb79bd561/FormulationPFN_backup/results
BM_SRC=/home/user/FormulationPFN/data/benchmarks
BM_DST=/jfs/workspaces/workspace-4f5483a9-5c5a-48b2-98fb-f3fbb79bd561/FormulationPFN_backup/data/benchmarks
mkdir -p "$DST" "$BM_DST"
while true; do
  if [ -d "$SRC" ]; then
    tar -cf - --exclude='*.tmp' -C "$SRC" . 2>/dev/null | tar -xf - -C "$DST" 2>/dev/null || true
  fi
  cp -ru "$BM_SRC"/eval_splits*.json "$BM_DST"/ 2>/dev/null || true
  sleep 120
done
EOF
chmod +x /tmp/formulation_jfs_sync.sh
nohup /tmp/formulation_jfs_sync.sh </dev/null >/tmp/formulation_jfs_sync.log 2>&1 &
echo "[$(date -u +%FT%TZ)] Persistent /jfs sync watcher PID=$!"

sync_jfs_now() {
  tar -cf - --exclude='*.tmp' -C "$ROOT/results" . 2>/dev/null | tar -xf - -C "$JFS_BACKUP/results" 2>/dev/null || true
  cp -ru "$ROOT"/data/benchmarks/eval_splits*.json "$JFS_BACKUP/data/benchmarks/" 2>/dev/null || true
  echo "[$(date -u +%FT%TZ)] Synced results -> $JFS_BACKUP"
}

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] PHASE 2B: Matched 4-Arm 4.11M Grid (S=$STEPS, micro=$MICRO, --bf16 --compile)"
echo "=================================================================="

for ARM in full generic batch_only mixture_only; do
  OUT_DIR="results/ablation_${ARM}_4m"
  if [ -f "$OUT_DIR/step_${STEPS}.pt" ] && [ -f "$OUT_DIR/train_provenance.json" ]; then
    DONE=$("$PY" -c "import json; d=json.load(open('$OUT_DIR/train_provenance.json')); print('yes' if d.get('total_steps')==$STEPS else 'no')" 2>/dev/null || echo "no")
    if [ "$DONE" = "yes" ]; then
      echo "[$(date -u +%FT%TZ)] [SKIP] Arm $ARM already completed $STEPS steps."
      continue
    fi
  fi

  RESUME_FLAG=""
  if [ -f "$OUT_DIR/latest.pt" ]; then
    RESUME_FLAG="--resume"
    echo "[$(date -u +%FT%TZ)] [RESUME] Arm $ARM from $OUT_DIR/latest.pt"
  else
    echo "[$(date -u +%FT%TZ)] [START] Arm $ARM -> $OUT_DIR"
  fi

  "$PY" -u scripts/02_pretrain_formulation_pfn.py \
    --config configs/dev_4m.json \
    --ablation "$ARM" \
    --online \
    --val-shard-dir data/val_shards_full \
    --out-dir "$OUT_DIR" \
    --bf16 \
    --compile \
    --num-workers "$WORKERS" \
    --seed 42 \
    --max-steps "$STEPS" \
    --micro-batch-size "$MICRO" \
    --save-steps "$SAVE_STEPS" \
    $RESUME_FLAG

  echo "[$(date -u +%FT%TZ)] [DONE] Arm $ARM finished $STEPS steps."
  sync_jfs_now
done

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] PHASE 3: Cross-Lab K-Shot Eval (All 9 Tasks) + RQ5 + mAb Antibody-Disjoint"
echo "=================================================================="

SPLITS="data/benchmarks/eval_splits.json"
SPLIT_FLAG="--splits-out"
if [ -f "$SPLITS" ]; then
  SPLIT_FLAG="--splits-in"
fi

for ARM in full generic mixture_only batch_only; do
  EVAL_DIR="results/eval_ablation_${ARM}"
  if [ -f "$EVAL_DIR/per_split_metrics.csv" ] && [ -f "$EVAL_DIR/summary_by_task_k.csv" ]; then
    echo "[$(date -u +%FT%TZ)] [SKIP] Eval already complete for arm $ARM"
    SPLIT_FLAG="--splits-in"
    continue
  fi
  echo "[$(date -u +%FT%TZ)] [EVAL] Arm $ARM (step_$STEPS.pt) -> $EVAL_DIR"
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_${ARM}_4m/step_${STEPS}.pt" \
    --run-name "$ARM" \
    "$SPLIT_FLAG" "$SPLITS" \
    --out-dir "$EVAL_DIR" \
    --ks 0 1 3 5 10 \
    --seeds 42 43 44 \
    --max-source-rows 256
  SPLIT_FLAG="--splits-in"
  sync_jfs_now
done

if [ ! -f "results/eval_antibody_disjoint/per_split_metrics.csv" ]; then
  echo "[$(date -u +%FT%TZ)] [EVAL] Secondary mAb unseen-antibody + unseen-study holdout"
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_full_4m/step_${STEPS}.pt" \
    --run-name full \
    --antibody-disjoint \
    --task-filter mabvisc_log10_cp_by_source \
    --splits-out data/benchmarks/eval_splits_antibody_disjoint.json \
    --out-dir results/eval_antibody_disjoint \
    --ks 0 1 3 5 10 \
    --seeds 42 43 44 \
    --max-source-rows 256
  sync_jfs_now
fi

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] PHASE 4: Paired Baselines + Fixed-Test Active Learning"
echo "=================================================================="

if [ ! -f "results/eval_baselines/per_split_metrics.csv" ]; then
  echo "[$(date -u +%FT%TZ)] [BASELINES] Running paired baselines on frozen $SPLITS"
  "$PY" -u scripts/04_run_baselines.py \
    --benchmark-dir data/benchmarks \
    --splits-in "$SPLITS" \
    --out-dir results/eval_baselines \
    --models DummyMedian Ridge ResidualRidge ExtraTrees MLP XGBoost LightGBM CatBoost TabICLv2
  sync_jfs_now
fi

if [ ! -f "results/active_learning/active_learning_auc_summary.csv" ]; then
  echo "[$(date -u +%FT%TZ)] [ACTIVE LEARNING] Running fixed-test AL simulation"
  "$PY" -u scripts/05_active_learning_sim.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_full_4m/step_${STEPS}.pt" \
    --out-dir results/active_learning \
    --min-study-rows 20 \
    --k-max 10 \
    --seeds 42 43 44 \
    --max-source-rows 256
  sync_jfs_now
fi

echo "[$(date -u +%FT%TZ)] ALL PHASES 2B, 3, AND 4 COMPLETED SUCCESSFULLY!" | tee results/PIPELINE_COMPLETE.txt
sync_jfs_now
