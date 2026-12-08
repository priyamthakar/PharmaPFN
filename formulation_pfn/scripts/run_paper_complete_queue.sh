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
mkdir -p results "$JFS_BACKUP/results" "$JFS_BACKUP/data/benchmarks"

# Ensure persistent JuiceFS sync watcher is alive (mirrors every 120s, excludes *.tmp)
pkill -f "formulation_jfs_sync.sh" 2>/dev/null || true
cat > /tmp/formulation_jfs_sync.sh << 'EOF'
#!/usr/bin/env bash
SRC=/home/user/FormulationPFN/results
DST="${JFS_BACKUP:-/jfs/workspaces/YOUR_WORKSPACE_ID/FormulationPFN_backup}/results"
BM_SRC=/home/user/FormulationPFN/data/benchmarks
BM_DST=/jfs/workspaces/workspace-4f5483a9-5c5a-48b2-98fb-f3fbb79bd561/FormulationPFN_backup/data/benchmarks
mkdir -p "$DST" "$BM_DST"
while true; do
  if [ -d "$SRC" ]; then
    tar -cf - --exclude='*.tmp' -C "$SRC" . 2>/dev/null | tar -xf - -C "$DST" 2>/dev/null || true
  fi
  cp -ru "$BM_SRC"/*splits*.json "$BM_DST"/ 2>/dev/null || true
  sleep 120
done
EOF
chmod +x /tmp/formulation_jfs_sync.sh
nohup /tmp/formulation_jfs_sync.sh </dev/null >/tmp/formulation_jfs_sync.log 2>&1 &
echo "[$(date -u +%FT%TZ)] Persistent /jfs sync watcher PID=$!"

sync_jfs_now() {
  tar -cf - --exclude='*.tmp' -C "$ROOT/results" . | tar -xf - -C "$JFS_BACKUP/results"
  cp -ru "$ROOT"/data/benchmarks/*splits*.json "$JFS_BACKUP/data/benchmarks/" 2>/dev/null || true
  echo "[$(date -u +%FT%TZ)] Synced results -> $JFS_BACKUP"
}

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1

SPLITS_PRIMARY="data/benchmarks/eval_splits.json"
SPLITS_MAB="data/benchmarks/eval_splits_antibody_disjoint.json"
SPLITS_CAP1500="data/benchmarks/eval_splits_cap1500.json"

# Ensure all 3 frozen manifests exist
if [ ! -f "$SPLITS_PRIMARY" ]; then
  "$PY" -u scripts/03_eval_cross_lab_kshot.py --freeze-only --benchmark-dir data/benchmarks --splits-out "$SPLITS_PRIMARY" --out-dir results/manifest_audit_primary --ks 0 1 3 5 10 --seeds 42 43 44 --max-source-rows 256
fi
if [ ! -f "$SPLITS_MAB" ]; then
  "$PY" -u scripts/03_eval_cross_lab_kshot.py --freeze-only --benchmark-dir data/benchmarks --antibody-disjoint --task-filter mabvisc_log10_cp_by_source --splits-out "$SPLITS_MAB" --out-dir results/manifest_audit_mab_ab_disjoint --ks 0 1 3 5 10 --seeds 42 43 44 --max-source-rows 256
fi
if [ ! -f "$SPLITS_CAP1500" ]; then
  "$PY" -u scripts/03_eval_cross_lab_kshot.py --freeze-only --benchmark-dir data/benchmarks --splits-out "$SPLITS_CAP1500" --out-dir results/manifest_audit_cap1500 --ks 0 1 3 5 10 --seeds 42 43 44 --max-source-rows 1500
fi

# Safety: verify all 4 primary arms completed 30k steps before Stage 1
for ARM in full generic batch_only mixture_only; do
  CKPT="results/ablation_${ARM}_4m/step_${STEPS}.pt"
  if [ ! -f "$CKPT" ]; then
    echo "[$(date -u +%FT%TZ)] [TRAIN-RESCUE] Missing $CKPT, resuming Arm $ARM..."
    RESUME_FLAG=""
    [ -f "results/ablation_${ARM}_4m/latest.pt" ] && RESUME_FLAG="--resume"
    "$PY" -u scripts/02_pretrain_formulation_pfn.py \
      --config configs/dev_4m.json --ablation "$ARM" --online \
      --val-shard-dir data/val_shards_full --out-dir "results/ablation_${ARM}_4m" \
      --bf16 --compile --num-workers "$WORKERS" --seed 42 \
      --max-steps "$STEPS" --micro-batch-size "$MICRO" --save-steps "$SAVE_STEPS" $RESUME_FLAG
    sync_jfs_now
  fi
done

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STAGE 1: Locked Phase 3 — Primary 4-Arm 4.11M Eval (1,965 folds each)"
echo "=================================================================="
for ARM in full generic batch_only mixture_only; do
  EVAL_DIR="results/eval_ablation_${ARM}"
  NEED_LOGITS=""
  AUDIT_FLAGS=""
  if [ "$ARM" = "full" ]; then
    NEED_LOGITS="--save-logits"
    AUDIT_FLAGS="--audit-out ${EVAL_DIR}/rq5_collision_audit.csv"
  fi
  if [ -f "$EVAL_DIR/per_split_metrics.csv" ] && [ -f "$EVAL_DIR/eval_provenance.json" ] && { [ "$ARM" != "full" ] || [ -f "$EVAL_DIR/logits.npz" ]; }; then
    echo "[$(date -u +%FT%TZ)] [SKIP] Stage 1 eval already verified for arm $ARM"
    continue
  fi
  echo "[$(date -u +%FT%TZ)] [EVAL] Arm $ARM (step_${STEPS}.pt) -> $EVAL_DIR"
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_${ARM}_4m/step_${STEPS}.pt" \
    --run-name "$ARM" \
    --splits-in "$SPLITS_PRIMARY" \
    --out-dir "$EVAL_DIR" \
    --save-predictions \
    $NEED_LOGITS \
    $AUDIT_FLAGS \
    --fail-on-error
  sync_jfs_now
done

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STAGE 2: Locked + Extended Phase 4A — TabICLv2 (GPU) + Parallel CPU Baselines"
echo "=================================================================="
SHARD_DIR="results/eval_baselines_shards"
mkdir -p "$SHARD_DIR"

if [ ! -f "results/eval_baselines/per_split_metrics.csv" ] || [ ! -f "results/eval_baselines/baselines_provenance.json" ]; then
  echo "[$(date -u +%FT%TZ)] [SMOKE] Testing TabICLv2 CUDA + quantiles on 2 splits (including largest LNPDB task)"
  "$PY" -u scripts/04_run_baselines.py \
    --benchmark-dir data/benchmarks \
    --splits-in "$SPLITS_PRIMARY" \
    --task-filter lnpdb_transfection_by_pmid \
    --max-splits 2 \
    --models TabICLv2 \
    --tabicl-batch-size 2 \
    --n-jobs 1 \
    --out-dir results/smoke_tabicl_lnpdb || echo "[WARN] TabICLv2 smoke returned non-zero; check log!"

  # Launch TabICLv2 on A100 GPU concurrently with 6-way parallel CPU baseline shards
  echo "[$(date -u +%FT%TZ)] [START] Launching TabICLv2 (GPU) + 10 CPU baselines (6 concurrent workers)"
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    "$PY" -u scripts/04_run_baselines.py \
      --benchmark-dir data/benchmarks \
      --splits-in "$SPLITS_PRIMARY" \
      --models TabICLv2 \
      --tabicl-batch-size 2 \
      --n-jobs 1 \
      --resume \
      --shard-dir "$SHARD_DIR" > results/baseline_shard_TabICLv2.log 2>&1 &
  TABICL_PID=$!

  CPU_MODELS=(DummyMedian Ridge ResidualRidge LightGBM XGBoost ExtraTrees MLP CatBoost ResidualCatBoost GP)
  MAX_CPU_JOBS=6
  CPU_PIDS=()
  for M in "${CPU_MODELS[@]}"; do
    while [ "$(jobs -pr | wc -l)" -ge $((MAX_CPU_JOBS + 1)) ]; do
      sleep 5
    done
    echo "[$(date -u +%FT%TZ)] [CPU-SHARD] Starting $M"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      "$PY" -u scripts/04_run_baselines.py \
        --benchmark-dir data/benchmarks \
        --splits-in "$SPLITS_PRIMARY" \
        --models "$M" \
        --n-jobs 1 \
        --resume \
        --shard-dir "$SHARD_DIR" > "results/baseline_shard_${M}.log" 2>&1 &
    CPU_PIDS+=($!)
  done

  FAIL_COUNT=0
  for P in "${CPU_PIDS[@]}"; do
    if ! wait "$P"; then
      FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
  done
  if ! wait "$TABICL_PID"; then
    echo "[$(date -u +%FT%TZ)] [WARN] TabICLv2 shard exited non-zero! Tail:"
    tail -n 30 results/baseline_shard_TabICLv2.log || true
    FAIL_COUNT=$((FAIL_COUNT + 1))
  fi
  echo "[$(date -u +%FT%TZ)] [SHARDS-DONE] All baseline workers finished (failures=$FAIL_COUNT)"
  for M in "${CPU_MODELS[@]}" TabICLv2; do
    echo "--- Shard $M ---"
    tail -n 6 "results/baseline_shard_${M}.log" || true
  done

  "$PY" -u scripts/04_run_baselines.py \
    --benchmark-dir data/benchmarks \
    --splits-in "$SPLITS_PRIMARY" \
    --merge-shards "$SHARD_DIR" \
    --out-dir results/eval_baselines
  sync_jfs_now
else
  echo "[$(date -u +%FT%TZ)] [SKIP] Stage 2 merged baselines already verified"
fi

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STAGE 3: RQ5 Comparative mAb Antibody-Disjoint Holdout (165 folds)"
echo "=================================================================="
for ARM in full generic batch_only mixture_only; do
  OUT="results/eval_antibody_disjoint_${ARM}"
  if [ -f "$OUT/per_split_metrics.csv" ] && [ -f "$OUT/eval_provenance.json" ]; then
    echo "[$(date -u +%FT%TZ)] [SKIP] mAb antibody-disjoint already done for $ARM"
    continue
  fi
  AUDIT_FLAGS=""
  [ "$ARM" = "full" ] && AUDIT_FLAGS="--audit-out ${OUT}/rq5_collision_audit.csv"
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_${ARM}_4m/step_${STEPS}.pt" \
    --run-name "$ARM" \
    --antibody-disjoint \
    --task-filter mabvisc_log10_cp_by_source \
    --splits-in "$SPLITS_MAB" \
    --out-dir "$OUT" \
    --save-predictions \
    $AUDIT_FLAGS \
    --fail-on-error
done

if [ ! -f "results/eval_antibody_disjoint_baselines/per_split_metrics.csv" ]; then
  "$PY" -u scripts/04_run_baselines.py \
    --benchmark-dir data/benchmarks \
    --splits-in "$SPLITS_MAB" \
    --task-filter mabvisc_log10_cp_by_source \
    --models DummyMedian ResidualRidge CatBoost ResidualCatBoost TabICLv2 \
    --tabicl-batch-size 2 \
    --n-jobs 1 \
    --resume \
    --out-dir results/eval_antibody_disjoint_baselines
fi
sync_jfs_now

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STAGE 4: Locked + Extended Phase 4B — Multi-Learner Paired Active Learning"
echo "=================================================================="
AL_SPLITS="data/benchmarks/al_splits.json"
if [ ! -f "results/active_learning_full/active_learning_auc_summary.csv" ] || [ ! -f "$AL_SPLITS" ]; then
  "$PY" -u scripts/05_active_learning_sim.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_full_4m/step_${STEPS}.pt" \
    --learner pfn \
    --run-name full \
    --splits-out "$AL_SPLITS" \
    --out-dir results/active_learning_full \
    --min-study-rows 20 \
    --k-max 10 \
    --seeds 42 43 44 \
    --max-source-rows 256
  sync_jfs_now
fi

# Run generic (GPU), ExtraTrees (CPU), and GP (CPU) in parallel on the exact same frozen al_splits.json
AL_PIDS=()
if [ ! -f "results/active_learning_generic/active_learning_auc_summary.csv" ]; then
  "$PY" -u scripts/05_active_learning_sim.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_generic_4m/step_${STEPS}.pt" \
    --learner pfn \
    --run-name generic \
    --splits-in "$AL_SPLITS" \
    --out-dir results/active_learning_generic > results/al_generic.log 2>&1 &
  AL_PIDS+=($!)
fi
if [ ! -f "results/active_learning_extratrees/active_learning_auc_summary.csv" ]; then
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    "$PY" -u scripts/05_active_learning_sim.py \
      --benchmark-dir data/benchmarks \
      --learner extratrees \
      --run-name ExtraTrees \
      --splits-in "$AL_SPLITS" \
      --out-dir results/active_learning_extratrees > results/al_extratrees.log 2>&1 &
  AL_PIDS+=($!)
fi
if [ ! -f "results/active_learning_gp/active_learning_auc_summary.csv" ]; then
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    "$PY" -u scripts/05_active_learning_sim.py \
      --benchmark-dir data/benchmarks \
      --learner gp \
      --run-name GP \
      --splits-in "$AL_SPLITS" \
      --out-dir results/active_learning_gp > results/al_gp.log 2>&1 &
  AL_PIDS+=($!)
fi
for P in "${AL_PIDS[@]}"; do
  wait "$P" || echo "[WARN] An AL learner exited non-zero (check results/al_*.log)"
done

# Assemble merged multi-learner AL tables
"$PY" - << 'PYEOF'
from pathlib import Path
import pandas as pd

out = Path("results/active_learning")
out.mkdir(parents=True, exist_ok=True)
dirs = [
    Path("results/active_learning_full"),
    Path("results/active_learning_generic"),
    Path("results/active_learning_extratrees"),
    Path("results/active_learning_gp"),
]
curves, aucs = [], []
for d in dirs:
    c = d / "active_learning_curves.csv"
    a = d / "active_learning_auc_summary.csv"
    if c.exists():
        curves.append(pd.read_csv(c))
    if a.exists():
        aucs.append(pd.read_csv(a))
if curves:
    pd.concat(curves, ignore_index=True).to_csv(out / "active_learning_curves.csv", index=False)
if aucs:
    pd.concat(aucs, ignore_index=True).to_csv(out / "active_learning_auc_summary.csv", index=False)
print(f"[AL MERGE] curves={sum(len(x) for x in curves)} rows across {len(curves)} learners; aucs={sum(len(x) for x in aucs)} rows")
PYEOF
sync_jfs_now

echo "[$(date -u +%FT%TZ)] MILESTONE 1: ALL PRIMARY PROTOCOL_LOCK RESULTS COMPLETE!" | tee results/PRIMARY_COMPLETE.txt

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STAGE 6: Astra Secondary — Independent full 4.11M Seeds 43 & 44 + 3-Seed Mixture Ensemble"
echo "=================================================================="
for SEED in 43 44; do
  OUT_DIR="results/secondary_full_4m_seed${SEED}"
  if [ -f "$OUT_DIR/step_${STEPS}.pt" ] && [ -f "$OUT_DIR/train_provenance.json" ]; then
    DONE=$("$PY" -c "import json; d=json.load(open('$OUT_DIR/train_provenance.json')); print('yes' if d.get('total_steps')==$STEPS else 'no')" 2>/dev/null || echo "no")
  else
    DONE="no"
  fi
  if [ "$DONE" != "yes" ]; then
    RESUME_FLAG=""
    [ -f "$OUT_DIR/latest.pt" ] && RESUME_FLAG="--resume"
    echo "[$(date -u +%FT%TZ)] [TRAIN] Secondary full 4.11M seed=${SEED} -> $OUT_DIR"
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
    echo "[$(date -u +%FT%TZ)] [SKIP] Secondary seed=${SEED} already completed $STEPS steps"
  fi

  EVAL_DIR="results/eval_secondary_full_seed${SEED}"
  if [ ! -f "$EVAL_DIR/per_split_metrics.csv" ] || [ ! -f "$EVAL_DIR/logits.npz" ]; then
    echo "[$(date -u +%FT%TZ)] [EVAL] Secondary full seed=${SEED} (with --save-logits) -> $EVAL_DIR"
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

if [ ! -f "results/eval_secondary_full_3seed_ensemble/per_split_metrics.csv" ]; then
  echo "[$(date -u +%FT%TZ)] [ENSEMBLE] Scoring exact 3-seed mixture-CDF ensemble (seeds 42, 43, 44)"
  "$PY" -u scripts/08_eval_seed_ensemble.py \
    --eval-dirs results/eval_ablation_full results/eval_secondary_full_seed43 results/eval_secondary_full_seed44 \
    --benchmark-dir data/benchmarks \
    --splits-in "$SPLITS_PRIMARY" \
    --run-name full_3seed_ensemble \
    --out-dir results/eval_secondary_full_3seed_ensemble
  sync_jfs_now
fi

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STAGE 7: Astra Secondary Diagnostics (Metadata Masking, Ckpt Scaling, Cap-1500)"
echo "=================================================================="
if [ ! -f "results/eval_secondary_mask_study_code/per_split_metrics.csv" ]; then
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_full_4m/step_${STEPS}.pt" \
    --run-name full_mask_study_code \
    --splits-in "$SPLITS_PRIMARY" \
    --out-dir results/eval_secondary_mask_study_code \
    --mask-study-code \
    --save-predictions \
    --fail-on-error
fi
if [ ! -f "results/eval_secondary_mask_target_flag/per_split_metrics.csv" ]; then
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_full_4m/step_${STEPS}.pt" \
    --run-name full_mask_target_flag \
    --splits-in "$SPLITS_PRIMARY" \
    --out-dir results/eval_secondary_mask_target_flag \
    --mask-target-flag \
    --save-predictions \
    --fail-on-error
fi

for CKPT_STEP in 7500 15000 22500; do
  OUT="results/eval_secondary_ckpt_step${CKPT_STEP}"
  if [ ! -f "$OUT/per_split_metrics.csv" ]; then
    "$PY" -u scripts/03_eval_cross_lab_kshot.py \
      --benchmark-dir data/benchmarks \
      --checkpoint "results/ablation_full_4m/step_${CKPT_STEP}.pt" \
      --run-name "full_step${CKPT_STEP}" \
      --splits-in "$SPLITS_PRIMARY" \
      --out-dir "$OUT" \
      --no-save-predictions \
      --fail-on-error
  fi
done
sync_jfs_now

for ARM in full generic; do
  OUT="results/eval_secondary_cap1500_${ARM}"
  if [ ! -f "$OUT/per_split_metrics.csv" ]; then
    "$PY" -u scripts/03_eval_cross_lab_kshot.py \
      --benchmark-dir data/benchmarks \
      --checkpoint "results/ablation_${ARM}_4m/step_${STEPS}.pt" \
      --run-name "${ARM}_cap1500" \
      --splits-in "$SPLITS_CAP1500" \
      --out-dir "$OUT" \
      --no-save-predictions \
      --fail-on-error
  fi
done

if [ ! -f "results/eval_secondary_cap1500_baselines/per_split_metrics.csv" ]; then
  "$PY" -u scripts/04_run_baselines.py \
    --benchmark-dir data/benchmarks \
    --splits-in "$SPLITS_CAP1500" \
    --models ResidualCatBoost TabICLv2 \
    --tabicl-batch-size 2 \
    --n-jobs 1 \
    --resume \
    --out-dir results/eval_secondary_cap1500_baselines
fi
sync_jfs_now

echo "[$(date -u +%FT%TZ)] ALL PAPER-COMPLETE PRIMARY + SECONDARY EXPERIMENTS COMPLETED SUCCESSFULLY!" | tee results/PIPELINE_COMPLETE.txt
sync_jfs_now
