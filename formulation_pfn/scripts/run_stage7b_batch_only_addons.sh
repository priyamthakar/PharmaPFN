#!/usr/bin/env bash
set -euo pipefail

PY=/home/user/FormulationPFN/.venv/bin/python
ROOT=/home/user/FormulationPFN
JFS_BACKUP=/jfs/workspaces/workspace-4f5483a9-5c5a-48b2-98fb-f3fbb79bd561/FormulationPFN_backup
STEPS=30000
CKPT="results/ablation_batch_only_4m/step_${STEPS}.pt"
SPLITS_PRIMARY="data/benchmarks/eval_splits.json"
AL_SPLITS="data/benchmarks/al_splits.json"

cd "$ROOT"
export PYTHONUNBUFFERED=1

sync_jfs_now() {
  tar -cf - --exclude='*.tmp' -C "$ROOT/results" . | tar -xf - -C "$JFS_BACKUP/results"
  echo "[$(date -u +%FT%TZ)] Synced Stage 7B results -> $JFS_BACKUP"
}

verify_eval_dir() {
  local dir="$1"
  local expected_run="$2"
  local expect_mask_code="$3"
  local expect_mask_flag="$4"
  "$PY" - "$dir" "$expected_run" "$expect_mask_code" "$expect_mask_flag" "$SPLITS_PRIMARY" "$CKPT" << 'PYEOF'
import hashlib, json, sys
from pathlib import Path

d, exp_run, exp_code, exp_flag, splits_p, ckpt_p = sys.argv[1:]
prov_p = Path(d) / "eval_provenance.json"
csv_p = Path(d) / "per_split_metrics.csv"
if not (prov_p.is_file() and csv_p.is_file()):
    sys.exit(1)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

prov = json.loads(prov_p.read_text(encoding="utf-8"))
ok = (
    prov.get("run_name") == exp_run
    and prov.get("split_manifest_sha256") == sha256(splits_p)
    and prov.get("checkpoint_sha256") == sha256(ckpt_p)
    and bool(prov.get("mask_study_code")) == (exp_code == "true")
    and bool(prov.get("mask_target_flag")) == (exp_flag == "true")
    and prov.get("expected_folds") == 1965
    and prov.get("actual_folds") == 1965
    and prov.get("ok") == 1965
    and prov.get("error") == 0
    and prov.get("skipped") == 0
)
sys.exit(0 if ok else 1)
PYEOF
}

verify_al_dir() {
  local dir="$1"
  "$PY" - "$dir" "$AL_SPLITS" "$CKPT" << 'PYEOF'
import hashlib, json, sys
from pathlib import Path
import pandas as pd

d, splits_p, ckpt_p = sys.argv[1:]
prov_p = Path(d) / "al_provenance.json"
step_p = Path(d) / "active_learning_per_step.csv"
auc_p = Path(d) / "active_learning_auc_summary.csv"
if not (prov_p.is_file() and step_p.is_file() and auc_p.is_file()):
    sys.exit(1)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

prov = json.loads(prov_p.read_text(encoding="utf-8"))
steps = pd.read_csv(step_p)
aucs = pd.read_csv(auc_p)
ok = (
    prov.get("learner") == "pfn"
    and prov.get("run_name") == "batch_only"
    and prov.get("split_manifest_sha256") == sha256(splits_p)
    and prov.get("checkpoint_sha256") == sha256(ckpt_p)
    and prov.get("n_episodes") == 285
    and prov.get("n_steps") == 5700
    and len(steps) == 5700
    and len(aucs) == 9
    and not steps.duplicated(["task_name", "target_study", "seed", "acquisition", "k"]).any()
)
sys.exit(0 if ok else 1)
PYEOF
}

echo "=================================================================="
echo "[$(date -u +%FT%TZ)] STAGE 7B: Astra Add-ons — batch_only AL + batch_only Metadata Masks (~12.5 min)"
echo "=================================================================="

if ! verify_al_dir "results/active_learning_batch_only"; then
  "$PY" -u scripts/05_active_learning_sim.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "$CKPT" \
    --learner pfn \
    --run-name batch_only \
    --splits-in "$AL_SPLITS" \
    --out-dir results/active_learning_batch_only
  sync_jfs_now
else
  echo "[$(date -u +%FT%TZ)] [SKIP] Verified results/active_learning_batch_only"
fi

if ! verify_eval_dir "results/eval_secondary_mask_study_code_batch_only" "batch_only_mask_study_code" "true" "false"; then
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "$CKPT" \
    --run-name batch_only_mask_study_code \
    --splits-in "$SPLITS_PRIMARY" \
    --out-dir results/eval_secondary_mask_study_code_batch_only \
    --mask-study-code \
    --save-predictions \
    --fail-on-error
  sync_jfs_now
else
  echo "[$(date -u +%FT%TZ)] [SKIP] Verified results/eval_secondary_mask_study_code_batch_only"
fi

if ! verify_eval_dir "results/eval_secondary_mask_target_flag_batch_only" "batch_only_mask_target_flag" "false" "true"; then
  "$PY" -u scripts/03_eval_cross_lab_kshot.py \
    --benchmark-dir data/benchmarks \
    --checkpoint "$CKPT" \
    --run-name batch_only_mask_target_flag \
    --splits-in "$SPLITS_PRIMARY" \
    --out-dir results/eval_secondary_mask_target_flag_batch_only \
    --mask-target-flag \
    --save-predictions \
    --fail-on-error
  sync_jfs_now
else
  echo "[$(date -u +%FT%TZ)] [SKIP] Verified results/eval_secondary_mask_target_flag_batch_only"
fi

# Final strict gate before declaring STAGE7B_COMPLETE
verify_al_dir "results/active_learning_batch_only"
verify_eval_dir "results/eval_secondary_mask_study_code_batch_only" "batch_only_mask_study_code" "true" "false"
verify_eval_dir "results/eval_secondary_mask_target_flag_batch_only" "batch_only_mask_target_flag" "false" "true"

echo "[$(date -u +%FT%TZ)] STAGE 7B VERIFIED & COMPLETE!" | tee results/STAGE7B_COMPLETE.txt
sync_jfs_now
