#!/usr/bin/env bash
set -euo pipefail

# Turnkey 1x A100 80GB Paper Suite Runner (Astra Pre-Flight Plan)
# Usage: bash scripts/run_a100_paper_suite.sh [HOURS_TOTAL=9.75] [PREFETCH_WORKERS=4]

HOURS_TOTAL="${1:-9.75}"
PREFETCH_WORKERS="${2:-4}"
SEED1="${SEED1:-20261202}"
SEED2="${SEED2:-20261203}"
CAP_STEPS="${CAP_STEPS:-25000}"
PY="${PY:-.venv/bin/python}"
if [ ! -x "${PY}" ]; then
  PY="python3"
fi

mkdir -p results/pilot results/release_pfn results/bagged_sensitivity results/salt_sensitivity checkpoints logs

echo "=== [0] Environment & GPU Provenance ==="
"${PY}" - <<'PY' | tee results/pilot/env_provenance.json
import json, platform, subprocess, torch, numpy, scipy, pandas
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
).decode().strip() if torch.cuda.is_available() else "none"
print(json.dumps({
    "hostname": platform.node(),
    "python": platform.python_version(),
    "torch": str(torch.__version__),
    "cuda": str(torch.version.cuda),
    "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    "gpu": gpu,
    "numpy": numpy.__version__,
    "scipy": scipy.__version__,
    "pandas": pandas.__version__,
}, indent=2))
PY

echo "=== [1] Timed A100 Pilot: Serial (workers=0) vs Prefetched (workers=${PREFETCH_WORKERS}) ==="
"${PY}" scripts/06_a100_pilot_and_budget.py \
  --config configs/dev_4m.json --arm full --device cuda --bf16 \
  --warmup-steps 5 --pilot-steps 20 --prefetch-workers 0 \
  --hours-total "${HOURS_TOTAL}" --reserve-eval-hours 1.75 --safety-factor 1.15 \
  --out-json results/pilot/dev_full_a100_serial.json

"${PY}" scripts/06_a100_pilot_and_budget.py \
  --config configs/dev_4m.json --arm full --device cuda --bf16 \
  --warmup-steps 5 --pilot-steps 30 --prefetch-workers "${PREFETCH_WORKERS}" \
  --hours-total "${HOURS_TOTAL}" --reserve-eval-hours 1.75 --safety-factor 1.15 \
  --out-json results/pilot/dev_full_a100_prefetch.json

echo "=== [2] Choose Faster Path & Lock Common Step Budget S ==="
read -r CHOSEN_WORKERS S_ONE_SEED S_TWO_SEED CONSERVATIVE_SEC <<< "$("${PY}" - "${HOURS_TOTAL}" "${CAP_STEPS}" "${PREFETCH_WORKERS}" <<'PY'
import json, math, sys
hours_total = float(sys.argv[1])
cap_steps = int(sys.argv[2])
pw = int(sys.argv[3])
ser = json.load(open("results/pilot/dev_full_a100_serial.json"))
pre = json.load(open("results/pilot/dev_full_a100_prefetch.json"))
if pre["conservative_sec_per_step"] < ser["conservative_sec_per_step"]:
    chosen, workers = pre, pw
else:
    chosen, workers = ser, 0
s1 = min(cap_steps, int(chosen["recommended_max_steps"]))
# Compute 8-run (2-seed) ceiling with 2.0h eval reserve
avail_2 = max(0.0, (hours_total - 2.0) * 3600.0)
# Subtract ~2x overhead conservatively
overhead_2 = 2.0 * float(chosen["estimated_overhead_sec"])
s2 = min(cap_steps, max(0, math.floor((avail_2 - overhead_2) / (8.0 * float(chosen["conservative_sec_per_step"])))))
print(workers, s1, s2, f"{chosen['conservative_sec_per_step']:.4f}")
PY
)"

echo "Selected prefetch_workers=${CHOSEN_WORKERS}, conservative_sec/step=${CONSERVATIVE_SEC}"
echo "1-seed ceiling S1=${S_ONE_SEED}, 2-seed ceiling S2=${S_TWO_SEED}"

# Astra decision rule: if 2 seeds both fit cleanly at >= 15000 steps (or capped 25000), run both seeds at S2;
# otherwise commit full budget to seed 1 at S1 (and if spare time remains after seed 1 + eval, run seed 2 at S1).
if [ "${S_TWO_SEED}" -ge 15000 ]; then
  S="${S_TWO_SEED}"
  RUN_SEED2=1
else
  S="${S_ONE_SEED}"
  RUN_SEED2=0
fi

echo "LOCKED common final step S=${S} (planned_seed2=${RUN_SEED2})"
printf '{"chosen_prefetch_workers": %s, "conservative_sec_per_step": %s, "s_one_seed": %s, "s_two_seed": %s, "locked_S": %s, "planned_seed2": %s}\n' \
  "${CHOSEN_WORKERS}" "${CONSERVATIVE_SEC}" "${S_ONE_SEED}" "${S_TWO_SEED}" "${S}" "${RUN_SEED2}" \
  > results/pilot/budget_decision.json

run_quartet() {
  local SEED="$1"
  for ARM in generic kinetics_only assay_shift_only full; do
    echo "=== Training dev_4m arm=${ARM} seed=${SEED} S=${S} ==="
    "${PY}" scripts/02_train_release_pfn.py \
      --config configs/dev_4m.json \
      --arm "${ARM}" \
      --max-steps "${S}" \
      --prefetch-workers "${CHOSEN_WORKERS}" \
      --val-shard "data/shards/val_dev4m/val_${ARM}.npz" \
      --out-dir "checkpoints/dev_4m_${ARM}_s${SEED}" \
      --bf16 \
      --device cuda \
      --seed "${SEED}" \
      2>&1 | tee "logs/train_dev4m_${ARM}_s${SEED}.log"

    echo "=== Evaluating dev_4m arm=${ARM} seed=${SEED} checkpoint_final.pt ==="
    "${PY}" scripts/03_eval_release_pfn.py \
      --checkpoint "checkpoints/dev_4m_${ARM}_s${SEED}/checkpoint_final.pt" \
      --tag "release_pfn_4m_${ARM}_s${SEED}_final" \
      --splits data/benchmarks/eval_splits.json \
      --out-dir results/release_pfn \
      --device cuda \
      2>&1 | tee "logs/eval_dev4m_${ARM}_s${SEED}.log"
  done
}

START_TS=$(date +%s)
run_quartet "${SEED1}"

# Optional exploratory bagged-context sensitivity on final full arm (Seed 1)
echo "=== Exploratory Bagged-Context Sensitivity (8 bags, full arm s${SEED1}) ==="
"${PY}" scripts/07_eval_pfn_bagged_sensitivity.py \
  --checkpoint "checkpoints/dev_4m_full_s${SEED1}/checkpoint_final.pt" \
  --tag "release_pfn_4m_full_s${SEED1}_bag8" \
  --max-bags 8 \
  --splits data/benchmarks/eval_splits.json \
  --out-dir results/bagged_sensitivity \
  --device cuda \
  2>&1 | tee "logs/eval_bag8_s${SEED1}.log"

# Optional curve-code salt sensitivity (2 alternate salts) on final full arm (Seed 1)
for SALT in 101 202; do
  echo "=== Curve-Code Salt Sensitivity (salt=${SALT}, full arm s${SEED1}) ==="
  "${PY}" scripts/03_eval_release_pfn.py \
    --checkpoint "checkpoints/dev_4m_full_s${SEED1}/checkpoint_final.pt" \
    --tag "release_pfn_4m_full_s${SEED1}_salt${SALT}" \
    --seed-salt "${SALT}" \
    --no-save-pointwise \
    --splits data/benchmarks/eval_splits.json \
    --out-dir results/salt_sensitivity \
    --device cuda \
    2>&1 | tee "logs/eval_salt${SALT}_s${SEED1}.log"
done

if [ "${RUN_SEED2}" -eq 1 ]; then
  run_quartet "${SEED2}"
else
  # Check remaining wall clock: if > 1.15x seed1 elapsed remains, run seed 2 at same S!
  NOW_TS=$(date +%s)
  ELAPSED=$((NOW_TS - START_TS))
  BUDGET_SEC=$("${PY}" -c "print(int((${HOURS_TOTAL} - 0.35) * 3600))")
  REMAIN=$((BUDGET_SEC - ELAPSED))
  echo "Seed 1 elapsed=${ELAPSED}s, remaining=${REMAIN}s"
  if [ "${REMAIN}" -gt $((ELAPSED * 115 / 100)) ]; then
    echo "=== Spare budget sufficient for Seed 2 (${SEED2}) at identical S=${S}! ==="
    run_quartet "${SEED2}"
  fi
fi

echo "=== Running Final Aggregation & Completeness Verification ==="
"${PY}" scripts/05_aggregate_and_stats.py \
  --splits data/benchmarks/eval_splits.json \
  --pred-dirs results/release_pfn results/baselines results/baselines_all_source \
  --out-dir results/final_stats \
  --require-complete

echo "=== ALL A100 PAPER RUNS COMPLETE ==="
