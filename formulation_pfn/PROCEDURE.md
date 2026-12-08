# Operational Procedure — FormulationPFN

Plan for approximately 8–10 hours on one Qualia A100 80 GB, plus local preparation and post-analysis. Keep the source datasets in their existing read-only locations.

## Pre-Execution Protocol Amendments (v2, frozen prior to GPU run)

- The primary runs are the matched **4.11M** `generic`, `mixture_only`, `batch_only`, and `full` arms. Phase 2A runs `07_a100_pilot_and_budget.py` to choose their shared optimizer-step count `S` and microbatch size. Compare checkpoints at the same step. The **13.01M** full-prior flagship (`L=12, d=256, H=8, d_ff=1024`) is secondary, contingent on spare budget after evaluations.
- Pair `N_src`, `K`, source labs `M`, query count, lab assignments, study metadata, feature permutation, and missingness across arms. Freeze family weights at **28/22/22/28%** for simplex nanoparticle, mAb rheology, biphasic potency, and generic SCM. Use multi-band source labs (2–8, 9–32, 33–128), three missingness regimes (0–10%, 10–50%, 50–80%), and batch-shared context lengths `S ∈ {128, 192, 256, 320}`.
- Use the true half-normal `FullSupportBarDistribution` (`full_support_half_normal_v2`) with exact $O(J)$ CRPS.
- Primary evaluation uses `max_source_rows=256` with study-stratified source subsampling. A cap of 1,500 is optional long-context sensitivity. Active learning uses an immutable `floor(n/2)` test set and paired MAE-vs-`K` AUC. RQ5 compares raw and packed hashes across split boundaries and includes a secondary mAb unseen-antibody holdout.

## Phase 0 — Local verification and benchmark packing

Run in PowerShell from the checkout. The nine existing archives are the fixtures for the Unicode and manifest tests. Repack from the four read-only corpora only when the archives need regeneration.

```powershell
Set-Location E:\FormulationPFN
pytest tests/test_formulation_pfn.py -v

# Regenerate the benchmark archives if needed, then rerun pytest.
python scripts/00_audit_and_pack_benchmarks.py --out-dir data/benchmarks
```

Confirm all tests pass and the inventory covers all four corpora and nine tasks.

## Phase 1 — Qualia A100 80GB SSH Setup & Upload (~10 min)

1. Open your GPU cloud workspace (`<GPU_WORKSPACE_URL>`), attach an **A100 80GB**, and switch a notebook kernel to that GPU.
2. Run the SSH + `cloudflared` quick-tunnel cell in the **GPU notebook** (insert your `id_ed25519.pub` key):

```bash
%%bash
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "ERROR: Not on GPU!"; exit 1; }

mkdir -p ~/.ssh && chmod 700 ~/.ssh
KEY="<YOUR_SSH_ED25519_PUBLIC_KEY>"
grep -qxF "$KEY" ~/.ssh/authorized_keys 2>/dev/null || echo "$KEY" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys

if ! command -v sshd >/dev/null 2>&1 && [ ! -x /usr/sbin/sshd ]; then
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server >/dev/null
  else
    echo "ERROR: sshd missing and not root (check: id)"
    exit 1
  fi
fi
SSHD=$(command -v sshd || echo /usr/sbin/sshd)

[ -f /tmp/ssh_host_ed25519_key ] || ssh-keygen -t ed25519 -f /tmp/ssh_host_ed25519_key -N "" -q
[ -f /tmp/sshd.pid ] && kill "$(cat /tmp/sshd.pid)" 2>/dev/null || true
"$SSHD" -f /dev/null -p 2222 \
  -h /tmp/ssh_host_ed25519_key \
  -o PidFile=/tmp/sshd.pid \
  -o AuthorizedKeysFile="$HOME/.ssh/authorized_keys" \
  -o PasswordAuthentication=no \
  -o KbdInteractiveAuthentication=no \
  -o PermitRootLogin=yes \
  -o UsePAM=no \
  -o StrictModes=no \
  -o Subsystem="sftp internal-sftp" </dev/null >/dev/null 2>&1

if [ ! -x /tmp/cloudflared ]; then
  (curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /tmp/cloudflared \
    || wget -qO /tmp/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64)
  chmod +x /tmp/cloudflared
fi
pkill -f "/tmp/cloudflared tunnel" 2>/dev/null || true
nohup /tmp/cloudflared tunnel --no-autoupdate --url ssh://localhost:2222 </dev/null >/tmp/cf.log 2>&1 &

for i in $(seq 1 20); do
  HOST=$(grep -oE '[a-z0-9-]+\.trycloudflare\.com' /tmp/cf.log | head -n1 || true)
  if [ -n "$HOST" ]; then
    echo "READY: $(whoami)@$HOST"
    exit 0
  fi
  sleep 1
done
tail -n 20 /tmp/cf.log
```

3. Start the **Qualia idle-prevention heartbeat** in the next notebook cell so the 10h run stays alive:

```python
import time, subprocess
while True:
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"]).decode().strip(), flush=True)
    time.sleep(120)
```

4. Upload `E:\FormulationPFN` + compact packed benchmarks to `/project/FormulationPFN`:

```powershell
# Add/update Host qualia in $env:USERPROFILE\.ssh\config with the READY host/user, then:
ssh qualia "nvidia-smi && lscpu | grep 'Model name\|CPU(s):'"
ssh qualia "mkdir -p /project/FormulationPFN/data/benchmarks /project/FormulationPFN/results"
scp -r E:\FormulationPFN\configs E:\FormulationPFN\src E:\FormulationPFN\scripts E:\FormulationPFN\tests E:\FormulationPFN\pyproject.toml E:\FormulationPFN\README.md E:\FormulationPFN\requirements.txt qualia:/project/FormulationPFN/
scp -r E:\FormulationPFN\data\benchmarks\* qualia:/project/FormulationPFN/data/benchmarks/
ssh qualia "cd /project/FormulationPFN && pip install -q -r requirements.txt && pip install -q -e . --no-deps && pytest tests/test_formulation_pfn.py -v"
```

## Phase 2A — Fixed validation, A100 smoke test, and budget pilot

Keep the evaluation reserve in the 8–10 hour allocation. The pilot times prepared device batches and measures compile overhead when enabled. Check training logs for end-to-end throughput with online episode generation.

```bash
cd /project/FormulationPFN
set -e
mkdir -p results

python scripts/01_generate_prior_shards.py \
  --config configs/dev_4m.json --ablation full --num-episodes 1024 \
  --shard-size 512 --seed 99999 --out-dir data/val_shards_full

python scripts/02_pretrain_formulation_pfn.py \
  --config configs/smoke.json --ablation full --online --bf16 --max-steps 20 \
  --micro-batch-size 4 --num-workers 4 --out-dir results/pretrain_smoke

python scripts/07_a100_pilot_and_budget.py --device cuda --compile \
  --config configs/dev_4m.json --flagship-config configs/full_14m_10h.json \
  --total-budget-hours 10 --eval-reserve-minutes 90 \
  --out results/pilot_budget_report.json
```

Review the smoke result, each context bucket's fit and throughput, and the reserve in `results/pilot_budget_report.json`. Use the same compile setting in the primary training commands. If observed throughput requires a budget correction, freeze the revised shared step count before starting the primary arms.

## Phase 2B — Train the four matched primary arms

Run in the same Bash session. Use the shared seed, effective batch size, and fixed synthetic validation set for all four arms. The pilot reports the microbatch size and checkpoints at 25%, 50%, 75%, and 100% of `S`.

```bash
read -r STEPS MICRO SAVE_STEPS < <(python -c '
import json
with open("results/pilot_budget_report.json") as f:
    report = json.load(f)
budget = report["budget"]
rec = report["matched_training"]["recommendation"]
assert not report["quick"] and report["device"] == "cuda" and report["compile"]
assert rec and budget["matched_steps_per_arm"] > 0
print(budget["matched_steps_per_arm"], rec["micro_batch_size"],
      ",".join(map(str, budget["checkpoint_steps"])))
')
test "$STEPS" -gt 0

for ARM in generic mixture_only batch_only full; do
  python -u scripts/02_pretrain_formulation_pfn.py \
    --config configs/dev_4m.json --ablation "$ARM" --online \
    --val-shard-dir data/val_shards_full --out-dir "results/ablation_${ARM}_4m" \
    --bf16 --compile --num-workers 8 --seed 42 --max-steps "$STEPS" \
    --micro-batch-size "$MICRO" --save-steps "$SAVE_STEPS"
done
```

Check `train_provenance.json` for `total_steps == planned_steps == S` and matching episode counts. Resume interrupted arms with the same arguments and `--resume`.

## Phase 3 — Cross-lab K-shot evaluation and RQ5

The evaluator runs all 9 packed benchmark tasks across all 4 corpora (`LiposomeDB v0.2`, `mAbViscFormDB`, `LNP-Atlas-712`, `LNPDB`). Use `K ∈ {0, 1, 3, 5, 10}` and seeds 42, 43, and 44. The first command freezes the v2 manifest. All primary model and baseline evaluations consume it. The primary run name is the arm key so it can be paired during aggregation.

```bash
SPLITS=data/benchmarks/eval_splits.json
SPLIT_FLAG=--splits-out
for ARM in full generic mixture_only batch_only; do
  python scripts/03_eval_cross_lab_kshot.py --benchmark-dir data/benchmarks \
    --checkpoint "results/ablation_${ARM}_4m/step_${STEPS}.pt" --run-name "$ARM" \
    "$SPLIT_FLAG" "$SPLITS" --out-dir "results/eval_ablation_${ARM}" \
    --ks 0 1 3 5 10 --seeds 42 43 44 --max-source-rows 256
  SPLIT_FLAG=--splits-in
done

python scripts/03_eval_cross_lab_kshot.py --benchmark-dir data/benchmarks \
  --checkpoint "results/ablation_full_4m/step_${STEPS}.pt" --run-name full \
  --antibody-disjoint --task-filter mabvisc_log10_cp_by_source \
  --splits-out data/benchmarks/eval_splits_antibody_disjoint.json \
  --out-dir results/eval_antibody_disjoint --max-source-rows 256
```

Confirm zero row-ID overlap in the RQ5 audit. Retain the fold-level and row-level hash audit tables, along with the antibody exclusion counts. For an optional cap-1,500 analysis, generate a separate manifest and keep its results outside the primary aggregation input.

## Phase 4 — Paired baselines and fixed-test active learning

```bash
python scripts/04_run_baselines.py --benchmark-dir data/benchmarks \
  --splits-in "$SPLITS" --out-dir results/eval_baselines \
  --models DummyMedian Ridge ResidualRidge ExtraTrees MLP XGBoost LightGBM CatBoost TabICLv2

python scripts/05_active_learning_sim.py --benchmark-dir data/benchmarks \
  --checkpoint "results/ablation_full_4m/step_${STEPS}.pt" \
  --out-dir results/active_learning --min-study-rows 20 --k-max 10 \
  --seeds 42 43 44 --max-source-rows 256
```

Keep the fixed-test manifest, per-step scores, and paired AUC summary. For each study and seed, both policies start with the same labeled target row and score the same held-out rows at every K.

### Optional secondary flagship

After the required evaluations, compare actual remaining time with the pilot's flagship recommendation and estimated train time. If the full 13.01M run and its evaluation fit, train with `configs/full_14m_10h.json` and `--ablation full`, use the recommended flagship microbatch size, and evaluate the final checkpoint on the same primary manifest under a separate run name and results directory.

## Phase 5 — Retrieve, stop GPU compute, and aggregate locally

Copy the results and frozen manifests back to Windows, then stop the Qualia compute session. Run the aggregation command locally.

```powershell
Set-Location E:\FormulationPFN
scp -r qualia:/project/FormulationPFN/results .
scp 'qualia:/project/FormulationPFN/data/benchmarks/eval_splits*.json' data/benchmarks/
python scripts/06_aggregate_and_stats.py --results-dir results --primary-run full --out-dir paper
```

Use the study-clustered intervals, paired Wilcoxon results, and vector figures from the 4-corpus aggregation output for reporting. Retain the pilot budget report and training provenance alongside the tables.

