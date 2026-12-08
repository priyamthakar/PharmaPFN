#!/usr/bin/env bash
set -euo pipefail

PY=/home/user/FormulationPFN/.venv/bin/python
cd ~/FormulationPFN

JFS_BACKUP=/jfs/workspaces/workspace-4f5483a9-5c5a-48b2-98fb-f3fbb79bd561/FormulationPFN_backup
mkdir -p "$JFS_BACKUP/results" "$JFS_BACKUP/data/benchmarks"
cp -ru data/benchmarks/. "$JFS_BACKUP/data/benchmarks/" || true

pkill -f "formulation_jfs_sync.sh" 2>/dev/null || true
cat > /tmp/formulation_jfs_sync.sh << 'EOF'
#!/usr/bin/env bash
SRC=/home/user/FormulationPFN/results
DST=/jfs/workspaces/workspace-4f5483a9-5c5a-48b2-98fb-f3fbb79bd561/FormulationPFN_backup/results
mkdir -p "$DST"
while true; do
  [ -d "$SRC" ] && cp -ru "$SRC"/. "$DST"/ 2>/dev/null || true
  sleep 120
done
EOF
chmod +x /tmp/formulation_jfs_sync.sh
nohup /tmp/formulation_jfs_sync.sh </dev/null >/tmp/formulation_jfs_sync.log 2>&1 &
echo "Started persistent /jfs sync watcher PID=$!"

echo "=== 2. Running A100 bf16 online smoke test (40 steps, 3 spawn workers) ==="
rm -rf results/pretrain_smoke
"$PY" scripts/02_pretrain_formulation_pfn.py \
  --config configs/smoke.json --ablation full --online --bf16 --max-steps 40 \
  --val-shard-dir data/val_shards_full --micro-batch-size 16 --num-workers 3 \
  --out-dir results/pretrain_smoke

echo "=== 3. Running A100 timed pilot & budget calibrator (--compile) ==="
"$PY" scripts/07_a100_pilot_and_budget.py --device cuda --compile \
  --config configs/dev_4m.json --flagship-config configs/full_14m_10h.json \
  --total-budget-hours 10 --eval-reserve-minutes 90 \
  --out results/pilot_budget_report.json

cp -ru results/. "$JFS_BACKUP/results/" || true
echo "=== Pilot JSON summary ==="
cat results/pilot_budget_report.json
