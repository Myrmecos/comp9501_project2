#!/usr/bin/env bash
# Ablation: hybrids A–D with physics maps zeroed into the pose pathway
# (param-matched encoders; inverse + depth/mask losses retained; no Forward recon).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
unset PYTHONPATH || true

mkdir -p log log/tb weights

echo "=== GPU before nophys_pose ablation ==="
nvidia-smi | tee log/gpu_before_nophys_pose.txt

if [[ ! -f data/tapor/full_split.json ]]; then
  echo "Building full_split.json ..."
  env -u PYTHONPATH "$PYTHON" scripts/make_full_split.py
fi

run_one() {
  local model="$1"
  local exp="$2"
  local logfile="log/${exp}.log"
  echo "Starting $exp ($model) -> $logfile"
  setsid nohup env -u PYTHONPATH CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PYTHON" -u main.py \
    --model "$model" \
    --exp-id "$exp" \
    --config config/full_nophys_pose.yml \
    --split-json data/tapor/full_split.json \
    --device cuda:0 \
    >"$logfile" 2>&1 &
  echo $! >"log/${exp}.pid"
  echo "  pid=$(cat "log/${exp}.pid")"
  sleep 8
}

run_one A hybridA_nophys_pose_full
run_one B hybridB_nophys_pose_full
run_one C hybridC_nophys_pose_full
run_one D hybridD_nophys_pose_full

echo "All 4 nophys_pose ablation jobs launched."
for exp in hybridA_nophys_pose_full hybridB_nophys_pose_full hybridC_nophys_pose_full hybridD_nophys_pose_full; do
  echo "  $exp pid=$(cat "log/${exp}.pid") log=log/${exp}.log"
done
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
