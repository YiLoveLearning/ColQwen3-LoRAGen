#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# Defaults: bidir-trained Stage1 + sdpa (same as typical V1 runs).
NUM_GPUS="${NUM_GPUS:-4}"
MODEL_PATH="${MODEL_PATH:-./models/base_models/qwen3-vl-4b-instruct}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-./models/base_models/qwen3-vl-4b-instruct}"
ADAPTER_PATH="${ADAPTER_PATH:-./outputs/stage1_base_retriever_bidir/adapter_latest}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
ENABLE_BIDIR="${ENABLE_BIDIR:-1}"
DEVICE="${DEVICE:-cuda}"
LOCAL_V2_ROOT="${LOCAL_V2_ROOT:-./data/vidore_v2}"
OUT_JSON="${OUT_JSON:-./outputs/v2_stage1_bidir_4gpu.json}"
PART_DIR="${PART_DIR:-./outputs/v2_eval_parts}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${PART_DIR}"

mapfile -t DATASETS < <(LOCAL_V2_ROOT="${LOCAL_V2_ROOT}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path
root = Path(os.environ["LOCAL_V2_ROOT"])
if not root.exists():
    raise SystemExit(1)
for p in sorted(root.iterdir()):
    if p.is_dir() and (p / "corpus").exists() and (p / "queries").exists() and (p / "qrels").exists():
        print(str(p))
PY
)

if [ "${#DATASETS[@]}" -eq 0 ]; then
  echo "[v2-4gpu] no BEIR-style datasets under ${LOCAL_V2_ROOT} (need corpus/queries/qrels)"
  exit 1
fi

echo "[v2-4gpu] found ${#DATASETS[@]} datasets"
echo "[v2-4gpu] splitting to ${NUM_GPUS} shard(s) (round-robin; with 4 datasets usually 1 per GPU)"

for ((i=0; i<NUM_GPUS; i++)); do
  : > "${PART_DIR}/datasets_gpu${i}.txt"
done

for ((i=0; i<${#DATASETS[@]}; i++)); do
  shard=$(( i % NUM_GPUS ))
  printf '%s\n' "${DATASETS[i]}" >> "${PART_DIR}/datasets_gpu${shard}.txt"
done

declare -a PIDS=()
declare -a SHARDS=()

for ((gpu=0; gpu<NUM_GPUS; gpu++)); do
  shard_file="${PART_DIR}/datasets_gpu${gpu}.txt"
  if [ ! -s "${shard_file}" ]; then
    echo "[v2-4gpu] skip gpu${gpu} (no datasets)"
    continue
  fi

  part_json="${PART_DIR}/v2_gpu${gpu}.json"
  log_file="${PART_DIR}/v2_gpu${gpu}.log"
  echo "[v2-4gpu] launch gpu${gpu} -> ${part_json}"

  CUDA_VISIBLE_DEVICES="${gpu}" PYTHONPATH=. "${PYTHON_BIN}" -m cli.eval_vidore_v2_colqwen3 \
    --device "${DEVICE}" \
    --num-workers 0 \
    --attn-impl "${ATTN_IMPL}" \
    --model-path "${MODEL_PATH}" \
    --base-model-path "${BASE_MODEL_PATH}" \
    --adapter-path "${ADAPTER_PATH}" \
    --enable-bidirectional-attention "${ENABLE_BIDIR}" \
    --dataset-sources-file "${shard_file}" \
    --split test \
    --output-json "${part_json}" \
    > "${log_file}" 2>&1 &

  PIDS+=("$!")
  SHARDS+=("${gpu}")
done

if [ "${#PIDS[@]}" -eq 0 ]; then
  echo "[v2-4gpu] no worker started"
  exit 1
fi

FAIL=0
for idx in "${!PIDS[@]}"; do
  pid="${PIDS[idx]}"
  gpu="${SHARDS[idx]}"
  if wait "${pid}"; then
    echo "[v2-4gpu] gpu${gpu} done"
  else
    echo "[v2-4gpu] gpu${gpu} failed, check ${PART_DIR}/v2_gpu${gpu}.log"
    FAIL=1
  fi
done

if [ "${FAIL}" -ne 0 ]; then
  echo "[v2-4gpu] at least one shard failed"
  exit 1
fi

PART_DIR="${PART_DIR}" OUT_JSON="${OUT_JSON}" MODEL_PATH="${MODEL_PATH}" ADAPTER_PATH="${ADAPTER_PATH}" "${PYTHON_BIN}" - <<'PY'
import json
import os
from pathlib import Path

part_dir = Path(os.environ["PART_DIR"])
out_json = Path(os.environ["OUT_JSON"])
model_path = os.environ.get("MODEL_PATH")
adapter_path = os.environ.get("ADAPTER_PATH")
parts = sorted(part_dir.glob("v2_gpu*.json"))
if not parts:
    raise SystemExit("[v2-4gpu] no part json found")

all_metrics = {}
ndcg5 = []

for p in parts:
    data = json.loads(p.read_text(encoding="utf-8"))
    if model_path is None:
        model_path = data.get("model_path")
    metrics = data.get("metrics", {})
    for k, v in metrics.items():
        all_metrics[k] = v
        if isinstance(v, dict) and v.get("ndcg_at_5") is not None:
            ndcg5.append(float(v["ndcg_at_5"]))

summary = {
    "model_path": model_path,
    "adapter_path": adapter_path,
    "source_mode": "multi_gpu_sharded",
    "enable_bidirectional_attention": True,
    "num_datasets": len(all_metrics),
    "mean_ndcg_at_5": (sum(ndcg5) / len(ndcg5)) if ndcg5 else None,
    "metrics": all_metrics,
}
out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"[v2-4gpu] merged -> {out_json}")
print(f"[v2-4gpu] mean_ndcg@5 = {summary['mean_ndcg_at_5']}")
PY

echo "[v2-4gpu] done"
