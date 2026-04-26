#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

source "$(conda info --base)/etc/profile.d/conda.sh"
if [ "${CONDA_DEFAULT_ENV:-}" != "EVisRAG" ]; then
  set +u
  conda activate EVisRAG
  set -u
fi

torchrun --nproc_per_node 4 -m cli.train_colqwen3_lora_ddp \
  --model-path ./models/base_models/qwen3-vl-4b-instruct \
  --data-path ./outputs/pipeline/stage1_public_dataset \
  --train-split train \
  --output-dir ./outputs/stage1_base_retriever_mpinfoNCE_causal \
  --per-device-train-batch-size 8 \
  --gradient-accumulation-steps 4 \
  --num-train-epochs 1 \
  --learning-rate 5e-5 \
  --resume 1 \
  --seed 42 \
  --dtype bfloat16 \
  --attn-impl sdpa \
  --max-visual-tokens 1280 \
  --embed-dim 320 \
  --retrieval-head-name custom_text_proj \
  --enable-bidirectional-attention 0 \
  --use-multi-positive-loss 1 \
  --lora-r 16 \
  --lora-alpha 64 \
  --lora-dropout 0.197 \
  --lora-target-modules ".*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$" \
  --weight-decay 0.02 \
  --grad-clip 1.0 \
  --temperature 0.02 \
  --num-workers 8 \
  --log-interval 10 \
  --save-interval 100 \
  --enforce-global-unique-image-filename 1 \
  --lr-min-ratio 0 \
  --use-wandb \
  --wandb-project colqwen3-stage1 \
  --wandb-run-name stage1_bs8_acc4_mpinfoNCE_causal
