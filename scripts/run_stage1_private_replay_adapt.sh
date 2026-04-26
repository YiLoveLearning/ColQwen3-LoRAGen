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

python pipeline/build_private_replay_dataset.py \
  --private-path ./data/engineering_dataset \
  --replay-path ./outputs/pipeline/stage1_public_dataset \
  --replay-size 3400 \
  --seed 42 \
  --output-dir ./outputs/pipeline/stage1_private_replay20_dataset

torchrun --nproc_per_node 4 -m cli.train_colqwen3_lora_ddp \
  --model-path ./models/base_models/qwen3-vl-4b-instruct \
  --init-adapter-path ./outputs/stage1_base_retriever/adapter_latest \
  --data-path ./outputs/pipeline/stage1_private_replay20_dataset \
  --train-split train \
  --output-dir ./outputs/stage1_private_adapt_replay20 \
  --per-device-train-batch-size 8 \
  --gradient-accumulation-steps 4 \
  --num-train-epochs 2 \
  --learning-rate 2e-5 \
  --resume 0 \
  --seed 42 \
  --dtype bfloat16 \
  --attn-impl sdpa \
  --max-visual-tokens 1280 \
  --embed-dim 320 \
  --retrieval-head-name custom_text_proj \
  --enable-bidirectional-attention 0 \
  --use-multi-positive-loss 0 \
  --lora-r 16 \
  --lora-alpha 64 \
  --lora-dropout 0.1 \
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
  --wandb-run-name stage1_private_adapt_replay20_bs8_acc4_lr2e5_ep2
