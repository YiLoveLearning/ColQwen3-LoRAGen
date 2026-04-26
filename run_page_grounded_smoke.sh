#!/usr/bin/env bash
set -eo pipefail

cd /mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b
source ~/miniconda3/etc/profile.d/conda.sh
conda activate EVisRAG

export PYTHONPATH="$PWD:/mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b/models/colqwen3-merged-alpha07"
export CUDA_VISIBLE_DEVICES=0
export DOC_LAYOUT_YOLO_MODEL=/mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b/models/base_models/doclayout-yolo/doclayout_yolo_docstructbench_imgsz1024.pt

/usr/bin/time -f 'ELAPSED=%E
USER=%U
SYS=%S
MAXRSS_KB=%M' \
python -m cli.page_grounded_qa \
  --index-dir /mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b/index/per_pdf \
  --question "What should be avoided for conductors under this code?" \
  --output-dir /mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b/outputs/grounded_qa_smoke \
  --model-path /mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b/models/base_models/qwen3-vl-4b-instruct \
  --adapter-path /mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b/outputs/stage1_base_retriever/adapter_latest \
  --reranker-model-path /mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b/models/base_models/Qwen3-VL-Reranker-2B \
  --device cuda \
  --reranker-device cuda \
  --top-k 5 \
  --rerank-top-k 1 \
  --refine-top-k 5 \
  --max-refinement-rounds 1 \
  --evidence-top-k 3 \
  --dpi 144 \
  --max-new-tokens 512
