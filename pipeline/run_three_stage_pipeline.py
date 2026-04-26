#!/usr/bin/env python3
"""
3-stage automated training pipeline:
  Stage 0: VRAM limit probe (single GPU)
  Stage 1: Public data base retriever training
  Stage 2: Private domain fine-tuning with 10% public replay
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List


def log(msg: str) -> None:
    print(msg, flush=True)


def run_cmd(cmd: List[str], cwd: Path) -> None:
    log(f"[run] {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {' '.join(cmd)}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run 3-stage ColQwen3-style training pipeline.")
    p.add_argument("--repo-root", default=".")
    p.add_argument("--model-path", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--nproc-per-node", type=int, default=4)

    p.add_argument("--colpali-path", default="./data/ms_colpali_train_set")
    p.add_argument("--vdr-path", default="./data/ms_vdr_multilingual_train")
    p.add_argument("--vdr-langs", default="en")
    p.add_argument("--visrag-path", default="./data/ms_visrag_in_domain")
    p.add_argument("--private-dataset-path", default="./data/private_dataset")

    p.add_argument("--pipeline-output-root", default="./outputs/pipeline")
    p.add_argument("--target-global-batch", type=int, default=112)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--skip-probe", action="store_true", help="Skip Stage0 probe and use manual batch settings.")
    p.add_argument("--manual-batch-size", type=int, default=None)
    p.add_argument("--manual-grad-accum", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    out_root = (repo_root / args.pipeline_output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    stage0_probe_json = out_root / "vram_probe.json"
    stage1_dataset_dir = out_root / "stage1_public_dataset"
    stage2_dataset_dir = out_root / "stage2_private_mix_dataset"
    stage1_output = out_root / "stage1_base_retriever"
    stage2_output = out_root / "stage2_private_retriever"

    # Stage 0: probe
    if args.skip_probe:
        if args.manual_batch_size is None or args.manual_grad_accum is None:
            raise ValueError("--skip-probe requires --manual-batch-size and --manual-grad-accum.")
        per_device_bs = args.manual_batch_size
        grad_accum = args.manual_grad_accum
        log(f"[stage0] skip probe, use manual bs={per_device_bs}, grad_accum={grad_accum}")
    else:
        run_cmd(
            [
                sys.executable,
                "pipeline/find_vram_limit.py",
                "--model-path",
                args.model_path,
                "--output-json",
                str(stage0_probe_json),
                "--world-size",
                str(args.nproc_per_node),
                "--target-global-batch",
                str(args.target_global_batch),
            ],
            cwd=repo_root,
        )
        probe = json.loads(stage0_probe_json.read_text(encoding="utf-8"))
        per_device_bs = int(probe["safe_per_device_batch_size"])
        grad_accum = int(probe["recommended_gradient_accumulation_steps"])
        log(
            f"[stage0] probe result: per_device_bs={per_device_bs}, grad_accum={grad_accum}, "
            f"effective_global_batch={probe['effective_global_batch']}"
        )

    # Stage 1: public dataset merge
    run_cmd(
        [
            sys.executable,
            "pipeline/prepare_retrieval_datasets.py",
            "--mode",
            "stage1_public",
            "--output-dir",
            str(stage1_dataset_dir),
            "--colpali-path",
            args.colpali_path,
            "--vdr-path",
            args.vdr_path,
            "--vdr-langs",
            args.vdr_langs,
            "--visrag-path",
            args.visrag_path,
            "--seed",
            str(args.seed),
        ],
        cwd=repo_root,
    )

    # Stage 1: train
    run_cmd(
        [
            "torchrun",
            "--nproc_per_node",
            str(args.nproc_per_node),
            "-m",
            "cli.train_colqwen3_lora_ddp",
            "--model-path",
            args.model_path,
            "--data-path",
            str(stage1_dataset_dir),
            "--train-split",
            "train",
            "--output-dir",
            str(stage1_output),
            "--per-device-train-batch-size",
            str(per_device_bs),
            "--gradient-accumulation-steps",
            str(grad_accum),
            "--num-train-epochs",
            "1",
            "--learning-rate",
            "5e-5",
            "--resume",
            "0",
            "--seed",
            str(args.seed),
        ],
        cwd=repo_root,
    )

    # Stage 2: private + replay mix
    private_dataset = Path(args.private_dataset_path).resolve()
    if not private_dataset.exists():
        raise FileNotFoundError(f"Private dataset not found: {private_dataset}")

    run_cmd(
        [
            sys.executable,
            "pipeline/prepare_retrieval_datasets.py",
            "--mode",
            "stage2_mix",
            "--output-dir",
            str(stage2_dataset_dir),
            "--stage1-public-dataset",
            str(stage1_dataset_dir),
            "--private-dataset-path",
            str(private_dataset),
            "--replay-ratio",
            "0.10",
            "--seed",
            str(args.seed),
        ],
        cwd=repo_root,
    )

    # Stage 2: private fine-tune (fresh optimizer via --resume 0; only load adapter weights)
    stage1_adapter = stage1_output / "adapter_latest"
    run_cmd(
        [
            "torchrun",
            "--nproc_per_node",
            str(args.nproc_per_node),
            "-m",
            "cli.train_colqwen3_lora_ddp",
            "--model-path",
            args.model_path,
            "--init-adapter-path",
            str(stage1_adapter),
            "--data-path",
            str(stage2_dataset_dir),
            "--train-split",
            "train",
            "--output-dir",
            str(stage2_output),
            "--per-device-train-batch-size",
            str(per_device_bs),
            "--gradient-accumulation-steps",
            str(grad_accum),
            "--num-train-epochs",
            "2",
            "--learning-rate",
            "1e-5",
            "--resume",
            "0",
            "--seed",
            str(args.seed),
        ],
        cwd=repo_root,
    )

    log("[done] all stages finished successfully.")
    log(f"[done] stage1 output: {stage1_output}")
    log(f"[done] stage2 output: {stage2_output}")


if __name__ == "__main__":
    main()
