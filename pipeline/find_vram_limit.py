#!/usr/bin/env python3
"""
Stage 0: find max safe per-device batch size on one GPU.

The probe runs a real forward+backward+optimizer step with:
- Qwen/Qwen3-VL-4B-Instruct base
- retrieval head (custom_text_proj, 320 dim)
- LoRA on language projections
- max_visual_tokens=1280 synthetic image stress input
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText

from processing_colqwen3 import ColQwen3Processor
from cli.train_colqwen3_lora_ddp import install_retrieval_head_and_forward, patch_bidirectional_attention


def log(msg: str) -> None:
    print(msg, flush=True)


def is_oom_error(exc: Exception) -> bool:
    s = str(exc).lower()
    return "out of memory" in s or "cuda error: out of memory" in s


def make_synthetic_batch(
    processor: ColQwen3Processor,
    batch_size: int,
    image_size: int,
    text_repeat: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    image_np = np.random.randint(0, 255, (image_size, image_size, 3), dtype=np.uint8)
    image = Image.fromarray(image_np, mode="RGB")
    query = " ".join(["high-resolution document retrieval stress test"] * text_repeat)

    queries = [query] * batch_size
    images = [image] * batch_size
    q = processor.process_texts(queries)
    d = processor.process_images(images)

    batch: Dict[str, torch.Tensor] = {}
    batch.update({f"query_{k}": v.to(device, non_blocking=True) for k, v in q.items()})
    batch.update({f"doc_{k}": v.to(device, non_blocking=True) for k, v in d.items()})
    return batch


def one_train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Dict[str, torch.Tensor],
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    q_out = model(
        input_ids=batch["query_input_ids"],
        attention_mask=batch["query_attention_mask"],
        position_ids=batch.get("query_position_ids"),
    )
    q_emb = q_out.embeddings if hasattr(q_out, "embeddings") else q_out

    doc_inputs = {k[len("doc_") :]: v for k, v in batch.items() if k.startswith("doc_")}
    d_out = model(**doc_inputs)
    d_emb = d_out.embeddings if hasattr(d_out, "embeddings") else d_out

    q_vec = q_emb.mean(dim=1)
    d_vec = d_emb.mean(dim=1)
    logits = torch.matmul(q_vec, d_vec.transpose(0, 1))
    labels = torch.arange(logits.size(0), device=logits.device, dtype=torch.long)
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def build_probe_model(args: argparse.Namespace, device: torch.device) -> Tuple[torch.nn.Module, ColQwen3Processor, torch.optim.Optimizer]:
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype_map[args.dtype],
        attn_implementation=args.attn_impl,
        device_map=None,
    )
    install_retrieval_head_and_forward(model, embed_dim=args.embed_dim, retrieval_head_name=args.retrieval_head_name)
    patched = patch_bidirectional_attention(model)
    log(f"[probe] patched bidirectional full_attention layers: {patched}")

    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        init_lora_weights="gaussian",
        bias="none",
        task_type=TaskType.FEATURE_EXTRACTION,
        target_modules=args.lora_target_modules,
        modules_to_save=[args.retrieval_head_name],
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    processor = ColQwen3Processor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        max_num_visual_tokens=args.max_visual_tokens,
    )
    return model, processor, optimizer


def probe_batch_size(args: argparse.Namespace) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for VRAM probing.")
    device = torch.device(f"cuda:{args.cuda_device}")
    torch.cuda.set_device(device)
    clear_cuda()

    model, processor, optimizer = build_probe_model(args, device)
    attempts: List[Dict[str, Any]] = []
    safe = 0
    failed = None
    bs = args.start_batch_size

    while bs <= args.max_probe_batch_size:
        clear_cuda()
        try:
            batch = make_synthetic_batch(
                processor=processor,
                batch_size=bs,
                image_size=args.synthetic_image_size,
                text_repeat=args.synthetic_text_repeat,
                device=device,
            )
            loss = one_train_step(model, optimizer, batch)
            peak_mb = int(torch.cuda.max_memory_allocated(device) / 1024 / 1024)
            attempts.append({"batch_size": bs, "ok": True, "loss": loss, "peak_mem_mb": peak_mb})
            log(f"[probe] batch_size={bs} OK, loss={loss:.4f}, peak_mem={peak_mb}MB")
            safe = bs
            if args.growth == "x2":
                bs *= 2
            else:
                bs += 1
        except RuntimeError as e:
            if not is_oom_error(e):
                raise
            attempts.append({"batch_size": bs, "ok": False, "error": str(e)})
            log(f"[probe] batch_size={bs} OOM")
            failed = bs
            clear_cuda()
            break

    if args.growth == "x2" and safe > 0 and failed is not None:
        lo, hi = safe + 1, failed - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            clear_cuda()
            try:
                batch = make_synthetic_batch(
                    processor=processor,
                    batch_size=mid,
                    image_size=args.synthetic_image_size,
                    text_repeat=args.synthetic_text_repeat,
                    device=device,
                )
                loss = one_train_step(model, optimizer, batch)
                peak_mb = int(torch.cuda.max_memory_allocated(device) / 1024 / 1024)
                attempts.append({"batch_size": mid, "ok": True, "loss": loss, "peak_mem_mb": peak_mb, "phase": "binary"})
                log(f"[probe-binary] batch_size={mid} OK, peak_mem={peak_mb}MB")
                safe = max(safe, mid)
                lo = mid + 1
            except RuntimeError as e:
                if not is_oom_error(e):
                    raise
                attempts.append({"batch_size": mid, "ok": False, "error": str(e), "phase": "binary"})
                log(f"[probe-binary] batch_size={mid} OOM")
                hi = mid - 1
                clear_cuda()

    if safe <= 0:
        raise RuntimeError("OOM at batch_size=1. Try lower max_visual_tokens / resolution.")

    grad_accum = max(1, math.ceil(args.target_global_batch / (safe * args.world_size)))
    result = {
        "safe_per_device_batch_size": safe,
        "recommended_gradient_accumulation_steps": grad_accum,
        "target_global_batch": args.target_global_batch,
        "world_size": args.world_size,
        "effective_global_batch": safe * args.world_size * grad_accum,
        "attempts": attempts,
    }
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Probe max safe per-device batch size on one 4090.")
    p.add_argument("--model-path", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--output-json", default="./outputs/pipeline/vram_probe.json")
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--target-global-batch", type=int, default=112)

    p.add_argument("--start-batch-size", type=int, default=1)
    p.add_argument("--max-probe-batch-size", type=int, default=64)
    p.add_argument("--growth", choices=["x2", "+1"], default="x2")

    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    p.add_argument("--max-visual-tokens", type=int, default=1280)
    p.add_argument("--embed-dim", type=int, default=320)
    p.add_argument("--retrieval-head-name", default="custom_text_proj")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.197)
    p.add_argument("--lora-target-modules", default=r".*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.02)

    p.add_argument("--synthetic-image-size", type=int, default=2048)
    p.add_argument("--synthetic-text-repeat", type=int, default=384)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = probe_batch_size(args)

    out = Path(args.output_json).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(
        "[probe] done: "
        f"safe_bs={result['safe_per_device_batch_size']}, "
        f"grad_accum={result['recommended_gradient_accumulation_steps']}, "
        f"effective_global_batch={result['effective_global_batch']}"
    )
    log(f"[probe] saved report: {out}")


if __name__ == "__main__":
    main()
