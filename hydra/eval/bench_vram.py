"""VRAM comparison: single Hydra model vs two separate models.

Measures peak GPU memory for:
  (A) Hydra: one ColQwen3.5 + LoRA + lm_head (retrieval + generation)
  (B) Two models: ColQwen3.5 (retrieval) + Qwen3.5ForConditionalGeneration (generation)

Runs a short workload (embed + generate) on each to capture realistic peak usage.

Usage:
    CUDA_VISIBLE_DEVICES=0 python bench_vram.py --base-model Qwen/Qwen3.5-4B \
        --adapter-path athrael-soju/HydraQwen3.5-4B

Output: one table comparing memory usage.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image


# ── B200 patches ──
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionPatchEmbed, Qwen3_5Model

_orig_pf = Qwen3_5VisionPatchEmbed.forward
def _patched_pf(self, hs):
    dt = self.proj.weight.dtype
    hs = hs.reshape(-1, self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size)
    return F.linear(hs.to(dtype=dt), self.proj.weight.reshape(self.embed_dim, -1), self.proj.bias)
Qwen3_5VisionPatchEmbed.forward = _patched_pf

_orig_mf = Qwen3_5Model.forward
def _patched_mf(self, *a, **kw):
    self.rope_deltas = None
    return _orig_mf(self, *a, **kw)
Qwen3_5Model.forward = _patched_mf


def get_gpu_memory_mb():
    """Return (allocated_MB, reserved_MB, peak_allocated_MB) on current GPU."""
    return (
        torch.cuda.memory_allocated() / 1024**2,
        torch.cuda.memory_reserved() / 1024**2,
        torch.cuda.max_memory_allocated() / 1024**2,
    )


def reset_memory_stats():
    """Clear memory stats and cache."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def make_dummy_image(size=(800, 1200)):
    """Create a simple test document image."""
    img = Image.new("RGB", size, color=(255, 255, 255))
    return img


def parse_args():
    p = argparse.ArgumentParser(description="VRAM: Hydra vs two separate models")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-path", default="athrael-soju/HydraQwen3.5-4B")
    p.add_argument("--output", default="/tmp/vram_comparison.json")
    p.add_argument("--gen-tokens", type=int, default=32,
                   help="Tokens to generate during workload")
    return p.parse_args()


def measure_hydra(args):
    """Measure Hydra: one model, two heads."""
    reset_memory_stats()
    mem_before = get_gpu_memory_mb()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from hydra import HydraQwen3_5

    print("Loading Hydra...", flush=True)
    hydra = HydraQwen3_5.from_pretrained(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
    )
    torch.cuda.synchronize()
    mem_loaded = get_gpu_memory_mb()

    # Workload: embed + generate
    img = make_dummy_image()
    print("Running Hydra workload (embed + generate)...", flush=True)

    # Retrieval
    embeddings = hydra.embed(img)
    torch.cuda.synchronize()
    mem_after_embed = get_gpu_memory_mb()

    # Generation
    text = hydra.generate(img, "What is this document about?",
                          max_new_tokens=args.gen_tokens, temperature=0)
    torch.cuda.synchronize()
    mem_after_gen = get_gpu_memory_mb()

    # Count parameters
    model_params = sum(p.numel() for p in hydra.model.parameters())
    lm_head_params = sum(p.numel() for p in hydra.lm_head.parameters())
    trainable = sum(p.numel() for p in hydra.model.parameters() if p.requires_grad)

    result = {
        "model_params_M": model_params / 1e6,
        "lm_head_params_M": lm_head_params / 1e6,
        "trainable_params_M": trainable / 1e6,
        "mem_before_MB": mem_before,
        "mem_after_load_MB": mem_loaded,
        "mem_after_embed_MB": mem_after_embed,
        "mem_after_gen_MB": mem_after_gen,
        "peak_allocated_MB": mem_after_gen[2],
        "generated_text": text[:100],
        "embedding_shape": list(embeddings.shape),
    }

    # Cleanup
    del hydra, embeddings
    gc.collect()
    torch.cuda.empty_cache()

    return result


def measure_two_models(args):
    """Measure two separate models: ColQwen3.5 + Qwen3.5ForConditionalGeneration."""
    reset_memory_stats()
    mem_before = get_gpu_memory_mb()

    from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor
    from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    # Load retrieval model (ColQwen3.5 + LoRA)
    print("Loading ColQwen3.5 (retrieval)...", flush=True)
    retrieval_model = ColQwen3_5.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16,
        use_cache=False, attn_implementation="sdpa",
        ignore_mismatched_sizes=True,
    )

    # Apply bidirectional attention
    for layer in retrieval_model.language_model.layers:
        if layer.layer_type == "full_attention":
            _orig = layer.forward
            def make_bidir(orig):
                def bidir(hidden_states, position_embeddings, attention_mask=None, **kw):
                    if (attention_mask is not None and attention_mask.ndim == 4
                            and attention_mask.dtype.is_floating_point):
                        min_dtype = torch.finfo(attention_mask.dtype).min
                        diag = torch.diagonal(attention_mask, dim1=-2, dim2=-1)
                        is_valid = diag > (min_dtype / 2)
                        bidir_mask = torch.where(
                            is_valid.unsqueeze(-1) & is_valid.unsqueeze(-2),
                            attention_mask.new_zeros(1),
                            attention_mask.new_full((1,), min_dtype),
                        )
                        attention_mask = bidir_mask
                    return orig(hidden_states, position_embeddings=position_embeddings,
                                attention_mask=attention_mask, **kw)
                return bidir
            layer.forward = make_bidir(_orig)

    retrieval_model = PeftModel.from_pretrained(retrieval_model, args.adapter_path)
    retrieval_model = retrieval_model.cuda().eval()
    ret_processor = ColQwen3_5Processor.from_pretrained(
        args.base_model, max_num_visual_tokens=768,
    )
    torch.cuda.synchronize()
    mem_after_retrieval = get_gpu_memory_mb()

    # Load generation model (full Qwen3.5-VL)
    print("Loading Qwen3.5ForConditionalGeneration (generation)...", flush=True)
    gen_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).cuda().eval()
    gen_processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    torch.cuda.synchronize()
    mem_after_both = get_gpu_memory_mb()

    # Workload: embed with retrieval model
    img = make_dummy_image()
    print("Running two-model workload (embed + generate)...", flush=True)

    inputs = ret_processor.process_images([img])
    inputs = {k: v.cuda() for k, v in inputs.items()}
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        embeddings = retrieval_model(**inputs)
    torch.cuda.synchronize()
    mem_after_embed = get_gpu_memory_mb()

    # Workload: generate with generation model
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": "What is this document about?"},
    ]}]
    txt = gen_processor.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inp = gen_processor(text=[txt], images=[img], return_tensors="pt", padding=True)
    inp = {k: v.cuda() for k, v in inp.items()}
    with torch.no_grad():
        out = gen_model.generate(**inp, max_new_tokens=args.gen_tokens, do_sample=False)
    gen_ids = out[0, inp["input_ids"].shape[1]:]
    text = gen_processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    torch.cuda.synchronize()
    mem_after_gen = get_gpu_memory_mb()

    ret_params = sum(p.numel() for p in retrieval_model.parameters())
    gen_params = sum(p.numel() for p in gen_model.parameters())

    result = {
        "retrieval_params_M": ret_params / 1e6,
        "gen_params_M": gen_params / 1e6,
        "total_params_M": (ret_params + gen_params) / 1e6,
        "mem_before_MB": mem_before,
        "mem_after_retrieval_MB": mem_after_retrieval,
        "mem_after_both_MB": mem_after_both,
        "mem_after_embed_MB": mem_after_embed,
        "mem_after_gen_MB": mem_after_gen,
        "peak_allocated_MB": mem_after_gen[2],
        "generated_text": text[:100],
        "embedding_shape": list(embeddings.shape),
    }

    del retrieval_model, gen_model, embeddings
    gc.collect()
    torch.cuda.empty_cache()

    return result


def main():
    args = parse_args()

    print(f"{'='*60}")
    print(f"VRAM COMPARISON: Hydra vs Two Separate Models")
    print(f"Base model: {args.base_model}")
    print(f"Adapter: {args.adapter_path}")
    print(f"{'='*60}\n")

    # ── Measure Hydra ──
    print(f"{'─'*40}")
    print("(A) HYDRA: Single model, two heads")
    print(f"{'─'*40}")
    hydra_result = measure_hydra(args)
    print(f"  Loaded: {hydra_result['mem_after_load_MB'][0]:.0f} MB allocated")
    print(f"  Peak:   {hydra_result['peak_allocated_MB']:.0f} MB")
    print()

    # ── Measure two separate models ──
    print(f"{'─'*40}")
    print("(B) TWO MODELS: ColQwen3.5 + Qwen3.5-VL")
    print(f"{'─'*40}")
    two_result = measure_two_models(args)
    print(f"  Retrieval loaded: {two_result['mem_after_retrieval_MB'][0]:.0f} MB")
    print(f"  Both loaded:      {two_result['mem_after_both_MB'][0]:.0f} MB")
    print(f"  Peak:             {two_result['peak_allocated_MB']:.0f} MB")
    print()

    # ── Report ──
    hydra_peak = hydra_result["peak_allocated_MB"]
    two_peak = two_result["peak_allocated_MB"]
    saving_mb = two_peak - hydra_peak
    saving_pct = (saving_mb / two_peak) * 100 if two_peak > 0 else 0

    print(f"{'='*60}")
    print(f"  VRAM COMPARISON RESULTS")
    print(f"{'='*60}")
    print(f"")
    print(f"  {'Configuration':<35} {'Peak VRAM (MB)':>15}")
    print(f"  {'─'*35} {'─'*15}")
    print(f"  {'Hydra (single model)':<35} {hydra_peak:>12.0f} MB")
    print(f"  {'Two models (ret + gen)':<35} {two_peak:>12.0f} MB")
    print(f"  {'─'*35} {'─'*15}")
    print(f"  {'Saving':<35} {saving_mb:>+12.0f} MB ({saving_pct:.1f}%)")
    print(f"")
    print(f"  Parameters:")
    print(f"    Hydra:      {hydra_result['model_params_M']:.0f}M model + "
          f"{hydra_result['lm_head_params_M']:.0f}M lm_head = "
          f"{hydra_result['model_params_M'] + hydra_result['lm_head_params_M']:.0f}M total")
    print(f"    Two models: {two_result['retrieval_params_M']:.0f}M ret + "
          f"{two_result['gen_params_M']:.0f}M gen = "
          f"{two_result['total_params_M']:.0f}M total")
    print(f"{'='*60}")

    # Save report
    report = {
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "hydra": hydra_result,
        "two_models": two_result,
        "comparison": {
            "hydra_peak_MB": hydra_peak,
            "two_models_peak_MB": two_peak,
            "saving_MB": saving_mb,
            "saving_pct": saving_pct,
        },
    }
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nReport saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
