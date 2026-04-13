"""Mode-switching latency benchmark for Hydra.

Measures the time to toggle between retrieval and generation modes,
decomposed into:
  1. LoRA enable/disable (adapter layer toggling)
  2. Attention mask swap (causal ↔ bidirectional)
  3. Full embed() call (LoRA on + bidir + forward + projection)
  4. Full generate() call (LoRA off + causal + autoregressive decode)
  5. Round-trip: embed → generate → embed

Usage:
    CUDA_VISIBLE_DEVICES=0 python bench_mode_switching.py \
        --base-model Qwen/Qwen3.5-4B \
        --adapter-path athrael-soju/HydraQwen3.5-4B \
        --iterations 50
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import numpy as np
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


def make_dummy_image(size=(800, 1200)):
    """Create a simple test document image."""
    return Image.new("RGB", size, color=(255, 255, 255))


def timer(fn, warmup=3, iterations=50):
    """Run fn with warmup, return (mean_ms, std_ms, min_ms, max_ms, all_ms)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)  # ms

    return {
        "mean_ms": float(np.mean(times)),
        "std_ms": float(np.std(times)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "all_ms": times,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Mode-switching latency benchmark")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-path", default="athrael-soju/HydraQwen3.5-4B")
    p.add_argument("--iterations", type=int, default=50,
                   help="Number of timed iterations per measurement")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--gen-tokens", type=int, default=16,
                   help="Tokens to generate in generate() calls")
    p.add_argument("--output", default="/tmp/mode_switching_latency.json")
    return p.parse_args()


def main():
    args = parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from hydra import HydraQwen3_5

    print(f"Loading Hydra model ({args.base_model})...", flush=True)
    hydra = HydraQwen3_5.from_pretrained(
        base_model=args.base_model,
        adapter_path=args.adapter_path,
    )

    img = make_dummy_image()
    n_layers = len(hydra._attn_fns)
    print(f"Model loaded. {n_layers} full-attention layers to toggle.", flush=True)
    print(f"Running {args.iterations} iterations per measurement "
          f"(warmup={args.warmup})...\n", flush=True)

    results = {}

    # ── 1. LoRA toggle only ──
    print("1. LoRA adapter toggle (enable → disable → enable)...", flush=True)

    def lora_disable():
        hydra.model.disable_adapter_layers()

    def lora_enable():
        hydra.model.enable_adapter_layers()

    def lora_roundtrip():
        hydra.model.disable_adapter_layers()
        hydra.model.enable_adapter_layers()

    results["lora_disable"] = timer(lora_disable, args.warmup, args.iterations)
    hydra.model.enable_adapter_layers()  # reset state
    results["lora_enable"] = timer(lora_enable, args.warmup, args.iterations)
    results["lora_roundtrip"] = timer(lora_roundtrip, args.warmup, args.iterations)

    print(f"   disable: {results['lora_disable']['mean_ms']:.3f} ms "
          f"(±{results['lora_disable']['std_ms']:.3f})")
    print(f"   enable:  {results['lora_enable']['mean_ms']:.3f} ms "
          f"(±{results['lora_enable']['std_ms']:.3f})")
    print(f"   round-trip: {results['lora_roundtrip']['mean_ms']:.3f} ms "
          f"(±{results['lora_roundtrip']['std_ms']:.3f})")

    # ── 2. Attention mask swap only ──
    print("\n2. Attention mask swap (bidirectional ↔ causal)...", flush=True)

    def attn_to_causal():
        hydra._set_causal()

    def attn_to_bidir():
        hydra._set_bidirectional()

    def attn_roundtrip():
        hydra._set_causal()
        hydra._set_bidirectional()

    results["attn_to_causal"] = timer(attn_to_causal, args.warmup, args.iterations)
    hydra._set_bidirectional()
    results["attn_to_bidir"] = timer(attn_to_bidir, args.warmup, args.iterations)
    results["attn_roundtrip"] = timer(attn_roundtrip, args.warmup, args.iterations)

    print(f"   to causal: {results['attn_to_causal']['mean_ms']:.3f} ms "
          f"(±{results['attn_to_causal']['std_ms']:.3f})")
    print(f"   to bidir:  {results['attn_to_bidir']['mean_ms']:.3f} ms "
          f"(±{results['attn_to_bidir']['std_ms']:.3f})")
    print(f"   round-trip: {results['attn_roundtrip']['mean_ms']:.3f} ms "
          f"(±{results['attn_roundtrip']['std_ms']:.3f})")

    # ── 3. Combined toggle (LoRA + attention) ──
    print("\n3. Full mode switch (LoRA + attention)...", flush=True)

    def switch_to_gen():
        hydra.model.disable_adapter_layers()
        hydra._set_causal()

    def switch_to_ret():
        hydra.model.enable_adapter_layers()
        hydra._set_bidirectional()

    def switch_roundtrip():
        hydra.model.disable_adapter_layers()
        hydra._set_causal()
        hydra.model.enable_adapter_layers()
        hydra._set_bidirectional()

    results["switch_to_gen"] = timer(switch_to_gen, args.warmup, args.iterations)
    switch_to_ret()
    results["switch_to_ret"] = timer(switch_to_ret, args.warmup, args.iterations)
    results["switch_roundtrip"] = timer(switch_roundtrip, args.warmup, args.iterations)

    print(f"   to generation:  {results['switch_to_gen']['mean_ms']:.3f} ms "
          f"(±{results['switch_to_gen']['std_ms']:.3f})")
    print(f"   to retrieval:   {results['switch_to_ret']['mean_ms']:.3f} ms "
          f"(±{results['switch_to_ret']['std_ms']:.3f})")
    print(f"   round-trip:     {results['switch_roundtrip']['mean_ms']:.3f} ms "
          f"(±{results['switch_roundtrip']['std_ms']:.3f})")

    # ── 4. Full embed() call ──
    print(f"\n4. Full embed() call (toggle + forward + projection)...", flush=True)

    def full_embed():
        hydra.embed(img)

    results["full_embed"] = timer(full_embed, args.warmup, args.iterations)
    print(f"   embed: {results['full_embed']['mean_ms']:.1f} ms "
          f"(±{results['full_embed']['std_ms']:.1f})")

    # ── 5. Full generate() call ──
    print(f"\n5. Full generate() call ({args.gen_tokens} tokens)...", flush=True)

    # Fewer iterations for generate (it's slower)
    gen_iters = min(args.iterations, 10)

    def full_generate():
        hydra.generate(img, "What is this?", max_new_tokens=args.gen_tokens,
                       temperature=0)

    results["full_generate"] = timer(full_generate, args.warmup, gen_iters)
    print(f"   generate ({args.gen_tokens} tok): "
          f"{results['full_generate']['mean_ms']:.0f} ms "
          f"(±{results['full_generate']['std_ms']:.0f})")

    # ── 6. Round-trip: embed → generate → embed ──
    print("\n6. Round-trip: embed → generate → embed...", flush=True)

    def roundtrip():
        hydra.embed(img)
        hydra.generate(img, "What?", max_new_tokens=args.gen_tokens, temperature=0)
        hydra.embed(img)

    results["roundtrip_embed_gen_embed"] = timer(roundtrip, min(args.warmup, 2), gen_iters)
    print(f"   round-trip: {results['roundtrip_embed_gen_embed']['mean_ms']:.0f} ms "
          f"(±{results['roundtrip_embed_gen_embed']['std_ms']:.0f})")

    # ── Summary ──
    toggle_ms = results["switch_roundtrip"]["mean_ms"]
    embed_ms = results["full_embed"]["mean_ms"]
    gen_ms = results["full_generate"]["mean_ms"]

    print(f"\n{'='*60}")
    print(f"  MODE-SWITCHING LATENCY RESULTS")
    print(f"  Model: {args.base_model}")
    print(f"  {n_layers} full-attention layers, {args.iterations} iterations")
    print(f"{'='*60}")
    print(f"")
    print(f"  {'Operation':<40} {'Mean (ms)':>10} {'Std':>10}")
    print(f"  {'─'*40} {'─'*10} {'─'*10}")
    print(f"  {'LoRA toggle (round-trip)':<40} "
          f"{results['lora_roundtrip']['mean_ms']:>10.3f} "
          f"{results['lora_roundtrip']['std_ms']:>10.3f}")
    print(f"  {'Attention swap (round-trip)':<40} "
          f"{results['attn_roundtrip']['mean_ms']:>10.3f} "
          f"{results['attn_roundtrip']['std_ms']:>10.3f}")
    print(f"  {'Full mode switch (round-trip)':<40} "
          f"{results['switch_roundtrip']['mean_ms']:>10.3f} "
          f"{results['switch_roundtrip']['std_ms']:>10.3f}")
    print(f"  {'─'*40} {'─'*10} {'─'*10}")
    print(f"  {'embed() call':<40} "
          f"{results['full_embed']['mean_ms']:>10.1f} "
          f"{results['full_embed']['std_ms']:>10.1f}")
    print(f"  {'generate() call ({0} tokens)'.format(args.gen_tokens):<40} "
          f"{results['full_generate']['mean_ms']:>10.0f} "
          f"{results['full_generate']['std_ms']:>10.0f}")
    print(f"  {'embed→generate→embed':<40} "
          f"{results['roundtrip_embed_gen_embed']['mean_ms']:>10.0f} "
          f"{results['roundtrip_embed_gen_embed']['std_ms']:>10.0f}")
    print(f"")
    print(f"  Toggle overhead as % of:")
    print(f"    embed():    {toggle_ms / embed_ms * 100:.2f}%")
    print(f"    generate(): {toggle_ms / gen_ms * 100:.4f}%")
    print(f"")
    print(f"  Conclusion: Mode switch takes ~{toggle_ms:.2f} ms — negligible")
    print(f"  compared to inference ({embed_ms:.0f}ms embed, {gen_ms:.0f}ms gen).")
    print(f"{'='*60}")

    # Strip raw timing arrays for cleaner output
    report = {}
    for key, val in results.items():
        report[key] = {k: v for k, v in val.items() if k != "all_ms"}

    report["meta"] = {
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "n_full_attention_layers": n_layers,
        "iterations": args.iterations,
        "warmup": args.warmup,
        "gen_tokens": args.gen_tokens,
        "toggle_pct_of_embed": toggle_ms / embed_ms * 100,
        "toggle_pct_of_generate": toggle_ms / gen_ms * 100,
    }

    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()
