"""DocVQA ANLS benchmark: Base Qwen3.5-VL vs Hydra (LoRA off).

Proves generation equivalence by running both models on the same DocVQA
samples and computing ANLS side-by-side. If LoRA toggling truly recovers the
base model, scores should be identical (within sampling noise for temp>0,
or exactly equal for greedy decoding).

Usage:
    # Single GPU, greedy decoding (deterministic comparison):
    CUDA_VISIBLE_DEVICES=0 python bench_docvqa_anls.py \
        --base-model Qwen/Qwen3.5-4B \
        --adapter-path athrael-soju/HydraQwen3.5-4B \
        --max-samples 200 --temperature 0

    # Multi-GPU, full validation set:
    python bench_docvqa_anls.py \
        --base-model Qwen/Qwen3.5-4B \
        --adapter-path athrael-soju/HydraQwen3.5-4B \
        --num-gpus 7 --max-samples 5000

Metric: ANLS (Average Normalized Levenshtein Similarity), the standard
DocVQA metric. Score = 1 - NLD(pred, gt) if NLD < 0.5, else 0.
"""
import argparse
import json
import os
import subprocess
import sys
import numpy as np


WORKER_SCRIPT = r'''
import sys, os, json, time, re
import torch
import torch.nn.functional as F
import Levenshtein

gpu_id = sys.argv[1]
samples_file = sys.argv[2]
results_file = sys.argv[3]
adapter_path = sys.argv[4]
base_model = sys.argv[5]
temperature = float(sys.argv[6])
max_new_tokens = int(sys.argv[7])

os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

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


# ── ANLS metric ──

def normalized_levenshtein(pred, gt):
    """Normalized Levenshtein distance between two strings."""
    pred = pred.strip().lower()
    gt = gt.strip().lower()
    if len(pred) == 0 and len(gt) == 0:
        return 0.0
    return Levenshtein.distance(pred, gt) / max(len(pred), len(gt))


def anls_score(pred, answers):
    """ANLS score: max over all acceptable answers.

    Score = 1 - NLD if NLD < 0.5, else 0.
    """
    scores = []
    for gt in answers:
        nld = normalized_levenshtein(pred, gt)
        scores.append(1.0 - nld if nld < 0.5 else 0.0)
    return max(scores)


# ── Load base model for baseline ──

from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor

print(f"[GPU {gpu_id}] Loading base Qwen3.5-VL for baseline...", flush=True)
base_vlm = Qwen3_5ForConditionalGeneration.from_pretrained(
    base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
).cuda().eval()
base_proc = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)


def generate_base(image, question, max_tokens, temp):
    """Generate answer from base Qwen3.5-VL."""
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question},
    ]}]
    txt = base_proc.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inp = base_proc(text=[txt], images=[image], return_tensors="pt", padding=True)
    inp = {k: v.cuda() for k, v in inp.items()}
    gen_kwargs = dict(max_new_tokens=max_tokens)
    if temp <= 0:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temp
        gen_kwargs["top_p"] = 0.8
    with torch.no_grad():
        out = base_vlm.generate(**inp, **gen_kwargs)
    # Decode only the generated tokens (after the input)
    gen_ids = out[0, inp["input_ids"].shape[1]:]
    text = base_proc.tokenizer.decode(gen_ids, skip_special_tokens=True)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ── Load Hydra model ──

print(f"[GPU {gpu_id}] Freeing base model and loading Hydra...", flush=True)
del base_vlm
torch.cuda.empty_cache()

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hydra import HydraQwen3_5

hydra = HydraQwen3_5.from_pretrained(
    base_model=base_model,
    adapter_path=adapter_path,
)


# ── Run benchmark ──

from PIL import Image
from datasets import load_dataset

samples = json.load(open(samples_file))
print(f"[GPU {gpu_id}] Processing {len(samples)} samples...", flush=True)

# Load DocVQA dataset for images
ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", trust_remote_code=True)
idx_map = {i: ds[i] for i in range(len(ds))}

results = []
for i, s in enumerate(samples):
    idx = s["idx"]
    row = idx_map[idx]
    image = row["image"].convert("RGB")
    question = s["question"]
    answers = s["answers"]

    # --- Hydra (LoRA off = generation mode) ---
    t0 = time.time()
    hydra_answer = hydra.generate(
        image, question, max_new_tokens=max_new_tokens,
        temperature=temperature, top_p=0.8 if temperature > 0 else 1.0,
        top_k=0, min_p=0.0,
    )
    hydra_time = time.time() - t0
    hydra_anls = anls_score(hydra_answer, answers)

    # --- Base Qwen3.5-VL ---
    # Reload base model (we freed it to load Hydra — in practice, run them
    # in separate processes). For now, Hydra's generate() already disables
    # LoRA and uses the base lm_head, so we compare against a fresh base
    # model run. We'll load it back.
    #
    # OPTIMIZATION: Since Hydra.generate() disables LoRA and restores causal
    # attention (i.e., it IS the base model), we can instead run generate()
    # twice — but that doesn't prove anything. We need a truly separate
    # base model. So we run base model in a first pass, save answers, then
    # run Hydra in a second pass.
    #
    # For simplicity in this worker, we pre-computed base answers.
    base_answer = s.get("base_answer", "")
    base_anls = anls_score(base_answer, answers) if base_answer else -1

    results.append({
        "idx": idx,
        "question": question,
        "answers": answers,
        "hydra_answer": hydra_answer,
        "hydra_anls": hydra_anls,
        "hydra_time": round(hydra_time, 2),
        "base_answer": base_answer,
        "base_anls": base_anls,
    })

    if (i + 1) % 10 == 0 or i == 0:
        avg_hydra = np.mean([r["hydra_anls"] for r in results])
        avg_base = np.mean([r["base_anls"] for r in results if r["base_anls"] >= 0])
        print(f"[GPU {gpu_id}] {i+1}/{len(samples)}: "
              f"Hydra ANLS={avg_hydra:.4f} Base ANLS={avg_base:.4f} "
              f"delta={avg_hydra - avg_base:+.4f} ({hydra_time:.1f}s)", flush=True)

# Summary
avg_hydra = float(np.mean([r["hydra_anls"] for r in results]))
avg_base = float(np.mean([r["base_anls"] for r in results if r["base_anls"] >= 0]))
exact_match = sum(1 for r in results if r["hydra_answer"].strip() == r["base_answer"].strip()) if any(r["base_anls"] >= 0 for r in results) else 0

print(f"\n[GPU {gpu_id}] DONE: Hydra ANLS={avg_hydra:.4f} "
      f"Base ANLS={avg_base:.4f} delta={avg_hydra - avg_base:+.4f} "
      f"exact_match={exact_match}/{len(results)}", flush=True)

json.dump({
    "hydra_anls": avg_hydra,
    "base_anls": avg_base,
    "delta": avg_hydra - avg_base,
    "exact_match_rate": exact_match / len(results) if results else 0,
    "n_samples": len(results),
    "temperature": temperature,
    "results": results,
}, open(results_file, "w"), indent=2)
'''


# ── Phase 1: Base model answers ──

BASE_WORKER_SCRIPT = r'''
import sys, os, json, time, re
import torch
import torch.nn.functional as F

gpu_id = sys.argv[1]
samples_file = sys.argv[2]
results_file = sys.argv[3]
base_model = sys.argv[4]
temperature = float(sys.argv[5])
max_new_tokens = int(sys.argv[6])

os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

# B200 patches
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

from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
from PIL import Image
from datasets import load_dataset

print(f"[GPU {gpu_id}] Loading base model {base_model}...", flush=True)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
).cuda().eval()
proc = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)

samples = json.load(open(samples_file))
ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", trust_remote_code=True)
idx_map = {i: ds[i] for i in range(len(ds))}

print(f"[GPU {gpu_id}] Processing {len(samples)} samples with base model...", flush=True)

results = []
for i, s in enumerate(samples):
    idx = s["idx"]
    row = idx_map[idx]
    image = row["image"].convert("RGB")
    question = s["question"]

    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question},
    ]}]
    txt = proc.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    inp = proc(text=[txt], images=[image], return_tensors="pt", padding=True)
    inp = {k: v.cuda() for k, v in inp.items()}

    gen_kwargs = dict(max_new_tokens=max_new_tokens)
    if temperature <= 0:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.8

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inp, **gen_kwargs)
    gen_time = time.time() - t0

    gen_ids = out[0, inp["input_ids"].shape[1]:]
    answer = proc.tokenizer.decode(gen_ids, skip_special_tokens=True)
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

    results.append({
        "idx": idx,
        "question": question,
        "answers": s["answers"],
        "base_answer": answer,
        "base_time": round(gen_time, 2),
    })

    if (i + 1) % 10 == 0 or i == 0:
        print(f"[GPU {gpu_id}] {i+1}/{len(samples)}: '{answer[:60]}' ({gen_time:.1f}s)",
              flush=True)

json.dump(results, open(results_file, "w"), indent=2)
print(f"[GPU {gpu_id}] DONE: {len(results)} base answers saved", flush=True)
'''


# ── Hydra-only worker (Phase 2) ──

HYDRA_WORKER_SCRIPT = r'''
import sys, os, json, time
import torch
import torch.nn.functional as F
import numpy as np
import Levenshtein

gpu_id = sys.argv[1]
samples_file = sys.argv[2]
results_file = sys.argv[3]
adapter_path = sys.argv[4]
base_model = sys.argv[5]
temperature = float(sys.argv[6])
max_new_tokens = int(sys.argv[7])

os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

# B200 patches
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from hydra import HydraQwen3_5
from PIL import Image
from datasets import load_dataset


def normalized_levenshtein(pred, gt):
    pred = pred.strip().lower()
    gt = gt.strip().lower()
    if len(pred) == 0 and len(gt) == 0:
        return 0.0
    return Levenshtein.distance(pred, gt) / max(len(pred), len(gt))


def anls_score(pred, answers):
    scores = []
    for gt in answers:
        nld = normalized_levenshtein(pred, gt)
        scores.append(1.0 - nld if nld < 0.5 else 0.0)
    return max(scores)


print(f"[GPU {gpu_id}] Loading Hydra model...", flush=True)
hydra = HydraQwen3_5.from_pretrained(
    base_model=base_model,
    adapter_path=adapter_path,
)

samples = json.load(open(samples_file))
ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", trust_remote_code=True)
idx_map = {i: ds[i] for i in range(len(ds))}

print(f"[GPU {gpu_id}] Processing {len(samples)} samples with Hydra...", flush=True)

results = []
for i, s in enumerate(samples):
    idx = s["idx"]
    row = idx_map[idx]
    image = row["image"].convert("RGB")
    question = s["question"]
    answers = s["answers"]
    base_answer = s.get("base_answer", "")

    t0 = time.time()
    hydra_answer = hydra.generate(
        image, question, max_new_tokens=max_new_tokens,
        temperature=temperature, top_p=0.8 if temperature > 0 else 1.0,
        top_k=0, min_p=0.0,
    )
    hydra_time = time.time() - t0

    hydra_anls = anls_score(hydra_answer, answers)
    base_anls = anls_score(base_answer, answers) if base_answer else -1.0

    results.append({
        "idx": idx,
        "question": question,
        "answers": answers,
        "base_answer": base_answer,
        "base_anls": base_anls,
        "hydra_answer": hydra_answer,
        "hydra_anls": hydra_anls,
        "hydra_time": round(hydra_time, 2),
    })

    if (i + 1) % 10 == 0 or i == 0:
        avg_h = np.mean([r["hydra_anls"] for r in results])
        valid_base = [r["base_anls"] for r in results if r["base_anls"] >= 0]
        avg_b = np.mean(valid_base) if valid_base else 0
        print(f"[GPU {gpu_id}] {i+1}/{len(samples)}: "
              f"Hydra={avg_h:.4f} Base={avg_b:.4f} "
              f"delta={avg_h - avg_b:+.4f} ({hydra_time:.1f}s)", flush=True)

avg_h = float(np.mean([r["hydra_anls"] for r in results]))
valid_base = [r["base_anls"] for r in results if r["base_anls"] >= 0]
avg_b = float(np.mean(valid_base)) if valid_base else 0.0
exact_match = sum(
    1 for r in results
    if r["base_answer"] and r["hydra_answer"].strip() == r["base_answer"].strip()
)

print(f"\n[GPU {gpu_id}] DONE: Hydra={avg_h:.4f} Base={avg_b:.4f} "
      f"delta={avg_h - avg_b:+.4f} exact_match={exact_match}/{len(results)}", flush=True)

json.dump({
    "hydra_anls": avg_h,
    "base_anls": avg_b,
    "delta": avg_h - avg_b,
    "exact_match": exact_match,
    "exact_match_rate": exact_match / len(results) if results else 0,
    "n_samples": len(results),
    "temperature": temperature,
    "results": results,
}, open(results_file, "w"), indent=2)
'''


def parse_args():
    p = argparse.ArgumentParser(description="DocVQA ANLS: Base Qwen3.5 vs Hydra (LoRA off)")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-path", default="athrael-soju/HydraQwen3.5-4B")
    p.add_argument("--output-dir", default="/tmp/docvqa_anls_results")
    p.add_argument("--max-samples", type=int, default=200,
                   help="Number of DocVQA validation samples to evaluate")
    p.add_argument("--max-new-tokens", type=int, default=128,
                   help="Max generation tokens (DocVQA answers are short)")
    p.add_argument("--temperature", type=float, default=0,
                   help="0 for greedy (deterministic comparison), >0 for sampling")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--gpu-offset", type=int, default=0)
    p.add_argument("--skip-base", action="store_true",
                   help="Skip Phase 1 (base model) if base answers already exist")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Prepare samples ──
    print(f"Loading DocVQA validation set (max {args.max_samples} samples)...", flush=True)
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", trust_remote_code=True)

    samples = []
    for i in range(min(args.max_samples, len(ds))):
        row = ds[i]
        samples.append({
            "idx": i,
            "question": row["question"],
            "answers": row["answers"] if isinstance(row["answers"], list) else [row["answers"]],
        })
    print(f"Prepared {len(samples)} samples", flush=True)

    gpu_ids = [args.gpu_offset + i for i in range(args.num_gpus)]

    # Distribute samples across GPUs
    chunks = [[] for _ in range(args.num_gpus)]
    for i, s in enumerate(samples):
        chunks[i % args.num_gpus].append(s)

    # ══════════════════════════════════════════════════════
    # Phase 1: Run base model on all samples
    # ══════════════════════════════════════════════════════
    base_results_files = []
    merged_base_file = os.path.join(args.output_dir, "base_answers.json")

    if args.skip_base and os.path.exists(merged_base_file):
        print(f"Skipping Phase 1 (base model) — loading from {merged_base_file}", flush=True)
    else:
        print(f"\n{'='*60}")
        print(f"PHASE 1: Base model answers ({len(samples)} samples on {args.num_gpus} GPUs)")
        print(f"{'='*60}\n")

        base_worker = os.path.join(args.output_dir, "base_worker.py")
        with open(base_worker, "w") as f:
            f.write(BASE_WORKER_SCRIPT)

        procs = []
        for i, gpu_id in enumerate(gpu_ids):
            if not chunks[i]:
                continue
            chunk_file = os.path.join(args.output_dir, f"base_chunk_{gpu_id}.json")
            result_file = os.path.join(args.output_dir, f"base_result_{gpu_id}.json")
            log_file = os.path.join(args.output_dir, f"base_log_{gpu_id}.txt")
            base_results_files.append(result_file)
            with open(chunk_file, "w") as f:
                json.dump(chunks[i], f)
            with open(log_file, "w") as lf:
                p = subprocess.Popen(
                    [sys.executable, base_worker, str(gpu_id), chunk_file,
                     result_file, args.base_model, str(args.temperature),
                     str(args.max_new_tokens)],
                    stdout=lf, stderr=subprocess.STDOUT,
                )
            procs.append((p, gpu_id, log_file))
            print(f"  GPU {gpu_id}: {len(chunks[i])} samples (PID {p.pid})", flush=True)

        for p, gpu_id, log_file in procs:
            p.wait()
            status = "OK" if p.returncode == 0 else f"FAILED (rc={p.returncode})"
            print(f"  GPU {gpu_id}: {status}", flush=True)

        # Merge base results
        all_base = []
        for rf in base_results_files:
            if os.path.exists(rf):
                all_base.extend(json.load(open(rf)))
        with open(merged_base_file, "w") as f:
            json.dump(all_base, f, indent=2)
        print(f"Phase 1 done: {len(all_base)} base answers saved", flush=True)

    # ══════════════════════════════════════════════════════
    # Phase 2: Run Hydra on all samples (with base answers)
    # ══════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"PHASE 2: Hydra answers ({len(samples)} samples on {args.num_gpus} GPUs)")
    print(f"{'='*60}\n")

    # Merge base answers into sample chunks
    base_answers = json.load(open(merged_base_file))
    base_map = {r["idx"]: r.get("base_answer", "") for r in base_answers}

    hydra_chunks = [[] for _ in range(args.num_gpus)]
    for i, s in enumerate(samples):
        s_with_base = {**s, "base_answer": base_map.get(s["idx"], "")}
        hydra_chunks[i % args.num_gpus].append(s_with_base)

    hydra_worker = os.path.join(args.output_dir, "hydra_worker.py")
    with open(hydra_worker, "w") as f:
        f.write(HYDRA_WORKER_SCRIPT)

    procs = []
    hydra_results_files = []
    for i, gpu_id in enumerate(gpu_ids):
        if not hydra_chunks[i]:
            continue
        chunk_file = os.path.join(args.output_dir, f"hydra_chunk_{gpu_id}.json")
        result_file = os.path.join(args.output_dir, f"hydra_result_{gpu_id}.json")
        log_file = os.path.join(args.output_dir, f"hydra_log_{gpu_id}.txt")
        hydra_results_files.append(result_file)
        with open(chunk_file, "w") as f:
            json.dump(hydra_chunks[i], f)
        with open(log_file, "w") as lf:
            p = subprocess.Popen(
                [sys.executable, hydra_worker, str(gpu_id), chunk_file,
                 result_file, args.adapter_path, args.base_model,
                 str(args.temperature), str(args.max_new_tokens)],
                stdout=lf, stderr=subprocess.STDOUT,
            )
        procs.append((p, gpu_id, log_file))
        print(f"  GPU {gpu_id}: {len(hydra_chunks[i])} samples (PID {p.pid})", flush=True)

    for p, gpu_id, log_file in procs:
        p.wait()
        status = "OK" if p.returncode == 0 else f"FAILED (rc={p.returncode})"
        print(f"  GPU {gpu_id}: {status}", flush=True)

    # ══════════════════════════════════════════════════════
    # Aggregate and report
    # ══════════════════════════════════════════════════════
    all_results = []
    for rf in hydra_results_files:
        if os.path.exists(rf):
            data = json.load(open(rf))
            all_results.extend(data.get("results", []))

    if not all_results:
        print("ERROR: No results collected", flush=True)
        return

    hydra_scores = [r["hydra_anls"] for r in all_results]
    base_scores = [r["base_anls"] for r in all_results if r["base_anls"] >= 0]
    exact_matches = sum(
        1 for r in all_results
        if r.get("base_answer") and r["hydra_answer"].strip() == r["base_answer"].strip()
    )

    avg_hydra = float(np.mean(hydra_scores))
    avg_base = float(np.mean(base_scores)) if base_scores else 0
    delta = avg_hydra - avg_base

    # Per-sample delta analysis
    per_sample_deltas = [
        r["hydra_anls"] - r["base_anls"]
        for r in all_results if r["base_anls"] >= 0
    ]

    print(f"\n{'='*60}")
    print(f"  DOCVQA GENERATION EQUIVALENCE RESULTS")
    print(f"  {len(all_results)} samples, temperature={args.temperature}")
    print(f"{'='*60}")
    print(f"")
    print(f"  Base Qwen3.5-VL ANLS:  {avg_base:.4f}")
    print(f"  Hydra (LoRA off) ANLS: {avg_hydra:.4f}")
    print(f"  Delta:                 {delta:+.4f}")
    print(f"")
    if per_sample_deltas:
        print(f"  Per-sample delta:")
        print(f"    Mean:   {np.mean(per_sample_deltas):+.4f}")
        print(f"    Std:    {np.std(per_sample_deltas):.4f}")
        print(f"    Min:    {np.min(per_sample_deltas):+.4f}")
        print(f"    Max:    {np.max(per_sample_deltas):+.4f}")
        print(f"    Median: {np.median(per_sample_deltas):+.4f}")
        print(f"")
    print(f"  Exact string match:    {exact_matches}/{len(all_results)} "
          f"({100*exact_matches/len(all_results):.1f}%)")
    print(f"")
    if args.temperature == 0:
        print(f"  NOTE: Greedy decoding — differences indicate implementation")
        print(f"  issues, not sampling variance. Expect ~100% exact match.")
    else:
        print(f"  NOTE: Stochastic sampling (T={args.temperature}) — some")
        print(f"  variation expected. ANLS delta should be ~0.")
    print(f"{'='*60}")

    # Save final report
    report = {
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "n_samples": len(all_results),
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "base_anls": avg_base,
        "hydra_anls": avg_hydra,
        "delta": delta,
        "exact_match": exact_matches,
        "exact_match_rate": exact_matches / len(all_results),
        "per_sample_delta_mean": float(np.mean(per_sample_deltas)) if per_sample_deltas else None,
        "per_sample_delta_std": float(np.std(per_sample_deltas)) if per_sample_deltas else None,
        "results": all_results,
    }
    report_path = os.path.join(args.output_dir, "docvqa_anls_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()
