"""Multi-benchmark VQA evaluation: Base Qwen3.5-VL vs Hydra (LoRA off).

Extends the DocVQA generation equivalence test to ChartQA, InfoVQA, and
TextVQA.  Uses the same two-phase multi-GPU architecture as
bench_docvqa_anls.py: Phase 1 runs the base model, Phase 2 runs Hydra
(LoRA disabled), then results are compared.

Supported benchmarks:
    chartqa   - HuggingFaceM4/ChartQA (test, 2500 samples)
    infovqa   - lmms-lab/DocVQA:InfographicVQA (validation, ~2801 samples)
    textvqa   - lmms-lab/textvqa (validation, 5000 samples)

Usage:
    # Single benchmark, single GPU:
    CUDA_VISIBLE_DEVICES=0 python bench_vqa_multi.py \
        --benchmark chartqa \
        --base-model Qwen/Qwen3.5-4B \
        --adapter-path athrael-soju/HydraQwen3.5-4B

    # All benchmarks, multi-GPU:
    python bench_vqa_multi.py \
        --benchmark all \
        --base-model Qwen/Qwen3.5-4B \
        --adapter-path athrael-soju/HydraQwen3.5-4B \
        --num-gpus 7

Metrics: ANLS (all benchmarks) + relaxed accuracy (ChartQA) + VQA
accuracy (TextVQA).
"""
import argparse
import json
import os
import subprocess
import sys
import time as _time
import numpy as np


# ── Benchmark configurations ──

BENCHMARKS = {
    "chartqa": {
        "dataset": "HuggingFaceM4/ChartQA",
        "config": None,
        "split": "test",
        "question_field": "query",
        "answer_field": "label",
        "image_field": "image",
    },
    "infovqa": {
        "dataset": "lmms-lab/DocVQA",
        "config": "InfographicVQA",
        "split": "validation",
        "question_field": "question",
        "answer_field": "answers",
        "image_field": "image",
    },
    "textvqa": {
        "dataset": "lmms-lab/textvqa",
        "config": None,
        "split": "validation",
        "question_field": "question",
        "answer_field": "answers",
        "image_field": "image",
    },
}


# ── Phase 1: Base model worker ──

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
benchmark = sys.argv[7]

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

from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
from PIL import Image
from datasets import load_dataset

BENCHMARKS = {
    "chartqa": {
        "dataset": "HuggingFaceM4/ChartQA", "config": None, "split": "test",
        "question_field": "query", "answer_field": "label", "image_field": "image",
    },
    "infovqa": {
        "dataset": "lmms-lab/DocVQA", "config": "InfographicVQA", "split": "validation",
        "question_field": "question", "answer_field": "answers", "image_field": "image",
    },
    "textvqa": {
        "dataset": "lmms-lab/textvqa", "config": None, "split": "validation",
        "question_field": "question", "answer_field": "answers", "image_field": "image",
    },
}

cfg = BENCHMARKS[benchmark]

print(f"[GPU {gpu_id}] Loading base model {base_model}...", flush=True)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
).cuda().eval()
proc = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)

samples = json.load(open(samples_file))

# Load dataset (lazy access — don't materialize all images into RAM)
ds_kwargs = {}
if cfg["config"]:
    ds = load_dataset(cfg["dataset"], cfg["config"], split=cfg["split"], **ds_kwargs)
else:
    ds = load_dataset(cfg["dataset"], split=cfg["split"], **ds_kwargs)

print(f"[GPU {gpu_id}] Processing {len(samples)} {benchmark} samples with base model...", flush=True)

results = []
errors = 0
for i, s in enumerate(samples):
    idx = s["idx"]
    try:
        row = ds[idx]
        image = row[cfg["image_field"]].convert("RGB")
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
    except Exception as e:
        errors += 1
        print(f"[GPU {gpu_id}] ERROR on sample {idx}: {e}", flush=True)
        torch.cuda.empty_cache()
        continue

    # Periodic save every 100 samples
    if (i + 1) % 100 == 0:
        json.dump(results, open(results_file, "w"), indent=2)

json.dump(results, open(results_file, "w"), indent=2)
print(f"[GPU {gpu_id}] DONE: {len(results)} base answers saved ({errors} errors)", flush=True)
'''


# ── Phase 2: Hydra worker ──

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
benchmark = sys.argv[8]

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

# Support both repo layout (../src/) and container layout (/root/)
for _p in [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"), "/root"]:
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from hydra import HydraQwen3_5
from PIL import Image
from datasets import load_dataset

BENCHMARKS = {
    "chartqa": {
        "dataset": "HuggingFaceM4/ChartQA", "config": None, "split": "test",
        "question_field": "query", "answer_field": "label", "image_field": "image",
    },
    "infovqa": {
        "dataset": "lmms-lab/DocVQA", "config": "InfographicVQA", "split": "validation",
        "question_field": "question", "answer_field": "answers", "image_field": "image",
    },
    "textvqa": {
        "dataset": "lmms-lab/textvqa", "config": None, "split": "validation",
        "question_field": "question", "answer_field": "answers", "image_field": "image",
    },
}

cfg = BENCHMARKS[benchmark]


# ── Metrics ──

def normalized_levenshtein(pred, gt):
    pred = pred.strip().lower()
    gt = gt.strip().lower()
    if len(pred) == 0 and len(gt) == 0:
        return 0.0
    return Levenshtein.distance(pred, gt) / max(len(pred), len(gt))


def anls_score(pred, answers):
    """ANLS: max over all acceptable answers. Score = 1 - NLD if NLD < 0.5, else 0."""
    scores = []
    for gt in answers:
        nld = normalized_levenshtein(pred, gt)
        scores.append(1.0 - nld if nld < 0.5 else 0.0)
    return max(scores) if scores else 0.0


def relaxed_accuracy(pred, answers):
    """ChartQA relaxed accuracy: exact match for text, 5% tolerance for numbers."""
    pred_clean = pred.strip().lower()
    for gt in answers:
        gt_clean = gt.strip().lower()
        if pred_clean == gt_clean:
            return 1.0
        try:
            pred_num = float(pred_clean.replace(",", "").replace("%", ""))
            gt_num = float(gt_clean.replace(",", "").replace("%", ""))
            if gt_num != 0 and abs(pred_num - gt_num) / abs(gt_num) <= 0.05:
                return 1.0
            if gt_num == 0 and abs(pred_num) <= 0.05:
                return 1.0
        except (ValueError, ZeroDivisionError):
            pass
    return 0.0


def vqa_accuracy(pred, answers):
    """TextVQA accuracy: min(matching_annotators / 3, 1)."""
    pred_clean = pred.strip().lower()
    matches = sum(1 for a in answers if a.strip().lower() == pred_clean)
    return min(matches / 3.0, 1.0)


print(f"[GPU {gpu_id}] Loading Hydra model...", flush=True)
hydra = HydraQwen3_5.from_pretrained(
    base_model=base_model,
    adapter_path=adapter_path,
)

samples = json.load(open(samples_file))

# Load dataset (lazy access — don't materialize all images into RAM)
ds_kwargs = {}
if cfg["config"]:
    ds = load_dataset(cfg["dataset"], cfg["config"], split=cfg["split"], **ds_kwargs)
else:
    ds = load_dataset(cfg["dataset"], split=cfg["split"], **ds_kwargs)

print(f"[GPU {gpu_id}] Processing {len(samples)} {benchmark} samples with Hydra...", flush=True)

results = []
errors = 0
for i, s in enumerate(samples):
    idx = s["idx"]
    try:
        row = ds[idx]
        image = row[cfg["image_field"]].convert("RGB")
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

        result = {
            "idx": idx,
            "question": question,
            "answers": answers,
            "base_answer": base_answer,
            "base_anls": base_anls,
            "hydra_answer": hydra_answer,
            "hydra_anls": hydra_anls,
            "hydra_time": round(hydra_time, 2),
        }

        # Benchmark-specific metrics
        if benchmark == "chartqa":
            result["hydra_relaxed_acc"] = relaxed_accuracy(hydra_answer, answers)
            result["base_relaxed_acc"] = relaxed_accuracy(base_answer, answers) if base_answer else -1.0
        elif benchmark == "textvqa":
            result["hydra_vqa_acc"] = vqa_accuracy(hydra_answer, answers)
            result["base_vqa_acc"] = vqa_accuracy(base_answer, answers) if base_answer else -1.0

        results.append(result)

        if (i + 1) % 10 == 0 or i == 0:
            avg_h = np.mean([r["hydra_anls"] for r in results])
            valid_base = [r["base_anls"] for r in results if r["base_anls"] >= 0]
            avg_b = np.mean(valid_base) if valid_base else 0
            print(f"[GPU {gpu_id}] {i+1}/{len(samples)}: "
                  f"Hydra={avg_h:.4f} Base={avg_b:.4f} "
                  f"delta={avg_h - avg_b:+.4f} ({hydra_time:.1f}s)", flush=True)
    except Exception as e:
        errors += 1
        print(f"[GPU {gpu_id}] ERROR on sample {idx}: {e}", flush=True)
        torch.cuda.empty_cache()
        continue

    # Periodic save every 100 samples
    if (i + 1) % 100 == 0:
        json.dump({"results": results}, open(results_file, "w"), indent=2)

if not results:
    print(f"[GPU {gpu_id}] FAILED: no results ({errors} errors)", flush=True)
    json.dump({"results": []}, open(results_file, "w"))
    sys.exit(1)

avg_h = float(np.mean([r["hydra_anls"] for r in results]))
valid_base = [r["base_anls"] for r in results if r["base_anls"] >= 0]
avg_b = float(np.mean(valid_base)) if valid_base else 0.0
exact_match = sum(
    1 for r in results
    if r.get("base_answer") and r["hydra_answer"].strip() == r["base_answer"].strip()
)

summary = {
    "hydra_anls": avg_h,
    "base_anls": avg_b,
    "delta": avg_h - avg_b,
    "exact_match": exact_match,
    "exact_match_rate": exact_match / len(results) if results else 0,
    "n_samples": len(results),
    "n_errors": errors,
    "temperature": temperature,
    "benchmark": benchmark,
}

# Benchmark-specific summary
if benchmark == "chartqa":
    summary["hydra_relaxed_acc"] = float(np.mean([r["hydra_relaxed_acc"] for r in results]))
    valid = [r["base_relaxed_acc"] for r in results if r["base_relaxed_acc"] >= 0]
    summary["base_relaxed_acc"] = float(np.mean(valid)) if valid else 0.0
elif benchmark == "textvqa":
    summary["hydra_vqa_acc"] = float(np.mean([r["hydra_vqa_acc"] for r in results]))
    valid = [r["base_vqa_acc"] for r in results if r["base_vqa_acc"] >= 0]
    summary["base_vqa_acc"] = float(np.mean(valid)) if valid else 0.0

summary["results"] = results

print(f"\n[GPU {gpu_id}] DONE: Hydra={avg_h:.4f} Base={avg_b:.4f} "
      f"delta={avg_h - avg_b:+.4f} exact_match={exact_match}/{len(results)} "
      f"({errors} errors)", flush=True)

json.dump(summary, open(results_file, "w"), indent=2)
'''


def _ts():
    """Timestamp prefix for log lines."""
    return _time.strftime("[%H:%M:%S]")


def wait_with_progress(procs, phase_name, poll_interval=30):
    """Wait for worker subprocesses, printing progress every poll_interval seconds.

    Args:
        procs: list of (Popen, gpu_id, log_file) tuples
        phase_name: label for log output (e.g. "Phase 1 base/chartqa")
        poll_interval: seconds between progress checks
    """
    remaining = list(procs)
    start = _time.time()
    while remaining:
        _time.sleep(min(poll_interval, 5))
        still_running = []
        for p, gpu_id, log_file in remaining:
            ret = p.poll()
            if ret is not None:
                status = "OK" if ret == 0 else f"FAILED (rc={ret})"
                print(f"{_ts()} {phase_name} GPU {gpu_id}: {status}", flush=True)
            else:
                still_running.append((p, gpu_id, log_file))
        remaining = still_running
        if remaining and (_time.time() - start) >= poll_interval:
            # Print last progress line from each running worker
            elapsed = _time.time() - start
            print(f"{_ts()} {phase_name} [{elapsed:.0f}s elapsed, "
                  f"{len(remaining)} GPUs still running]", flush=True)
            for p, gpu_id, log_file in remaining:
                try:
                    with open(log_file, "r") as f:
                        lines = f.readlines()
                        # Find last progress line (contains /)
                        for line in reversed(lines):
                            line = line.strip()
                            if "/" in line and "GPU" in line:
                                print(f"    {line}", flush=True)
                                break
                except (FileNotFoundError, IOError):
                    pass
            start = _time.time()  # reset timer for next report


def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-benchmark VQA: Base Qwen3.5 vs Hydra (LoRA off)")
    p.add_argument("--benchmark", required=True,
                   choices=list(BENCHMARKS.keys()) + ["all"],
                   help="Benchmark to evaluate (or 'all')")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-path", default="athrael-soju/HydraQwen3.5-4B")
    p.add_argument("--output-dir", default="/tmp/vqa_multi_results")
    p.add_argument("--max-samples", type=int, default=0,
                   help="Limit samples (0 = all)")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--gpu-offset", type=int, default=0)
    p.add_argument("--skip-base", action="store_true",
                   help="Skip Phase 1 if base answers already exist")
    return p.parse_args()


def run_benchmark(benchmark, args):
    """Run a single benchmark evaluation."""
    cfg = BENCHMARKS[benchmark]
    bench_dir = os.path.join(args.output_dir, benchmark)
    os.makedirs(bench_dir, exist_ok=True)

    # ── Prepare samples ──
    print(f"\nLoading {benchmark} dataset...", flush=True)
    from datasets import load_dataset

    ds_kwargs = {}
    if cfg["config"]:
        ds = load_dataset(cfg["dataset"], cfg["config"], split=cfg["split"], **ds_kwargs)
    else:
        ds = load_dataset(cfg["dataset"], split=cfg["split"], **ds_kwargs)

    n = len(ds) if args.max_samples <= 0 else min(args.max_samples, len(ds))

    samples = []
    for i in range(n):
        row = ds[i]
        raw_answers = row[cfg["answer_field"]]
        if isinstance(raw_answers, str):
            answers = [raw_answers]
        elif isinstance(raw_answers, list):
            answers = raw_answers
        else:
            answers = [str(raw_answers)]
        samples.append({
            "idx": i,
            "question": row[cfg["question_field"]],
            "answers": answers,
        })
    print(f"Prepared {len(samples)} {benchmark} samples", flush=True)

    gpu_ids = [args.gpu_offset + i for i in range(args.num_gpus)]
    chunks = [[] for _ in range(args.num_gpus)]
    for i, s in enumerate(samples):
        chunks[i % args.num_gpus].append(s)

    # ══════════════════════════════════════════════════════
    # Phase 1: Base model answers
    # ══════════════════════════════════════════════════════
    merged_base_file = os.path.join(bench_dir, "base_answers.json")

    if os.path.exists(merged_base_file) and (args.skip_base or args.benchmark == "all"):
        print(f"Skipping Phase 1 — loading from {merged_base_file}", flush=True)
        print(f"  (use --no-skip-base to force re-run)", flush=True)
    else:
        print(f"\n{'='*60}")
        print(f"PHASE 1: {benchmark} base model ({len(samples)} samples, {args.num_gpus} GPUs)")
        print(f"{'='*60}\n")

        base_worker = os.path.join(bench_dir, "base_worker.py")
        with open(base_worker, "w") as f:
            f.write(BASE_WORKER_SCRIPT)

        procs = []
        base_results_files = []
        for i, gpu_id in enumerate(gpu_ids):
            if not chunks[i]:
                continue
            chunk_file = os.path.join(bench_dir, f"base_chunk_{gpu_id}.json")
            result_file = os.path.join(bench_dir, f"base_result_{gpu_id}.json")
            log_file = os.path.join(bench_dir, f"base_log_{gpu_id}.txt")
            base_results_files.append(result_file)
            with open(chunk_file, "w") as f:
                json.dump(chunks[i], f)
            with open(log_file, "w") as lf:
                p = subprocess.Popen(
                    [sys.executable, base_worker, str(gpu_id), chunk_file,
                     result_file, args.base_model, str(args.temperature),
                     str(args.max_new_tokens), benchmark],
                    stdout=lf, stderr=subprocess.STDOUT,
                )
            procs.append((p, gpu_id, log_file))
            print(f"  GPU {gpu_id}: {len(chunks[i])} samples (PID {p.pid})", flush=True)

        wait_with_progress(procs, f"Phase1/{benchmark}")

        all_base = []
        for rf in base_results_files:
            if os.path.exists(rf):
                all_base.extend(json.load(open(rf)))
        with open(merged_base_file, "w") as f:
            json.dump(all_base, f, indent=2)
        print(f"Phase 1 done: {len(all_base)} base answers saved", flush=True)

    # ══════════════════════════════════════════════════════
    # Phase 2: Hydra answers
    # ══════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"PHASE 2: {benchmark} Hydra ({len(samples)} samples, {args.num_gpus} GPUs)")
    print(f"{'='*60}\n")

    base_answers = json.load(open(merged_base_file))
    base_map = {r["idx"]: r.get("base_answer", "") for r in base_answers}

    hydra_chunks = [[] for _ in range(args.num_gpus)]
    for i, s in enumerate(samples):
        s_with_base = {**s, "base_answer": base_map.get(s["idx"], "")}
        hydra_chunks[i % args.num_gpus].append(s_with_base)

    hydra_worker = os.path.join(bench_dir, "hydra_worker.py")
    with open(hydra_worker, "w") as f:
        f.write(HYDRA_WORKER_SCRIPT)

    procs = []
    hydra_results_files = []
    for i, gpu_id in enumerate(gpu_ids):
        if not hydra_chunks[i]:
            continue
        chunk_file = os.path.join(bench_dir, f"hydra_chunk_{gpu_id}.json")
        result_file = os.path.join(bench_dir, f"hydra_result_{gpu_id}.json")
        log_file = os.path.join(bench_dir, f"hydra_log_{gpu_id}.txt")
        hydra_results_files.append(result_file)
        with open(chunk_file, "w") as f:
            json.dump(hydra_chunks[i], f)
        with open(log_file, "w") as lf:
            p = subprocess.Popen(
                [sys.executable, hydra_worker, str(gpu_id), chunk_file,
                 result_file, args.adapter_path, args.base_model,
                 str(args.temperature), str(args.max_new_tokens), benchmark],
                stdout=lf, stderr=subprocess.STDOUT,
            )
        procs.append((p, gpu_id, log_file))
        print(f"  GPU {gpu_id}: {len(hydra_chunks[i])} samples (PID {p.pid})", flush=True)

    wait_with_progress(procs, f"Phase2/{benchmark}")

    # ══════════════════════════════════════════════════════
    # Aggregate and report
    # ══════════════════════════════════════════════════════
    all_results = []
    for rf in hydra_results_files:
        if os.path.exists(rf):
            data = json.load(open(rf))
            all_results.extend(data.get("results", []))

    if not all_results:
        print(f"ERROR: No results for {benchmark}", flush=True)
        return None

    hydra_scores = [r["hydra_anls"] for r in all_results]
    base_scores = [r["base_anls"] for r in all_results if r["base_anls"] >= 0]
    exact_matches = sum(
        1 for r in all_results
        if r.get("base_answer") and r["hydra_answer"].strip() == r["base_answer"].strip()
    )

    avg_hydra = float(np.mean(hydra_scores))
    avg_base = float(np.mean(base_scores)) if base_scores else 0
    delta = avg_hydra - avg_base

    per_sample_deltas = [
        r["hydra_anls"] - r["base_anls"]
        for r in all_results if r["base_anls"] >= 0
    ]

    # 95% CI via bootstrap
    ci_lo, ci_hi = None, None
    if per_sample_deltas:
        rng = np.random.default_rng(42)
        deltas_arr = np.array(per_sample_deltas)
        boot_means = [
            float(np.mean(rng.choice(deltas_arr, size=len(deltas_arr), replace=True)))
            for _ in range(10000)
        ]
        ci_lo = float(np.percentile(boot_means, 2.5))
        ci_hi = float(np.percentile(boot_means, 97.5))

    print(f"\n{'='*60}")
    print(f"  {benchmark.upper()} GENERATION EQUIVALENCE RESULTS")
    print(f"  {len(all_results)} samples, temperature={args.temperature}")
    print(f"{'='*60}")
    print(f"")
    print(f"  Base Qwen3.5-VL ANLS:  {avg_base:.4f}")
    print(f"  Hydra (LoRA off) ANLS: {avg_hydra:.4f}")
    print(f"  Delta:                 {delta:+.4f}")
    if ci_lo is not None:
        print(f"  95% CI:                [{ci_lo:+.4f}, {ci_hi:+.4f}]")
    print(f"")
    print(f"  Exact string match:    {exact_matches}/{len(all_results)} "
          f"({100*exact_matches/len(all_results):.1f}%)")

    # Benchmark-specific metrics
    if benchmark == "chartqa":
        h_ra = float(np.mean([r["hydra_relaxed_acc"] for r in all_results]))
        b_vals = [r["base_relaxed_acc"] for r in all_results if r["base_relaxed_acc"] >= 0]
        b_ra = float(np.mean(b_vals)) if b_vals else 0
        print(f"")
        print(f"  ChartQA Relaxed Accuracy:")
        print(f"    Base:  {b_ra:.4f}")
        print(f"    Hydra: {h_ra:.4f}")
        print(f"    Delta: {h_ra - b_ra:+.4f}")
    elif benchmark == "textvqa":
        h_va = float(np.mean([r["hydra_vqa_acc"] for r in all_results]))
        b_vals = [r["base_vqa_acc"] for r in all_results if r["base_vqa_acc"] >= 0]
        b_va = float(np.mean(b_vals)) if b_vals else 0
        print(f"")
        print(f"  TextVQA Accuracy:")
        print(f"    Base:  {b_va:.4f}")
        print(f"    Hydra: {h_va:.4f}")
        print(f"    Delta: {h_va - b_va:+.4f}")

    print(f"{'='*60}")

    # Save report
    report = {
        "benchmark": benchmark,
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "n_samples": len(all_results),
        "temperature": args.temperature,
        "base_anls": avg_base,
        "hydra_anls": avg_hydra,
        "delta": delta,
        "ci_95": [ci_lo, ci_hi] if ci_lo is not None else None,
        "exact_match": exact_matches,
        "exact_match_rate": exact_matches / len(all_results),
    }
    if benchmark == "chartqa":
        report["hydra_relaxed_acc"] = h_ra
        report["base_relaxed_acc"] = b_ra
    elif benchmark == "textvqa":
        report["hydra_vqa_acc"] = h_va
        report["base_vqa_acc"] = b_va
    report["results"] = all_results

    report_path = os.path.join(bench_dir, f"{benchmark}_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to {report_path}", flush=True)

    return report


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.benchmark == "all":
        benchmarks = list(BENCHMARKS.keys())
    else:
        benchmarks = [args.benchmark]

    all_reports = {}
    for bench in benchmarks:
        print(f"\n{_ts()} {'='*60}")
        print(f"{_ts()} Starting benchmark: {bench}")
        print(f"{_ts()} {'='*60}")
        report = run_benchmark(bench, args)
        if report:
            all_reports[bench] = {
                k: v for k, v in report.items() if k != "results"
            }

    # Print combined summary
    if len(all_reports) > 1:
        print(f"\n{'='*60}")
        print(f"  COMBINED SUMMARY")
        print(f"{'='*60}")
        print(f"")
        print(f"  {'Benchmark':<12} {'n':>6} {'Base ANLS':>10} {'Hydra ANLS':>11} "
              f"{'Delta':>8} {'Match%':>7}")
        print(f"  {'-'*12} {'-'*6} {'-'*10} {'-'*11} {'-'*8} {'-'*7}")
        for bench, r in all_reports.items():
            print(f"  {bench:<12} {r['n_samples']:>6} {r['base_anls']:>10.4f} "
                  f"{r['hydra_anls']:>11.4f} {r['delta']:>+8.4f} "
                  f"{r['exact_match_rate']*100:>6.1f}%")
        print(f"{'='*60}")

        summary_path = os.path.join(args.output_dir, "combined_summary.json")
        with open(summary_path, "w") as f:
            json.dump(all_reports, f, indent=2)
        print(f"\nCombined summary saved to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
