"""Evaluate generation equivalence: LoRA OFF vs base Qwen2.5-Omni.

Proves the retrieval adapter doesn't degrade text generation when toggled off.
Runs DocVQA ANLS comparison between:
  - Base model (Qwen2.5-Omni-3B-Instruct, no adapter)
  - Hydra model (vidore/colqwen-omni-v0.1 with LoRA OFF)

If ANLS delta ≈ 0, generation is preserved → Hydra dual-head works.

Usage:
    CUDA_VISIBLE_DEVICES=0 python eval_generation.py --num-samples 200
    CUDA_VISIBLE_DEVICES=0 python eval_generation.py --num-samples 5000
"""

import argparse
import json
import os
import torch
import numpy as np
from pathlib import Path

from hydra_omni import HydraQwenOmni


def compute_anls(prediction: str, ground_truth: str, threshold: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (ANLS).

    Uses the standard DocVQA ANLS: NLS = 1 - edit_distance / max(len(pred), len(gt)),
    but first extracts the best-matching substring from the prediction when the
    prediction is much longer than the ground truth (sentence-form answers).
    """
    from Levenshtein import distance as lev_distance
    pred = prediction.strip().lower()
    gt = ground_truth.strip().lower()
    if not gt:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0

    # Direct containment check
    if gt in pred:
        return 1.0

    # Standard ANLS on full strings
    dist = lev_distance(pred, gt)
    max_len = max(len(pred), len(gt))
    nls = 1.0 - dist / max_len
    if nls >= threshold:
        return nls

    # If prediction is much longer, try sliding window over prediction
    # to find the best-matching substring (handles sentence-form answers)
    if len(pred) > len(gt) * 2:
        best_nls = 0.0
        window = len(gt)
        for i in range(len(pred) - window + 1):
            substr = pred[i:i + window]
            d = lev_distance(substr, gt)
            s = 1.0 - d / window
            if s > best_nls:
                best_nls = s
        if best_nls >= threshold:
            return best_nls

    return nls if nls >= threshold else 0.0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", default="vidore/colqwen-omni-v0.1")
    p.add_argument("--original-model", default="Qwen/Qwen2.5-Omni-3B")
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--output-dir", default="/tmp/hydra_omni_eval")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load DocVQA test set
    print("Loading DocVQA...")
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation")

    # Sample
    rng = np.random.RandomState(args.seed)
    indices = rng.choice(len(ds), size=min(args.num_samples, len(ds)), replace=False)
    indices.sort()
    print(f"Evaluating {len(indices)} samples")

    # Load Hydra model (vidore model + lm_head for generation)
    print(f"\nLoading HydraQwenOmni from {args.base_model}...")
    hydra = HydraQwenOmni.from_pretrained(
        base_model=args.base_model,
        adapter_path=None,  # no additional adapter — use vidore's weights directly
        original_model=args.original_model,
    )

    # Also load base model for comparison
    print(f"\nLoading base model {args.original_model} for comparison...")
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration, AutoProcessor
    base_model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.original_model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    base_processor = AutoProcessor.from_pretrained(args.original_model)

    # Evaluate
    results = []
    for count, idx in enumerate(indices):
        sample = ds[int(idx)]
        image = sample["image"].convert("RGB")
        question = sample["question"]
        raw_answers = sample.get("answers") or sample.get("answer") or []
        answers = raw_answers if isinstance(raw_answers, list) else [raw_answers]
        answers = [a for a in answers if a is not None and str(a).strip()]
        if not answers:
            continue

        # Hydra generation (LoRA OFF)
        hydra_answer = hydra.generate(image, question, temperature=0, max_new_tokens=128)

        # Base model generation
        msgs = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question},
        ]}]
        txt = base_processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = base_processor(text=[txt], images=[image], return_tensors="pt", padding=True)
        inp = {k: v.to("cuda") for k, v in inp.items()}
        with torch.no_grad():
            gen = base_model.generate(**inp, max_new_tokens=128, do_sample=False)
        base_answer = base_processor.tokenizer.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)

        # ANLS
        hydra_anls = max(compute_anls(hydra_answer, gt) for gt in answers)
        base_anls = max(compute_anls(base_answer, gt) for gt in answers)

        results.append({
            "idx": int(idx),
            "question": question,
            "ground_truth": answers,
            "hydra_answer": hydra_answer,
            "base_answer": base_answer,
            "hydra_anls": hydra_anls,
            "base_anls": base_anls,
        })

        if (count + 1) % 10 == 0:
            h_avg = np.mean([r["hydra_anls"] for r in results])
            b_avg = np.mean([r["base_anls"] for r in results])
            print(f"  [{count+1}/{len(indices)}] hydra_anls={h_avg:.4f} base_anls={b_avg:.4f} delta={h_avg-b_avg:+.4f}")

    # Final report
    hydra_avg = np.mean([r["hydra_anls"] for r in results])
    base_avg = np.mean([r["base_anls"] for r in results])
    delta = hydra_avg - base_avg
    exact_match = np.mean([r["hydra_answer"].strip() == r["base_answer"].strip() for r in results])

    report = {
        "model": args.base_model,
        "original": args.original_model,
        "num_samples": len(results),
        "hydra_anls": float(hydra_avg),
        "base_anls": float(base_avg),
        "delta": float(delta),
        "exact_match_pct": float(exact_match * 100),
    }

    print(f"\n{'='*60}")
    print(f"Generation Equivalence — DocVQA (n={len(results)})")
    print(f"{'='*60}")
    print(f"  Base ANLS:  {base_avg:.4f}")
    print(f"  Hydra ANLS: {hydra_avg:.4f}")
    print(f"  Delta:      {delta:+.4f}")
    print(f"  Exact match: {exact_match*100:.1f}%")
    print(f"{'='*60}")

    results_path = out_dir / "generation_equivalence.json"
    with open(results_path, "w") as f:
        json.dump({"report": report, "samples": results}, f, indent=2)
    print(f"Saved to {results_path}")
