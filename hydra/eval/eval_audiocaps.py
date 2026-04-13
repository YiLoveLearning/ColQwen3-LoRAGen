"""AudioCaps retrieval eval: text query → audio document retrieval.

Embeds AudioCaps test set audios via process_audios(), embeds captions
via process_queries(), computes MaxSim, reports R@1/R@5/R@10.

Usage:
    CUDA_VISIBLE_DEVICES=0 python eval_audiocaps.py
    CUDA_VISIBLE_DEVICES=0 python eval_audiocaps.py --max-samples 500
"""

import argparse
import json
import os
import torch
import numpy as np
from pathlib import Path

from colpali_engine.models import ColQwen2_5Omni, ColQwen2_5OmniProcessor


def patch_bidirectional(model):
    for layer in model.model.layers:
        _orig = layer.forward
        def make_bidir(orig):
            def bidir(hidden_states, position_embeddings=None, attention_mask=None, **kw):
                if attention_mask is not None and attention_mask.ndim == 4 and attention_mask.dtype.is_floating_point:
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


def maxsim_batch(query_embs, doc_embs):
    """Compute MaxSim scores between all queries and all docs."""
    # query_embs: list of [1, M, D], doc_embs: list of [1, N, D]
    n_queries = len(query_embs)
    n_docs = len(doc_embs)
    scores = np.zeros((n_queries, n_docs))
    for qi in range(n_queries):
        q = query_embs[qi]  # [1, M, D]
        for di in range(n_docs):
            d = doc_embs[di]  # [1, N, D]
            sim = torch.einsum("bmd,bnd->bmn", q, d)
            scores[qi, di] = sim.max(dim=-1).values.sum(dim=-1).item()
    return scores


def compute_recall(scores, k_values=[1, 5, 10]):
    """Compute Recall@K assuming diagonal is ground truth (query i matches doc i)."""
    n = scores.shape[0]
    recalls = {}
    for k in k_values:
        correct = 0
        for i in range(n):
            topk = np.argsort(-scores[i])[:k]
            if i in topk:
                correct += 1
        recalls[f"R@{k}"] = correct / n
    # MRR
    mrr = 0
    for i in range(n):
        rank = np.where(np.argsort(-scores[i]) == i)[0][0] + 1
        mrr += 1.0 / rank
    recalls["MRR"] = mrr / n
    return recalls


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="vidore/colqwen-omni-v0.1")
    p.add_argument("--max-samples", type=int, default=1000)
    p.add_argument("--output-dir", default="/tmp/hydra_omni_eval")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print("Loading model...", flush=True)
    model = ColQwen2_5Omni.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map="cuda",
        ignore_mismatched_sizes=True,
    ).eval()
    processor = ColQwen2_5OmniProcessor.from_pretrained(args.model)
    patch_bidirectional(model)

    # Load AudioCaps test set
    print("Loading AudioCaps...", flush=True)
    from datasets import load_dataset, Audio
    ds = load_dataset("OpenSound/AudioCaps", split="test")
    ds = ds.cast_column("audio", Audio(sampling_rate=16000))

    # Sample
    rng = np.random.RandomState(args.seed)
    n = min(args.max_samples, len(ds))
    indices = rng.choice(len(ds), size=n, replace=False)
    indices.sort()
    print(f"Evaluating {n} samples from AudioCaps test ({len(ds)} total)", flush=True)

    # Extract audio arrays and captions
    audios = []
    captions = []
    skipped = 0
    for idx in indices:
        sample = ds[int(idx)]
        caption = sample.get("caption", "")
        if not caption:
            skipped += 1
            continue
        audio = sample.get("audio")
        if audio is None:
            skipped += 1
            continue
        # Handle AudioDecoder objects (torchcodec) and dicts
        try:
            if isinstance(audio, dict) and "array" in audio:
                arr = audio["array"]
            elif hasattr(audio, 'get_all_samples'):
                # torchcodec AudioDecoder
                arr = audio.get_all_samples().data.numpy()
            elif hasattr(audio, 'numpy'):
                arr = audio.numpy()
            else:
                arr = np.array(audio)
        except Exception:
            skipped += 1
            continue
        if isinstance(arr, np.ndarray) and arr.size > 16000:  # >1s (Whisper needs ~1s min)
            if arr.ndim > 1:
                arr = arr.mean(axis=0)  # stereo (2, N) → mono (N,)
            audios.append(arr.astype(np.float32))
            captions.append(caption)

    print(f"Valid pairs: {len(audios)} (skipped {skipped})", flush=True)

    # Embed audios
    print("Embedding audios...", flush=True)
    audio_embs = []
    for i, audio in enumerate(audios):
        batch = processor.process_audios([audio])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model(**{k: v.to("cuda") for k, v in batch.items()})
        audio_embs.append(emb.cpu())
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(audios)}", flush=True)

    # Embed captions as queries
    print("Embedding queries...", flush=True)
    query_embs = []
    for i, caption in enumerate(captions):
        batch = processor.process_queries([caption])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model(**{k: v.to("cuda") for k, v in batch.items()})
        query_embs.append(emb.cpu())
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(captions)}", flush=True)

    # Compute MaxSim scores
    print("Computing MaxSim scores...", flush=True)
    scores = maxsim_batch(query_embs, audio_embs)

    # Compute recall
    recalls = compute_recall(scores)

    print(f"\n{'='*60}", flush=True)
    print(f"AudioCaps Retrieval (n={len(audios)})", flush=True)
    print(f"{'='*60}", flush=True)
    for k, v in recalls.items():
        print(f"  {k}: {v:.4f}", flush=True)

    # Save
    results = {
        "benchmark": "AudioCaps",
        "model": args.model,
        "n_samples": len(audios),
        **recalls,
    }
    out_path = Path(args.output_dir) / "audiocaps_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)
