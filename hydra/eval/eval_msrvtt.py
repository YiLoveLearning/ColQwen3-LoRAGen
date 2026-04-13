"""MSR-VTT retrieval eval: text query → video document retrieval.

Embeds MSR-VTT test videos via process_videos(), embeds captions
via process_queries(), computes MaxSim, reports R@1/R@5/R@10.

Uses the standard 1K-A test split.

Usage:
    CUDA_VISIBLE_DEVICES=0 python eval_msrvtt.py
    CUDA_VISIBLE_DEVICES=0 python eval_msrvtt.py --max-samples 200
"""

import argparse
import json
import os
import torch
import numpy as np
import tempfile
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
    n_queries = len(query_embs)
    n_docs = len(doc_embs)
    scores = np.zeros((n_queries, n_docs))
    for qi in range(n_queries):
        q = query_embs[qi]
        for di in range(n_docs):
            d = doc_embs[di]
            sim = torch.einsum("bmd,bnd->bmn", q, d)
            scores[qi, di] = sim.max(dim=-1).values.sum(dim=-1).item()
    return scores


def compute_recall(scores, k_values=[1, 5, 10]):
    n = scores.shape[0]
    recalls = {}
    for k in k_values:
        correct = 0
        for i in range(n):
            topk = np.argsort(-scores[i])[:k]
            if i in topk:
                correct += 1
        recalls[f"R@{k}"] = correct / n
    mrr = 0
    for i in range(n):
        rank = np.where(np.argsort(-scores[i]) == i)[0][0] + 1
        mrr += 1.0 / rank
    recalls["MRR"] = mrr / n
    return recalls


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="vidore/colqwen-omni-v0.1")
    p.add_argument("--max-samples", type=int, default=200)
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

    # Load MSR-VTT
    print("Loading MSR-VTT...", flush=True)
    from datasets import load_dataset
    ds = load_dataset("friedrichor/MSR-VTT", "test_1k", split="test")

    # Sample
    rng = np.random.RandomState(args.seed)
    n = min(args.max_samples, len(ds))
    indices = rng.choice(len(ds), size=n, replace=False)
    indices.sort()
    print(f"Evaluating {n} samples from MSR-VTT test ({len(ds)} total)", flush=True)

    # Extract videos and captions
    videos = []
    captions = []
    skipped = 0
    tmpdir = tempfile.mkdtemp(prefix="msrvtt_")

    for idx in indices:
        sample = ds[int(idx)]
        caption = sample.get("caption", "")
        video = sample.get("video")

        if not caption or video is None:
            skipped += 1
            continue

        # Save video to temp file if it's bytes/path
        if isinstance(video, dict) and "path" in video:
            vpath = video["path"]
        elif isinstance(video, str):
            vpath = video
        elif isinstance(video, bytes):
            vpath = os.path.join(tmpdir, f"video_{idx}.mp4")
            with open(vpath, "wb") as f:
                f.write(video)
        else:
            # datasets may return a dict with bytes
            try:
                vpath = os.path.join(tmpdir, f"video_{idx}.mp4")
                with open(vpath, "wb") as f:
                    f.write(video["bytes"])
            except (TypeError, KeyError):
                skipped += 1
                continue

        if not os.path.exists(vpath):
            skipped += 1
            continue

        videos.append(vpath)
        captions.append(caption)

    print(f"Valid pairs: {len(videos)} (skipped {skipped})", flush=True)

    # Embed videos
    print("Embedding videos...", flush=True)
    video_embs = []
    failed = 0
    for i, vpath in enumerate(videos):
        try:
            batch = processor.process_videos([vpath])
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = model(**{k: v.to("cuda") for k, v in batch.items()})
            video_embs.append(emb.cpu())
        except Exception as e:
            print(f"  Video {i} failed: {e}", flush=True)
            video_embs.append(None)
            failed += 1
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(videos)} (failed: {failed})", flush=True)

    # Filter out failed
    valid = [(i, v, c) for i, (v, c) in enumerate(zip(video_embs, captions)) if v is not None]
    video_embs = [v for _, v, _ in valid]
    captions = [c for _, _, c in valid]
    print(f"Successfully embedded: {len(video_embs)} videos", flush=True)

    # Embed captions
    print("Embedding queries...", flush=True)
    query_embs = []
    for i, caption in enumerate(captions):
        batch = processor.process_queries([caption])
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = model(**{k: v.to("cuda") for k, v in batch.items()})
        query_embs.append(emb.cpu())
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(captions)}", flush=True)

    # Compute scores
    print("Computing MaxSim scores...", flush=True)
    scores = maxsim_batch(query_embs, video_embs)
    recalls = compute_recall(scores)

    print(f"\n{'='*60}", flush=True)
    print(f"MSR-VTT Retrieval (n={len(video_embs)})", flush=True)
    print(f"{'='*60}", flush=True)
    for k, v in recalls.items():
        print(f"  {k}: {v:.4f}", flush=True)

    results = {
        "benchmark": "MSR-VTT",
        "model": args.model,
        "n_samples": len(video_embs),
        **recalls,
    }
    out_path = Path(args.output_dir) / "msrvtt_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)
