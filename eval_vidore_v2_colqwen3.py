#!/usr/bin/env python3
"""
Evaluate local ColQwen3-style model on ViDoRe V2 datasets and report nDCG@5.

This script uses vidore-benchmark evaluators with a custom retriever wrapper so
that locally merged ColQwen3 checkpoints can be evaluated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import huggingface_hub
import torch
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from peft import PeftModel
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor

from processing_colqwen3 import ColQwen3Processor
from train_colqwen3_lora_ddp import install_retrieval_head_and_forward, patch_bidirectional_attention
from vidore_benchmark.evaluation.vidore_evaluators.vidore_evaluator_beir import ViDoReEvaluatorBEIR
from vidore_benchmark.retrievers.base_vision_retriever import BaseVisionRetriever
from vidore_benchmark.utils.data_utils import ListDataset


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class LocalColQwen3Retriever(BaseVisionRetriever):
    """
    Minimal retriever wrapper for local ColQwen3 checkpoints.
    """

    def __init__(
        self,
        model_path: str,
        base_model_path: Optional[str] = None,
        adapter_path: Optional[str] = None,
        device: str = "auto",
        num_workers: int = 0,
        max_num_visual_tokens: int = 1280,
        attn_impl: str = "sdpa",
        embed_dim: int = 320,
        retrieval_head_name: str = "custom_text_proj",
        enable_bidirectional_attention: bool = True,
    ):
        super().__init__(use_visual_embedding=True)
        self.device = resolve_device(device)
        self.num_workers = num_workers

        if adapter_path is not None:
            base = base_model_path or model_path
            model = AutoModelForImageTextToText.from_pretrained(
                base,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
                device_map=None,
                attn_implementation=attn_impl,
            )
            install_retrieval_head_and_forward(
                model=model,
                embed_dim=embed_dim,
                retrieval_head_name=retrieval_head_name,
            )
            if enable_bidirectional_attention:
                patched = patch_bidirectional_attention(model)
                print(f"[eval] patched bidirectional full_attention layers: {patched}")
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
            self.model = model.to(self.device).eval()
        else:
            self.model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
                device_map=self.device,
                attn_implementation=attn_impl,
            ).eval()
        # Prefer explicit ColQwen3Processor to avoid AutoProcessor resolving to tokenizer-only objects.
        try:
            self.processor = ColQwen3Processor.from_pretrained(
                base_model_path or model_path,
                trust_remote_code=True,
                max_num_visual_tokens=max_num_visual_tokens,
            )
        except Exception:
            self.processor = AutoProcessor.from_pretrained(
                base_model_path or model_path,
                trust_remote_code=True,
                max_num_visual_tokens=max_num_visual_tokens,
            )

        required_methods = ("process_texts", "process_images", "score_multi_vector")
        missing = [m for m in required_methods if not hasattr(self.processor, m)]
        if missing:
            raise RuntimeError(
                f"Loaded processor is incompatible (missing methods: {missing}). "
                f"Please verify `{model_path}` contains a valid ColQwen3 processor config/code."
            )

    def process_images(self, images: List[Image.Image], **kwargs):
        batch = self.processor.process_images(images=images)
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    def process_queries(self, queries: List[str], **kwargs):
        # ColQwen3 processor uses process_texts() for query side.
        batch = self.processor.process_texts(texts=queries)
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    def _to_embeddings(self, model_output: Union[torch.Tensor, object]) -> torch.Tensor:
        if isinstance(model_output, torch.Tensor):
            return model_output
        if hasattr(model_output, "embeddings"):
            return model_output.embeddings
        raise RuntimeError("Unexpected model output format: cannot find embeddings.")

    def forward_queries(self, queries: List[str], batch_size: int, **kwargs) -> List[torch.Tensor]:
        print(f"[queries] start forward: total={len(queries)}, batch_size={batch_size}")
        dataloader = DataLoader(
            dataset=ListDataset[str](queries),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.process_queries,
            num_workers=self.num_workers,
        )
        outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for batch_query in tqdm(dataloader, desc="Forward queries", leave=False):
                emb = self._to_embeddings(self.model(**batch_query)).to("cpu")
                outputs.extend(list(torch.unbind(emb)))
        print(f"[queries] done forward: embeddings={len(outputs)}")
        return outputs

    def forward_passages(self, passages: List[Image.Image], batch_size: int, **kwargs) -> List[torch.Tensor]:
        print(f"[passages] start forward: total={len(passages)}, batch_size={batch_size}")
        dataloader = DataLoader(
            dataset=ListDataset[Image.Image](passages),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=self.process_images,
            num_workers=self.num_workers,
        )
        outputs: List[torch.Tensor] = []
        with torch.no_grad():
            for batch_doc in tqdm(dataloader, desc="Forward passages", leave=False):
                emb = self._to_embeddings(self.model(**batch_doc)).to("cpu")
                outputs.extend(list(torch.unbind(emb)))
        print(f"[passages] done forward: embeddings={len(outputs)}")
        return outputs

    def get_scores(
        self,
        query_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        passage_embeddings: Union[torch.Tensor, List[torch.Tensor]],
        batch_size: Optional[int] = 128,
    ) -> torch.Tensor:
        if batch_size is None:
            raise ValueError("batch_size is required for score computation.")
        qn = len(query_embeddings) if isinstance(query_embeddings, list) else int(query_embeddings.shape[0])
        pn = len(passage_embeddings) if isinstance(passage_embeddings, list) else int(passage_embeddings.shape[0])
        print(f"[scoring] start: queries={qn}, passages={pn}, batch_size={batch_size}")
        return self.processor.score_multi_vector(
            query_embeddings,
            passage_embeddings,
            batch_size=batch_size,
            device="cpu",
        )


def get_collection_datasets(collection_id: str) -> List[str]:
    collection = huggingface_hub.get_collection(collection_id)
    return [it.item_id for it in collection.items]


def load_dataset_sources_from_file(path: Path) -> List[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: List[str] = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    if not out:
        raise ValueError(f"No dataset entries in {path}")
    return out


def discover_local_vidore_sources(root: Path) -> List[str]:
    if not root.exists():
        return []
    out: List[str] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "corpus").exists() and (child / "queries").exists() and (child / "qrels").exists():
            out.append(str(child.resolve()))
    return out


def load_beir_part(dataset_source: str, part_name: str, split: str) -> Dataset:
    source_path = Path(dataset_source)
    if source_path.exists():
        part_path = source_path / part_name
        if not part_path.exists():
            raise FileNotFoundError(f"Local source missing part `{part_name}`: {part_path}")
        obj = load_from_disk(str(part_path))
        if isinstance(obj, DatasetDict):
            if split in obj:
                return obj[split]
            # Fallback: choose first split when expected split key is absent.
            return obj[list(obj.keys())[0]]
        return obj
    return load_dataset(dataset_source, name=part_name, split=split)  # type: ignore[arg-type]


def evaluate_single_dataset(
    retriever: LocalColQwen3Retriever,
    dataset_source: str,
    split: str,
    batch_query: int,
    batch_passage: int,
    batch_score: int,
) -> Dict[str, Optional[float]]:
    print(f"[dataset] loading corpus split: {dataset_source} ({split})")
    ds = {
        "corpus": load_beir_part(dataset_source, part_name="corpus", split=split),
        "queries": None,
        "qrels": None,
    }
    print(f"[dataset] corpus loaded: rows={len(ds['corpus'])}")
    print(f"[dataset] loading queries split: {dataset_source} ({split})")
    ds["queries"] = load_beir_part(dataset_source, part_name="queries", split=split)
    print(f"[dataset] queries loaded: rows={len(ds['queries'])}")
    print(f"[dataset] loading qrels split: {dataset_source} ({split})")
    ds["qrels"] = load_beir_part(dataset_source, part_name="qrels", split=split)
    print(f"[dataset] qrels loaded: rows={len(ds['qrels'])}")

    # Keep explicit typing for evaluator contract.
    ds = {
        "corpus": ds["corpus"],
        "queries": ds["queries"],
        "qrels": ds["qrels"],
    }
    evaluator = ViDoReEvaluatorBEIR(retriever)
    print(f"[dataset] evaluating: {dataset_source}")
    metrics = evaluator.evaluate_dataset(
        ds=ds,
        ds_format="beir",
        batch_query=batch_query,
        batch_passage=batch_passage,
        batch_score=batch_score,
    )
    print(f"[dataset] done: {dataset_source}")
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate merged ColQwen3 on ViDoRe V2.")
    p.add_argument(
        "--model-path",
        default="./models/base_models/qwen3-vl-4b-instruct",
        help="Path to local retrieval/base model directory.",
    )
    p.add_argument(
        "--base-model-path",
        default="./models/base_models/qwen3-vl-4b-instruct",
        help="Base Qwen3-VL model path when evaluating adapter.",
    )
    p.add_argument(
        "--adapter-path",
        default="./outputs/stage1_base_retriever/adapter_latest",
        help="LoRA adapter path to mount on base model.",
    )
    p.add_argument(
        "--collection-id",
        default="vidore/vidore-benchmark-v2-67ae03e3924e85b36e7f53b0",
        help="HF collection id for ViDoRe V2 (skipped if --dataset-sources-file is set).",
    )
    p.add_argument(
        "--dataset-sources-file",
        default=None,
        help="Text file: one HF dataset repo id or local dataset path per line (# comments ok). "
        "Skips huggingface_hub.get_collection — fully offline if paths are local.",
    )
    p.add_argument(
        "--local-vidore-root",
        default="./data/vidore_v2",
        help="Local ViDoRe V2 root (expects subdirs with corpus/queries/qrels).",
    )
    p.add_argument("--split", default="test", help="Split to evaluate.")
    p.add_argument("--batch-query", type=int, default=64)
    p.add_argument("--batch-passage", type=int, default=4)
    p.add_argument("--batch-score", type=int, default=256)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-num-visual-tokens", type=int, default=1280)
    p.add_argument("--attn-impl", default="flash_attention_2", choices=["sdpa", "flash_attention_2", "eager"])
    p.add_argument("--embed-dim", type=int, default=320)
    p.add_argument("--retrieval-head-name", default="custom_text_proj")
    p.add_argument(
        "--enable-bidirectional-attention",
        type=int,
        default=0,
        choices=[0, 1],
        help="Default 0 to match your current stage1 (trained before Qwen3-VL bidir patch fix).",
    )
    p.add_argument("--output-json", default="./outputs/vidore_v2_colqwen3_metrics.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[eval] building retriever (base load + optional adapter)...", flush=True)
    retriever = LocalColQwen3Retriever(
        model_path=args.model_path,
        base_model_path=args.base_model_path,
        adapter_path=args.adapter_path,
        device=args.device,
        num_workers=args.num_workers,
        max_num_visual_tokens=args.max_num_visual_tokens,
        attn_impl=args.attn_impl,
        embed_dim=args.embed_dim,
        retrieval_head_name=args.retrieval_head_name,
        enable_bidirectional_attention=args.enable_bidirectional_attention == 1,
    )
    print("[eval] retriever ready.", flush=True)

    if args.dataset_sources_file:
        src_path = Path(args.dataset_sources_file).resolve()
        datasets = load_dataset_sources_from_file(src_path)
        print(f"[eval] dataset list from file: {src_path} ({len(datasets)} entries)", flush=True)
    else:
        local_root = Path(args.local_vidore_root).resolve()
        local_sources = discover_local_vidore_sources(local_root)
        if local_sources:
            datasets = local_sources
            print(f"[eval] local ViDoRe root: {local_root} ({len(datasets)} datasets)", flush=True)
        else:
            print(f"[eval] fetching HF collection: {args.collection_id} ...", flush=True)
            datasets = get_collection_datasets(args.collection_id)
            print(f"Collection: {args.collection_id}")
            print(f"Datasets: {len(datasets)}")

    all_metrics: Dict[str, Dict[str, Optional[float]]] = {}
    ndcg5_values: List[float] = []
    for ds_name in datasets:
        print(f"\n--- Evaluating {ds_name} ---")
        metrics = evaluate_single_dataset(
            retriever=retriever,
            dataset_source=ds_name,
            split=args.split,
            batch_query=args.batch_query,
            batch_passage=args.batch_passage,
            batch_score=args.batch_score,
        )
        all_metrics[ds_name] = metrics
        ndcg5 = metrics.get("ndcg_at_5")
        print(f"nDCG@5 = {ndcg5}")
        if ndcg5 is not None:
            ndcg5_values.append(float(ndcg5))

    summary = {
        "collection_id": None if args.dataset_sources_file else args.collection_id,
        "dataset_sources_file": str(Path(args.dataset_sources_file).resolve()) if args.dataset_sources_file else None,
        "model_path": str(Path(args.model_path).resolve()),
        "num_datasets": len(datasets),
        "mean_ndcg_at_5": (sum(ndcg5_values) / len(ndcg5_values)) if ndcg5_values else None,
        "metrics": all_metrics,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to: {out_path}")
    print(f"Mean nDCG@5: {summary['mean_ndcg_at_5']}")


if __name__ == "__main__":
    main()
