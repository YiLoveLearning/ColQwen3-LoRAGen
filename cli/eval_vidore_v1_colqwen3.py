#!/usr/bin/env python3
"""
Evaluate stage1 retriever on ViDoRe V1 datasets.

ViDoRe V1 subsets are usually flat `test` tables (query + positive image).
This script converts each subset into BEIR-style {corpus, queries, qrels}
and then reuses ViDoReEvaluatorBEIR for scoring (nDCG@5 etc.).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Set

from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from tqdm.auto import tqdm

from cli.eval_vidore_v2_colqwen3 import LocalColQwen3Retriever
from vidore_benchmark.evaluation.vidore_evaluators.vidore_evaluator_beir import ViDoReEvaluatorBEIR


DEFAULT_V1_IDS: List[str] = [
    "vidore/arxivqa_test_subsampled",
    "vidore/docvqa_test_subsampled",
    "vidore/shiftproject_test",
    "vidore/syntheticDocQA_artificial_intelligence_test",
    "vidore/syntheticDocQA_energy_test",
    "vidore/syntheticDocQA_government_reports_test",
    "vidore/syntheticDocQA_healthcare_industry_test",
    "vidore/tabfquad_test_subsampled",
    "vidore/tatdqa_test",
]


def load_sources_from_file(path: Path) -> List[str]:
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


def discover_local_v1_sources(root: Path) -> List[str]:
    if not root.exists():
        return []
    out: List[str] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "test").exists() or (child / "dataset_info.json").exists() or (child / "state.json").exists():
            out.append(str(child.resolve()))
    return out


def load_v1_test_dataset(dataset_source: str) -> Dataset:
    p = Path(dataset_source)
    if not p.exists():
        return load_dataset(dataset_source, split="test")  # type: ignore[arg-type]

    # local save_to_disk with nested test/
    nested_test = p / "test"
    if nested_test.exists():
        obj = load_from_disk(str(nested_test))
        if isinstance(obj, DatasetDict):
            if "test" in obj:
                return obj["test"]
            return obj[list(obj.keys())[0]]
        return obj

    obj = load_from_disk(str(p))
    if isinstance(obj, DatasetDict):
        if "test" in obj:
            return obj["test"]
        return obj[list(obj.keys())[0]]
    return obj


def build_beir_from_v1_test(ds: Dataset, source_name: str) -> Dict[str, Dataset]:
    required = {"query", "image", "image_filename"}
    miss = [c for c in required if c not in ds.column_names]
    if miss:
        raise ValueError(f"{source_name}: missing columns {miss}; got {ds.column_names}")

    corpus_rows: List[Dict] = []
    query_rows: List[Dict] = []
    qrels_rows: List[Dict] = []
    image_to_cid: Dict[str, int] = {}
    query_to_qid: Dict[str, int] = {}
    qid_to_cids: Dict[int, Set[int]] = {}

    # Build deduplicated corpus by image_filename.
    for row in tqdm(ds, desc=f"[v1->beir] build:{source_name}", leave=False):
        query = str(row.get("query", "")).strip()
        image = row.get("image")
        image_filename = str(row.get("image_filename", "")).strip()
        if (not query) or (image is None) or (not image_filename):
            continue

        if image_filename not in image_to_cid:
            cid = len(image_to_cid)
            image_to_cid[image_filename] = cid
            corpus_rows.append(
                {
                    "corpus-id": cid,
                    "image": image,
                    "doc-id": image_filename,
                }
            )

        cid = image_to_cid[image_filename]

        # Aggregate by query text so one query can have multiple relevant pages.
        if query not in query_to_qid:
            qid = len(query_rows)
            query_to_qid[query] = qid
            query_rows.append(
                {
                    "query-id": qid,
                    "query": query,
                    "language": "english",
                }
            )
            qid_to_cids[qid] = set()
        qid = query_to_qid[query]
        qid_to_cids[qid].add(cid)

    # Expand aggregated positives into BEIR qrels rows.
    for qid, cids in qid_to_cids.items():
        for cid in sorted(cids):
            qrels_rows.append(
                {
                    "query-id": qid,
                    "corpus-id": cid,
                    "score": 1,
                }
            )

    duplicated_query_count = sum(1 for cids in qid_to_cids.values() if len(cids) > 1)
    max_positive_per_query = max((len(cids) for cids in qid_to_cids.values()), default=0)
    print(
        f"[v1->beir] query aggregation: unique_queries={len(query_rows)}, "
        f"queries_with_multi_pos={duplicated_query_count}, "
        f"max_pos_per_query={max_positive_per_query}"
    )

    return {
        "corpus": Dataset.from_list(corpus_rows),
        "queries": Dataset.from_list(query_rows),
        "qrels": Dataset.from_list(qrels_rows),
    }


def evaluate_one(
    retriever: LocalColQwen3Retriever,
    dataset_source: str,
    split: str,
    batch_query: int,
    batch_passage: int,
    batch_score: int,
) -> Dict[str, Optional[float]]:
    if split != "test":
        raise ValueError("ViDoRe V1 flat datasets are expected on split=test.")

    print(f"[dataset] loading V1 test: {dataset_source}")
    test_ds = load_v1_test_dataset(dataset_source)
    print(f"[dataset] rows={len(test_ds)}")

    beir_ds = build_beir_from_v1_test(test_ds, source_name=dataset_source)
    print(
        f"[dataset] converted to BEIR: corpus={len(beir_ds['corpus'])}, "
        f"queries={len(beir_ds['queries'])}, qrels={len(beir_ds['qrels'])}"
    )

    evaluator = ViDoReEvaluatorBEIR(retriever)
    metrics = evaluator.evaluate_dataset(
        ds=beir_ds,
        ds_format="beir",
        batch_query=batch_query,
        batch_passage=batch_passage,
        batch_score=batch_score,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate stage1 adapter on ViDoRe V1.")
    p.add_argument("--model-path", default="./models/base_models/qwen3-vl-4b-instruct")
    p.add_argument("--base-model-path", default="./models/base_models/qwen3-vl-4b-instruct")
    p.add_argument("--adapter-path", default="./outputs/stage1_base_retriever/adapter_latest")

    p.add_argument("--dataset-sources-file", default=None, help="One dataset source (HF id or local dir) per line.")
    p.add_argument("--local-vidore-v1-root", default="./data/vidore_v1")
    p.add_argument("--split", default="test")

    p.add_argument("--batch-query", type=int, default=64)
    p.add_argument("--batch-passage", type=int, default=4)
    p.add_argument("--batch-score", type=int, default=256)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-num-visual-tokens", type=int, default=1280)
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    p.add_argument("--embed-dim", type=int, default=320)
    p.add_argument("--retrieval-head-name", default="custom_text_proj")
    p.add_argument(
        "--enable-bidirectional-attention",
        type=int,
        default=0,
        choices=[0, 1],
        help="Default 0 to match your first stage1 training run.",
    )
    p.add_argument("--output-json", default="./outputs/vidore_v1_stage1_adapter_metrics.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_path = Path(args.output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[eval-v1] building retriever...", flush=True)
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
    print("[eval-v1] retriever ready.", flush=True)

    if args.dataset_sources_file:
        sources = load_sources_from_file(Path(args.dataset_sources_file).resolve())
        source_mode = "file"
    else:
        local_sources = discover_local_v1_sources(Path(args.local_vidore_v1_root).resolve())
        if local_sources:
            sources = local_sources
            source_mode = "local_root"
        else:
            sources = DEFAULT_V1_IDS
            source_mode = "default_hf_ids"

    print(f"[eval-v1] source_mode={source_mode}, datasets={len(sources)}")
    for i, s in enumerate(sources, start=1):
        print(f"  [{i}/{len(sources)}] {s}")

    all_metrics: Dict[str, Dict[str, Optional[float]]] = {}
    ndcg5_values: List[float] = []
    for src in sources:
        print(f"\n--- Evaluating {src} ---")
        metrics = evaluate_one(
            retriever=retriever,
            dataset_source=src,
            split=args.split,
            batch_query=args.batch_query,
            batch_passage=args.batch_passage,
            batch_score=args.batch_score,
        )
        all_metrics[src] = metrics
        ndcg5 = metrics.get("ndcg_at_5")
        print(f"nDCG@5 = {ndcg5}")
        if ndcg5 is not None:
            ndcg5_values.append(float(ndcg5))

    summary = {
        "model_path": str(Path(args.model_path).resolve()),
        "adapter_path": str(Path(args.adapter_path).resolve()),
        "source_mode": source_mode,
        "num_datasets": len(sources),
        "mean_ndcg_at_5": (sum(ndcg5_values) / len(ndcg5_values)) if ndcg5_values else None,
        "metrics": all_metrics,
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to: {out_path}")
    print(f"Mean nDCG@5: {summary['mean_ndcg_at_5']}")


if __name__ == "__main__":
    main()
