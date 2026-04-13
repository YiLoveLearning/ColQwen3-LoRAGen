#!/usr/bin/env python3
"""
Build a Hydra-like retrieval training dataset from multiple public HF datasets.

Output schema:
  - query: str
  - image: image-like object supported by datasets.Image
  - image_filename: str (globally unique)
  - source: str
  - lang: str
  - meta: str (JSON)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk


@dataclass(frozen=True)
class SourceSpec:
    name: str
    configs: Sequence[Optional[str]]
    split: str = "train"
    query_candidates: Sequence[str] = (
        "query",
        "question",
        "instruction",
        "prompt",
        "text",
    )
    image_candidates: Sequence[str] = (
        "image",
        "images",
        "page_image",
        "doc_image",
        "document_image",
    )


SOURCES: List[SourceSpec] = [
    SourceSpec(name="vidore/colpali_train_set", configs=[None]),
    SourceSpec(name="openbmb/VisRAG-Ret-Train-Synthetic-data", configs=[None]),
    SourceSpec(name="openbmb/VisRAG-Ret-Train-In-domain-data", configs=[None]),
    SourceSpec(
        name="llamaindex/vdr-multilingual-train",
        configs=["en", "de", "es", "fr", "it"],
    ),
    SourceSpec(name="vidore/tatdqa_train", configs=[None]),
    SourceSpec(name="Metric-AI/tabfquad_train_set", configs=[None]),
]


def _pick_column(candidates: Sequence[str], columns: Sequence[str]) -> Optional[str]:
    for c in candidates:
        if c in columns:
            return c
    return None


def _normalize_query(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        return s if s else None
    if isinstance(v, list):
        for x in v:
            if isinstance(x, str) and x.strip():
                return x.strip()
        return None
    s = str(v).strip()
    return s if s else None


def _normalize_image(v: Any) -> Any:
    if isinstance(v, list):
        return v[0] if v else None
    return v


def _source_key(name: str, config: Optional[str], split: str) -> str:
    cfg = config if config is not None else "default"
    return f"{name}::{cfg}::{split}"


def _stable_image_filename(source_key: str, idx: int) -> str:
    raw = f"{source_key}::{idx}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def _slug(text: str) -> str:
    return (
        text.replace("/", "__")
        .replace(":", "_")
        .replace("-", "_")
        .replace(".", "_")
        .replace(" ", "_")
    )


def _load_and_normalize_one(
    spec: SourceSpec,
    config: Optional[str],
    max_samples: int,
    strict: bool,
) -> Tuple[Optional[Dataset], Dict[str, Any]]:
    source_key = _source_key(spec.name, config, spec.split)
    report: Dict[str, Any] = {
        "source": spec.name,
        "config": config,
        "split": spec.split,
        "status": "ok",
    }

    try:
        ds = load_dataset(spec.name, config, split=spec.split)
    except Exception as e:
        report["status"] = "load_failed"
        report["error"] = str(e)
        if strict:
            raise
        return None, report

    cols = ds.column_names
    q_col = _pick_column(spec.query_candidates, cols)
    i_col = _pick_column(spec.image_candidates, cols)
    report["columns"] = cols
    report["query_col"] = q_col
    report["image_col"] = i_col
    report["input_rows"] = len(ds)

    if q_col is None or i_col is None:
        report["status"] = "schema_mismatch"
        if strict:
            raise RuntimeError(f"Cannot find query/image columns for {source_key}. columns={cols}")
        return None, report

    if max_samples > 0:
        take_n = min(max_samples, len(ds))
        ds = ds.select(range(take_n))
        report["truncated_to"] = take_n

    def map_fn(row: Dict[str, Any], idx: int) -> Dict[str, Any]:
        q = _normalize_query(row.get(q_col))
        img = _normalize_image(row.get(i_col))
        keep = (q is not None) and (img is not None)
        meta = {
            "dataset": spec.name,
            "config": config,
            "split": spec.split,
            "orig_index": idx,
            "query_col": q_col,
            "image_col": i_col,
        }
        return {
            "query": q if q is not None else "",
            "image": img,
            "image_filename": _stable_image_filename(source_key, idx),
            "source": spec.name,
            "lang": config if config is not None else "",
            "meta": json.dumps(meta, ensure_ascii=False),
            "_keep": keep,
        }

    normalized = ds.map(
        map_fn,
        with_indices=True,
        remove_columns=cols,
        desc=f"normalize {source_key}",
    )
    before_filter = len(normalized)
    normalized = normalized.filter(lambda x: bool(x["_keep"]), desc=f"filter {source_key}")
    normalized = normalized.remove_columns(["_keep"])

    report["output_rows"] = len(normalized)
    report["dropped_rows"] = before_filter - len(normalized)
    return normalized, report


def _check_global_uniqueness(ds: Dataset) -> Dict[str, int]:
    vals = ds["image_filename"]
    uniq = set(vals)
    return {
        "rows": len(vals),
        "unique_image_filename": len(uniq),
        "duplicates": len(vals) - len(uniq),
    }


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Hydra-like unified retrieval dataset.")
    p.add_argument("--output-dir", default="./data/hydra_like_train_v1")
    p.add_argument("--cache-dir", default="./data/hf_cache")
    p.add_argument("--max-samples-per-source", type=int, default=0, help="0 means full dataset.")
    p.add_argument(
        "--balance-per-source",
        type=int,
        default=0,
        help="If >0, cap each source to this many rows before merge.",
    )
    p.add_argument(
        "--strict-sources",
        type=int,
        default=0,
        choices=[0, 1],
        help="Fail fast if any source fails.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    normalized_dir = output_dir / "normalized"
    merged_dir = output_dir / "merged_raw"
    merged_balanced_dir = output_dir / "merged_balanced"
    report_path = output_dir / "build_report.json"

    _ensure_dir(output_dir)
    _ensure_dir(cache_dir)
    _ensure_dir(normalized_dir)

    # Keep cache under user-defined folder for reproducibility.
    # This affects datasets.load_dataset calls in this process.
    import os

    os.environ["HF_DATASETS_CACHE"] = str(cache_dir)

    all_reports: List[Dict[str, Any]] = []
    normalized_paths: List[Path] = []

    for spec in SOURCES:
        for cfg in spec.configs:
            ds, rep = _load_and_normalize_one(
                spec=spec,
                config=cfg,
                max_samples=args.max_samples_per_source,
                strict=args.strict_sources == 1,
            )
            all_reports.append(rep)
            if ds is None:
                print(f"[skip] {spec.name} config={cfg} status={rep.get('status')}")
                continue

            key = _slug(_source_key(spec.name, cfg, spec.split))
            out_path = normalized_dir / key
            ds.save_to_disk(str(out_path))
            normalized_paths.append(out_path)
            print(f"[ok] saved normalized: {out_path} rows={len(ds)}")

    if not normalized_paths:
        raise RuntimeError("No normalized datasets were built. Check errors in build_report.json.")

    # Merge raw
    datasets_list = [load_from_disk(str(p)) for p in normalized_paths]
    merged = concatenate_datasets(datasets_list)
    uniq_stats_raw = _check_global_uniqueness(merged)
    merged.save_to_disk(str(merged_dir))
    print(f"[merge] raw rows={len(merged)} unique={uniq_stats_raw['unique_image_filename']}")

    # Optional balanced merge
    balanced = None
    uniq_stats_balanced: Optional[Dict[str, int]] = None
    if args.balance_per_source > 0:
        sampled_parts: List[Dataset] = []
        for p in normalized_paths:
            part = load_from_disk(str(p))
            n = min(args.balance_per_source, len(part))
            sampled_parts.append(part.select(range(n)))
        balanced = concatenate_datasets(sampled_parts)
        uniq_stats_balanced = _check_global_uniqueness(balanced)
        balanced.save_to_disk(str(merged_balanced_dir))
        print(f"[merge] balanced rows={len(balanced)} unique={uniq_stats_balanced['unique_image_filename']}")

    final_report = {
        "output_dir": str(output_dir),
        "cache_dir": str(cache_dir),
        "normalized_count": len(normalized_paths),
        "sources": all_reports,
        "raw_merge": {
            "path": str(merged_dir),
            **uniq_stats_raw,
        },
        "balanced_merge": (
            {
                "path": str(merged_balanced_dir),
                **uniq_stats_balanced,
            }
            if balanced is not None and uniq_stats_balanced is not None
            else None
        ),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)
    print(f"[done] report: {report_path}")


if __name__ == "__main__":
    main()
