#!/usr/bin/env python3
"""
Build a private-domain adaptation dataset with replay samples.

Target output schema for train_colqwen3_lora_ddp.py:
  - query: str
  - image: datasets.Image-compatible
  - image_filename: str
  - source: str
  - lang: str
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from datasets import Dataset, DatasetDict, Image, concatenate_datasets, load_dataset, load_from_disk


REQUIRED_COLUMNS = ("query", "image", "image_filename", "source", "lang")


def log(msg: str) -> None:
    print(msg, flush=True)


def _load_local_dataset(path: Path, split: str) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    # datasets.save_to_disk format
    if (path / "dataset_info.json").exists() and (path / "state.json").exists():
        obj = load_from_disk(str(path))
        if isinstance(obj, DatasetDict):
            if split not in obj:
                raise ValueError(f"Split `{split}` not found in {path}. Available: {list(obj.keys())}")
            return obj[split]
        return obj

    # Local parquet layout (HF dataset repo export style)
    data_dir = path / "data"
    if data_dir.exists() and data_dir.is_dir():
        files = sorted(str(x) for x in data_dir.glob(f"{split}-*.parquet"))
        if not files and split == "train":
            files = sorted(str(x) for x in data_dir.glob("train-*.parquet"))
        if files:
            return load_dataset("parquet", data_files=files, split="train")

    files = sorted(str(x) for x in path.glob(f"{split}-*.parquet"))
    if not files and split == "train":
        files = sorted(str(x) for x in path.glob("train-*.parquet"))
    if files:
        return load_dataset("parquet", data_files=files, split="train")

    raise ValueError(f"Unsupported dataset format: {path}")


def _require_columns(ds: Dataset, required_cols: List[str], dataset_name: str) -> None:
    miss = [c for c in required_cols if c not in ds.column_names]
    if miss:
        raise ValueError(f"{dataset_name} missing required columns: {miss}. Existing: {ds.column_names}")


def _private_passthrough(ds: Dataset) -> Dataset:
    # Private dataset is already in final schema, keep it untouched for speed.
    _require_columns(ds, list(REQUIRED_COLUMNS), "private dataset")
    return ds


def _sample_replay(ds: Dataset, replay_size: int, seed: int) -> Dataset:
    # Oversample candidates first, then dedupe by query to guarantee one-query-one-image.
    candidate_n = min(len(ds), max(int(replay_size) * 3, int(replay_size)))
    return ds.shuffle(seed=seed).select(range(candidate_n))


def _normalize_replay_minimal(ds: Dataset, source_fallback: str, lang_fallback: str) -> Dataset:
    _require_columns(ds, ["query", "image", "image_filename"], "replay dataset")

    def _map_fn(x: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "query": str(x["query"]).strip(),
            "image": x["image"],
            "image_filename": str(x["image_filename"]),
            "source": str(x.get("source", source_fallback)),
            "lang": str(x.get("lang", lang_fallback)),
        }

    out = ds.map(_map_fn, remove_columns=ds.column_names, desc="normalize replay minimal")
    out = out.cast_column("image", Image(decode=True))
    out = out.filter(lambda x: len(x["query"]) > 0, desc="drop empty replay query")
    return out


def _dedupe_query_keep_first(ds: Dataset, desc: str) -> Dataset:
    seen: set[str] = set()

    def _keep(x: Dict[str, Any]) -> bool:
        q = x["query"]
        if q in seen:
            return False
        seen.add(q)
        return True

    return ds.filter(_keep, desc=desc)


def _prefix_image_filename(ds: Dataset, prefix: str) -> Dataset:
    return ds.map(
        lambda x: {"image_filename": f"{prefix}::{x['image_filename']}"},
        desc=f"prefix image_filename {prefix}",
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build private + replay mixed dataset for domain adaptation.")
    p.add_argument("--private-path", default="./data/engineering_dataset")
    p.add_argument("--replay-path", default="./outputs/pipeline/stage1_public_dataset")
    p.add_argument("--split", default="train")
    p.add_argument("--replay-size", type=int, default=3400)
    p.add_argument(
        "--private-size",
        type=int,
        default=0,
        help="Private subset size after schema check. "
        "0 (default) = use ALL private rows. "
        "N>0 = shuffle with --seed and randomly keep at most N rows (capped by dataset length).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="./outputs/pipeline/stage1_private_replay20_dataset")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    private_path = Path(args.private_path).resolve()
    replay_path = Path(args.replay_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    private_raw = _load_local_dataset(private_path, split=args.split)
    replay_raw = _load_local_dataset(replay_path, split=args.split)
    log(f"[load] private rows={len(private_raw)} from {private_path}")
    log(f"[load] replay source rows={len(replay_raw)} from {replay_path}")

    private_ds = _private_passthrough(private_raw)
    private_before = len(private_ds)
    cap = int(args.private_size)
    if cap <= 0:
        log(f"[private] use all rows={private_before} (no subsample; --private-size 0)")
    else:
        take_private = min(cap, private_before)
        private_ds = private_ds.shuffle(seed=int(args.seed)).select(range(take_private))
        log(f"[private] random sample rows={len(private_ds)} (from {private_before}, cap={cap})")

    replay_sampled = _sample_replay(replay_raw, replay_size=int(args.replay_size), seed=int(args.seed))
    log(f"[replay] sampled candidates={len(replay_sampled)}")
    replay_ds = _normalize_replay_minimal(
        replay_sampled,
        source_fallback="stage1_public_replay",
        lang_fallback="en",
    )
    replay_ds = _dedupe_query_keep_first(replay_ds, desc="dedupe replay query")
    take_n = min(int(args.replay_size), len(replay_ds))
    replay_ds = replay_ds.select(range(take_n))
    log(f"[replay] final rows={len(replay_ds)} (target={args.replay_size})")

    # Tag replay image ids to avoid collisions without touching private rows.
    replay_ds = _prefix_image_filename(replay_ds, "replay")

    # Replay has already been deduped by query. Skip merged-level query dedupe.
    merged = concatenate_datasets([private_ds, replay_ds]).shuffle(seed=args.seed)
    merged.save_to_disk(str(output_dir))

    report = {
        "private_path": str(private_path),
        "replay_path": str(replay_path),
        "output_dir": str(output_dir),
        "private_rows": len(private_ds),
        "private_rows_before_sample": private_before,
        "private_sample_cap": int(args.private_size),
        "replay_rows": len(replay_ds),
        "total_rows": len(merged),
        "dropped_by_query_dedupe": 0,
        "replay_ratio": len(replay_ds) / max(1, len(merged)),
        "seed": int(args.seed),
    }
    (output_dir / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log(f"[save] merged dataset -> {output_dir}")
    log(f"[save] total rows={len(merged)} replay_ratio={report['replay_ratio']:.4f}")


if __name__ == "__main__":
    main()
