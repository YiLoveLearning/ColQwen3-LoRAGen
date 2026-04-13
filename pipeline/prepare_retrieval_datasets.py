#!/usr/bin/env python3
"""
Prepare retrieval datasets for 3-stage training pipeline.

Output schema (for train_colqwen3_lora_ddp.py):
  - query: str
  - image: datasets.Image-compatible field
  - image_filename: str (globally unique)
  - source: str
  - lang: str

Memory note: image-heavy `map` uses modest `num_proc` and `writer_batch_size`
to flush Arrow batches and avoid RAM spikes across worker processes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset, load_from_disk
from datasets.features import Image


QUERY_CANDIDATES: Sequence[str] = ("query", "question", "instruction", "prompt", "text")
IMAGE_CANDIDATES: Sequence[str] = ("image", "images", "page_image", "doc_image", "document_image")
FILENAME_CANDIDATES: Sequence[str] = ("image_filename", "id", "image_id")


def log(msg: str) -> None:
    print(msg, flush=True)


def _pick_column(candidates: Sequence[str], columns: Sequence[str]) -> Optional[str]:
    for c in candidates:
        if c in columns:
            return c
    return None


def _stable_id(source_tag: str, idx: int) -> str:
    return hashlib.sha1(f"{source_tag}::{idx}".encode("utf-8")).hexdigest()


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


def _collect_parquet_files(base: Path, split: str, config: Optional[str]) -> List[str]:
    files: List[Path] = []
    candidates: List[Path] = []
    if config:
        candidates.append(base / config)
    candidates.extend([base / "data", base])

    for d in candidates:
        if not d.exists() or not d.is_dir():
            continue
        files.extend(sorted(d.glob(f"{split}-*.parquet")))
        if split == "train":
            files.extend(sorted(d.glob("train-*.parquet")))

    if not files:
        for d in candidates:
            if not d.exists() or not d.is_dir():
                continue
            files.extend(sorted(d.rglob(f"{split}-*.parquet")))
            if split == "train":
                files.extend(sorted(d.rglob("train-*.parquet")))
            if files:
                break

    deduped = sorted({str(x.resolve()) for x in files})
    return deduped


def load_local_dataset(path: Path, split: str, config: Optional[str] = None) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if (path / "dataset_info.json").exists() or (path / "state.json").exists():
        obj = load_from_disk(str(path))
        if isinstance(obj, DatasetDict):
            if split not in obj:
                raise ValueError(f"Split `{split}` not in {path}. Available: {list(obj.keys())}")
            return obj[split]
        return obj

    parquet_files = _collect_parquet_files(path, split=split, config=config)
    if parquet_files:
        return load_dataset("parquet", data_files=parquet_files, split="train")

    raise ValueError(f"Unable to load local dataset from {path} (config={config}, split={split}).")


def _cast_image_column(ds: Dataset) -> Dataset:
    """
    Parquet / some hubs expose image as {bytes, path} struct; ColPali uses Image dtype.
    concatenate_datasets requires identical feature types — unify to HF Image.
    """
    if "image" not in ds.column_names:
        return ds
    return ds.cast_column("image", Image(decode=True))


def normalize_dataset(
    ds: Dataset,
    source_name: str,
    lang: str,
    split: str,
    num_proc: int,
    writer_batch_size: int,
) -> Dataset:
    columns = ds.column_names
    query_col = _pick_column(QUERY_CANDIDATES, columns)
    image_col = _pick_column(IMAGE_CANDIDATES, columns)
    filename_col = _pick_column(FILENAME_CANDIDATES, columns)
    if query_col is None or image_col is None:
        raise ValueError(
            f"Cannot find query/image columns for source={source_name}. columns={columns}"
        )

    source_tag = f"{source_name}::{lang or 'default'}::{split}"

    def _map_fn(row: Dict[str, Any], idx: int) -> Dict[str, Any]:
        query = _normalize_query(row.get(query_col))
        image = _normalize_image(row.get(image_col))
        keep = query is not None and image is not None
        raw_filename = row.get(filename_col) if filename_col else None
        if raw_filename is None or (isinstance(raw_filename, str) and raw_filename.strip() == ""):
            image_filename = _stable_id(source_tag, idx)
        else:
            image_filename = f"{source_tag}::{str(raw_filename)}"

        return {
            "query": query if query is not None else "",
            "image": image,
            "image_filename": image_filename,
            "source": source_name,
            "lang": lang,
            "_keep": bool(keep),
        }

    wb = max(1, int(writer_batch_size))
    # num_proc<=0: single-process map/filter (slower but avoids worker OOM/hang -> TimeoutError).
    proc = int(num_proc)
    nproc_opt: Optional[int] = None if proc <= 0 else proc
    map_kw: Dict[str, Any] = dict(
        with_indices=True,
        remove_columns=columns,
        desc=f"normalize:{source_name}:{lang or 'default'}",
    )
    if nproc_opt is not None:
        map_kw["num_proc"] = nproc_opt
        map_kw["writer_batch_size"] = wb
    else:
        # Single-process: writer_batch_size is ignored; keep wb for optional future batched map.
        map_kw["writer_batch_size"] = wb
    out = ds.map(_map_fn, **map_kw)
    filt_kw: Dict[str, Any] = dict(
        desc=f"filter:{source_name}:{lang or 'default'}",
    )
    if nproc_opt is not None:
        filt_kw["num_proc"] = nproc_opt
    out = out.filter(lambda x: bool(x["_keep"]), **filt_kw)
    out = out.remove_columns(["_keep"])
    return _cast_image_column(out)


def _parse_langs(v: str) -> List[str]:
    langs = [x.strip() for x in v.split(",") if x.strip()]
    if not langs:
        raise ValueError("`--vdr-langs` is empty.")
    return langs


def _save_report(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_stage1_public(args: argparse.Namespace) -> None:
    parts: List[Dataset] = []
    stats: Dict[str, int] = {}

    colpali = normalize_dataset(
        load_local_dataset(Path(args.colpali_path), split="train"),
        source_name="ms_colpali_train_set",
        lang="en",
        split="train",
        num_proc=args.num_proc,
        writer_batch_size=args.writer_batch_size,
    )
    parts.append(colpali)
    stats["ms_colpali_train_set"] = len(colpali)
    log(f"[stage1] loaded colpali: {len(colpali)}")

    visrag = normalize_dataset(
        load_local_dataset(Path(args.visrag_path), split="train"),
        source_name="ms_visrag_in_domain",
        lang="en",
        split="train",
        num_proc=args.num_proc,
        writer_batch_size=args.writer_batch_size,
    )
    parts.append(visrag)
    stats["ms_visrag_in_domain"] = len(visrag)
    log(f"[stage1] loaded visrag in-domain: {len(visrag)}")

    vdr_total = 0
    for lang in _parse_langs(args.vdr_langs):
        vdr_part = normalize_dataset(
            load_local_dataset(Path(args.vdr_path), split="train", config=lang),
            source_name="ms_vdr_multilingual_train",
            lang=lang,
            split="train",
            num_proc=args.num_proc,
            writer_batch_size=args.writer_batch_size,
        )
        parts.append(vdr_part)
        stats[f"ms_vdr_multilingual_train:{lang}"] = len(vdr_part)
        vdr_total += len(vdr_part)
        log(f"[stage1] loaded vdr:{lang}: {len(vdr_part)}")
    log(f"[stage1] loaded vdr total: {vdr_total}")

    merged = concatenate_datasets(parts).shuffle(seed=args.seed)
    out_dir = Path(args.output_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    merged.save_to_disk(str(out_dir))

    report = {
        "mode": "stage1_public",
        "rows_total": len(merged),
        "sources": stats,
        "output_dir": str(out_dir),
    }
    _save_report(out_dir / "build_report.json", report)
    log(f"[stage1] saved merged dataset: {out_dir} (rows={len(merged)})")


def build_stage2_mix(args: argparse.Namespace) -> None:
    public_ds = load_local_dataset(Path(args.stage1_public_dataset), split="train")
    private_ds = normalize_dataset(
        load_local_dataset(Path(args.private_dataset_path), split="train"),
        source_name="private_dataset",
        lang="private",
        split="train",
        num_proc=args.num_proc,
        writer_batch_size=args.writer_batch_size,
    )
    public_ds = normalize_dataset(
        public_ds,
        source_name="public_replay",
        lang="mixed",
        split="train",
        num_proc=args.num_proc,
        writer_batch_size=args.writer_batch_size,
    )

    replay_n = max(1, int(len(public_ds) * args.replay_ratio))
    replay_n = min(replay_n, len(public_ds))
    replay_idx = list(range(len(public_ds)))
    sampled = public_ds.shuffle(seed=args.seed).select(replay_idx[:replay_n])

    mixed = concatenate_datasets([private_ds, sampled]).shuffle(seed=args.seed)
    out_dir = Path(args.output_dir).resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    mixed.save_to_disk(str(out_dir))

    report = {
        "mode": "stage2_mix",
        "private_rows": len(private_ds),
        "public_rows": len(public_ds),
        "replay_ratio": args.replay_ratio,
        "replay_rows": replay_n,
        "mixed_rows": len(mixed),
        "output_dir": str(out_dir),
    }
    _save_report(out_dir / "build_report.json", report)
    log(
        "[stage2] saved mixed dataset: "
        f"{out_dir} (private={len(private_ds)}, replay={replay_n}, total={len(mixed)})"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare datasets for 3-stage retrieval training pipeline.")
    p.add_argument("--mode", choices=["stage1_public", "stage2_mix"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--num-proc",
        type=int,
        default=16,
        help="Parallel workers for map/filter; 0 = single process (slow, avoids multiprocess TimeoutError).",
    )
    p.add_argument(
        "--writer-batch-size",
        type=int,
        default=1000,
        help="datasets.map writer_batch_size: flush Arrow batches to disk more often to cap RAM.",
    )

    p.add_argument("--output-dir", required=True, help="Output directory for save_to_disk dataset.")

    # Stage1 args
    p.add_argument("--colpali-path", default="./data/ms_colpali_train_set")
    p.add_argument("--vdr-path", default="./data/ms_vdr_multilingual_train")
    p.add_argument("--vdr-langs", default="en", help="Comma-separated VDR language configs.")
    p.add_argument("--visrag-path", default="./data/ms_visrag_in_domain")

    # Stage2 args
    p.add_argument("--stage1-public-dataset", default="./outputs/pipeline/stage1_public_dataset")
    p.add_argument("--private-dataset-path", default="./data/private_dataset")
    p.add_argument("--replay-ratio", type=float, default=0.10, help="Replay ratio from Stage1 public dataset.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "stage1_public":
        build_stage1_public(args)
    elif args.mode == "stage2_mix":
        build_stage2_mix(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
