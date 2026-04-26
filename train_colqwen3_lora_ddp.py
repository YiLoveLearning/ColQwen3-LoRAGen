#!/usr/bin/env python3
"""
Distributed LoRA training entry for merged ColQwen3 checkpoint.

Key features:
- DDP training (torchrun)
- InfoNCE loss (ColbertLoss from colpali_engine)
- Resume from checkpoint (model/optimizer/scaler/epoch/step/world_size)
- Optional Weights & Biases logging
- Enforce global uniqueness of `image_filename` inside each global batch
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, ModuleType
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset as HFDataset
from datasets import DatasetDict, load_dataset, load_from_disk
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from PIL import Image
from torch.distributed.nn.functional import all_gather as all_gather_with_grad
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm
from transformers import AutoModelForImageTextToText
from transformers.optimization import get_cosine_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent
COLPALI_ROOT = REPO_ROOT / "colpali"
# Register a lightweight package stub so submodule imports do not execute
# colpali_engine/__init__.py (which eagerly imports optional model families).
if "colpali_engine" not in sys.modules:
    colpali_engine_pkg = ModuleType("colpali_engine")
    colpali_engine_pkg.__path__ = [str(COLPALI_ROOT / "colpali_engine")]
    sys.modules["colpali_engine"] = colpali_engine_pkg
# Load ColQwen3Processor directly from source file to avoid importing full colpali_engine package.
_processor_file = (
    REPO_ROOT / "colpali" / "colpali_engine" / "models" / "qwen3" / "colqwen3" / "processing_colqwen3.py"
)
_processor_spec = importlib.util.spec_from_file_location("processing_colqwen3_local", _processor_file)
if _processor_spec is None or _processor_spec.loader is None:
    raise RuntimeError(f"Unable to load processor module from {_processor_file}")
_processor_mod = importlib.util.module_from_spec(_processor_spec)
_processor_spec.loader.exec_module(_processor_mod)
ColQwen3Processor = _processor_mod.ColQwen3Processor

# Load ColbertLoss directly from source file to avoid importing full colpali_engine package.
_loss_file = REPO_ROOT / "colpali" / "colpali_engine" / "loss" / "late_interaction_losses.py"
_loss_spec = importlib.util.spec_from_file_location("late_interaction_losses_local", _loss_file)
if _loss_spec is None or _loss_spec.loader is None:
    raise RuntimeError(f"Unable to load loss module from {_loss_file}")
_loss_mod = importlib.util.module_from_spec(_loss_spec)
_loss_spec.loader.exec_module(_loss_mod)
ColbertLoss = _loss_mod.ColbertLoss


@dataclass
class RetrievalForwardOutput:
    embeddings: torch.Tensor


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def is_main_process() -> bool:
    return (not is_dist()) or dist.get_rank() == 0


def log(msg: str) -> None:
    if is_main_process():
        print(msg, flush=True)


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed() -> int:
    if int(os.environ.get("RANK", -1)) == -1:
        return 0
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    try:
        # torch>=2.1 supports explicit device binding in process group init.
        dist.init_process_group(backend="nccl", init_method="env://", device_id=local_rank)
    except TypeError:
        # Backward compatibility for older torch versions.
        dist.init_process_group(backend="nccl", init_method="env://")
    return local_rank


def _safe_get(row: Dict[str, Any], key: str) -> Any:
    if key not in row:
        raise KeyError(f"Missing required column: `{key}`")
    return row[key]


def _resolve_attr_chain(obj: Any, chains: List[tuple[str, ...]]) -> Any:
    for chain in chains:
        cur = obj
        ok = True
        for name in chain:
            if not hasattr(cur, name):
                ok = False
                break
            cur = getattr(cur, name)
        if ok:
            return cur
    return None


def _resolve_hidden_size(model: torch.nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
            return int(text_cfg.hidden_size)
        if hasattr(cfg, "hidden_size"):
            return int(cfg.hidden_size)
    raise AttributeError("Unable to resolve text hidden size from model config.")


def _extract_last_hidden_state(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, "hidden_states") and outputs.hidden_states is not None:
        if len(outputs.hidden_states) == 0:
            raise ValueError("Model returned empty `hidden_states`.")
        return outputs.hidden_states[-1]
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return outputs[0]
    raise ValueError("Unable to extract last hidden state from model outputs.")


def install_retrieval_head_and_forward(
    model: torch.nn.Module,
    embed_dim: int,
    retrieval_head_name: str,
) -> None:
    hidden_size = _resolve_hidden_size(model)
    new_head = torch.nn.Linear(hidden_size, embed_dim, bias=True)
    torch.nn.init.xavier_uniform_(new_head.weight)
    torch.nn.init.zeros_(new_head.bias)
    setattr(model, retrieval_head_name, new_head)

    if hasattr(model, "config"):
        setattr(model.config, "embed_dim", embed_dim)

    if hasattr(model, "_orig_generation_forward"):
        return

    model._orig_generation_forward = model.forward  # type: ignore[attr-defined]

    def retrieval_forward(self, *args, **kwargs):
        attention_mask = kwargs.get("attention_mask")
        kwargs["output_hidden_states"] = True
        kwargs["return_dict"] = True
        outputs = self._orig_generation_forward(*args, **kwargs)
        last_hidden = _extract_last_hidden_state(outputs)
        proj = getattr(self, retrieval_head_name)
        embeddings = proj(last_hidden.to(proj.weight.dtype))
        denom = embeddings.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(embeddings.dtype).eps)
        embeddings = embeddings / denom
        if attention_mask is not None and attention_mask.ndim == 2:
            embeddings = embeddings * attention_mask.unsqueeze(-1).to(dtype=embeddings.dtype)
        return RetrievalForwardOutput(embeddings=embeddings)

    model.forward = MethodType(retrieval_forward, model)


def patch_bidirectional_attention(model: torch.nn.Module) -> int:
    language_model = _resolve_attr_chain(
        model,
        [
            ("language_model",),
            ("model", "language_model"),
            ("vlm", "model", "language_model"),
            ("base_model", "model", "language_model"),
            ("base_model", "language_model"),
        ],
    )
    if language_model is None:
        raise AttributeError("Unable to locate language_model for bidirectional patch.")

    layers = getattr(language_model, "layers", None)
    if layers is None:
        raise AttributeError("language_model has no `layers` attribute.")

    def _wrap_layer_forward(causal_fn):
        def make_bidir(orig):
            def bidir(hidden_states, position_embeddings, attention_mask=None, **kw):
                if (
                    attention_mask is not None
                    and attention_mask.ndim == 4
                    and attention_mask.dtype.is_floating_point
                ):
                    min_dtype = torch.finfo(attention_mask.dtype).min
                    diag = torch.diagonal(attention_mask, dim1=-2, dim2=-1)
                    is_valid = diag > (min_dtype / 2)
                    bidir_mask = torch.where(
                        is_valid.unsqueeze(-1) & is_valid.unsqueeze(-2),
                        attention_mask.new_zeros(1),
                        attention_mask.new_full((1,), min_dtype),
                    )
                    attention_mask = bidir_mask
                return orig(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    **kw,
                )

            return bidir

        return make_bidir(causal_fn)

    # Prefer Qwen3.5-style layers that expose layer_type == "full_attention".
    patch_targets: List[Any] = []
    for layer in layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            patch_targets.append(layer)

    # Qwen3-VL text stack uses Qwen3VLTextDecoderLayer (no layer_type); patch all text layers.
    if not patch_targets:
        for layer in layers:
            if layer.__class__.__name__ == "Qwen3VLTextDecoderLayer":
                patch_targets.append(layer)

    patched = 0
    for layer in patch_targets:
        causal_fn = layer.forward
        layer.forward = _wrap_layer_forward(causal_fn)
        patched += 1

    return patched


def resolve_lm_head(model: torch.nn.Module) -> torch.nn.Module:
    lm_head = _resolve_attr_chain(
        model,
        [
            ("lm_head",),
            ("model", "lm_head"),
            ("vlm", "lm_head"),
            ("base_model", "lm_head"),
        ],
    )
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise AttributeError("Unable to locate lm_head / output embeddings module.")
    return lm_head


def _show_parquet_scan_progress(parquet_files: List[str]) -> None:
    """
    Show a visible progress bar when scanning parquet shards.
    This is only for user feedback and rough row estimation.
    """
    try:
        import pyarrow.parquet as pq
    except Exception:
        log("[data] pyarrow parquet scanner unavailable, skip shard progress preview.")
        return

    total_rows = 0
    for f in tqdm(parquet_files, desc="[data] scanning parquet shards", unit="file"):
        try:
            total_rows += int(pq.ParquetFile(f).metadata.num_rows)
        except Exception:
            # Keep progress moving even if one shard metadata is malformed.
            continue
    log(f"[data] parquet scan done: files={len(parquet_files)}, approx_rows={total_rows}")


def _load_local_or_hf_dataset(data_path: str, split: str, show_progress: bool = True) -> HFDataset:
    """
    Flexible loader:
    - HF dataset id
    - load_from_disk directory
    - local parquet/json/jsonl file(s)
    - local dataset repo layout with data/{train-*.parquet,test-*.parquet}
    """
    p = Path(data_path)
    if not p.exists():
        # treat as HF id
        if show_progress:
            log(f"[data] loading HF dataset id: {data_path} (split={split})")
        return load_dataset(data_path, split=split)  # type: ignore[arg-type]

    # 1) datasets.save_to_disk format
    if (p / "dataset_info.json").exists():
        if show_progress:
            log(f"[data] loading dataset from disk: {p}")
        ds_obj = load_from_disk(str(p))
        if isinstance(ds_obj, DatasetDict):
            if split not in ds_obj:
                raise ValueError(f"Split `{split}` not found in {data_path}. Available: {list(ds_obj.keys())}")
            return ds_obj[split]
        return ds_obj

    # 2) local repo-like parquet layout
    parquet_files: List[str] = []
    if p.is_dir():
        data_dir = p / "data"
        if data_dir.exists():
            parquet_files = sorted(str(x) for x in data_dir.glob(f"{split}-*.parquet"))
            if not parquet_files and split == "train":
                parquet_files = sorted(str(x) for x in data_dir.glob("train-*.parquet"))
        if not parquet_files:
            parquet_files = sorted(str(x) for x in p.glob(f"{split}-*.parquet"))
        if parquet_files:
            if show_progress:
                log(f"[data] found {len(parquet_files)} parquet shard(s), start scanning metadata...")
                _show_parquet_scan_progress(parquet_files)
                log("[data] start building/loading HF cache from parquet shards...")
            return load_dataset("parquet", data_files=parquet_files, split="train")

        jsonl_files = sorted(str(x) for x in p.glob("*.jsonl"))
        if jsonl_files:
            if show_progress:
                log(f"[data] loading jsonl files: {len(jsonl_files)}")
            return load_dataset("json", data_files=jsonl_files, split="train")

        json_files = sorted(str(x) for x in p.glob("*.json"))
        if json_files:
            if show_progress:
                log(f"[data] loading json files: {len(json_files)}")
            return load_dataset("json", data_files=json_files, split="train")

    # 3) local single file
    if p.is_file():
        if p.suffix == ".parquet":
            if show_progress:
                log(f"[data] loading single parquet file: {p}")
            return load_dataset("parquet", data_files=str(p), split="train")
        if p.suffix in {".json", ".jsonl"}:
            if show_progress:
                log(f"[data] loading single json/jsonl file: {p}")
            return load_dataset("json", data_files=str(p), split="train")

    raise ValueError(f"Unsupported data path format: {data_path}")


class RetrievalDataset(Dataset):
    def __init__(
        self,
        hf_dataset: HFDataset,
        query_col: str = "query",
        image_col: str = "image",
        image_filename_col: str = "image_filename",
    ):
        self.ds = hf_dataset
        self.query_col = query_col
        self.image_col = image_col
        self.image_filename_col = image_filename_col

        row0 = self.ds[0]
        for col in [query_col, image_col, image_filename_col]:
            if col not in row0:
                raise KeyError(f"Dataset missing column `{col}`")

        # Critical: do NOT iterate row-by-row here, otherwise HF datasets may decode image
        # column eagerly and look like a hang during startup.
        filename_col = self.ds[self.image_filename_col]
        self.image_filenames = [str(x) for x in tqdm(filename_col, desc="[data] collect image_filename", unit="row")]

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.ds[idx]
        query = str(_safe_get(row, self.query_col))
        image = _safe_get(row, self.image_col)
        image_filename = str(_safe_get(row, self.image_filename_col))

        if isinstance(image, dict):
            # datasets Image(decode=False) style
            image_path = image.get("path")
            image_bytes = image.get("bytes")
            if image_bytes is not None:
                import io

                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            elif image_path is not None:
                image = Image.open(image_path).convert("RGB")
            else:
                raise ValueError(f"Invalid image dict for row {idx}")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            # some datasets return np arrays
            image = Image.fromarray(np.array(image)).convert("RGB")

        return {
            "query": query,
            "image": image,
            "image_filename": image_filename,
        }


class GlobalUniqueDistributedBatchSampler(Sampler[List[int]]):
    """
    Build global batches with unique image_filename and split each global batch across ranks.
    """

    def __init__(
        self,
        image_filenames: List[str],
        per_device_batch_size: int,
        drop_last: bool = True,
        seed: int = 42,
    ):
        self.image_filenames = image_filenames
        self.per_device_batch_size = per_device_batch_size
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self.skip_batches = 0
        self.rank = dist.get_rank() if is_dist() else 0
        self.world_size = dist.get_world_size() if is_dist() else 1
        self.global_batch_size = self.per_device_batch_size * self.world_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def set_skip_batches(self, skip_batches: int) -> None:
        self.skip_batches = max(0, int(skip_batches))

    def _build_global_batches(self) -> List[List[int]]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        perm = torch.randperm(len(self.image_filenames), generator=g).tolist()

        batches: List[List[int]] = []
        current: List[int] = []
        seen: set[str] = set()

        for idx in perm:
            fn = self.image_filenames[idx]
            if fn in seen:
                continue
            current.append(idx)
            seen.add(fn)
            if len(current) == self.global_batch_size:
                batches.append(current)
                current = []
                seen = set()

        if (not self.drop_last) and len(current) == self.global_batch_size:
            batches.append(current)
        return batches

    def __iter__(self):
        global_batches = self._build_global_batches()
        global_batches = global_batches[self.skip_batches :]
        for gb in global_batches:
            start = self.rank * self.per_device_batch_size
            end = start + self.per_device_batch_size
            yield gb[start:end]

    def __len__(self) -> int:
        n = len(self._build_global_batches()) - self.skip_batches
        return max(0, n)


class RetrievalCollator:
    query_prefix = "query_"
    doc_prefix = "doc_"

    def __init__(self, processor: ColQwen3Processor):
        self.processor = processor

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        queries = [e["query"] for e in examples]
        images = [e["image"] for e in examples]
        image_filenames = [e["image_filename"] for e in examples]

        q = self.processor.process_texts(texts=queries)
        d = self.processor.process_images(images=images)

        out: Dict[str, Any] = {}
        out.update({f"{self.query_prefix}{k}": v for k, v in q.items()})
        out.update({f"{self.doc_prefix}{k}": v for k, v in d.items()})
        out["_image_filenames"] = image_filenames
        out["_queries"] = queries
        return out


@dataclass
class ResumeState:
    epoch: int = 0
    step_in_epoch: int = 0
    global_update_step: int = 0
    wandb_run_id: Optional[str] = None


def compute_colbert_scores(
    query_embeddings: torch.Tensor,
    doc_embeddings: torch.Tensor,
    use_smooth_max: bool = False,
    normalize_scores: bool = True,
    tau: float = 0.1,
) -> torch.Tensor:
    """
    Compute ColBERT-style scores in-graph for training.
    """
    lengths = (query_embeddings[:, :, 0] != 0).sum(dim=1).clamp_min(1)
    raw = torch.einsum("bnd,csd->bcns", query_embeddings, doc_embeddings)
    if use_smooth_max:
        scores = tau * torch.logsumexp(raw / tau, dim=3)
        scores = scores.sum(dim=2)
    else:
        scores = raw.max(dim=3)[0].sum(dim=2)
    if normalize_scores:
        scores = scores / lengths.unsqueeze(1)
    return scores


def multi_positive_info_nce_loss(
    scores: torch.Tensor,
    query_texts_local: List[str],
    query_texts_global: List[str],
    fallback_offset: int,
) -> tuple[torch.Tensor, float]:
    """
    Multi-positive supervised InfoNCE:
      - numerator: sum(exp(logit)) over all positive docs for each query
      - denominator: sum(exp(logit)) over all docs in candidate set
    Positives are defined by exact query-text match within the current global batch.
    """
    bsz, csz = scores.shape
    if len(query_texts_local) != bsz or len(query_texts_global) != csz:
        raise ValueError(
            f"query text size mismatch: local={len(query_texts_local)} vs {bsz}, "
            f"global={len(query_texts_global)} vs {csz}"
        )

    pos_mask = torch.zeros((bsz, csz), dtype=torch.bool, device=scores.device)
    for i, q in enumerate(query_texts_local):
        for j, qg in enumerate(query_texts_global):
            if q == qg:
                pos_mask[i, j] = True

    # Safety fallback: ensure at least one positive per row (the paired diagonal sample).
    for i in range(bsz):
        if not torch.any(pos_mask[i]):
            j = fallback_offset + i
            if 0 <= j < csz:
                pos_mask[i, j] = True

    log_denom = torch.logsumexp(scores, dim=1)  # [B]
    masked_scores = scores.masked_fill(~pos_mask, -torch.inf)
    log_num = torch.logsumexp(masked_scores, dim=1)  # [B]
    loss = -(log_num - log_denom).mean()

    avg_pos = float(pos_mask.sum(dim=1).to(torch.float32).mean().item())
    return loss, avg_pos


def save_resume_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
    resume_state: ResumeState,
) -> None:
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model = getattr(raw_model, "_orig_mod", raw_model)
    path.parent.mkdir(parents=True, exist_ok=True)

    from peft import get_peft_model_state_dict

    payload = {
        "peft_state": get_peft_model_state_dict(raw_model),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": resume_state.epoch,
        "step_in_epoch": resume_state.step_in_epoch,
        "global_update_step": resume_state.global_update_step,
        "world_size": dist.get_world_size() if is_dist() else 1,
        "wandb_run_id": resume_state.wandb_run_id,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_resume_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: Optional[torch.amp.GradScaler],
) -> ResumeState:
    from peft import set_peft_model_state_dict

    payload = torch.load(path, map_location="cpu")
    set_peft_model_state_dict(model, payload["peft_state"])
    optimizer.load_state_dict(payload["optimizer"])
    if payload.get("scheduler") is not None:
        try:
            scheduler.load_state_dict(payload["scheduler"])
        except Exception as e:
            print(f"[resume] scheduler state not loaded (incompatible checkpoint): {e}", flush=True)
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])

    saved_ws = int(payload.get("world_size", 1))
    current_ws = dist.get_world_size() if is_dist() else 1
    step_in_epoch = int(payload.get("step_in_epoch", 0))
    if saved_ws != current_ws:
        step_in_epoch = step_in_epoch * saved_ws // current_ws
        if is_main_process():
            print(f"[resume] world_size changed {saved_ws} -> {current_ws}, step adjusted to {step_in_epoch}")

    return ResumeState(
        epoch=int(payload.get("epoch", 0)),
        step_in_epoch=step_in_epoch,
        global_update_step=int(payload.get("global_update_step", 0)),
        wandb_run_id=payload.get("wandb_run_id"),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DDP LoRA retrieval training from Qwen3-VL-4B-Instruct base.")
    p.add_argument("--model-path", default="Qwen/Qwen3-VL-4B-Instruct", help="Base VLM model id/path.")
    p.add_argument(
        "--init-adapter-path",
        default=None,
        help="Optional adapter path to initialize LoRA + modules_to_save weights (optimizer state is NOT loaded).",
    )
    p.add_argument("--data-path", default="./data", help="Training dataset path or HF id.")
    p.add_argument("--train-split", default="train")
    p.add_argument("--output-dir", default="./outputs/colqwen3_lora_ddp")
    p.add_argument("--query-col", default="query")
    p.add_argument("--image-col", default="image")
    p.add_argument("--image-filename-col", default="image_filename")
    p.add_argument("--resume", type=int, default=1, choices=[0, 1], help="Auto resume from latest checkpoint.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    p.add_argument("--max-visual-tokens", type=int, default=1280)
    p.add_argument("--embed-dim", type=int, default=320, help="Projection head output dim.")

    # Fixed by your requirement (defaults are exactly the required values)
    p.add_argument("--per-device-train-batch-size", type=int, default=1)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--num-train-epochs", type=int, default=1)

    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.02)
    p.add_argument(
        "--use-multi-positive-loss",
        type=int,
        default=1,
        choices=[0, 1],
        help="Use supervised multi-positive InfoNCE by query-text match within global batch.",
    )
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--save-interval", type=int, default=100)

    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.197)
    p.add_argument(
        "--lora-target-modules",
        default=r".*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        help="Regex for LoRA injection targets.",
    )
    p.add_argument("--retrieval-head-name", default="custom_text_proj", help="Trainable retrieval projection head name.")
    p.add_argument(
        "--enable-bidirectional-attention",
        type=int,
        default=1,
        choices=[0, 1],
        help="Whether to patch full-attention layers into bidirectional attention.",
    )

    p.add_argument("--enforce-global-unique-image-filename", type=int, default=1, choices=[0, 1])
    p.add_argument("--lr-min-ratio", type=float, default=0.0, help="Min LR ratio for cosine scheduler.")

    # wandb
    p.add_argument("--use-wandb", action="store_true")
    p.add_argument("--wandb-project", default="colqwen3-lora")
    p.add_argument("--wandb-run-name", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    local_rank = init_distributed()
    rank = dist.get_rank() if is_dist() else 0
    world_size = dist.get_world_size() if is_dist() else 1

    setup_seed(args.seed + rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_path = output_dir / "resume_latest.pt"

    log(f"[dist] rank={rank}, world_size={world_size}, local_rank={local_rank}, device={device}")

    if is_dist():
        # Rank0 does the first load with visible progress, others wait.
        if rank == 0:
            ds = _load_local_or_hf_dataset(args.data_path, split=args.train_split, show_progress=True)
            log("[data] rank0 finished dataset prepare, waiting at barrier...")
        else:
            ds = None
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()
        if rank != 0:
            ds = _load_local_or_hf_dataset(args.data_path, split=args.train_split, show_progress=False)
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()
        log("[data] all ranks finished dataset load.")
    else:
        ds = _load_local_or_hf_dataset(args.data_path, split=args.train_split, show_progress=True)
    train_ds = RetrievalDataset(
        ds,
        query_col=args.query_col,
        image_col=args.image_col,
        image_filename_col=args.image_filename_col,
    )
    log(f"[data] loaded train samples: {len(train_ds)}")

    processor = ColQwen3Processor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        max_num_visual_tokens=args.max_visual_tokens,
    )

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype_map[args.dtype],
        attn_implementation=args.attn_impl,
        device_map=None,
    )

    # Save pristine lm_head before any training mutation.
    lm_head_path = output_dir / "lm_head.pt"
    if is_main_process():
        torch.save(resolve_lm_head(model).state_dict(), lm_head_path)
        log(f"[model] saved pristine lm_head to {lm_head_path}")
    if is_dist():
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()

    install_retrieval_head_and_forward(
        model=model,
        embed_dim=args.embed_dim,
        retrieval_head_name=args.retrieval_head_name,
    )
    log(f"[model] initialized retrieval head `{args.retrieval_head_name}` -> {args.embed_dim}d")

    if args.enable_bidirectional_attention == 1:
        patched = patch_bidirectional_attention(model)
        log(f"[model] patched bidirectional full_attention layers: {patched}")
    else:
        log("[model] bidirectional attention patch disabled; keep causal attention.")

    model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.init_adapter_path:
        # Do not call get_peft_model before this: it wraps the base model once; loading a
        # saved adapter would nest PeftModel twice and state_dict keys no longer match.
        model = PeftModel.from_pretrained(model, args.init_adapter_path, is_trainable=True)
        log(f"[model] loaded init adapter weights from {args.init_adapter_path}")
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            init_lora_weights="gaussian",
            bias="none",
            task_type=TaskType.FEATURE_EXTRACTION,
            target_modules=args.lora_target_modules,
            modules_to_save=[args.retrieval_head_name],
        )
        model = get_peft_model(model, lora_cfg)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    collator = RetrievalCollator(processor)
    batch_sampler = GlobalUniqueDistributedBatchSampler(
        image_filenames=train_ds.image_filenames,
        per_device_batch_size=args.per_device_train_batch_size,
        drop_last=True,
        seed=args.seed,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # Cosine with warmup over planned optimizer update steps (aligned with Hydra train_retrieval).
    def planned_optimizer_updates() -> int:
        total = 0
        for ep in range(resume_state.epoch, args.num_train_epochs):
            batch_sampler.set_epoch(ep)
            batch_sampler.set_skip_batches(resume_state.step_in_epoch if ep == resume_state.epoch else 0)
            total += len(batch_sampler) // args.gradient_accumulation_steps
        return max(1, total)

    resume_state = ResumeState()
    sched_updates = planned_optimizer_updates()
    warmup_steps = max(1, int(sched_updates * 0.08))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=sched_updates,
    )
    log(
        f"[train] scheduler=cosine_warmup, planned_updates={sched_updates}, "
        f"warmup_steps={warmup_steps} (8%)"
    )

    use_amp = device.type == "cuda" and args.dtype in {"bfloat16", "float16"}
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and args.dtype == "float16"))
    autocast_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    if args.resume == 1 and resume_path.exists():
        resume_state = load_resume_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            scaler if use_amp else None,
        )
        log(
            f"[resume] loaded: epoch={resume_state.epoch}, step_in_epoch={resume_state.step_in_epoch}, "
            f"global_update_step={resume_state.global_update_step}"
        )

    if is_dist():
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    loss_fn = ColbertLoss(
        temperature=args.temperature,
        normalize_scores=True,
        use_smooth_max=False,
        pos_aware_negative_filtering=False,
    )

    wandb_run = None
    if args.use_wandb and is_main_process():
        try:
            import wandb

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name,
                id=resume_state.wandb_run_id,
                resume="allow" if resume_state.wandb_run_id else None,
                config=vars(args),
            )
            resume_state.wandb_run_id = wandb_run.id
        except Exception as e:
            log(f"[wandb] disabled due to error: {e}")
            wandb_run = None

    def gather_docs_with_grad(doc_embeddings: torch.Tensor) -> tuple[torch.Tensor, int]:
        if not is_dist():
            return doc_embeddings, 0

        local_len = torch.tensor(doc_embeddings.size(1), device=doc_embeddings.device)
        dist.all_reduce(local_len, op=dist.ReduceOp.MAX)
        max_len = int(local_len.item())
        if doc_embeddings.size(1) < max_len:
            doc_embeddings = torch.nn.functional.pad(
                doc_embeddings,
                (0, 0, 0, max_len - doc_embeddings.size(1)),
                value=0.0,
            )
        gathered = all_gather_with_grad(doc_embeddings)
        global_docs = torch.cat(list(gathered), dim=0)
        offset = dist.get_rank() * doc_embeddings.size(0)
        return global_docs, offset

    def gather_doc_queries(query_texts_local: List[str]) -> List[str]:
        if not is_dist():
            return query_texts_local
        gathered: List[Optional[List[str]]] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, query_texts_local)
        return [q for sub in gathered if sub is not None for q in sub]

    model.train()
    total_update_steps = 0

    for epoch in range(resume_state.epoch, args.num_train_epochs):
        batch_sampler.set_epoch(epoch)
        batch_sampler.set_skip_batches(resume_state.step_in_epoch if epoch == resume_state.epoch else 0)

        loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            collate_fn=collator,
            num_workers=args.num_workers,
            pin_memory=True,
            prefetch_factor=2,
        )

        log(f"[train] epoch {epoch + 1}/{args.num_train_epochs}, batches={len(loader)}")
        start_t = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step_in_epoch, batch in enumerate(loader, start=batch_sampler.skip_batches):
            image_filenames_local = batch.pop("_image_filenames")
            query_texts_local = batch.pop("_queries")
            if args.enforce_global_unique_image_filename == 1 and is_dist():
                gathered: List[Optional[List[str]]] = [None for _ in range(world_size)]
                dist.all_gather_object(gathered, image_filenames_local)
                all_filenames: List[str] = [x for sub in gathered if sub is not None for x in sub]
                if len(all_filenames) != len(set(all_filenames)):
                    dup = len(all_filenames) - len(set(all_filenames))
                    raise RuntimeError(
                        f"Global batch has duplicated image_filename entries: duplicates={dup}, "
                        f"example_local={image_filenames_local[:2]}"
                    )

            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=autocast_dtype):
                q_out = model(
                    input_ids=batch["query_input_ids"],
                    attention_mask=batch["query_attention_mask"],
                    position_ids=batch.get("query_position_ids"),
                )
                q_emb = q_out.embeddings if hasattr(q_out, "embeddings") else q_out

                doc_inputs = {k[len("doc_") :]: v for k, v in batch.items() if k.startswith("doc_")}
                d_out = model(**doc_inputs)
                d_emb = d_out.embeddings if hasattr(d_out, "embeddings") else d_out

                d_global, offset = gather_docs_with_grad(d_emb)
                if args.use_multi_positive_loss == 1:
                    query_texts_global = gather_doc_queries(query_texts_local)
                    scores = compute_colbert_scores(
                        q_emb,
                        d_global,
                        use_smooth_max=False,
                        normalize_scores=True,
                    )
                    logits = scores / args.temperature
                    loss_raw, avg_pos_per_query = multi_positive_info_nce_loss(
                        logits,
                        query_texts_local=query_texts_local,
                        query_texts_global=query_texts_global,
                        fallback_offset=offset,
                    )
                else:
                    loss_raw = loss_fn(q_emb, d_global, offset=offset)
                    avg_pos_per_query = 1.0
                loss = loss_raw / args.gradient_accumulation_steps

            if use_amp and args.dtype == "float16":
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step_in_epoch + 1) % args.gradient_accumulation_steps == 0:
                if use_amp and args.dtype == "float16":
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                total_update_steps += 1
                resume_state.global_update_step += 1

            if is_main_process() and (step_in_epoch % args.log_interval == 0):
                cur_loss = float(loss.item() * args.gradient_accumulation_steps)
                elapsed = time.time() - start_t
                msg = (
                    f"[train] epoch={epoch + 1} step={step_in_epoch} "
                    f"loss={cur_loss:.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"avg_pos={avg_pos_per_query:.2f} elapsed={elapsed/60:.1f}m"
                )
                print(msg, flush=True)
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/loss": cur_loss,
                            "train/avg_pos_per_query": avg_pos_per_query,
                            "train/lr": optimizer.param_groups[0]["lr"],
                            "train/epoch": epoch + 1,
                            "train/step_in_epoch": step_in_epoch,
                            "train/global_update_step": resume_state.global_update_step,
                        }
                    )

            if (step_in_epoch % args.save_interval == 0) and is_main_process():
                resume_state.epoch = epoch
                resume_state.step_in_epoch = step_in_epoch + 1
                save_resume_checkpoint(
                    resume_path,
                    model,
                    optimizer,
                    scheduler,
                    scaler if (use_amp and args.dtype == "float16") else None,
                    resume_state,
                )
                raw_model = model.module if isinstance(model, DDP) else model
                raw_model.save_pretrained(output_dir / "adapter_latest")
                processor.save_pretrained(output_dir / "adapter_latest")
                with open(output_dir / "train_state.json", "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "epoch": resume_state.epoch,
                            "step_in_epoch": resume_state.step_in_epoch,
                            "global_update_step": resume_state.global_update_step,
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

        # end epoch
        if is_main_process():
            resume_state.epoch = epoch + 1
            resume_state.step_in_epoch = 0
            save_resume_checkpoint(
                resume_path,
                model,
                optimizer,
                scheduler,
                scaler if (use_amp and args.dtype == "float16") else None,
                resume_state,
            )
            raw_model = model.module if isinstance(model, DDP) else model
            raw_model.save_pretrained(output_dir / f"adapter_epoch_{epoch + 1}")
            processor.save_pretrained(output_dir / f"adapter_epoch_{epoch + 1}")

    if wandb_run is not None and is_main_process():
        wandb_run.finish()

    if is_dist():
        if torch.cuda.is_available():
            dist.barrier(device_ids=[local_rank])
        else:
            dist.barrier()
        dist.destroy_process_group()

    log("[train] done")


if __name__ == "__main__":
    main()
