"""Train ColQwen3_5 retrieval adapter (LoRA + custom_text_proj).

Standard ColPali training — embedding loss only. No generation training needed.
After training, the adapter + base lm_head = dual-head model.

Usage:
    torchrun --nproc_per_node=7 train_retrieval.py \
        --base-model Qwen/Qwen3.5-4B \
        --output-dir ./hydra_adapter \
        --lr 5e-5 --batch-size 16 --epochs 1
"""

import argparse
import os
import shutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import cast

os.environ["USE_LOCAL_DATASET"] = "0"

from datasets import Dataset, concatenate_datasets, load_dataset
from peft import LoraConfig
from transformers import TrainingArguments

# --- B200/Blackwell Monkey Patches ---

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionPatchEmbed, Qwen3_5Model

_orig_patch_forward = Qwen3_5VisionPatchEmbed.forward

def _patched_patch_forward(self, hidden_states):
    target_dtype = self.proj.weight.dtype
    hidden_states = hidden_states.reshape(
        -1,
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size,
    )
    return F.linear(
        hidden_states.to(dtype=target_dtype),
        self.proj.weight.reshape(self.embed_dim, -1),
        self.proj.bias,
    )

Qwen3_5VisionPatchEmbed.forward = _patched_patch_forward

_orig_qwen35_forward = Qwen3_5Model.forward

def _patched_qwen35_forward(self, *args, **kwargs):
    self.rope_deltas = None
    return _orig_qwen35_forward(self, *args, **kwargs)

Qwen3_5Model.forward = _patched_qwen35_forward

from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.loss.late_interaction_losses import ColbertLoss
from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor
from colpali_engine.trainer.colmodel_training import (
    ColModelTraining,
    ColModelTrainingConfig,
)


# --- Bidirectional Attention Patch ---

def patch_bidirectional_attention(model):
    text_model = model.language_model
    patched = 0
    for idx, layer in enumerate(text_model.layers):
        if layer.layer_type == "full_attention":
            _original = layer.forward

            def make_bidir(orig):
                def bidir(hidden_states, position_embeddings, attention_mask=None, **kw):
                    if (attention_mask is not None and attention_mask.ndim == 4
                            and attention_mask.dtype.is_floating_point):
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

            layer.forward = make_bidir(_original)
            patched += 1
    print(f"Patched {patched} full-attention layers to bidirectional")


# --- Dataset Loading ---

def load_retrieval_dataset():
    import pyarrow.compute as pc
    datasets_list = []

    sources = [
        ("vidore/colpali_train_set", None),
        ("openbmb/VisRAG-Ret-Train-Synthetic-data", None),
        ("openbmb/VisRAG-Ret-Train-In-domain-data", None),
    ]
    for name, config in sources:
        print(f"Loading: {name}...")
        ds = cast(Dataset, load_dataset(name, config, split="train"))
        ds = ds.select_columns(["query", "image"])
        datasets_list.append(ds)
        print(f"  -> {len(ds)} pairs")

    for lang in ["en", "de", "es", "fr", "it"]:
        print(f"Loading: llamaindex/vdr-multilingual-train ({lang})...")
        ds = cast(Dataset, load_dataset("llamaindex/vdr-multilingual-train", lang, split="train"))
        ds = ds.select_columns(["query", "image"])
        before = len(ds)
        query_arr = ds.data.table.column("query")
        valid = pc.is_valid(query_arr).to_pylist()
        ds = ds.select([i for i, v in enumerate(valid) if v])
        datasets_list.append(ds)
        print(f"  -> {len(ds)} pairs (filtered {before - len(ds)})")

    combined = concatenate_datasets(datasets_list)
    print(f"\nRetrieval pairs: {len(combined)}")
    return combined


# --- Main ---

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.197)
    p.add_argument("--max-visual-tokens", type=int, default=768)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["WANDB_MODE"] = "offline"

    # Load data
    retrieval_ds = load_retrieval_dataset()

    train_dataset = ColPaliEngineDataset(
        retrieval_ds,
        pos_target_column_name="image",
    )

    eval_dataset = ColPaliEngineDataset(
        load_dataset("vidore/colpali_train_set", split="test"),
        pos_target_column_name="image",
    )

    # Steps
    num_gpus = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
    steps = len(train_dataset) // (args.batch_size * num_gpus) * args.epochs
    warmup = max(1, int(steps * 0.08))
    print(f"\nGPUs: {num_gpus}, steps: {steps}, warmup: {warmup}")

    # Load model
    print("\nLoading model...")
    model = ColQwen3_5.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        use_cache=False,
        attn_implementation="sdpa",
        ignore_mismatched_sizes=True,
    )
    patch_bidirectional_attention(model)

    # Loss
    loss_func = ColbertLoss(
        temperature=0.02,
        normalize_scores=True,
        use_smooth_max=False,
        pos_aware_negative_filtering=False,
    )

    # Training args
    tr_args = TrainingArguments(
        output_dir=None,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        per_device_eval_batch_size=16,
        eval_strategy="steps",
        dataloader_num_workers=4,
        save_steps=500,
        logging_steps=10,
        eval_steps=500,
        warmup_steps=warmup,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        weight_decay=0.02,
        seed=args.seed,
        data_seed=args.seed,
        save_total_limit=3,
        report_to="wandb",
        bf16=True,
        ddp_find_unused_parameters=False,
    )

    # Config
    config = ColModelTrainingConfig(
        output_dir=args.output_dir,
        processor=ColQwen3_5Processor.from_pretrained(
            args.base_model,
            max_num_visual_tokens=args.max_visual_tokens,
        ),
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        run_eval=True,
        loss_func=loss_func,
        tr_args=tr_args,
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            init_lora_weights="gaussian",
            bias="none",
            task_type="FEATURE_EXTRACTION",
            target_modules="(.*(model)(?!.*visual).*(down_proj|gate_proj|up_proj|k_proj|q_proj|v_proj|o_proj|out_proj|in_proj_qkv|in_proj_a|in_proj_b|in_proj_z).*$|.*(custom_text_proj).*$)",
        ),
    )

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__), Path(config.output_dir) / Path(__file__).name)

    # Train
    trainer = ColModelTraining(config)
    trainer.train()
    trainer.save()

    # Save base lm_head alongside adapter (needed for generation at inference)
    print("Saving base lm_head...")
    from transformers import Qwen3_5ForConditionalGeneration
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16,
    )
    lm_head_path = Path(args.output_dir) / "lm_head.pt"
    torch.save(base.lm_head.state_dict(), lm_head_path)
    del base
    print(f"Saved lm_head to {lm_head_path}")

    print("Training complete.")
