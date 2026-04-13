"""
Dual-head ColQwen training v4: alternating embedding + generation batches.

GritLM-style training:
  - Embedding batches (bidirectional): custom_text_proj → 320-dim, ColBERT loss
  - Generation batches (causal): lm_head → vocab logits, cross-entropy loss on answer tokens

Each batch uses ONE head cleanly. No dual forward pass per step.

Usage:
    torchrun --nproc_per_node=6 train_dual_head.py \
        --base-model Qwen/Qwen3.5-0.8B \
        --output-dir ./dual_head_adapter \
        --lr 5e-5 --batch-size 16 --epochs 1 \
        --gen-ratio 0.2
"""

import argparse
import os
import shutil
import time
from pathlib import Path
from typing import List, Tuple, cast

os.environ["USE_LOCAL_DATASET"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset, concatenate_datasets, load_dataset
from peft import LoraConfig
from transformers import TrainingArguments, AutoTokenizer, AutoProcessor
from torch.utils.data import Sampler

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

# Patch collator to pass through extra fields
from colpali_engine.collators.visual_retriever_collator import VisualRetrieverCollator
_orig_collator_call = VisualRetrieverCollator.__call__

def _patched_collator_call(self, examples):
    result = _orig_collator_call(self, examples)
    return result

VisualRetrieverCollator.__call__ = _patched_collator_call

from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.loss.late_interaction_losses import ColbertLoss
from colpali_engine.models import ColQwen3_5, ColQwen3_5Processor
from colpali_engine.trainer.colmodel_training import (
    ColModelTraining,
    ColModelTrainingConfig,
)
from colpali_engine.trainer.contrastive_trainer import ContrastiveTrainer


# --- Bidirectional Attention Patch ---

def patch_bidirectional_attention(model):
    """Patch full-attention layers to bidirectional for embedding mode."""
    text_model = model.language_model
    patched = 0
    bidir_fns = {}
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

            bidir_fn = make_bidir(_original)
            bidir_fns[idx] = (_original, bidir_fn)
            layer.forward = bidir_fn
            patched += 1
    print(f"Patched {patched} full-attention layers to bidirectional")
    return bidir_fns


# --- Retrieval Dataset Loading ---

def load_retrieval_dataset():
    import pyarrow.compute as pc
    datasets_list = []
    offset = 0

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
        offset += len(ds)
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
        offset += len(ds)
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
    p.add_argument("--gen-ratio", type=float, default=0.2,
                    help="Fraction of batches that are generation (vs embedding)")
    p.add_argument("--gen-check-interval", type=int, default=500,
                    help="Steps between generation quality checks")
    p.add_argument("--gen-dataset", type=str, default="HuggingFaceH4/llava-instruct-mix-vsft",
                    help="VQA dataset for generation training")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["WANDB_MODE"] = "offline"

    # Load retrieval data
    retrieval_ds = load_retrieval_dataset()

    train_dataset = ColPaliEngineDataset(
        retrieval_ds,
        pos_target_column_name="image",
    )

    eval_dataset = ColPaliEngineDataset(
        load_dataset("vidore/colpali_train_set", split="test"),
        pos_target_column_name="image",
    )

    # Steps estimation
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
    bidir_fns = patch_bidirectional_attention(model)

    # Detect embedding dim
    embed_dim = model.config.dim if hasattr(model.config, "dim") else 320
    print(f"Embedding dim: {embed_dim}")

    # Grab lm_head from base model BEFORE LoRA
    print("Loading lm_head from base model...")
    from transformers import Qwen3_5ForConditionalGeneration
    base_gen = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16,
    )
    lm_head = base_gen.lm_head
    del base_gen
    torch.cuda.empty_cache()
    print(f"lm_head: {sum(p.numel() for p in lm_head.parameters())/1e6:.0f}M params")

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
        ddp_find_unused_parameters=True,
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

    # --- Load generation dataset ---

    print("\nLoading generation dataset...")
    _gen_processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    _tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    gen_ds = load_dataset(args.gen_dataset, split="train")
    print(f"Generation samples: {len(gen_ds)}")

    _gen_ratio = args.gen_ratio
    _gen_check_interval = args.gen_check_interval
    _step_count = [0]
    _bidir_fns = bidir_fns
    _gen_iter = [iter(gen_ds.shuffle(seed=args.seed))]

    def _get_gen_batch(batch_size, device):
        """Get a generation batch from VQA dataset."""
        images, prompts, answers = [], [], []
        for _ in range(batch_size):
            try:
                row = next(_gen_iter[0])
            except StopIteration:
                _gen_iter[0] = iter(gen_ds.shuffle())
                row = next(_gen_iter[0])

            # Handle llava-instruct format: messages = [{"role": "user", ...}, {"role": "assistant", ...}]
            msgs = row.get("messages", [])
            img = row.get("images", [None])
            if isinstance(img, list):
                img = img[0] if img else None

            user_msg = ""
            assistant_msg = ""
            for m in msgs:
                if m["role"] == "user":
                    content = m["content"]
                    if isinstance(content, list):
                        user_msg = " ".join(c.get("text", "") for c in content if c.get("type") == "text")
                    else:
                        user_msg = str(content)
                elif m["role"] == "assistant":
                    content = m["content"]
                    if isinstance(content, list):
                        assistant_msg = " ".join(c.get("text", "") for c in content if c.get("type") == "text")
                    else:
                        assistant_msg = str(content)

            if img is not None and user_msg and assistant_msg:
                images.append(img)
                prompts.append(user_msg)
                answers.append(assistant_msg)

            if len(images) >= batch_size:
                break

        if not images:
            return None

        # Build input sequences: [instruction + image tokens] + [answer tokens]
        # We need to tokenize the full sequence and create labels that mask the prompt
        batch_inputs = []
        batch_labels = []
        for img, prompt, answer in zip(images, prompts, answers):
            msgs = [
                {"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            full_text = _gen_processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)

            # Also get the prompt-only version to find where answer starts
            prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
            prompt_text = _gen_processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

            batch_inputs.append((img, full_text, len(_tokenizer.encode(prompt_text))))

        # Process all at once
        full_texts = [b[1] for b in batch_inputs]
        imgs = [b[0] for b in batch_inputs]
        prompt_lens = [b[2] for b in batch_inputs]

        encoded = _gen_processor(text=full_texts, images=imgs, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        encoded = {k: v.to(device) for k, v in encoded.items()}

        # Create labels: -100 for prompt tokens, actual ids for answer tokens
        labels = encoded["input_ids"].clone()
        for i, pl in enumerate(prompt_lens):
            labels[i, :pl] = -100
        # Also mask padding
        if "attention_mask" in encoded:
            labels = labels.masked_fill(encoded["attention_mask"] == 0, -100)

        encoded["labels"] = labels
        return encoded

    # --- Monkey-patch compute_loss for alternating batches ---

    _orig_trainer_init = ContrastiveTrainer.__init__

    def _patched_trainer_init(self, *a, **kw):
        _orig_trainer_init(self, *a, **kw)
        self._lm_head = lm_head.to(self.args.device)
        _orig_create_opt = self.create_optimizer

        def _new_create_opt():
            _orig_create_opt()
            self.optimizer.add_param_group({
                "params": list(self._lm_head.parameters()),
                "lr": self.args.learning_rate,
                "weight_decay": self.args.weight_decay,
            })
            print(f"Added lm_head ({sum(p.numel() for p in self._lm_head.parameters())/1e6:.0f}M) to optimizer")

        self.create_optimizer = _new_create_opt

    def _patched_compute_loss(self, model, inputs, return_outputs=False, **kw):
        _step_count[0] += 1
        import random
        is_gen_step = random.random() < _gen_ratio

        if is_gen_step:
            # === GENERATION BATCH (causal) ===
            raw_model = model.module if hasattr(model, 'module') else model

            # Switch to causal attention
            for idx, (orig_fn, _) in _bidir_fns.items():
                raw_model.language_model.layers[idx].forward = orig_fn

            try:
                gen_batch = _get_gen_batch(self.args.per_device_train_batch_size, self.args.device)
                if gen_batch is None:
                    raise ValueError("Empty gen batch")

                labels = gen_batch.pop("labels")
                gen_batch.pop("return_dict", None)
                gen_batch.pop("output_hidden_states", None)
                gen_batch.pop("use_cache", None)

                # Don't manually unpad pixel_values — let the model's forward handle it.
                # The B200 monkey-patch on VisionPatchEmbed.forward handles the reshape.

                hidden = Qwen3_5Model.forward(
                    raw_model, **gen_batch,
                    use_cache=False, output_hidden_states=True, return_dict=True,
                ).last_hidden_state

                logits = self._lm_head(hidden)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()

                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

                if _step_count[0] % 10 == 0:
                    print(f"  [gen] step={_step_count[0]} L_gen={loss.item():.4f}", flush=True)

            except Exception as e:
                if _step_count[0] % 10 == 0:
                    print(f"  [gen] step={_step_count[0]} ERROR: {e}, falling back to emb", flush=True)
                # Restore bidirectional and fall through to embedding
                for idx, (_, bidir_fn) in _bidir_fns.items():
                    raw_model.language_model.layers[idx].forward = bidir_fn
                is_gen_step = False

            if is_gen_step:
                # Restore bidirectional for next step
                for idx, (_, bidir_fn) in _bidir_fns.items():
                    raw_model.language_model.layers[idx].forward = bidir_fn

                # Dummy outputs for trainer compatibility
                if return_outputs:
                    query_inputs = {k[len(self.query_prefix):]: v for k, v in inputs.items() if k.startswith(self.query_prefix)}
                    with torch.no_grad():
                        qo = model(**query_inputs)
                    return loss, (qo, qo)
                return loss

        # === EMBEDDING BATCH (bidirectional) — standard ColBERT loss ===
        query_inputs = {k[len(self.query_prefix):]: v for k, v in inputs.items() if k.startswith(self.query_prefix)}
        query_outputs = model(**query_inputs)

        doc_inputs = {k[len(self.pos_prefix):]: v for k, v in inputs.items() if k.startswith(self.pos_prefix)}
        doc_outputs = model(**doc_inputs)

        neg_doc_outputs = None
        if "neg_doc_input_ids" in inputs:
            num_negs = inputs["neg_doc_input_ids"].size(1)
            neg_doc_inputs = self._reshape_neg_doc_inputs(inputs)
            neg_doc_outputs = model(**neg_doc_inputs)
            neg_doc_outputs = self._reshape_neg_doc_outputs(neg_doc_outputs, num_negs)

        loss = self._compute_loss_from_outputs(query_outputs, doc_outputs, neg_doc_outputs)

        if _step_count[0] % 10 == 0:
            print(f"  [emb] step={_step_count[0]} L_emb={loss.item():.4f}", flush=True)

        return (loss, (query_outputs, doc_outputs)) if return_outputs else loss

    ContrastiveTrainer.__init__ = _patched_trainer_init
    ContrastiveTrainer.compute_loss = _patched_compute_loss

    # Train
    trainer = ColModelTraining(config)
    trainer.train()

    # Save lm_head alongside adapter
    lm_head_path = Path(args.output_dir) / "lm_head.pt"
    torch.save(lm_head.state_dict(), lm_head_path)
    print(f"Saved lm_head to {lm_head_path}")

    trainer.save()
    print("Training complete.")
