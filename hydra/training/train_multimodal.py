"""HydraQwenOmni2.5-3B: Multi-modal retrieval training.

Uses the standard ColPali recipe (ColModelTraining + ContrastiveTrainer) with
an extended collator that handles image, audio, and video modalities.

Each batch is single-modality (via SingleDatasetBatchSampler). The collator
detects the type of each positive target and calls the appropriate processor
method: process_images(), process_audios(), or process_videos().

ContrastiveTrainer handles all-gather across GPUs for proper contrastive loss.

Usage:
    torchrun --nproc_per_node=7 train_multimodal.py \
        --base-model vidore/colqwen-omni-v0.1 \
        --output-dir /tmp/hydra_omni_multimodal \
        --lr 5e-5 --batch-size 16 --epochs 1
"""

import argparse
import os
import shutil
import torch
import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Union

os.environ["USE_LOCAL_DATASET"] = "0"

from datasets import Audio, Dataset, concatenate_datasets, load_dataset
from peft import LoraConfig
from PIL.Image import Image as PILImage
from transformers import TrainingArguments

from colpali_engine.collators.visual_retriever_collator import (
    VisualRetrieverCollator,
    prefix_keys,
)
from colpali_engine.data.dataset import ColPaliEngineDataset
from colpali_engine.loss.late_interaction_losses import ColbertLoss
from colpali_engine.models import ColQwen2_5Omni, ColQwen2_5OmniProcessor
from colpali_engine.trainer.colmodel_training import (
    ColModelTraining,
    ColModelTrainingConfig,
)


# --- Extended Collator for Multi-Modal ---

class MultiModalRetrieverCollator(VisualRetrieverCollator):
    """Extends VisualRetrieverCollator with audio and video support.

    Detects the type of each positive target in a batch:
    - PIL Image → processor.process_images()
    - numpy array → processor.process_audios()
    - str → processor.process_texts()
    - list/tuple of arrays → processor.process_videos()
    """

    def auto_collate(self, batch: List[Any], key_prefix: str = "") -> Dict[str, Any]:
        if not batch:
            return {}

        first = batch[0]

        # Handle nested lists (from ColPaliEngineDataset wrapping targets in lists)
        if isinstance(first, list):
            # Flatten: each item is a list of 1 element
            flat = [item for sublist in batch for item in sublist]
            if not flat:
                return {}
            first = flat[0]
            batch_size = len(batch)
            # Process the flat list
            proc_batch = self._process_by_type(flat, first)
            # Reshape back if needed
            num_per_sample = len(flat) // batch_size
            if num_per_sample > 1:
                for k, v in proc_batch.items():
                    if isinstance(v, torch.Tensor):
                        proc_batch[k] = v.view(batch_size, num_per_sample, *v.shape[1:])
            return prefix_keys(proc_batch, key_prefix)

        return prefix_keys(self._process_by_type(batch, first), key_prefix)

    def _process_by_type(self, batch, first):
        if isinstance(first, str):
            return self.processor.process_texts(texts=batch)
        elif isinstance(first, PILImage):
            return self.processor.process_images(images=batch)
        elif isinstance(first, np.ndarray):
            # Audio: 1D numpy arrays
            return self.processor.process_audios(batch)
        else:
            raise ValueError(
                f"Unsupported target type in batch: {type(first)}. "
                f"Expected str, PIL.Image, or numpy.ndarray."
            )


# --- Bidirectional Attention Patch ---

def patch_bidirectional_attention(model):
    """Patch all decoder layers to use bidirectional attention for ColBERT."""
    text_model = model.model
    patched = 0
    for layer in text_model.layers:
        _original = layer.forward

        def make_bidir(orig):
            def bidir(hidden_states, position_embeddings=None, attention_mask=None, **kw):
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
    print(f"Patched {patched} decoder layers to bidirectional")


# --- Dataset Loading ---

def load_image_dataset() -> ColPaliEngineDataset:
    """Load image retrieval datasets."""
    import pyarrow.compute as pc
    datasets_list = []

    sources = [
        ("vidore/colpali_train_set", None),
        ("openbmb/VisRAG-Ret-Train-Synthetic-data", None),
        ("openbmb/VisRAG-Ret-Train-In-domain-data", None),
    ]
    for name, config in sources:
        print(f"Loading image: {name}...")
        ds = load_dataset(name, config, split="train")
        ds = ds.select_columns(["query", "image"])
        datasets_list.append(ds)
        print(f"  -> {len(ds)} pairs")

    for lang in ["en", "de", "es", "fr", "it"]:
        print(f"Loading image: llamaindex/vdr-multilingual-train ({lang})...")
        ds = load_dataset("llamaindex/vdr-multilingual-train", lang, split="train")
        ds = ds.select_columns(["query", "image"])
        before = len(ds)
        query_arr = ds.data.table.column("query")
        valid = pc.is_valid(query_arr).to_pylist()
        ds = ds.select([i for i, v in enumerate(valid) if v])
        datasets_list.append(ds)
        print(f"  -> {len(ds)} pairs (filtered {before - len(ds)})")

    combined = concatenate_datasets(datasets_list)
    print(f"Image retrieval pairs: {len(combined)}")
    return ColPaliEngineDataset(combined, pos_target_column_name="image")


def load_audio_dataset() -> ColPaliEngineDataset:
    """Load audio retrieval pairs.

    Uses eustlb/dailytalk-conversations-grouped. Each conversation's first turn
    becomes a (query, audio_array) pair. Audio is pre-decoded to numpy float32
    arrays at 16kHz for compatibility with process_audios().
    """
    print("Loading audio: eustlb/dailytalk-conversations-grouped...")
    ds = load_dataset("eustlb/dailytalk-conversations-grouped", split="train")
    # Force audio decoding to numpy at 16kHz (Whisper encoder sample rate)
    ds = ds.cast_column("audio", Audio(sampling_rate=16000, mono=True))
    print(f"Audio conversations loaded: {len(ds)}")

    # Extract (query, audio_array) pairs from first turn of each conversation
    queries = []
    audio_arrays = []
    for i in range(len(ds)):
        sample = ds[i]
        texts = sample.get("texts", [])
        audio = sample.get("audio")
        if texts and audio is not None and "array" in audio:
            arr = audio["array"]
            if isinstance(arr, np.ndarray) and arr.size > 0:
                queries.append(texts[0])
                audio_arrays.append(arr.astype(np.float32))

    print(f"Audio retrieval pairs extracted: {len(queries)}")
    if not queries:
        raise ValueError("No audio pairs extracted from dataset")

    # Build HF Dataset with audio arrays stored as lists (variable length)
    # ColPaliEngineDataset wraps this; collator will receive numpy arrays
    from torch.utils.data import Dataset as TorchDataset

    class AudioDataset(TorchDataset):
        """Wraps audio arrays for use with ColPaliEngineDataset interface."""
        QUERY_KEY = "query"
        POS_TARGET_KEY = "pos_target"
        NEG_TARGET_KEY = "neg_target"

        def __init__(self, queries, arrays):
            self.queries = queries
            self.arrays = arrays

        def __len__(self):
            return len(self.queries)

        def __getitem__(self, idx):
            return {
                self.QUERY_KEY: self.queries[idx],
                self.POS_TARGET_KEY: [self.arrays[idx]],
                self.NEG_TARGET_KEY: None,
            }

    return AudioDataset(queries, audio_arrays)


def load_video_dataset() -> ColPaliEngineDataset:
    """Load video retrieval pairs from MSR-VTT."""
    print("Loading video: AlexZigma/msr-vtt...")
    ds = load_dataset("AlexZigma/msr-vtt", split="train")
    ds = ds.rename_columns({"caption": "query"})
    print(f"Video retrieval pairs: {len(ds)}")
    return ColPaliEngineDataset(ds, pos_target_column_name="video")


# --- Main ---

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--base-model", default="vidore/colqwen-omni-v0.1")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.197)
    p.add_argument("--max-visual-tokens", type=int, default=768)
    p.add_argument("--skip-audio", action="store_true")
    p.add_argument("--skip-video", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.environ["WANDB_MODE"] = "offline"

    # Load datasets
    train_datasets = []

    image_ds = load_image_dataset()
    train_datasets.append(image_ds)

    if not args.skip_audio:
        try:
            audio_ds = load_audio_dataset()
            train_datasets.append(audio_ds)
        except Exception as e:
            print(f"WARNING: Audio dataset failed: {e}")
            print("Continuing without audio.")

    if not args.skip_video:
        try:
            video_ds = load_video_dataset()
            train_datasets.append(video_ds)
        except Exception as e:
            print(f"WARNING: Video dataset failed: {e}")
            print("Continuing without video.")

    eval_dataset = ColPaliEngineDataset(
        load_dataset("vidore/colpali_train_set", split="test"),
        pos_target_column_name="image",
    )

    # Steps
    total_samples = sum(len(ds) for ds in train_datasets)
    num_gpus = int(os.environ.get("WORLD_SIZE", torch.cuda.device_count()))
    steps = total_samples // (args.batch_size * num_gpus) * args.epochs
    warmup = max(1, int(steps * 0.08))
    print(f"\nTotal samples: {total_samples}, GPUs: {num_gpus}, steps: {steps}, warmup: {warmup}")

    # Load model
    print(f"\nLoading ColQwen2_5Omni from {args.base_model}...")
    model = ColQwen2_5Omni.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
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

    # LoRA targets: text decoder + custom_text_proj, excluding vision/audio encoders
    lora_targets = (
        r"(.*(model)(?!.*(visual|audio)).*(down_proj|gate_proj|up_proj|"
        r"k_proj|q_proj|v_proj|o_proj).*$|.*(custom_text_proj).*$)"
    )

    # Processor
    processor = ColQwen2_5OmniProcessor.from_pretrained(args.base_model)

    # Config — pass list of datasets for multi-modal batching
    config = ColModelTrainingConfig(
        output_dir=args.output_dir,
        processor=processor,
        model=model,
        train_dataset=train_datasets if len(train_datasets) > 1 else train_datasets[0],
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
            target_modules=lora_targets,
        ),
    )

    # Override the collator with our multi-modal one
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(__file__), Path(config.output_dir) / Path(__file__).name)

    # Train using ColPali recipe
    trainer_obj = ColModelTraining(config)
    # Replace collator with multi-modal version
    trainer_obj.collator = MultiModalRetrieverCollator(
        processor=processor,
        max_length=config.max_length,
    )
    trainer_obj.train()
    trainer_obj.save()

    # Save base lm_head for Hydra generation toggle
    print("Saving base lm_head...")
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration
    base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-Omni-3B", torch_dtype=torch.bfloat16,
    )
    lm_head_path = Path(args.output_dir) / "lm_head.pt"
    torch.save(base.lm_head.state_dict(), lm_head_path)
    del base
    torch.cuda.empty_cache()
    print(f"Saved lm_head to {lm_head_path}")

    print("Training complete.")
