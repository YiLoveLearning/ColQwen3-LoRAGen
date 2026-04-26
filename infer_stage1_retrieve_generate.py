#!/usr/bin/env python3
"""
Two-stage inference for ColQwen3 stage1 adapter:
1) Retrieval stage: LoRA ON, retrieval head ON, bidirectional attention OFF by default.
2) Generation stage: LoRA OFF, use model's native generation head (lm_head).

This script references Hydra's mode-switching idea (adapter ON/OFF per stage),
but is adapted for the local ColQwen3 stage1 setup.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, List

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    import fitz  # PyMuPDF
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Missing dependency PyMuPDF. Install with: pip install pymupdf") from exc

from train_colqwen3_lora_ddp import (
    ColQwen3Processor,
    install_retrieval_head_and_forward,
    patch_bidirectional_attention,
)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _walk_candidate_modules(obj: Any) -> List[Any]:
    queue: List[Any] = [obj]
    seen = set()
    out: List[Any] = []
    while queue:
        cur = queue.pop(0)
        if cur is None:
            continue
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        out.append(cur)
        if hasattr(cur, "get_base_model"):
            try:
                queue.append(cur.get_base_model())
            except Exception:
                pass
        for name in ("base_model", "model", "module", "vlm", "language_model"):
            if hasattr(cur, name):
                queue.append(getattr(cur, name))
    return out


def _find_attr_owner(root: Any, attr: str) -> Any | None:
    for m in _walk_candidate_modules(root):
        if hasattr(m, attr):
            return m
    return None


class Stage1RetrieverGenerator:
    def __init__(
        self,
        model_path: str,
        adapter_path: str,
        device: str,
        attn_impl: str,
        max_num_visual_tokens: int,
        embed_dim: int,
        retrieval_head_name: str,
        enable_bidirectional_attention: bool,
    ) -> None:
        self.device = resolve_device(device)
        self.retrieval_head_name = retrieval_head_name

        self.retrieval_processor = ColQwen3Processor.from_pretrained(
            model_path,
            trust_remote_code=True,
            max_num_visual_tokens=max_num_visual_tokens,
        )
        self.gen_processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        base_model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
            attn_implementation=attn_impl,
            device_map=None,
        )
        install_retrieval_head_and_forward(
            model=base_model,
            embed_dim=embed_dim,
            retrieval_head_name=retrieval_head_name,
        )
        if enable_bidirectional_attention:
            patched = patch_bidirectional_attention(base_model)
            print(f"[model] patched bidirectional layers: {patched}", flush=True)
        else:
            print("[model] bidirectional attention disabled (causal attention).", flush=True)

        self.model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=False)
        self.model = self.model.to(self.device).eval()

        self._forward_modules: List[Any] = []
        self._retrieval_forward_by_id: dict[int, Any] = {}
        for mod in _walk_candidate_modules(self.model):
            if hasattr(mod, "_orig_generation_forward"):
                self._forward_modules.append(mod)
                self._retrieval_forward_by_id[id(mod)] = mod.forward
        if not self._forward_modules:
            raise RuntimeError("Cannot locate modules that store `_orig_generation_forward`.")

        self._retrieval_head_owner = _find_attr_owner(self.model, retrieval_head_name)
        if self._retrieval_head_owner is None:
            raise RuntimeError(f"Cannot locate retrieval head `{retrieval_head_name}`.")
        self._retrieval_head = getattr(self._retrieval_head_owner, retrieval_head_name)

    def _set_retrieval_mode(self) -> None:
        self.model.enable_adapter_layers()
        for mod in self._forward_modules:
            mod.forward = self._retrieval_forward_by_id[id(mod)]

    def _set_generation_mode(self) -> None:
        self.model.disable_adapter_layers()
        for mod in self._forward_modules:
            mod.forward = mod._orig_generation_forward

    @torch.inference_mode()
    def encode_query(self, query: str) -> torch.Tensor:
        self._set_retrieval_mode()
        batch = self.retrieval_processor.process_texts(texts=[query])
        batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        model_out = self.model(**batch)
        return model_out.embeddings[0].to("cpu")

    @torch.inference_mode()
    def compute_similarity_heatmap(self, query: str, image: Image.Image) -> torch.Tensor:
        self._set_retrieval_mode()
        query_embedding = self.encode_query(query).to(self.device)
        batch = self.retrieval_processor.process_images(images=[image])
        raw_input_ids = batch["input_ids"][0].clone()
        image_grid_thw = batch.get("image_grid_thw")
        if image_grid_thw is None:
            raise RuntimeError("retrieval processor did not return image_grid_thw")

        batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        model_out = self.model(**batch)
        image_token_id = self.retrieval_processor.image_token_id
        image_mask = raw_input_ids == image_token_id
        image_embeddings = model_out.embeddings[0][image_mask.to(self.device)]

        grid = image_grid_thw[0].detach().cpu()
        grid_h = int(grid[1].item())
        grid_w = int(grid[2].item())
        merge_size = getattr(self.retrieval_processor.image_processor, "merge_size", None) or getattr(
            self.retrieval_processor.image_processor,
            "spatial_merge_size",
            None,
        )
        if merge_size is None:
            raise RuntimeError("image processor is missing merge_size/spatial_merge_size")
        grid_h = max(1, grid_h // int(merge_size))
        grid_w = max(1, grid_w // int(merge_size))
        expected_tokens = grid_h * grid_w
        if image_embeddings.shape[0] != expected_tokens:
            raise RuntimeError(
                f"image token count mismatch: got {image_embeddings.shape[0]}, expected {expected_tokens}"
            )

        similarities = torch.einsum("qd,pd->qp", query_embedding.float(), image_embeddings.float())
        heatmap = similarities.max(dim=0).values.reshape(grid_h, grid_w)
        heatmap = heatmap.detach().float().cpu()
        heatmap_min = heatmap.min()
        heatmap_max = heatmap.max()
        return (heatmap - heatmap_min) / (heatmap_max - heatmap_min + 1e-8)

    @torch.inference_mode()
    def generate(self, image: Image.Image, user_prompt: str, max_new_tokens: int = 256) -> str:
        self._set_generation_mode()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": user_prompt},
                ],
            }
        ]
        text = self.gen_processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.gen_processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}

        try:
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )
            prompt_len = inputs["input_ids"].shape[1]
            answer_ids = generated_ids[:, prompt_len:]
            answer = self.gen_processor.batch_decode(answer_ids, skip_special_tokens=True)[0]
            return answer.strip()
        finally:
            self._set_retrieval_mode()


def render_pdf_page(pdf_path: Path, page_index: int, dpi: int) -> Image.Image:
    doc = fitz.open(pdf_path)
    try:
        if page_index < 0 or page_index >= doc.page_count:
            raise IndexError(f"page_index out of range: {page_index} (total={doc.page_count})")
        zoom = dpi / 72.0
        pix = doc.load_page(page_index).get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return img
    finally:
        doc.close()


def load_embeddings_from_index(index_path: Path) -> tuple[List[torch.Tensor], List[dict[str, Any]]]:
    payload = torch.load(index_path, map_location="cpu")
    page_embeddings: List[torch.Tensor] = payload.get("page_embeddings", [])
    if not page_embeddings:
        raise SystemExit(f"index has no page embeddings: {index_path}")

    pdf_path = Path(payload.get("pdf_path", "")).expanduser().resolve()
    if not pdf_path.exists():
        raise SystemExit(f"pdf_path in index not found: {pdf_path} (from {index_path})")

    meta: List[dict[str, Any]] = []
    for page_idx in range(len(page_embeddings)):
        meta.append(
            {
                "index_file": str(index_path),
                "pdf_path": str(pdf_path),
                "page_index": page_idx,
                "page_no": page_idx + 1,
            }
        )
    # Keep retrieval scoring dtype consistent with processor.score_multi_vector().
    page_embeddings = [emb.float().cpu() for emb in page_embeddings]
    return page_embeddings, meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage1 retrieval+generation inference (LoRA ON for retrieval, OFF for generation).")
    p.add_argument("--model-path", default="./models/base_models/qwen3-vl-4b-instruct")
    p.add_argument("--adapter-path", default="./outputs/stage1_base_retriever/adapter_latest")
    p.add_argument("--index", default="", help="Path to one existing PDF index (.pt).")
    p.add_argument("--index-dir", default="", help="Directory of per-PDF index files (.pt).")
    p.add_argument("--top-k", type=int, default=3, help="How many retrieved pages to print.")
    p.add_argument("--retrieved-index", type=int, default=0, help="Which retrieved page to use for generation (0-based).")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    p.add_argument("--max-num-visual-tokens", type=int, default=1280)
    p.add_argument("--embed-dim", type=int, default=320)
    p.add_argument("--retrieval-head-name", default="custom_text_proj")
    p.add_argument(
        "--enable-bidirectional-attention",
        type=int,
        default=0,
        choices=[0, 1],
        help="Keep 0 for causal attention (as requested).",
    )
    p.add_argument(
        "--generation-prompt-template",
        default=(
            "You are a document assistant. Read this retrieved page and answer the question.\n"
            "Question: {query}\n"
            "If the answer is not present on this page, say you are not sure."
        ),
    )
    p.add_argument("--dpi", type=int, default=144, help="PDF page render DPI for generation stage.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.index) == bool(args.index_dir):
        raise SystemExit("Please set exactly one of --index or --index-dir.")

    all_embeddings: List[torch.Tensor] = []
    all_meta: List[dict[str, Any]] = []

    if args.index:
        index_path = Path(args.index).resolve()
        if not index_path.exists():
            raise SystemExit(f"index file not found: {index_path}")
        embs, meta = load_embeddings_from_index(index_path)
        all_embeddings.extend(embs)
        all_meta.extend(meta)
        print(f"[data] index={index_path}", flush=True)
        print(f"[data] pdf={meta[0]['pdf_path']}", flush=True)
        print(f"[data] pages={len(embs)}", flush=True)
    else:
        index_dir = Path(args.index_dir).resolve()
        if not index_dir.is_dir():
            raise SystemExit(f"index-dir not found: {index_dir}")
        pt_files = sorted(index_dir.glob("*.pt"))
        if not pt_files:
            raise SystemExit(f"no .pt index files under: {index_dir}")
        for pt in pt_files:
            embs, meta = load_embeddings_from_index(pt)
            all_embeddings.extend(embs)
            all_meta.extend(meta)
        print(f"[data] index_dir={index_dir}", flush=True)
        print(f"[data] index_files={len(pt_files)}", flush=True)
        print(f"[data] total_pages={len(all_embeddings)}", flush=True)

    engine = Stage1RetrieverGenerator(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        device=args.device,
        attn_impl=args.attn_impl,
        max_num_visual_tokens=args.max_num_visual_tokens,
        embed_dim=args.embed_dim,
        retrieval_head_name=args.retrieval_head_name,
        enable_bidirectional_attention=args.enable_bidirectional_attention == 1,
    )

    print("进入交互提问模式（检索范围为当前索引/索引目录中的所有页面），输入 exit 退出。", flush=True)
    while True:
        try:
            query = input("\n请输入 query: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n退出。", flush=True)
            return
        if not query:
            print("query 不能为空。", flush=True)
            continue
        if query.lower() in {"exit", "quit", ":q"}:
            print("退出。", flush=True)
            return

        print("[stage] retrieval (LoRA ON)", flush=True)
        query_embedding = engine.encode_query(query).float().cpu()
        scores = engine.retrieval_processor.score_multi_vector([query_embedding], all_embeddings)[0]

        top_k = min(args.top_k, scores.shape[0])
        top_scores, top_indices = torch.topk(scores, k=top_k)

        print("\n===== Retrieval TopK =====", flush=True)
        for rank, (idx, score) in enumerate(zip(top_indices.tolist(), top_scores.tolist()), start=1):
            m = all_meta[idx]
            pdf_name = Path(m["pdf_path"]).name
            print(f"{rank:>2}. score={score:.4f} pdf={pdf_name} page={m['page_no']}", flush=True)

        use_rank = max(0, min(args.retrieved_index, top_k - 1))
        chosen_idx = int(top_indices[use_rank].item())
        chosen_meta = all_meta[chosen_idx]
        chosen_pdf_path = Path(chosen_meta["pdf_path"])
        chosen_page_no = int(chosen_meta["page_no"])
        chosen_image = render_pdf_page(pdf_path=chosen_pdf_path, page_index=int(chosen_meta["page_index"]), dpi=args.dpi)

        gen_prompt = args.generation_prompt_template.format(query=query)
        print("\n[stage] generation (LoRA OFF, generation head)", flush=True)
        answer = engine.generate(
            image=chosen_image,
            user_prompt=gen_prompt,
            max_new_tokens=args.max_new_tokens,
        )

        print("\n===== Final Output =====", flush=True)
        print(f"query: {query}", flush=True)
        print(f"chosen_pdf: {chosen_pdf_path}", flush=True)
        print(f"chosen_page: {chosen_page_no}", flush=True)
        print("answer:", flush=True)
        print(answer, flush=True)


if __name__ == "__main__":
    main()
