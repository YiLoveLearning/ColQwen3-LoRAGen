#!/usr/bin/env python3
"""
PDF page retrieval with Tomoro ColQwen3.

Workflow:
1) Build index: split PDF into page images, encode each page, save embeddings.
2) Query index: encode question, score against page embeddings, return top pages.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Any, Dict, List

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText

from cli.train_colqwen3_lora_ddp import install_retrieval_head_and_forward, patch_bidirectional_attention
from tomoro_core.processing_colqwen3 import ColQwen3Processor

try:
    import fitz  # PyMuPDF
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "缺少依赖 PyMuPDF。请先安装: pip install pymupdf"
    ) from exc


def resolve_device(user_device: str) -> str:
    if user_device != "auto":
        return user_device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model_and_processor(
    base_model_path: str,
    adapter_path: str,
    device: str,
    max_visual_tokens: int,
    attn_impl: str,
    embed_dim: int,
    retrieval_head_name: str,
    enable_bidirectional_attention: bool,
):
    processor = ColQwen3Processor.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        max_num_visual_tokens=max_visual_tokens,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        attn_implementation=attn_impl,
        device_map=None,
    )
    install_retrieval_head_and_forward(
        model=model,
        embed_dim=embed_dim,
        retrieval_head_name=retrieval_head_name,
    )
    if enable_bidirectional_attention:
        patched = patch_bidirectional_attention(model)
        print(f"[model] patched bidirectional layers: {patched}")
    model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model = model.to(device).eval()
    return processor, model


def render_pdf_pages(pdf_path: Path, dpi: int) -> list[Image.Image]:
    doc = fitz.open(pdf_path)
    try:
        images: list[Image.Image] = []
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        for i in range(doc.page_count):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        return images
    finally:
        doc.close()


def encode_images(
    images: list[Image.Image],
    processor: Any,
    model: Any,
    device: str,
    batch_size: int,
) -> list[torch.Tensor]:
    outputs: list[torch.Tensor] = []
    for start in range(0, len(images), batch_size):
        batch_imgs = images[start : start + batch_size]
        features = processor.process_images(images=batch_imgs)
        features = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in features.items()
        }
        with torch.inference_mode():
            out = model(**features)
            vecs = out.embeddings.to(torch.bfloat16).cpu()
        outputs.extend(vecs)
        print(f"[build] encoded pages {start + 1}-{start + len(batch_imgs)} / {len(images)}")
    return outputs


def encode_query(
    question: str,
    processor: Any,
    model: Any,
    device: str,
) -> torch.Tensor:
    batch = processor.process_texts(texts=[question])
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.inference_mode():
        out = model(**batch)
        q = out.embeddings.to(torch.bfloat16).cpu()
    return q[0]


def build_index(args: argparse.Namespace) -> None:
    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists():
        raise SystemExit(f"找不到 PDF: {pdf_path}")

    index_path = Path(args.index).expanduser().resolve()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"[build] device={device}, base_model={args.model}, adapter={args.adapter_path}")
    processor, model = load_model_and_processor(
        base_model_path=args.model,
        adapter_path=args.adapter_path,
        device=device,
        max_visual_tokens=args.max_visual_tokens,
        attn_impl=args.attn_impl,
        embed_dim=args.embed_dim,
        retrieval_head_name=args.retrieval_head_name,
        enable_bidirectional_attention=args.enable_bidirectional_attention == 1,
    )

    print(f"[build] rendering PDF pages: {pdf_path}")
    page_images = render_pdf_pages(pdf_path, dpi=args.dpi)
    if not page_images:
        raise SystemExit("PDF 没有可用页面。")

    page_embeddings = encode_images(
        images=page_images,
        processor=processor,
        model=model,
        device=device,
        batch_size=args.image_batch_size,
    )

    payload = {
        "pdf_path": str(pdf_path),
        "base_model_path": args.model,
        "adapter_path": args.adapter_path,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "dpi": args.dpi,
        "max_visual_tokens": args.max_visual_tokens,
        "num_pages": len(page_embeddings),
        "page_embeddings": page_embeddings,
    }
    torch.save(payload, index_path)
    print(f"[build] saved index: {index_path} (pages={len(page_embeddings)})")


def query_index(args: argparse.Namespace) -> None:
    index_path = Path(args.index).expanduser().resolve()
    if not index_path.exists():
        raise SystemExit(f"找不到索引文件: {index_path}，请先执行 build。")

    payload = torch.load(index_path, map_location="cpu")
    page_embeddings: list[torch.Tensor] = payload["page_embeddings"]
    if not page_embeddings:
        raise SystemExit("索引为空，无法检索。")

    device = resolve_device(args.device)
    model_path = args.model if args.model else payload.get("base_model_path")
    adapter_path = args.adapter_path if args.adapter_path else payload.get("adapter_path")
    if not model_path or not adapter_path:
        raise SystemExit("索引中缺少模型信息，请通过 --model 指定模型路径。")

    print(f"[query] device={device}, base_model={model_path}, adapter={adapter_path}")
    processor, model = load_model_and_processor(
        base_model_path=model_path,
        adapter_path=adapter_path,
        device=device,
        max_visual_tokens=args.max_visual_tokens,
        attn_impl=args.attn_impl,
        embed_dim=args.embed_dim,
        retrieval_head_name=args.retrieval_head_name,
        enable_bidirectional_attention=args.enable_bidirectional_attention == 1,
    )

    def run_single_query(question: str) -> None:
        q_emb = encode_query(question, processor, model, device)
        scores = processor.score_multi_vector([q_emb], page_embeddings)
        score_vec = scores[0]
        k = min(args.top_k, score_vec.shape[0])
        top_scores, top_idx = torch.topk(score_vec, k=k)

        print("\n===== 检索结果 =====")
        print(f"问题: {question}")
        print(f"PDF: {payload.get('pdf_path')}")
        print(f"总页数: {payload.get('num_pages')}")
        for rank, (idx, score) in enumerate(zip(top_idx.tolist(), top_scores.tolist()), start=1):
            page_no = idx + 1  # convert 0-based to 1-based page number
            print(f"{rank:>2}. page={page_no:>4} score={score:.4f}")

    if args.question:
        run_single_query(args.question.strip())
        return

    print("已进入循环问答模式，按 Ctrl+C 结束。")
    while True:
        try:
            question = input("\n请输入问题: ").strip()
        except EOFError:
            print("\n检测到输入结束，已退出。")
            return
        except KeyboardInterrupt:
            print("\n已退出。")
            return

        if not question:
            print("问题不能为空，请重新输入。")
            continue
        run_single_query(question)


def query_all_indices(args: argparse.Namespace) -> None:
    index_dir = Path(args.index_dir).expanduser().resolve()
    if not index_dir.is_dir():
        raise SystemExit(f"索引目录不存在: {index_dir}")

    pt_files = sorted(index_dir.glob("*.pt"))
    if not pt_files:
        raise SystemExit(f"目录下没有 .pt 索引: {index_dir}")

    all_embeddings: List[torch.Tensor] = []
    meta: List[Dict[str, Any]] = []
    first_payload: Dict[str, Any] | None = None

    for pt in pt_files:
        payload = torch.load(pt, map_location="cpu")
        if first_payload is None:
            first_payload = payload
        embs: List[torch.Tensor] = payload["page_embeddings"]
        pdf_path = str(payload.get("pdf_path", pt.stem))
        for page_i, emb in enumerate(embs):
            all_embeddings.append(emb)
            meta.append(
                {
                    "pdf_path": pdf_path,
                    "page_no": page_i + 1,
                    "index_file": str(pt),
                }
            )

    if not all_embeddings or first_payload is None:
        raise SystemExit("合并后索引为空。")

    print(
        f"[query-all] loaded {len(pt_files)} index file(s), "
        f"total pages (vectors)={len(all_embeddings)}"
    )

    device = resolve_device(args.device)
    model_path = args.model
    adapter_path = args.adapter_path
    if not model_path or not adapter_path:
        model_path = model_path or first_payload.get("base_model_path") or first_payload.get("model")
        adapter_path = adapter_path or first_payload.get("adapter_path")
    if not model_path or not adapter_path:
        raise SystemExit("请通过 --model 与 --adapter-path 指定模型。")

    print(f"[query-all] device={device}, base_model={model_path}, adapter={adapter_path}")
    processor, model = load_model_and_processor(
        base_model_path=model_path,
        adapter_path=adapter_path,
        device=device,
        max_visual_tokens=args.max_visual_tokens,
        attn_impl=args.attn_impl,
        embed_dim=args.embed_dim,
        retrieval_head_name=args.retrieval_head_name,
        enable_bidirectional_attention=args.enable_bidirectional_attention == 1,
    )

    def run_single_query(question: str) -> None:
        q_emb = encode_query(question, processor, model, device)
        scores = processor.score_multi_vector([q_emb], all_embeddings)
        score_vec = scores[0]
        k = min(args.top_k, score_vec.shape[0])
        top_scores, top_idx = torch.topk(score_vec, k=k)

        print("\n===== 跨 PDF 检索结果 =====")
        print(f"问题: {question}")
        print(f"索引目录: {index_dir}")
        print(f"合并总页数: {len(all_embeddings)}")
        for rank, (idx, score) in enumerate(zip(top_idx.tolist(), top_scores.tolist()), start=1):
            m = meta[idx]
            print(
                f"{rank:>2}. score={score:.4f}  pdf={m['pdf_path']}  "
                f"page={m['page_no']}  ({m['index_file']})"
            )

    if args.question:
        run_single_query(args.question.strip())
        return

    print("已进入跨 PDF 循环问答模式，按 Ctrl+C 结束。")
    while True:
        try:
            question = input("\n请输入问题: ").strip()
        except EOFError:
            print("\n检测到输入结束，已退出。")
            return
        except KeyboardInterrupt:
            print("\n已退出。")
            return
        if not question:
            print("问题不能为空，请重新输入。")
            continue
        run_single_query(question)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 Tomoro ColQwen3 做 PDF 页面级检索。"
    )
    parser.add_argument(
        "--model",
        default="./models/base_models/qwen3-vl-4b-instruct",
        help="基座模型路径或 Hugging Face 模型 ID。",
    )
    parser.add_argument(
        "--adapter-path",
        default="./outputs/stage1_base_retriever/adapter_latest",
        help="Stage1 LoRA adapter 路径。",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="推理设备。",
    )
    parser.add_argument(
        "--attn-impl",
        default="sdpa",
        choices=["flash_attention_2", "sdpa", "eager"],
        help="注意力实现；若 flash-attn 不可用可改为 sdpa。",
    )
    parser.add_argument(
        "--max-visual-tokens",
        type=int,
        default=1280,
        help="视觉 token 上限（文档检索建议 1280）。",
    )
    parser.add_argument("--embed-dim", type=int, default=320, help="检索头输出维度。")
    parser.add_argument("--retrieval-head-name", default="custom_text_proj", help="检索投影头名称。")
    parser.add_argument(
        "--enable-bidirectional-attention",
        type=int,
        default=0,
        choices=[0, 1],
        help="是否启用双向注意力。当前 stage1 建议保持 0。",
    )

    subparsers = parser.add_subparsers(dest="cmd", required=True)

    p_build = subparsers.add_parser("build", help="构建 PDF 页面索引。")
    p_build.add_argument("--pdf", required=True, help="PDF 文件路径。")
    p_build.add_argument(
        "--index",
        default="./index/COP_E_2025_pages.pt",
        help="输出索引文件路径（.pt）。",
    )
    p_build.add_argument(
        "--dpi",
        type=int,
        default=144,
        help="PDF 渲染 DPI；越高越清晰也越慢。",
    )
    p_build.add_argument(
        "--image-batch-size",
        type=int,
        default=2,
        help="页面图像编码 batch size。",
    )
    p_build.set_defaults(func=build_index)

    p_query = subparsers.add_parser("query", help="检索问题对应的页面。")
    p_query.add_argument(
        "--index",
        default="./index/COP_E_2025_pages.pt",
        help="索引文件路径（.pt）。",
    )
    p_query.add_argument(
        "--question",
        default="",
        help="查询问题。不填则进入交互输入。",
    )
    p_query.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="返回最相关页面数量。",
    )
    p_query.set_defaults(func=query_index)

    p_all = subparsers.add_parser(
        "query-all",
        help="在目录下所有 .pt 索引上统一检索（合并 per_pdf 多文件）。",
    )
    p_all.add_argument(
        "--index-dir",
        default="./index/per_pdf",
        help="包含多个单 PDF 索引 .pt 的目录。",
    )
    p_all.add_argument("--question", default="", help="查询问题；不填则交互输入。")
    p_all.add_argument("--top-k", type=int, default=10, help="返回最相关页面数量（跨所有 PDF）。")
    p_all.set_defaults(func=query_all_indices)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
