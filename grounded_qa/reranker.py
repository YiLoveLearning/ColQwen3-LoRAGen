from __future__ import annotations

import inspect
import importlib.util
from pathlib import Path
from typing import Any

import torch

from .schemas import RerankedPage, RetrievedPage


DEFAULT_RERANKER_PROMPT = (
    "Retrieve document page images relevant to the user's question. "
    "Score higher when the page directly contains evidence needed to answer."
)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


class PageReranker:
    def rerank(self, query: str, pages: list[RetrievedPage]) -> list[RerankedPage]:
        raise NotImplementedError


class QwenVlReranker(PageReranker):
    def __init__(
        self,
        model_path: str = "Qwen/Qwen3-VL-Reranker-2B",
        device: str = "auto",
        prompt: str = DEFAULT_RERANKER_PROMPT,
        dpi: int = 144,
    ) -> None:
        self.model_path = model_path
        self.device = resolve_device(device)
        self.prompt = prompt
        self.dpi = dpi
        self._backend = "official"
        self._load_official_or_cross_encoder(model_path)

    def _load_official_or_cross_encoder(self, model_path: str) -> None:
        model_dir = Path(model_path)
        script_path = model_dir / "scripts" / "qwen3_vl_reranker.py"
        if script_path.exists():
            spec = importlib.util.spec_from_file_location("qwen3_vl_reranker", script_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot import reranker script: {script_path}")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            try:
                self.model = module.Qwen3VLReranker(
                    model_name_or_path=model_path,
                    default_instruction=self.prompt,
                    dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load official Qwen3-VL reranker from {model_path!r}. "
                    "Verify the local ModelScope snapshot and GPU environment."
                ) from exc
            return

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence_transformers is required when no official Qwen3-VL reranker script "
                "is present in the model directory."
            ) from exc

        self._backend = "cross_encoder"
        self._supports_prompt = "prompt" in inspect.signature(CrossEncoder.predict).parameters
        try:
            self.model = CrossEncoder(model_path, device=self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load reranker model {model_path!r} on {self.device}. "
                "Run inside conda env EVisRAG and verify the model path or local cache."
            ) from exc

    def _page_document(self, page: RetrievedPage) -> dict[str, Any]:
        from cli.infer_stage1_retrieve_generate import render_pdf_page

        image = render_pdf_page(
            pdf_path=Path(page.meta.pdf_path),
            page_index=page.meta.page_index,
            dpi=self.dpi,
        )
        return {
            "text": f"PDF: {Path(page.meta.pdf_path).name}, page {page.meta.page_no}",
            "image": image,
        }

    def rerank(self, query: str, pages: list[RetrievedPage]) -> list[RerankedPage]:
        if not pages:
            return []

        docs = [self._page_document(page) for page in pages]
        if self._backend == "official":
            scores = self.model.process(
                {
                    "instruction": self.prompt,
                    "query": {"text": query},
                    "documents": docs,
                }
            )
            return self._rank_pages(pages, scores)

        if not self._supports_prompt:
            raise RuntimeError(
                "The installed sentence_transformers CrossEncoder does not support "
                "the `prompt` argument required by Qwen3-VL-Reranker-2B multimodal "
                "reranking. Upgrade sentence_transformers in EVisRAG or use the "
                "Transformers-based Qwen3VLReranker path."
            )

        pairs = [(query, doc) for doc in docs]
        scores = self.model.predict(pairs, prompt=self.prompt)
        return self._rank_pages(pages, scores)

    @staticmethod
    def _rank_pages(pages: list[RetrievedPage], scores: Any) -> list[RerankedPage]:
        ranked = [
            RerankedPage(
                retrieved=page,
                reranker_score=float(score),
                reranker_rank=0,
            )
            for page, score in zip(pages, scores)
        ]
        ranked.sort(key=lambda item: item.reranker_score, reverse=True)
        for rank, item in enumerate(ranked, start=1):
            item.reranker_rank = rank
        return ranked
