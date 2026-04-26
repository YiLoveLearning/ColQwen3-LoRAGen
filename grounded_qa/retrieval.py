from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .schemas import PageMeta, RetrievedPage


class LoadedIndex:
    def __init__(self, embeddings: list[torch.Tensor], meta: list[PageMeta]) -> None:
        self.embeddings = embeddings
        self.meta = meta


def normalize_index_payload_meta(index_path: Path, payload: dict[str, Any]) -> list[PageMeta]:
    pdf_path = Path(payload.get("pdf_path", "")).expanduser()
    page_embeddings = payload.get("page_embeddings", [])
    return [
        PageMeta(
            index_file=str(index_path),
            pdf_path=str(pdf_path),
            page_index=page_idx,
            page_no=page_idx + 1,
        )
        for page_idx in range(len(page_embeddings))
    ]


def load_index_or_dir(index: str = "", index_dir: str = "") -> LoadedIndex:
    if bool(index) == bool(index_dir):
        raise ValueError("set exactly one of index or index_dir")

    paths: list[Path]
    if index:
        paths = [Path(index).expanduser().resolve()]
    else:
        root = Path(index_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"index-dir not found: {root}")
        paths = sorted(root.glob("*.pt"))
        if not paths:
            raise FileNotFoundError(f"no .pt index files under: {root}")

    embeddings: list[torch.Tensor] = []
    meta: list[PageMeta] = []
    from cli.infer_stage1_retrieve_generate import load_embeddings_from_index

    for path in paths:
        embs, raw_meta = load_embeddings_from_index(path)
        embeddings.extend([emb.float().cpu() for emb in embs])
        for item in raw_meta:
            meta.append(
                PageMeta(
                    index_file=str(item["index_file"]),
                    pdf_path=str(item["pdf_path"]),
                    page_index=int(item["page_index"]),
                    page_no=int(item["page_no"]),
                )
            )
    if not embeddings:
        raise ValueError("loaded index contains no page embeddings")
    return LoadedIndex(embeddings=embeddings, meta=meta)


def dedupe_pages(pages: list[RetrievedPage]) -> list[RetrievedPage]:
    best: dict[tuple[str, str, int], RetrievedPage] = {}
    for page in pages:
        key = page.meta.dedupe_key
        current = best.get(key)
        if current is None or page.retriever_score > current.retriever_score:
            best[key] = page
    return sorted(best.values(), key=lambda p: (-p.retriever_score, p.retriever_rank))


class PageRetriever:
    def __init__(self, engine: Any, loaded_index: LoadedIndex) -> None:
        self.engine = engine
        self.loaded_index = loaded_index

    def retrieve(self, query: str, top_k: int) -> list[RetrievedPage]:
        query_embedding = self.engine.encode_query(query).float().cpu()
        scores = self.engine.retrieval_processor.score_multi_vector(
            [query_embedding],
            self.loaded_index.embeddings,
        )[0]
        k = min(top_k, int(scores.shape[0]))
        top_scores, top_indices = torch.topk(scores, k=k)
        pages = [
            RetrievedPage(
                meta=self.loaded_index.meta[int(idx)],
                retriever_score=float(score),
                retriever_rank=rank,
            )
            for rank, (idx, score) in enumerate(zip(top_indices.tolist(), top_scores.tolist()), start=1)
        ]
        return pages
