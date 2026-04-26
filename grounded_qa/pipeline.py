from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from .answering import AnswerGenerator
from .blocks import (
    extract_layout_blocks,
    extract_ocr_spans_for_block,
    extract_text_blocks,
    score_blocks,
    score_blocks_by_heatmap,
)
from .critics import CompletenessCritic, EvidenceSupportCritic
from .reranker import PageReranker
from .retrieval import PageRetriever, dedupe_pages
from .schemas import EvidenceBlock, RerankedPage, RunArtifacts, to_plain
from .visualization import (
    group_blocks_by_page,
    render_crops,
    render_overlay,
    render_overlay_crop_image,
    render_overlay_image,
)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_plain(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def select_supported_blocks(
    candidate_blocks: list[EvidenceBlock],
    supported_block_decisions: list[dict[str, Any]],
) -> list[EvidenceBlock]:
    supported_ids = {
        str(decision.get("block_id", "")).strip()
        for decision in supported_block_decisions
        if str(decision.get("block_id", "")).strip()
    }
    return [block for block in candidate_blocks if block.block_id in supported_ids]


def _has_mineru_blocks(blocks: list[EvidenceBlock]) -> bool:
    return any("_mineru_" in block.block_id for block in blocks)


def _should_refine_supported_block(block: EvidenceBlock) -> bool:
    return block.block_type in {"image", "table"}


def select_candidate_blocks_for_evidence(
    query: str,
    answer: str,
    blocks: list[EvidenceBlock],
    evidence_top_k: int,
) -> list[EvidenceBlock]:
    if not blocks:
        return []
    if blocks and all("patch_score" in block.scores for block in blocks):
        ranked = sorted(
            blocks,
            key=lambda item: item.scores.get("patch_score", 0.0),
            reverse=True,
        )
    else:
        ranked = score_blocks(query, answer, blocks, top_k=len(blocks))

    candidates = ranked[:evidence_top_k]
    if any(_should_refine_supported_block(block) for block in candidates):
        return candidates

    best_visual = next((block for block in ranked if _should_refine_supported_block(block)), None)
    if best_visual is None or not candidates:
        return candidates
    if best_visual.block_id in {block.block_id for block in candidates}:
        return candidates
    return candidates[:-1] + [best_visual]


def refine_supported_blocks_for_rendering(
    query: str,
    answer: str,
    supported_blocks: list[EvidenceBlock],
    evidence_critic: EvidenceSupportCritic,
    dpi: int,
) -> tuple[list[EvidenceBlock], list[dict[str, Any]], list[str]]:
    render_blocks: list[EvidenceBlock] = []
    refinement_records: list[dict[str, Any]] = []
    warnings: list[str] = []

    for block in supported_blocks:
        if not _should_refine_supported_block(block):
            render_blocks.append(block)
            continue

        ocr_spans = extract_ocr_spans_for_block(block, dpi=max(dpi, 216))
        if not ocr_spans:
            warnings.append(f"No OCR spans extracted for supported {block.block_type} block {block.block_id}.")
            render_blocks.append(block)
            continue

        span_overlay_image = render_overlay_crop_image(ocr_spans, dpi=max(dpi, 216))
        span_result = evidence_critic.review(query, answer, ocr_spans, span_overlay_image)
        supported_spans = select_supported_blocks(ocr_spans, span_result.supported_blocks)
        refinement_records.append(
            {
                "parent_block_id": block.block_id,
                "ocr_candidate_blocks": ocr_spans,
                "ocr_support_critic": span_result,
                "ocr_supported_blocks": supported_spans,
            }
        )
        if supported_spans:
            render_blocks.extend(supported_spans)
            continue

        warnings.append(f"OCR critic did not support any spans for block {block.block_id}; kept whole block.")
        render_blocks.append(block)

    return render_blocks, refinement_records, warnings


class PageGroundedQAPipeline:
    def __init__(
        self,
        retriever: PageRetriever,
        reranker: PageReranker,
        answer_generator: AnswerGenerator,
        completeness_critic: CompletenessCritic,
        evidence_critic: EvidenceSupportCritic,
        output_dir: Path,
        top_k: int = 5,
        rerank_top_k: int = 1,
        refine_top_k: int = 5,
        max_refinement_rounds: int = 1,
        evidence_top_k: int = 3,
        dpi: int = 144,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.answer_generator = answer_generator
        self.completeness_critic = completeness_critic
        self.evidence_critic = evidence_critic
        self.output_dir = output_dir
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self.refine_top_k = refine_top_k
        self.max_refinement_rounds = max_refinement_rounds
        self.evidence_top_k = evidence_top_k
        self.dpi = dpi

    def _rerank_top(self, query: str, top_k: int) -> tuple[list[Any], list[RerankedPage]]:
        retrieved = self.retriever.retrieve(query, top_k=top_k)
        reranked = self.reranker.rerank(query, retrieved)
        return retrieved, reranked[: self.rerank_top_k]

    def run(self, query: str) -> dict[str, Any]:
        timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = self.output_dir / timestamp
        evidence_dir = run_dir / "evidence"
        warnings: list[str] = []

        initial_retrieved, selected_initial = self._rerank_top(query, self.top_k)
        if not selected_initial:
            raise RuntimeError("reranker selected no pages")

        initial_answer, initial_page_answers = self.answer_generator.answer_pages(query, selected_initial)
        completeness = self.completeness_critic.review(query, selected_initial, initial_answer)

        selected_final = list(selected_initial)
        refinement_records: list[dict[str, Any]] = []
        if not completeness.is_complete and self.max_refinement_rounds > 0:
            for subquery in completeness.subqueries:
                retrieved, reranked_top = self._rerank_top(subquery, self.refine_top_k)
                refinement_records.append(
                    {
                        "subquery": subquery,
                        "retrieved": retrieved,
                        "selected": reranked_top,
                    }
                )
                selected_final.extend(reranked_top)

        deduped_retrieved = dedupe_pages([page.retrieved for page in selected_final])
        selected_final = [
            RerankedPage(retrieved=page, reranker_score=0.0, reranker_rank=i)
            for i, page in enumerate(deduped_retrieved, start=1)
        ]

        final_answer, final_page_answers = self.answer_generator.answer_pages(query, selected_final)

        blocks = []
        for page in selected_final:
            from cli.infer_stage1_retrieve_generate import render_pdf_page

            page_image = render_pdf_page(Path(page.meta.pdf_path), page.meta.page_index, self.dpi)
            page_blocks = extract_layout_blocks(page, image=page_image)
            if not page_blocks:
                warnings.append(f"No text blocks extracted for {page.meta.pdf_path} page {page.meta.page_no}.")
                continue
            if not _has_mineru_blocks(page_blocks):
                warnings.append(
                    f"MinerU unavailable or empty; fell back to PyMuPDF text blocks for "
                    f"{page.meta.pdf_path} page {page.meta.page_no}."
                )
            retriever_engine = getattr(self.retriever, "engine", None)
            if hasattr(retriever_engine, "compute_similarity_heatmap"):
                heatmap = retriever_engine.compute_similarity_heatmap(query, page_image)
                page_blocks = score_blocks_by_heatmap(page_blocks, heatmap, page_image.size, top_k=len(page_blocks))
            blocks.extend(page_blocks)
        candidate_blocks = select_candidate_blocks_for_evidence(
            query=query,
            answer=final_answer,
            blocks=blocks,
            evidence_top_k=self.evidence_top_k,
        )

        overlay_paths: list[str] = []
        crop_paths: list[str] = []
        evidence_results = []
        ocr_refinement_results: list[dict[str, Any]] = []
        if candidate_blocks:
            for page_blocks in group_blocks_by_page(candidate_blocks):
                candidate_overlay_image = render_overlay_image(page_blocks, dpi=self.dpi)
                evidence_result = self.evidence_critic.review(query, final_answer, page_blocks, candidate_overlay_image)
                evidence_results.append(evidence_result)
                supported_page_blocks = select_supported_blocks(page_blocks, evidence_result.supported_blocks)
                if supported_page_blocks:
                    render_page_blocks, refinement_records, refinement_warnings = refine_supported_blocks_for_rendering(
                        query=query,
                        answer=final_answer,
                        supported_blocks=supported_page_blocks,
                        evidence_critic=self.evidence_critic,
                        dpi=self.dpi,
                    )
                    ocr_refinement_results.extend(refinement_records)
                    warnings.extend(refinement_warnings)
                    _, overlay_path = render_overlay(render_page_blocks, evidence_dir, dpi=self.dpi)
                    overlay_paths.append(overlay_path)
                    crop_paths.extend(render_crops(render_page_blocks, evidence_dir, dpi=self.dpi))
            if not overlay_paths:
                warnings.append("EvidenceSupportCritic rejected all candidate evidence blocks.")
        else:
            warnings.append("No candidate evidence blocks available for EvidenceSupportCritic.")

        artifacts = RunArtifacts(
            run_dir=str(run_dir),
            initial_answer_path=str(run_dir / "initial_answer.txt"),
            final_answer_path=str(run_dir / "final_answer.txt"),
            retrieved_pages_path=str(run_dir / "retrieved_pages.json"),
            result_json_path=str(run_dir / "result.json"),
            evidence_dir=str(evidence_dir),
            overlay_images=overlay_paths,
            crop_images=crop_paths,
        )

        result = {
            "query": query,
            "settings": {
                "top_k": self.top_k,
                "rerank_top_k": self.rerank_top_k,
                "refine_top_k": self.refine_top_k,
                "max_refinement_rounds": self.max_refinement_rounds,
                "evidence_top_k": self.evidence_top_k,
            },
            "initial_retrieval": initial_retrieved,
            "selected_initial_pages": selected_initial,
            "initial_page_answers": initial_page_answers,
            "initial_answer": initial_answer,
            "completeness_critic": completeness,
            "refinement_retrieval": refinement_records,
            "selected_final_pages": selected_final,
            "final_page_answers": final_page_answers,
            "final_answer": final_answer,
            "candidate_blocks": candidate_blocks,
            "evidence_support_critic": evidence_results,
            "ocr_refinement": ocr_refinement_results,
            "supported_blocks": [
                block
                for evidence_result in evidence_results
                for block in evidence_result.supported_blocks
            ],
            "artifacts": artifacts,
            "warnings": warnings,
        }

        write_text(run_dir / "initial_answer.txt", initial_answer)
        write_text(run_dir / "final_answer.txt", final_answer)
        write_json(run_dir / "retrieved_pages.json", {"initial": initial_retrieved, "refinement": refinement_records})
        write_json(run_dir / "result.json", result)
        return result
