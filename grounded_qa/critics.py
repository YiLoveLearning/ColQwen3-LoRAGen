from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .json_utils import fallback_completeness_result, fallback_evidence_result, parse_json_object
from .schemas import CompletenessResult, EvidenceBlock, EvidenceSupportResult, RerankedPage


COMPLETENESS_CRITIC_PROMPT = """You are CompletenessCritic.
Check whether the answer fully answers the user question using the selected document page evidence.
Return only valid JSON with keys: critic_name, is_complete, missing_points, subqueries, reason.
Use critic_name exactly "CompletenessCritic".
If the answer is already complete, set is_complete true and use empty arrays for missing_points and subqueries.

Question:
{query}

Selected pages:
{pages}

Initial answer:
{answer}
"""

EVIDENCE_SUPPORT_CRITIC_PROMPT = """You are EvidenceSupportCritic.
Verify which candidate blocks truly support the final answer.
Return only valid JSON with keys: critic_name, supported_blocks, rejected_blocks, needs_joint_support.
Use critic_name exactly "EvidenceSupportCritic".
Each item in supported_blocks and rejected_blocks must be an object, not a string.
For supported_blocks, use keys: block_id, support_level, score, reason.
For rejected_blocks, use keys: block_id, reason.

Question:
{query}

Final answer:
{answer}

Candidate blocks:
{blocks}
"""


def _normalize_block_decisions(items: Any, supported: bool) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            if "block_id" in item:
                normalized.append(item)
            continue
        if isinstance(item, str):
            block_id = item.strip()
            if block_id.startswith("block_id="):
                block_id = block_id.split("=", 1)[1].strip()
            if not block_id:
                continue
            if supported:
                normalized.append(
                    {
                        "block_id": block_id,
                        "support_level": "direct",
                        "score": None,
                        "reason": "Normalized from critic string output.",
                    }
                )
            else:
                normalized.append(
                    {
                        "block_id": block_id,
                        "reason": "Normalized from critic string output.",
                    }
                )
    return normalized


class CompletenessCritic:
    def __init__(self, engine: Any, dpi: int = 144, max_new_tokens: int = 256) -> None:
        self.engine = engine
        self.dpi = dpi
        self.max_new_tokens = max_new_tokens

    def review(self, query: str, pages: list[RerankedPage], answer: str) -> CompletenessResult:
        page_lines = [
            f"- {Path(page.meta.pdf_path).name} page {page.meta.page_no}, reranker_score={page.reranker_score:.4f}"
            for page in pages
        ]
        prompt = COMPLETENESS_CRITIC_PROMPT.format(
            query=query,
            pages="\n".join(page_lines),
            answer=answer,
        )
        if not pages:
            return fallback_completeness_result("No pages supplied to CompletenessCritic.")

        from cli.infer_stage1_retrieve_generate import render_pdf_page

        anchor = pages[0]
        image = render_pdf_page(Path(anchor.meta.pdf_path), anchor.meta.page_index, self.dpi)
        raw = self.engine.generate(image=image, user_prompt=prompt, max_new_tokens=self.max_new_tokens)
        try:
            data = parse_json_object(raw)
        except ValueError:
            return fallback_completeness_result(raw)
        return CompletenessResult(
            critic_name=str(data.get("critic_name", "CompletenessCritic")),
            is_complete=bool(data.get("is_complete", True)),
            missing_points=[str(x) for x in data.get("missing_points", [])],
            subqueries=[str(x) for x in data.get("subqueries", [])],
            reason=str(data.get("reason", "")),
            raw_output=raw,
            critic_parse_error=False,
        )


class EvidenceSupportCritic:
    def __init__(self, engine: Any, max_new_tokens: int = 512) -> None:
        self.engine = engine
        self.max_new_tokens = max_new_tokens

    def review(
        self,
        query: str,
        answer: str,
        candidate_blocks: list[EvidenceBlock],
        overlay_image: Image.Image,
    ) -> EvidenceSupportResult:
        block_lines = [
            f"- block_id={block.block_id}, page={block.page_no}, bbox={block.bbox}, text={block.text[:800]}"
            for block in candidate_blocks
        ]
        prompt = EVIDENCE_SUPPORT_CRITIC_PROMPT.format(
            query=query,
            answer=answer,
            blocks="\n".join(block_lines),
        )
        raw = self.engine.generate(image=overlay_image, user_prompt=prompt, max_new_tokens=self.max_new_tokens)
        try:
            data = parse_json_object(raw)
        except ValueError:
            return fallback_evidence_result(raw, candidate_blocks)
        return EvidenceSupportResult(
            critic_name=str(data.get("critic_name", "EvidenceSupportCritic")),
            supported_blocks=_normalize_block_decisions(data.get("supported_blocks", []), supported=True),
            rejected_blocks=_normalize_block_decisions(data.get("rejected_blocks", []), supported=False),
            needs_joint_support=bool(data.get("needs_joint_support", False)),
            raw_output=raw,
            critic_parse_error=False,
        )
