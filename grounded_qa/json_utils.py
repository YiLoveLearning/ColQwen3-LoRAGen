from __future__ import annotations

import json
import re
from typing import Any

from .schemas import CompletenessResult, EvidenceBlock, EvidenceSupportResult


_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_NON_OBJECT_JSON_STARTS = '[0123456789-"tfn'
_SUPPORTED_SECTION_RE = re.compile(r'"supported_blocks"\s*:\s*\[(.*?)]', re.DOTALL)
_REJECTED_SECTION_RE = re.compile(r'"rejected_blocks"\s*:\s*\[(.*)', re.DOTALL)
_BLOCK_ID_RE = re.compile(r'"block_id"\s*:\s*"([^"]+)"')


def _require_json_object(parsed: Any) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        raise ValueError("critic output must be a JSON object")
    return parsed


def parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("empty critic output")
    fenced = _FENCED_JSON_RE.search(text)
    if fenced:
        return _require_json_object(json.loads(fenced.group(1)))
    if text[0] in _NON_OBJECT_JSON_STARTS:
        raise ValueError("critic output must be a JSON object")
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found")
    parsed, _ = json.JSONDecoder().raw_decode(text, start)
    return _require_json_object(parsed)


def fallback_completeness_result(raw_output: str) -> CompletenessResult:
    return CompletenessResult(
        critic_name="CompletenessCritic",
        is_complete=True,
        missing_points=[],
        subqueries=[],
        reason="Fallback because CompletenessCritic output was not valid JSON.",
        raw_output=raw_output,
        critic_parse_error=True,
    )


def fallback_evidence_result(raw_output: str, candidates: list[EvidenceBlock]) -> EvidenceSupportResult:
    valid_ids = {candidate.block_id for candidate in candidates}
    supported_ids: list[str] = []
    rejected_ids: list[str] = []

    supported_match = _SUPPORTED_SECTION_RE.search(raw_output)
    if supported_match:
        supported_ids = [
            block_id for block_id in _BLOCK_ID_RE.findall(supported_match.group(1)) if block_id in valid_ids
        ]

    rejected_match = _REJECTED_SECTION_RE.search(raw_output)
    if rejected_match:
        rejected_ids = [
            block_id for block_id in _BLOCK_ID_RE.findall(rejected_match.group(1)) if block_id in valid_ids
        ]

    supported = [
        {
            "block_id": block_id,
            "support_level": "salvaged",
            "score": None,
            "reason": "Salvaged from truncated EvidenceSupportCritic JSON.",
        }
        for block_id in supported_ids
    ]
    rejected = [
        {
            "block_id": block_id,
            "reason": "Salvaged from truncated EvidenceSupportCritic JSON.",
        }
        for block_id in rejected_ids
        if block_id not in supported_ids
    ]
    return EvidenceSupportResult(
        critic_name="EvidenceSupportCritic",
        supported_blocks=supported,
        rejected_blocks=rejected,
        needs_joint_support=False,
        raw_output=raw_output,
        critic_parse_error=True,
    )
