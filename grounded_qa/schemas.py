from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class PageMeta:
    index_file: str
    pdf_path: str
    page_index: int
    page_no: int

    @property
    def dedupe_key(self) -> tuple[str, str, int]:
        return (str(Path(self.index_file)), str(Path(self.pdf_path)), int(self.page_no))


@dataclass
class RetrievedPage:
    meta: PageMeta
    retriever_score: float
    retriever_rank: int


@dataclass
class RerankedPage:
    retrieved: RetrievedPage
    reranker_score: float
    reranker_rank: int

    @property
    def meta(self) -> PageMeta:
        return self.retrieved.meta


@dataclass
class CompletenessResult:
    critic_name: str
    is_complete: bool
    missing_points: list[str] = field(default_factory=list)
    subqueries: list[str] = field(default_factory=list)
    reason: str = ""
    raw_output: str = ""
    critic_parse_error: bool = False


@dataclass
class EvidenceBlock:
    block_id: str
    pdf_path: str
    page_no: int
    page_index: int
    bbox: BBox
    text: str
    block_type: str = "text"
    scores: dict[str, float | None] = field(default_factory=dict)


@dataclass
class EvidenceSupportResult:
    critic_name: str
    supported_blocks: list[dict[str, Any]] = field(default_factory=list)
    rejected_blocks: list[dict[str, Any]] = field(default_factory=list)
    needs_joint_support: bool = False
    raw_output: str = ""
    critic_parse_error: bool = False


@dataclass
class RunArtifacts:
    run_dir: str
    initial_answer_path: str
    final_answer_path: str
    retrieved_pages_path: str
    result_json_path: str
    evidence_dir: str
    overlay_images: list[str] = field(default_factory=list)
    crop_images: list[str] = field(default_factory=list)


def to_plain(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_plain(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj
