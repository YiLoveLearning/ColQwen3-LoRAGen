# Page-Grounded QA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a CLI MVP that performs page-level retrieval, Qwen3-VL-Reranker-2B Top1 reranking, whole-page Qwen3-VL answering, one completeness refinement round, PyMuPDF block grounding, evidence critic verification, and structured artifact output.

**Architecture:** Add a focused `grounded_qa/` package and a `page_grounded_qa.py` CLI while reusing `Stage1RetrieverGenerator`, `render_pdf_page`, and existing `.pt` page indexes. Retrieval uses LoRA-on; answer generation and both critics use the existing LoRA-off generation path; reranking uses Qwen3-VL-Reranker-2B through `sentence_transformers.CrossEncoder`.

**Tech Stack:** Python 3, PyTorch, Transformers, Sentence Transformers, Qwen3-VL-Reranker-2B, PyMuPDF, Pillow, pytest, existing ColQwen3 project helpers, conda env `EVisRAG`.

---

## Source Spec

Implement from:

`docs/superpowers/specs/2026-04-24-page-grounded-qa-design.md`

Development and verification commands must run on the remote server from:

```bash
cd /mnt/ssd2/oyy_workspace/tomoro-colqwen3-embed-4b
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
```

The EVisRAG environment already has the required baseline packages:

```text
torch 2.8.0+cu128
transformers 4.57.1
sentence_transformers 3.4.1
qwen_vl_utils installed
fitz installed
PIL installed
```

Official reranker reference:

- Hugging Face model card: `Qwen/Qwen3-VL-Reranker-2B`
- The model card documents `CrossEncoder("Qwen/Qwen3-VL-Reranker-2B")`, `model.predict(pairs, prompt=...)`, and multimodal documents containing image inputs.

## File Structure

Create these files:

- `grounded_qa/__init__.py`: package exports.
- `grounded_qa/schemas.py`: dataclasses for pages, reranked pages, critic results, evidence blocks, artifacts, and final result.
- `grounded_qa/json_utils.py`: robust JSON extraction and critic fallback helpers.
- `grounded_qa/retrieval.py`: index loading, metadata normalization, LoRA-on TopK retrieval, and page deduplication.
- `grounded_qa/reranker.py`: Qwen3-VL-Reranker-2B wrapper using `sentence_transformers.CrossEncoder`.
- `grounded_qa/answering.py`: answer prompts, fusion prompt, and LoRA-off generation wrapper.
- `grounded_qa/critics.py`: `CompletenessCritic`, `EvidenceSupportCritic`, and their role prompts.
- `grounded_qa/blocks.py`: PyMuPDF text block extraction and deterministic block scoring.
- `grounded_qa/visualization.py`: page overlay and crop artifact generation.
- `grounded_qa/pipeline.py`: orchestration of the six pipeline layers.
- `page_grounded_qa.py`: CLI entry point.
- `tests/test_grounded_qa_json_utils.py`: critic JSON parsing/fallback tests.
- `tests/test_grounded_qa_retrieval.py`: metadata and dedup tests.
- `tests/test_grounded_qa_blocks.py`: block scoring tests.
- `tests/test_grounded_qa_outputs.py`: result serialization smoke tests.

Do not modify existing training/eval scripts unless an import-level incompatibility is discovered during implementation. If that happens, prefer a small compatibility wrapper in `grounded_qa/` over changing the existing scripts.

## Task 1: Schemas and JSON Parsing

**Files:**
- Create: `grounded_qa/__init__.py`
- Create: `grounded_qa/schemas.py`
- Create: `grounded_qa/json_utils.py`
- Create: `tests/test_grounded_qa_json_utils.py`

- [ ] **Step 1: Write failing tests for critic JSON parsing and fallbacks**

Create `tests/test_grounded_qa_json_utils.py`:

```python
from grounded_qa.json_utils import (
    fallback_completeness_result,
    fallback_evidence_result,
    parse_json_object,
)
from grounded_qa.schemas import EvidenceBlock


def test_parse_json_object_accepts_plain_json():
    raw = '{"is_complete": false, "subqueries": ["ladder extension"], "reason": "missing"}'

    parsed = parse_json_object(raw)

    assert parsed["is_complete"] is False
    assert parsed["subqueries"] == ["ladder extension"]


def test_parse_json_object_extracts_fenced_json():
    raw = 'Here is the result:\\n```json\\n{"supported_blocks": [{"block_id": "b1"}]}\\n```'

    parsed = parse_json_object(raw)

    assert parsed["supported_blocks"][0]["block_id"] == "b1"


def test_completeness_fallback_marks_complete_and_records_raw_text():
    result = fallback_completeness_result("not json")

    assert result.critic_name == "CompletenessCritic"
    assert result.is_complete is True
    assert result.subqueries == []
    assert result.critic_parse_error is True
    assert result.raw_output == "not json"


def test_evidence_fallback_accepts_top_scored_block():
    block = EvidenceBlock(
        block_id="doc_p25_b3",
        pdf_path="/tmp/doc.pdf",
        page_no=25,
        page_index=24,
        bbox=(1.0, 2.0, 3.0, 4.0),
        text="The ladder should extend about 1 meter above the landing platform.",
        block_type="text",
        scores={"total": 0.9},
    )

    result = fallback_evidence_result("bad json", [block])

    assert result.critic_name == "EvidenceSupportCritic"
    assert result.critic_parse_error is True
    assert result.supported_blocks[0]["block_id"] == "doc_p25_b3"
```

- [ ] **Step 2: Run tests and verify they fail**

Run:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_json_utils.py -q
```

Expected: FAIL because `grounded_qa` does not exist.

- [ ] **Step 3: Implement schemas and JSON utilities**

Create `grounded_qa/__init__.py`:

```python
"""Page-grounded document QA pipeline."""
```

Create `grounded_qa/schemas.py`:

```python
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
```

Create `grounded_qa/json_utils.py`:

```python
from __future__ import annotations

import json
import re
from typing import Any

from .schemas import CompletenessResult, EvidenceBlock, EvidenceSupportResult


_FENCED_JSON_RE = re.compile(r"```(?:json)?\\s*(\\{.*?\\})\\s*```", re.DOTALL | re.IGNORECASE)


def parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("empty critic output")
    fenced = _FENCED_JSON_RE.search(text)
    if fenced:
        text = fenced.group(1)
    elif not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("no JSON object found")
        text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("critic output must be a JSON object")
    return parsed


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
    supported: list[dict[str, Any]] = []
    if candidates:
        supported.append(
            {
                "block_id": candidates[0].block_id,
                "support_level": "fallback",
                "score": candidates[0].scores.get("total", 0.0),
                "reason": "Fallback because EvidenceSupportCritic output was not valid JSON.",
            }
        )
    return EvidenceSupportResult(
        critic_name="EvidenceSupportCritic",
        supported_blocks=supported,
        rejected_blocks=[],
        needs_joint_support=False,
        raw_output=raw_output,
        critic_parse_error=True,
    )
```

- [ ] **Step 4: Run tests and verify they pass**

Run:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_json_utils.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add grounded_qa/__init__.py grounded_qa/schemas.py grounded_qa/json_utils.py tests/test_grounded_qa_json_utils.py
git commit -m "feat: add grounded qa schemas and critic json parsing"
```

## Task 2: Index Loading, Retrieval, and Deduplication

**Files:**
- Create: `grounded_qa/retrieval.py`
- Create: `tests/test_grounded_qa_retrieval.py`

- [ ] **Step 1: Write failing tests for metadata normalization and dedupe**

Create `tests/test_grounded_qa_retrieval.py`:

```python
from grounded_qa.retrieval import dedupe_pages, normalize_index_payload_meta
from grounded_qa.schemas import PageMeta, RetrievedPage


def test_normalize_index_payload_meta_uses_pdf_path_and_page_order(tmp_path):
    index_path = tmp_path / "sample.pt"
    pdf_path = tmp_path / "sample.pdf"
    payload = {"pdf_path": str(pdf_path), "page_embeddings": [object(), object()]}

    meta = normalize_index_payload_meta(index_path, payload)

    assert len(meta) == 2
    assert meta[0].page_index == 0
    assert meta[0].page_no == 1
    assert meta[0].pdf_path == str(pdf_path)
    assert meta[0].index_file == str(index_path)


def test_dedupe_pages_keeps_highest_ranked_page():
    meta = PageMeta(index_file="a.pt", pdf_path="doc.pdf", page_index=24, page_no=25)
    pages = [
        RetrievedPage(meta=meta, retriever_score=0.7, retriever_rank=2),
        RetrievedPage(meta=meta, retriever_score=0.9, retriever_rank=1),
    ]

    deduped = dedupe_pages(pages)

    assert len(deduped) == 1
    assert deduped[0].retriever_score == 0.9
    assert deduped[0].retriever_rank == 1
```

- [ ] **Step 2: Run tests and verify they fail**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_retrieval.py -q
```

Expected: FAIL because `grounded_qa.retrieval` does not exist.

- [ ] **Step 3: Implement retrieval support**

Create `grounded_qa/retrieval.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from infer_stage1_retrieve_generate import load_embeddings_from_index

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
```

- [ ] **Step 4: Run tests and verify they pass**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_retrieval.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add grounded_qa/retrieval.py tests/test_grounded_qa_retrieval.py
git commit -m "feat: add page retrieval helpers"
```

## Task 3: Qwen3-VL-Reranker-2B Wrapper

**Files:**
- Create: `grounded_qa/reranker.py`

- [ ] **Step 1: Add import-level smoke check for Sentence Transformers**

Run:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
python - <<'PY'
from sentence_transformers import CrossEncoder
print(CrossEncoder)
PY
```

Expected: prints the `CrossEncoder` class without import error.

- [ ] **Step 2: Implement reranker wrapper**

Create `grounded_qa/reranker.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from infer_stage1_retrieve_generate import render_pdf_page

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
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence_transformers is required for Qwen3-VL-Reranker-2B. "
                "Activate EVisRAG before running this CLI."
            ) from exc

        self.model_path = model_path
        self.device = resolve_device(device)
        self.prompt = prompt
        self.dpi = dpi
        try:
            self.model = CrossEncoder(model_path, device=self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load reranker model {model_path!r} on {self.device}. "
                "Run inside conda env EVisRAG and verify the model path or local cache."
            ) from exc

    def _page_document(self, page: RetrievedPage) -> dict[str, Any]:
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
        pairs = [(query, doc) for doc in docs]
        scores = self.model.predict(pairs, prompt=self.prompt)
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
```

- [ ] **Step 3: Run a no-download construction smoke test with a fake object avoided**

No unit test should instantiate the 2B model. Validate only syntax:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
python -m py_compile grounded_qa/reranker.py
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add grounded_qa/reranker.py
git commit -m "feat: add qwen vl page reranker wrapper"
```

## Task 4: Answering and Critic Roles

**Files:**
- Create: `grounded_qa/answering.py`
- Create: `grounded_qa/critics.py`

- [ ] **Step 1: Implement answering wrapper**

Create `grounded_qa/answering.py`:

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from infer_stage1_retrieve_generate import render_pdf_page

from .schemas import RerankedPage


ANSWER_PROMPT = """You are a document question answering assistant.
Answer the user question using the complete document page image.
If the page does not contain the answer, say that the answer is not available on this page.

Question:
{query}
"""

FUSION_PROMPT = """You are a document question answering assistant.
Produce one final answer to the question using the page-level answers below.
Prefer answers that are directly supported by page evidence. Be concise.

Question:
{query}

Page-level answers:
{page_answers}
"""


class AnswerGenerator:
    def __init__(self, engine: Any, dpi: int = 144, max_new_tokens: int = 256) -> None:
        self.engine = engine
        self.dpi = dpi
        self.max_new_tokens = max_new_tokens

    def answer_page(self, query: str, page: RerankedPage) -> str:
        image = render_pdf_page(Path(page.meta.pdf_path), page.meta.page_index, self.dpi)
        prompt = ANSWER_PROMPT.format(query=query)
        return self.engine.generate(image=image, user_prompt=prompt, max_new_tokens=self.max_new_tokens)

    def answer_pages(self, query: str, pages: list[RerankedPage]) -> tuple[str, list[dict[str, str]]]:
        page_answers: list[dict[str, str]] = []
        for page in pages:
            answer = self.answer_page(query, page)
            page_answers.append(
                {
                    "pdf_path": page.meta.pdf_path,
                    "page_no": str(page.meta.page_no),
                    "answer": answer,
                }
            )
        if len(page_answers) == 1:
            return page_answers[0]["answer"], page_answers
        joined = "\\n".join(
            f"- {Path(item['pdf_path']).name} page {item['page_no']}: {item['answer']}"
            for item in page_answers
        )
        fusion_prompt = FUSION_PROMPT.format(query=query, page_answers=joined)
        anchor = pages[0]
        image = render_pdf_page(Path(anchor.meta.pdf_path), anchor.meta.page_index, self.dpi)
        final = self.engine.generate(image=image, user_prompt=fusion_prompt, max_new_tokens=self.max_new_tokens)
        return final, page_answers
```

- [ ] **Step 2: Implement critics and JSON contracts**

Create `grounded_qa/critics.py`:

```python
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

Question:
{query}

Final answer:
{answer}

Candidate blocks:
{blocks}
"""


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
            pages="\\n".join(page_lines),
            answer=answer,
        )
        if not pages:
            return fallback_completeness_result("No pages supplied to CompletenessCritic.")
        from infer_stage1_retrieve_generate import render_pdf_page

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
    def __init__(self, engine: Any, max_new_tokens: int = 256) -> None:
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
            blocks="\\n".join(block_lines),
        )
        raw = self.engine.generate(image=overlay_image, user_prompt=prompt, max_new_tokens=self.max_new_tokens)
        try:
            data = parse_json_object(raw)
        except ValueError:
            return fallback_evidence_result(raw, candidate_blocks)
        return EvidenceSupportResult(
            critic_name=str(data.get("critic_name", "EvidenceSupportCritic")),
            supported_blocks=list(data.get("supported_blocks", [])),
            rejected_blocks=list(data.get("rejected_blocks", [])),
            needs_joint_support=bool(data.get("needs_joint_support", False)),
            raw_output=raw,
            critic_parse_error=False,
        )
```

- [ ] **Step 3: Syntax check**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
python -m py_compile grounded_qa/answering.py grounded_qa/critics.py
```

Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add grounded_qa/answering.py grounded_qa/critics.py
git commit -m "feat: add grounded qa answering and critics"
```

## Task 5: Block Extraction, Scoring, and Visualization

**Files:**
- Create: `grounded_qa/blocks.py`
- Create: `grounded_qa/visualization.py`
- Create: `tests/test_grounded_qa_blocks.py`

- [ ] **Step 1: Write failing block scoring tests**

Create `tests/test_grounded_qa_blocks.py`:

```python
from grounded_qa.blocks import score_blocks
from grounded_qa.schemas import EvidenceBlock


def test_score_blocks_prefers_answer_phrase_match():
    blocks = [
        EvidenceBlock(
            block_id="b1",
            pdf_path="doc.pdf",
            page_no=25,
            page_index=24,
            bbox=(0.0, 0.0, 10.0, 10.0),
            text="General ladder safety information.",
        ),
        EvidenceBlock(
            block_id="b2",
            pdf_path="doc.pdf",
            page_no=25,
            page_index=24,
            bbox=(0.0, 10.0, 10.0, 20.0),
            text="The ladder should extend about 1 meter above the landing platform.",
        ),
    ]

    scored = score_blocks(
        query="How high should the ladder extend above the landing platform?",
        answer="The ladder should extend about 1 meter above the landing platform.",
        blocks=blocks,
        top_k=1,
    )

    assert scored[0].block_id == "b2"
    assert scored[0].scores["phrase_match"] == 1.0
```

- [ ] **Step 2: Run test and verify it fails**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_blocks.py -q
```

Expected: FAIL because `grounded_qa.blocks` does not exist.

- [ ] **Step 3: Implement block extraction and scoring**

Create `grounded_qa/blocks.py`:

```python
from __future__ import annotations

import math
import re
from pathlib import Path

import fitz

from .schemas import EvidenceBlock, RerankedPage


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text)}


def _overlap(a: str, b: str) -> float:
    left = _tokens(a)
    right = _tokens(b)
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, len(left | right))


def extract_text_blocks(page: RerankedPage) -> list[EvidenceBlock]:
    doc = fitz.open(page.meta.pdf_path)
    try:
        pdf_page = doc.load_page(page.meta.page_index)
        raw_blocks = pdf_page.get_text("blocks")
        blocks: list[EvidenceBlock] = []
        stem = Path(page.meta.pdf_path).stem
        for block_idx, raw in enumerate(raw_blocks):
            x0, y0, x1, y1, text, *_ = raw
            clean = " ".join(str(text).split())
            if not clean:
                continue
            blocks.append(
                EvidenceBlock(
                    block_id=f"{stem}_p{page.meta.page_no}_b{block_idx}",
                    pdf_path=page.meta.pdf_path,
                    page_no=page.meta.page_no,
                    page_index=page.meta.page_index,
                    bbox=(float(x0), float(y0), float(x1), float(y1)),
                    text=clean,
                    block_type="text",
                )
            )
        return blocks
    finally:
        doc.close()


def score_blocks(query: str, answer: str, blocks: list[EvidenceBlock], top_k: int) -> list[EvidenceBlock]:
    answer_norm = " ".join(answer.lower().split())
    for block in blocks:
        text_norm = " ".join(block.text.lower().split())
        query_overlap = _overlap(query, block.text)
        answer_overlap = _overlap(answer, block.text)
        phrase_match = 1.0 if answer_norm and answer_norm in text_norm else 0.0
        length_penalty = 0.0 if 20 <= len(block.text) <= 1500 else 0.08
        total = max(
            0.0,
            (0.30 * query_overlap) + (0.50 * answer_overlap) + (0.25 * phrase_match) - length_penalty,
        )
        if math.isnan(total):
            total = 0.0
        block.scores = {
            "query_overlap": query_overlap,
            "answer_overlap": answer_overlap,
            "phrase_match": phrase_match,
            "heatmap": None,
            "total": total,
        }
    return sorted(blocks, key=lambda item: item.scores.get("total", 0.0), reverse=True)[:top_k]
```

- [ ] **Step 4: Implement overlay and crop helpers**

Create `grounded_qa/visualization.py`:

```python
from __future__ import annotations

import re
from pathlib import Path

from PIL import Image, ImageDraw

from infer_stage1_retrieve_generate import render_pdf_page

from .schemas import EvidenceBlock


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(value).stem).strip("_") or "document"


def _scale_bbox(block: EvidenceBlock, image: Image.Image) -> tuple[int, int, int, int]:
    # PyMuPDF default page coordinates are 72 DPI. Rendered images are usually 144 DPI.
    doc = __import__("fitz").open(block.pdf_path)
    try:
        page = doc.load_page(block.page_index)
        width_scale = image.width / page.rect.width
        height_scale = image.height / page.rect.height
    finally:
        doc.close()
    x0, y0, x1, y1 = block.bbox
    return (
        int(x0 * width_scale),
        int(y0 * height_scale),
        int(x1 * width_scale),
        int(y1 * height_scale),
    )


def render_overlay(blocks: list[EvidenceBlock], output_dir: Path, dpi: int = 144) -> tuple[Image.Image, str]:
    if not blocks:
        raise ValueError("cannot render overlay without blocks")
    first = blocks[0]
    for block in blocks:
        if (block.pdf_path, block.page_index) != (first.pdf_path, first.page_index):
            raise ValueError("render_overlay expects blocks from one page")
    image = render_pdf_page(Path(first.pdf_path), first.page_index, dpi).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for block in blocks:
        bbox = _scale_bbox(block, image)
        draw.rectangle(bbox, fill=(255, 220, 0, 72), outline=(255, 128, 0, 255), width=4)
    composed = Image.alpha_composite(image, overlay).convert("RGB")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"page_{safe_stem(first.pdf_path)}_{first.page_no}_overlay.png"
    composed.save(path)
    return composed, str(path)


def render_crops(blocks: list[EvidenceBlock], output_dir: Path, dpi: int = 144) -> list[str]:
    paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for block in blocks:
        image = render_pdf_page(Path(block.pdf_path), block.page_index, dpi).convert("RGB")
        crop = image.crop(_scale_bbox(block, image))
        path = output_dir / f"page_{safe_stem(block.pdf_path)}_{block.page_no}_crop_block_{block.block_id}.png"
        crop.save(path)
        paths.append(str(path))
    return paths


def group_blocks_by_page(blocks: list[EvidenceBlock]) -> list[list[EvidenceBlock]]:
    groups: dict[tuple[str, int], list[EvidenceBlock]] = {}
    for block in blocks:
        groups.setdefault((block.pdf_path, block.page_index), []).append(block)
    return list(groups.values())
```

- [ ] **Step 5: Run tests and syntax checks**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_blocks.py -q
python -m py_compile grounded_qa/visualization.py
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add grounded_qa/blocks.py grounded_qa/visualization.py tests/test_grounded_qa_blocks.py
git commit -m "feat: add evidence block scoring and visualization"
```

## Task 6: Pipeline Orchestration and Result Writing

**Files:**
- Create: `grounded_qa/pipeline.py`
- Create: `tests/test_grounded_qa_outputs.py`

- [ ] **Step 1: Write output serialization test**

Create `tests/test_grounded_qa_outputs.py`:

```python
import json

from grounded_qa.pipeline import write_json


def test_write_json_creates_parent_and_serializes_dataclasses(tmp_path):
    path = tmp_path / "nested" / "result.json"

    write_json(path, {"query": "hello", "pages": []})

    assert json.loads(path.read_text(encoding="utf-8")) == {"query": "hello", "pages": []}
```

- [ ] **Step 2: Run test and verify it fails**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_outputs.py -q
```

Expected: FAIL because `grounded_qa.pipeline` does not exist.

- [ ] **Step 3: Implement pipeline**

Create `grounded_qa/pipeline.py`:

```python
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from .answering import AnswerGenerator
from .blocks import extract_text_blocks, score_blocks
from .critics import CompletenessCritic, EvidenceSupportCritic
from .reranker import PageReranker
from .retrieval import PageRetriever, dedupe_pages
from .schemas import RerankedPage, RunArtifacts, to_plain
from .visualization import group_blocks_by_page, render_crops, render_overlay


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_plain(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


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
        selected_final = [RerankedPage(retrieved=page, reranker_score=0.0, reranker_rank=i) for i, page in enumerate(deduped_retrieved, start=1)]

        final_answer, final_page_answers = self.answer_generator.answer_pages(query, selected_final)

        blocks = []
        for page in selected_final:
            page_blocks = extract_text_blocks(page)
            if not page_blocks:
                warnings.append(f"No text blocks extracted for {page.meta.pdf_path} page {page.meta.page_no}.")
            blocks.extend(page_blocks)
        candidate_blocks = score_blocks(query, final_answer, blocks, top_k=self.evidence_top_k) if blocks else []

        overlay_paths: list[str] = []
        crop_paths: list[str] = []
        evidence_results = []
        if candidate_blocks:
            for page_blocks in group_blocks_by_page(candidate_blocks):
                overlay_image, overlay_path = render_overlay(page_blocks, evidence_dir, dpi=self.dpi)
                overlay_paths.append(overlay_path)
                crop_paths.extend(render_crops(page_blocks, evidence_dir, dpi=self.dpi))
                evidence_results.append(
                    self.evidence_critic.review(query, final_answer, page_blocks, overlay_image)
                )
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
```

- [ ] **Step 4: Run tests and syntax checks**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_outputs.py -q
python -m py_compile grounded_qa/pipeline.py
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add grounded_qa/pipeline.py tests/test_grounded_qa_outputs.py
git commit -m "feat: orchestrate page grounded qa pipeline"
```

## Task 7: CLI Entry Point

**Files:**
- Create: `page_grounded_qa.py`

- [ ] **Step 1: Implement CLI**

Create `page_grounded_qa.py`:

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from infer_stage1_retrieve_generate import Stage1RetrieverGenerator

from grounded_qa.answering import AnswerGenerator
from grounded_qa.critics import CompletenessCritic, EvidenceSupportCritic
from grounded_qa.pipeline import PageGroundedQAPipeline
from grounded_qa.reranker import QwenVlReranker
from grounded_qa.retrieval import PageRetriever, load_index_or_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Page-first grounded QA with reranked evidence.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", default="", help="Path to one existing PDF page index .pt file.")
    source.add_argument("--index-dir", default="", help="Directory containing existing PDF page index .pt files.")
    parser.add_argument("--question", required=True, help="User question.")
    parser.add_argument("--output-dir", default="./outputs/grounded_qa", help="Parent output directory.")

    parser.add_argument("--model-path", default="./models/base_models/qwen3-vl-4b-instruct")
    parser.add_argument("--adapter-path", default="./outputs/stage1_base_retriever/adapter_latest")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    parser.add_argument("--max-num-visual-tokens", type=int, default=1280)
    parser.add_argument("--embed-dim", type=int, default=320)
    parser.add_argument("--retrieval-head-name", default="custom_text_proj")
    parser.add_argument("--enable-bidirectional-attention", type=int, default=0, choices=[0, 1])

    parser.add_argument("--reranker-model-path", default="Qwen/Qwen3-VL-Reranker-2B")
    parser.add_argument("--reranker-device", default="auto", choices=["auto", "cuda", "cpu"])

    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rerank-top-k", type=int, default=1)
    parser.add_argument("--refine-top-k", type=int, default=5)
    parser.add_argument("--max-refinement-rounds", type=int, default=1)
    parser.add_argument("--evidence-top-k", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=144)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    loaded_index = load_index_or_dir(index=args.index, index_dir=args.index_dir)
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
    retriever = PageRetriever(engine=engine, loaded_index=loaded_index)
    reranker = QwenVlReranker(
        model_path=args.reranker_model_path,
        device=args.reranker_device,
        dpi=args.dpi,
    )
    answer_generator = AnswerGenerator(engine=engine, dpi=args.dpi, max_new_tokens=args.max_new_tokens)
    completeness_critic = CompletenessCritic(engine=engine, dpi=args.dpi, max_new_tokens=args.max_new_tokens)
    evidence_critic = EvidenceSupportCritic(engine=engine, max_new_tokens=args.max_new_tokens)
    pipeline = PageGroundedQAPipeline(
        retriever=retriever,
        reranker=reranker,
        answer_generator=answer_generator,
        completeness_critic=completeness_critic,
        evidence_critic=evidence_critic,
        output_dir=Path(args.output_dir),
        top_k=args.top_k,
        rerank_top_k=args.rerank_top_k,
        refine_top_k=args.refine_top_k,
        max_refinement_rounds=args.max_refinement_rounds,
        evidence_top_k=args.evidence_top_k,
        dpi=args.dpi,
    )
    result = pipeline.run(args.question)
    print(result["artifacts"].result_json_path if hasattr(result["artifacts"], "result_json_path") else result["artifacts"]["result_json_path"])


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Check CLI help**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
python page_grounded_qa.py --help
```

Expected: help text includes `--reranker-model-path`, `--top-k`, `--rerank-top-k`, `--evidence-top-k`.

- [ ] **Step 3: Commit**

```bash
git add page_grounded_qa.py
git commit -m "feat: add page grounded qa cli"
```

## Task 8: Full Test Pass and Smoke Test

**Files:**
- Modify only if verification reveals a defect in files created by earlier tasks.

- [ ] **Step 1: Run unit tests**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
pytest tests/test_grounded_qa_json_utils.py tests/test_grounded_qa_retrieval.py tests/test_grounded_qa_blocks.py tests/test_grounded_qa_outputs.py -q
```

Expected: all tests PASS.

- [ ] **Step 2: Run package syntax check**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
python -m compileall grounded_qa page_grounded_qa.py
```

Expected: no syntax errors.

- [ ] **Step 3: Run reranker load smoke test only if GPU memory is available**

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
python - <<'PY'
from grounded_qa.reranker import QwenVlReranker
reranker = QwenVlReranker(model_path="Qwen/Qwen3-VL-Reranker-2B", device="cuda")
print("reranker_loaded", reranker.model_path)
PY
```

Expected: prints `reranker_loaded Qwen/Qwen3-VL-Reranker-2B`.

If this fails because weights are not cached or network/model download is unavailable, record the exact error and retry with the local ModelScope cache path supplied by the user.

- [ ] **Step 4: Run user-provided integration query when the correct index is known**

Use the user-provided expected behavior:

```text
query: How high should the ladder extend above the landing platform?
expected answer: The ladder should extend about 1 meter above the landing platform.
expected page: 25
```

Run with the actual index path that contains this document:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
python page_grounded_qa.py \
  --index-dir ./index/per_pdf \
  --question "How high should the ladder extend above the landing platform?" \
  --output-dir ./outputs/grounded_qa \
  --top-k 5 \
  --rerank-top-k 1 \
  --refine-top-k 5 \
  --max-refinement-rounds 1 \
  --evidence-top-k 3
```

Expected:

- `result.json` is printed.
- `selected_initial_pages` or `selected_final_pages` includes page 25 when that page is in the candidate index.
- `final_answer.txt` contains "about 1 meter above the landing platform" or equivalent wording.
- `evidence/` contains at least one overlay image.

- [ ] **Step 5: Inspect final git status**

```bash
git status --short --branch
```

Expected:

- New implementation commits are ahead of `origin/main`.
- Pre-existing unrelated modified files remain untouched unless they were intentionally part of this implementation.

- [ ] **Step 6: Final implementation commit if verification changed files**

If Step 4 or Step 5 required fixes:

```bash
git add grounded_qa page_grounded_qa.py tests
git commit -m "fix: stabilize page grounded qa smoke test"
```

## Self-Review Checklist

- Spec coverage:
  - CLI-first implementation: Task 7.
  - Scheme B modular package layout: Tasks 1-7.
  - PageRetriever uses Qwen3-VL LoRA-on: Task 2 via `engine.encode_query()`.
  - Answer and critics use Qwen3-VL LoRA-off: Task 4 via `engine.generate()`.
  - Qwen3-VL-Reranker-2B Top5 to Top1: Task 3 and Task 6.
  - Refinement subqueries Top5 to Top1: Task 6.
  - Maximum one refinement round default: Task 6 and Task 7.
  - Evidence Top3 default: Task 5, Task 6, and Task 7.
  - PyMuPDF text block MVP: Task 5.
  - EVisRAG development: every verification command.
- Placeholder scan:
  - No unresolved placeholder markers or vague "add tests" steps are intentionally present.
- Type consistency:
  - `PageMeta`, `RetrievedPage`, `RerankedPage`, `EvidenceBlock`, `CompletenessResult`, `EvidenceSupportResult`, and `RunArtifacts` are defined before use.
  - `PageGroundedQAPipeline.run()` returns a serializable dictionary and writes artifacts.
  - CLI arguments map directly to pipeline constructor names.
