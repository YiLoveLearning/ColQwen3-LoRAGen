# Page-Grounded QA with Reranked Evidence Design

## Goal

Build a command-line MVP for page-first document question answering with block-level evidence grounding.
The system should reuse the current ColQwen3 page retriever and Qwen3-VL generation code, add Qwen3-VL-Reranker-2B for fast Top1 page selection, and produce traceable outputs containing the final answer, retrieval history, candidate evidence blocks, accepted supporting blocks, overlay images, and crops.

## Scope

This MVP implements the full runtime loop, but keeps several components intentionally simple:

- Page retrieval uses the existing Qwen3-VL backbone with LoRA on and retrieval head on.
- Page reranking uses Qwen3-VL-Reranker-2B to rerank the retriever Top5 and select Top1 for answer generation.
- Answer generation and both critics reuse the current `Stage1RetrieverGenerator.generate()` path with LoRA off and the native generation head.
- Completeness refinement runs at most one round via `--max-refinement-rounds 1`.
- Block extraction uses PyMuPDF text blocks and bounding boxes.
- Patch heatmap integration is represented as an optional interface and output field, but the first implementation does not block on heatmap availability.
- Reranking is part of the MVP, not an optional future feature.

Out of scope for this MVP:

- PaddleOCR integration.
- Dedicated layout parser integration for tables, formulas, figures, captions, or chart regions.
- Multi-round iterative refinement beyond one completeness critic round.
- Web UI or service API.
- Full patch-level heatmap to block projection unless the existing retriever exposes it cleanly during implementation.

## Existing Code Reuse

The new feature should not reshape the current training and evaluation scripts. It should add a small package plus a CLI while importing stable helpers from existing scripts.

Primary reuse points:

- `infer_stage1_retrieve_generate.py`
  - Reuse `Stage1RetrieverGenerator`.
  - Reuse `render_pdf_page`.
  - Reuse `load_embeddings_from_index` where practical.
  - Keep retrieval/generation mode switching behavior intact.
- `pdf_page_retrieval.py`
  - Reuse the `.pt` index payload format.
  - Preserve compatibility with `pdf_path`, `page_embeddings`, `base_model_path`, `adapter_path`, `dpi`, and page order.
- `train_colqwen3_lora_ddp.py`
  - Continue relying on existing retrieval head installation and attention patch helpers through the current scripts.

## Runtime Model Roles

The pipeline uses different model roles with clear names:

- `PageRetriever`
  - Model: current Qwen3-VL backbone.
  - Mode: LoRA on, retrieval head on.
  - Purpose: encode the query and score against existing page embeddings.
- `PageReranker`
  - Model: `Qwen/Qwen3-VL-Reranker-2B` or local ModelScope/Hugging Face path.
  - Purpose: rerank retrieved candidate pages and select Top1.
- `AnswerGenerator`
  - Model: current Qwen3-VL backbone.
  - Mode: LoRA off, native generation head.
  - Purpose: answer from complete page images.
- `CompletenessCritic`
  - Model: same LoRA-off generation path as `AnswerGenerator`.
  - Purpose: check whether the initial answer is complete and produce missing points plus subqueries.
- `EvidenceSupportCritic`
  - Model: same LoRA-off generation path as `AnswerGenerator`.
  - Purpose: verify candidate evidence blocks against the final answer using overlay/crop images and block text.

## CLI

Add a new command-line entry point:

```bash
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

Supported inputs:

- `--index`: one existing `.pt` index file.
- `--index-dir`: directory containing multiple `.pt` index files.
- Exactly one of `--index` or `--index-dir` is required.
- `--question`: single query string.
- `--output-dir`: parent directory for timestamped run output.
- Existing model/adapter/device parameters should mirror `infer_stage1_retrieve_generate.py` where possible.
- New reranker parameters:
  - `--reranker-model-path`, defaulting to `Qwen/Qwen3-VL-Reranker-2B`.
  - `--reranker-device`, defaulting to `auto`.
  - `--reranker-max-pixels` and `--reranker-min-pixels` if the selected implementation exposes them.

Development and smoke testing should run inside the remote conda environment:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate EVisRAG
```

## Data Flow

1. The CLI loads all page embeddings and metadata from `--index` or `--index-dir`.
2. `PageRetriever` encodes the user query with LoRA on and retrieves Top5 pages by multi-vector score.
3. `PageReranker` receives the query and the Top5 rendered page images, scores them with Qwen3-VL-Reranker-2B, and selects Top1.
4. `AnswerGenerator` receives the Top1 page image and an answer-role prompt, then generates `initial_answer`.
5. `CompletenessCritic` receives the original query, Top1 page metadata, initial answer, and available page/block text. It returns JSON with:
   - `is_complete`
   - `missing_points`
   - `subqueries`
   - `reason`
6. If `is_complete` is false and `--max-refinement-rounds` is greater than zero, each subquery runs:
   - `PageRetriever` Top5.
   - `PageReranker` Top1.
   - Merge the reranked page with the original page set, deduplicating by index file, PDF path, and page number.
7. `AnswerGenerator` generates a final answer from the final selected page set.
   - If there is one page, answer directly from that page.
   - If there are multiple pages after refinement, generate a short page-level answer per selected page and then run a text fusion prompt to produce `final_answer`.
8. `BlockExtractor` extracts PyMuPDF text blocks from final selected pages.
9. `BlockScorer` scores blocks using:
   - token overlap with the query,
   - token overlap with the final answer,
   - exact phrase matches where available,
   - block text length sanity checks,
   - optional heatmap score field if available later.
10. `BlockScorer` selects `--evidence-top-k 3` candidate blocks.
11. `Visualizer` renders page overlays and block crops for candidates.
12. `EvidenceSupportCritic` receives the final answer, candidate block records, OCR/PyMuPDF text spans, overlay image, and crops. It returns JSON selecting supported blocks.
13. `ResultWriter` writes all structured files and visual artifacts.

## Reranker Design

`PageReranker` should have a small, replaceable interface:

```python
class PageReranker:
    def rerank(self, query: str, pages: list[RetrievedPage]) -> list[RerankedPage]:
        ...
```

The Qwen3-VL-Reranker-2B implementation should:

- Accept rendered page images for the Top5 retrieved pages.
- Use an instruction tailored to visual document page relevance.
- Return a relevance score per candidate page.
- Preserve the original retriever rank and retriever score in the output.
- Sort descending by reranker score.
- Select Top1 by default via `--rerank-top-k 1`.

The implementation should tolerate model-loading failures gracefully by failing with a clear message that includes the active conda environment expectation and the reranker model path.

## Critic Prompt Roles

Critics must be visibly separated in code, logs, JSON, and prompt constants.

Recommended names:

- `CompletenessCritic`
- `EvidenceSupportCritic`

Prompt constants:

- `COMPLETENESS_CRITIC_PROMPT`
- `EVIDENCE_SUPPORT_CRITIC_PROMPT`

`CompletenessCritic` output contract:

```json
{
  "critic_name": "CompletenessCritic",
  "is_complete": false,
  "missing_points": ["specific missing information"],
  "subqueries": ["targeted retrieval query"],
  "reason": "brief explanation"
}
```

`EvidenceSupportCritic` output contract:

```json
{
  "critic_name": "EvidenceSupportCritic",
  "supported_blocks": [
    {
      "block_id": "page_25_block_3",
      "support_level": "direct",
      "score": 0.92,
      "reason": "The block states the required ladder extension above the landing platform."
    }
  ],
  "rejected_blocks": [
    {
      "block_id": "page_25_block_1",
      "reason": "Related to ladders but does not state the extension height."
    }
  ],
  "needs_joint_support": false
}
```

Both critics should enforce JSON parsing with fallback behavior:

- If `CompletenessCritic` output is not valid JSON, record the raw text, set `critic_parse_error=true`, and continue as complete with no subqueries.
- If `EvidenceSupportCritic` output is not valid JSON, record the raw text, set `critic_parse_error=true`, and accept the top-ranked block from `BlockScorer` with a fallback note.

## Evidence Blocks

First implementation block records come from PyMuPDF text blocks:

```json
{
  "block_id": "document_p25_b3",
  "pdf_path": "/path/to/document.pdf",
  "page_no": 25,
  "page_index": 24,
  "bbox": [72.0, 148.0, 492.0, 196.0],
  "text": "The ladder should extend about 1 meter above the landing platform.",
  "block_type": "text",
  "scores": {
    "query_overlap": 0.41,
    "answer_overlap": 0.83,
    "phrase_match": 1.0,
    "heatmap": null,
    "total": 0.78
  }
}
```

The design keeps `block_type` even though the MVP only emits `text`, so later OCR/layout components can emit `title`, `table`, `formula`, `figure`, `caption`, or `image`.

## Output Directory

Each run writes to a timestamped directory:

```text
outputs/grounded_qa/<timestamp>/
  result.json
  retrieved_pages.json
  initial_answer.txt
  final_answer.txt
  evidence/
    page_<safe_pdf_stem>_<page_no>_overlay.png
    page_<safe_pdf_stem>_<page_no>_crop_block_<block_id>.png
```

`result.json` should include:

- `query`
- `settings`
- `initial_retrieval`
- `reranked_initial_pages`
- `selected_initial_pages`
- `initial_answer`
- `completeness_critic`
- `refinement_retrieval`
- `selected_final_pages`
- `final_answer`
- `candidate_blocks`
- `evidence_support_critic`
- `supported_blocks`
- `artifacts`
- `warnings`

## Error Handling

The CLI should fail early and clearly for:

- missing index path,
- both `--index` and `--index-dir` being supplied,
- neither `--index` nor `--index-dir` being supplied,
- missing PDF referenced by an index payload,
- empty page embeddings,
- missing base model path,
- missing adapter path,
- reranker model loading failure,
- no retrievable pages.

The CLI should continue with warnings for:

- critic JSON parse failure,
- no extracted PyMuPDF text blocks on a selected page,
- no accepted evidence blocks after critic verification,
- unavailable patch heatmap.

## Testing Strategy

Unit tests should cover:

- index loading and metadata normalization,
- retrieval result deduplication,
- critic JSON parser fallback,
- PyMuPDF block scoring with deterministic text examples,
- output directory and result schema writing.

Integration smoke test should run in `EVisRAG` with the user-provided example:

```text
query: How high should the ladder extend above the landing platform?
expected answer: The ladder should extend about 1 meter above the landing platform.
expected page: 25
```

Expected smoke-test behavior:

- Initial retriever Top5 contains the expected document page or a nearby relevant page.
- Reranker selects page 25 as Top1 when the candidate pool contains it.
- Final answer includes "about 1 meter above the landing platform" or an equivalent wording.
- Evidence grounding returns at least one block on page 25 whose text supports the answer.
- Overlay image highlights the accepted block bbox.

## Open Extension Points

The MVP should leave clear seams for:

- replacing PyMuPDF blocks with PaddleOCR/layout parser blocks,
- adding patch heatmap projection into `BlockScorer`,
- enabling TopN reranked pages for harder questions,
- adding a reranker batching implementation,
- adding a service/API wrapper around the CLI pipeline,
- persisting intermediate page images for debugging.

## Approval Checklist

- CLI-first implementation.
- Scheme B modular package layout.
- Page retrieval uses Qwen3-VL LoRA-on.
- Answer and critics use current Qwen3-VL LoRA-off generation path.
- Qwen3-VL-Reranker-2B reranks initial Top5 to Top1.
- Refinement subqueries also retrieve Top5 and rerank Top1.
- Maximum refinement rounds defaults to one.
- Evidence candidates default to Top3.
- First block implementation uses PyMuPDF text blocks and bbox.
- Development and testing use conda environment `EVisRAG`.
