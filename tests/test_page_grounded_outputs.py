import json

from PIL import Image

from grounded_qa.pipeline import PageGroundedQAPipeline, select_candidate_blocks_for_evidence, write_json
from grounded_qa.schemas import (
    CompletenessResult,
    EvidenceBlock,
    EvidenceSupportResult,
    PageMeta,
    RerankedPage,
    RetrievedPage,
)


def test_write_json_creates_parent_and_serializes_dataclasses(tmp_path):
    path = tmp_path / "nested" / "result.json"

    write_json(path, {"query": "hello", "pages": []})

    assert json.loads(path.read_text(encoding="utf-8")) == {"query": "hello", "pages": []}


def test_evidence_images_render_only_supported_blocks(monkeypatch, tmp_path):
    page_meta = PageMeta(
        index_file="index.pt",
        pdf_path="manual.pdf",
        page_index=0,
        page_no=1,
    )
    selected_page = RerankedPage(
        retrieved=RetrievedPage(meta=page_meta, retriever_score=1.0, retriever_rank=1),
        reranker_score=1.0,
        reranker_rank=1,
    )
    supported = EvidenceBlock(
        block_id="supporting-block",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(0.0, 0.0, 10.0, 10.0),
        text="The ladder extends at least 1 meter above the landing.",
    )
    rejected = EvidenceBlock(
        block_id="rejected-block",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(20.0, 20.0, 30.0, 30.0),
        text="Unrelated inspection note.",
    )
    rendered_overlay_blocks = []
    rendered_crop_blocks = []

    class Retriever:
        def retrieve(self, query, top_k):
            return [selected_page.retrieved]

    class Reranker:
        def rerank(self, query, retrieved):
            return [selected_page]

    class AnswerGenerator:
        def answer_pages(self, query, pages):
            return "At least 1 meter above the landing.", []

    class CompletenessCritic:
        def review(self, query, pages, answer):
            return CompletenessResult(critic_name="CompletenessCritic", is_complete=True)

    class EvidenceCritic:
        def review(self, query, answer, candidate_blocks, overlay_image):
            assert [block.block_id for block in candidate_blocks] == ["supporting-block", "rejected-block"]
            return EvidenceSupportResult(
                critic_name="EvidenceSupportCritic",
                supported_blocks=[{"block_id": "supporting-block", "support_level": "direct"}],
                rejected_blocks=[{"block_id": "rejected-block"}],
            )

    def render_overlay(blocks, output_dir, dpi=144):
        rendered_overlay_blocks.append([block.block_id for block in blocks])
        return object(), str(output_dir / "overlay.png")

    def render_crops(blocks, output_dir, dpi=144):
        rendered_crop_blocks.append([block.block_id for block in blocks])
        return [str(output_dir / f"{block.block_id}.png") for block in blocks]

    monkeypatch.setattr("grounded_qa.pipeline.extract_layout_blocks", lambda page, image=None: [supported, rejected])
    monkeypatch.setattr("grounded_qa.pipeline.score_blocks", lambda query, answer, blocks, top_k: blocks)
    monkeypatch.setattr("grounded_qa.pipeline.render_overlay_image", lambda blocks, dpi=144: object(), raising=False)
    monkeypatch.setattr("grounded_qa.pipeline.render_overlay", render_overlay)
    monkeypatch.setattr("grounded_qa.pipeline.render_crops", render_crops)
    monkeypatch.setattr("grounded_qa.pipeline.extract_ocr_spans_for_block", lambda block, dpi=144: [])
    monkeypatch.setattr(
        "cli.infer_stage1_retrieve_generate.render_pdf_page",
        lambda pdf_path, page_index, dpi: Image.new("RGB", (100, 100), "white"),
    )

    pipeline = PageGroundedQAPipeline(
        retriever=Retriever(),
        reranker=Reranker(),
        answer_generator=AnswerGenerator(),
        completeness_critic=CompletenessCritic(),
        evidence_critic=EvidenceCritic(),
        output_dir=tmp_path,
        evidence_top_k=2,
    )

    result = pipeline.run("How high should the ladder extend?")

    assert rendered_overlay_blocks == [["supporting-block"]]
    assert rendered_crop_blocks == [["supporting-block"]]
    assert [block["block_id"] for block in result["supported_blocks"]] == ["supporting-block"]


def test_image_blocks_are_refined_with_ocr_spans_before_rendering(monkeypatch, tmp_path):
    page_meta = PageMeta(
        index_file="index.pt",
        pdf_path="manual.pdf",
        page_index=0,
        page_no=1,
    )
    selected_page = RerankedPage(
        retrieved=RetrievedPage(meta=page_meta, retriever_score=1.0, retriever_rank=1),
        reranker_score=1.0,
        reranker_rank=1,
    )
    image_block = EvidenceBlock(
        block_id="figure-block",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(0.0, 0.0, 100.0, 100.0),
        text="[image block]",
        block_type="image",
    )
    span_a = EvidenceBlock(
        block_id="figure-block_ocr_0",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(10.0, 10.0, 20.0, 20.0),
        text="main bonding conductors",
        block_type="ocr_text",
    )
    span_b = EvidenceBlock(
        block_id="figure-block_ocr_1",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(30.0, 30.0, 40.0, 40.0),
        text="main earth bar",
        block_type="ocr_text",
    )
    rendered_overlay_blocks = []
    rendered_crop_blocks = []
    critic_calls = []

    class Retriever:
        def retrieve(self, query, top_k):
            return [selected_page.retrieved]

    class Reranker:
        def rerank(self, query, retrieved):
            return [selected_page]

    class AnswerGenerator:
        def answer_pages(self, query, pages):
            return "The main bonding conductors connect to the main earth bar.", []

    class CompletenessCritic:
        def review(self, query, pages, answer):
            return CompletenessResult(critic_name="CompletenessCritic", is_complete=True)

    class EvidenceCritic:
        def review(self, query, answer, candidate_blocks, overlay_image):
            critic_calls.append([block.block_id for block in candidate_blocks])
            if candidate_blocks and candidate_blocks[0].block_id == "figure-block":
                return EvidenceSupportResult(
                    critic_name="EvidenceSupportCritic",
                    supported_blocks=[{"block_id": "figure-block", "support_level": "strong"}],
                    rejected_blocks=[],
                )
            return EvidenceSupportResult(
                critic_name="EvidenceSupportCritic",
                supported_blocks=[{"block_id": "figure-block_ocr_1", "support_level": "direct"}],
                rejected_blocks=[{"block_id": "figure-block_ocr_0"}],
            )

    def render_overlay(blocks, output_dir, dpi=144):
        rendered_overlay_blocks.append([block.block_id for block in blocks])
        return object(), str(output_dir / "overlay.png")

    def render_crops(blocks, output_dir, dpi=144):
        rendered_crop_blocks.append([block.block_id for block in blocks])
        return [str(output_dir / f"{block.block_id}.png") for block in blocks]

    monkeypatch.setattr("grounded_qa.pipeline.extract_layout_blocks", lambda page, image=None: [image_block])
    monkeypatch.setattr("grounded_qa.pipeline.render_overlay_image", lambda blocks, dpi=144: object(), raising=False)
    monkeypatch.setattr("grounded_qa.pipeline.render_overlay_crop_image", lambda blocks, dpi=144, padding=16: object())
    monkeypatch.setattr("grounded_qa.pipeline.render_overlay", render_overlay)
    monkeypatch.setattr("grounded_qa.pipeline.render_crops", render_crops)
    monkeypatch.setattr("grounded_qa.pipeline.extract_ocr_spans_for_block", lambda block, dpi=144: [span_a, span_b])
    monkeypatch.setattr(
        "cli.infer_stage1_retrieve_generate.render_pdf_page",
        lambda pdf_path, page_index, dpi: Image.new("RGB", (100, 100), "white"),
    )

    pipeline = PageGroundedQAPipeline(
        retriever=Retriever(),
        reranker=Reranker(),
        answer_generator=AnswerGenerator(),
        completeness_critic=CompletenessCritic(),
        evidence_critic=EvidenceCritic(),
        output_dir=tmp_path,
        evidence_top_k=1,
    )

    pipeline.run("What do the main bonding conductors connect to?")

    assert critic_calls == [["figure-block"], ["figure-block_ocr_0", "figure-block_ocr_1"]]
    assert rendered_overlay_blocks == [["figure-block_ocr_1"]]
    assert rendered_crop_blocks == [["figure-block_ocr_1"]]


def test_candidate_selection_keeps_best_table_or_image_block():
    title = EvidenceBlock(
        block_id="title",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(0.0, 0.0, 10.0, 10.0),
        text="Table 9(1)",
        block_type="figure_title",
        scores={"patch_score": 0.95},
    )
    subtitle = EvidenceBlock(
        block_id="subtitle",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(0.0, 10.0, 10.0, 20.0),
        text="Limiting Final Temperatures for Common Materials",
        block_type="figure_title",
        scores={"patch_score": 0.85},
    )
    footnote = EvidenceBlock(
        block_id="footnote",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(0.0, 20.0, 10.0, 30.0),
        text="Footnote text.",
        block_type="vision_footnote",
        scores={"patch_score": 0.75},
    )
    table = EvidenceBlock(
        block_id="table",
        pdf_path="manual.pdf",
        page_no=1,
        page_index=0,
        bbox=(0.0, 30.0, 10.0, 40.0),
        text="Actual table content.",
        block_type="table",
        scores={"patch_score": 0.60},
    )

    candidates = select_candidate_blocks_for_evidence(
        query="What is the limiting final temperature for 90°C thermosetting?",
        answer="250°C",
        blocks=[title, subtitle, footnote, table],
        evidence_top_k=3,
    )

    assert [block.block_id for block in candidates] == ["title", "subtitle", "table"]
