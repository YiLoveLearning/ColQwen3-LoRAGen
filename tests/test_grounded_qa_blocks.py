import torch

import grounded_qa.blocks as blocks_module
from grounded_qa.blocks import (
    extract_ocr_spans_for_block,
    parse_mineru_model_blocks,
    parse_mineru_ocr_spans_for_block,
    score_blocks,
    score_blocks_by_heatmap,
)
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


def test_score_blocks_by_heatmap_prefers_block_covering_hot_patches():
    blocks = [
        EvidenceBlock(
            block_id="cold",
            pdf_path="doc.pdf",
            page_no=1,
            page_index=0,
            bbox=(0.0, 0.0, 56.0, 56.0),
            text="Cold region.",
        ),
        EvidenceBlock(
            block_id="hot",
            pdf_path="doc.pdf",
            page_no=1,
            page_index=0,
            bbox=(56.0, 56.0, 112.0, 112.0),
            text="Hot region.",
        ),
    ]
    heatmap = torch.tensor(
        [
            [0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.9, 0.8],
            [0.1, 0.1, 0.7, 0.6],
        ]
    )

    scored = score_blocks_by_heatmap(blocks=blocks, heatmap=heatmap, image_size=(112, 112), top_k=1)

    assert scored[0].block_id == "hot"
    assert scored[0].scores["patch_score"] > scored[0].scores["patch_mean"]


def test_parse_mineru_model_blocks_keeps_image_blocks_without_text():
    payload = [
        {
            "page_info": {"page_no": 0, "width": 1000, "height": 2000},
            "layout_dets": [
                {
                    "label": "image",
                    "score": 0.9,
                    "bbox": [100, 200, 900, 1000],
                    "index": 1,
                },
                {
                    "label": "text",
                    "score": 0.7,
                    "bbox": [100, 1200, 500, 1300],
                    "index": 2,
                },
                {
                    "label": "ocr_text",
                    "score": 0.99,
                    "bbox": [120, 1210, 480, 1240],
                    "text": "ignored OCR span",
                },
            ],
        }
    ]

    blocks = parse_mineru_model_blocks(
        payload=payload,
        pdf_path="doc.pdf",
        page_index=22,
        page_no=23,
        pdf_size=(500.0, 1000.0),
    )

    assert [block.block_type for block in blocks] == ["image", "text"]
    assert blocks[0].text == "[image block]"
    assert blocks[0].bbox == (50.0, 100.0, 450.0, 500.0)


def test_parse_mineru_ocr_spans_for_block_filters_to_parent_bbox():
    payload = [
        {
            "page_info": {"page_no": 0, "width": 1000, "height": 2000},
            "layout_dets": [
                {
                    "label": "ocr_text",
                    "score": 0.95,
                    "bbox": [120, 220, 320, 280],
                    "text": "main earth bar",
                },
                {
                    "label": "ocr_text",
                    "score": 0.91,
                    "bbox": [700, 1400, 920, 1480],
                    "text": "outside block",
                },
            ],
        }
    ]
    parent = EvidenceBlock(
        block_id="figure-block",
        pdf_path="doc.pdf",
        page_no=23,
        page_index=22,
        bbox=(50.0, 100.0, 450.0, 500.0),
        text="[image block]",
        block_type="image",
    )

    spans = parse_mineru_ocr_spans_for_block(
        payload=payload,
        parent_block=parent,
        pdf_size=(500.0, 1000.0),
    )

    assert [span.block_id for span in spans] == ["figure-block_ocr_0"]
    assert spans[0].text == "main earth bar"
    assert spans[0].bbox == (60.0, 110.0, 160.0, 140.0)


def test_extract_ocr_spans_for_block_combines_mineru_and_rapidocr(monkeypatch):
    parent = EvidenceBlock(
        block_id="figure-block",
        pdf_path="doc.pdf",
        page_no=23,
        page_index=22,
        bbox=(50.0, 100.0, 450.0, 500.0),
        text="[image block]",
        block_type="image",
    )
    mineru_span = EvidenceBlock(
        block_id="figure-block_ocr_0",
        pdf_path="doc.pdf",
        page_no=23,
        page_index=22,
        bbox=(60.0, 110.0, 160.0, 140.0),
        text="main earth bar",
        block_type="ocr_text",
    )
    duplicate_rapidocr_span = EvidenceBlock(
        block_id="figure-block_ocr_0",
        pdf_path="doc.pdf",
        page_no=23,
        page_index=22,
        bbox=(60.0, 110.0, 160.0, 140.0),
        text="main earth bar",
        block_type="ocr_text",
    )
    rapidocr_span = EvidenceBlock(
        block_id="figure-block_ocr_1",
        pdf_path="doc.pdf",
        page_no=23,
        page_index=22,
        bbox=(170.0, 110.0, 250.0, 140.0),
        text="main bonding conductors",
        block_type="ocr_text",
    )

    monkeypatch.setattr(blocks_module, "_extract_mineru_ocr_spans_for_block", lambda block: [mineru_span])
    monkeypatch.setattr(
        blocks_module,
        "_extract_rapidocr_spans_for_block",
        lambda block, dpi=216: [duplicate_rapidocr_span, rapidocr_span],
    )

    spans = extract_ocr_spans_for_block(parent, dpi=216)

    assert [span.text for span in spans] == ["main earth bar", "main bonding conductors"]
