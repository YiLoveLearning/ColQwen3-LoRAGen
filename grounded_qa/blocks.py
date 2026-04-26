from __future__ import annotations

import json
import math
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

import fitz
import torch
from PIL import Image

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


_MINERU_CACHE_ROOT = Path(os.environ.get("MINERU_CACHE_ROOT", "outputs/mineru_page_cache"))


def _page_rect(pdf_path: str, page_index: int) -> fitz.Rect:
    doc = fitz.open(pdf_path)
    try:
        return fitz.Rect(doc.load_page(page_index).rect)
    finally:
        doc.close()


def _image_bbox_to_pdf_bbox(
    bbox: tuple[float, float, float, float],
    image_size: tuple[int, int],
    pdf_rect: fitz.Rect,
) -> tuple[float, float, float, float]:
    image_width, image_height = image_size
    x0, y0, x1, y1 = bbox
    return (
        float(x0 / image_width * pdf_rect.width),
        float(y0 / image_height * pdf_rect.height),
        float(x1 / image_width * pdf_rect.width),
        float(y1 / image_height * pdf_rect.height),
    )


def _words_in_pdf_bbox(pdf_path: str, page_index: int, bbox: tuple[float, float, float, float]) -> str:
    doc = fitz.open(pdf_path)
    try:
        page = doc.load_page(page_index)
        x0, y0, x1, y1 = bbox
        words = []
        for word in page.get_text("words"):
            wx0, wy0, wx1, wy1, text, *_ = word
            cx = (wx0 + wx1) / 2.0
            cy = (wy0 + wy1) / 2.0
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                words.append(str(text))
        return " ".join(words)
    finally:
        doc.close()


def parse_mineru_model_blocks(
    payload: Any,
    pdf_path: str,
    page_index: int,
    page_no: int,
    pdf_size: tuple[float, float],
) -> list[EvidenceBlock]:
    if not isinstance(payload, list) or not payload:
        return []
    page_payload = payload[0]
    page_info = page_payload.get("page_info", {})
    page_width = float(page_info.get("width") or 1.0)
    page_height = float(page_info.get("height") or 1.0)
    pdf_width, pdf_height = pdf_size
    blocks: list[EvidenceBlock] = []
    stem = Path(pdf_path).stem
    for idx, item in enumerate(page_payload.get("layout_dets", [])):
        label = str(item.get("label", "")).strip()
        if label == "ocr_text" or "bbox" not in item:
            continue
        x0, y0, x1, y1 = [float(v) for v in item["bbox"]]
        pdf_bbox = (
            x0 / page_width * pdf_width,
            y0 / page_height * pdf_height,
            x1 / page_width * pdf_width,
            y1 / page_height * pdf_height,
        )
        text = ""
        if Path(pdf_path).exists():
            text = " ".join(_words_in_pdf_bbox(pdf_path, page_index, pdf_bbox).split())
        if not text:
            text = f"[{label or 'layout'} block]"
        blocks.append(
            EvidenceBlock(
                block_id=f"{stem}_p{page_no}_mineru_{idx}",
                pdf_path=pdf_path,
                page_no=page_no,
                page_index=page_index,
                bbox=pdf_bbox,
                text=text,
                block_type=label or "layout",
                scores={
                    "layout_confidence": float(item["score"]) if "score" in item else None,
                    "layout_class": float(item["cls_id"]) if "cls_id" in item else None,
                },
            )
        )
    return blocks


def safe_cache_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(value).stem).strip("_") or "document"


def _mineru_output_root_for_page(pdf_path: str, page_no: int) -> Path:
    pdf_stem = safe_cache_stem(pdf_path)
    return _MINERU_CACHE_ROOT / pdf_stem / f"page_{page_no}"


def _mineru_model_json_path_for_page(pdf_path: str, page_no: int) -> Path:
    output_root = _mineru_output_root_for_page(pdf_path, page_no)
    pdf_name = Path(pdf_path).stem
    return output_root / pdf_name / "ocr" / f"{pdf_name}_model.json"


def _run_mineru_for_pdf_page(pdf_path: str, page_index: int, page_no: int) -> Path | None:
    model_json = _mineru_model_json_path_for_page(pdf_path, page_no)
    if model_json.exists():
        return model_json
    output_root = _mineru_output_root_for_page(pdf_path, page_no)
    output_root.mkdir(parents=True, exist_ok=True)
    mineru_bin = os.environ.get("MINERU_BIN", "/home/oyy/miniconda3/envs/mineru/bin/mineru")
    command = [
        mineru_bin,
        "-p",
        pdf_path,
        "-o",
        str(output_root),
        "-b",
        os.environ.get("MINERU_BACKEND", "pipeline"),
        "-m",
        os.environ.get("MINERU_METHOD", "ocr"),
        "-l",
        os.environ.get("MINERU_LANG", "en"),
        "-s",
        str(page_index),
        "-e",
        str(page_index),
        "-f",
        "false",
        "-t",
        "false",
    ]
    env = os.environ.copy()
    env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        subprocess.run(command, check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return model_json if model_json.exists() else None


def _extract_mineru_blocks(page: RerankedPage) -> list[EvidenceBlock]:
    model_json = _run_mineru_for_pdf_page(page.meta.pdf_path, page.meta.page_index, page.meta.page_no)
    if model_json is None:
        return []
    try:
        payload = json.loads(model_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    pdf_rect = _page_rect(page.meta.pdf_path, page.meta.page_index)
    return parse_mineru_model_blocks(
        payload=payload,
        pdf_path=page.meta.pdf_path,
        page_index=page.meta.page_index,
        page_no=page.meta.page_no,
        pdf_size=(float(pdf_rect.width), float(pdf_rect.height)),
    )


def extract_layout_blocks(page: RerankedPage, image: Image.Image | None = None) -> list[EvidenceBlock]:
    mineru_blocks = _extract_mineru_blocks(page)
    if mineru_blocks:
        return mineru_blocks
    return extract_text_blocks(page)


def parse_mineru_ocr_spans_for_block(
    payload: Any,
    parent_block: EvidenceBlock,
    pdf_size: tuple[float, float],
) -> list[EvidenceBlock]:
    if not isinstance(payload, list) or not payload:
        return []
    page_payload = payload[0]
    page_info = page_payload.get("page_info", {})
    page_width = float(page_info.get("width") or 1.0)
    page_height = float(page_info.get("height") or 1.0)
    pdf_width, pdf_height = pdf_size
    spans: list[EvidenceBlock] = []

    for item in page_payload.get("layout_dets", []):
        if str(item.get("label", "")).strip() != "ocr_text" or "bbox" not in item:
            continue
        text = " ".join(str(item.get("text", "")).split())
        if not text:
            continue
        x0, y0, x1, y1 = [float(v) for v in item["bbox"]]
        pdf_bbox = (
            x0 / page_width * pdf_width,
            y0 / page_height * pdf_height,
            x1 / page_width * pdf_width,
            y1 / page_height * pdf_height,
        )
        if _intersection_area(parent_block.bbox, pdf_bbox) <= 0:
            continue
        span_index = len(spans)
        spans.append(
            EvidenceBlock(
                block_id=f"{parent_block.block_id}_ocr_{span_index}",
                pdf_path=parent_block.pdf_path,
                page_no=parent_block.page_no,
                page_index=parent_block.page_index,
                bbox=pdf_bbox,
                text=text,
                block_type="ocr_text",
                scores={
                    "ocr_confidence": float(item["score"]) if "score" in item else None,
                },
            )
        )
    return spans


def _load_mineru_payload_for_block(block: EvidenceBlock) -> Any | None:
    model_json = _run_mineru_for_pdf_page(block.pdf_path, block.page_index, block.page_no)
    if model_json is None:
        return None
    try:
        return json.loads(model_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _extract_mineru_ocr_spans_for_block(block: EvidenceBlock) -> list[EvidenceBlock]:
    payload = _load_mineru_payload_for_block(block)
    if payload is None:
        return []
    pdf_rect = _page_rect(block.pdf_path, block.page_index)
    return parse_mineru_ocr_spans_for_block(
        payload=payload,
        parent_block=block,
        pdf_size=(float(pdf_rect.width), float(pdf_rect.height)),
    )


@lru_cache(maxsize=1)
def _rapidocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR()


def _polygon_to_bbox(points: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(points, (list, tuple)) or not points:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        xs.append(float(point[0]))
        ys.append(float(point[1]))
    if not xs or not ys:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _extract_rapidocr_spans_for_block(block: EvidenceBlock, dpi: int = 216) -> list[EvidenceBlock]:
    engine = _rapidocr_engine()
    if engine is None:
        return []

    from cli.infer_stage1_retrieve_generate import render_pdf_page

    image = render_pdf_page(Path(block.pdf_path), block.page_index, dpi).convert("RGB")
    crop_bbox = _block_bbox_in_image(block, image.size)
    crop = image.crop(crop_bbox)

    try:
        import numpy as np
    except ImportError:
        return []

    try:
        result, _ = engine(np.array(crop))
    except Exception:
        return []
    if not result:
        return []

    crop_x0, crop_y0, _, _ = crop_bbox
    pdf_rect = _page_rect(block.pdf_path, block.page_index)
    spans: list[EvidenceBlock] = []
    for item in result:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        bbox = _polygon_to_bbox(item[0])
        text = " ".join(str(item[1]).split()) if len(item) > 1 else ""
        score = float(item[2]) if len(item) > 2 else None
        if bbox is None or not text:
            continue
        ix0, iy0, ix1, iy1 = bbox
        page_box = (crop_x0 + ix0, crop_y0 + iy0, crop_x0 + ix1, crop_y0 + iy1)
        pdf_bbox = _image_bbox_to_pdf_bbox(page_box, image.size, pdf_rect)
        spans.append(
            EvidenceBlock(
                block_id=f"{block.block_id}_ocr_{len(spans)}",
                pdf_path=block.pdf_path,
                page_no=block.page_no,
                page_index=block.page_index,
                bbox=pdf_bbox,
                text=text,
                block_type="ocr_text",
                scores={"ocr_confidence": score},
            )
        )
    return spans


def extract_ocr_spans_for_block(block: EvidenceBlock, dpi: int = 216) -> list[EvidenceBlock]:
    merged: list[EvidenceBlock] = []
    seen: set[tuple[str, tuple[float, float, float, float]]] = set()
    for span in _extract_mineru_ocr_spans_for_block(block) + _extract_rapidocr_spans_for_block(block, dpi=dpi):
        key = (" ".join(span.text.lower().split()), tuple(round(value, 2) for value in span.bbox))
        if key in seen:
            continue
        seen.add(key)
        merged.append(span)
    return merged


def _block_bbox_in_image(block: EvidenceBlock, image_size: tuple[int, int]) -> tuple[float, float, float, float]:
    if not Path(block.pdf_path).exists():
        return block.bbox
    pdf_rect = _page_rect(block.pdf_path, block.page_index)
    image_width, image_height = image_size
    x0, y0, x1, y1 = block.bbox
    return (
        float(x0 / pdf_rect.width * image_width),
        float(y0 / pdf_rect.height * image_height),
        float(x1 / pdf_rect.width * image_width),
        float(y1 / pdf_rect.height * image_height),
    )


def _intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _top_percent_mean(values: list[float], percent: float = 0.2) -> float:
    if not values:
        return 0.0
    count = max(1, math.ceil(len(values) * percent))
    return float(sum(sorted(values, reverse=True)[:count]) / count)


def patch_score_for_block(
    block: EvidenceBlock,
    heatmap: torch.Tensor,
    image_size: tuple[int, int],
    patch_size: int = 28,
) -> dict[str, float]:
    if heatmap.ndim != 2:
        raise ValueError("heatmap must be a 2D tensor")
    grid_th, grid_tw = int(heatmap.shape[0]), int(heatmap.shape[1])
    if grid_th <= 0 or grid_tw <= 0:
        return {"patch_mean": 0.0, "patch_top20": 0.0, "patch_score": 0.0}

    scale_x = image_size[0] / float(grid_tw * patch_size)
    scale_y = image_size[1] / float(grid_th * patch_size)
    block_box = _block_bbox_in_image(block, image_size)
    weighted_sum = 0.0
    weight_sum = 0.0
    covered_values: list[float] = []

    heatmap_cpu = heatmap.detach().float().cpu()
    for i in range(grid_th):
        for j in range(grid_tw):
            patch_box = (
                j * patch_size * scale_x,
                i * patch_size * scale_y,
                (j + 1) * patch_size * scale_x,
                (i + 1) * patch_size * scale_y,
            )
            patch_area = max(1e-6, (patch_box[2] - patch_box[0]) * (patch_box[3] - patch_box[1]))
            weight = _intersection_area(block_box, patch_box) / patch_area
            if weight <= 0:
                continue
            value = float(heatmap_cpu[i, j].item())
            weighted_sum += value * weight
            weight_sum += weight
            covered_values.append(value)

    patch_mean = weighted_sum / (weight_sum + 1e-8) if weight_sum > 0 else 0.0
    patch_top20 = _top_percent_mean(covered_values, percent=0.2)
    patch_score = (0.3 * patch_mean) + (0.7 * patch_top20)
    return {
        "patch_mean": float(patch_mean),
        "patch_top20": float(patch_top20),
        "patch_score": float(patch_score),
    }


def score_blocks_by_heatmap(
    blocks: list[EvidenceBlock],
    heatmap: torch.Tensor,
    image_size: tuple[int, int],
    top_k: int,
) -> list[EvidenceBlock]:
    for block in blocks:
        block.scores.update(patch_score_for_block(block, heatmap, image_size))
        block.scores["total"] = block.scores["patch_score"]
    return sorted(blocks, key=lambda item: item.scores.get("patch_score", 0.0), reverse=True)[:top_k]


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
