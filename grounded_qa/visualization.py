from __future__ import annotations

import re
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

from .schemas import EvidenceBlock


def safe_stem(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(value).stem).strip("_") or "document"


def _scale_bbox(block: EvidenceBlock, image: Image.Image) -> tuple[int, int, int, int]:
    doc = fitz.open(block.pdf_path)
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


def render_overlay_image(blocks: list[EvidenceBlock], dpi: int = 144) -> Image.Image:
    if not blocks:
        raise ValueError("cannot render overlay without blocks")
    first = blocks[0]
    for block in blocks:
        if (block.pdf_path, block.page_index) != (first.pdf_path, first.page_index):
            raise ValueError("render_overlay expects blocks from one page")

    from cli.infer_stage1_retrieve_generate import render_pdf_page

    image = render_pdf_page(Path(first.pdf_path), first.page_index, dpi).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for block in blocks:
        bbox = _scale_bbox(block, image)
        draw.rectangle(bbox, fill=(255, 220, 0, 72), outline=(255, 128, 0, 255), width=4)
    return Image.alpha_composite(image, overlay).convert("RGB")


def render_overlay_crop_image(blocks: list[EvidenceBlock], dpi: int = 144, padding: int = 16) -> Image.Image:
    if not blocks:
        raise ValueError("cannot render crop overlay without blocks")
    first = blocks[0]
    for block in blocks:
        if (block.pdf_path, block.page_index) != (first.pdf_path, first.page_index):
            raise ValueError("render_overlay_crop_image expects blocks from one page")

    from cli.infer_stage1_retrieve_generate import render_pdf_page

    image = render_pdf_page(Path(first.pdf_path), first.page_index, dpi).convert("RGBA")
    scaled_boxes = [_scale_bbox(block, image) for block in blocks]
    min_x = max(0, min(box[0] for box in scaled_boxes) - padding)
    min_y = max(0, min(box[1] for box in scaled_boxes) - padding)
    max_x = min(image.width, max(box[2] for box in scaled_boxes) + padding)
    max_y = min(image.height, max(box[3] for box in scaled_boxes) + padding)

    crop = image.crop((min_x, min_y, max_x, max_y))
    overlay = Image.new("RGBA", crop.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for box in scaled_boxes:
        draw.rectangle(
            (box[0] - min_x, box[1] - min_y, box[2] - min_x, box[3] - min_y),
            fill=(255, 220, 0, 72),
            outline=(255, 128, 0, 255),
            width=4,
        )
    return Image.alpha_composite(crop, overlay).convert("RGB")


def render_overlay(blocks: list[EvidenceBlock], output_dir: Path, dpi: int = 144) -> tuple[Image.Image, str]:
    if not blocks:
        raise ValueError("cannot render overlay without blocks")
    first = blocks[0]
    composed = render_overlay_image(blocks, dpi=dpi)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"page_{safe_stem(first.pdf_path)}_{first.page_no}_overlay.png"
    composed.save(path)
    return composed, str(path)


def render_crops(blocks: list[EvidenceBlock], output_dir: Path, dpi: int = 144) -> list[str]:
    paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for block in blocks:
        from cli.infer_stage1_retrieve_generate import render_pdf_page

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
