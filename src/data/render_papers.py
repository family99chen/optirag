"""Render QASPER paper sections as images for visual input."""

import os
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from datasets import load_dataset
from tqdm import tqdm


CANVAS_SIZE = (384, 384)
BG_COLOR = (255, 255, 255)
TEXT_COLOR = (30, 30, 30)
TITLE_COLOR = (10, 10, 10)
MARGIN = 16
LINE_SPACING = 4


def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_section_image(
    section_name: str,
    paragraphs: list[str],
    save_path: str,
) -> None:
    """Render a paper section (title + paragraphs) into a 384x384 image."""
    img = Image.new("RGB", CANVAS_SIZE, BG_COLOR)
    draw = ImageDraw.Draw(img)

    title_font = _get_font(14, bold=True)
    body_font = _get_font(10)

    y = MARGIN
    usable_w = CANVAS_SIZE[0] - 2 * MARGIN

    chars_per_line = max(usable_w // 6, 30)

    if section_name:
        wrapped_title = textwrap.fill(section_name, width=chars_per_line)
        for line in wrapped_title.split("\n"):
            draw.text((MARGIN, y), line, font=title_font, fill=TITLE_COLOR)
            y += title_font.size + LINE_SPACING
        y += 6

    for para in paragraphs:
        if y >= CANVAS_SIZE[1] - MARGIN:
            break
        wrapped = textwrap.fill(para.strip(), width=chars_per_line + 10)
        for line in wrapped.split("\n"):
            if y >= CANVAS_SIZE[1] - MARGIN:
                break
            draw.text((MARGIN, y), line, font=body_font, fill=TEXT_COLOR)
            y += body_font.size + LINE_SPACING
        y += 4

    img.save(save_path, "PNG")


def render_paper_sections(
    paper_id: str,
    full_text: dict,
    output_dir: str,
) -> list[str]:
    """Render all sections of a paper, return list of saved image paths."""
    paper_dir = os.path.join(output_dir, paper_id)
    os.makedirs(paper_dir, exist_ok=True)

    section_names = full_text["section_name"]
    paragraphs_list = full_text["paragraphs"]
    saved_paths = []

    for i, (sec_name, paras) in enumerate(zip(section_names, paragraphs_list)):
        img_path = os.path.join(paper_dir, f"section_{i:03d}.png")
        if not os.path.exists(img_path):
            render_section_image(sec_name, paras, img_path)
        saved_paths.append(img_path)

    return saved_paths


def render_all_papers(
    data_dir: str = "data/raw",
    output_dir: str = "data/rendered_images",
    cache_dir: str = "data/raw",
) -> dict[str, list[str]]:
    """Download QASPER and render all paper sections to images.

    Returns mapping from paper_id -> list of section image paths.
    """
    print("Loading QASPER dataset...")
    ds = load_dataset(
        "allenai/qasper",
        revision="refs/convert/parquet",
        cache_dir=cache_dir,
    )

    all_paths = {}
    for split_name in ["train", "validation"]:
        split = ds[split_name]
        print(f"Rendering {split_name} split ({len(split)} papers)...")

        for row in tqdm(split, desc=f"Rendering {split_name}"):
            paper_id = row["id"]
            full_text = row["full_text"]
            paths = render_paper_sections(paper_id, full_text, output_dir)
            all_paths[paper_id] = paths

    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(all_paths, f, indent=2)
    print(f"Saved manifest to {manifest_path}")

    return all_paths


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    render_all_papers(
        data_dir=str(project_root / "data" / "raw"),
        output_dir=str(project_root / "data" / "rendered_images"),
        cache_dir=str(project_root / "data" / "raw"),
    )
