"""Data preparation entry point: download QASPER, render images, build training samples."""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.render_papers import render_all_papers
from src.data.build_samples import build_all_samples


def main():
    data_dir = project_root / "data"
    raw_dir = str(data_dir / "raw")
    img_dir = str(data_dir / "rendered_images")
    processed_dir = str(data_dir / "processed")

    print("=" * 60)
    print("Step 1: Render paper sections to images")
    print("=" * 60)
    image_manifest = render_all_papers(
        data_dir=raw_dir,
        output_dir=img_dir,
        cache_dir=raw_dir,
    )

    print("\n" + "=" * 60)
    print("Step 2: Build training samples")
    print("=" * 60)
    build_all_samples(
        output_dir=processed_dir,
        image_dir=img_dir,
        cache_dir=raw_dir,
    )

    print("\nData preparation complete!")
    print(f"  Rendered images: {img_dir}")
    print(f"  Training data:   {processed_dir}")


if __name__ == "__main__":
    main()
