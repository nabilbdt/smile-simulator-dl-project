from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from pipeline.face_check import get_face_validator
from pipeline.mouth_mask import build_inner_mouth_masks, render_mask_debug_overlay
from pipeline.preprocess import load_and_normalize_image


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Day 1 visual verification tool: validates selfies and saves inner-lip mask overlays."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=SERVICE_ROOT / "tests" / "test_samples",
        help="Input directory containing test selfie photos (.jpg, .png, .webp)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SERVICE_ROOT / "tests" / "debug_masks",
        help="Output directory for visual mask debug overlays",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    images = sorted(
        [
            p
            for p in args.input.glob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
    )
    if not images:
        print(f"No images found in {args.input}. Add 20-30 test selfies and rerun.")
        return

    validator = get_face_validator()
    valid_count = 0

    for img_path in images:
        rgb = load_and_normalize_image(img_path.read_bytes())
        res = validator.validate(rgb)
        status = "VALID" if res.valid else f"REJECTED ({res.code})"
        print(
            f"[{status}] {img_path.name} | MAR={res.metrics.mouth_aspect_ratio} "
            f"Teeth={res.metrics.tooth_pixel_ratio} Yaw={res.metrics.yaw_deg}deg "
            f"L*={res.metrics.brightness_l} -> {res.message}"
        )

        if res.landmarks_px is not None:
            bundle = build_inner_mouth_masks(rgb, res.landmarks_px)
            overlay = render_mask_debug_overlay(rgb, bundle)
            out_file = args.output / f"{img_path.stem}_{res.code}.jpg"
            cv2.imwrite(str(out_file), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        if res.valid:
            valid_count += 1

    print(
        f"\nCompleted: {valid_count}/{len(images)} valid open-smile selfies. "
        f"Debug overlays saved to {args.output}"
    )


if __name__ == "__main__":
    main()
