from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from config import TREATMENT_PRESETS
from pipeline.composite import harmonize_and_composite
from pipeline.face_check import get_face_validator
from pipeline.generator import generate_treatment_mouth
from pipeline.mouth_mask import build_inner_mouth_masks, render_mask_debug_overlay
from pipeline.preprocess import load_and_normalize_image


def _label_tile(tile_rgb: np.ndarray, title: str) -> np.ndarray:
    out = tile_rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 36), (15, 23, 42), thickness=-1)
    cv2.putText(
        out,
        title,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (248, 250, 252),
        2,
        cv2.LINE_AA,
    )
    return out


def build_comparison_grid(
    samples_dir: Path,
    out_path: Path,
    max_rows: int = 5,
    tile_size: int = 320,
) -> Path:
    """
    Generates a publication-ready 5-column visual grid:
    [Original | Inner-Lip Mask | Whitening | Aligners | Veneers]
    """
    validator = get_face_validator()
    rows_rgb: list[np.ndarray] = []

    candidates = sorted(
        [p for p in samples_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    for img_path in candidates:
        if len(rows_rgb) >= max_rows:
            break
        orig = load_and_normalize_image(img_path.read_bytes())
        check = validator.validate(orig)
        if not check.valid or check.landmarks_px is None:
            continue

        bundle = build_inner_mouth_masks(orig, check.landmarks_px)
        mask_vis = render_mask_debug_overlay(orig, bundle)

        cols = [
            _label_tile(cv2.resize(orig, (tile_size, tile_size)), "Original"),
            _label_tile(cv2.resize(mask_vis, (tile_size, tile_size)), "Inner-Lip Mask"),
        ]

        for tr in ("whitening", "aligners", "veneers"):
            gen_512, _ = generate_treatment_mouth(
                bundle.crop_rgb_512, bundle.gen_mask_512, tr, seed=42
            )
            comp = harmonize_and_composite(orig, gen_512, bundle, TREATMENT_PRESETS[tr])
            cols.append(_label_tile(cv2.resize(comp, (tile_size, tile_size)), tr.capitalize()))

        rows_rgb.append(np.hstack(cols))

    if not rows_rgb:
        raise RuntimeError("No valid smiling selfies found to construct comparison grid.")

    grid_rgb = np.vstack(rows_rgb)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR))
    return out_path


if __name__ == "__main__":
    samples = SERVICE_ROOT / "tests" / "test_samples"
    dest = SERVICE_ROOT / "evaluation" / "outputs" / "visual_comparison_grid.jpg"
    saved = build_comparison_grid(samples, dest)
    print(f"Saved comparison grid to {saved}")
