from __future__ import annotations

import cv2
import numpy as np

from config import TreatmentPreset
from pipeline.mouth_mask import MouthMaskBundle


def _estimate_high_freq_sigma(rgb_patch: np.ndarray) -> float:
    """Estimates camera sensor noise standard deviation from a smooth facial patch."""
    if rgb_patch.size == 0 or min(rgb_patch.shape[:2]) < 8:
        return 0.0
    gray = cv2.cvtColor(rgb_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
    residual = gray - smooth
    # Use median absolute deviation (MAD) to ignore edges/hairs on cheek
    mad = float(np.median(np.abs(residual - np.median(residual))))
    return 1.4826 * mad


def harmonize_and_composite(
    original_rgb: np.ndarray,
    generated_512_rgb: np.ndarray,
    bundle: MouthMaskBundle,
    preset: TreatmentPreset,
    enable_color_harmonization: bool = True,
    enable_grain_matching: bool = True,
) -> np.ndarray:
    """
    Blends the generated mouth patch onto the full-resolution original selfie while:
      1. Clamping excessive luminance blowouts ('white sticker' prevention in CIE LAB).
      2. Preserving ambient indoor/outdoor warm/cool lighting temperature.
      3. Matching smartphone camera micro-grain from the user's cheek ROI.
      4. Guaranteeing bit-exact zero pixel alteration everywhere alpha_mask_crop == 0.
    """
    x0, y0, x1, y1 = bundle.crop_box
    orig_crop = original_rgb[y0:y1, x0:x1]
    crop_h, crop_w = orig_crop.shape[:2]

    interp = cv2.INTER_AREA if generated_512_rgb.shape[0] >= crop_h else cv2.INTER_LANCZOS4
    gen_crop = cv2.resize(generated_512_rgb, (crop_w, crop_h), interpolation=interp)

    alpha = bundle.alpha_mask_crop  # (crop_h, crop_w) float32 in [0.0, 1.0]
    inner_core = alpha > 0.40

    if enable_color_harmonization and np.count_nonzero(inner_core) > 25:
        orig_lab = cv2.cvtColor(orig_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
        gen_lab = cv2.cvtColor(gen_crop, cv2.COLOR_RGB2LAB).astype(np.float32)

        # Sample tooth enamel pixels in original and generated inner mouth
        orig_teeth = inner_core & (orig_lab[:, :, 0] > 78.0) & (orig_lab[:, :, 1] < 146.0)
        gen_teeth = inner_core & (gen_lab[:, :, 0] > 85.0) & (gen_lab[:, :, 1] < 146.0)

        if np.count_nonzero(orig_teeth) > 15 and np.count_nonzero(gen_teeth) > 15:
            orig_l_mean = float(np.mean(orig_lab[:, :, 0][orig_teeth]))
            gen_l_mean = float(np.mean(gen_lab[:, :, 0][gen_teeth]))

            # 1. Cap excessive L* jump so teeth never look artificially radioactive
            allowed_max_l = min(232.0, orig_l_mean + preset.max_delta_l)
            if gen_l_mean > allowed_max_l and gen_l_mean > 1.0:
                scale_l = allowed_max_l / gen_l_mean
                gen_lab[:, :, 0] = np.clip(gen_lab[:, :, 0] * scale_l, 0.0, 255.0)

            # 2. Ambient white-balance cast retention in CIE a*, b*
            # Transfer subtle warm/cool ambient cast from original mouth without restoring heavy yellow stain
            orig_a_cast = float(np.median(orig_lab[:, :, 1][orig_teeth])) - 128.0
            orig_b_cast = np.clip(float(np.median(orig_lab[:, :, 2][orig_teeth])) - 128.0, -10.0, 12.0)

            gen_a_cast = float(np.median(gen_lab[:, :, 1][gen_teeth])) - 128.0
            gen_b_cast = float(np.median(gen_lab[:, :, 2][gen_teeth])) - 128.0

            k = preset.ambient_color_retention
            shift_a = k * (orig_a_cast - gen_a_cast)
            shift_b = k * (orig_b_cast - gen_b_cast)

            gen_lab[:, :, 1] = np.clip(gen_lab[:, :, 1] + shift_a, 0.0, 255.0)
            gen_lab[:, :, 2] = np.clip(gen_lab[:, :, 2] + shift_b, 0.0, 255.0)

            gen_crop = cv2.cvtColor(gen_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    if enable_grain_matching:
        sigma_cheek = _estimate_high_freq_sigma(bundle.cheek_patch_rgb)
        sigma_gen = _estimate_high_freq_sigma(gen_crop)
        if sigma_cheek > sigma_gen + 0.35:
            add_sigma = min(4.5, 0.55 * float(np.sqrt(max(0.0, sigma_cheek**2 - sigma_gen**2))))
            rng = np.random.default_rng(seed=42)
            grain = rng.normal(0.0, add_sigma, size=(crop_h, crop_w, 1)).astype(np.float32)
            gen_crop = np.clip(gen_crop.astype(np.float32) + grain, 0.0, 255.0).astype(np.uint8)

    # Pixel-safe feathered alpha blend strictly inside crop_box where alpha > 0
    output_rgb = original_rgb.copy()
    alpha_3d = alpha[:, :, None]
    blended = np.round(
        alpha_3d * gen_crop.astype(np.float32) + (1.0 - alpha_3d) * orig_crop.astype(np.float32)
    ).astype(np.uint8)

    output_rgb[y0:y1, x0:x1] = np.where(alpha_3d > 0.0, blended, orig_crop)
    return output_rgb
