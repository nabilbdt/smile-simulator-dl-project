from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from config import settings
from pipeline.face_check import INNER_LIP_INDICES

# Cheek landmark regions used for camera noise / ambient skin lighting estimation
LEFT_CHEEK_INDICES = [117, 118, 101, 36, 205, 187, 123]
RIGHT_CHEEK_INDICES = [346, 347, 330, 266, 425, 411, 352]


@dataclass
class MouthMaskBundle:
    crop_box: tuple[int, int, int, int]  # (x0, y0, x1, y1) on original full-res image
    crop_rgb_512: np.ndarray             # (S, S, 3) uint8 square context patch for inpainting
    gen_mask_512: np.ndarray             # (S, S) uint8 binary/lightly-smoothed mask for generator (0 or 255)
    alpha_mask_crop: np.ndarray          # (crop_h, crop_w) float32 feathered inner-lip mask in [0.0, 1.0]
    inner_poly_full: np.ndarray          # (20, 2) int32 polygon vertices in full-image coords
    cheek_patch_rgb: np.ndarray          # Sampled cheek ROI for camera sensor noise matching


def build_inner_mouth_masks(
    image_rgb: np.ndarray,
    landmarks_px: np.ndarray,
    target_size: int | None = None,
) -> MouthMaskBundle:
    """
    Extracts the 20-vertex MediaPipe inner-lip ring and builds:
      1. A high-detail square mouth context crop (512x512) so inpainting preserves sharp enamel.
      2. A slightly dilated generation mask (M_gen) for clean shadow boundary synthesis.
      3. A strictly inner-lip feathered alpha compositing mask (M_alpha) so outer lip vermilion,
         skin, nose, and eyes remain 100% untouched.
    """
    out_size = target_size or settings.CROP_TARGET_SIZE
    h, w = image_rgb.shape[:2]

    inner_pts = landmarks_px[INNER_LIP_INDICES]  # (20, 2) float32
    inner_poly_full = np.round(inner_pts).astype(np.int32)

    min_x, min_y = inner_pts.min(axis=0)
    max_x, max_y = inner_pts.max(axis=0)
    mouth_w = max(16.0, float(max_x - min_x))
    cx = 0.5 * float(min_x + max_x)
    cy = 0.5 * float(min_y + max_y)

    # Compute square context crop centered on inner mouth
    side = int(round(mouth_w * settings.CROP_MOUTH_SCALE))
    side = max(128, min(side, min(w, h)))
    half = side // 2

    x0 = int(round(cx)) - half
    y0 = int(round(cy)) - half
    x0 = max(0, min(x0, w - side))
    y0 = max(0, min(y0, h - side))
    x1 = x0 + side
    y1 = y0 + side

    crop_rgb = image_rgb[y0:y1, x0:x1]
    crop_h, crop_w = crop_rgb.shape[:2]

    # Supersample polygon at 2x crop resolution for sub-pixel anti-aliased lip border
    ss_w, ss_h = crop_w * 2, crop_h * 2
    poly_local_2x = np.round((inner_pts - np.array([x0, y0], dtype=np.float32)) * 2.0).astype(
        np.int32
    )
    base_mask_2x = np.zeros((ss_h, ss_w), dtype=np.uint8)
    cv2.fillPoly(base_mask_2x, [poly_local_2x], 255, lineType=cv2.LINE_AA)
    base_mask_crop = cv2.resize(base_mask_2x, (crop_w, crop_h), interpolation=cv2.INTER_AREA)
    base_binary_crop = (base_mask_crop >= 128).astype(np.uint8) * 255

    # 1. Generation Mask (M_gen): light dilation (2-4 px proportional to mouth width)
    dilate_px = max(2, min(5, int(round(0.015 * mouth_w))))
    ksize = dilate_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    gen_mask_crop = cv2.dilate(base_binary_crop, kernel, iterations=1)

    # Resize crop and generation mask to target diffusion patch size (e.g. 512x512)
    interp_to_512 = cv2.INTER_CUBIC if crop_w < out_size else cv2.INTER_AREA
    crop_rgb_512 = cv2.resize(crop_rgb, (out_size, out_size), interpolation=interp_to_512)
    gen_mask_512 = cv2.resize(gen_mask_crop, (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    gen_mask_512 = ((gen_mask_512 >= 128).astype(np.uint8)) * 255

    # 2. Compositing Alpha Mask (M_alpha): strictly inside inner-lip contour with inward feathering
    # Erode 1px first so the 0.5 contour sits slightly inside the lip shadow line, never on lip skin
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    strict_inner = cv2.erode(base_binary_crop, erode_kernel, iterations=1)

    sigma = max(1.5, min(5.0, 0.014 * mouth_w))
    blur_k = int(round(sigma * 3)) * 2 + 1
    feathered = cv2.GaussianBlur(strict_inner.astype(np.float32) / 255.0, (blur_k, blur_k), sigma)

    # Hard-zero anything outside 2px dilation of the original inner-lip boundary
    guard_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    outer_guard = cv2.dilate(base_binary_crop, guard_kernel, iterations=1) > 0
    feathered[~outer_guard] = 0.0
    alpha_mask_crop = np.clip(feathered, 0.0, 1.0).astype(np.float32)

    # Extract cheek patch for sensor noise matching
    cheek_pts = landmarks_px[LEFT_CHEEK_INDICES]
    cx0 = max(0, int(cheek_pts[:, 0].min()))
    cy0 = max(0, int(cheek_pts[:, 1].min()))
    cx1 = min(w, int(cheek_pts[:, 0].max()))
    cy1 = min(h, int(cheek_pts[:, 1].max()))
    if (cx1 - cx0) >= 12 and (cy1 - cy0) >= 12:
        cheek_patch = image_rgb[cy0:cy1, cx0:cx1].copy()
    else:
        cheek_patch = crop_rgb[: max(16, crop_h // 4), : max(16, crop_w // 4)].copy()

    return MouthMaskBundle(
        crop_box=(x0, y0, x1, y1),
        crop_rgb_512=crop_rgb_512,
        gen_mask_512=gen_mask_512,
        alpha_mask_crop=alpha_mask_crop,
        inner_poly_full=inner_poly_full,
        cheek_patch_rgb=cheek_patch,
    )


def render_mask_debug_overlay(image_rgb: np.ndarray, bundle: MouthMaskBundle) -> np.ndarray:
    """
    Renders a diagnostic visualization showing:
      - Original selfie
      - Green inner-lip polygon contour
      - Cyan square ROI crop frame
      - Warm alpha-mask tint strictly inside the mouth
    """
    vis = image_rgb.copy()
    x0, y0, x1, y1 = bundle.crop_box

    # Tint inner mouth region according to alpha_mask_crop
    roi = vis[y0:y1, x0:x1].astype(np.float32)
    alpha = bundle.alpha_mask_crop[:, :, None]
    emerald = np.array([30.0, 230.0, 140.0], dtype=np.float32)
    vis[y0:y1, x0:x1] = np.clip(roi * (1.0 - 0.42 * alpha) + emerald * (0.42 * alpha), 0, 255).astype(
        np.uint8
    )

    # Draw inner-lip contour and crop bounding box
    cv2.polylines(vis, [bundle.inner_poly_full], isClosed=True, color=(0, 255, 110), thickness=2, lineType=cv2.LINE_AA)
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), color=(56, 189, 248), thickness=2)
    return vis
