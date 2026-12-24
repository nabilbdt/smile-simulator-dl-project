from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from config import TREATMENT_PRESETS
from evaluation.evaluate import compute_non_mouth_integrity
from pipeline.composite import harmonize_and_composite
from pipeline.face_check import INNER_LIP_INDICES
from pipeline.generator import PhotometricDentalBackend, _align_patch_to_unmasked_border
from pipeline.mouth_mask import build_inner_mouth_masks
from pipeline.preprocess import load_and_normalize_image


def _make_synthetic_landmarks(w: int = 640, h: int = 640) -> tuple[np.ndarray, np.ndarray]:
    """Creates a synthetic portrait canvas + 478 landmark layout for deterministic unit tests."""
    canvas = np.full((h, w, 3), (218, 178, 152), dtype=np.uint8)

    # Add realistic cheek sensor texture
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 3.0, size=canvas.shape).astype(np.float32)
    canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    pts = np.zeros((478, 2), dtype=np.float32)
    pts[:, 0] = w * 0.5
    pts[:, 1] = h * 0.5

    # Canonical key facial landmarks
    pts[1] = [320, 310]    # Nose tip
    pts[152] = [320, 520]  # Chin
    pts[33] = [220, 230]   # Left eye outer
    pts[133] = [265, 232]  # Left eye inner
    pts[362] = [375, 232]  # Right eye inner
    pts[263] = [420, 230]  # Right eye outer
    pts[61] = [245, 400]   # Left mouth outer
    pts[291] = [395, 400]  # Right mouth outer

    # Smooth elliptical inner-lip contour centered at (320, 402)
    cx, cy = 320.0, 402.0
    rx, ry = 66.0, 24.0
    angles = np.linspace(np.pi, -np.pi, len(INNER_LIP_INDICES), endpoint=False)
    for idx, theta in zip(INNER_LIP_INDICES, angles):
        pts[idx] = [cx + rx * np.cos(theta), cy - ry * np.sin(theta)]

    # Cheek landmarks
    for idx in [117, 118, 101, 36, 205, 187, 123]:
        pts[idx] = [210 + (idx % 35), 320 + (idx % 28)]

    # Paint slightly yellowish teeth inside inner mouth on the synthetic canvas
    inner_poly = np.round(pts[INNER_LIP_INDICES]).astype(np.int32)
    cv2.fillPoly(canvas, [inner_poly], color=(226, 214, 172))
    return canvas, pts


def test_exif_preprocess_orientation_and_cap() -> None:
    raw_arr = np.zeros((2600, 1300, 3), dtype=np.uint8)
    raw_arr[:, :, 0] = 180
    buf = io.BytesIO()
    Image.fromarray(raw_arr).save(buf, format="JPEG")

    norm = load_and_normalize_image(buf.getvalue(), max_dim=1024)
    assert norm.shape == (1024, 512, 3)
    assert norm.dtype == np.uint8


def test_inner_mouth_mask_bounds_and_feathering() -> None:
    canvas, pts = _make_synthetic_landmarks()
    bundle = build_inner_mouth_masks(canvas, pts, target_size=512)

    assert bundle.crop_rgb_512.shape == (512, 512, 3)
    assert bundle.gen_mask_512.shape == (512, 512)
    assert set(np.unique(bundle.gen_mask_512)).issubset({0, 255})

    # Alpha mask borders at crop edges must be strictly 0.0 (no bleeding outside mouth)
    alpha = bundle.alpha_mask_crop
    assert float(alpha[0, :].max()) == 0.0
    assert float(alpha[-1, :].max()) == 0.0
    assert float(alpha[:, 0].max()) == 0.0
    assert float(alpha[:, -1].max()) == 0.0
    assert float(alpha.max()) > 0.95


def test_pixel_safe_compositing_leaves_non_mouth_100_percent_untouched() -> None:
    canvas, pts = _make_synthetic_landmarks()
    bundle = build_inner_mouth_masks(canvas, pts, target_size=512)
    backend = PhotometricDentalBackend()

    for treatment_name, preset in TREATMENT_PRESETS.items():
        gen_512 = backend.inpaint(bundle.crop_rgb_512, bundle.gen_mask_512, preset, seed=42)
        composited = harmonize_and_composite(canvas, gen_512, bundle, preset)

        assert composited.shape == canvas.shape
        max_non_mouth_diff, psnr_str = compute_non_mouth_integrity(canvas, composited, bundle)
        assert max_non_mouth_diff == 0.0, f"Non-mouth pixels changed during {treatment_name}!"
        assert psnr_str == "INF"

        # Verify inner teeth actually became brighter/cleaner in CIE LAB
        x0, y0, x1, y1 = bundle.crop_box
        orig_lab = cv2.cvtColor(canvas[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
        comp_lab = cv2.cvtColor(composited[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
        core = bundle.alpha_mask_crop > 0.6
        assert float(comp_lab[:, :, 0][core].mean()) > float(orig_lab[:, :, 0][core].mean())


def test_no_face_rejected_cleanly() -> None:
    from pipeline.face_check import get_face_validator

    blank = np.full((512, 512, 3), 128, dtype=np.uint8)
    validator = get_face_validator()
    res = validator.validate(blank)
    assert res.valid is False
    assert res.code == "NO_FACE_DETECTED"


def test_fastapi_health_and_validate_endpoints() -> None:
    from fastapi.testclient import TestClient
    from main import app

    client = TestClient(app)
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert set(body["supported_treatments"]) == {"whitening", "aligners", "veneers"}

    blank = np.full((480, 480, 3), 140, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(blank).save(buf, format="JPEG")
    buf.seek(0)

    val_resp = client.post(
        "/api/v1/validate",
        files={"image": ("blank.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert val_resp.status_code == 200
    assert val_resp.json()["valid"] is False
    assert val_resp.json()["code"] == "NO_FACE_DETECTED"


def test_gemini_subpixel_patch_registration() -> None:
    canvas, pts = _make_synthetic_landmarks()
    bundle = build_inner_mouth_masks(canvas, pts, target_size=512)
    ref = bundle.crop_rgb_512

    # Shift candidate patch by (+4, -3) px to simulate slight multimodal crop drift
    shift_m = np.float32([[1.0, 0.0, 4.0], [0.0, 1.0, -3.0]])
    shifted = cv2.warpAffine(ref, shift_m, (512, 512), borderMode=cv2.BORDER_REPLICATE)

    aligned = _align_patch_to_unmasked_border(ref, shifted, bundle.gen_mask_512)
    outer = bundle.gen_mask_512 == 0
    err_before = float(np.mean(np.abs(ref[outer].astype(np.float32) - shifted[outer].astype(np.float32))))
    err_after = float(np.mean(np.abs(ref[outer].astype(np.float32) - aligned[outer].astype(np.float32))))
    assert err_after <= err_before


