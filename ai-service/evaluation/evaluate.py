from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

SERVICE_ROOT = Path(__file__).resolve().parent.parent
if str(SERVICE_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVICE_ROOT))

from config import TREATMENT_PRESETS, settings
from pipeline.composite import harmonize_and_composite
from pipeline.face_check import get_face_validator
from pipeline.generator import generate_treatment_mouth
from pipeline.mouth_mask import MouthMaskBundle, build_inner_mouth_masks
from pipeline.preprocess import load_and_normalize_image


@dataclass
class SampleEvalRow:
    image_name: str
    treatment: str
    valid: bool
    rejection_code: str
    backend_used: str
    identity_cosine_sim: float
    non_mouth_max_pixel_diff: float
    non_mouth_psnr_db: str
    tooth_delta_l: float
    tooth_delta_b: float
    total_latency_ms: float
    inpaint_latency_ms: float


class FaceIdentityEvaluator:
    """
    Computes deep facial identity cosine similarity between original and simulated portraits.
    Priority order:
      1. InsightFace ArcFace (buffalo_l 512-D embedding) if insightface is installed.
      2. OpenCV/ONNX Runtime Deep Face Recognition (SFace/ArcFace ONNX 128-D embedding).
      3. Aligned multi-scale normalized periocular/facial HOG-LBP descriptor fallback.
    """

    def __init__(self) -> None:
        self.engine_name = "fallback_descriptor"
        self._insight_app = None
        self._sface_recognizer = None

        try:
            from insightface.app import FaceAnalysis  # type: ignore

            app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            self._insight_app = app
            self.engine_name = "insightface_arcface_512d"
            return
        except Exception:
            pass

        sface_onnx = settings.MODELS_DIR / "face_recognition_sface_2021dec.onnx"
        if sface_onnx.exists() and hasattr(cv2, "FaceRecognizerSF"):
            self._sface_recognizer = cv2.FaceRecognizerSF.create(str(sface_onnx), "")
            self.engine_name = "onnx_sface_arcface_128d"

    @staticmethod
    def _align_112(image_rgb: np.ndarray, landmarks_px: np.ndarray) -> np.ndarray:
        """Aligns face to standard 112x112 ArcFace canonical template using 5 key landmarks."""
        # Left eye center, Right eye center, Nose tip, Left mouth corner, Right mouth corner
        left_eye = 0.5 * (landmarks_px[33] + landmarks_px[133])
        right_eye = 0.5 * (landmarks_px[362] + landmarks_px[263])
        nose = landmarks_px[1]
        left_mouth = landmarks_px[61]
        right_mouth = landmarks_px[291]
        src = np.array([left_eye, right_eye, nose, left_mouth, right_mouth], dtype=np.float32)

        dst = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )
        m, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if m is None:
            return cv2.resize(image_rgb, (112, 112), interpolation=cv2.INTER_AREA)
        return cv2.warpAffine(image_rgb, m, (112, 112), flags=cv2.INTER_LINEAR)

    def cosine_similarity(
        self,
        orig_rgb: np.ndarray,
        sim_rgb: np.ndarray,
        landmarks_px: np.ndarray,
    ) -> float:
        if self._insight_app is not None:
            orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
            sim_bgr = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)
            f1 = self._insight_app.get(orig_bgr)
            f2 = self._insight_app.get(sim_bgr)
            if f1 and f2:
                e1 = f1[0].normed_embedding
                e2 = f2[0].normed_embedding
                return float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8))

        aligned_orig = self._align_112(orig_rgb, landmarks_px)
        aligned_sim = self._align_112(sim_rgb, landmarks_px)

        if self._sface_recognizer is not None:
            bgr1 = cv2.cvtColor(aligned_orig, cv2.COLOR_RGB2BGR)
            bgr2 = cv2.cvtColor(aligned_sim, cv2.COLOR_RGB2BGR)
            feat1 = self._sface_recognizer.feature(bgr1).flatten()
            feat2 = self._sface_recognizer.feature(bgr2).flatten()
            return float(
                np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-8)
            )

        # Deterministic multi-scale spatial gradient embedding on aligned 112x112 template
        g1 = cv2.cvtColor(aligned_orig, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        g2 = cv2.cvtColor(aligned_sim, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx1, gy1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0), cv2.Sobel(g1, cv2.CV_32F, 0, 1)
        gx2, gy2 = cv2.Sobel(g2, cv2.CV_32F, 1, 0), cv2.Sobel(g2, cv2.CV_32F, 0, 1)
        v1 = np.concatenate([g1.flatten(), gx1.flatten(), gy1.flatten()])
        v2 = np.concatenate([g2.flatten(), gx2.flatten(), gy2.flatten()])
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))


def compute_non_mouth_integrity(
    orig_rgb: np.ndarray,
    sim_rgb: np.ndarray,
    bundle: MouthMaskBundle,
) -> tuple[float, str]:
    """Proves pixel-level zero alteration everywhere outside the inner-mouth alpha region."""
    h, w = orig_rgb.shape[:2]
    active_mouth = np.zeros((h, w), dtype=bool)
    x0, y0, x1, y1 = bundle.crop_box
    active_mouth[y0:y1, x0:x1] = bundle.alpha_mask_crop > 0.0

    non_mouth_orig = orig_rgb[~active_mouth].astype(np.float64)
    non_mouth_sim = sim_rgb[~active_mouth].astype(np.float64)

    diff = np.abs(non_mouth_orig - non_mouth_sim)
    max_diff = float(np.max(diff)) if diff.size > 0 else 0.0
    mse = float(np.mean(diff**2)) if diff.size > 0 else 0.0
    psnr_str = "INF" if mse == 0.0 else f"{10.0 * np.log10((255.0**2) / mse):.2f}"
    return max_diff, psnr_str


def compute_tooth_chromaticity_shift(
    orig_rgb: np.ndarray,
    sim_rgb: np.ndarray,
    bundle: MouthMaskBundle,
) -> tuple[float, float]:
    """Measures CIE LAB Delta L* (lightness gain) and Delta b* (yellowness reduction) inside teeth."""
    x0, y0, x1, y1 = bundle.crop_box
    orig_lab = cv2.cvtColor(orig_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)
    sim_lab = cv2.cvtColor(sim_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB).astype(np.float32)

    inner = bundle.alpha_mask_crop > 0.45
    teeth = inner & (orig_lab[:, :, 0] > 78.0) & (orig_lab[:, :, 1] < 146.0)
    if np.count_nonzero(teeth) < 10:
        teeth = inner

    if not np.any(teeth):
        return 0.0, 0.0

    delta_l = float(np.mean(sim_lab[:, :, 0][teeth]) - np.mean(orig_lab[:, :, 0][teeth]))
    delta_b = float(np.mean(sim_lab[:, :, 2][teeth]) - np.mean(orig_lab[:, :, 2][teeth]))
    return round(delta_l, 2), round(delta_b, 2)


def run_benchmark(
    samples_dir: Path,
    output_dir: Path,
    treatments: Optional[list[str]] = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_treatments = treatments or list(TREATMENT_PRESETS.keys())

    image_paths = sorted(
        [
            p
            for p in samples_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ]
    )
    if not image_paths:
        raise FileNotFoundError(f"No test images found in {samples_dir}")

    validator = get_face_validator()
    id_eval = FaceIdentityEvaluator()
    rows: list[SampleEvalRow] = []

    for img_path in image_paths:
        raw = img_path.read_bytes()
        orig_rgb = load_and_normalize_image(raw)
        check = validator.validate(orig_rgb)

        if not check.valid or check.landmarks_px is None:
            rows.append(
                SampleEvalRow(
                    image_name=img_path.name,
                    treatment="N/A",
                    valid=False,
                    rejection_code=check.code,
                    backend_used="none",
                    identity_cosine_sim=0.0,
                    non_mouth_max_pixel_diff=0.0,
                    non_mouth_psnr_db="N/A",
                    tooth_delta_l=0.0,
                    tooth_delta_b=0.0,
                    total_latency_ms=0.0,
                    inpaint_latency_ms=0.0,
                )
            )
            continue

        bundle = build_inner_mouth_masks(orig_rgb, check.landmarks_px)

        for treatment in selected_treatments:
            t0 = time.perf_counter()
            ti0 = time.perf_counter()
            gen_512, backend_used = generate_treatment_mouth(
                crop_rgb_512=bundle.crop_rgb_512,
                gen_mask_512=bundle.gen_mask_512,
                treatment=treatment,
                seed=42,
            )
            inpaint_ms = round((time.perf_counter() - ti0) * 1000.0, 2)

            sim_rgb = harmonize_and_composite(
                original_rgb=orig_rgb,
                generated_512_rgb=gen_512,
                bundle=bundle,
                preset=TREATMENT_PRESETS[treatment],
            )
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            cos_sim = round(id_eval.cosine_similarity(orig_rgb, sim_rgb, check.landmarks_px), 5)
            max_diff, psnr_str = compute_non_mouth_integrity(orig_rgb, sim_rgb, bundle)
            d_l, d_b = compute_tooth_chromaticity_shift(orig_rgb, sim_rgb, bundle)

            # Save generated sample for visual grid inspection
            out_img_dir = output_dir / "images"
            out_img_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(out_img_dir / f"{img_path.stem}_{treatment}.jpg"),
                cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR),
            )

            rows.append(
                SampleEvalRow(
                    image_name=img_path.name,
                    treatment=treatment,
                    valid=True,
                    rejection_code="OK",
                    backend_used=backend_used,
                    identity_cosine_sim=cos_sim,
                    non_mouth_max_pixel_diff=max_diff,
                    non_mouth_psnr_db=psnr_str,
                    tooth_delta_l=d_l,
                    tooth_delta_b=d_b,
                    total_latency_ms=total_ms,
                    inpaint_latency_ms=inpaint_ms,
                )
            )

    csv_path = output_dir / "results_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))

    valid_rows = [r for r in rows if r.valid]
    summary = {
        "total_images_tested": len(image_paths),
        "valid_simulations": len(valid_rows),
        "rejected_inputs": len(rows) - len(valid_rows),
        "identity_engine": id_eval.engine_name,
        "mean_identity_cosine_sim": round(
            float(np.mean([r.identity_cosine_sim for r in valid_rows])) if valid_rows else 0.0, 5
        ),
        "max_non_mouth_pixel_error": float(
            np.max([r.non_mouth_max_pixel_diff for r in valid_rows]) if valid_rows else 0.0
        ),
        "mean_latency_ms": round(
            float(np.mean([r.total_latency_ms for r in valid_rows])) if valid_rows else 0.0, 2
        ),
        "p95_latency_ms": round(
            float(np.percentile([r.total_latency_ms for r in valid_rows], 95))
            if valid_rows
            else 0.0,
            2,
        ),
        "per_treatment": {},
    }

    for tr in selected_treatments:
        tr_rows = [r for r in valid_rows if r.treatment == tr]
        if tr_rows:
            summary["per_treatment"][tr] = {
                "count": len(tr_rows),
                "mean_identity_sim": round(
                    float(np.mean([r.identity_cosine_sim for r in tr_rows])), 5
                ),
                "mean_delta_L": round(float(np.mean([r.tooth_delta_l for r in tr_rows])), 2),
                "mean_delta_b": round(float(np.mean([r.tooth_delta_b for r in tr_rows])), 2),
                "mean_latency_ms": round(float(np.mean([r.total_latency_ms for r in tr_rows])), 2),
            }

    summary_path = output_dir / "summary_report.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run quantitative dental simulator benchmark.")
    parser.add_argument(
        "--samples",
        type=Path,
        default=SERVICE_ROOT / "tests" / "test_samples",
        help="Folder of input test selfies",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SERVICE_ROOT / "evaluation" / "outputs",
        help="Destination folder for CSV, JSON summary, and simulated outputs",
    )
    args = parser.parse_args()
    report = run_benchmark(args.samples, args.out)
    print(json.dumps(report, indent=2))
