from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import settings
from schemas import FaceMetrics

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Canonical 3D generic facial model points (in mm) for 6-point PnP head-pose estimation
MODEL_3D_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip (#1)
        (0.0, -330.0, -65.0),     # Chin (#152)
        (-225.0, 170.0, -135.0),  # Left eye outer corner (#33)
        (225.0, 170.0, -135.0),   # Right eye outer corner (#263)
        (-150.0, -150.0, -125.0), # Left mouth corner (#61)
        (150.0, -150.0, -125.0),  # Right mouth corner (#291)
    ],
    dtype=np.float64,
)

POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

INNER_LIP_INDICES = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
]


@dataclass
class FaceCheckResult:
    valid: bool
    code: str
    message: str
    metrics: FaceMetrics
    landmarks_px: Optional[np.ndarray] = None  # Shape (478, 2) float32 pixel coords


class FaceValidator:
    """
    Validates selfie suitability for dental simulation using MediaPipe 478-point Face Mesh.
    Supports both mp.solutions.face_mesh and mp.tasks.vision.FaceLandmarker seamlessly.
    """

    def __init__(self) -> None:
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        self._mesh = None
        self._landmarker = None

        if self._use_solutions:
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=2,
                refine_landmarks=True,
                min_detection_confidence=0.55,
            )
        else:
            model_path = self._ensure_task_model()
            base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=2,
                min_face_detection_confidence=0.55,
                min_face_presence_confidence=0.55,
            )
            self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    @staticmethod
    def _ensure_task_model() -> Path:
        target = settings.MODELS_DIR / "face_landmarker.task"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(FACE_LANDMARKER_URL, str(target))
        return target

    def detect_all_faces(self, image_rgb: np.ndarray) -> list[np.ndarray]:
        """Returns list of (N_landmarks, 2) pixel coordinate arrays for detected faces."""
        h, w = image_rgb.shape[:2]
        faces_px: list[np.ndarray] = []

        if self._use_solutions and self._mesh is not None:
            res = self._mesh.process(image_rgb)
            if res.multi_face_landmarks:
                for face_lms in res.multi_face_landmarks:
                    pts = np.array(
                        [[lm.x * w, lm.y * h] for lm in face_lms.landmark],
                        dtype=np.float32,
                    )
                    faces_px.append(pts)
        elif self._landmarker is not None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            res = self._landmarker.detect(mp_img)
            if res.face_landmarks:
                for face_lms in res.face_landmarks:
                    pts = np.array(
                        [[lm.x * w, lm.y * h] for lm in face_lms],
                        dtype=np.float32,
                    )
                    faces_px.append(pts)

        return faces_px

    @staticmethod
    def _estimate_head_pose(pts_px: np.ndarray, img_w: int, img_h: int) -> tuple[float, float, float]:
        """Estimates (yaw, pitch, roll) in degrees via 6-point PnP + RQ decomposition."""
        image_points = np.array([pts_px[idx] for idx in POSE_LANDMARK_IDS], dtype=np.float64)

        focal_length = float(img_w)
        center = (img_w / 2.0, img_h / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, center[0]],
                [0.0, focal_length, center[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Direct geometric roll from outer eye corners (#33 -> #263) for high stability
        left_eye = pts_px[33]
        right_eye = pts_px[263]
        roll_deg = math.degrees(
            math.atan2(float(right_eye[1] - left_eye[1]), float(right_eye[0] - left_eye[0]))
        )

        # Robust normalized facial symmetry yaw & vertical ratio pitch combined with solvePnP
        eye_mid = 0.5 * (left_eye + right_eye)
        mouth_mid = 0.5 * (pts_px[61] + pts_px[291])
        nose = pts_px[1]
        inter_ocular = max(1.0, float(np.linalg.norm(right_eye - left_eye)))

        # Horizontal nose offset from eye-mouth midline -> yaw approximation
        mid_x = 0.5 * (eye_mid[0] + mouth_mid[0])
        yaw_deg = float(np.clip(((nose[0] - mid_x) / inter_ocular) * 65.0, -75.0, 75.0))

        # Vertical nose position between eye line and mouth line -> pitch approximation
        eye_to_mouth = max(1.0, float(mouth_mid[1] - eye_mid[1]))
        nose_ratio = (float(nose[1] - eye_mid[1]) / eye_to_mouth) - 0.56
        pitch_deg = float(np.clip(nose_ratio * 95.0, -75.0, 75.0))

        success, rvec, _ = cv2.solvePnP(
            MODEL_3D_POINTS,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if success:
            rmat, _ = cv2.Rodrigues(rvec)
            angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
            # Blend geometric symmetry estimate for reliable frontal selfie gating
            pnp_yaw = float(angles[1])
            if abs(pnp_yaw) < 80.0:
                yaw_deg = 0.6 * yaw_deg + 0.4 * pnp_yaw

        return round(yaw_deg, 2), round(pitch_deg, 2), round(roll_deg, 2)

    def validate(self, image_rgb: np.ndarray) -> FaceCheckResult:
        h, w = image_rgb.shape[:2]
        faces = self.detect_all_faces(image_rgb)

        if len(faces) == 0:
            return FaceCheckResult(
                valid=False,
                code="NO_FACE_DETECTED",
                message="No face detected. Hold the camera at eye level and face the light.",
                metrics=FaceMetrics(face_count=0),
            )

        if len(faces) > 1:
            return FaceCheckResult(
                valid=False,
                code="MULTIPLE_FACES",
                message="Multiple faces detected. Please take a solo selfie.",
                metrics=FaceMetrics(face_count=len(faces)),
            )

        pts = faces[0]
        min_xy = pts.min(axis=0)
        max_xy = pts.max(axis=0)
        face_w = float(max_xy[0] - min_xy[0])
        face_width_ratio = round(face_w / max(1.0, float(w)), 3)

        yaw_deg, pitch_deg, roll_deg = self._estimate_head_pose(pts, w, h)

        # Face ROI lighting & blur calculation
        x0 = max(0, int(min_xy[0]))
        y0 = max(0, int(min_xy[1]))
        x1 = min(w, int(max_xy[0]))
        y1 = min(h, int(max_xy[1]))
        face_roi = image_rgb[y0:y1, x0:x1]

        lab_roi = cv2.cvtColor(face_roi, cv2.COLOR_RGB2LAB)
        brightness_l = round(float(np.mean(lab_roi[:, :, 0])), 2)

        gray_roi = cv2.cvtColor(face_roi, cv2.COLOR_RGB2GRAY)
        # Normalize ROI to 256px width before Laplacian so sharpness is resolution-invariant
        norm_h = max(32, int(round(gray_roi.shape[0] * (256.0 / max(1, gray_roi.shape[1])))))
        gray_norm = cv2.resize(gray_roi, (256, norm_h), interpolation=cv2.INTER_AREA)
        sharpness = round(float(cv2.Laplacian(gray_norm, cv2.CV_64F).var()), 2)

        # Mouth Aspect Ratio (MAR) across central + lateral incisor pairs
        mouth_left = pts[78]
        mouth_right = pts[308]
        mouth_width = max(1.0, float(np.linalg.norm(mouth_right - mouth_left)))

        gap_center = float(np.linalg.norm(pts[14] - pts[13]))
        gap_left = float(np.linalg.norm(pts[87] - pts[82]))
        gap_right = float(np.linalg.norm(pts[317] - pts[312]))
        mean_gap = (gap_center + gap_left + gap_right) / 3.0
        mar = round(mean_gap / mouth_width, 3)

        # Visible teeth ratio inside inner-lip polygon
        inner_poly = np.round(pts[INNER_LIP_INDICES]).astype(np.int32)
        mouth_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mouth_mask, [inner_poly], 255)
        mouth_pixels = int(np.count_nonzero(mouth_mask))

        tooth_pixel_ratio = 0.0
        if mouth_pixels > 20:
            full_lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
            l_vals = full_lab[:, :, 0][mouth_mask > 0]
            a_vals = full_lab[:, :, 1][mouth_mask > 0]
            # Bright enough relative to face illumination and not deep red gums/tongue (a* < 146 in OpenCV 0..255 LAB)
            adaptive_l_thresh = max(78.0, brightness_l * 0.62)
            tooth_mask = (l_vals >= adaptive_l_thresh) & (a_vals <= 146)
            tooth_pixel_ratio = round(float(np.mean(tooth_mask)), 3)

        metrics = FaceMetrics(
            face_count=1,
            face_width_ratio=face_width_ratio,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            brightness_l=brightness_l,
            sharpness_laplacian=sharpness,
            mouth_aspect_ratio=mar,
            inner_mouth_height_px=round(gap_center, 1),
            tooth_pixel_ratio=tooth_pixel_ratio,
        )

        # Sequential quality gates with actionable coaching prompts
        if face_width_ratio < settings.MIN_FACE_WIDTH_RATIO:
            return FaceCheckResult(
                valid=False,
                code="FACE_TOO_FAR",
                message="Move slightly closer so your smile fills the frame.",
                metrics=metrics,
                landmarks_px=pts,
            )

        if (
            abs(yaw_deg) > settings.MAX_YAW_DEG
            or abs(pitch_deg) > settings.MAX_PITCH_DEG
            or abs(roll_deg) > settings.MAX_ROLL_DEG
        ):
            return FaceCheckResult(
                valid=False,
                code="BAD_HEAD_POSE",
                message="Look straight at the camera without tilting or turning your head.",
                metrics=metrics,
                landmarks_px=pts,
            )

        if brightness_l < settings.MIN_BRIGHTNESS_L:
            return FaceCheckResult(
                valid=False,
                code="TOO_DARK",
                message="Lighting is too dim. Face a window or bright light source.",
                metrics=metrics,
                landmarks_px=pts,
            )

        if brightness_l > settings.MAX_BRIGHTNESS_L:
            return FaceCheckResult(
                valid=False,
                code="OVEREXPOSED",
                message="Photo is overexposed. Step slightly out of harsh direct glare.",
                metrics=metrics,
                landmarks_px=pts,
            )

        if sharpness < settings.MIN_BLUR_LAPLACIAN:
            return FaceCheckResult(
                valid=False,
                code="TOO_BLURRY",
                message="Image looks blurry. Hold your phone steady and tap to focus.",
                metrics=metrics,
                landmarks_px=pts,
            )

        if (
            mar < settings.MIN_MOUTH_ASPECT_RATIO
            or gap_center < settings.MIN_INNER_MOUTH_HEIGHT_PX
        ):
            return FaceCheckResult(
                valid=False,
                code="MOUTH_CLOSED",
                message="Smile wider with an open smile so your teeth are clearly visible.",
                metrics=metrics,
                landmarks_px=pts,
            )

        if tooth_pixel_ratio < settings.MIN_TOOTH_PIXEL_RATIO:
            return FaceCheckResult(
                valid=False,
                code="TEETH_NOT_VISIBLE",
                message="We couldn't clearly see your teeth. Smile wider and face the light!",
                metrics=metrics,
                landmarks_px=pts,
            )

        return FaceCheckResult(
            valid=True,
            code="OK",
            message="Great smile! Ready for treatment simulation.",
            metrics=metrics,
            landmarks_px=pts,
        )


_validator_instance: Optional[FaceValidator] = None


def get_face_validator() -> FaceValidator:
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = FaceValidator()
    return _validator_instance
