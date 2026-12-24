from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

TreatmentType = Literal["whitening", "aligners", "veneers"]


class FaceMetrics(BaseModel):
    face_count: int = 0
    face_width_ratio: float = 0.0
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    brightness_l: float = 0.0
    sharpness_laplacian: float = 0.0
    mouth_aspect_ratio: float = 0.0
    inner_mouth_height_px: float = 0.0
    tooth_pixel_ratio: float = 0.0


class ValidationResponse(BaseModel):
    valid: bool
    code: str = Field(description="Machine-readable validation status code")
    message: str = Field(description="User-friendly feedback prompt")
    metrics: FaceMetrics
    latency_ms: float


class StageTimings(BaseModel):
    preprocess_ms: float
    validate_ms: float
    mask_ms: float
    inpaint_ms: float
    composite_ms: float
    total_ms: float


class SimulationResponse(BaseModel):
    simulation_id: str
    treatment: TreatmentType
    backend_used: str
    before_url: str
    after_url: str
    mask_debug_url: Optional[str] = None
    validation: ValidationResponse
    timings: StageTimings


class HealthResponse(BaseModel):
    status: str
    active_inpaint_backend: str
    storage_provider: str
    supported_treatments: list[str]
