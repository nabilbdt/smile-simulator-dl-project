from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ROOT_ENV = BASE_DIR.parent / ".env"
LOCAL_ENV = BASE_DIR / ".env"

if ROOT_ENV.exists():
    load_dotenv(ROOT_ENV)
if LOCAL_ENV.exists():
    load_dotenv(LOCAL_ENV, override=True)


@dataclass(frozen=True)
class TreatmentPreset:
    name: str
    label: str
    strength: float
    guidance_scale: float
    num_inference_steps: int
    max_delta_l: float
    ambient_color_retention: float
    prompt: str
    negative_prompt: str


SHARED_NEGATIVE_PROMPT = (
    "cartoon, CGI, 3d render, plastic teeth, solid white block, glowing neon teeth, "
    "dentures, fake gums, extra teeth, missing teeth, deformed lips, altered lip shape, "
    "blurry, lowres, oversaturated, harsh black outlines, metallic artifacts"
)

TREATMENT_PRESETS: dict[str, TreatmentPreset] = {
    "whitening": TreatmentPreset(
        name="whitening",
        label="Professional Whitening",
        strength=0.38,
        guidance_scale=5.5,
        num_inference_steps=28,
        max_delta_l=34.0,
        ambient_color_retention=0.22,
        prompt=(
            "natural healthy clean white human teeth, subtle B1 dental shade, "
            "realistic enamel translucency, keep exact natural tooth shapes, "
            "soft natural mouth lighting, photorealistic macro dental photography"
        ),
        negative_prompt=SHARED_NEGATIVE_PROMPT,
    ),
    "aligners": TreatmentPreset(
        name="aligners",
        label="Clear Aligners Alignment",
        strength=0.66,
        guidance_scale=6.5,
        num_inference_steps=32,
        max_delta_l=20.0,
        ambient_color_retention=0.35,
        prompt=(
            "naturally straight well-aligned healthy human teeth, harmonious dental arch, "
            "closed gaps, natural tooth proportions, realistic pink gumline and subtle "
            "interdental shadows, natural warm white enamel, photorealistic photography"
        ),
        negative_prompt=SHARED_NEGATIVE_PROMPT,
    ),
    "veneers": TreatmentPreset(
        name="veneers",
        label="Porcelain Veneers",
        strength=0.84,
        guidance_scale=7.0,
        num_inference_steps=35,
        max_delta_l=38.0,
        ambient_color_retention=0.18,
        prompt=(
            "symmetrical cosmetic porcelain veneers smile, even aligned upper dental arch, "
            "uniform natural incisal edges, subtle realistic enamel surface micro-texture "
            "and soft specular sheen, healthy natural gumline, photorealistic portrait"
        ),
        negative_prompt=SHARED_NEGATIVE_PROMPT,
    ),
}


class Settings:
    HOST: str = os.getenv("AI_SERVICE_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("AI_SERVICE_PORT", "8000"))
    PUBLIC_BASE_URL: str = os.getenv("AI_PUBLIC_BASE_URL", "http://127.0.0.1:8000")

    # Preprocessing & validation thresholds
    MAX_IMAGE_DIM: int = int(os.getenv("MAX_IMAGE_DIM", "2048"))
    MIN_FACE_WIDTH_RATIO: float = float(os.getenv("MIN_FACE_WIDTH_RATIO", "0.20"))
    MAX_YAW_DEG: float = float(os.getenv("MAX_YAW_DEG", "16.0"))
    MAX_PITCH_DEG: float = float(os.getenv("MAX_PITCH_DEG", "16.0"))
    MAX_ROLL_DEG: float = float(os.getenv("MAX_ROLL_DEG", "16.0"))
    MIN_BRIGHTNESS_L: float = float(os.getenv("MIN_BRIGHTNESS_L", "45.0"))
    MAX_BRIGHTNESS_L: float = float(os.getenv("MAX_BRIGHTNESS_L", "232.0"))
    MIN_BLUR_LAPLACIAN: float = float(os.getenv("MIN_BLUR_LAPLACIAN", "45.0"))
    MIN_MOUTH_ASPECT_RATIO: float = float(os.getenv("MIN_MOUTH_ASPECT_RATIO", "0.12"))
    MIN_INNER_MOUTH_HEIGHT_PX: int = int(os.getenv("MIN_INNER_MOUTH_HEIGHT_PX", "14"))
    MIN_TOOTH_PIXEL_RATIO: float = float(os.getenv("MIN_TOOTH_PIXEL_RATIO", "0.14"))

    # Masking & crop parameters
    CROP_TARGET_SIZE: int = int(os.getenv("CROP_TARGET_SIZE", "512"))
    CROP_MOUTH_SCALE: float = float(os.getenv("CROP_MOUTH_SCALE", "2.4"))

    # Inpainting backend configuration
    INPAINT_BACKEND: str = os.getenv("INPAINT_BACKEND", "auto").lower()
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL_ID: str = os.getenv("GEMINI_MODEL_ID", "gemini-2.5-flash-image")
    FAL_KEY: str = os.getenv("FAL_KEY", "")
    FAL_MODEL_ID: str = os.getenv("FAL_MODEL_ID", "fal-ai/flux-pro/v1/fill")
    REPLICATE_API_TOKEN: str = os.getenv("REPLICATE_API_TOKEN", "")
    REPLICATE_MODEL_ID: str = os.getenv(
        "REPLICATE_MODEL_ID",
        "stability-ai/stable-diffusion-inpainting:95b7223104132402a9ae91cc677285bc5eb997834bd2349fa486f53910fd68b3",
    )
    DIFFUSERS_MODEL_ID: str = os.getenv(
        "DIFFUSERS_MODEL_ID",
        "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    )

    # Storage configuration
    STORAGE_PROVIDER: str = os.getenv("STORAGE_PROVIDER", "local").lower()
    UPLOADS_DIR: Path = BASE_DIR / "uploads"
    MODELS_DIR: Path = BASE_DIR / "models"
    S3_ENDPOINT_URL: str = os.getenv("S3_ENDPOINT_URL", "")
    S3_ACCESS_KEY_ID: str = os.getenv("S3_ACCESS_KEY_ID", "")
    S3_SECRET_ACCESS_KEY: str = os.getenv("S3_SECRET_ACCESS_KEY", "")
    S3_BUCKET_NAME: str = os.getenv("S3_BUCKET_NAME", "smile-simulator-temp")
    S3_PUBLIC_BASE_URL: str = os.getenv("S3_PUBLIC_BASE_URL", "")
    SIMULATION_TTL_HOURS: int = int(os.getenv("SIMULATION_TTL_HOURS", "24"))


settings = Settings()
settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
