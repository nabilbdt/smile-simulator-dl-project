from __future__ import annotations

import time
import uuid
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import TREATMENT_PRESETS, settings
from pipeline.composite import harmonize_and_composite
from pipeline.face_check import get_face_validator
from pipeline.generator import generate_treatment_mouth, get_inpainter
from pipeline.mouth_mask import build_inner_mouth_masks, render_mask_debug_overlay
from pipeline.preprocess import load_and_normalize_image
from schemas import (
    HealthResponse,
    SimulationResponse,
    StageTimings,
    TreatmentType,
    ValidationResponse,
)
from storage import storage_manager

app = FastAPI(
    title="AI Dental Smile Simulator — Deep Learning Service",
    version="1.0.0",
    description="Landmark-constrained inner-mouth inpainting & pixel-safe dental simulation API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/uploads", StaticFiles(directory=str(settings.UPLOADS_DIR)), name="uploads")


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    inpainter = get_inpainter()
    return HealthResponse(
        status="ok",
        active_inpaint_backend=inpainter.backend_name,
        storage_provider=settings.STORAGE_PROVIDER,
        supported_treatments=list(TREATMENT_PRESETS.keys()),
    )


@app.post("/api/v1/validate", response_model=ValidationResponse)
async def validate_selfie(image: UploadFile = File(...)) -> ValidationResponse:
    t0 = time.perf_counter()
    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    try:
        rgb = load_and_normalize_image(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {exc}") from exc

    validator = get_face_validator()
    result = validator.validate(rgb)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return ValidationResponse(
        valid=result.valid,
        code=result.code,
        message=result.message,
        metrics=result.metrics,
        latency_ms=elapsed_ms,
    )


@app.post("/api/v1/simulate", response_model=SimulationResponse)
async def simulate_smile(
    image: UploadFile = File(...),
    treatment: TreatmentType = Form("whitening"),
    seed: Optional[int] = Form(None),
    include_debug_mask: bool = Form(False),
) -> SimulationResponse:
    t_start = time.perf_counter()
    storage_manager.cleanup_expired_local_files()

    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    # Step 0: EXIF-aware preprocessing
    tp0 = time.perf_counter()
    try:
        original_rgb = load_and_normalize_image(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {exc}") from exc
    preprocess_ms = round((time.perf_counter() - tp0) * 1000.0, 2)

    # Step 1: MediaPipe Face Mesh validation
    tv0 = time.perf_counter()
    validator = get_face_validator()
    check = validator.validate(original_rgb)
    validate_ms = round((time.perf_counter() - tv0) * 1000.0, 2)

    if not check.valid or check.landmarks_px is None:
        raise HTTPException(
            status_code=422,
            detail={
                "valid": False,
                "code": check.code,
                "message": check.message,
                "metrics": check.metrics.model_dump(),
            },
        )

    # Step 2: Strict inner-lip dual masking & 512x512 ROI extraction
    tm0 = time.perf_counter()
    mask_bundle = build_inner_mouth_masks(original_rgb, check.landmarks_px)
    mask_ms = round((time.perf_counter() - tm0) * 1000.0, 2)

    # Step 3: Controlled treatment generation
    ti0 = time.perf_counter()
    generated_512, backend_used = generate_treatment_mouth(
        crop_rgb_512=mask_bundle.crop_rgb_512,
        gen_mask_512=mask_bundle.gen_mask_512,
        treatment=treatment,
        seed=seed,
    )
    inpaint_ms = round((time.perf_counter() - ti0) * 1000.0, 2)

    # Step 4: CIE LAB harmonization, grain matching & pixel-safe compositing
    tc0 = time.perf_counter()
    preset = TREATMENT_PRESETS[treatment]
    final_rgb = harmonize_and_composite(
        original_rgb=original_rgb,
        generated_512_rgb=generated_512,
        bundle=mask_bundle,
        preset=preset,
    )
    composite_ms = round((time.perf_counter() - tc0) * 1000.0, 2)

    # Save temporary outputs
    sim_id = uuid.uuid4().hex[:12]
    before_url = storage_manager.save_rgb_image(original_rgb, prefix="before", simulation_id=sim_id)
    after_url = storage_manager.save_rgb_image(
        final_rgb, prefix=f"after_{treatment}", simulation_id=sim_id
    )
    mask_debug_url = None
    if include_debug_mask:
        debug_vis = render_mask_debug_overlay(original_rgb, mask_bundle)
        mask_debug_url = storage_manager.save_rgb_image(
            debug_vis, prefix="mask_debug", simulation_id=sim_id
        )

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return SimulationResponse(
        simulation_id=sim_id,
        treatment=treatment,
        backend_used=backend_used,
        before_url=before_url,
        after_url=after_url,
        mask_debug_url=mask_debug_url,
        validation=ValidationResponse(
            valid=True,
            code=check.code,
            message=check.message,
            metrics=check.metrics,
            latency_ms=validate_ms,
        ),
        timings=StageTimings(
            preprocess_ms=preprocess_ms,
            validate_ms=validate_ms,
            mask_ms=mask_ms,
            inpaint_ms=inpaint_ms,
            composite_ms=composite_ms,
            total_ms=total_ms,
        ),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
