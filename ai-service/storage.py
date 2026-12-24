from __future__ import annotations

import io
import time
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from config import settings


class StorageManager:
    """Stores temporary before/after simulation images on local disk or S3/Cloudflare R2."""

    def __init__(self) -> None:
        self.provider = settings.STORAGE_PROVIDER
        self.uploads_dir = settings.UPLOADS_DIR
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._s3_client = None

        if self.provider == "s3" and settings.S3_ACCESS_KEY_ID:
            import boto3

            self._s3_client = boto3.client(
                "s3",
                endpoint_url=settings.S3_ENDPOINT_URL or None,
                aws_access_key_id=settings.S3_ACCESS_KEY_ID,
                aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY,
            )

    def cleanup_expired_local_files(self) -> int:
        """Removes local uploaded files older than SIMULATION_TTL_HOURS."""
        ttl_seconds = settings.SIMULATION_TTL_HOURS * 3600
        now = time.time()
        removed = 0
        for file_path in self.uploads_dir.glob("*"):
            if file_path.is_file() and (now - file_path.stat().st_mtime) > ttl_seconds:
                try:
                    file_path.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def save_rgb_image(
        self,
        image_rgb: np.ndarray,
        prefix: str = "img",
        simulation_id: Optional[str] = None,
        quality: int = 94,
    ) -> str:
        sim_id = simulation_id or uuid.uuid4().hex[:12]
        filename = f"{sim_id}_{prefix}.jpg"

        pil_img = Image.fromarray(image_rgb)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality, subsampling=0)
        payload = buf.getvalue()

        if self._s3_client is not None:
            key = f"simulations/{filename}"
            self._s3_client.put_object(
                Bucket=settings.S3_BUCKET_NAME,
                Key=key,
                Body=payload,
                ContentType="image/jpeg",
            )
            if settings.S3_PUBLIC_BASE_URL:
                return f"{settings.S3_PUBLIC_BASE_URL.rstrip('/')}/{key}"
            return self._s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": settings.S3_BUCKET_NAME, "Key": key},
                ExpiresIn=settings.SIMULATION_TTL_HOURS * 3600,
            )

        out_path: Path = self.uploads_dir / filename
        out_path.write_bytes(payload)
        return f"{settings.PUBLIC_BASE_URL.rstrip('/')}/uploads/{filename}"


storage_manager = StorageManager()
