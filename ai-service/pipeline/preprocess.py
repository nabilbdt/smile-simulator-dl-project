from __future__ import annotations

import io
import cv2
import numpy as np
from PIL import Image, ImageOps

from config import settings


def load_and_normalize_image(image_bytes: bytes, max_dim: int | None = None) -> np.ndarray:
    """
    Loads raw uploaded image bytes, applies EXIF orientation transposition
    (essential for iOS/Android front-camera selfies), converts to clean 8-bit RGB,
    and caps maximum edge length while preserving exact aspect ratio.
    """
    limit = max_dim or settings.MAX_IMAGE_DIM
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        rgb = np.array(img, dtype=np.uint8)

    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest > limit:
        scale = limit / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return rgb
