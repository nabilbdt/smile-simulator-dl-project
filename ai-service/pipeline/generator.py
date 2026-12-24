from __future__ import annotations

import base64
import io
import os
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import httpx
import numpy as np
from PIL import Image

from config import TREATMENT_PRESETS, TreatmentPreset, settings


def _rgb_to_png_bytes(arr_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _mask_to_png_bytes(mask_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(mask_u8, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _bytes_to_data_uri(data: bytes, mime: str = "image/png") -> str:
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


class BaseInpainter(ABC):
    backend_name: str = "base"

    @abstractmethod
    def inpaint(
        self,
        crop_rgb_512: np.ndarray,
        gen_mask_512: np.ndarray,
        preset: TreatmentPreset,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Generates a 512x512 RGB mouth patch conditioned on gen_mask_512 and preset."""


def _align_patch_to_unmasked_border(
    reference_rgb: np.ndarray,
    candidate_rgb: np.ndarray,
    gen_mask_512: np.ndarray,
    max_shift_px: float = 18.0,
) -> np.ndarray:
    """
    Uses sub-pixel phase correlation on the outer unmasked lip/skin ring to correct
    any tiny 1-5px framing shift from multimodal image editors (e.g. Gemini) before
    strict inner-lip alpha compositing.
    """
    h, w = reference_rgb.shape[:2]
    if candidate_rgb.shape[:2] != (h, w):
        candidate_rgb = cv2.resize(candidate_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)

    ref_gray = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    cand_gray = cv2.cvtColor(candidate_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Zero out the edited inner mouth so registration locks strictly onto the outer lips & skin
    outer_weight = (gen_mask_512 == 0).astype(np.float32)
    outer_weight = cv2.GaussianBlur(outer_weight, (15, 15), 4.0)
    window = cv2.createHanningWindow((w, h), cv2.CV_32F) * outer_weight

    (dx, dy), response = cv2.phaseCorrelate(cand_gray * window, ref_gray * window)
    if response > 0.08 and (abs(dx) <= max_shift_px and abs(dy) <= max_shift_px):
        if abs(dx) > 0.25 or abs(dy) > 0.25:
            m = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
            return cv2.warpAffine(
                candidate_rgb,
                m,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
    return candidate_rgb


class GeminiInpaintBackend(BaseInpainter):
    """
    Free-tier friendly Google AI Studio Gemini Image Editing backend (gemini-2.5-flash-image).
    Edits only the 512x512 mouth crop, registers sub-pixel alignment on the surrounding lip ring,
    and hands off to composite.py so 100% of non-mouth facial pixels stay untouched.
    """

    backend_name = "gemini"

    GEMINI_TREATMENT_INSTRUCTIONS: dict[str, str] = {
        "whitening": (
            "Edit ONLY the visible teeth inside the open mouth of this close-up photo: "
            "whiten the teeth naturally to a realistic healthy B1 dental shade with natural enamel "
            "translucency. Keep the exact same tooth shapes, exact same tooth positions, exact same "
            "lips, skin, lighting, crop framing, and pixel alignment."
        ),
        "aligners": (
            "Edit ONLY the visible teeth inside the open mouth of this close-up photo: "
            "straighten the teeth into a harmonious aligned dental arch and close any minor gaps as "
            "after clear orthodontic aligner treatment, keeping realistic natural tooth proportions "
            "and natural warm-white enamel. Do NOT change the lips, lip shape, skin, crop framing, "
            "or image alignment."
        ),
        "veneers": (
            "Edit ONLY the visible teeth inside the open mouth of this close-up photo: "
            "transform the visible teeth into symmetrical, evenly aligned cosmetic porcelain veneers "
            "with uniform incisal edges, natural enamel micro-texture, soft specular sheen, and "
            "healthy natural gumline. Do NOT change the lips, lip shape, skin, crop framing, "
            "or image alignment."
        ),
    }

    def __init__(self, api_key: str, model_id: str = "gemini-2.5-flash-image") -> None:
        self.api_key = api_key
        self.model_id = model_id
        self._zero_quota_tripped = False

    def inpaint(
        self,
        crop_rgb_512: np.ndarray,
        gen_mask_512: np.ndarray,
        preset: TreatmentPreset,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        if self._zero_quota_tripped:
            raise RuntimeError("Gemini image quota is limit:0 on this GCP project; fast-failing to local CV engine.")

        from google import genai
        from google.genai import types

        instruction = self.GEMINI_TREATMENT_INSTRUCTIONS.get(preset.name, preset.prompt)
        pil_crop = Image.fromarray(crop_rgb_512)

        client = genai.Client(vertexai=False, api_key=self.api_key)
        models_to_try = [self.model_id]
        if "gemini-3.1-flash-lite-image" not in models_to_try:
            models_to_try.append("gemini-3.1-flash-lite-image")

        last_err: Optional[Exception] = None
        for mid in models_to_try:
            try:
                response = client.models.generate_content(
                    model=mid,
                    contents=[instruction, pil_crop],
                    config=types.GenerateContentConfig(
                        response_modalities=["TEXT", "IMAGE"],
                    ),
                )
                candidates = getattr(response, "candidates", None) or []
                for cand in candidates:
                    content = getattr(cand, "content", None)
                    parts = getattr(content, "parts", None) or []
                    for part in parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            raw_data = inline.data
                            raw_bytes = (
                                base64.b64decode(raw_data)
                                if isinstance(raw_data, str)
                                else bytes(raw_data)
                            )
                            with Image.open(io.BytesIO(raw_bytes)) as out_pil:
                                cand_rgb = np.array(out_pil.convert("RGB"), dtype=np.uint8)
                            return _align_patch_to_unmasked_border(
                                crop_rgb_512, cand_rgb, gen_mask_512
                            )
            except Exception as exc:
                last_err = exc
                if "limit: 0" in str(exc):
                    self._zero_quota_tripped = True
                    break
                continue

        raise RuntimeError(f"Gemini image editing failed ({self.model_id}): {last_err}")


class FalInpaintBackend(BaseInpainter):
    """Cloud GPU diffusion inpainting via fal.ai (Flux.1 Fill Pro / SDXL Inpaint)."""

    backend_name = "fal"

    def __init__(self, api_key: str, model_id: str) -> None:
        self.api_key = api_key
        self.model_id = model_id
        os.environ["FAL_KEY"] = api_key

    def inpaint(
        self,
        crop_rgb_512: np.ndarray,
        gen_mask_512: np.ndarray,
        preset: TreatmentPreset,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        import fal_client

        h, w = crop_rgb_512.shape[:2]
        img_uri = _bytes_to_data_uri(_rgb_to_png_bytes(crop_rgb_512))
        mask_uri = _bytes_to_data_uri(_mask_to_png_bytes(gen_mask_512))

        arguments: dict = {
            "prompt": preset.prompt,
            "image_url": img_uri,
            "mask_url": mask_uri,
            "num_inference_steps": preset.num_inference_steps,
            "guidance_scale": preset.guidance_scale,
            "strength": preset.strength,
            "output_format": "png",
        }
        if "flux" not in self.model_id.lower():
            arguments["negative_prompt"] = preset.negative_prompt
        if seed is not None:
            arguments["seed"] = int(seed)

        result = fal_client.subscribe(self.model_id, arguments=arguments)
        images = result.get("images") or []
        img_url = images[0]["url"] if images else result["image"]["url"]

        resp = httpx.get(img_url, timeout=45.0)
        resp.raise_for_status()
        with Image.open(io.BytesIO(resp.content)) as out_pil:
            out_rgb = np.array(out_pil.convert("RGB"), dtype=np.uint8)

        if out_rgb.shape[:2] != (h, w):
            out_rgb = cv2.resize(out_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
        return out_rgb


class ReplicateInpaintBackend(BaseInpainter):
    """Cloud GPU diffusion inpainting via Replicate API."""

    backend_name = "replicate"

    def __init__(self, api_token: str, model_id: str) -> None:
        self.api_token = api_token
        self.model_id = model_id
        os.environ["REPLICATE_API_TOKEN"] = api_token

    def inpaint(
        self,
        crop_rgb_512: np.ndarray,
        gen_mask_512: np.ndarray,
        preset: TreatmentPreset,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        import replicate

        h, w = crop_rgb_512.shape[:2]
        img_file = io.BytesIO(_rgb_to_png_bytes(crop_rgb_512))
        mask_file = io.BytesIO(_mask_to_png_bytes(gen_mask_512))

        inputs: dict = {
            "image": img_file,
            "mask": mask_file,
            "prompt": preset.prompt,
            "negative_prompt": preset.negative_prompt,
            "prompt_strength": preset.strength,
            "strength": preset.strength,
            "guidance_scale": preset.guidance_scale,
            "num_inference_steps": preset.num_inference_steps,
        }
        if seed is not None:
            inputs["seed"] = int(seed)

        output = replicate.run(self.model_id, input=inputs)
        first = output[0] if isinstance(output, list) else output
        raw_bytes = first.read() if hasattr(first, "read") else httpx.get(str(first), timeout=45.0).content

        with Image.open(io.BytesIO(raw_bytes)) as out_pil:
            out_rgb = np.array(out_pil.convert("RGB"), dtype=np.uint8)

        if out_rgb.shape[:2] != (h, w):
            out_rgb = cv2.resize(out_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
        return out_rgb


class DiffusersInpaintBackend(BaseInpainter):
    """Local / Colab PyTorch Diffusers backend for reproducible GPU academic experiments."""

    backend_name = "diffusers"

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._pipe = None

    def _load(self) -> None:
        if self._pipe is not None:
            return
        import torch
        from diffusers import AutoPipelineForInpainting

        has_cuda = torch.cuda.is_available()
        dtype = torch.float16 if has_cuda else torch.float32
        pipe = AutoPipelineForInpainting.from_pretrained(self.model_id, torch_dtype=dtype)
        self._pipe = pipe.to("cuda" if has_cuda else "cpu")

    def inpaint(
        self,
        crop_rgb_512: np.ndarray,
        gen_mask_512: np.ndarray,
        preset: TreatmentPreset,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        import torch

        self._load()
        assert self._pipe is not None
        h, w = crop_rgb_512.shape[:2]

        generator = None
        if seed is not None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=device).manual_seed(int(seed))

        out_pil = self._pipe(
            prompt=preset.prompt,
            negative_prompt=preset.negative_prompt,
            image=Image.fromarray(crop_rgb_512),
            mask_image=Image.fromarray(gen_mask_512, mode="L"),
            strength=preset.strength,
            guidance_scale=preset.guidance_scale,
            num_inference_steps=preset.num_inference_steps,
            generator=generator,
        ).images[0]

        out_rgb = np.array(out_pil.convert("RGB"), dtype=np.uint8)
        if out_rgb.shape[:2] != (h, w):
            out_rgb = cv2.resize(out_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
        return out_rgb


class CustomONNXcGANBackend(BaseInpainter):
    """
    Runs your custom-trained PyTorch FiLM Conditional Smile Generator (`dl_models/smile_cgan.py`)
    exported to ONNX (`models/smile_cgan_256.onnx`) locally on CPU in < 120 ms via ONNX Runtime.
    """

    backend_name = "custom_film_cgan_onnx"
    TREATMENT_VEC = {
        "whitening": np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        "aligners": np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
        "veneers": np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
    }

    def __init__(self, onnx_path: str) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    def inpaint(
        self,
        crop_rgb_512: np.ndarray,
        gen_mask_512: np.ndarray,
        preset: TreatmentPreset,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        h, w = crop_rgb_512.shape[:2]
        rgb_256 = cv2.resize(crop_rgb_512, (256, 256), interpolation=cv2.INTER_AREA)
        mask_256 = cv2.resize(gen_mask_512, (256, 256), interpolation=cv2.INTER_NEAREST)

        x_rgb = (rgb_256.transpose(2, 0, 1)[None].astype(np.float32) / 127.5) - 1.0
        x_mask = (mask_256[None, None].astype(np.float32) > 127.0).astype(np.float32)
        cond = self.TREATMENT_VEC.get(preset.name, self.TREATMENT_VEC["whitening"])

        (out_tensor,) = self.session.run(
            None,
            {"mouth_rgb": x_rgb, "mouth_mask": x_mask, "cond_vec": cond},
        )
        out_256 = np.clip((out_tensor[0].transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(
            np.uint8
        )
        return cv2.resize(out_256, (w, h), interpolation=cv2.INTER_LANCZOS4)


class PhotometricDentalBackend(BaseInpainter):
    """
    Intrinsic 3D Shading x Reflectance Decomposition Dental Simulator.
    Separates oral illumination (buccal corridor falloff, interdental shadow grooves,
    recessed lower arch shadow, and specular highlights) from enamel pigment reflectance
    so teeth look 3D, separated, and naturally glossy rather than chalky flat blocks.
    """

    backend_name = "intrinsic_3d_dental_engine"

    @staticmethod
    def _compute_3d_oral_envelope(mouth_region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Builds:
          1. envelope_3d: Buccal corridor horizontal falloff * upper-to-lower arch depth falloff.
          2. upper_arch_band: Boolean mask strictly covering the upper incisor zone (never bridges
             vertically across the occlusal bite gap between upper and lower teeth).
        """
        h, w = mouth_region.shape
        ys, xs = np.where(mouth_region)
        if ys.size < 10:
            return np.ones((h, w), dtype=np.float32), np.zeros((h, w), dtype=bool)

        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        mw = max(8.0, x_max - x_min)
        mh = max(8.0, y_max - y_min)
        cx = 0.5 * (x_min + x_max)

        grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
        u = np.clip((grid_x - cx) / (0.5 * mw), -1.2, 1.2)
        v = np.clip((grid_y - y_min) / mh, 0.0, 1.2)

        # Natural darkening toward the left/right buccal mouth corners
        buccal = np.clip(1.0 - 0.46 * (u**2), 0.38, 1.0)
        # Upper teeth (v < 0.56) receive full studio illumination; lower teeth stay naturally recessed
        arch_depth = np.clip(1.0 - 0.62 * np.clip((v - 0.54) / 0.32, 0.0, 1.0), 0.36, 1.0)

        envelope = (buccal * arch_depth).astype(np.float32)
        upper_band = mouth_region & (v >= 0.04) & (v <= 0.56) & (np.abs(u) <= 0.58)
        return envelope, upper_band

    @staticmethod
    def _close_upper_interdental_gaps(
        crop_rgb: np.ndarray,
        enamel_mask_u8: np.ndarray,
        upper_arch_band: np.ndarray,
        close_width: int = 21,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Closes strictly horizontal diastema gaps & minor incisal chips inside the upper central
        arch band (height=3 kernel so upper & lower teeth NEVER fuse across the bite line),
        synthesizes continuous 3D enamel shading, and etches a natural crisp interdental groove.
        """
        upper_enamel = cv2.bitwise_and(enamel_mask_u8, upper_arch_band.astype(np.uint8) * 255)
        # Purely horizontal closing kernel (width x 2) prevents vertical upper/lower arch fusion
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_width, 2))
        bridged_upper = cv2.morphologyEx(upper_enamel, cv2.MORPH_CLOSE, horiz_kernel)
        bridged_upper = cv2.bitwise_and(bridged_upper, upper_arch_band.astype(np.uint8) * 255)

        gap_mask = cv2.subtract(bridged_upper, upper_enamel)
        if int(np.count_nonzero(gap_mask)) < 10:
            return crop_rgb.copy(), enamel_mask_u8

        gap_dilated = cv2.dilate(
            gap_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
        )
        bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        filled_bgr = cv2.inpaint(bgr, gap_dilated, inpaintRadius=5, flags=cv2.INPAINT_NS)
        filled_rgb = cv2.cvtColor(filled_bgr, cv2.COLOR_BGR2RGB)

        # Re-carve a realistic 3D interdental vertical shadow line between newly closed incisors
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(gap_mask)
        lab_filled = cv2.cvtColor(filled_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        for lbl in range(1, num_labels):
            area = stats[lbl, cv2.CC_STAT_AREA]
            gw = stats[lbl, cv2.CC_STAT_WIDTH]
            gh = stats[lbl, cv2.CC_STAT_HEIGHT]
            if area >= 18 and gh >= 7 and gw >= 2:
                cx = int(round(centroids[lbl][0]))
                y_top = stats[lbl, cv2.CC_STAT_TOP]
                y_bot = y_top + gh
                seam = np.zeros_like(gap_mask, dtype=np.float32)
                cv2.line(seam, (cx, y_top), (cx, y_bot), 1.0, thickness=1)
                # Slightly wider triangle shadow at the top gingival papilla + bottom incisal embrasure
                cv2.circle(seam, (cx, y_top + 1), 2, 0.8, thickness=-1)
                cv2.circle(seam, (cx, y_bot - 1), 2, 0.7, thickness=-1)
                seam = cv2.GaussianBlur(seam, (3, 3), 0.7)
                lab_filled[:, :, 0] = np.clip(lab_filled[:, :, 0] - 32.0 * seam, 0, 255)

        merged_enamel = cv2.bitwise_or(enamel_mask_u8, bridged_upper)
        return cv2.cvtColor(lab_filled.astype(np.uint8), cv2.COLOR_LAB2RGB), merged_enamel

    def inpaint(
        self,
        crop_rgb_512: np.ndarray,
        gen_mask_512: np.ndarray,
        preset: TreatmentPreset,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        mouth_region = gen_mask_512 > 127
        if not np.any(mouth_region):
            return crop_rgb_512.copy()

        envelope_3d, upper_band = self._compute_3d_oral_envelope(mouth_region)

        lab0 = cv2.cvtColor(crop_rgb_512, cv2.COLOR_RGB2LAB).astype(np.float32)
        l0, a0, _ = lab0[:, :, 0], lab0[:, :, 1], lab0[:, :, 2]

        mouth_l_med = float(np.median(l0[mouth_region]))
        l_floor = max(68.0, mouth_l_med * 0.68)
        enamel_prob = np.clip((l0 - l_floor) / 30.0, 0.0, 1.0) * np.clip(
            (150.0 - a0) / 16.0, 0.0, 1.0
        )
        enamel_prob[~mouth_region] = 0.0
        enamel_u8 = ((enamel_prob > 0.38).astype(np.uint8)) * 255

        work_rgb = crop_rgb_512
        if preset.name in ("aligners", "veneers"):
            cw = 23 if preset.name == "aligners" else 25
            work_rgb, enamel_u8 = self._close_upper_interdental_gaps(
                crop_rgb_512, enamel_u8, upper_band, close_width=cw
            )

        lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

        # Recompute crisp enamel weight + intrinsic local shading ratio (S_local)
        enamel_raw = np.clip((l_ch - l_floor) / 28.0, 0.0, 1.0) * np.clip(
            (150.0 - a_ch) / 16.0, 0.0, 1.0
        )
        enamel_raw[~mouth_region] = 0.0
        enamel_weight = cv2.GaussianBlur(enamel_raw.astype(np.float32), (5, 5), 1.1)

        # Intrinsic shading gate: dark interdental grooves & bite line (S_local < 0.92) stay dark!
        local_illum = cv2.GaussianBlur(l_ch, (25, 25), 7.0) + 1.0
        s_ratio = l_ch / local_illum
        groove_gate = np.clip((s_ratio - 0.80) / 0.22, 0.04, 1.0)

        # Effective 3D modulation mask preserves tooth borders, buccal shadows & highlight rolloff
        highlight_rolloff = 1.0 - np.clip((l_ch - 192.0) / 58.0, 0.0, 0.88)
        mod_mask = enamel_weight * envelope_3d * groove_gate

        if preset.name == "whitening":
            # Multiplicative + stain-adaptive reflectance lift with 100% original micro-texture
            stain = np.clip((b_ch - 132.0) / 26.0, 0.0, 1.0)
            l_gain = (18.0 + 11.0 * stain) * highlight_rolloff
            l_new = l_ch + mod_mask * l_gain
            # Warm natural ivory target (131.0, never cold blue < 129)
            b_target = 131.0 + 0.22 * (b_ch - 128.0)
            de_yellow = np.clip(enamel_weight * (0.55 + 0.30 * envelope_3d), 0.0, 0.85)
            b_new = b_ch * (1.0 - de_yellow) + b_target * de_yellow
            a_new = a_ch * (1.0 - 0.32 * mod_mask) + 128.0 * (0.32 * mod_mask)

        elif preset.name == "aligners":
            # Gentle enamel surface harmonization on closed-gap arch while keeping natural shade
            micro_detail = l_ch - cv2.GaussianBlur(l_ch, (5, 5), 1.0)
            smooth_dome = cv2.bilateralFilter(l_ch, d=7, sigmaColor=18, sigmaSpace=7) + 0.55 * micro_detail
            dome_mix = mod_mask * 0.55
            l_base = l_ch * (1.0 - dome_mix) + smooth_dome * dome_mix
            l_new = l_base + mod_mask * (7.5 * highlight_rolloff)

            b_target = 132.5 + 0.42 * (b_ch - 128.0)
            de_yellow = np.clip(enamel_weight * 0.45, 0.0, 0.55)
            b_new = b_ch * (1.0 - de_yellow) + b_target * de_yellow
            a_new = a_ch * (1.0 - 0.22 * mod_mask) + 128.2 * (0.22 * mod_mask)

        else:  # veneers
            # Glossy 3D porcelain domes with preserved interdental grooves & buccal depth
            micro_detail = l_ch - cv2.GaussianBlur(l_ch, (5, 5), 1.0)
            smooth_dome = cv2.bilateralFilter(l_ch, d=7, sigmaColor=22, sigmaSpace=9) + 0.50 * micro_detail
            dome_mix = mod_mask * 0.70
            l_base = l_ch * (1.0 - dome_mix) + smooth_dome * dome_mix

            stain = np.clip((b_ch - 132.0) / 26.0, 0.0, 1.0)
            l_gain = (21.5 + 10.0 * stain) * highlight_rolloff
            l_new = l_base + mod_mask * l_gain

            b_target = 130.2 + 0.16 * (b_ch - 128.0)
            de_yellow = np.clip(enamel_weight * (0.62 + 0.26 * envelope_3d), 0.0, 0.88)
            b_new = b_ch * (1.0 - de_yellow) + b_target * de_yellow
            a_new = a_ch * (1.0 - 0.36 * mod_mask) + 127.8 * (0.36 * mod_mask)

        lab_out = np.stack(
            [
                np.clip(l_new, 0, 255),
                np.clip(a_new, 0, 255),
                np.clip(b_new, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        return cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB)


_cached_inpainter: Optional[BaseInpainter] = None


def _is_usable_key(val: str) -> bool:
    clean = val.strip()
    if not clean:
        return False
    lowered = clean.lower()
    placeholders = ("your_", "paste", "insert", "xxx", "<", "todo", "example")
    return not any(tok in lowered for tok in placeholders)


def get_inpainter() -> BaseInpainter:
    global _cached_inpainter
    if _cached_inpainter is not None:
        return _cached_inpainter

    mode = settings.INPAINT_BACKEND
    custom_onnx = settings.MODELS_DIR / "smile_cgan_256.onnx"
    if mode == "cgan" or (mode == "auto" and custom_onnx.exists()):
        _cached_inpainter = CustomONNXcGANBackend(str(custom_onnx))
    elif mode == "gemini" or (mode == "auto" and _is_usable_key(settings.GEMINI_API_KEY)):
        _cached_inpainter = GeminiInpaintBackend(
            settings.GEMINI_API_KEY.strip(), settings.GEMINI_MODEL_ID
        )
    elif mode == "fal" or (mode == "auto" and _is_usable_key(settings.FAL_KEY)):
        _cached_inpainter = FalInpaintBackend(settings.FAL_KEY.strip(), settings.FAL_MODEL_ID)
    elif mode == "replicate" or (mode == "auto" and _is_usable_key(settings.REPLICATE_API_TOKEN)):
        _cached_inpainter = ReplicateInpaintBackend(
            settings.REPLICATE_API_TOKEN.strip(), settings.REPLICATE_MODEL_ID
        )
    elif mode == "diffusers":
        _cached_inpainter = DiffusersInpaintBackend(settings.DIFFUSERS_MODEL_ID)
    else:
        _cached_inpainter = PhotometricDentalBackend()

    return _cached_inpainter


def generate_treatment_mouth(
    crop_rgb_512: np.ndarray,
    gen_mask_512: np.ndarray,
    treatment: str,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, str]:
    """Runs the active inpainting backend for one of ('whitening', 'aligners', 'veneers')."""
    if treatment not in TREATMENT_PRESETS:
        raise ValueError(f"Unsupported treatment '{treatment}'. Expected one of {list(TREATMENT_PRESETS)}")

    preset = TREATMENT_PRESETS[treatment]
    inpainter = get_inpainter()
    try:
        generated_512 = inpainter.inpaint(
            crop_rgb_512=crop_rgb_512,
            gen_mask_512=gen_mask_512,
            preset=preset,
            seed=seed,
        )
        return generated_512, inpainter.backend_name
    except Exception as exc:
        if settings.INPAINT_BACKEND == "auto" and not isinstance(inpainter, PhotometricDentalBackend):
            print(
                f"[WARN] Cloud backend '{inpainter.backend_name}' failed ({exc}); "
                "falling back to local PhotometricDentalBackend."
            )
            fallback = PhotometricDentalBackend()
            generated_512 = fallback.inpaint(
                crop_rgb_512=crop_rgb_512,
                gen_mask_512=gen_mask_512,
                preset=preset,
                seed=seed,
            )
            return generated_512, f"{fallback.backend_name}_fallback"
        raise
