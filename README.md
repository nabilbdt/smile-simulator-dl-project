# AI Dental Smile Simulator

A landmark-constrained deep learning web application & multi-tenant dental SaaS that takes a smiling selfie, isolates **strictly the 20-vertex inner mouth and teeth**, and generates realistic before/after previews for **Whitening**, **Clear Aligners**, and **Porcelain Veneers** without altering the rest of the face.

## Architecture Highlights

1. **Input Quality Gate (`ai-service/pipeline/face_check.py`)** — MediaPipe 478-point Face Landmarker verifies frontal 3D head pose ($\le \pm 16^\circ$), CIE LAB brightness, Laplacian sharpness, Mouth Aspect Ratio (`MAR`), and visible enamel pixel ratio.
2. **Dual Inner-Lip Masking (`ai-service/pipeline/mouth_mask.py`)** — Crops a high-detail `512x512` mouth ROI, generates a lightly dilated binary mask ($M_{\text{gen}}$) for clean shadow boundary synthesis, and a feathered strict inner-lip alpha mask ($M_{\alpha}$) so lip vermilion and facial features remain untouched.
3. **Multi-Backend Controlled Generation (`ai-service/pipeline/generator.py`)** — Pluggable adapter supporting:
   - `fal` (`Flux.1 Fill Pro` / `SDXL Inpaint`)
   - `replicate` (`SD / SDXL Inpaint`)
   - `diffusers` (Local / Colab PyTorch `AutoPipelineForInpainting`)
   - `photometric_preview` (Zero-API-key deterministic CIE LAB dental simulator active automatically when no cloud GPU key is set)
4. **CIE LAB Color Harmonization & Pixel-Safe Compositing (`ai-service/pipeline/composite.py`)** — Prevents artificial "white sticker" teeth via luminance capping, ambient white-balance cast retention, cheek camera-grain matching, and strict bounding-box alpha blending (`0.0` pixel error outside the inner mouth).
5. **Quantitative Academic Defense Suite (`ai-service/evaluation/`)** — Batch benchmarks deep face identity preservation (`ArcFace / SFace ONNX` cosine similarity), non-mouth `PSNR` (`INF`), CIE LAB tooth chromaticity shift ($\Delta L^*, \Delta b^*$), latency (`p50/p95`), and 3-way ablation tables.

---

## Quick Start (Local Development)

### 1. Start the FastAPI Deep Learning Service (`port 8000`)

```powershell
cd ai-service
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

*(Optional: copy `.env.example` to `.env` and add `FAL_KEY=...` or `REPLICATE_API_TOKEN=...` to switch `INPAINT_BACKEND=auto` from local `photometric_preview` to cloud diffusion inpainting in < 5s.)*

### 2. Start the Next.js Web Application (`port 3000`)

```powershell
cd web-app
npm run dev
```

Open:
- **Hub & Overview:** `http://localhost:3000`
- **Mobile Patient Simulator:** `http://localhost:3000/s/bright-smile-dental`
- **Clinic Leads & QR Dashboard:** `http://localhost:3000/dashboard`
- **1-Line Widget Embed Demo:** `http://localhost:3000/embed-demo.html`

---

## Running Tests & Academic Evaluation Benchmarks

```powershell
# Unit tests (validates EXIF normalization, mask bounds, and 0.0 non-mouth pixel error)
.\ai-service\.venv\Scripts\pytest.exe ai-service\tests\test_pipeline.py -v

# Day 1 visual mask verification across a folder of test selfies
.\ai-service\.venv\Scripts\python.exe ai-service\tests\run_mask_debug.py --input ai-service\tests\test_samples

# Full quantitative evaluation (ArcFace/ONNX identity score, PSNR, LAB shift, latency CSV)
.\ai-service\.venv\Scripts\python.exe ai-service\evaluation\evaluate.py --samples ai-service\tests\test_samples

# 3-way academic ablation study + 5-column visual comparison grid
.\ai-service\.venv\Scripts\python.exe ai-service\evaluation\ablation.py
.\ai-service\.venv\Scripts\python.exe ai-service\evaluation\make_grid.py
```
