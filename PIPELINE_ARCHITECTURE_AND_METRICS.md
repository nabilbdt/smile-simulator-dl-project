# SIMLEY — Deep Learning Pipeline, Per-Step Metrics, Models & Training Reference

All step-by-step demonstration images and 300-DPI evaluation charts are located in `./defense-assets/`.

## 1. End-to-End Pipeline Architecture

```mermaid
flowchart TD
    IN["Raw Smartphone Selfie Bytes (JPEG / PNG / WebP)"] --> S0["Step 0: EXIF & RGB Normalization (preprocess.py)"]
    S0 -->|"I_orig: (H x W x 3) uint8 RGB, max edge <= 2048px"| S1["Step 1: 478-pt 3D Face Mesh & 6-pt PnP Quality Gate (face_check.py)"]
    S1 -->|"Invalid Pose, Lighting, Blur, or Closed Mouth"| REJ["HTTP 422 Guided Coaching Prompt"]
    S1 -->|"Valid Open Smile + 478 Landmarks"| S2["Step 2: 20-Vertex Inner-Lip Segmentation & 2.4x ROI Crop (mouth_mask.py)"]
    S2 -->|"512x512 Patch + Dilated M_gen"| S3["Step 3: Multi-Treatment Dental Synthesis (generator.py & dl_models/)"]
    S2 -->|"Feathered Inner-Lip M_alpha + Cheek Patch"| S4["Step 4: CIE LAB Harmonization, Grain Match & Alpha Blend (composite.py)"]
    S3 -->|"Synthesized 512x512 Mouth Patch"| S4
    S4 -->|"I_final (0.0 px Outer Face Error)"| S5["Step 5: ONNX SFace/ArcFace 128-D Identity & LAB Chromaticity Audit (evaluate.py)"]
```

## 2. Per-Step Metric & Result Diagram

```mermaid
flowchart LR
    M0["Step 0: Normalization (58.7 ms)"] -->|"864x1152 EXIF-clean RGB"| M1["Step 1: 3D Pose & Smile Gate (161.8 ms)"]
    M1 -->|"Yaw 0.08 deg, MAR 0.249, Enamel 68.3%"| M2["Step 2: Dual Lip Masking (22.7 ms)"]
    M2 -->|"512x512 ROI, 0.000 Outer Leak"| M3["Step 3: Enamel Synthesis (138.5 ms)"]
    M3 -->|"Whitening +8.04 L* / -7.96 b*"| M4["Step 4: LAB Compositing"]
    M4 -->|"Outer Error = 0.0 px (PSNR = INF dB)"| M5["Step 5: ArcFace Audit"]
    M5 -->|"Cosine Similarity = 0.9988 (> 0.98 Target)"| OUT["Verified Simulation"]
```

## 3. Generated Demonstration Assets (`./defense-assets/`)

- `step1_face_mesh_validation.jpg` — 478-point mesh, 6 PnP pose landmarks, and Pass vs. Auto-Rejected (`BAD_HEAD_POSE`) comparison.
- `step2_dual_mouth_masking.jpg` — 4-panel strip: `2.4x` ROI box, `512x512` mouth patch, binary `M_gen`, and feathered `M_alpha` thermal map.
- `step3_treatment_patch_synthesis.jpg` — `512x512` macro Before/After synthesis across Whitening, Clear Aligners (gap closure), and Porcelain Veneers.
- `step3_3d_oral_illumination_envelope.jpg` — 3D oral physics illumination map (`buccal corridor falloff x upper/lower arch depth`).
- `step4_pixel_safe_compositing_proof.jpg` — Full-resolution Input vs. Output vs. `8x` Amplified Pixel-Difference Heatmap proving `0.0 px` outer facial error.
- `step5_clinical_before_after_showcase.jpg` — 3-row clinical full-portrait Before/After showcase with individual ArcFace similarity scores.
- `chart1_step_latency_breakdown.png` — 300-DPI per-step CPU latency bar chart.
- `chart2_ablation_identity_and_safety.png` — 300-DPI 3-way ablation study chart (`Unmasked Full-Face` vs. `Hard Mask` vs. `SIMLEY Full`).
- `chart3_treatment_lab_shifts.png` — 300-DPI CIE LAB enamel lightness (`+Delta L*`) and yellow stain reduction (`-Delta b*`) chart.
- `step_metrics_manifest.json` — Raw JSON dump of every measured metric across Steps 0–5.
