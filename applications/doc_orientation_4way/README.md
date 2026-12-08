# 4-Way Document Orientation Classification via Textline-Majority Voting

A high-accuracy 4-way (`0°`, `90° CW`, `180°`, `270° CW`) document orientation pipeline built on PaddleOCR's `TextDetection`, `TextLineOrientationClassification` (`PP-LCNet_x0_25_textline_ori`), and optional `TextRecognition` quality/script gating.

Designed as a **high-precision alternative or fallback** to whole-image `PP-LCNet_x1_0_doc_ori` for **sparse ID cards on A4 scans, faint photocopies, and low-contrast documents**.

---

## Why Textline-Majority Voting?

Whole-image classifiers such as `PP-LCNet_x1_0_doc_ori` resize the entire page to a compact input resolution (`224×224`). On standard full-page documents this is fast and accurate, but when a small ID card or sparse header occupies only **10–25% of a high-resolution A4 scan**, or when contrast is washed out, fine character orientation signals are lost during downsampling.

In contrast, `TextlineMajorityDocOrientation`:
1. Runs `TextDetection` at full document resolution to locate individual text lines.
2. Perspective-crops each text line; tall vertical boxes (`height / width >= 1.5`) are normalized by rotating `90° CCW`.
3. Classifies each normalized line (`0_degree` vs `180_degree`) with `PP-LCNet_x0_25_textline_ori`.
4. Optionally filters noisy, blurred, or out-of-domain lines using `TextRecognition` confidence (and optional ASCII/English gating).
5. Infers the **4-way page orientation** via confidence-tie-broken majority voting across all valid text lines.

```mermaid
flowchart LR
    A["Input Document Image"] --> B["TextDetection<br/>(shape-grouped batching)"]
    B --> C["Perspective Crop<br/>(rotate 90° CCW if h/w ≥ 1.5)"]
    C --> D["PP-LCNet_x0_25_textline_ori<br/>(0° vs 180°)"]
    D --> E["Optional TextRecognition Gate<br/>(filter low-conf / noisy lines)"]
    E --> F["4-Way Majority Vote<br/>(0°, 90° CW, 180°, 270° CW)"]
    F --> G["Safe Upright Rotation"]
```

### 4-Way Orientation Mapping

| Detected Bbox Shape (`was_vertical`) | Raw `PP-LCNet_x0_25_textline_ori` | Inferred Page Orientation | Rotation Applied to Fix |
|---|---|---|---|
| Horizontal (`h/w < 1.5`) | `0_degree` | `0_degree` | None (`0°`) |
| Horizontal (`h/w < 1.5`) | `180_degree` | `180_degree` | `180°` |
| Vertical (`h/w >= 1.5`) | `0_degree` | `90_degree_cw` | `90° CCW` |
| Vertical (`h/w >= 1.5`) | `180_degree` | `270_degree_cw` | `90° CW` |

---

## Quickstart

### Python API

```python
import cv2
from doc_orientation_4way import TextlineMajorityDocOrientation

clf = TextlineMajorityDocOrientation(
    device="gpu:0",
    rec_model="en_PP-OCRv5_mobile_rec",  # set None for confidence-only mode
    ascii_only=False,                    # set True to vote only on ASCII/English lines
)

# Single image
result = clf.predict("document.png")
print(result.to_dict())

# Safe upright rotation (returns original image if below confidence gate)
img = cv2.imread("document.png")
upright_img, was_rotated = clf.rotate_upright(img, result)
```

### Batch Inference (with Shape-Grouped `TextDetection`)

PaddleX's `TextDetection.predict(imgs, batch_size > 1)` requires all images in a batch to share the exact `(H, W)` shape. `predict_batch()` automatically groups images by `(H, W)` before calling `TextDetection`, then batches all text crops across the entire batch through `PP-LCNet_x0_25_textline_ori` and `TextRecognition`.

```python
results = clf.predict_batch(
    ["page1.png", "page2.png", "card3.png"],
    det_batch=16,
    ori_batch=128,
    rec_batch=128,
)
```

### CLI

```bash
# Single image with English/ASCII gate + visualization & upright output
python doc_orientation_4way.py path/to/image.png --ascii-only --save-vis --save-rotated

# Directory of images on CPU without TextRecognition gate
python doc_orientation_4way.py path/to/folder/ --device cpu --no-rec
```

---

## Benchmark: `TextlineMajorityDocOrientation` vs `PP-LCNet_x1_0_doc_ori`

### 1. PII-Free Synthetic Benchmark (20 Documents: 5 Styles × 4 Orientations, NVIDIA A40)

Generated and evaluated via [`benchmark_vs_doc_ori.py`](benchmark_vs_doc_ori.py) (full metrics in [`assets/benchmark_results.json`](assets/benchmark_results.json)):

| Method | Overall Accuracy | `sparse_header_a4` | `sparse_id_a4` | `faint_scan` | `dark_photocopy_card` | `full_invoice` | Mean Latency (GPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PP-LCNet_x1_0_doc_ori` | 95.0% (19/20) | 3/4 | 4/4 | 4/4 | 4/4 | 4/4 | **74.6 ms** |
| **`TextlineMajorityDocOrientation` (Ours)** | **100.0% (20/20)** | **4/4** | **4/4** | **4/4** | **4/4** | **4/4** | 136.9 ms |

### 2. Real-World Evaluation Summary (115 Mixed-Quality Scanned Documents)

On an internal 115-document evaluation set spanning clean KYC cards, A4 scans, and degraded photocopies:
- **Agreement on clean/moderate scans:** **91.7%–93.1%** (`inputs_kyc_s3` / standard pages).
- **Agreement on degraded/sparse scans:** **43.3%–50.0%**.
- **Visual adjudication of disagreements (12 sampled cases):** `TextlineMajorityDocOrientation` was correct on **9/12** cases (rescuing sparse A4 ID cards and rotated/upside-down scans where `PP-LCNet_x1_0_doc_ori` predicted `180°` or `0°` with `0.85–0.92` confidence), `PP-LCNet_x1_0_doc_ori` was correct on **2/12** (mirrored/very faint receipts), and **1/12** heavily contrast-inverted scan failed both.
- **CPU latency:** `48.9 ms/img` (`PP-LCNet_x1_0_doc_ori`) vs `295.9 ms/img` (`TextlineMajorityDocOrientation`).

---

## Visual Comparisons

### Sparse Header on A4 (`0_degree`) — Whole-Image Classifier Fails, Textline Majority Passes
`PP-LCNet_x1_0_doc_ori` misclassifies the sparse upright A4 header as `180_degree` (flipping the page upside down), whereas `TextlineMajorityDocOrientation` detects all 6 header lines and keeps the page upright (`100.0%` agreement).

![Sparse Header A4 Comparison](assets/comparison_1_sparse_header_a4_0_degree.jpg)

### Sparse ID Card on A4 (`90° CW`, `180°`, `270° CW`)
On rotated small ID cards embedded in A4 scans, `TextlineMajorityDocOrientation` locks onto the card's text lines (green = `0°` normalized, red = `180°` normalized) and recovers the exact 4-way rotation across all orientations:

![Sparse ID A4 90 CW](assets/comparison_2_sparse_id_a4_90_degree_cw.jpg)
![Sparse ID A4 180](assets/comparison_3_sparse_id_a4_180_degree.jpg)
![Sparse ID A4 270 CW](assets/comparison_4_sparse_id_a4_270_degree_cw.jpg)

---

## Recommended Production Pattern (Hybrid Fast Path)

If you want `PP-LCNet_x1_0_doc_ori`'s speed on clear full-page documents **and** `TextlineMajorityDocOrientation`'s accuracy on sparse/hard scans:

1. Run `PP-LCNet_x1_0_doc_ori` first (~50–75 ms).
2. If confidence is below a threshold (e.g., `< 0.90`) or your workload consists of sparse cards/A4 photocopies, fall back to `TextlineMajorityDocOrientation`.
3. If your OCR pipeline already runs `TextDetection` + `TextRecognition`, `TextlineMajorityDocOrientation` adds only the lightweight `PP-LCNet_x0_25_textline_ori` pass over already-detected crops.

---

## Limitations

- **Horizontal-script assumption:** Inferring `90° CW` / `270° CW` from `height / width >= 1.5` assumes horizontal-writing scripts (Latin, Indic, Arabic, modern horizontal CJK). Traditional **vertical CJK** columns would be rotated `90° CCW` and treated as `90°/270°`.
- **Non-text pages:** Pages with zero detectable text lines (e.g., pure photos, signatures, or diagrams) return `orientation_4way="none"` and are left unrotated.
