#!/usr/bin/env python3
"""
PII-free synthetic benchmark comparing TextlineMajorityDocOrientation against
PP-LCNet_x1_0_doc_ori across 20 documents (5 challenging styles x 4 orientations),
and generating side-by-side comparison PNGs for the README.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from paddleocr import DocImgOrientationClassification
from PIL import Image, ImageDraw, ImageFont

from doc_orientation_4way import TextlineMajorityDocOrientation

HERE = Path(__file__).resolve().parent
ASSETS_DIR = HERE / "assets"
BENCH_DIR = ASSETS_DIR / "synthetic_bench"

DOC_ORI_MAP = {
    "0": "0_degree",
    "90": "90_degree_cw",
    "180": "180_degree",
    "270": "270_degree_cw",
}

ORIENTATIONS = [
    ("0_degree", 0),
    ("90_degree_cw", 90),
    ("180_degree", 180),
    ("270_degree_cw", 270),
]


def load_font(size: int, bold: bool = False):
    candidates = [
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ),
        (
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
            if bold
            else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
        ),
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def rotate_cw_cv2(img: np.ndarray, cw_deg: int) -> np.ndarray:
    if cw_deg == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if cw_deg == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if cw_deg == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img.copy()


def rotate_to_upright_pil(img: Image.Image, pred_4way: str) -> Image.Image:
    if pred_4way == "90_degree_cw":
        return img.rotate(90, expand=True)
    if pred_4way == "180_degree":
        return img.rotate(180, expand=True)
    if pred_4way == "270_degree_cw":
        return img.rotate(270, expand=True)
    return img


def make_sparse_id_a4() -> np.ndarray:
    """Small grayscale photocopied ID card (360x210) centered on 1650x2340 white A4."""
    page = Image.new("RGB", (1650, 2340), (250, 250, 250))
    draw = ImageDraw.Draw(page)
    f_hdr = load_font(16, bold=True)
    f_txt = load_font(15, bold=False)

    # Small ID card near center-bottom (matches real A4 scans where card is ~20% width)
    x0, y0, x1, y1 = 620, 1080, 980, 1290
    draw.rectangle(
        [x0, y0, x1, y1], fill=(236, 236, 238), outline=(140, 140, 145), width=2
    )
    # Thin dark photocopy strip on right edge
    draw.rectangle([x1 + 14, y0 - 8, x1 + 36, y1 + 12], fill=(28, 28, 30))

    # Avatar silhouette
    draw.rectangle(
        [x0 + 14, y0 + 38, x0 + 92, y0 + 146],
        fill=(185, 185, 190),
        outline=(110, 110, 115),
        width=1,
    )
    draw.ellipse([x0 + 34, y0 + 50, x0 + 72, y0 + 88], fill=(95, 95, 100))
    draw.pieslice([x0 + 22, y0 + 92, x0 + 84, y0 + 154], 180, 360, fill=(95, 95, 100))

    draw.text((x0 + 106, y0 + 14), "GOVERNMENT OF INDIA", fill=(30, 30, 32), font=f_hdr)
    lines = [
        "JOHN DOE",
        "DOB: 14/05/1990",
        "Gender: MALE",
        "ID: 3427 2191 2278",
    ]
    for idx, line in enumerate(lines):
        draw.text((x0 + 106, y0 + 48 + idx * 28), line, fill=(35, 35, 38), font=f_txt)

    arr = np.array(page, dtype=np.int16)
    rng = np.random.default_rng(11)
    arr = np.clip(
        arr + rng.integers(-8, 8, size=arr.shape, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def make_faint_scan() -> np.ndarray:
    """1650x2340 washed-out low-contrast photocopy with vertical scanner lines."""
    page = Image.new("RGB", (1650, 2340), (238, 238, 238))
    draw = ImageDraw.Draw(page)
    f_hdr = load_font(24, bold=True)
    f_txt = load_font(20, bold=False)

    fg = (168, 170, 174)
    draw.text((160, 240), "LABORATORY DIAGNOSTIC REPORT", fill=fg, font=f_hdr)
    draw.line([(160, 282), (1450, 282)], fill=fg, width=2)
    rows = [
        "Patient Name: JANE SMITH          Sample ID: LAB-90821",
        "Report Date:  2026-08-19          Category:  HEMATOLOGY",
        "Hemoglobin:   13.8 g/dL           Ref Range: 12.0 - 15.5",
        "WBC Count:    6,400 /uL           Ref Range: 4,000 - 11,000",
        "Platelets:    245,000 /uL         Ref Range: 150,000 - 450,000",
        "Glucose (F):  92 mg/dL            Status:    NORMAL",
    ]
    for i, r in enumerate(rows):
        draw.text((160, 330 + i * 54), r, fill=fg, font=f_txt)

    # Faint vertical scanner lines
    for lx in [410, 1180]:
        draw.line([(lx, 0), (lx, 2340)], fill=(205, 205, 208), width=2)

    arr = np.array(page, dtype=np.int16)
    rng = np.random.default_rng(42)
    arr = np.clip(
        arr + rng.integers(-16, 16, size=arr.shape, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def make_sparse_header_a4() -> np.ndarray:
    """1650x2340 A4 page with a small 5-line header block and 85% empty speckled page."""
    page = Image.new("RGB", (1650, 2340), (247, 248, 250))
    draw = ImageDraw.Draw(page)
    f_hdr = load_font(20, bold=True)
    f_txt = load_font(18, bold=False)

    draw.text((220, 110), "MEDICAL RESEARCH FOUNDATION", fill=(30, 32, 36), font=f_hdr)
    lines = [
        "Regd Office: 21 Badrinath Road, Chennai",
        "Invoice: INV-2026-8841     Date: 25-09-2026",
        "Patient: RADHA J           Amount: 42745.62",
        "Page 1 of 2",
    ]
    for i, line in enumerate(lines):
        draw.text((220, 150 + i * 32), line, fill=(45, 48, 52), font=f_txt)

    # Faint scanner fold lines
    draw.line([(80, 320), (1570, 320)], fill=(195, 198, 204), width=2)
    draw.line([(80, 1170), (1570, 1170)], fill=(218, 220, 224), width=1)

    arr = np.array(page, dtype=np.int16)
    rng = np.random.default_rng(19)
    arr = np.clip(
        arr + rng.integers(-10, 10, size=arr.shape, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def make_full_invoice() -> np.ndarray:
    """Standard dense full-page English invoice."""
    page = Image.new("RGB", (1240, 1754), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    f_title = load_font(36, bold=True)
    f_hdr = load_font(24, bold=True)
    f_txt = load_font(21, bold=False)

    draw.rectangle([80, 80, 1160, 180], fill=(32, 56, 96))
    draw.text(
        (110, 110),
        "GENERAL HOSPITAL BILLING SUMMARY",
        fill=(255, 255, 255),
        font=f_title,
    )

    meta = [
        "Invoice No: INV-2026-00412        Admission Date: 2026-09-01",
        "Patient:    ALEXANDER RAY         Discharge Date: 2026-09-05",
        "Department: GENERAL MEDICINE      Ward:           ROOM 304",
    ]
    for i, m in enumerate(meta):
        draw.text((90, 220 + i * 44), m, fill=(25, 25, 25), font=f_txt)

    draw.rectangle(
        [80, 380, 1160, 435], fill=(230, 236, 245), outline=(90, 100, 115), width=2
    )
    draw.text(
        (100, 394),
        "Description                     Qty      Unit Price      Amount",
        fill=(20, 30, 45),
        font=f_hdr,
    )

    items = [
        "Room & Nursing Charges           4         4,500.00     18,000.00",
        "Consultation Fees                6         1,200.00      7,200.00",
        "Laboratory Investigations        1         5,400.00      5,400.00",
        "Pharmacy & Consumables           1         3,850.00      3,850.00",
        "Radiology & Imaging              2         2,100.00      4,200.00",
    ]
    for i, it in enumerate(items):
        y = 455 + i * 60
        draw.rectangle([80, y - 10, 1160, y + 48], outline=(200, 205, 212), width=1)
        draw.text((100, y), it, fill=(30, 30, 30), font=f_txt)

    draw.text((760, 810), "GRAND TOTAL: INR 38,650.00", fill=(20, 40, 80), font=f_hdr)
    draw.text((90, 1580), "Authorized Signatory", fill=(60, 60, 60), font=f_txt)
    return cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)


def make_dark_photocopy_card() -> np.ndarray:
    """Dark-gray photocopy band (1200x680) across center of 1650x2340 white A4."""
    page = Image.new("RGB", (1650, 2340), (250, 250, 250))
    draw = ImageDraw.Draw(page)
    f_hdr = load_font(20, bold=True)
    f_txt = load_font(18, bold=False)

    draw.rectangle([225, 830, 1425, 1510], fill=(42, 44, 48))
    draw.rectangle(
        [425, 960, 1225, 1380], fill=(212, 215, 220), outline=(85, 85, 90), width=2
    )
    draw.text((460, 990), "TAX IDENTIFICATION CARD", fill=(25, 25, 28), font=f_hdr)
    lines = [
        "Account Holder: MICHAEL CHEN",
        "Father Name:    DAVID CHEN",
        "Birth Date:     1984-11-22",
        "Card Number:    XYZAB9876C",
    ]
    for i, line in enumerate(lines):
        draw.text((460, 1050 + i * 48), line, fill=(20, 20, 22), font=f_txt)

    arr = np.array(page, dtype=np.int16)
    rng = np.random.default_rng(7)
    arr = np.clip(
        arr + rng.integers(-14, 14, size=arr.shape, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def build_comparison_png(
    rec: dict, out_path: Path, clf: TextlineMajorityDocOrientation
):
    page_w, page_h = 2100, 960
    margin, header_h, label_h, gap = 28, 86, 38, 24
    panel_w = (page_w - 2 * margin - 2 * gap) // 3
    panel_top = header_h + label_h + 10
    panel_h = page_h - panel_top - margin

    page = Image.new("RGB", (page_w, page_h), (248, 249, 251))
    draw = ImageDraw.Draw(page)
    draw.rectangle([0, 0, page_w, header_h], fill=(28, 36, 48))

    f_title = load_font(25, bold=True)
    f_sub = load_font(19, bold=False)
    f_panel = load_font(20, bold=True)

    tl_ok = rec["tl_correct"]
    do_ok = rec["do_correct"]
    title = f"Category: {rec['category']}   |   Ground Truth: {rec['gt']}"
    sub = (
        f"PP-LCNet_x1_0_doc_ori: {rec['do_pred']} ({rec['do_score']:.3f}, {'PASS' if do_ok else 'FAIL'})   |   "
        f"TextlineMajority (Ours): {rec['tl_pred']} ({rec['tl_kept']}/{rec['tl_total']} lines, "
        f"{rec['tl_pct']}%, {'PASS' if tl_ok else 'FAIL'})"
    )
    draw.text((margin, 12), title, fill=(255, 255, 255), font=f_title)
    draw.text((margin, 50), sub, fill=(195, 215, 238), font=f_sub)

    img_bgr = cv2.imread(rec["path"])
    vis_bgr = clf.draw_visualization(img_bgr, rec["tl_result"])
    vis_rgb = Image.fromarray(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
    orig_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    do_rot = rotate_to_upright_pil(orig_rgb, rec["do_pred"])
    tl_rot = rotate_to_upright_pil(orig_rgb, rec["tl_pred"])

    panels = [
        ("Input + Textline Bboxes", vis_rgb, (35, 42, 54)),
        (
            f"PP-LCNet_x1_0_doc_ori: {rec['do_pred']} [{'PASS' if do_ok else 'FAIL'}]",
            do_rot,
            (20, 130, 50) if do_ok else (185, 35, 35),
        ),
        (
            f"TextlineMajority (Ours): {rec['tl_pred']} [{'PASS' if tl_ok else 'FAIL'}]",
            tl_rot,
            (20, 130, 50) if tl_ok else (185, 35, 35),
        ),
    ]
    for col, (lbl, im_p, lbl_col) in enumerate(panels):
        x0 = margin + col * (panel_w + gap)
        draw.text((x0, header_h + 10), lbl, fill=lbl_col, font=f_panel)
        draw.rectangle(
            [x0, panel_top, x0 + panel_w, panel_top + panel_h],
            fill=(255, 255, 255),
            outline=(205, 212, 220),
            width=2,
        )
        w, h = im_p.size
        scale = min((panel_w - 16) / max(w, 1), (panel_h - 16) / max(h, 1))
        fitted = im_p.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
        px = x0 + (panel_w - fitted.width) // 2
        py = panel_top + (panel_h - fitted.height) // 2
        page.paste(fitted, (px, py))

    page.save(str(out_path), "JPEG", quality=82, optimize=True)


def main():
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    for old_img in list(ASSETS_DIR.glob("comparison_*.*")) + list(
        BENCH_DIR.glob("*.png")
    ):
        old_img.unlink()

    generators = {
        "sparse_id_a4": make_sparse_id_a4,
        "faint_scan": make_faint_scan,
        "sparse_header_a4": make_sparse_header_a4,
        "full_invoice": make_full_invoice,
        "dark_photocopy_card": make_dark_photocopy_card,
    }

    samples = []
    for cat, gen in generators.items():
        base = gen()
        for gt_lbl, cw_deg in ORIENTATIONS:
            rot = rotate_cw_cv2(base, cw_deg)
            fname = f"{cat}_{gt_lbl}.png"
            fpath = BENCH_DIR / fname
            cv2.imwrite(str(fpath), rot)
            samples.append(
                {"category": cat, "gt": gt_lbl, "path": str(fpath), "file": fname}
            )

    doc_ori = DocImgOrientationClassification(
        model_name="PP-LCNet_x1_0_doc_ori", device="gpu:0"
    )
    tl_ori = TextlineMajorityDocOrientation(device="gpu:0", ascii_only=True)

    # Warmup
    _ = doc_ori.predict(samples[0]["path"], batch_size=1)
    _ = tl_ori.predict(samples[0]["path"])

    records = []
    for s in samples:
        t0 = time.perf_counter()
        d_out = doc_ori.predict(s["path"], batch_size=1)[0].json.get("res", {})
        do_ms = (time.perf_counter() - t0) * 1000.0
        do_raw = str((d_out.get("label_names") or ["0"])[0])
        do_pred = DOC_ORI_MAP.get(do_raw, do_raw)
        do_score = float((d_out.get("scores") or [0.0])[0])

        tl_res = tl_ori.predict(s["path"])
        records.append(
            {
                **s,
                "do_pred": do_pred,
                "do_score": round(do_score, 4),
                "do_ms": round(do_ms, 2),
                "do_correct": do_pred == s["gt"],
                "tl_pred": tl_res.orientation_4way,
                "tl_pct": tl_res.majority_pct,
                "tl_kept": tl_res.kept_bboxes,
                "tl_total": tl_res.total_bboxes,
                "tl_ms": tl_res.elapsed_ms,
                "tl_correct": tl_res.orientation_4way == s["gt"],
                "tl_result": tl_res,
            }
        )

    n = len(records)
    do_acc = sum(1 for r in records if r["do_correct"]) / n * 100.0
    tl_acc = sum(1 for r in records if r["tl_correct"]) / n * 100.0

    by_cat = defaultdict(lambda: {"total": 0, "do_ok": 0, "tl_ok": 0})
    for r in records:
        c = by_cat[r["category"]]
        c["total"] += 1
        c["do_ok"] += int(r["do_correct"])
        c["tl_ok"] += int(r["tl_correct"])

    print(f"Synthetic Benchmark ({n} images):")
    print(
        f"  PP-LCNet_x1_0_doc_ori : {do_acc:5.1f}% ({sum(r['do_correct'] for r in records)}/{n}), mean={np.mean([r['do_ms'] for r in records]):.1f} ms"
    )
    print(
        f"  TextlineMajority (Ours): {tl_acc:5.1f}% ({sum(r['tl_correct'] for r in records)}/{n}), mean={np.mean([r['tl_ms'] for r in records]):.1f} ms"
    )
    for cat, c in by_cat.items():
        print(
            f"    {cat:15s}: DocOri={c['do_ok']}/{c['total']} | Ours={c['tl_ok']}/{c['total']}"
        )

    # Pick up to 4 comparison images: prioritize cases where Ours=PASS & DocOri=FAIL, then 1 both-PASS
    wins = [r for r in records if r["tl_correct"] and not r["do_correct"]]
    agrees = [
        r
        for r in records
        if r["tl_correct"] and r["do_correct"] and r["gt"] != "0_degree"
    ]

    chosen = []
    seen_cats = set()
    for r in wins:
        if r["category"] not in seen_cats and len(chosen) < 3:
            chosen.append(r)
            seen_cats.add(r["category"])
    for r in wins:
        if r not in chosen and len(chosen) < 3:
            chosen.append(r)
    for r in agrees:
        if r["category"] not in seen_cats and len(chosen) < 4:
            chosen.append(r)
            break
    if len(chosen) < 4 and agrees:
        for r in agrees:
            if r not in chosen and len(chosen) < 4:
                chosen.append(r)

    comp_files = []
    for idx, r in enumerate(chosen, start=1):
        out_jpg = ASSETS_DIR / f"comparison_{idx}_{r['category']}_{r['gt']}.jpg"
        build_comparison_png(r, out_jpg, tl_ori)
        comp_files.append(out_jpg.name)
        print(f"Saved comparison image: {out_jpg.name}")

    serializable = [{k: v for k, v in r.items() if k != "tl_result"} for r in records]
    summary = {
        "total": n,
        "doc_ori_accuracy_pct": round(do_acc, 1),
        "textline_accuracy_pct": round(tl_acc, 1),
        "doc_ori_mean_ms": round(float(np.mean([r["do_ms"] for r in records])), 2),
        "textline_mean_ms": round(float(np.mean([r["tl_ms"] for r in records])), 2),
        "by_category": dict(by_cat),
        "comparison_images": comp_files,
        "items": serializable,
    }
    (ASSETS_DIR / "benchmark_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
