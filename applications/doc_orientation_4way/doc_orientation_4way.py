#!/usr/bin/env python3
"""
4-Way Document Orientation Classification via Textline-Majority Voting.

Combines PaddleOCR TextDetection + TextLineOrientationClassification
(PP-LCNet_x0_25_textline_ori) + optional TextRecognition quality/script gating
to infer full 4-way document orientation (0°, 90° CW, 180°, 270° CW).

Particularly effective on sparse ID cards on A4 scans, faint photocopies,
and low-contrast documents where whole-image classifiers struggle.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from paddleocr import (
    TextDetection,
    TextLineOrientationClassification,
    TextRecognition,
)

# Clockwise rotation labels and the CCW angle needed to make the image upright.
FIX_CCW_DEGREES = {
    "0_degree": 0,
    "90_degree_cw": 90,
    "180_degree": 180,
    "270_degree_cw": 270,
    "none": 0,
}


@dataclass
class BBoxOrientation:
    idx: int
    poly: list[list[float]]
    det_score: float
    was_vertical: bool
    raw_label: str
    ori_score: float
    orientation_4way: str
    rec_text: str
    rec_score: float
    kept: bool


@dataclass
class DocOrientationResult:
    orientation_4way: str
    fix_rotation_ccw: int
    majority_pct: float
    total_bboxes: int
    kept_bboxes: int
    counts_4way: dict[str, int]
    used_fallback: bool
    elapsed_ms: float
    bboxes: list[BBoxOrientation]

    def to_dict(self, include_bboxes: bool = False) -> dict[str, Any]:
        d = {
            "orientation_4way": self.orientation_4way,
            "fix_rotation_ccw": self.fix_rotation_ccw,
            "majority_pct": self.majority_pct,
            "total_bboxes": self.total_bboxes,
            "kept_bboxes": self.kept_bboxes,
            "counts_4way": self.counts_4way,
            "used_fallback": self.used_fallback,
            "elapsed_ms": self.elapsed_ms,
        }
        if include_bboxes:
            d["bboxes"] = [asdict(b) for b in self.bboxes]
        return d


def get_rotate_crop_image(
    img: np.ndarray, poly: Sequence[Sequence[float]], vertical_aspect_ratio: float = 1.5
) -> tuple[np.ndarray, bool]:
    """Perspective-crop a 4-point polygon; rotate 90° CCW if tall (vertical text line)."""
    points = np.array(poly, dtype=np.float32)
    crop_w = int(
        round(
            max(
                np.linalg.norm(points[0] - points[1]),
                np.linalg.norm(points[2] - points[3]),
            )
        )
    )
    crop_h = int(
        round(
            max(
                np.linalg.norm(points[0] - points[3]),
                np.linalg.norm(points[1] - points[2]),
            )
        )
    )
    crop_w = max(crop_w, 1)
    crop_h = max(crop_h, 1)

    pts_dst = np.float32([[0, 0], [crop_w, 0], [crop_w, crop_h], [0, crop_h]])
    M = cv2.getPerspectiveTransform(points, pts_dst)
    dst_img = cv2.warpPerspective(
        img,
        M,
        (crop_w, crop_h),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    was_vertical = False
    if dst_img.shape[0] * 1.0 / max(dst_img.shape[1], 1) >= vertical_aspect_ratio:
        dst_img = np.rot90(dst_img)
        was_vertical = True
    return dst_img, was_vertical


def infer_4way_orientation(raw_label: str, was_vertical: bool) -> str:
    """Map 2-class textline orientation + box aspect to 4-way document orientation."""
    if not was_vertical:
        return "0_degree" if raw_label == "0_degree" else "180_degree"
    return "90_degree_cw" if raw_label == "0_degree" else "270_degree_cw"


def passes_text_gate(
    rec_text: str,
    rec_score: float,
    ori_score: float,
    min_ori_score: float = 0.85,
    min_rec_score: float = 0.75,
    ascii_only: bool = False,
    use_rec: bool = True,
) -> bool:
    """Filter noisy/non-readable text lines before orientation voting."""
    if ori_score < min_ori_score:
        return False
    if not use_rec:
        return True

    non_ws = [c for c in rec_text if not c.isspace()]
    if not non_ws or rec_score < min_rec_score:
        return False

    if ascii_only:
        ascii_ratio = sum(1 for c in non_ws if 32 <= ord(c) < 127) / len(non_ws)
        alnum_count = sum(1 for c in non_ws if c.isascii() and c.isalnum())
        letter_count = sum(1 for c in non_ws if c.isascii() and c.isalpha())
        return (
            ascii_ratio >= 0.90
            and alnum_count >= 3
            and (letter_count >= 1 or alnum_count >= 4)
        )

    return len(non_ws) >= 2


class TextlineMajorityDocOrientation:
    """4-way document orientation classifier based on textline-majority voting."""

    def __init__(
        self,
        det_model: str | None = None,
        ori_model: str = "PP-LCNet_x0_25_textline_ori",
        rec_model: str | None = "en_PP-OCRv5_mobile_rec",
        device: str = "gpu:0",
        enable_mkldnn: bool = False,
        max_crops: int = 25,
        min_ori_score: float = 0.85,
        min_rec_score: float = 0.75,
        ascii_only: bool = False,
    ):
        self.max_crops = max_crops
        self.min_ori_score = min_ori_score
        self.min_rec_score = min_rec_score
        self.ascii_only = ascii_only

        det_kwargs: dict[str, Any] = {"device": device, "enable_mkldnn": enable_mkldnn}
        if det_model:
            det_kwargs["model_name"] = det_model
        self.det = TextDetection(**det_kwargs)

        self.ori = TextLineOrientationClassification(
            model_name=ori_model,
            device=device,
            enable_mkldnn=enable_mkldnn,
        )

        self.rec = (
            TextRecognition(
                model_name=rec_model,
                device=device,
                enable_mkldnn=enable_mkldnn,
            )
            if rec_model
            else None
        )

    @staticmethod
    def _load_image(image_or_path: str | Path | np.ndarray) -> np.ndarray:
        if isinstance(image_or_path, np.ndarray):
            return image_or_path
        img = cv2.imread(str(image_or_path))
        if img is None:
            raise FileNotFoundError(f"Failed to read image: {image_or_path}")
        return img

    def predict(
        self,
        image_or_path: str | Path | np.ndarray,
        ori_batch: int = 64,
        rec_batch: int = 64,
    ) -> DocOrientationResult:
        return self.predict_batch(
            [image_or_path], det_batch=1, ori_batch=ori_batch, rec_batch=rec_batch
        )[0]

    def predict_batch(
        self,
        images: Sequence[str | Path | np.ndarray],
        det_batch: int = 16,
        ori_batch: int = 128,
        rec_batch: int = 128,
    ) -> list[DocOrientationResult]:
        if not images:
            return []

        t0 = time.perf_counter()
        loaded_imgs = [self._load_image(x) for x in images]

        # Group by (H, W) so PaddleX TextDetection ToBatch np.stack succeeds without padding.
        det_outs: list[Any] = [None] * len(loaded_imgs)
        shape_groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, im in enumerate(loaded_imgs):
            shape_groups[(im.shape[0], im.shape[1])].append(idx)

        for idxs in shape_groups.values():
            for start in range(0, len(idxs), det_batch):
                chunk_idxs = idxs[start : start + det_batch]
                sub_imgs = [loaded_imgs[i] for i in chunk_idxs]
                try:
                    sub_outs = self.det.predict(sub_imgs, batch_size=len(sub_imgs))
                except ValueError:
                    sub_outs = [
                        self.det.predict([im], batch_size=1)[0] for im in sub_imgs
                    ]
                for i, out in zip(chunk_idxs, sub_outs):
                    det_outs[i] = out

        all_crops: list[np.ndarray] = []
        all_meta: list[tuple[int, int, list[list[float]], float, bool]] = []
        total_bboxes_per_img: list[int] = []

        for img_idx, (im, d_out) in enumerate(zip(loaded_imgs, det_outs)):
            d_res = d_out.json.get("res", {})
            polys = d_res.get("dt_polys", [])
            scores = d_res.get("dt_scores", [])
            total_bboxes_per_img.append(len(polys))

            if len(polys) > self.max_crops:
                order = np.argsort(scores)[::-1][: self.max_crops]
                polys = [polys[k] for k in order]
                scores = [scores[k] for k in order]

            for b_idx, (poly, det_score) in enumerate(zip(polys, scores)):
                crop, was_vert = get_rotate_crop_image(im, poly)
                all_crops.append(crop)
                all_meta.append((img_idx, b_idx, poly, float(det_score), was_vert))

        ori_labels: list[str] = []
        ori_scores: list[float] = []
        oriented_crops: list[np.ndarray] = []

        if all_crops:
            ori_outs = self.ori.predict(all_crops, batch_size=ori_batch)
            for crop, o_res in zip(all_crops, ori_outs):
                r_dict = o_res.json.get("res", {})
                lbl = (r_dict.get("label_names") or ["unknown"])[0]
                scr = float((r_dict.get("scores") or [0.0])[0])
                ori_labels.append(lbl)
                ori_scores.append(scr)
                oriented_crops.append(
                    cv2.rotate(crop, cv2.ROTATE_180) if lbl == "180_degree" else crop
                )

            if self.rec is not None:
                rec_outs = self.rec.predict(oriented_crops, batch_size=rec_batch)
            else:
                rec_outs = [None] * len(oriented_crops)
        else:
            rec_outs = []

        bboxes_per_img: list[list[BBoxOrientation]] = [[] for _ in loaded_imgs]
        for j, (img_idx, b_idx, poly, det_score, was_vert) in enumerate(all_meta):
            raw_lbl = ori_labels[j]
            ori_scr = ori_scores[j]
            if rec_outs[j] is not None:
                r_dict = rec_outs[j].json.get("res", {})
                rec_text = str(r_dict.get("rec_text", "")).strip()
                rec_scr = float(r_dict.get("rec_score", 0.0))
            else:
                rec_text, rec_scr = "", 1.0

            way4 = infer_4way_orientation(raw_lbl, was_vert)
            kept = passes_text_gate(
                rec_text=rec_text,
                rec_score=rec_scr,
                ori_score=ori_scr,
                min_ori_score=self.min_ori_score,
                min_rec_score=self.min_rec_score,
                ascii_only=self.ascii_only,
                use_rec=self.rec is not None,
            )
            bboxes_per_img[img_idx].append(
                BBoxOrientation(
                    idx=b_idx,
                    poly=poly,
                    det_score=round(det_score, 4),
                    was_vertical=was_vert,
                    raw_label=raw_lbl,
                    ori_score=round(ori_scr, 4),
                    orientation_4way=way4,
                    rec_text=rec_text,
                    rec_score=round(rec_scr, 4),
                    kept=kept,
                )
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_img_ms = round(total_ms / len(loaded_imgs), 2)

        results: list[DocOrientationResult] = []
        for total_bb, bb_list in zip(total_bboxes_per_img, bboxes_per_img):
            kept_list = [b for b in bb_list if b.kept]
            used_fallback = False
            pool = kept_list
            if not pool and bb_list:
                pool = bb_list
                used_fallback = True

            if not pool:
                results.append(
                    DocOrientationResult(
                        orientation_4way="none",
                        fix_rotation_ccw=0,
                        majority_pct=0.0,
                        total_bboxes=total_bb,
                        kept_bboxes=0,
                        counts_4way={},
                        used_fallback=True,
                        elapsed_ms=per_img_ms,
                        bboxes=bb_list,
                    )
                )
                continue

            counts = Counter(b.orientation_4way for b in pool)
            conf_sums: dict[str, float] = defaultdict(float)
            for b in pool:
                conf_sums[b.orientation_4way] += b.ori_score

            # Tie-break by confidence sum.
            maj_ori = max(counts.keys(), key=lambda k: (counts[k], conf_sums[k]))
            maj_pct = round(counts[maj_ori] / len(pool) * 100.0, 1)

            results.append(
                DocOrientationResult(
                    orientation_4way=maj_ori,
                    fix_rotation_ccw=FIX_CCW_DEGREES.get(maj_ori, 0),
                    majority_pct=maj_pct,
                    total_bboxes=total_bb,
                    kept_bboxes=len(kept_list),
                    counts_4way=dict(counts),
                    used_fallback=used_fallback,
                    elapsed_ms=per_img_ms,
                    bboxes=bb_list,
                )
            )

        return results

    @staticmethod
    def rotate_upright(
        img: np.ndarray,
        result: DocOrientationResult,
        min_kept: int = 2,
        min_majority_pct: float = 60.0,
    ) -> tuple[np.ndarray, bool]:
        """Rotate image upright if prediction passes safety gate; returns (img, rotated)."""
        if result.orientation_4way in {"0_degree", "none"} or result.used_fallback:
            return img, False

        kept_maj = [
            b
            for b in result.bboxes
            if b.kept and b.orientation_4way == result.orientation_4way
        ]
        passes = (
            result.kept_bboxes >= min_kept and result.majority_pct >= min_majority_pct
        ) or (
            result.kept_bboxes == 1
            and kept_maj
            and kept_maj[0].rec_score >= 0.90
            and kept_maj[0].ori_score >= 0.95
        )
        if not passes:
            return img, False

        if result.orientation_4way == "90_degree_cw":
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), True
        if result.orientation_4way == "180_degree":
            return cv2.rotate(img, cv2.ROTATE_180), True
        if result.orientation_4way == "270_degree_cw":
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), True
        return img, False

    @staticmethod
    def draw_visualization(img: np.ndarray, result: DocOrientationResult) -> np.ndarray:
        """Draw detected textlines: green=0° kept, red=180° kept, gray=filtered out."""
        vis = img.copy()
        for b in result.bboxes:
            pts = np.array(b.poly, dtype=np.int32).reshape(-1, 1, 2)
            if not b.kept:
                color = (160, 160, 160)
            elif b.raw_label == "0_degree":
                color = (0, 200, 0)
            else:
                color = (0, 0, 230)
            cv2.polylines(vis, [pts], isClosed=True, color=color, thickness=2)
            tx, ty = int(b.poly[0][0]), max(14, int(b.poly[0][1]) - 3)
            tag = f"{b.idx}:{b.orientation_4way.replace('_degree', 'd')}{'' if b.kept else '[X]'}"
            cv2.putText(
                vis,
                tag,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )
        return vis


def main():
    parser = argparse.ArgumentParser(
        description="4-Way Document Orientation Classification via Textline-Majority Voting"
    )
    parser.add_argument("input", help="Path to an image file or directory of images")
    parser.add_argument(
        "--device", default="gpu:0", help="Paddle device (e.g. gpu:0 or cpu)"
    )
    parser.add_argument(
        "--ascii-only",
        action="store_true",
        help="Filter for English/ASCII text lines only",
    )
    parser.add_argument(
        "--no-rec",
        action="store_true",
        help="Disable TextRecognition gate (confidence-only)",
    )
    parser.add_argument(
        "--output-dir", default="./output_doc_ori_4way", help="Output directory"
    )
    parser.add_argument(
        "--save-vis", action="store_true", help="Save bbox overlay visualizations"
    )
    parser.add_argument(
        "--save-rotated", action="store_true", help="Save auto-rotated upright images"
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    if in_path.is_dir():
        img_paths = sorted(
            p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
    else:
        img_paths = [in_path]

    clf = TextlineMajorityDocOrientation(
        device=args.device,
        rec_model=None if args.no_rec else "en_PP-OCRv5_mobile_rec",
        ascii_only=args.ascii_only,
    )
    results = clf.predict_batch(img_paths)

    out_dir = Path(args.output_dir)
    if args.save_vis or args.save_rotated:
        out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for p, res in zip(img_paths, results):
        print(
            f"{p.name:40s} | ori={res.orientation_4way:13s} ({res.majority_pct:5.1f}%) | "
            f"kept={res.kept_bboxes}/{res.total_bboxes} | fb={res.used_fallback} | {res.elapsed_ms:.1f}ms"
        )
        summary.append({"file": str(p), **res.to_dict()})

        if args.save_vis or args.save_rotated:
            im = cv2.imread(str(p))
            if args.save_vis:
                cv2.imwrite(
                    str(out_dir / f"{p.stem}_vis.png"), clf.draw_visualization(im, res)
                )
            if args.save_rotated:
                rot_im, _ = clf.rotate_upright(im, res)
                cv2.imwrite(str(out_dir / f"{p.stem}_upright.png"), rot_im)

    if args.save_vis or args.save_rotated:
        (out_dir / "results.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
