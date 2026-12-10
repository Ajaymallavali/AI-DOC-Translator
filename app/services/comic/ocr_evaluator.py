"""OCR Evaluation, Dataset Validation & Domain Adaptation Benchmark Metrics (CER, WER, Det F1, Order)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.services.comic.ocr_engine import ComicOCREngine


@dataclass
class OCREvalSample:
    page_id: str
    image_path: str
    split: str = "test"  # train | val | test (split strictly by page/volume to avoid leakage)
    regions: list[dict[str, Any]] = field(default_factory=list)


def levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = "".join((reference or "").split())
    hyp = "".join((hypothesis or "").split())
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(levenshtein_distance(ref, hyp) / len(ref), 4)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_w = (reference or "").split()
    hyp_w = (hypothesis or "").split()
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    return round(levenshtein_distance(ref_w, hyp_w) / len(ref_w), 4)


def _iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, aa + ab - inter)


def load_ocr_eval_dataset(manifest_path: str | Path) -> list[OCREvalSample]:
    """Load JSONL dataset manifest ensuring page-level split integrity (no train/val/test leakage)."""
    p = Path(manifest_path)
    samples: list[OCREvalSample] = []
    seen_pages_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sample = OCREvalSample(
            page_id=str(row["page_id"]),
            image_path=str(row["image_path"]),
            split=str(row.get("split") or "test"),
            regions=list(row.get("regions") or []),
        )
        for other_split, ids in seen_pages_by_split.items():
            if other_split != sample.split and sample.page_id in ids:
                raise ValueError(f"Page-level dataset leakage detected for page_id={sample.page_id}")
        seen_pages_by_split.setdefault(sample.split, set()).add(sample.page_id)
        samples.append(sample)
    return samples


def evaluate_ocr_predictions(
    samples: list[OCREvalSample],
    predictions_by_page: dict[str, list[dict[str, Any]]],
    iou_threshold: float = 0.45,
) -> dict[str, Any]:
    """Compute real CER, WER, Detection P/R/F1, Region Classification Acc, and Reading-Order Accuracy."""
    total_gt = 0
    total_pred = 0
    matched = 0
    cls_correct = 0
    cer_sum = 0.0
    wer_sum = 0.0
    order_pairs_ok = 0
    order_pairs_total = 0

    for sample in samples:
        gt_regs = sample.regions
        pred_regs = predictions_by_page.get(sample.page_id, [])
        total_gt += len(gt_regs)
        total_pred += len(pred_regs)

        used_pred: set[int] = set()
        gt_to_pred_order: list[tuple[int, int]] = []
        for gt in gt_regs:
            gt_box = gt.get("bounding_box") or gt.get("bbox")
            if not gt_box or len(gt_box) != 4:
                continue
            best_i = None
            best_iou = 0.0
            for pi, pr in enumerate(pred_regs):
                if pi in used_pred:
                    continue
                p_box = pr.get("bounding_box") or pr.get("bbox")
                if not p_box or len(p_box) != 4:
                    continue
                score = _iou(gt_box, p_box)
                if score >= iou_threshold and score > best_iou:
                    best_iou = score
                    best_i = pi
            if best_i is not None:
                used_pred.add(best_i)
                matched += 1
                pr = pred_regs[best_i]
                ref_txt = str(gt.get("transcription") or gt.get("original_text") or "")
                hyp_txt = str(pr.get("text") or pr.get("original_text") or "")
                cer_sum += compute_cer(ref_txt, hyp_txt)
                wer_sum += compute_wer(ref_txt, hyp_txt)
                if str(gt.get("region_type") or "") == str(pr.get("region_type") or ""):
                    cls_correct += 1
                gt_to_pred_order.append(
                    (int(gt.get("reading_order") or 0), int(pr.get("reading_order") or best_i + 1))
                )

        # Pairwise reading-order concordance on matched regions
        for i in range(len(gt_to_pred_order)):
            for j in range(i + 1, len(gt_to_pred_order)):
                order_pairs_total += 1
                g1, p1 = gt_to_pred_order[i]
                g2, p2 = gt_to_pred_order[j]
                if (g1 < g2 and p1 < p2) or (g1 > g2 and p1 > p2) or (g1 == g2):
                    order_pairs_ok += 1

    precision = round(matched / max(1, total_pred), 4) if total_pred else 0.0
    recall = round(matched / max(1, total_gt), 4) if total_gt else 0.0
    f1 = round((2 * precision * recall) / max(1e-9, precision + recall), 4) if (precision + recall) > 0 else 0.0
    return {
        "pages_evaluated": len(samples),
        "total_gt_regions": total_gt,
        "total_predicted_regions": total_pred,
        "matched_regions": matched,
        "detection_precision": precision,
        "detection_recall": recall,
        "detection_f1": f1,
        "mean_cer": round(cer_sum / max(1, matched), 4) if matched else 1.0,
        "mean_wer": round(wer_sum / max(1, matched), 4) if matched else 1.0,
        "region_classification_accuracy": round(cls_correct / max(1, matched), 4) if matched else 0.0,
        "reading_order_accuracy": round(order_pairs_ok / max(1, order_pairs_total), 4) if order_pairs_total else 1.0,
    }


def benchmark_ocr_engine(
    samples: list[OCREvalSample],
    source_lang: str | None = None,
    high_accuracy: bool = False,
    ocr_engine: ComicOCREngine | None = None,
) -> dict[str, Any]:
    """Run real ComicOCREngine across evaluation manifest and compute exact metrics."""
    from PIL import Image

    engine = ocr_engine or ComicOCREngine()
    preds: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        img_p = Path(sample.image_path)
        if not img_p.exists():
            preds[sample.page_id] = []
            continue
        with Image.open(img_p) as im:
            w, h = im.size
        raw = engine.extract_page_regions(
            image_path=img_p,
            page_number=1,
            pdf_width=float(w),
            pdf_height=float(h),
            source_lang=source_lang,
            high_accuracy=high_accuracy,
        )
        for idx, r in enumerate(raw):
            r["reading_order"] = idx + 1
        preds[sample.page_id] = raw

    return evaluate_ocr_predictions(samples, preds)
