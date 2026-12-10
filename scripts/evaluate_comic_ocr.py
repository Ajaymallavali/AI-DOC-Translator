"""CLI script to benchmark configured Comic OCR providers against a JSONL annotated manifest."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.services.comic.ocr_engine import get_ocr_capabilities
from app.services.comic.ocr_evaluator import benchmark_ocr_engine, load_ocr_eval_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI-DOC Comic OCR adapters against ground-truth JSONL.")
    parser.add_argument("--manifest", required=False, help="Path to JSONL evaluation manifest.")
    parser.add_argument("--source-lang", default="auto", help="Source language hint (e.g. jpn_Jpan, eng_Latn).")
    parser.add_argument("--high-accuracy", action="store_true", help="Enable high-accuracy crop/DPI OCR mode.")
    args = parser.parse_args()

    print("=== Configured OCR Provider Capabilities ===")
    for cap in get_ocr_capabilities():
        print(f"- {cap.provider:12s} | installed={cap.installed} | vertical_jpn={cap.supports_vertical_jpn} | conf={cap.reports_confidence} | {cap.notes}")

    if args.manifest:
        samples = load_ocr_eval_dataset(Path(args.manifest))
        metrics = benchmark_ocr_engine(samples, source_lang=args.source_lang, high_accuracy=args.high_accuracy)
        print("\n=== Benchmark Metrics ===")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
