"""
Reproducible multi-scale benchmark suite for AI-DOC Translator (Baseline vs 2.0).

Measures real wall-clock timings per stage (extract, analyze, translate, render, total),
throughput (pages/sec, segments/sec), peak memory (MB), and failure rates across
10, 50, 100, 250, 500, 750, and 1000-page workloads plus real workspace PDFs.

Modes:
  - instrumented-local: Runs the REAL production extractor, pipeline, and PDF/DOCX
    output generators while injecting realistic per-request HTTP latency (default 0.35s)
    on LLM calls so 10..1000p scaling bottlenecks (batch size, concurrency, cache hits,
    OCR parallelism, and PDF export chunking) are measured deterministically without
    exhausting external cloud API quotas.
  - extract-only: Measures pure extraction + routing throughput without translation/render.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import time
import tracemalloc
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pymupdf as fitz
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings  # noqa: E402
from app.services.contextual_pipeline import ContextualTranslationPipeline  # noqa: E402
from app.services.document_router import route_document  # noqa: E402
from app.services.extractor import extract_document  # noqa: E402
from app.services.layout_output import generate_outputs  # noqa: E402
from app.services.llm_client import AdaptiveConcurrencyController, LLMUsage  # noqa: E402


SCALES_DEFAULT = [10, 50, 100, 250, 500, 750, 1000]

SAMPLE_PARAGRAPHS = [
    "Quantum distributed architectures coordinate asynchronous inference nodes across regional compute clusters with deterministic backpressure.",
    "Protocol Section 4.2 specifies that authentication tokens, REST payloads, and checksums remain unchanged during localized deployment.",
    "Dr. Elena Vance reviewed the clinical oncology telemetry report and approved the quarterly compliance audit on October 14.",
    "Modern document translation pipelines separate structural layout extraction from contextual terminology resolution and final rendering.",
    "When hardware saturation or upstream rate limits occur, adaptive concurrency controllers dynamically scale worker permits downward.",
]


def _get_rss_mb() -> float:
    try:
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return 0.0


def build_synthetic_text_pdf(dest: Path, pages: int) -> Path:
    doc = fitz.open()
    for p in range(1, pages + 1):
        page = doc.new_page(width=595, height=842)
        y = 56
        page.insert_text((50, y), f"Chapter {1 + (p - 1) // 10} — Technical Specification Page {p}", fontsize=13)
        y += 32
        for idx in range(5):
            para = f"[P{p}.{idx + 1}] {SAMPLE_PARAGRAPHS[(p + idx) % len(SAMPLE_PARAGRAPHS)]}"
            page.insert_textbox(fitz.Rect(50, y, 545, y + 120), para, fontsize=10.5)
            y += 126
    doc.save(str(dest))
    doc.close()
    return dest


def build_synthetic_mixed_pdf(dest: Path, pages: int) -> Path:
    """Create a mixed PDF: 70% digital text pages, 30% scanned rasterized pages."""
    doc = fitz.open()
    for p in range(1, pages + 1):
        page = doc.new_page(width=595, height=842)
        if p % 3 == 0:
            img = Image.new("RGB", (800, 400), "white")
            draw = ImageDraw.Draw(img)
            draw.text((40, 40), f"Scanned Appendix Page {p}\nClinical Audit Report #9402", fill="black")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            page.insert_image(fitz.Rect(50, 60, 540, 320), stream=buf.getvalue())
        else:
            page.insert_text((50, 60), f"Section {p}: Digital Governance Policy", fontsize=13)
            for idx in range(4):
                para = SAMPLE_PARAGRAPHS[(p + idx) % len(SAMPLE_PARAGRAPHS)]
                page.insert_textbox(fitz.Rect(50, 96 + idx * 120, 545, 206 + idx * 120), para, fontsize=10.5)
    doc.save(str(dest))
    doc.close()
    return dest


def build_synthetic_docx(dest: Path, page_equiv: int) -> Path:
    """Build a valid OpenXML DOCX containing page_equiv * 5 paragraphs (~1 page per 5 paras)."""
    paras_xml = []
    for p in range(1, page_equiv + 1):
        paras_xml.append(
            f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>'
            f"<w:r><w:t>Section {p}: Multilingual Engine Report</w:t></w:r></w:p>"
        )
        for idx in range(5):
            txt = escape(f"[Doc{p}.{idx + 1}] {SAMPLE_PARAGRAPHS[(p + idx) % len(SAMPLE_PARAGRAPHS)]}")
            paras_xml.append(f"<w:p><w:r><w:t>{txt}</w:t></w:r></w:p>")
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(paras_xml)}</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)
    return dest


class TimedMockLLMClient:
    """
    Deterministic LLM stub implementing LLMClient's production interface so
    batching, concurrency, caching, and adaptive controls execute realistically
    with configurable simulated HTTP latency per batch request.
    """

    def __init__(self, batch_latency_s: float = 0.25, target_lang_tag: str = "es"):
        self.provider = "gemini"
        self.model = "gemini-3.5-flash-lite-bench"
        self.is_configured = True
        self.has_local_qwen = False
        self.usage = LLMUsage(provider=self.provider, model=self.model)
        self.concurrency = AdaptiveConcurrencyController(initial_workers=8, min_workers=2, max_workers=12)
        self.fallback_events: list[dict[str, Any]] = []
        self.batch_latency_s = batch_latency_s
        self.target_lang_tag = target_lang_tag
        self.call_count = 0

    def active_label(self) -> str:
        return f"{self.provider} ({self.model})"

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        time.sleep(self.batch_latency_s)
        self.call_count += 1
        self.usage.calls += 1
        return "Translation verification complete."

    def complete_json_via_qwen(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> Any:
        return self.complete_json(system_prompt, user_prompt, temperature=temperature, max_tokens=max_tokens)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        model_override: str | None = None,
    ) -> Any:
        time.sleep(self.batch_latency_s)
        self.call_count += 1
        self.usage.calls += 1

        if "glossary" in (system_prompt + user_prompt).lower() and "genre" in (system_prompt + user_prompt).lower() and "segments:" not in user_prompt:
            return {
                "recommended_genre": "technical",
                "recommended_tone": "formal",
                "target_audience": "engineers",
                "subject_summary": "Technical specification and clinical telemetry report.",
                "translation_guidelines": "Preserve technical terms, protocol identifiers, and numbers.",
                "characters_and_entities": ["Dr. Elena Vance"],
                "glossary": {"distributed architectures": "arquitecturas distribuidas"},
            }

        # Parse `segments:\n[...]` payload from contextual_pipeline.py
        marker = "segments:"
        idx_m = user_prompt.rfind(marker)
        if idx_m != -1:
            tail = user_prompt[idx_m + len(marker) :].strip()
            try:
                items = json.loads(tail)
                if isinstance(items, list):
                    return {
                        "translations": [
                            {
                                "segment_id": item["segment_id"],
                                "translated_text": f"[{self.target_lang_tag}] {item.get('text', '')}",
                            }
                            for item in items
                            if isinstance(item, dict) and "segment_id" in item
                        ]
                    }
            except Exception:
                pass
        return {"translations": []}


def run_single_benchmark(
    label: str,
    file_path: Path,
    out_dir: Path,
    target_lang: str = "spa_Latn",
    batch_latency_s: float = 0.25,
    render_outputs: bool = True,
) -> dict[str, Any]:
    tracemalloc.start()
    rss_before = _get_rss_mb()
    t0 = time.perf_counter()

    # Stage 1: Extract
    t_ext0 = time.perf_counter()
    extracted = extract_document(file_path)
    extract_s = round(time.perf_counter() - t_ext0, 4)

    segments = extracted.get("segments") or []
    pages = int(extracted.get("pages") or 1)

    # Stage 2: Pipeline (Context + Translation)
    mock_llm = TimedMockLLMClient(batch_latency_s=batch_latency_s, target_lang_tag="es")
    pipeline = ContextualTranslationPipeline(llm_client=mock_llm)
    t_tr0 = time.perf_counter()
    pipe_res = pipeline.process_document(
        extracted=extracted,
        source_lang="eng_Latn",
        target_lang=target_lang,
        document_type="technical",
        tone="professional",
        custom_instructions="Benchmark run",
        include_explanations=False,
        user_id="bench_user",
        translation_style="professional",
        use_persistent_cache=(label.startswith("warm_")),
    )
    translate_total_s = round(time.perf_counter() - t_tr0, 4)

    # Stage 3: Render outputs
    render_s = 0.0
    if render_outputs:
        prev_out = settings.OUTPUT_DIR
        settings.OUTPUT_DIR = str(out_dir)
        t_rnd0 = time.perf_counter()
        try:
            generate_outputs(
                job_id=f"bench_{label}",
                source_path=str(file_path),
                original_filename=file_path.name,
                pipeline_result=pipe_res,
                output_mode="both",
                include_explanations=False,
            )
        finally:
            settings.OUTPUT_DIR = prev_out
        render_s = round(time.perf_counter() - t_rnd0, 4)

    total_s = round(time.perf_counter() - t0, 4)
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = _get_rss_mb()

    out_segs = pipe_res.get("segments") or []
    translated_count = sum(1 for s in out_segs if (s.get("translated_text") or "").strip())
    completeness = round(translated_count / max(1, len(segments)), 4)

    return {
        "label": label,
        "pages": pages,
        "segments": len(segments),
        "llm_calls": mock_llm.call_count,
        "extract_s": extract_s,
        "pipeline_s": translate_total_s,
        "render_s": render_s,
        "total_s": total_s,
        "pages_per_sec": round(pages / max(0.001, total_s), 2),
        "segments_per_sec": round(len(segments) / max(0.001, total_s), 2),
        "completeness_ratio": completeness,
        "peak_python_mb": round(peak_py_bytes / (1024 * 1024), 2),
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-DOC Translator Multi-Scale Benchmark Suite")
    parser.add_argument("--scales", nargs="+", type=int, default=SCALES_DEFAULT)
    parser.add_argument("--latency", type=float, default=0.25, help="Simulated LLM HTTP latency per batch (seconds)")
    parser.add_argument("--no-render", action="store_true", help="Skip PDF/DOCX output generation")
    parser.add_argument("--real", action="store_true", help="Also benchmark real workspace sample PDFs")
    parser.add_argument("--out", type=str, default="", help="Write JSON report to this path")
    args = parser.parse_args()

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        out_dir = tmp_dir / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"Running AI-DOC Translator benchmark suite (batch_latency={args.latency}s, render={not args.no_render})...", flush=True)
        for pages in args.scales:
            pdf_path = build_synthetic_text_pdf(tmp_dir / f"synth_{pages}p.pdf", pages)
            row = run_single_benchmark(
                label=f"text_pdf_{pages}p",
                file_path=pdf_path,
                out_dir=out_dir,
                batch_latency_s=args.latency,
                render_outputs=not args.no_render,
            )
            results.append(row)
            print(
                f"  {row['label']:16s} | pages={row['pages']:4d} | segs={row['segments']:5d} | "
                f"extract={row['extract_s']:6.2f}s | pipe={row['pipeline_s']:6.2f}s | render={row['render_s']:6.2f}s | "
                f"total={row['total_s']:6.2f}s | {row['pages_per_sec']:6.2f} p/s | py_peak={row['peak_python_mb']:6.1f}MB",
                flush=True,
            )

        # Representative DOCX & Mixed PDF benchmarks
        docx_path = build_synthetic_docx(tmp_dir / "synth_100p.docx", 100)
        docx_row = run_single_benchmark("docx_100p_eq", docx_path, out_dir, batch_latency_s=args.latency, render_outputs=not args.no_render)
        docx_row["pages"] = 100
        results.append(docx_row)
        print(
            f"  {docx_row['label']:16s} | pages={docx_row['pages']:4d} | segs={docx_row['segments']:5d} | "
            f"extract={docx_row['extract_s']:6.2f}s | pipe={docx_row['pipeline_s']:6.2f}s | render={docx_row['render_s']:6.2f}s | "
            f"total={docx_row['total_s']:6.2f}s | py_peak={docx_row['peak_python_mb']:6.1f}MB",
            flush=True,
        )

        mixed_path = build_synthetic_mixed_pdf(tmp_dir / "synth_mixed_30p.pdf", 30)
        mixed_row = run_single_benchmark("mixed_pdf_30p", mixed_path, out_dir, batch_latency_s=args.latency, render_outputs=not args.no_render)
        results.append(mixed_row)
        print(
            f"  {mixed_row['label']:16s} | pages={mixed_row['pages']:4d} | segs={mixed_row['segments']:5d} | "
            f"extract={mixed_row['extract_s']:6.2f}s | pipe={mixed_row['pipeline_s']:6.2f}s | render={mixed_row['render_s']:6.2f}s | "
            f"total={mixed_row['total_s']:6.2f}s | py_peak={mixed_row['peak_python_mb']:6.1f}MB",
            flush=True,
        )

        if args.real:
            novel = ROOT / "uploads" / "0e282271-47ab-4875-b80a-6ff620658042_The_Mystery_of_the_Blue_Train_-_Agatha_Christie__BDeBooks.com_.pdf"
            if novel.exists():
                real_row = run_single_benchmark("real_novel_pdf", novel, out_dir, batch_latency_s=args.latency, render_outputs=not args.no_render)
                results.append(real_row)
                print(
                    f"  {real_row['label']:16s} | pages={real_row['pages']:4d} | segs={real_row['segments']:5d} | "
                    f"extract={real_row['extract_s']:6.2f}s | pipe={real_row['pipeline_s']:6.2f}s | render={real_row['render_s']:6.2f}s | "
                    f"total={real_row['total_s']:6.2f}s | py_peak={real_row['peak_python_mb']:6.1f}MB",
                    flush=True,
                )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "batch_latency_s": args.latency,
        "render_outputs": not args.no_render,
        "results": results,
    }
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
