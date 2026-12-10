"""End-to-End Page-by-Page Comic/Manga Translation & PDF Reconstruction Pipeline."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from app.core.config import settings
from app.models.comic_schemas import ComicPanel, ComicRegion, DocumentClassification
from app.services.comic.contextual_translator import ComicContextualTranslator
from app.services.comic.layout_reconstructor import reconstruct_comic_page
from app.services.comic.ocr_engine import ComicOCREngine
from app.services.comic.page_renderer import crop_pdf_region_image, get_doc_cache_dir, render_pdf_page_image
from app.services.comic.panel_detector import detect_comic_panels
from app.services.comic.quality_checker import evaluate_comic_quality
from app.services.comic.reading_order import reconstruct_page_reading_order, resolve_reading_direction
from app.services.comic.region_classifier import deduplicate_and_classify_regions
from app.services.languages import get_language_name, resolve_language_code
from app.services.layout_output import _generate_clean_pdf, _generate_docx, _generate_txt
from app.services.llm_client import LLMClient

logger = logging.getLogger(__name__)


class ComicTranslationPipeline:
    """Orchestrates comic classification, OCR, reading order, translation, image reconstruction, QA, and PDF exports."""

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm = llm_client or LLMClient()
        self.ocr = ComicOCREngine(llm_client=self.llm)
        self.translator = ComicContextualTranslator(llm_client=self.llm)

    @staticmethod
    def state_path(job_id: str) -> Path:
        out_dir = Path(settings.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"comic_state_{job_id}.json"

    @classmethod
    def load_state(cls, job_id: str) -> dict[str, Any] | None:
        p = cls.state_path(job_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    @classmethod
    def save_state(cls, job_id: str, state: dict[str, Any]) -> None:
        cls.state_path(job_id).write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

    def process_document(
        self,
        job_id: str,
        file_path: str,
        original_filename: str,
        classification: DocumentClassification,
        source_lang: str,
        target_lang: str,
        tone: str = "auto",
        audience: str = "general",
        include_explanations: bool = False,
        summarize: bool = False,
        custom_instructions: str | None = None,
        comic_options: dict[str, Any] | None = None,
        progress_cb: Callable[[int, str, str], None] | None = None,
        checkpoint_data: dict[str, Any] | None = None,
        checkpoint_cb: Callable[[dict[str, Any]], None] | None = None,
        cancel_cb: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        import pymupdf as fitz

        opts = comic_options or {}
        reading_dir_req = str(opts.get("reading_direction") or "auto")
        ocr_mode = str(opts.get("ocr_mode") or "auto")
        translation_style = str(opts.get("translation_style") or "natural")
        preserve_names = bool(opts.get("preserve_names", True))
        sfx_mode = str(opts.get("sfx_mode") or "replace")
        high_accuracy = ocr_mode == "high_accuracy"
        dpi = int(settings.COMIC_HIGH_ACCURACY_DPI if high_accuracy else settings.COMIC_DEFAULT_DPI)

        cache_dir = get_doc_cache_dir(file_path, job_id=job_id)
        cp = dict(checkpoint_data or {})
        completed_pages: dict[str, dict[str, Any]] = dict(cp.get("comic_pages") or {})

        doc = fitz.open(file_path)
        total_pages = min(len(doc), int(settings.MAX_DOCUMENT_PAGES))
        if total_pages <= 0:
            doc.close()
            raise ValueError("Document contains 0 pages.")

        # Determine initial reading direction & language before iterating
        resolved_src = resolve_language_code(source_lang) if source_lang != "auto" else (
            "jpn_Jpan" if classification.recommended_reading_direction == "rtl" else "auto"
        )
        resolved_tgt = resolve_language_code(target_lang)
        effective_dir = resolve_reading_direction(
            requested_direction=reading_dir_req,
            source_lang=resolved_src,
            detected_texts=[],
        )

        context_profile: dict[str, Any] = dict(
            cp.get("context_profile")
            or {
                "llm_used": bool(self.llm.is_configured),
                "genre": "comic",
                "tone_and_style": tone if tone != "auto" else "expressive & conversational",
                "target_audience": audience,
                "subject_summary": f"Visual comic/manga document ({total_pages} pages, {effective_dir.upper()} reading flow).",
                "characters_and_entities": [],
                "glossary": {},
                "custom_instructions": custom_instructions,
            }
        )

        previous_dialogues: list[str] = list(cp.get("previous_dialogues") or [])
        all_panels: list[ComicPanel] = []
        all_regions: list[ComicRegion] = []
        pages_meta: dict[str, dict[str, Any]] = {}

        try:
            for page_idx in range(total_pages):
                if cancel_cb:
                    cancel_cb()
                page_num = page_idx + 1
                pkey = str(page_num)

                if progress_cb:
                    pct = 10 + int((page_num / max(1, total_pages)) * 76)
                    progress_cb(
                        min(86, pct),
                        "translating",
                        f"Comic OCR, reading order & artwork reconstruction (page {page_num}/{total_pages})",
                    )

                if pkey in completed_pages:
                    saved = completed_pages[pkey]
                    p_panels = [ComicPanel(**p) for p in saved.get("panels", [])]
                    p_regions = [ComicRegion(**r) for r in saved.get("regions", [])]
                    all_panels.extend(p_panels)
                    all_regions.extend(p_regions)
                    pages_meta[pkey] = saved.get("meta", {})
                    continue

                orig_png, px_w, px_h, pdf_w, pdf_h = render_pdf_page_image(
                    file_path, page_num, dpi=dpi, cache_dir=cache_dir, pdf_doc=doc
                )

                raw_regions = self.ocr.extract_page_regions(
                    image_path=orig_png,
                    page_number=page_num,
                    pdf_width=pdf_w,
                    pdf_height=pdf_h,
                    source_lang=resolved_src,
                    high_accuracy=high_accuracy,
                )

                # Update reading direction if auto and sample text reveals Japanese/RTL script
                if reading_dir_req == "auto" and raw_regions:
                    inferred_dir = resolve_reading_direction(
                        "auto", source_lang=resolved_src, detected_texts=[r["text"] for r in raw_regions]
                    )
                    effective_dir = inferred_dir

                panels = detect_comic_panels(
                    image_path=orig_png,
                    page_number=page_num,
                    pdf_width=pdf_w,
                    pdf_height=pdf_h,
                    reading_direction=effective_dir,
                )

                classified = deduplicate_and_classify_regions(
                    raw_regions=raw_regions,
                    image_path=orig_png,
                    pdf_width=pdf_w,
                    pdf_height=pdf_h,
                )

                panels, ordered_regions = reconstruct_page_reading_order(
                    page_number=page_num,
                    panels=panels,
                    classified_regions=classified,
                    reading_direction=effective_dir,
                    confidence_threshold=settings.COMIC_CONFIDENCE_REVIEW_THRESHOLD,
                )

                translated_regions = self.translator.translate_page_regions(
                    regions=ordered_regions,
                    source_lang=resolved_src,
                    target_lang=resolved_tgt,
                    context_profile=context_profile,
                    previous_dialogues=previous_dialogues,
                    translation_style=translation_style,
                    preserve_names=preserve_names,
                    sfx_mode=sfx_mode,
                    custom_instructions=custom_instructions,
                )

                _, trans_png, final_regions = reconstruct_comic_page(
                    orig_image_path=orig_png,
                    cache_dir=cache_dir,
                    page_number=page_num,
                    pdf_width=pdf_w,
                    pdf_height=pdf_h,
                    panels=panels,
                    regions=translated_regions,
                    target_lang=resolved_tgt,
                    inpaint_method=settings.COMIC_INPAINT_METHOD,
                    sfx_mode=sfx_mode,
                )

                for fr in final_regions:
                    if fr.original_text and fr.translated_text:
                        previous_dialogues.append(f"{fr.original_text} => {fr.translated_text}")
                previous_dialogues = previous_dialogues[-10:]

                page_meta = {
                    "page_number": page_num,
                    "width": pdf_w,
                    "height": pdf_h,
                    "px_width": px_w,
                    "px_height": px_h,
                    "dpi": dpi,
                    "orig_image": str(orig_png),
                    "translated_image": str(trans_png),
                    "overlay_image": str(cache_dir / f"ocr_overlay_p{page_num}.png"),
                }
                pages_meta[pkey] = page_meta
                completed_pages[pkey] = {
                    "meta": page_meta,
                    "panels": [p.model_dump() for p in panels],
                    "regions": [r.model_dump() for r in final_regions],
                }
                all_panels.extend(panels)
                all_regions.extend(final_regions)

                if checkpoint_cb and (page_num % max(1, min(5, total_pages)) == 0 or page_num == total_pages):
                    checkpoint_cb(
                        {
                            "context_profile": context_profile,
                            "comic_pages": completed_pages,
                            "previous_dialogues": previous_dialogues,
                        }
                    )
        finally:
            doc.close()

        if cancel_cb:
            cancel_cb()

        if progress_cb:
            progress_cb(89, "refining", "Running comic quality verification & building exports")

        src_final = resolved_src if resolved_src != "auto" else (
            "jpn_Jpan" if any("Japanese" == r.detected_language for r in all_regions) else "eng_Latn"
        )
        qa_report = evaluate_comic_quality(
            job_id=job_id,
            total_pages=total_pages,
            panels=all_panels,
            regions=all_regions,
            source_lang=src_final,
            target_lang=resolved_tgt,
        )

        summary_text = None
        if summarize and all_regions:
            joined_trans = "\n".join(r.translated_text for r in all_regions if r.translated_text)[:8000]
            if self.llm.is_configured and joined_trans:
                try:
                    summary_text = self.llm.complete_text(
                        system_prompt=f"Summarize this translated comic accurately in {get_language_name(resolved_tgt)}.",
                        user_prompt=f"Write a concise story summary in 4-5 sentences:\n\n{joined_trans}",
                        max_tokens=500,
                        temperature=0.2,
                    )
                except Exception:
                    summary_text = None

        segments_compat = [
            {
                "segment_id": r.region_id,
                "page_number": r.page_number,
                "block_index": r.reading_order,
                "text": r.original_text,
                "translated_text": r.translated_text,
                "bbox": r.bounding_box,
                "source": r.ocr_provider,
                "kind": r.region_type,
                "explanation": None,
                "refinement_applied": bool(self.llm.is_configured),
            }
            for r in all_regions
        ]
        pipeline_result = {
            "source_lang": src_final,
            "source_lang_name": get_language_name(src_final),
            "target_lang": resolved_tgt,
            "target_lang_name": get_language_name(resolved_tgt),
            "context_profile": context_profile,
            "glossary": context_profile.get("glossary", {}),
            "segments": segments_compat,
            "translated_text": "\n\n".join(r.translated_text for r in all_regions if r.translated_text),
            "summary": summary_text,
            "usage_stats": {
                **self.llm.usage.to_dict(),
                "translation_engine": "comic-vision-pipeline",
                "llm_refinement_applied": bool(self.llm.is_configured),
                "segments_count": len(all_regions),
                "ocr_pages": list(range(1, total_pages + 1)),
                "extraction_method": "comic-cv-ocr",
                "is_comic": True,
                "reading_direction": effective_dir,
            },
        }

        outputs = self.export_all_variants(
            job_id=job_id,
            file_path=file_path,
            original_filename=original_filename,
            total_pages=total_pages,
            pages_meta=pages_meta,
            regions=all_regions,
            pipeline_result=pipeline_result,
            progress_cb=progress_cb,
        )

        # Persist full editable comic state sidecar cleanly on disk
        state_payload = {
            "job_id": job_id,
            "file_path": file_path,
            "original_filename": original_filename,
            "source_lang": src_final,
            "target_lang": resolved_tgt,
            "reading_direction": effective_dir,
            "total_pages": total_pages,
            "cache_dir": str(cache_dir),
            "classification": classification.model_dump(),
            "comic_options": opts,
            "context_profile": context_profile,
            "pages_meta": pages_meta,
            "panels": [p.model_dump() for p in all_panels],
            "regions": [r.model_dump() for r in all_regions],
            "quality": qa_report.model_dump(),
            "exports": outputs,
        }
        self.save_state(job_id, state_payload)

        pipeline_result["comic_summary"] = {
            "is_comic": True,
            "document_type": classification.document_type,
            "reading_direction": effective_dir,
            "total_pages": total_pages,
            "total_panels": len(all_panels),
            "total_regions": len(all_regions),
            "flagged_regions": qa_report.flagged_regions,
            "exports": outputs,
        }
        pipeline_result["output_files"] = outputs
        return pipeline_result

    def export_all_variants(
        self,
        job_id: str,
        file_path: str,
        original_filename: str,
        total_pages: int,
        pages_meta: dict[str, dict[str, Any]],
        regions: list[ComicRegion],
        pipeline_result: dict[str, Any],
        progress_cb: Callable[[int, str, str], None] | None = None,
    ) -> dict[str, str]:
        """Build Reconstructed Comic PDF, Annotated PDF, Transcript PDF, DOCX, and TXT."""
        import pymupdf as fitz

        out_dir = Path(settings.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)

        reconstructed_name = f"translated_{job_id}.pdf"
        annotated_name = f"translated_{job_id}_annotated.pdf"
        transcript_name = f"translated_{job_id}_transcript.pdf"
        docx_name = f"translated_{job_id}.docx"
        txt_name = f"translated_{job_id}.txt"

        if progress_cb:
            progress_cb(92, "generating_output", "Building Reconstructed Comic PDF")

        # 1. Reconstructed Comic PDF (preserves original dimensions, illustrations & layout)
        rec_doc = fitz.open()
        try:
            for p_num in range(1, total_pages + 1):
                pm = pages_meta.get(str(p_num)) or {}
                w = float(pm.get("width") or 595.0)
                h = float(pm.get("height") or 842.0)
                page = rec_doc.new_page(width=w, height=h)
                img_p = pm.get("translated_image") or pm.get("orig_image")
                if img_p and Path(img_p).exists():
                    page.insert_image(page.rect, filename=str(img_p))
            rec_doc.save(str(out_dir / reconstructed_name), garbage=2, deflate=True)
        finally:
            rec_doc.close()

        if progress_cb:
            progress_cb(95, "generating_output", "Building Annotated & Transcript Comic PDFs")

        # 2. Original PDF + Translation Annotations
        by_page: dict[int, list[ComicRegion]] = {}
        for r in regions:
            by_page.setdefault(r.page_number, []).append(r)

        ann_doc = fitz.open(file_path)
        try:
            for p_idx in range(min(len(ann_doc), total_pages)):
                page = ann_doc[p_idx]
                p_regs = by_page.get(p_idx + 1, [])
                for reg in p_regs:
                    x1, y1 = reg.bounding_box[0], reg.bounding_box[1]
                    try:
                        annot = page.add_text_annot(
                            (x1, y1),
                            f"#{reg.reading_order} [{reg.region_type}]\nOrig: {reg.original_text}\nTrans: {reg.translated_text}",
                        )
                        annot.set_info(title=f"AI-DOC #{reg.reading_order}")
                        annot.update()
                    except Exception:
                        pass
            ann_doc.save(str(out_dir / annotated_name), garbage=2, deflate=True)
        finally:
            ann_doc.close()

        # 3. Clean Comic Script Transcript PDF
        _generate_clean_pdf(
            dest_pdf=out_dir / transcript_name,
            title=f"Comic Script Transcript: {original_filename}",
            pipeline_result=pipeline_result,
            include_explanations=False,
        )

        # 4. DOCX & TXT
        if progress_cb:
            progress_cb(98, "generating_output", "Generating DOCX and TXT comic script files")
        _generate_docx(
            source_path=Path(file_path),
            dest_docx=out_dir / docx_name,
            title=f"Translated: {original_filename}",
            pipeline_result=pipeline_result,
            include_explanations=False,
        )
        _generate_txt(
            dest_txt=out_dir / txt_name,
            pipeline_result=pipeline_result,
            context_profile=pipeline_result.get("context_profile", {}),
            include_explanations=False,
        )

        return {
            "pdf": reconstructed_name,
            "reconstructed_pdf": reconstructed_name,
            "annotated_pdf": annotated_name,
            "transcript_pdf": transcript_name,
            "docx": docx_name,
            "txt": txt_name,
        }

    def rerender_page_from_state(
        self,
        job_id: str,
        page_number: int,
    ) -> dict[str, Any]:
        """Re-render one comic page + refresh quality report & reconstructed PDF after user edits."""
        state = self.load_state(job_id)
        if not state:
            raise FileNotFoundError(f"Comic state for job {job_id} not found.")

        pkey = str(page_number)
        pm = state["pages_meta"].get(pkey)
        if not pm:
            raise ValueError(f"Page {page_number} metadata missing.")

        panels = [ComicPanel(**p) for p in state["panels"] if p["page_number"] == page_number]
        page_regions = [ComicRegion(**r) for r in state["regions"] if r["page_number"] == page_number]
        page_regions.sort(key=lambda r: r.reading_order)

        opts = state.get("comic_options") or {}
        cache_dir = Path(state["cache_dir"])
        _, trans_png, updated_page_regions = reconstruct_comic_page(
            orig_image_path=pm["orig_image"],
            cache_dir=cache_dir,
            page_number=page_number,
            pdf_width=float(pm["width"]),
            pdf_height=float(pm["height"]),
            panels=panels,
            regions=page_regions,
            target_lang=state.get("target_lang"),
            inpaint_method=settings.COMIC_INPAINT_METHOD,
            sfx_mode=str(opts.get("sfx_mode") or "replace"),
        )
        pm["translated_image"] = str(trans_png)

        # Merge updated page regions back cleanly
        other_regions = [ComicRegion(**r) for r in state["regions"] if r["page_number"] != page_number]
        all_regions = sorted(
            other_regions + updated_page_regions,
            key=lambda r: (r.page_number, r.reading_order),
        )
        all_panels = [ComicPanel(**p) for p in state["panels"]]
        qa = evaluate_comic_quality(
            job_id=job_id,
            total_pages=int(state["total_pages"]),
            panels=all_panels,
            regions=all_regions,
            source_lang=str(state.get("source_lang") or "auto"),
            target_lang=str(state.get("target_lang") or "eng_Latn"),
        )
        state["regions"] = [r.model_dump() for r in all_regions]
        state["quality"] = qa.model_dump()

        # Rebuild reconstructed PDF cleanly from page PNGs so downloaded file reflects edits
        import pymupdf as fitz

        rec_pdf_path = Path(settings.OUTPUT_DIR) / f"translated_{job_id}.pdf"
        rec_doc = fitz.open()
        try:
            for p_num in range(1, int(state["total_pages"]) + 1):
                p_meta = state["pages_meta"].get(str(p_num)) or {}
                pg = rec_doc.new_page(width=float(p_meta.get("width") or 595.0), height=float(p_meta.get("height") or 842.0))
                img_p = p_meta.get("translated_image") or p_meta.get("orig_image")
                if img_p and Path(img_p).exists():
                    pg.insert_image(pg.rect, filename=str(img_p))
            rec_doc.save(str(rec_pdf_path), garbage=2, deflate=True)
        finally:
            rec_doc.close()

        self.save_state(job_id, state)
        return state
