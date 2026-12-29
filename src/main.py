from __future__ import annotations

import copy
import logging
import os
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pdf2image import convert_from_path

try:
    from src.docx_layout import build_layout_preserving_docx
    from src.llm_correct import correct_layout_blocks, correct_page_text
    from src.paddle_v18_pipeline import extract_markdown_from_result, run_paddle_v18_detailed
    from src.postprocess import markdown_to_docx_bytes, write_docx
    from src.utils import (
        OCR_VARIANT_ORDER,
        OFFICIAL_OCR_PROMPT,
        build_ocr_image_variants,
        call_paddle_ocr,
        clean_ocr_text,
        ensure_directories,
        estimate_text_line_count,
        extract_embedded_pdf_text_pages,
        image_to_base64,
        is_blank_page,
        is_runaway_ocr_text,
        load_settings,
        merge_ocr_text_chunks,
        passes_ocr_quality_gate,
        preprocess_enhanced_contrast,
        preprocess_smart_document,
        score_ocr_text,
        setup_logging,
        split_image_smart_vertically,
        split_image_vertically,
    )
except ImportError:
    from docx_layout import build_layout_preserving_docx
    from llm_correct import correct_layout_blocks, correct_page_text
    from paddle_v18_pipeline import extract_markdown_from_result, run_paddle_v18_detailed
    from postprocess import markdown_to_docx_bytes, write_docx
    from utils import (
        OCR_VARIANT_ORDER,
        OFFICIAL_OCR_PROMPT,
        build_ocr_image_variants,
        call_paddle_ocr,
        clean_ocr_text,
        ensure_directories,
        estimate_text_line_count,
        extract_embedded_pdf_text_pages,
        image_to_base64,
        is_blank_page,
        is_runaway_ocr_text,
        load_settings,
        merge_ocr_text_chunks,
        passes_ocr_quality_gate,
        preprocess_enhanced_contrast,
        preprocess_smart_document,
        score_ocr_text,
        setup_logging,
        split_image_smart_vertically,
        split_image_vertically,
    )


LOGGER = logging.getLogger("ocr_main")

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_FILE = OUTPUT_DIR / "output.md"
OUTPUT_CLEAR_FILE = OUTPUT_DIR / "output_clear.md"
OUTPUT_DOCX_FILE = OUTPUT_DIR / "output_clear.docx"

# Legacy mode constants (kept for OCR_MODE=legacy comparison).
SEGMENT_COUNT = 5
SLICE_OVERLAP = 0.30
MAX_VARIANT_WORKERS = 6
MAX_SLICE_WORKERS = SEGMENT_COUNT
PRIMARY_VARIANT_NAMES = ("sharpened", "threshold", "soft_contrast", "opencv_adaptive")
STRONG_VARIANT_SCORE = 250.0

# Fast-cascade fallback slicing configuration.
SMART_SLICE_COUNT = 3
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class PageOCRResult:
    page_number: int
    text: str
    api_calls: int = 0
    used_fallback: bool = False
    source: str = "fast_path"


@dataclass
class DocumentProcessResult:
    raw_markdown: str
    final_markdown: str
    page_count: int
    api_calls: int
    fallback_pages: int
    embedded_pages: int
    blank_pages: int
    correction_status: str  # "applied" | "skipped" | "failed"
    ocr_seconds: float
    total_seconds: float
    docx_bytes: bytes | None = None
    v18_results: list[Any] | None = None
    page_block_overrides: dict[int, dict[int, str]] | None = None


def find_pdf_files(input_dir: Path) -> list[Path]:
    return sorted(input_dir.glob("*.pdf"))


def find_input_files(input_dir: Path) -> list[Path]:
    supported = {".pdf", *SUPPORTED_IMAGE_SUFFIXES}
    return sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)


def convert_pdf_to_images(
    pdf_path: Path,
    poppler_path: str,
    *,
    dpi: int = 220,
    thread_count: int | None = None,
):
    workers = thread_count or max(1, min(4, os.cpu_count() or 1))
    return convert_from_path(
        pdf_path=str(pdf_path),
        poppler_path=poppler_path,
        fmt="ppm",
        dpi=dpi,
        thread_count=workers,
    )


def format_duration(seconds: float) -> str:
    """Format seconds into HH:MM:SS.s string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:04.1f}"
    return f"{minutes:02d}:{secs:05.2f}"


# ---------------------------------------------------------------------------
# Fast-Cascade Page OCR (1 call fast path -> quality gate -> smart fallback)
# ---------------------------------------------------------------------------

def _ocr_single_image(
    image,
    *,
    api_base_url: str,
    model_name: str,
    max_tokens: int = 3072,
    repetition_penalty: float = 1.05,
    timeout: int = 180,
    legacy_prompt: bool = False,
) -> str:
    image_b64 = image_to_base64(image)
    extracted = call_paddle_ocr(
        api_base_url=api_base_url,
        model_name=model_name,
        image_b64=image_b64,
        timeout=timeout,
        prompt=OFFICIAL_OCR_PROMPT,
        max_tokens=max_tokens,
        repetition_penalty=repetition_penalty,
        legacy_prompt=legacy_prompt,
    )
    return clean_ocr_text(extracted)


def _process_page_fast_cascade(
    page_number: int,
    total_pages: int,
    image,
    *,
    api_base_url: str,
    model_name: str,
    max_image_side: int = 2048,
    max_tokens: int = 3072,
    repetition_penalty: float = 1.05,
    timeout: int = 180,
) -> PageOCRResult:
    t0 = time.perf_counter()

    if is_blank_page(image):
        print(f"  - Page {page_number}/{total_pages}: blank page detected, skipping OCR")
        return PageOCRResult(page_number=page_number, text="", api_calls=0, source="blank")

    smart_image = preprocess_smart_document(image, max_side=max_image_side)
    estimated_lines = estimate_text_line_count(smart_image)

    # Tier 1: single full-page call on diacritic-preserving smart image.
    fast_text = _ocr_single_image(
        smart_image,
        api_base_url=api_base_url,
        model_name=model_name,
        max_tokens=max_tokens,
        repetition_penalty=repetition_penalty,
        timeout=timeout,
    )
    api_calls = 1
    passed, gate_reason = passes_ocr_quality_gate(fast_text, estimated_lines)
    if passed:
        dt = time.perf_counter() - t0
        print(
            f"  - Page {page_number}/{total_pages}: fast_path OK in {dt:.2f}s "
            f"(1 call, est_lines={estimated_lines}, chars={len(fast_text)})"
        )
        return PageOCRResult(
            page_number=page_number,
            text=fast_text,
            api_calls=api_calls,
            used_fallback=False,
            source="fast_path",
        )

    # Tier 2: fallback only for pages that failed the quality/completeness gate.
    print(
        f"  - Page {page_number}/{total_pages}: fast_path gate failed ({gate_reason}); "
        f"running Tier-2 fallback (CLAHE + {SMART_SLICE_COUNT} smart slices)..."
    )
    enhanced_image = preprocess_enhanced_contrast(image, max_side=max_image_side)
    smart_slices = split_image_smart_vertically(smart_image, segment_count=SMART_SLICE_COUNT)

    def _run_enhanced() -> str:
        return _ocr_single_image(
            enhanced_image,
            api_base_url=api_base_url,
            model_name=model_name,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            timeout=timeout,
        )

    def _run_slice(idx: int, chunk_img) -> tuple[int, str]:
        txt = _ocr_single_image(
            chunk_img,
            api_base_url=api_base_url,
            model_name=model_name,
            max_tokens=max_tokens,
            repetition_penalty=repetition_penalty,
            timeout=timeout,
        )
        if is_runaway_ocr_text(txt):
            return idx, ""
        return idx, txt

    enhanced_text = ""
    slice_pairs: list[tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=SMART_SLICE_COUNT + 1) as pool:
        enh_future = pool.submit(_run_enhanced)
        slice_futures = [
            pool.submit(_run_slice, idx, chunk_img)
            for idx, chunk_img in enumerate(smart_slices, start=1)
        ]
        enhanced_text = enh_future.result()
        for fut in as_completed(slice_futures):
            slice_pairs.append(fut.result())

    api_calls += 1 + len(smart_slices)
    ordered_chunks = [txt for _, txt in sorted(slice_pairs, key=lambda p: p[0])]
    sliced_text = clean_ocr_text(merge_ocr_text_chunks(ordered_chunks))

    candidates = [
        ("fast_path", fast_text, score_ocr_text(fast_text)),
        ("enhanced_full", enhanced_text, score_ocr_text(enhanced_text)),
        ("smart_sliced", sliced_text, score_ocr_text(sliced_text)),
    ]
    best_source, best_text, best_score = max(candidates, key=lambda c: c[2])
    dt = time.perf_counter() - t0
    print(
        f"  - Page {page_number}/{total_pages}: fallback chose '{best_source}' in {dt:.2f}s "
        f"({api_calls} calls, score={best_score:.1f}, chars={len(best_text)})"
    )
    return PageOCRResult(
        page_number=page_number,
        text=best_text,
        api_calls=api_calls,
        used_fallback=True,
        source=best_source,
    )


# ---------------------------------------------------------------------------
# Legacy Page OCR (kept for OCR_MODE=legacy A/B comparison)
# ---------------------------------------------------------------------------

def _select_best_variant(
    variants: list[tuple[str, object]],
    api_base_url: str,
    model_name: str,
    timeout: int = 180,
) -> tuple[str, object, str, float, int]:
    def _ocr_one_variant(variant_name: str, variant_image) -> tuple[str, object, str, float]:
        candidate_text = _ocr_single_image(
            variant_image,
            api_base_url=api_base_url,
            model_name=model_name,
            timeout=timeout,
            legacy_prompt=True,
        )
        candidate_score = score_ocr_text(candidate_text)
        print(f"    * Variant {variant_name}: score={candidate_score:.2f}, chars={len(candidate_text)}")
        return variant_name, variant_image, candidate_text, candidate_score

    results: list[tuple[str, object, str, float]] = []
    with ThreadPoolExecutor(max_workers=MAX_VARIANT_WORKERS) as pool:
        futures = [
            pool.submit(_ocr_one_variant, variant_name, variant_image)
            for variant_name, variant_image in variants
        ]
        for future in as_completed(futures):
            results.append(future.result())

    best = max(results, key=lambda r: r[3])
    return best[0], best[1], best[2], best[3], len(variants)


def _extract_full_text_by_slicing(
    variant_image,
    variant_name: str,
    api_base_url: str,
    model_name: str,
    timeout: int = 180,
) -> tuple[str, float, int]:
    slices = split_image_vertically(
        variant_image,
        segment_count=SEGMENT_COUNT,
        overlap_ratio=SLICE_OVERLAP,
    )
    total = len(slices)

    def _ocr_one_slice(chunk_index: int, chunk_image) -> tuple[int, str]:
        chunk_text = _ocr_single_image(
            chunk_image,
            api_base_url=api_base_url,
            model_name=model_name,
            timeout=timeout,
            legacy_prompt=True,
        )
        if is_runaway_ocr_text(chunk_text):
            print(
                f"    * Slice {variant_name}#{chunk_index}/{total}: "
                f"rejected runaway text ({len(chunk_text)} chars)"
            )
            return chunk_index, ""
        print(f"    * Slice {variant_name}#{chunk_index}/{total}: chars={len(chunk_text)}")
        return chunk_index, chunk_text

    index_text_pairs: list[tuple[int, str]] = []
    with ThreadPoolExecutor(max_workers=MAX_SLICE_WORKERS) as pool:
        futures = [
            pool.submit(_ocr_one_slice, idx, chunk_image)
            for idx, chunk_image in enumerate(slices, start=1)
        ]
        for future in as_completed(futures):
            index_text_pairs.append(future.result())

    chunk_texts = [text for _, text in sorted(index_text_pairs, key=lambda p: p[0])]
    merged = clean_ocr_text(merge_ocr_text_chunks(chunk_texts))
    return merged, score_ocr_text(merged), total


def _process_page_legacy(
    page_number: int,
    total_pages: int,
    image,
    *,
    api_base_url: str,
    model_name: str,
    timeout: int = 180,
) -> PageOCRResult:
    print(f"  - Page {page_number}/{total_pages} [legacy]")
    primary_variants = build_ocr_image_variants(image, names=PRIMARY_VARIANT_NAMES)
    best_name, best_variant_image, full_page_text, full_page_score, calls = _select_best_variant(
        variants=primary_variants,
        api_base_url=api_base_url,
        model_name=model_name,
        timeout=timeout,
    )
    if full_page_score < STRONG_VARIANT_SCORE:
        fallback_names = tuple(name for name in OCR_VARIANT_ORDER if name not in PRIMARY_VARIANT_NAMES)
        fallback_variants = build_ocr_image_variants(image, names=fallback_names)
        fb_name, fb_image, fb_text, fb_score, fb_calls = _select_best_variant(
            variants=fallback_variants,
            api_base_url=api_base_url,
            model_name=model_name,
            timeout=timeout,
        )
        calls += fb_calls
        if fb_score > full_page_score:
            best_name, best_variant_image, full_page_text, full_page_score = (
                fb_name,
                fb_image,
                fb_text,
                fb_score,
            )

    sliced_text, sliced_score, slice_calls = _extract_full_text_by_slicing(
        variant_image=best_variant_image,
        variant_name=best_name,
        api_base_url=api_base_url,
        model_name=model_name,
        timeout=timeout,
    )
    calls += slice_calls
    if sliced_score >= full_page_score:
        return PageOCRResult(page_number=page_number, text=sliced_text, api_calls=calls, source="legacy_sliced")
    return PageOCRResult(page_number=page_number, text=full_page_text, api_calls=calls, source="legacy_full")


# ---------------------------------------------------------------------------
# Pipelined Document Processing (OCR + optional concurrent vLLM correction)
# ---------------------------------------------------------------------------

def _build_markdown(title: str, page_texts: dict[int, str], total_pages: int) -> str:
    sections: list[str] = [f"# OCR Result: {title}", ""]
    for page_number in range(1, total_pages + 1):
        text = (page_texts.get(page_number) or "").strip() or "_No text extracted._"
        sections.extend([f"## Page {page_number}", "", text, ""])
    return "\n".join(sections).strip() + "\n"


def process_document_pages(
    pages: list,
    *,
    title: str,
    settings: dict[str, Any],
    enable_llm_correction: bool | None = None,
    embedded_text_pages: dict[int, str] | None = None,
) -> DocumentProcessResult:
    """Run OCR across all pages and optionally pipeline each page into vLLM correction."""
    start_total = time.perf_counter()
    total_pages = len(pages)
    embedded_map = embedded_text_pages or {}

    ocr_mode = str(settings.get("OCR_MODE", "fast_cascade")).lower()
    api_base_url = str(settings["PADDLE_API_URL"])
    model_name = str(settings["MODEL_NAME"])
    max_page_workers = int(settings.get("MAX_PAGE_WORKERS", 4))
    max_image_side = int(settings.get("MAX_IMAGE_SIDE", 2048))
    ocr_max_tokens = int(settings.get("OCR_MAX_TOKENS", 3072))
    ocr_rep_penalty = float(settings.get("OCR_REPETITION_PENALTY", 1.05))
    ocr_timeout = int(settings.get("OCR_TIMEOUT", 180))

    run_llm = (
        bool(settings.get("ENABLE_LLM_CORRECTION", False))
        if enable_llm_correction is None
        else bool(enable_llm_correction)
    )
    llm_api_url = str(settings.get("LLM_API_URL", "")).strip()
    llm_model = str(settings.get("LLM_MODEL", "")).strip()
    llm_api_key = str(settings.get("LLM_API_KEY", "")).strip()
    llm_thinking = bool(settings.get("LLM_ENABLE_THINKING", False))
    llm_workers = int(settings.get("LLM_WORKERS", 2))
    llm_timeout = int(settings.get("LLM_TIMEOUT", 180))

    correction_status = "skipped"
    if run_llm and (not llm_api_url or not llm_model):
        LOGGER.warning("LLM correction requested but LLM_API_URL / LLM_MODEL not configured; skipping.")
        run_llm = False
        correction_status = "failed"

    print(
        f"  Total pages: {total_pages} | Mode: {ocr_mode} | Page workers: {max_page_workers} | "
        f"LLM correction: {'ON (' + llm_model + ', workers=' + str(llm_workers) + ')' if run_llm else 'OFF'}"
    )

    raw_texts: dict[int, str] = {}
    final_texts: dict[int, str] = {}
    api_calls_total = 0
    fallback_pages = 0
    embedded_pages = 0
    blank_pages = 0

    def _run_ocr_page(page_num: int, image) -> PageOCRResult:
        if page_num in embedded_map:
            print(f"  - Page {page_num}/{total_pages}: embedded PDF text extracted (0 OCR calls)")
            return PageOCRResult(
                page_number=page_num,
                text=embedded_map[page_num],
                api_calls=0,
                source="embedded_text",
            )
        if ocr_mode == "legacy":
            return _process_page_legacy(
                page_num,
                total_pages,
                image,
                api_base_url=api_base_url,
                model_name=model_name,
                timeout=ocr_timeout,
            )
        return _process_page_fast_cascade(
            page_num,
            total_pages,
            image,
            api_base_url=api_base_url,
            model_name=model_name,
            max_image_side=max_image_side,
            max_tokens=ocr_max_tokens,
            repetition_penalty=ocr_rep_penalty,
            timeout=ocr_timeout,
        )

    def _run_llm_page(page_num: int, text: str) -> tuple[int, str]:
        t_llm = time.perf_counter()
        fixed = correct_page_text(
            text,
            api_base_url=llm_api_url,
            model=llm_model,
            api_key=llm_api_key,
            enable_thinking=llm_thinking,
            timeout=llm_timeout,
        )
        print(f"  - Page {page_num}/{total_pages}: LLM corrected in {time.perf_counter() - t_llm:.2f}s")
        return page_num, fixed

    llm_futures: dict[Future, int] = {}
    llm_pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=max(1, min(llm_workers, total_pages))) if run_llm else None
    )

    try:
        ocr_worker_count = max(1, min(max_page_workers, total_pages))
        with ThreadPoolExecutor(max_workers=ocr_worker_count) as ocr_pool:
            ocr_futures = [
                ocr_pool.submit(_run_ocr_page, page_num, image)
                for page_num, image in enumerate(pages, start=1)
            ]
            for fut in as_completed(ocr_futures):
                res = fut.result()
                raw_texts[res.page_number] = res.text
                api_calls_total += res.api_calls
                if res.used_fallback:
                    fallback_pages += 1
                if res.source == "embedded_text":
                    embedded_pages += 1
                if res.source == "blank":
                    blank_pages += 1

                # Pipeline: send page to vLLM correction immediately while other pages OCR.
                if llm_pool is not None and res.text.strip() and res.source != "embedded_text":
                    llm_fut = llm_pool.submit(_run_llm_page, res.page_number, res.text)
                    llm_futures[llm_fut] = res.page_number
                else:
                    final_texts[res.page_number] = res.text

        ocr_seconds = time.perf_counter() - start_total

        if llm_futures:
            any_failed = False
            for llm_fut in as_completed(llm_futures):
                page_num = llm_futures[llm_fut]
                try:
                    _, corrected = llm_fut.result()
                    final_texts[page_num] = corrected
                except Exception:
                    any_failed = True
                    LOGGER.exception("LLM correction failed for page %s of %s; keeping raw OCR", page_num, title)
                    final_texts[page_num] = raw_texts[page_num]
            correction_status = "failed" if any_failed else "applied"
        elif run_llm:
            correction_status = "applied"
    finally:
        if llm_pool is not None:
            llm_pool.shutdown(wait=True)

    raw_markdown = _build_markdown(title, raw_texts, total_pages)
    final_markdown = _build_markdown(title, final_texts, total_pages) if run_llm else raw_markdown

    total_seconds = time.perf_counter() - start_total
    print(
        f"Finished {title}: total={format_duration(total_seconds)} (OCR={format_duration(ocr_seconds)}) | "
        f"pages={total_pages} | api_calls={api_calls_total} | fallback={fallback_pages} | "
        f"embedded={embedded_pages} | correction={correction_status}"
    )

    return DocumentProcessResult(
        raw_markdown=raw_markdown,
        final_markdown=final_markdown,
        page_count=total_pages,
        api_calls=api_calls_total,
        fallback_pages=fallback_pages,
        embedded_pages=embedded_pages,
        blank_pages=blank_pages,
        correction_status=correction_status,
        ocr_seconds=ocr_seconds,
        total_seconds=total_seconds,
    )


def process_images(
    pages: list,
    title: str,
    api_base_url: str,
    model_name: str,
    *,
    settings: dict[str, Any] | None = None,
) -> str:
    """Backward-compatible wrapper returning raw OCR Markdown."""
    effective_settings = dict(settings) if settings else load_settings()
    effective_settings["PADDLE_API_URL"] = api_base_url
    effective_settings["MODEL_NAME"] = model_name
    result = process_document_pages(
        pages,
        title=title,
        settings=effective_settings,
        enable_llm_correction=False,
    )
    return result.raw_markdown


def _correct_pages_concurrently(
    raw_texts: dict[int, str],
    *,
    skip_pages: set[int],
    title: str,
    settings: dict[str, Any],
) -> tuple[dict[int, str], str]:
    llm_api_url = str(settings.get("LLM_API_URL", "")).strip()
    llm_model = str(settings.get("LLM_MODEL", "")).strip()
    llm_api_key = str(settings.get("LLM_API_KEY", "")).strip()
    llm_thinking = bool(settings.get("LLM_ENABLE_THINKING", False))
    llm_workers = int(settings.get("LLM_WORKERS", 2))
    llm_timeout = int(settings.get("LLM_TIMEOUT", 180))

    if not llm_api_url or not llm_model:
        LOGGER.warning("LLM correction requested but LLM_API_URL / LLM_MODEL not configured; skipping.")
        return dict(raw_texts), "failed"

    final_texts: dict[int, str] = {}
    targets: list[tuple[int, str]] = []
    total_pages = len(raw_texts)
    for page_num, text in raw_texts.items():
        if page_num in skip_pages or not text.strip():
            final_texts[page_num] = text
        else:
            targets.append((page_num, text))

    if not targets:
        return final_texts, "applied"

    any_failed = False
    worker_count = max(1, min(llm_workers, len(targets)))

    def _run_one(page_num: int, text: str) -> tuple[int, str]:
        t_llm = time.perf_counter()
        fixed = correct_page_text(
            text,
            api_base_url=llm_api_url,
            model=llm_model,
            api_key=llm_api_key,
            enable_thinking=llm_thinking,
            timeout=llm_timeout,
        )
        print(f"  - Page {page_num}/{total_pages}: LLM corrected in {time.perf_counter() - t_llm:.2f}s")
        return page_num, fixed

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        future_map = {pool.submit(_run_one, pnum, txt): pnum for pnum, txt in targets}
        for fut in as_completed(future_map):
            page_num = future_map[fut]
            try:
                _, fixed = fut.result()
                final_texts[page_num] = fixed
            except Exception:
                any_failed = True
                LOGGER.exception("LLM correction failed for page %s of %s; keeping raw OCR", page_num, title)
                final_texts[page_num] = raw_texts[page_num]

    return final_texts, ("failed" if any_failed else "applied")


def _is_pdf_file(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            return handle.read(5) == b"%PDF-"
    except OSError:
        return path.suffix.lower() == ".pdf"


def _correct_v18_blocks_concurrently(
    v18_results: list[Any],
    *,
    skip_pages: set[int],
    title: str,
    settings: dict[str, Any],
) -> tuple[dict[int, dict[int, str]], dict[int, str], str]:
    """Correct PaddleOCR-VL-1.8 layout text blocks concurrently per page.

    Returns (page_block_overrides, corrected_page_markdowns, status) so both
    Markdown and layout-preserving DOCX share a single LLM pass per page.
    """
    llm_api_url = str(settings.get("LLM_API_URL", "")).strip()
    llm_model = str(settings.get("LLM_MODEL", "")).strip()
    llm_api_key = str(settings.get("LLM_API_KEY", "")).strip()
    llm_thinking = bool(settings.get("LLM_ENABLE_THINKING", False))
    llm_workers = int(settings.get("LLM_WORKERS", 2))
    llm_timeout = int(settings.get("LLM_TIMEOUT", 180))
    strip_imgs = bool(settings.get("PADDLE_STRIP_IMAGE_TAGS", True))

    if not llm_api_url or not llm_model:
        LOGGER.warning("LLM correction requested but LLM_API_URL / LLM_MODEL not configured; skipping.")
        return {}, {}, "failed"

    non_text_labels = {"image", "seal", "chart", "header_image", "footer_image", "formula", "inline_formula", "display_formula"}
    page_jobs: list[tuple[int, Any, list[tuple[int, str]]]] = []
    for page_num, res in enumerate(v18_results, start=1):
        if page_num in skip_pages:
            continue
        blocks = res.get("parsing_res_list", []) if hasattr(res, "get") else []
        text_blocks: list[tuple[int, str]] = []
        for idx, blk in enumerate(blocks):
            label = str(getattr(blk, "label", "text") or "text")
            content = str(getattr(blk, "content", "") or "").strip()
            if label not in non_text_labels and content:
                text_blocks.append((idx, content))
        if text_blocks:
            page_jobs.append((page_num, res, text_blocks))

    if not page_jobs:
        return {}, {}, "applied"

    total_pages = len(v18_results)
    overrides: dict[int, dict[int, str]] = {}
    corrected_mds: dict[int, str] = {}
    any_failed = False

    def _run_page(item: tuple[int, Any, list[tuple[int, str]]]) -> tuple[int, dict[int, str], str]:
        pnum, res, text_blocks = item
        t0 = time.perf_counter()
        fixed_map = correct_layout_blocks(
            text_blocks,
            api_base_url=llm_api_url,
            model=llm_model,
            api_key=llm_api_key,
            enable_thinking=llm_thinking,
            timeout=llm_timeout,
        )
        # Render updated Markdown from a shallow copy of the page's blocks.
        res_copy = copy.copy(res)
        orig_blocks = res.get("parsing_res_list", []) if hasattr(res, "get") else []
        new_blocks = []
        for idx, blk in enumerate(orig_blocks):
            if idx in fixed_map:
                b_copy = copy.copy(blk)
                b_copy.content = fixed_map[idx]
                new_blocks.append(b_copy)
            else:
                new_blocks.append(blk)
        if hasattr(res_copy, "__setitem__"):
            res_copy["parsing_res_list"] = new_blocks
        md_text = extract_markdown_from_result(res_copy, strip_image_tags=strip_imgs)
        print(f"  - Page {pnum}/{total_pages}: LLM block-corrected in {time.perf_counter() - t0:.2f}s")
        return pnum, fixed_map, md_text

    worker_count = max(1, min(llm_workers, len(page_jobs)))
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        fut_map = {pool.submit(_run_page, item): item[0] for item in page_jobs}
        for fut in as_completed(fut_map):
            pnum = fut_map[fut]
            try:
                _, fixed_map, md_text = fut.result()
                overrides[pnum] = fixed_map
                corrected_mds[pnum] = md_text
            except Exception:
                any_failed = True
                LOGGER.exception("LLM block correction failed for page %s of %s; keeping raw OCR", pnum, title)

    return overrides, corrected_mds, ("failed" if any_failed else "applied")


def process_file_v18(
    file_path: Path,
    *,
    title: str,
    settings: dict[str, Any],
    enable_llm_correction: bool | None = None,
    build_docx: bool = False,
) -> DocumentProcessResult:
    """Process a PDF or image file using the full PaddleOCR-VL-1.8 pipeline."""
    start_total = time.perf_counter()
    is_pdf = _is_pdf_file(file_path)

    run_llm = (
        bool(settings.get("ENABLE_LLM_CORRECTION", False))
        if enable_llm_correction is None
        else bool(enable_llm_correction)
    )
    llm_model = str(settings.get("LLM_MODEL", "")).strip()
    llm_workers = int(settings.get("LLM_WORKERS", 2))
    pipeline_ver = str(settings.get("PADDLE_PIPELINE_VERSION", "v1.8"))

    embedded_map: dict[int, str] = {}
    pdf_page_count = 0
    if is_pdf and settings.get("ENABLE_EMBEDDED_TEXT", True):
        embedded_map, pdf_page_count = extract_embedded_pdf_text_pages(
            file_path,
            poppler_path=str(settings.get("POPPLER_PATH", "")),
        )

    print(
        f"  Mode: doc_parser_v18 (pipeline={pipeline_ver}, concurrency={settings.get('PADDLE_VL_MAX_CONCURRENCY', 8)}, "
        f"deform={settings.get('PADDLE_USE_LAYOUT_DEFORM', True)}, seal={settings.get('PADDLE_USE_SEAL_RECOGNITION', True)}) | "
        f"LLM correction: {'ON (' + llm_model + ', workers=' + str(llm_workers) + ')' if run_llm else 'OFF'}"
    )

    raw_texts: dict[int, str] = {}
    v18_results: list[Any] | None = None
    embedded_pages = 0
    if is_pdf and pdf_page_count > 0 and len(embedded_map) == pdf_page_count:
        print(f"  All {pdf_page_count} page(s) have clean embedded PDF text (0 OCR calls)")
        raw_texts = dict(embedded_map)
        embedded_pages = pdf_page_count
        total_pages = pdf_page_count
        api_calls_est = 0
    else:
        page_markdowns, v18_results = run_paddle_v18_detailed(file_path, settings)
        total_pages = len(page_markdowns)
        for page_num, md_text in enumerate(page_markdowns, start=1):
            if page_num in embedded_map:
                raw_texts[page_num] = embedded_map[page_num]
                embedded_pages += 1
            else:
                raw_texts[page_num] = md_text
        api_calls_est = max(0, total_pages - embedded_pages)

    ocr_seconds = time.perf_counter() - start_total

    page_block_overrides: dict[int, dict[int, str]] | None = None
    if run_llm:
        if v18_results is not None and build_docx:
            page_block_overrides, corr_mds, correction_status = _correct_v18_blocks_concurrently(
                v18_results,
                skip_pages=set(embedded_map.keys()),
                title=title,
                settings=settings,
            )
            final_texts = {
                pnum: corr_mds.get(pnum, txt) for pnum, txt in raw_texts.items()
            }
        else:
            final_texts, correction_status = _correct_pages_concurrently(
                raw_texts,
                skip_pages=set(embedded_map.keys()),
                title=title,
                settings=settings,
            )
    else:
        final_texts = raw_texts
        correction_status = "skipped"

    raw_markdown = _build_markdown(title, raw_texts, total_pages)
    final_markdown = _build_markdown(title, final_texts, total_pages) if run_llm else raw_markdown

    docx_bytes: bytes | None = None
    if build_docx:
        if v18_results is not None:
            docx_bytes = build_layout_preserving_docx(
                v18_results,
                page_block_overrides=page_block_overrides,
            )
        else:
            docx_bytes = markdown_to_docx_bytes(final_markdown)

    total_seconds = time.perf_counter() - start_total

    print(
        f"Finished {title}: total={format_duration(total_seconds)} (OCR={format_duration(ocr_seconds)}) | "
        f"pages={total_pages} | embedded={embedded_pages} | correction={correction_status}"
    )

    return DocumentProcessResult(
        raw_markdown=raw_markdown,
        final_markdown=final_markdown,
        page_count=total_pages,
        api_calls=api_calls_est,
        fallback_pages=0,
        embedded_pages=embedded_pages,
        blank_pages=0,
        correction_status=correction_status,
        ocr_seconds=ocr_seconds,
        total_seconds=total_seconds,
        docx_bytes=docx_bytes,
        v18_results=v18_results,
        page_block_overrides=page_block_overrides,
    )


def process_document_file(
    file_path: Path,
    *,
    title: str,
    settings: dict[str, Any],
    enable_llm_correction: bool | None = None,
    build_docx: bool = False,
) -> DocumentProcessResult:
    """Unified file processor supporting doc_parser_v18, fast_cascade, and legacy modes."""
    ocr_mode = str(settings.get("OCR_MODE", "doc_parser_v18")).lower()
    if ocr_mode == "doc_parser_v18":
        return process_file_v18(
            file_path,
            title=title,
            settings=settings,
            enable_llm_correction=enable_llm_correction,
            build_docx=build_docx,
        )

    from PIL import Image, ImageSequence

    is_pdf = _is_pdf_file(file_path)
    embedded_pages: dict[int, str] = {}
    if is_pdf:
        if settings.get("ENABLE_EMBEDDED_TEXT", True):
            embedded_pages, _ = extract_embedded_pdf_text_pages(
                file_path,
                poppler_path=str(settings.get("POPPLER_PATH", "")),
            )
        dpi = int(settings.get("PDF_DPI", 220))
        t_render = time.perf_counter()
        pages = convert_pdf_to_images(
            pdf_path=file_path,
            poppler_path=str(settings["POPPLER_PATH"]),
            dpi=dpi,
        )
        print(f"  Rendered {len(pages)} page(s) at {dpi} DPI in {time.perf_counter() - t_render:.2f}s")
    else:
        with Image.open(file_path) as image:
            pages = [frame.convert("RGB") for frame in ImageSequence.Iterator(image)]

    result = process_document_pages(
        pages,
        title=title,
        settings=settings,
        enable_llm_correction=enable_llm_correction,
        embedded_text_pages=embedded_pages,
    )
    if build_docx:
        result.docx_bytes = markdown_to_docx_bytes(result.final_markdown)
    return result


def process_pdf(
    pdf_path: Path,
    poppler_path: str,
    api_base_url: str,
    model_name: str,
    *,
    settings: dict[str, Any] | None = None,
    build_docx: bool = False,
) -> DocumentProcessResult:
    print(f"Processing file: {pdf_path.name}")
    effective_settings = dict(settings) if settings else load_settings()
    if poppler_path:
        effective_settings["POPPLER_PATH"] = poppler_path
    effective_settings["PADDLE_API_URL"] = api_base_url
    effective_settings["MODEL_NAME"] = model_name
    return process_document_file(
        pdf_path,
        title=pdf_path.name,
        settings=effective_settings,
        build_docx=build_docx,
    )


def main() -> int:
    setup_logging()
    ensure_directories([INPUT_DIR, OUTPUT_DIR])

    try:
        settings = load_settings()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    input_files = find_input_files(INPUT_DIR)
    if not input_files:
        print(f"No PDF or image files found in: {INPUT_DIR}", file=sys.stderr)
        return 1

    all_raw: list[str] = []
    all_final: list[str] = []
    all_v18_results: list[Any] = []
    combined_overrides: dict[int, dict[int, str]] = {}
    all_have_v18 = True
    start_total = time.perf_counter()

    for input_file in input_files:
        try:
            doc_result = process_pdf(
                pdf_path=input_file,
                poppler_path=str(settings.get("POPPLER_PATH", "")),
                api_base_url=str(settings["PADDLE_API_URL"]),
                model_name=str(settings["MODEL_NAME"]),
                settings=settings,
                build_docx=True,
            )
            all_raw.append(doc_result.raw_markdown)
            all_final.append(doc_result.final_markdown)
            if doc_result.v18_results:
                offset = len(all_v18_results)
                all_v18_results.extend(doc_result.v18_results)
                if doc_result.page_block_overrides:
                    for pnum, ov in doc_result.page_block_overrides.items():
                        combined_overrides[offset + pnum] = ov
            else:
                all_have_v18 = False
        except Exception as exc:
            print(f"Failed to process {input_file.name}: {exc}", file=sys.stderr)
            return 1

    OUTPUT_FILE.write_text("\n\n".join(all_raw), encoding="utf-8")
    OUTPUT_CLEAR_FILE.write_text("\n\n".join(all_final), encoding="utf-8")
    if all_have_v18 and all_v18_results:
        build_layout_preserving_docx(
            all_v18_results,
            output_path=OUTPUT_DOCX_FILE,
            page_block_overrides=combined_overrides or None,
        )
        print(f"[docx_layout] Layout-preserving Word document saved to: {OUTPUT_DOCX_FILE}")
    else:
        write_docx(OUTPUT_CLEAR_FILE, OUTPUT_DOCX_FILE)
    end_total = time.perf_counter()

    llm_state = (
        f"ON ({settings['LLM_MODEL']})"
        if settings["ENABLE_LLM_CORRECTION"]
        else "OFF (ENABLE_LLM_CORRECTION=false)"
    )
    print("-" * 40)
    print(f"OCR completed ({settings['OCR_MODE']}, LLM correction: {llm_state}).")
    print(f"Raw OCR saved to:      {OUTPUT_FILE}")
    print(f"Final output saved to: {OUTPUT_CLEAR_FILE}")
    print(f"Word document saved:   {OUTPUT_DOCX_FILE}")
    print(f"Total time elapsed:    {format_duration(end_total - start_total)}")
    print("-" * 40)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
