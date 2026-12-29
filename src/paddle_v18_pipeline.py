from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from ftfy import fix_text

try:
    from src.utils import LOCATION_TAG_PATTERN, LATEX_SUPERSCRIPT_PATTERN, _replace_latex_superscript
except ImportError:
    from utils import LOCATION_TAG_PATTERN, LATEX_SUPERSCRIPT_PATTERN, _replace_latex_superscript


LOGGER = logging.getLogger("paddle_v18")

# Prevent slow online connectivity checks to BOS/ModelScope on every startup.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

HTML_IMG_DIV_PATTERN = re.compile(
    r"<div[^>]*>\s*<img\b[^>]*>\s*</div>",
    flags=re.IGNORECASE | re.DOTALL,
)
HTML_IMG_TAG_PATTERN = re.compile(r"<img\b[^>]*>", flags=re.IGNORECASE)
MD_IMG_PATTERN = re.compile(r"!\[[^\]]*\]\([^)]+\)")

_PIPELINE_LOCK = threading.Lock()
_PIPELINE_CACHE: dict[tuple[Any, ...], Any] = {}


def _resolve_device(configured: str) -> str:
    value = (configured or "auto").strip().lower()
    if value != "auto":
        return configured.strip()

    try:
        import paddle

        if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            return "gpu:0"
    except Exception as exc:
        LOGGER.debug("CUDA auto-detection failed, falling back to CPU: %s", exc)
    return "cpu"


def _pipeline_cache_key(settings: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(settings.get("PADDLE_PIPELINE_VERSION", "v1.8")),
        str(settings["PADDLE_API_URL"]),
        str(settings["MODEL_NAME"]),
        str(settings.get("PADDLE_API_KEY", "")),
        int(settings.get("PADDLE_VL_MAX_CONCURRENCY", 8)),
        bool(settings.get("PADDLE_USE_DOC_ORIENTATION", False)),
        bool(settings.get("PADDLE_USE_DOC_UNWARPING", False)),
        bool(settings.get("PADDLE_USE_LAYOUT_DEFORM", True)),
        bool(settings.get("PADDLE_USE_SEAL_RECOGNITION", True)),
        bool(settings.get("PADDLE_USE_CHART_RECOGNITION", False)),
        bool(settings.get("PADDLE_USE_QUEUES", True)),
        _resolve_device(str(settings.get("PADDLE_DEVICE", "auto"))),
    )


def get_v18_pipeline(settings: dict[str, Any]):
    """Return a cached, thread-safe PaddleOCRVL v1.8 pipeline instance."""
    key = _pipeline_cache_key(settings)
    with _PIPELINE_LOCK:
        cached = _PIPELINE_CACHE.get(key)
        if cached is not None:
            return cached

        try:
            from paddleocr import PaddleOCRVL
        except ImportError as exc:
            raise RuntimeError(
                "paddleocr[doc-parser] is not installed in this environment. "
                "Install Python 3.12 + paddlepaddle-gpu + 'paddleocr[doc-parser]>=3.4.0' "
                "or set OCR_MODE=fast_cascade in .env."
            ) from exc

        (
            pipeline_version,
            server_url,
            api_model_name,
            api_key,
            max_concurrency,
            use_orientation,
            use_unwarping,
            use_layout_deform,
            use_seal_recognition,
            use_chart_recognition,
            use_queues,
            device,
        ) = key

        t0 = time.perf_counter()
        LOGGER.info(
            "Initializing PaddleOCRVL(version=%s, backend=vllm-server, url=%s, model=%s, "
            "device=%s, concurrency=%s, deform=%s, unwarp=%s, seal=%s)",
            pipeline_version,
            server_url,
            api_model_name,
            device,
            max_concurrency,
            use_layout_deform,
            use_unwarping,
            use_seal_recognition,
        )

        kwargs: dict[str, Any] = {
            "pipeline_version": pipeline_version,
            "vl_rec_backend": "vllm-server",
            "vl_rec_server_url": server_url,
            "vl_rec_api_model_name": api_model_name,
            "vl_rec_max_concurrency": max_concurrency,
            "use_doc_orientation_classify": use_orientation,
            "use_doc_unwarping": use_unwarping,
            "use_layout_detection": True,
            "use_layout_deform": use_layout_deform,
            "use_seal_recognition": use_seal_recognition,
            "use_chart_recognition": use_chart_recognition,
            "use_queues": use_queues,
            "device": device,
        }
        if api_key:
            kwargs["vl_rec_api_key"] = api_key

        pipeline = PaddleOCRVL(**kwargs)
        LOGGER.info("PaddleOCRVL pipeline ready in %.2fs", time.perf_counter() - t0)
        _PIPELINE_CACHE[key] = pipeline
        return pipeline


def clean_v18_markdown(text: str, *, strip_image_tags: bool = True) -> str:
    """Normalize PaddleOCR-VL-1.8 Markdown while preserving headings and tables."""
    cleaned = LOCATION_TAG_PATTERN.sub("", text)
    cleaned = LATEX_SUPERSCRIPT_PATTERN.sub(_replace_latex_superscript, cleaned)
    if strip_image_tags:
        cleaned = HTML_IMG_DIV_PATTERN.sub("", cleaned)
        cleaned = HTML_IMG_TAG_PATTERN.sub("", cleaned)
        cleaned = MD_IMG_PATTERN.sub("", cleaned)
    cleaned = fix_text(cleaned, normalization="NFC")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_markdown_from_result(res: Any, *, strip_image_tags: bool = True) -> str:
    """Extract clean Markdown text from a PaddleOCRVLResult object."""
    md = getattr(res, "markdown", None)
    if isinstance(md, dict):
        raw = str(md.get("markdown_texts") or "")
    elif isinstance(md, str):
        raw = md
    else:
        raw = str(res)
    return clean_v18_markdown(raw, strip_image_tags=strip_image_tags)


def run_paddle_v18_detailed(file_path: Path, settings: dict[str, Any]) -> tuple[list[str], list[Any]]:
    """Run full PaddleOCR-VL-1.8 pipeline and return both Markdown pages and raw layout results."""
    pipeline = get_v18_pipeline(settings)

    predict_kwargs: dict[str, Any] = {
        "temperature": 0.0,
        "max_new_tokens": int(settings.get("OCR_MAX_TOKENS", 3072)),
    }
    rep_penalty = float(settings.get("OCR_REPETITION_PENALTY", 1.05))
    if rep_penalty > 1.0:
        predict_kwargs["repetition_penalty"] = rep_penalty

    t0 = time.perf_counter()
    raw_pages = list(pipeline.predict(input=str(file_path), **predict_kwargs))
    t_pred = time.perf_counter() - t0

    restructure_enabled = bool(settings.get("PADDLE_RESTRUCTURE_PAGES", True))
    if restructure_enabled and len(raw_pages) > 1:
        t_rs0 = time.perf_counter()
        pages_out = list(
            pipeline.restructure_pages(
                raw_pages,
                merge_tables=bool(settings.get("PADDLE_MERGE_TABLES", True)),
                relevel_titles=bool(settings.get("PADDLE_RELEVEL_TITLES", True)),
                concatenate_pages=False,
            )
        )
        LOGGER.info(
            "PaddleOCR-VL-1.8 finished %s: %d pages (predict=%.2fs, restructure=%.2fs)",
            file_path.name,
            len(pages_out),
            t_pred,
            time.perf_counter() - t_rs0,
        )
    else:
        pages_out = raw_pages
        LOGGER.info(
            "PaddleOCR-VL-1.8 finished %s: %d page(s) (predict=%.2fs)",
            file_path.name,
            len(pages_out),
            t_pred,
        )

    strip_imgs = bool(settings.get("PADDLE_STRIP_IMAGE_TAGS", True))
    page_markdowns = [extract_markdown_from_result(res, strip_image_tags=strip_imgs) for res in pages_out]
    return page_markdowns, pages_out


def run_paddle_v18_on_file(file_path: Path, settings: dict[str, Any]) -> list[str]:
    """Run full PaddleOCR-VL-1.8 pipeline (PP-DocLayoutV4 + vLLM + restructure_pages).

    Returns a list of per-page Markdown strings in document page order.
    """
    page_markdowns, _ = run_paddle_v18_detailed(file_path, settings)
    return page_markdowns
