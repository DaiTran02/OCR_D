from __future__ import annotations

import base64
from io import BytesIO
import logging
import os
import tempfile
import threading
import zipfile
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image, UnidentifiedImageError

try:
    from src.main import process_document_file
    from src.postprocess import markdown_to_docx_bytes
    from src.utils import load_settings, setup_logging
except ImportError:
    from main import process_document_file
    from postprocess import markdown_to_docx_bytes
    from utils import load_settings, setup_logging


setup_logging()
LOGGER = logging.getLogger("ocr_api")

SETTINGS = load_settings()
API_KEY = os.getenv("API_KEY", "").strip()
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "50")) * 1024 * 1024
JOB_SLOTS = threading.BoundedSemaphore(int(os.getenv("MAX_CONCURRENT_JOBS", "2")))

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

OutputFormat = Literal["md", "docx", "zip", "both", "json"]

app = FastAPI(title="OCR Document API (Markdown & Layout-Preserving Word)")


def _check_api_key(x_api_key: str | None) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _save_upload(upload: UploadFile, target: Path) -> None:
    written = 0
    with target.open("wb") as handle:
        while chunk := upload.file.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
                )
            handle.write(chunk)
    if written == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")


def _validate_upload_content(path: Path) -> None:
    with path.open("rb") as handle:
        is_pdf = handle.read(5) == b"%PDF-"
    if is_pdf:
        return
    try:
        with Image.open(path) as image:
            image.verify()
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file. Send a PDF or an image (PNG, JPG, TIFF, BMP, WEBP).",
        ) from None


def _build_zip_bundle(md_name: str, markdown_text: str, docx_name: str, docx_bytes: bytes) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(md_name, markdown_text.encode("utf-8"))
        zf.writestr(docx_name, docx_bytes)
    return buf.getvalue()


def _handle_ocr_request(
    *,
    file: UploadFile,
    output_format: OutputFormat,
    correct: bool | None,
    x_api_key: str | None,
) -> Response:
    _check_api_key(x_api_key)

    original_name = Path(file.filename or "scan").name
    suffix = Path(original_name).suffix.lower()
    if suffix and suffix != ".pdf" and suffix not in IMAGE_SUFFIXES:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {suffix}")

    use_correction = (
        bool(SETTINGS["ENABLE_LLM_CORRECTION"]) if correct is None else bool(correct)
    )
    needs_docx = output_format in {"docx", "zip", "both", "json"}

    with tempfile.TemporaryDirectory(prefix="ocr_api_") as workdir:
        upload_path = Path(workdir) / f"upload{suffix or '.bin'}"
        _save_upload(file, upload_path)
        _validate_upload_content(upload_path)

        with JOB_SLOTS:
            LOGGER.info(
                "OCR job started: %s (mode=%s, format=%s, correct=%s)",
                original_name,
                SETTINGS["OCR_MODE"],
                output_format,
                use_correction,
            )
            doc_result = process_document_file(
                upload_path,
                title=original_name,
                settings=SETTINGS,
                enable_llm_correction=use_correction,
                build_docx=needs_docx,
            )
            if doc_result.page_count == 0:
                raise HTTPException(status_code=422, detail="No pages found in the file")

    markdown = doc_result.final_markdown if use_correction else doc_result.raw_markdown
    stem = Path(original_name).stem or "scan"
    md_name = f"{stem}.md"
    docx_name = f"{stem}.docx"
    docx_bytes = doc_result.docx_bytes
    if needs_docx and docx_bytes is None:
        docx_bytes = markdown_to_docx_bytes(markdown)

    common_headers = {
        "X-Page-Count": str(doc_result.page_count),
        "X-OCR-Correction": doc_result.correction_status,
        "X-OCR-Mode": str(SETTINGS["OCR_MODE"]),
        "X-OCR-Api-Calls": str(doc_result.api_calls),
        "X-Elapsed-Seconds": f"{doc_result.total_seconds:.2f}",
    }

    LOGGER.info(
        "OCR job finished: %s (%s pages, %.2fs, mode=%s, format=%s, correction=%s)",
        original_name,
        doc_result.page_count,
        doc_result.total_seconds,
        SETTINGS["OCR_MODE"],
        output_format,
        doc_result.correction_status,
    )

    if output_format == "md":
        headers = {
            **common_headers,
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(md_name)}",
        }
        return Response(content=markdown, media_type="text/markdown; charset=utf-8", headers=headers)

    if output_format == "docx":
        headers = {
            **common_headers,
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(docx_name)}",
        }
        return Response(content=docx_bytes or b"", media_type=DOCX_MIME, headers=headers)

    if output_format in {"zip", "both"}:
        zip_name = f"{stem}_ocr.zip"
        zip_bytes = _build_zip_bundle(md_name, markdown, docx_name, docx_bytes or b"")
        headers = {
            **common_headers,
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(zip_name)}",
        }
        return Response(content=zip_bytes, media_type="application/zip", headers=headers)

    # output_format == "json" (returns both Markdown text and Base64-encoded .docx)
    payload = {
        "filename": original_name,
        "page_count": doc_result.page_count,
        "ocr_mode": str(SETTINGS["OCR_MODE"]),
        "correction_status": doc_result.correction_status,
        "elapsed_seconds": round(doc_result.total_seconds, 2),
        "markdown_filename": md_name,
        "markdown": markdown,
        "docx_filename": docx_name,
        "docx_base64": base64.b64encode(docx_bytes or b"").decode("ascii"),
    }
    return JSONResponse(content=payload, headers=common_headers)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "ocr_mode": SETTINGS["OCR_MODE"],
        "pipeline_version": SETTINGS["PADDLE_PIPELINE_VERSION"],
        "paddle_device": SETTINGS["PADDLE_DEVICE"],
        "llm_correction_enabled": SETTINGS["ENABLE_LLM_CORRECTION"],
        "llm_model": SETTINGS["LLM_MODEL"] if SETTINGS["ENABLE_LLM_CORRECTION"] else None,
        "supported_formats": ["md", "docx", "zip", "both", "json"],
    }


@app.post("/ocr")
def ocr(
    file: UploadFile = File(..., description="Scanned PDF or image"),
    output_format: OutputFormat = Query(
        default="md",
        description=(
            "Output format: 'md' (Markdown file), 'docx' (layout-preserving Word file), "
            "'zip' or 'both' (ZIP containing both .md and .docx), or 'json' (Markdown + base64 .docx)"
        ),
    ),
    correct: bool | None = Query(
        default=None,
        description="Run vLLM post-correction (defaults to ENABLE_LLM_CORRECTION from .env)",
    ),
    x_api_key: str | None = Header(default=None),
) -> Response:
    return _handle_ocr_request(
        file=file,
        output_format=output_format,
        correct=correct,
        x_api_key=x_api_key,
    )


@app.post("/ocr/docx")
def ocr_docx(
    file: UploadFile = File(..., description="Scanned PDF or image"),
    correct: bool | None = Query(
        default=None,
        description="Run vLLM post-correction (defaults to ENABLE_LLM_CORRECTION from .env)",
    ),
    x_api_key: str | None = Header(default=None),
) -> Response:
    """Shortcut endpoint returning a PDF-layout-preserving Word (.docx) file directly."""
    return _handle_ocr_request(
        file=file,
        output_format="docx",
        correct=correct,
        x_api_key=x_api_key,
    )


@app.post("/ocr/both")
def ocr_both(
    file: UploadFile = File(..., description="Scanned PDF or image"),
    correct: bool | None = Query(
        default=None,
        description="Run vLLM post-correction (defaults to ENABLE_LLM_CORRECTION from .env)",
    ),
    x_api_key: str | None = Header(default=None),
) -> Response:
    """Shortcut endpoint returning a ZIP archive containing both .md and layout-preserving .docx."""
    return _handle_ocr_request(
        file=file,
        output_format="zip",
        correct=correct,
        x_api_key=x_api_key,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0").strip(),
        port=int(os.getenv("API_PORT", "8000")),
    )
