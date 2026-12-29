from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np
import requests
from dotenv import load_dotenv
from ftfy import fix_text
from PIL import Image, ImageFilter, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


LOGGER = logging.getLogger(__name__)
LOCATION_TAG_PATTERN = re.compile(r"<\|LOC_\d+\|>")
LATEX_SUPERSCRIPT_PATTERN = re.compile(r"(?:\\\(\^\{(\d+)\}\\\)|\$\^\{(\d+)\}\$)")
MULTISPACE_PATTERN = re.compile(r"\s+")
MOJIBAKE_PATTERN = re.compile(r"(?:Ã.|Ä.|Å.|Æ.|Ç.|Ð.|Ñ.|Õ.|Ø.|á»|áº)")
LIKELY_ABBREVIATIONS = ("V/v", "Số:", "UBND", "BCH", "BTV", "LHPN", "%")

SUPERSCRIPT_TRANSLATION = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")

OFFICIAL_OCR_PROMPT = "OCR:"
LEGACY_OCR_PROMPT = (
    "Transcribe ALL text from this image exactly as it appears. "
    "Include every word, number, and line in reading order from top to bottom. "
    "Keep original abbreviations (e.g. V/v, UBND, BCH). "
    "Do not skip, summarize, or rewrite any text. "
    "Do not repeat characters or words endlessly."
)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def parse_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError as exc:
        raise ValueError(f"Invalid integer for environment variable {name}: {raw!r}") from exc


def parse_float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError as exc:
        raise ValueError(f"Invalid float for environment variable {name}: {raw!r}") from exc


def load_settings() -> dict[str, Any]:
    load_dotenv(override=False)

    ocr_mode = os.getenv("OCR_MODE", "doc_parser_v18").strip().lower() or "doc_parser_v18"
    enable_llm_correction = parse_bool_env("ENABLE_LLM_CORRECTION", default=False)
    llm_api_url = os.getenv("LLM_API_URL", "").strip().rstrip("/")
    llm_model = os.getenv("LLM_MODEL", "").strip()

    settings: dict[str, Any] = {
        "POPPLER_PATH": os.getenv("POPPLER_PATH", "").strip(),
        "PADDLE_API_URL": os.getenv("PADDLE_API_URL", "").strip().rstrip("/"),
        "MODEL_NAME": os.getenv("MODEL_NAME", "").strip(),
        "PADDLE_API_KEY": os.getenv("PADDLE_API_KEY", "").strip(),
        "PADDLE_PIPELINE_VERSION": os.getenv("PADDLE_PIPELINE_VERSION", "v1.8").strip() or "v1.8",
        "PADDLE_VL_MAX_CONCURRENCY": parse_int_env("PADDLE_VL_MAX_CONCURRENCY", default=8, minimum=1),
        "PADDLE_USE_DOC_ORIENTATION": parse_bool_env("PADDLE_USE_DOC_ORIENTATION", default=False),
        "PADDLE_USE_DOC_UNWARPING": parse_bool_env("PADDLE_USE_DOC_UNWARPING", default=False),
        "PADDLE_USE_LAYOUT_DEFORM": parse_bool_env("PADDLE_USE_LAYOUT_DEFORM", default=True),
        "PADDLE_USE_SEAL_RECOGNITION": parse_bool_env("PADDLE_USE_SEAL_RECOGNITION", default=True),
        "PADDLE_USE_CHART_RECOGNITION": parse_bool_env("PADDLE_USE_CHART_RECOGNITION", default=False),
        "PADDLE_USE_QUEUES": parse_bool_env("PADDLE_USE_QUEUES", default=True),
        "PADDLE_RESTRUCTURE_PAGES": parse_bool_env("PADDLE_RESTRUCTURE_PAGES", default=True),
        "PADDLE_MERGE_TABLES": parse_bool_env("PADDLE_MERGE_TABLES", default=True),
        "PADDLE_RELEVEL_TITLES": parse_bool_env("PADDLE_RELEVEL_TITLES", default=True),
        "PADDLE_STRIP_IMAGE_TAGS": parse_bool_env("PADDLE_STRIP_IMAGE_TAGS", default=True),
        "PADDLE_DEVICE": os.getenv("PADDLE_DEVICE", "auto").strip() or "auto",
        "ENABLE_LLM_CORRECTION": enable_llm_correction,
        "LLM_API_URL": llm_api_url,
        "LLM_MODEL": llm_model,
        "LLM_API_KEY": os.getenv("LLM_API_KEY", "").strip(),
        "LLM_ENABLE_THINKING": parse_bool_env("LLM_ENABLE_THINKING", default=False),
        "LLM_WORKERS": parse_int_env("LLM_WORKERS", default=2, minimum=1),
        "LLM_TIMEOUT": parse_int_env("LLM_TIMEOUT", default=180, minimum=10),
        "OCR_MODE": ocr_mode,
        "PDF_DPI": parse_int_env("PDF_DPI", default=220, minimum=72),
        "MAX_IMAGE_SIDE": parse_int_env("MAX_IMAGE_SIDE", default=2048, minimum=640),
        "MAX_PAGE_WORKERS": parse_int_env("MAX_PAGE_WORKERS", default=4, minimum=1),
        "OCR_MAX_TOKENS": parse_int_env("OCR_MAX_TOKENS", default=3072, minimum=256),
        "OCR_REPETITION_PENALTY": parse_float_env("OCR_REPETITION_PENALTY", default=1.05, minimum=0.0),
        "OCR_TIMEOUT": parse_int_env("OCR_TIMEOUT", default=180, minimum=10),
        "ENABLE_EMBEDDED_TEXT": parse_bool_env("ENABLE_EMBEDDED_TEXT", default=False),
    }

    required = ["PADDLE_API_URL", "MODEL_NAME"]
    if ocr_mode != "doc_parser_v18":
        required.append("POPPLER_PATH")
    if enable_llm_correction:
        required.extend(["LLM_API_URL", "LLM_MODEL"])

    missing = [key for key in required if not settings[key]]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"Missing required environment variables: {missing_text}")

    return settings


def ensure_directories(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def extract_embedded_pdf_text_pages(pdf_path: Path, poppler_path: str = "") -> tuple[dict[int, str], int]:
    """Extract clean embedded text layers per 1-indexed PDF page using pdftotext.

    Returns (embedded_pages_map, total_page_count).
    Scanned pages return no entry so they go through the visual OCR pipeline.
    """
    candidates = []
    if poppler_path:
        candidates.extend([Path(poppler_path) / "pdftotext", Path(poppler_path) / "pdftotext.exe"])
    pdftotext_bin = next((str(p) for p in candidates if p.exists()), "pdftotext")

    try:
        completed = subprocess.run(
            [pdftotext_bin, "-enc", "UTF-8", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        LOGGER.debug("pdftotext unavailable or failed for %s: %s", pdf_path.name, exc)
        return {}, 0

    if completed.returncode != 0 or not completed.stdout:
        return {}, 0

    raw_pages = completed.stdout.split("\f")
    # pdftotext appends a trailing form-feed after the last page.
    if raw_pages and not raw_pages[-1].strip():
        raw_pages = raw_pages[:-1]

    embedded: dict[int, str] = {}
    for page_num, page_text in enumerate(raw_pages, start=1):
        cleaned = clean_ocr_text(page_text)
        compact = MULTISPACE_PATTERN.sub("", cleaned)
        if len(compact) < 80:
            continue
        if "\ufffd" in cleaned or len(MOJIBAKE_PATTERN.findall(cleaned)) >= 3:
            continue
        printable = sum(1 for ch in compact if ch.isprintable())
        if printable / max(1, len(compact)) < 0.90:
            continue
        embedded[page_num] = cleaned

    return embedded, len(raw_pages)


def resize_max_side(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    longest = max(width, height)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    resampling = getattr(Image, "Resampling", Image)
    return image.resize(new_size, resample=resampling.LANCZOS)


def image_to_base64(image: Image.Image, quality: int = 95) -> str:
    """Encode an OCR image as high-quality JPEG (4:4:4 chroma for sharp diacritics)."""
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buffer = BytesIO()
    save_kwargs: dict[str, Any] = {"format": "JPEG", "quality": quality}
    if image.mode == "RGB":
        save_kwargs["subsampling"] = 0
    image.save(buffer, **save_kwargs)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def is_blank_page(image: Image.Image) -> bool:
    """Fast check for blank/near-blank scanned pages to skip wasted VLM calls."""
    gray = pil_image_to_cv2_gray(image)
    h, w = gray.shape
    bx, by = max(2, int(w * 0.03)), max(2, int(h * 0.03))
    inner = gray[by : max(by + 1, h - by), bx : max(bx + 1, w - bx)]
    if inner.size == 0:
        return True
    std = float(inner.std())
    # Compare ink relative to page background (90th percentile) so tinted paper works too.
    bg_level = float(np.percentile(inner, 90))
    ink_threshold = max(40.0, bg_level - 45.0)
    ink_ratio = float(np.mean(inner < ink_threshold))
    return ink_ratio < 0.0012 and std < 8.0


def auto_deskew_image(image: Image.Image, min_angle: float = 0.6, max_angle: float = 10.0) -> Image.Image:
    """Correct small page tilt using dominant horizontal text-line angles.

    Rotates only when angle measurements across text lines agree tightly,
    so stamps, QR codes, or photos never trigger spurious rotation.
    """
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    # Work on a downscaled copy for speed (<10 ms).
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    # Binary inverted ink mask via adaptive threshold so uneven phone lighting works.
    binary = cv2.adaptiveThreshold(
        small,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    # Remove outer 2% borders (black scan edges).
    sh, sw = binary.shape
    bx, by = max(2, int(sw * 0.02)), max(2, int(sh * 0.02))
    binary[:by, :] = 0
    binary[-by:, :] = 0
    binary[:, :bx] = 0
    binary[:, -bx:] = 0

    # Connect characters horizontally into text-line blobs.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, sw // 30), 2))
    connected = cv2.dilate(binary, kernel, iterations=1)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles: list[float] = []
    min_width = sw * 0.15
    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), angle = rect
        if max(rw, rh) < min_width or min(rw, rh) < 3:
            continue
        if rw < rh:
            angle += 90.0
        if angle > 45.0:
            angle -= 90.0
        elif angle < -45.0:
            angle += 90.0
        if abs(angle) <= max_angle:
            angles.append(angle)

    if len(angles) < 5:
        return image

    median_angle = float(np.median(angles))
    mad = float(np.median(np.abs(np.array(angles) - median_angle)))
    if abs(median_angle) < min_angle or mad > 1.0:
        return image

    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(
        rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return Image.fromarray(rotated)


def auto_crop_borders(image: Image.Image, pad_ratio: float = 0.025) -> Image.Image:
    """Safely trim outer black scanner frames and excessive blank margins."""
    gray = pil_image_to_cv2_gray(image)
    h, w = gray.shape

    bg_level = float(np.percentile(gray, 90))
    ink_threshold = max(60.0, bg_level - 40.0)
    ink = gray < ink_threshold

    # Ignore outer 1.5% border lines (common dark edges on scans).
    bx, by = max(2, int(w * 0.015)), max(2, int(h * 0.015))
    ink[:by, :] = False
    ink[-by:, :] = False
    ink[:, :bx] = False
    ink[:, -bx:] = False

    ys, xs = np.where(ink)
    if len(ys) < 150:
        return image

    pad_x = max(8, int(w * pad_ratio))
    pad_y = max(8, int(h * pad_ratio))
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(w, int(xs.max()) + pad_x)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(h, int(ys.max()) + pad_y)

    # Guard against over-cropping sparse pages (e.g., short signature/cover pages).
    cropped_area = (x1 - x0) * (y1 - y0)
    if cropped_area < 0.35 * (w * h):
        return image

    return image.crop((x0, y0, x1, y1))


def preprocess_smart_document(image: Image.Image, max_side: int = 2048) -> Image.Image:
    """Fast, diacritic-preserving preprocessing tuned for PaddleOCR-VL-1.5.

    Keeps natural RGB anti-aliasing (no harsh binarization or background division
    that erodes Vietnamese diacritics), fixes noticeable page tilt, trims black
    scan edges/blank margins, and caps resolution to the VLM's optimal budget.
    """
    processed = image.convert("RGB")
    processed = auto_deskew_image(processed)
    processed = auto_crop_borders(processed)
    processed = resize_max_side(processed, max_side=max_side)
    return processed


def preprocess_enhanced_contrast(image: Image.Image, max_side: int = 2048) -> Image.Image:
    """Gentle LAB-CLAHE contrast enhancement used only on Tier-2 fallback pages."""
    base = preprocess_smart_document(image, max_side=max_side)
    rgb = np.array(base.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.cvtColor(cv2.merge((l_enhanced, a_channel, b_channel)), cv2.COLOR_LAB2RGB)
    out = Image.fromarray(merged)
    return out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=115, threshold=3))


def estimate_text_line_count(image: Image.Image) -> int:
    """Estimate the number of visual text lines on a page using horizontal projection."""
    gray = pil_image_to_cv2_gray(image)
    h, w = gray.shape
    scale = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)

    binary = cv2.adaptiveThreshold(
        small,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    sh, sw = binary.shape
    bx, by = max(2, int(sw * 0.02)), max(2, int(sh * 0.02))
    binary[:by, :] = 0
    binary[-by:, :] = 0
    binary[:, :bx] = 0
    binary[:, -bx:] = 0

    row_ink = np.count_nonzero(binary, axis=1)
    row_threshold = max(4, int(sw * 0.012))
    active = row_ink >= row_threshold

    line_count = 0
    run_len = 0
    for is_ink in active:
        if is_ink:
            run_len += 1
        else:
            if run_len >= 5:
                line_count += 1
            run_len = 0
    if run_len >= 5:
        line_count += 1

    return line_count


def passes_ocr_quality_gate(text: str, estimated_lines: int) -> tuple[bool, str]:
    """Validate whether a fast-path full-page OCR result is complete and clean."""
    stripped = text.strip()
    if not stripped:
        return False, "empty_text"
    if is_runaway_ocr_text(stripped):
        return False, "runaway_text"

    mojibake_hits = len(MOJIBAKE_PATTERN.findall(stripped))
    if mojibake_hits >= 5:
        return False, f"mojibake({mojibake_hits})"

    words = stripped.split()
    char_count = len(stripped)
    # PaddleOCR-VL merges wrapped lines into paragraphs, so check total chars/words
    # against estimated visual text lines rather than raw newline count.
    if estimated_lines >= 12:
        min_chars = estimated_lines * 18
        min_words = estimated_lines * 3
        if char_count < min_chars or len(words) < min_words:
            return (
                False,
                f"low_coverage(chars={char_count}<{min_chars}, words={len(words)}<{min_words}, est_lines={estimated_lines})",
            )
    elif estimated_lines >= 4 and char_count < 40:
        return False, f"too_short(chars={char_count}, est_lines={estimated_lines})"

    return True, "ok"


def split_image_smart_vertically(
    image: Image.Image,
    segment_count: int = 3,
    min_overlap_px: int = 28,
) -> list[Image.Image]:
    """Split a page into vertical segments along low-ink whitespace valleys.

    Unlike blind fixed-height slicing, this avoids cutting through text lines
    and keeps overlap minimal to reduce duplicate-merge errors.
    """
    if segment_count <= 1:
        return [image]

    gray = pil_image_to_cv2_gray(image)
    h, w = gray.shape
    bg_level = float(np.percentile(gray, 90))
    ink = gray < max(60.0, bg_level - 35.0)
    # Ignore 2% left/right borders when measuring row ink density.
    bx = max(2, int(w * 0.02))
    row_density = np.mean(ink[:, bx : max(bx + 1, w - bx)], axis=1)
    # Smooth slightly across 5 rows to prefer wider whitespace gaps.
    kernel = np.ones(5, dtype=np.float32) / 5.0
    smooth_density = np.convolve(row_density.astype(np.float32), kernel, mode="same")

    cut_points: list[int] = [0]
    search_radius = max(20, int(h * 0.08))
    for i in range(1, segment_count):
        target = int(h * i / segment_count)
        lo = max(cut_points[-1] + 50, target - search_radius)
        hi = min(h - 50, target + search_radius)
        if lo >= hi:
            cut_points.append(target)
            continue
        window = smooth_density[lo:hi]
        # Among rows tied near minimum ink, pick the one closest to target.
        min_val = float(window.min())
        candidates = np.where(window <= min_val + 0.002)[0]
        best_offset = int(candidates[np.argmin(np.abs((lo + candidates) - target))])
        cut_points.append(lo + best_offset)
    cut_points.append(h)

    segments: list[Image.Image] = []
    for idx in range(len(cut_points) - 1):
        start_y = max(0, cut_points[idx] - (min_overlap_px if idx > 0 else 0))
        end_y = min(h, cut_points[idx + 1] + (min_overlap_px if idx < len(cut_points) - 2 else 0))
        segments.append(image.crop((0, start_y, w, end_y)))

    return segments


# ---------------------------------------------------------------------------
# Legacy preprocessing variants (kept for OCR_MODE=legacy A/B comparison)
# ---------------------------------------------------------------------------

def upscale_grayscale_image(image, upscale_ratio: float = 1.5):
    processed = image.convert("L")
    new_size = (
        int(processed.width * upscale_ratio),
        int(processed.height * upscale_ratio),
    )
    resampling = getattr(Image, "Resampling", Image)
    return processed.resize(new_size, resample=resampling.LANCZOS)


def preprocess_image_for_ocr(image):
    processed = upscale_grayscale_image(image, upscale_ratio=1.5)
    processed = ImageOps.autocontrast(processed, cutoff=1)
    processed = processed.filter(ImageFilter.MedianFilter(size=3))
    processed = processed.filter(ImageFilter.UnsharpMask(radius=1.5, percent=180, threshold=2))
    return processed


def preprocess_image_threshold(image):
    processed = upscale_grayscale_image(image, upscale_ratio=1.6)
    processed = ImageOps.autocontrast(processed, cutoff=2)
    processed = processed.filter(ImageFilter.MedianFilter(size=3))
    processed = processed.point(lambda pixel: 255 if pixel > 168 else 0, mode="1").convert("L")
    processed = processed.filter(ImageFilter.UnsharpMask(radius=1.0, percent=140, threshold=1))
    return processed


def preprocess_image_soft_contrast(image):
    processed = upscale_grayscale_image(image, upscale_ratio=1.3)
    processed = ImageOps.autocontrast(processed, cutoff=0)
    processed = processed.filter(ImageFilter.SMOOTH_MORE)
    processed = processed.filter(ImageFilter.UnsharpMask(radius=1.2, percent=150, threshold=2))
    return processed


def pil_image_to_cv2_gray(image: Image.Image) -> np.ndarray:
    rgb_image = image.convert("RGB")
    return cv2.cvtColor(np.array(rgb_image), cv2.COLOR_RGB2GRAY)


def cv2_gray_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(image)


def preprocess_image_opencv_document(image):
    processed = pil_image_to_cv2_gray(image)
    processed = cv2.resize(processed, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
    processed = cv2.medianBlur(processed, 3)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    processed = clahe.apply(processed)

    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    processed = cv2.filter2D(processed, -1, sharpen_kernel)
    processed = cv2.normalize(processed, None, 0, 255, cv2.NORM_MINMAX)
    return cv2_gray_to_pil(processed)


def preprocess_image_opencv_adaptive(image):
    processed = pil_image_to_cv2_gray(image)
    processed = cv2.resize(processed, None, fx=1.7, fy=1.7, interpolation=cv2.INTER_CUBIC)
    processed = cv2.GaussianBlur(processed, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    processed = clahe.apply(processed)
    processed = cv2.adaptiveThreshold(
        processed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return cv2_gray_to_pil(processed)


def split_image_vertically(image, segment_count: int = 4, overlap_ratio: float = 0.18) -> list[object]:
    if segment_count <= 1:
        return [image]

    height = image.height
    segment_height = max(1, int(height / segment_count))
    overlap = max(1, int(segment_height * overlap_ratio))
    segments: list[object] = []

    for index in range(segment_count):
        start_y = max(0, index * segment_height - overlap)
        end_y = min(height, (index + 1) * segment_height + overlap)
        if index == 0:
            start_y = 0
        if index == segment_count - 1:
            end_y = height
        segments.append(image.crop((0, start_y, image.width, end_y)))

    return segments


OCR_VARIANT_BUILDERS: dict[str, Callable] = {
    "full_page": lambda image: image.convert("RGB"),
    "opencv_document": preprocess_image_opencv_document,
    "opencv_adaptive": preprocess_image_opencv_adaptive,
    "sharpened": preprocess_image_for_ocr,
    "threshold": preprocess_image_threshold,
    "soft_contrast": preprocess_image_soft_contrast,
}
OCR_VARIANT_ORDER: tuple[str, ...] = tuple(OCR_VARIANT_BUILDERS)


def build_ocr_image_variants(image, names: Iterable[str] | None = None) -> list[tuple[str, object]]:
    selected = OCR_VARIANT_ORDER if names is None else tuple(names)
    return [(name, OCR_VARIANT_BUILDERS[name](image)) for name in selected if name in OCR_VARIANT_BUILDERS]


# ---------------------------------------------------------------------------
# Text cleanup, overlap merging, runaway detection & scoring
# ---------------------------------------------------------------------------

def _replace_latex_superscript(match: re.Match[str]) -> str:
    digits = match.group(1) or match.group(2) or ""
    return digits.translate(SUPERSCRIPT_TRANSLATION)


def clean_ocr_text(text: str) -> str:
    cleaned = LOCATION_TAG_PATTERN.sub("", text)
    cleaned = LATEX_SUPERSCRIPT_PATTERN.sub(_replace_latex_superscript, cleaned)
    cleaned = fix_text(cleaned, normalization="NFC")
    cleaned = remove_repeated_lines(cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def normalize_line_for_dedup(line: str) -> str:
    normalized = MULTISPACE_PATTERN.sub(" ", line.strip())
    return normalized.casefold()


def remove_repeated_lines(text: str, max_consecutive_duplicates: int = 0) -> str:
    lines = text.splitlines()
    if not lines:
        return text

    cleaned_lines: list[str] = []
    previous_normalized = None
    duplicate_count = 0

    for line in lines:
        normalized = normalize_line_for_dedup(line)

        if normalized and normalized == previous_normalized:
            duplicate_count += 1
            if duplicate_count > max_consecutive_duplicates:
                continue
        else:
            previous_normalized = normalized
            duplicate_count = 0

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def _fuzzy_line_similarity(line_a: str, line_b: str) -> float:
    """Return similarity ratio [0.0, 1.0] between two normalized lines."""
    return SequenceMatcher(None, line_a, line_b).ratio()


def _is_duplicate_line(normalized_line: str, recent_normalized: list[str], threshold: float = 0.92) -> bool:
    """Return True if normalized_line is highly similar to any recent line."""
    if not normalized_line:
        return False
    for recent in recent_normalized:
        if _fuzzy_line_similarity(normalized_line, recent) >= threshold:
            return True
    return False


def _find_best_overlap(merged_lines: list[str], chunk_lines: list[str], fuzzy_threshold: float = 0.88) -> int:
    """Find the largest overlap between the tail of merged_lines and the head of chunk_lines."""
    max_check = min(len(merged_lines), len(chunk_lines))
    for size in range(max_check, 0, -1):
        merged_tail = [normalize_line_for_dedup(ln) for ln in merged_lines[-size:]]
        chunk_head = [normalize_line_for_dedup(ln) for ln in chunk_lines[:size]]
        if merged_tail == chunk_head:
            return size

    for size in range(min(max_check, 8), 1, -1):
        merged_tail = [normalize_line_for_dedup(ln) for ln in merged_lines[-size:]]
        chunk_head = [normalize_line_for_dedup(ln) for ln in chunk_lines[:size]]
        if all(
            _fuzzy_line_similarity(a, b) >= fuzzy_threshold
            for a, b in zip(merged_tail, chunk_head)
        ):
            return size

    if chunk_lines:
        first_norm = normalize_line_for_dedup(chunk_lines[0])
        look_back_limit = min(8, len(merged_lines))
        for look_back in range(1, look_back_limit + 1):
            tail_norm = normalize_line_for_dedup(merged_lines[-look_back])
            if _fuzzy_line_similarity(first_norm, tail_norm) >= 0.92:
                return 1

    return 0


def merge_ocr_text_chunks(text_chunks: list[str]) -> str:
    """Merge OCR text chunks produced from vertical page slices."""
    merged_lines: list[str] = []

    for chunk in text_chunks:
        chunk_lines = [line for line in chunk.splitlines() if line.strip()]
        if not chunk_lines:
            continue

        if not merged_lines:
            merged_lines.extend(chunk_lines)
            continue

        overlap_size = _find_best_overlap(merged_lines, chunk_lines)

        recent_normalized = [normalize_line_for_dedup(item) for item in merged_lines[-20:]]
        for line in chunk_lines[overlap_size:]:
            normalized_line = normalize_line_for_dedup(line)
            if normalized_line and _is_duplicate_line(normalized_line, recent_normalized):
                continue
            merged_lines.append(line)
            recent_normalized.append(normalized_line)
            if len(recent_normalized) > 20:
                recent_normalized.pop(0)

    return "\n".join(merged_lines)


def is_runaway_ocr_text(text: str) -> bool:
    """True when OCR looped instead of reading the page."""
    stripped = text.strip()
    if not stripped:
        return False

    if any(len(line) > 2500 for line in stripped.splitlines()):
        return True

    words = [word for word in stripped.split() if word]
    if not words:
        return False

    numeric = sum(1 for word in words if word.rstrip(".").isdigit())
    if numeric == len(words) and numeric >= 4:
        return True
    if numeric >= 8 and numeric / len(words) >= 0.8:
        return True

    if len(words) >= 40:
        counts: dict[str, int] = {}
        for word in words:
            key = normalize_line_for_dedup(word)
            if not key:
                continue
            counts[key] = counts.get(key, 0) + 1
        if counts:
            top = max(counts.values())
            if top >= 25 and top / len(words) >= 0.35:
                return True

    return False


def score_ocr_text(text: str) -> float:
    stripped = text.strip()
    if not stripped or is_runaway_ocr_text(stripped):
        return -10_000.0

    score = 0.0
    lines = [line for line in stripped.splitlines() if line.strip()]
    words = stripped.split()

    score += len(words) * 0.8
    score += len(lines) * 0.5

    char_count = len(stripped)
    if char_count >= 2000:
        score += 60.0
    elif char_count >= 1000:
        score += 30.0
    elif char_count >= 500:
        score += 10.0

    score -= len(LOCATION_TAG_PATTERN.findall(text)) * 10
    score -= len(MOJIBAKE_PATTERN.findall(text)) * 2.5

    previous_line = None
    repeated_line_count = 0
    for line in lines:
        normalized_line = normalize_line_for_dedup(line)
        if normalized_line and normalized_line == previous_line:
            repeated_line_count += 1
        previous_line = normalized_line
    score -= repeated_line_count * 10

    previous_word = None
    repeated_word_count = 0
    for word in words:
        normalized_word = normalize_line_for_dedup(word)
        if normalized_word and normalized_word == previous_word:
            repeated_word_count += 1
        previous_word = normalized_word
    score -= repeated_word_count * 2

    for abbreviation in LIKELY_ABBREVIATIONS:
        if abbreviation in text:
            score += 4

    for pattern in ("V/v", "được mời", "Số:"):
        if pattern in text:
            score += 8

    for pattern in ("Vị", "được mỗi"):
        if pattern in text:
            score -= 8

    return score


# ---------------------------------------------------------------------------
# PaddleOCR-VL vLLM HTTP client
# ---------------------------------------------------------------------------

def build_chat_payload(
    model_name: str,
    image_b64: str,
    *,
    prompt: str = OFFICIAL_OCR_PROMPT,
    max_tokens: int = 3072,
    repetition_penalty: float = 1.05,
    legacy_prompt: bool = False,
) -> dict[str, Any]:
    image_part = {
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
    }
    text_part = {
        "type": "text",
        "text": LEGACY_OCR_PROMPT if legacy_prompt else prompt,
    }
    content = [text_part, image_part] if legacy_prompt else [image_part, text_part]

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if repetition_penalty and repetition_penalty > 1.0:
        payload["repetition_penalty"] = repetition_penalty
    return payload


def extract_text_from_response(payload: dict) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected API response format: {payload}") from exc

    if isinstance(content, str):
        return clean_ocr_text(content)

    if isinstance(content, list):
        text_chunks: list[str] = []
        for item in content:
            if item.get("type") == "text" and item.get("text"):
                text_chunks.append(item["text"])
        return clean_ocr_text("\n".join(text_chunks))

    raise ValueError(f"Unsupported response content type: {type(content)!r}")


_OCR_SESSION: requests.Session | None = None


def _ocr_session() -> requests.Session:
    global _OCR_SESSION
    if _OCR_SESSION is None:
        session = requests.Session()
        retry = Retry(
            total=3,
            connect=3,
            read=2,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("POST",),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _OCR_SESSION = session
    return _OCR_SESSION


def call_paddle_ocr(
    api_base_url: str,
    model_name: str,
    image_b64: str,
    timeout: int = 180,
    *,
    prompt: str = OFFICIAL_OCR_PROMPT,
    max_tokens: int = 3072,
    repetition_penalty: float = 1.05,
    legacy_prompt: bool = False,
) -> str:
    endpoint = f"{api_base_url}/chat/completions"
    payload = build_chat_payload(
        model_name=model_name,
        image_b64=image_b64,
        prompt=prompt,
        max_tokens=max_tokens,
        repetition_penalty=repetition_penalty,
        legacy_prompt=legacy_prompt,
    )

    LOGGER.debug("Calling OCR API: %s (prompt=%r)", endpoint, "legacy" if legacy_prompt else prompt)
    response = _ocr_session().post(
        endpoint,
        json=payload,
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    response.raise_for_status()

    return extract_text_from_response(response.json())
