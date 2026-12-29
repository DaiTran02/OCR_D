from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from ftfy import fix_text
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


LOGGER = logging.getLogger(__name__)

NUMBER_TOKEN_PATTERN = re.compile(r"\d[\d.,/\-]*\d")

CORRECTION_INSTRUCTIONS = (
    "Bạn là chuyên gia hiệu đính văn bản tiếng Việt từ kết quả OCR tài liệu hành chính. "
    "Nhiệm vụ: sửa lỗi chính tả, lỗi dấu tiếng Việt do nhận dạng OCR sai (ví dụ: quả/quà, "
    "sản sàng/sẵn sàng, để nghị/đề nghị, hợp/họp, Đàng/Đảng, Tĩnh/Tỉnh, UBNĐ/UBND) và xóa "
    "các từ, dòng hoặc đoạn bị lặp do OCR. "
    "GIỮ NGUYÊN TUYỆT ĐỐI mọi con số, số hiệu văn bản, ngày tháng, số tiền, tỷ lệ phần trăm, "
    "tên riêng, tên cơ quan, từ viết tắt hành chính (V/v, UBND, BCH, BTV, LHPN, QĐNDVN, đ/c...), "
    "bố cục xuống dòng, tiêu đề Markdown (#, ##, ###) và cấu trúc bảng (<table>, <tr>, <td>, | ... |). "
    "KHÔNG thêm thông tin, KHÔNG bỏ sót đoạn, KHÔNG dịch, KHÔNG giải thích. "
    "Chỉ trả về duy nhất nội dung văn bản đã hiệu đính."
)


_LLM_SESSION: requests.Session | None = None


def _llm_session() -> requests.Session:
    global _LLM_SESSION
    if _LLM_SESSION is None:
        session = requests.Session()
        retry = Retry(
            total=2,
            connect=2,
            read=1,
            backoff_factor=0.8,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("POST",),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        _LLM_SESSION = session
    return _LLM_SESSION


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def split_markdown_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading, body) pairs."""
    sections: list[tuple[str, str]] = []
    heading = ""
    body_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(body_lines).strip()
        if heading or body:
            sections.append((heading, body))

    for line in markdown_text.splitlines():
        if line.startswith("#"):
            flush()
            heading = line.strip()
            body_lines = []
            continue
        body_lines.append(line)
    flush()
    return sections


def _validate_correction(original: str, corrected: str) -> tuple[bool, str]:
    """Guardrail ensuring the LLM neither truncated nor hallucinated content/numbers."""
    orig_clean = original.strip()
    corr_clean = corrected.strip()
    if not corr_clean:
        return False, "empty_output"

    if len(orig_clean) >= 120:
        ratio = len(corr_clean) / float(len(orig_clean))
        if ratio < 0.70:
            return False, f"truncated(ratio={ratio:.2f})"
        if ratio > 1.35:
            return False, f"expanded(ratio={ratio:.2f})"

    orig_numbers = set(NUMBER_TOKEN_PATTERN.findall(orig_clean))
    if len(orig_numbers) >= 3:
        corr_numbers = set(NUMBER_TOKEN_PATTERN.findall(corr_clean))
        missing = orig_numbers - corr_numbers
        if len(missing) / float(len(orig_numbers)) > 0.35:
            return False, f"numbers_altered(missing={sorted(missing)[:5]})"

    return True, "ok"


def _extract_chat_content(payload: dict[str, Any]) -> str:
    try:
        message = payload["choices"][0]["message"]
        content = message.get("content")
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected LLM API response format: {payload}") from exc

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return ""


def correct_page_text(
    text: str,
    *,
    api_base_url: str,
    model: str,
    api_key: str = "",
    enable_thinking: bool = False,
    timeout: int = 180,
) -> str:
    """Correct one page of OCR text via an OpenAI-compatible vLLM chat endpoint."""
    prepared = fix_text(text, normalization="NFC").strip()
    if not prepared or prepared in {"_No text extracted._", "_Blank page._"}:
        return prepared

    endpoint = f"{api_base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Size max_tokens to the page length with comfortable headroom so vLLM
    # never runs out of budget or wastes KV cache on huge allocations.
    estimated_max_tokens = min(4096, max(1024, int(len(prepared) * 0.9) + 512))

    base_payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": CORRECTION_INSTRUCTIONS},
            {"role": "user", "content": prepared},
        ],
        "temperature": 0,
        "max_tokens": estimated_max_tokens,
    }

    payload = dict(base_payload)
    payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    session = _llm_session()
    response = session.post(endpoint, json=payload, headers=headers, timeout=timeout)
    if response.status_code == 400 and "chat_template_kwargs" in response.text:
        LOGGER.debug("LLM server rejected chat_template_kwargs; retrying without it")
        response = session.post(endpoint, json=base_payload, headers=headers, timeout=timeout)
    response.raise_for_status()

    raw_content = _extract_chat_content(response.json())
    corrected = fix_text(_strip_code_fence(raw_content), normalization="NFC").strip()

    valid, reason = _validate_correction(prepared, corrected)
    if not valid:
        LOGGER.warning(
            "LLM correction failed guardrail (%s); keeping raw OCR text for this page",
            reason,
        )
        return prepared

    return corrected


BLOCK_MARKER_PATTERN = re.compile(r"<<<BLOCK_(\d+)>>>\s*(.*?)(?=<<<BLOCK_\d+>>>|\Z)", flags=re.DOTALL)


def correct_layout_blocks(
    blocks: list[tuple[int, str]],
    *,
    api_base_url: str,
    model: str,
    api_key: str = "",
    enable_thinking: bool = False,
    timeout: int = 180,
) -> dict[int, str]:
    """Correct a page's layout text blocks in a single LLM call while preserving block IDs.

    Returns a mapping {block_idx: corrected_text} with per-block guardrails so
    layout-preserving DOCX output receives LLM fixes without losing structure.
    """
    if not blocks:
        return {}

    joined_parts = [f"<<<BLOCK_{idx}>>>\n{fix_text(text, normalization='NFC').strip()}" for idx, text in blocks]
    combined_input = "\n\n".join(joined_parts)
    instructions = (
        CORRECTION_INSTRUCTIONS
        + " ĐẶC BIỆT: Giữ nguyên chính xác mọi thẻ phân tách dạng <<<BLOCK_0>>>, <<<BLOCK_1>>>... "
        "và trả về đúng đủ số lượng block theo đúng thứ tự."
    )

    endpoint = f"{api_base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    estimated_max_tokens = min(4096, max(1024, int(len(combined_input) * 0.95) + 512))
    base_payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": combined_input},
        ],
        "temperature": 0,
        "max_tokens": estimated_max_tokens,
    }
    payload = dict(base_payload)
    payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    session = _llm_session()
    response = session.post(endpoint, json=payload, headers=headers, timeout=timeout)
    if response.status_code == 400 and "chat_template_kwargs" in response.text:
        response = session.post(endpoint, json=base_payload, headers=headers, timeout=timeout)
    response.raise_for_status()

    raw_out = fix_text(_strip_code_fence(_extract_chat_content(response.json())), normalization="NFC")
    parsed: dict[int, str] = {}
    for match in BLOCK_MARKER_PATTERN.finditer(raw_out):
        parsed[int(match.group(1))] = match.group(2).strip()

    orig_map = {idx: fix_text(text, normalization="NFC").strip() for idx, text in blocks}
    result: dict[int, str] = {}
    for idx, orig_text in orig_map.items():
        candidate = parsed.get(idx, "")
        if not candidate:
            result[idx] = orig_text
            continue
        ok, _ = _validate_correction(orig_text, candidate)
        result[idx] = candidate if ok else orig_text
    return result


def correct_markdown_text(
    markdown_text: str,
    *,
    api_base_url: str,
    model: str,
    api_key: str = "",
    enable_thinking: bool = False,
    max_workers: int = 2,
    timeout: int = 180,
) -> str:
    """Correct all page sections in a Markdown document concurrently via vLLM."""
    started = time.perf_counter()
    sections = split_markdown_sections(markdown_text)

    jobs: list[tuple[int, str, str]] = []
    for idx, (heading, body) in enumerate(sections):
        if body:
            jobs.append((idx, heading or "preamble", body))

    corrected_by_idx: dict[int, str] = {}
    if jobs:
        worker_count = max(1, min(max_workers, len(jobs)))

        def _run_one(item: tuple[int, str, str]) -> tuple[int, str]:
            idx, label, body = item
            print(f"[llm] Correcting {label} with {model}...")
            fixed = correct_page_text(
                body,
                api_base_url=api_base_url,
                model=model,
                api_key=api_key,
                enable_thinking=enable_thinking,
                timeout=timeout,
            )
            return idx, fixed

        if worker_count == 1:
            for item in jobs:
                idx, fixed = _run_one(item)
                corrected_by_idx[idx] = fixed
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                futures = [pool.submit(_run_one, item) for item in jobs]
                for future in as_completed(futures):
                    idx, fixed = future.result()
                    corrected_by_idx[idx] = fixed

    pieces: list[str] = []
    for idx, (heading, body) in enumerate(sections):
        if heading:
            pieces.extend([heading, ""])
        if body:
            pieces.append(corrected_by_idx.get(idx, body))
            pieces.append("")

    elapsed = time.perf_counter() - started
    print(f"[llm] Correction completed in {elapsed:.2f}s ({len(jobs)} section(s), workers={max_workers})")
    return "\n".join(pieces).strip() + "\n"


def correct_markdown_file(
    markdown_path: Path,
    output_path: Path,
    *,
    api_base_url: str,
    model: str,
    api_key: str = "",
    enable_thinking: bool = False,
    max_workers: int = 2,
    timeout: int = 180,
) -> None:
    print(f"[llm] Correcting {markdown_path.name} with {model} at {api_base_url}")
    corrected = correct_markdown_text(
        markdown_path.read_text(encoding="utf-8"),
        api_base_url=api_base_url,
        model=model,
        api_key=api_key,
        enable_thinking=enable_thinking,
        max_workers=max_workers,
        timeout=timeout,
    )
    output_path.write_text(corrected, encoding="utf-8")
