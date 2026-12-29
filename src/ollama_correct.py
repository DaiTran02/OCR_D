"""Backward-compatible wrapper forwarding to the vLLM correction client."""
from __future__ import annotations

from pathlib import Path

try:
    from src.llm_correct import (
        CORRECTION_INSTRUCTIONS,
        correct_markdown_file as _correct_markdown_file,
        correct_markdown_text as _correct_markdown_text,
        correct_page_text,
        split_markdown_sections,
    )
except ImportError:
    from llm_correct import (
        CORRECTION_INSTRUCTIONS,
        correct_markdown_file as _correct_markdown_file,
        correct_markdown_text as _correct_markdown_text,
        correct_page_text,
        split_markdown_sections,
    )


def correct_markdown_text(
    markdown_text: str,
    host: str,
    model: str,
    *,
    api_key: str = "",
    enable_thinking: bool = False,
    max_workers: int = 2,
    timeout: int = 180,
) -> str:
    return _correct_markdown_text(
        markdown_text,
        api_base_url=host,
        model=model,
        api_key=api_key,
        enable_thinking=enable_thinking,
        max_workers=max_workers,
        timeout=timeout,
    )


def correct_markdown_file(
    markdown_path: Path,
    output_path: Path,
    host: str,
    model: str,
    *,
    api_key: str = "",
    enable_thinking: bool = False,
    max_workers: int = 2,
    timeout: int = 180,
) -> None:
    _correct_markdown_file(
        markdown_path,
        output_path,
        api_base_url=host,
        model=model,
        api_key=api_key,
        enable_thinking=enable_thinking,
        max_workers=max_workers,
        timeout=timeout,
    )


__all__ = [
    "CORRECTION_INSTRUCTIONS",
    "correct_markdown_file",
    "correct_markdown_text",
    "correct_page_text",
    "split_markdown_sections",
]
