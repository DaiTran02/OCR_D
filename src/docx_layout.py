from __future__ import annotations

import logging
import re
from io import BytesIO
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag
from bs4.element import NavigableString
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Emu, Pt
from ftfy import fix_text

try:
    from src.utils import LATEX_SUPERSCRIPT_PATTERN, LOCATION_TAG_PATTERN, _replace_latex_superscript
except ImportError:
    from utils import LATEX_SUPERSCRIPT_PATTERN, LOCATION_TAG_PATTERN, _replace_latex_superscript


LOGGER = logging.getLogger("docx_layout")

# A4 dimensions in EMU (210mm x 297mm)
A4_PORTRAIT_W = 7560820
A4_PORTRAIT_H = 10693400
MIN_MARGIN_EMU = int(Cm(1.4))
MAX_MARGIN_EMU = int(Cm(2.5))

TITLE_LABELS = {
    "doc_title": (15, True, WD_ALIGN_PARAGRAPH.CENTER),
    "abstract_title": (14, True, WD_ALIGN_PARAGRAPH.CENTER),
    "content_title": (14, True, WD_ALIGN_PARAGRAPH.LEFT),
    "reference_title": (14, True, WD_ALIGN_PARAGRAPH.LEFT),
    "paragraph_title": (13, True, WD_ALIGN_PARAGRAPH.LEFT),
    "figure_title": (11, False, WD_ALIGN_PARAGRAPH.CENTER),
    "table_title": (11, True, WD_ALIGN_PARAGRAPH.CENTER),
    "chart_title": (11, True, WD_ALIGN_PARAGRAPH.CENTER),
}

HEADER_LABELS = {"header", "header_image"}
FOOTER_LABELS = {"footer", "footer_image"}
IMAGE_LABELS = {"image", "seal", "chart"}
FORMULA_LABELS = {"formula", "inline_formula", "display_formula"}

INLINE_FORMULA_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+?\$)")


def _clean_block_text(text: str) -> str:
    cleaned = LOCATION_TAG_PATTERN.sub("", text or "")
    cleaned = LATEX_SUPERSCRIPT_PATTERN.sub(_replace_latex_superscript, cleaned)
    cleaned = fix_text(cleaned, normalization="NFC")
    return cleaned.strip()


def _set_run_font(run, size_pt: float = 13.0, bold: bool = False, italic: bool = False, font_name: str = "Times New Roman") -> None:
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    rfonts.set(qn("w:eastAsia"), font_name)
    rfonts.set(qn("w:cs"), font_name)


def _set_table_borders_none(table) -> None:
    """Remove all borders on a layout table used for side-by-side multi-column regions."""
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        edge = OxmlElement(f"w:{side}")
        edge.set(qn("w:val"), "none")
        edge.set(qn("w:sz"), "0")
        edge.set(qn("w:space"), "0")
        edge.set(qn("w:color"), "auto")
        borders.append(edge)
    existing = tbl_pr.find(qn("w:tblBorders"))
    if existing is not None:
        tbl_pr.remove(existing)
    tbl_pr.append(borders)

    # Reduce cell padding for tight layout fidelity.
    cell_mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", "20"), ("bottom", "20"), ("left", "60"), ("right", "60")):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), val)
        node.set(qn("w:type"), "dxa")
        cell_mar.append(node)
    existing_mar = tbl_pr.find(qn("w:tblCellMar"))
    if existing_mar is not None:
        tbl_pr.remove(existing_mar)
    tbl_pr.append(cell_mar)


def _set_cell_width_emu(cell, width_emu: int) -> None:
    cell.width = Emu(max(int(Cm(1.0)), width_emu))
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    # 1 dxa = 635 EMU
    tc_w.set(qn("w:w"), str(max(200, int(round(width_emu / 635.0)))))
    tc_w.set(qn("w:type"), "dxa")


def _try_latex_to_omml(latex_str: str, display: bool = False):
    try:
        from paddlex.inference.common.result.converter.word_converter import (
            _latex_to_omml,
            _strip_latex_markers,
        )
        raw_latex, is_disp = _strip_latex_markers(latex_str)
        if not raw_latex:
            return None
        return _latex_to_omml(raw_latex, display=(display or is_disp))
    except Exception:
        return None


def _get_page_dimensions(res: Any) -> tuple[int, int]:
    width = 0
    height = 0
    try:
        if hasattr(res, "_page_image_width"):
            width = int(res._page_image_width() or 0)
    except Exception:
        pass

    if isinstance(res, dict) or hasattr(res, "get"):
        raw_w = res.get("width", 0)
        raw_h = res.get("height", 0)
        if not width:
            width = int(raw_w[0] if isinstance(raw_w, list) and raw_w else (raw_w or 0))
        height = int(raw_h[0] if isinstance(raw_h, list) and raw_h else (raw_h or 0))

        if (not width or not height) and isinstance(res.get("doc_preprocessor_res"), dict):
            out_img = res["doc_preprocessor_res"].get("output_img")
            if out_img is not None and hasattr(out_img, "shape"):
                height, width = int(out_img.shape[0]), int(out_img.shape[1])

    # Fallback from max block bbox
    if not width or not height:
        blocks = res.get("parsing_res_list", []) if hasattr(res, "get") else []
        xs = [b.bbox[2] for b in blocks if getattr(b, "bbox", None)]
        ys = [b.bbox[3] for b in blocks if getattr(b, "bbox", None)]
        if xs and not width:
            width = int(max(xs) * 1.08)
        if ys and not height:
            height = int(max(ys) * 1.05)

    return max(width, 1000), max(height, 1400)


def _extract_image_lookup(res: Any) -> dict[str, Any]:
    """Build {image_path: PIL.Image} lookup from block images and imgs_in_doc."""
    lookup: dict[str, Any] = {}
    if hasattr(res, "get"):
        for item in res.get("imgs_in_doc", []) or []:
            if isinstance(item, dict) and item.get("path") and item.get("img") is not None:
                lookup[str(item["path"])] = item["img"]
        for block in res.get("parsing_res_list", []) or []:
            b_img = getattr(block, "image", None)
            if isinstance(b_img, dict) and b_img.get("path") and b_img.get("img") is not None:
                lookup[str(b_img["path"])] = b_img["img"]
    return lookup


def _pil_to_png_stream(pil_img) -> BytesIO:
    buf = BytesIO()
    img = pil_img.convert("RGB") if pil_img.mode not in ("RGB", "RGBA", "L") else pil_img
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _infer_alignment(
    label: str,
    bbox: list[int] | None,
    ref_x1: float,
    ref_x2: float,
    *,
    in_column: bool = False,
) -> WD_ALIGN_PARAGRAPH:
    if label in TITLE_LABELS:
        default_align = TITLE_LABELS[label][2]
        if bbox and ref_x2 > ref_x1:
            span = ref_x2 - ref_x1
            left_gap = max(0.0, bbox[0] - ref_x1)
            right_gap = max(0.0, ref_x2 - bbox[2])
            width_ratio = (bbox[2] - bbox[0]) / span
            if width_ratio < 0.85 and abs(left_gap - right_gap) <= span * 0.12 and left_gap > span * 0.06:
                return WD_ALIGN_PARAGRAPH.CENTER
        return default_align

    if label in IMAGE_LABELS or label in FORMULA_LABELS:
        return WD_ALIGN_PARAGRAPH.CENTER

    if bbox and ref_x2 > ref_x1:
        span = ref_x2 - ref_x1
        b_w = bbox[2] - bbox[0]
        width_ratio = b_w / span
        left_gap = max(0.0, bbox[0] - ref_x1)
        right_gap = max(0.0, ref_x2 - bbox[2])

        if width_ratio < 0.80:
            if abs(left_gap - right_gap) <= span * 0.10 and left_gap > span * 0.08:
                return WD_ALIGN_PARAGRAPH.CENTER
            if left_gap > span * 0.25 and right_gap < span * 0.08:
                return WD_ALIGN_PARAGRAPH.RIGHT
            return WD_ALIGN_PARAGRAPH.LEFT

    if in_column:
        return WD_ALIGN_PARAGRAPH.LEFT
    if label in ("text", "abstract", "reference", "ocr", "content"):
        return WD_ALIGN_PARAGRAPH.JUSTIFY
    return WD_ALIGN_PARAGRAPH.LEFT


def _estimate_font_size(label: str, content: str) -> tuple[float, bool]:
    if label in TITLE_LABELS:
        size, bold, _ = TITLE_LABELS[label]
        return float(size), bold
    if label in ("footnote", "vision_footnote", "aside_text"):
        return 10.5, False
    if label in ("header", "footer", "number"):
        return 10.0, False
    stripped = content.strip()
    if stripped.isupper() and len(stripped) <= 120 and "\n" not in stripped:
        return 12.5, True
    return 12.5, False


def _add_html_table(container, html_content: str, image_lookup: dict[str, Any], max_width_emu: int) -> None:
    soup = BeautifulSoup(html_content, "html.parser")
    tr_tags = soup.find_all("tr")
    if not tr_tags:
        return

    # Build grid accounting for rowspan & colspan.
    grid: list[list[dict[str, Any] | None]] = []
    for r_idx, tr in enumerate(tr_tags):
        while len(grid) <= r_idx:
            grid.append([])
        c_idx = 0
        for td in tr.find_all(["td", "th"], recursive=False):
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            try:
                rowspan = max(1, int(td.get("rowspan", 1)))
            except (TypeError, ValueError):
                rowspan = 1
            try:
                colspan = max(1, int(td.get("colspan", 1)))
            except (TypeError, ValueError):
                colspan = 1

            segments: list[tuple[str, str]] = []
            for child in td.children:
                if isinstance(child, NavigableString):
                    txt = _clean_block_text(str(child))
                    if txt:
                        segments.append(("text", txt))
                elif isinstance(child, Tag) and child.name == "img":
                    src = str(child.get("src", "") or "")
                    if src:
                        segments.append(("img", src))
                elif isinstance(child, Tag):
                    txt = _clean_block_text(child.get_text(" ", strip=True))
                    if txt:
                        segments.append(("text", txt))

            cell_spec = {
                "origin": (r_idx, c_idx),
                "rowspan": rowspan,
                "colspan": colspan,
                "is_header": td.name.lower() == "th" or r_idx == 0,
                "segments": segments,
            }

            for dr in range(rowspan):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                while len(grid[r_idx + dr]) < c_idx + colspan:
                    grid[r_idx + dr].append(None)
                for dc in range(colspan):
                    grid[r_idx + dr][c_idx + dc] = cell_spec
            c_idx += colspan

    num_rows = len(grid)
    num_cols = max((len(row) for row in grid), default=0)
    if num_rows == 0 or num_cols == 0:
        return

    table = container.add_table(rows=num_rows, cols=num_cols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    rendered_origins: set[tuple[int, int]] = set()
    col_w = max(int(Cm(1.0)), max_width_emu // max(1, num_cols))

    for r_idx in range(num_rows):
        for c_idx in range(min(num_cols, len(grid[r_idx]))):
            spec = grid[r_idx][c_idx]
            if not spec:
                continue
            origin = spec["origin"]
            if origin in rendered_origins:
                continue
            rendered_origins.add(origin)

            end_r = min(num_rows - 1, r_idx + spec["rowspan"] - 1)
            end_c = min(num_cols - 1, c_idx + spec["colspan"] - 1)
            cell = table.cell(r_idx, c_idx)
            if end_r > r_idx or end_c > c_idx:
                cell.merge(table.cell(end_r, end_c))

            para = cell.paragraphs[0]
            para.paragraph_format.space_before = Pt(1)
            para.paragraph_format.space_after = Pt(1)
            para.paragraph_format.line_spacing = 1.05

            for kind, val in spec["segments"]:
                if kind == "img" and val in image_lookup:
                    img_stream = _pil_to_png_stream(image_lookup[val])
                    para.add_run().add_picture(img_stream, width=Emu(min(col_w, int(Cm(3.5)))))
                elif kind == "text":
                    run = para.add_run(val)
                    _set_run_font(run, size_pt=11.0, bold=bool(spec["is_header"]))


def _render_block(
    container,
    block: dict[str, Any],
    *,
    image_lookup: dict[str, Any],
    ref_x1: float,
    ref_x2: float,
    container_width_emu: int,
    space_before_emu: int = 0,
    in_column: bool = False,
) -> None:
    label = block["label"]
    content = block["content"]
    bbox = block.get("bbox")
    img_obj = block.get("pil_image")

    # 1. Table blocks (HTML from PaddleOCR-VL-1.8)
    if label == "table" and "<table" in content.lower():
        _add_html_table(container, content, image_lookup, container_width_emu)
        return

    # 2. Image / Seal / Chart blocks with cropped PIL image
    if label in IMAGE_LABELS and img_obj is not None:
        para = container.add_paragraph()
        para.alignment = _infer_alignment(label, bbox, ref_x1, ref_x2, in_column=in_column)
        para.paragraph_format.space_before = Emu(max(0, space_before_emu))
        para.paragraph_format.space_after = Pt(2)
        if bbox and ref_x2 > ref_x1:
            ratio = (bbox[2] - bbox[0]) / max(1.0, ref_x2 - ref_x1)
            target_w = int(container_width_emu * max(0.12, min(0.95, ratio)))
        else:
            target_w = min(container_width_emu, int(Cm(4.5)))
        # Cap seals to realistic stamp width (~3.5-4.5 cm)
        if label == "seal":
            target_w = min(target_w, int(Cm(4.5)))
        para.add_run().add_picture(_pil_to_png_stream(img_obj), width=Emu(target_w))

        # If seal also has recognized text, keep it cleanly below only if not empty?
        # On official docs the stamp image itself already shows the seal faithfully.
        return

    # 3. Formula blocks (convert LaTeX to native Word OMML equation when possible)
    if label in FORMULA_LABELS and content:
        para = container.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Emu(max(0, space_before_emu))
        para.paragraph_format.space_after = Pt(3)
        omml = _try_latex_to_omml(content, display=True)
        if omml is not None:
            para._element.append(omml)
        else:
            run = para.add_run(content)
            _set_run_font(run, size_pt=12.0)
        return

    # 4. Text / Heading / List / Footnote blocks
    if not content:
        return

    font_size, is_bold = _estimate_font_size(label, content)
    alignment = _infer_alignment(label, bbox, ref_x1, ref_x2, in_column=in_column)

    # Compute proportional left indent for single-column indented blocks (e.g., bullet lists)
    left_indent_emu = 0
    if not in_column and alignment == WD_ALIGN_PARAGRAPH.LEFT and bbox and ref_x2 > ref_x1:
        offset_ratio = (bbox[0] - ref_x1) / max(1.0, ref_x2 - ref_x1)
        if 0.04 < offset_ratio < 0.45:
            left_indent_emu = int(container_width_emu * offset_ratio)

    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    for line_idx, line in enumerate(lines):
        # Strip leading markdown heading markers if present inside block content
        clean_line = re.sub(r"^#{1,6}\s+", "", line)
        para = container.add_paragraph()
        para.alignment = alignment
        para.paragraph_format.line_spacing = 1.12
        para.paragraph_format.space_before = Emu(max(0, space_before_emu)) if line_idx == 0 else Pt(1)
        para.paragraph_format.space_after = Pt(2)
        if left_indent_emu > 0:
            para.paragraph_format.left_indent = Emu(left_indent_emu)

        # Support inline $...$ formulas inside prose paragraphs.
        if "$" in clean_line and INLINE_FORMULA_RE.search(clean_line):
            last = 0
            for m in INLINE_FORMULA_RE.finditer(clean_line):
                if m.start() > last:
                    r = para.add_run(clean_line[last : m.start()])
                    _set_run_font(r, size_pt=font_size, bold=is_bold)
                omml = _try_latex_to_omml(m.group(0), display=False)
                if omml is not None:
                    para._element.append(omml)
                else:
                    r = para.add_run(m.group(0))
                    _set_run_font(r, size_pt=font_size, bold=is_bold)
                last = m.end()
            if last < len(clean_line):
                r = para.add_run(clean_line[last:])
                _set_run_font(r, size_pt=font_size, bold=is_bold)
        else:
            run = para.add_run(clean_line)
            _set_run_font(run, size_pt=font_size, bold=is_bold)


def _split_horizontal_bands(blocks: list[dict[str, Any]], y_tol: float = 6.0) -> list[list[dict[str, Any]]]:
    """Partition page blocks into vertically disjoint horizontal bands (XY-cut Y-pass)."""
    ordered = sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    bands: list[list[dict[str, Any]]] = []
    cur_band: list[dict[str, Any]] = []
    cur_max_y2 = -1.0

    for blk in ordered:
        y1, y2 = blk["bbox"][1], blk["bbox"][3]
        if not cur_band:
            cur_band = [blk]
            cur_max_y2 = y2
        elif y1 < cur_max_y2 - y_tol:
            cur_band.append(blk)
            cur_max_y2 = max(cur_max_y2, y2)
        else:
            bands.append(cur_band)
            cur_band = [blk]
            cur_max_y2 = y2

    if cur_band:
        bands.append(cur_band)
    return bands


def _split_vertical_columns(band: list[dict[str, Any]], page_width: int) -> list[list[dict[str, Any]]]:
    """Partition a horizontal band into side-by-side X-columns if clearly separated."""
    if len(band) <= 1:
        return [band]

    x_tol = max(6.0, page_width * 0.008)
    ordered = sorted(band, key=lambda b: (b["bbox"][0], b["bbox"][1]))
    cols: list[list[dict[str, Any]]] = []
    cur_col: list[dict[str, Any]] = []
    cur_max_x2 = -1.0

    for blk in ordered:
        x1, x2 = blk["bbox"][0], blk["bbox"][2]
        if not cur_col:
            cur_col = [blk]
            cur_max_x2 = x2
        elif x1 < cur_max_x2 - x_tol:
            cur_col.append(blk)
            cur_max_x2 = max(cur_max_x2, x2)
        else:
            cols.append(sorted(cur_col, key=lambda b: b["bbox"][1]))
            cur_col = [blk]
            cur_max_x2 = x2

    if cur_col:
        cols.append(sorted(cur_col, key=lambda b: b["bbox"][1]))

    # Limit layout tables to realistic column counts (2-4 columns)
    if len(cols) > 4:
        return [sorted(band, key=lambda b: (b["bbox"][1], b["bbox"][0]))]
    return cols


def build_layout_preserving_docx(
    v18_results: list[Any],
    output_path: Path | None = None,
    *,
    page_block_overrides: dict[int, dict[int, str]] | None = None,
) -> bytes:
    """Build a PDF-structure-preserving Word document (.docx) from PaddleOCR-VL-1.8 results.

    Preserves:
    - A4 portrait / landscape orientation and page margins proportional to the PDF
    - Exact page boundaries (one Word section per PDF page)
    - Side-by-side multi-column regions (headers, 'Nơi nhận' + signature/seal) via borderless tables
    - Native Word tables with colspan/rowspan merging for HTML tables
    - Embedded cropped images, red stamps/seals, and QR codes sized from original bboxes
    - Native Word OMML equations for formulas
    - Standard Vietnamese Times New Roman typography
    """
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12.5)
    normal_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    overrides = page_block_overrides or {}

    for page_idx, res in enumerate(v18_results, start=1):
        section = doc.sections[0] if page_idx == 1 else doc.add_section(WD_SECTION.NEW_PAGE)
        page_w, page_h = _get_page_dimensions(res)
        is_landscape = page_w > page_h * 1.2

        page_w_emu = A4_PORTRAIT_H if is_landscape else A4_PORTRAIT_W
        page_h_emu = A4_PORTRAIT_W if is_landscape else A4_PORTRAIT_H
        section.orientation = WD_ORIENT.LANDSCAPE if is_landscape else WD_ORIENT.PORTRAIT
        section.page_width = Emu(page_w_emu)
        section.page_height = Emu(page_h_emu)

        image_lookup = _extract_image_lookup(res)
        raw_blocks = res.get("parsing_res_list", []) if hasattr(res, "get") else []
        page_ov = overrides.get(page_idx, {})

        header_blocks: list[dict[str, Any]] = []
        footer_blocks: list[dict[str, Any]] = []
        body_blocks: list[dict[str, Any]] = []

        for blk_idx, blk in enumerate(raw_blocks):
            label = str(getattr(blk, "label", "text") or "text")
            if label == "aside_text":
                continue

            raw_content = page_ov.get(blk_idx, getattr(blk, "content", "") or "")
            content = _clean_block_text(raw_content) if label != "table" else (raw_content or "").strip()
            bbox = list(blk.bbox[:4]) if getattr(blk, "bbox", None) else [0, 0, page_w, 40]

            b_img = getattr(blk, "image", None)
            pil_img = None
            if isinstance(b_img, dict):
                pil_img = b_img.get("img") or image_lookup.get(str(b_img.get("path", "")))

            # Classify standalone page numbers into header/footer based on vertical position
            if label == "number":
                y_mid = (bbox[1] + bbox[3]) / 2.0
                if y_mid < page_h * 0.10:
                    label = "header"
                elif y_mid > page_h * 0.88:
                    label = "footer"
                else:
                    label = "text"

            item = {
                "idx": blk_idx,
                "label": label,
                "content": content,
                "bbox": bbox,
                "pil_image": pil_img,
            }

            if label in HEADER_LABELS:
                header_blocks.append(item)
            elif label in FOOTER_LABELS:
                footer_blocks.append(item)
            else:
                if content or pil_img is not None:
                    body_blocks.append(item)

        # Compute page margins proportionally from body content bounding box
        scale_x = page_w_emu / float(max(1, page_w))
        scale_y = page_h_emu / float(max(1, page_h))

        if body_blocks:
            content_x1 = min(b["bbox"][0] for b in body_blocks)
            content_x2 = max(b["bbox"][2] for b in body_blocks)
            content_y1 = min(b["bbox"][1] for b in body_blocks)
            content_y2 = max(b["bbox"][3] for b in body_blocks)

            left_m = max(MIN_MARGIN_EMU, min(MAX_MARGIN_EMU, int(content_x1 * scale_x)))
            right_m = max(MIN_MARGIN_EMU, min(MAX_MARGIN_EMU, int((page_w - content_x2) * scale_x)))
            top_m = max(MIN_MARGIN_EMU, min(MAX_MARGIN_EMU, int(content_y1 * scale_y)))
            bottom_m = max(MIN_MARGIN_EMU, min(MAX_MARGIN_EMU, int((page_h - content_y2) * scale_y)))
        else:
            content_x1, content_x2 = 0.0, float(page_w)
            left_m = right_m = top_m = bottom_m = int(Cm(2.0))

        section.left_margin = Emu(left_m)
        section.right_margin = Emu(right_m)
        section.top_margin = Emu(top_m)
        section.bottom_margin = Emu(bottom_m)
        usable_w_emu = max(int(Cm(10.0)), page_w_emu - left_m - right_m)

        # Render section header / footer cleanly
        if header_blocks:
            section.header.is_linked_to_previous = False
            for hb in sorted(header_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
                if hb["content"]:
                    hp = section.header.add_paragraph()
                    hp.alignment = _infer_alignment("header", hb["bbox"], 0, page_w)
                    run = hp.add_run(hb["content"])
                    _set_run_font(run, size_pt=10.0)
        if footer_blocks:
            section.footer.is_linked_to_previous = False
            for fb in sorted(footer_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0])):
                if fb["content"]:
                    fp = section.footer.add_paragraph()
                    fp.alignment = _infer_alignment("footer", fb["bbox"], 0, page_w)
                    run = fp.add_run(fb["content"])
                    _set_run_font(run, size_pt=10.0)

        # XY-cut layout reconstruction: horizontal bands -> side-by-side columns
        bands = _split_horizontal_bands(body_blocks)
        prev_band_y2: float | None = None

        for band in bands:
            band_y1 = min(b["bbox"][1] for b in band)
            band_y2 = max(b["bbox"][3] for b in band)
            gap_emu = 0
            if prev_band_y2 is not None:
                gap_px = max(0.0, band_y1 - prev_band_y2)
                gap_emu = min(int(Cm(1.2)), int(gap_px * scale_y * 0.65))
            prev_band_y2 = band_y2

            columns = _split_vertical_columns(band, page_w)

            if len(columns) >= 2:
                # Render side-by-side multi-column region as a borderless Word table!
                # Preserve exact horizontal proportions from PDF bboxes.
                col_bounds = [
                    (min(b["bbox"][0] for b in col), max(b["bbox"][2] for b in col))
                    for col in columns
                ]
                band_span_x = max(1.0, content_x2 - content_x1)

                # Compute proportional widths including half-gaps between columns.
                col_widths_emu: list[int] = []
                for idx, (cx1, cx2) in enumerate(col_bounds):
                    left_edge = content_x1 if idx == 0 else (col_bounds[idx - 1][1] + cx1) / 2.0
                    right_edge = content_x2 if idx == len(col_bounds) - 1 else (cx2 + col_bounds[idx + 1][0]) / 2.0
                    ratio = max(0.15, (right_edge - left_edge) / band_span_x)
                    col_widths_emu.append(int(usable_w_emu * ratio))

                # Normalize so sum equals usable_w_emu.
                total_w = sum(col_widths_emu) or 1
                col_widths_emu = [int(w * usable_w_emu / total_w) for w in col_widths_emu]

                layout_tbl = doc.add_table(rows=1, cols=len(columns))
                layout_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                layout_tbl.autofit = False
                _set_table_borders_none(layout_tbl)

                for col_idx, col_blocks in enumerate(columns):
                    cell = layout_tbl.cell(0, col_idx)
                    col_w_emu = col_widths_emu[col_idx]
                    _set_cell_width_emu(cell, col_w_emu)
                    # Clear the default empty paragraph inside new table cell if we add blocks
                    col_x1, col_x2 = col_bounds[col_idx]
                    prev_cy2: float | None = None
                    for blk in col_blocks:
                        c_gap = 0
                        if prev_cy2 is not None:
                            c_gap = min(int(Cm(0.6)), int(max(0.0, blk["bbox"][1] - prev_cy2) * scale_y * 0.5))
                        prev_cy2 = blk["bbox"][3]
                        _render_block(
                            cell,
                            blk,
                            image_lookup=image_lookup,
                            ref_x1=col_x1,
                            ref_x2=col_x2,
                            container_width_emu=max(int(Cm(2.0)), col_w_emu - int(Cm(0.25))),
                            space_before_emu=c_gap,
                            in_column=True,
                        )
                    # Remove initial blank placeholder paragraph if blocks were added.
                    if len(cell.paragraphs) > 1 and not cell.paragraphs[0].text.strip() and not cell.paragraphs[0].runs:
                        p0 = cell.paragraphs[0]._element
                        p0.getparent().remove(p0)
            else:
                # Single-column band
                single_blocks = columns[0]
                prev_sy2: float | None = None
                for b_idx, blk in enumerate(single_blocks):
                    b_gap = gap_emu if b_idx == 0 else 0
                    if b_idx > 0 and prev_sy2 is not None:
                        b_gap = min(int(Cm(0.8)), int(max(0.0, blk["bbox"][1] - prev_sy2) * scale_y * 0.6))
                    prev_sy2 = blk["bbox"][3]
                    _render_block(
                        doc,
                        blk,
                        image_lookup=image_lookup,
                        ref_x1=content_x1,
                        ref_x2=content_x2,
                        container_width_emu=usable_w_emu,
                        space_before_emu=b_gap,
                        in_column=False,
                    )

    buf = BytesIO()
    doc.save(buf)
    docx_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(docx_bytes)
        LOGGER.info("Layout-preserving Word document saved to: %s (%d bytes)", output_path, len(docx_bytes))
    return docx_bytes
