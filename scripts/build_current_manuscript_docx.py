#!/usr/bin/env python3
"""Build the current HAR Markdown manuscript as a styled DOCX."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "paper" / "current_manuscript.md"
OUTPUT = ROOT / "docs" / "paper" / "current_manuscript.docx"

NAVY = RGBColor(23, 37, 58)
BLUE = RGBColor(47, 111, 173)
MUTED = RGBColor(83, 101, 122)
LIGHT_BLUE = "EAF3FA"
LIGHT_GRAY = "F4F6F8"
WHITE = "FFFFFF"


def set_run_font(
    run,
    *,
    name: str = "Calibri",
    size: float | None = None,
    color: RGBColor | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_margins(cell, *, top: int = 90, start: int = 120, bottom: int = 90, end: int = 120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_table_geometry(table, widths_dxa: list[int]) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for cell, width in zip(row.cells, widths_dxa):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            cell.width = Inches(width / 1440)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    value = OxmlElement("w:t")
    value.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instr, separate, value, end):
        run._r.append(node)
    set_run_font(run, size=9, color=MUTED)


def set_numbered_item_value(document: Document, paragraph, value: int) -> None:
    """Give each Markdown-numbered item its literal value instead of inheriting a prior list."""
    numbering = document.part.numbering_part.element
    num_ids = [
        int(node.get(qn("w:numId")))
        for node in numbering.findall(qn("w:num"))
    ]
    num_id = max(num_ids, default=0) + 1
    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    abstract = OxmlElement("w:abstractNumId")
    abstract.set(qn("w:val"), "7")
    override = OxmlElement("w:lvlOverride")
    override.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:startOverride")
    start.set(qn("w:val"), str(value))
    override.append(start)
    num.extend((abstract, override))
    numbering.append(num)

    num_pr = paragraph._p.get_or_add_pPr().get_or_add_numPr()
    level = OxmlElement("w:ilvl")
    level.set(qn("w:val"), "0")
    direct_num = OxmlElement("w:numId")
    direct_num.set(qn("w:val"), str(num_id))
    num_pr.extend((level, direct_num))


INLINE_TOKEN = re.compile(r"(\*\*.+?\*\*|`.+?`|\*[^*].+?\*)")
URL_TOKEN = re.compile(r"(https?://\S+)")


def add_inline(paragraph, value: str, *, default_size: float = 11) -> None:
    for part in INLINE_TOKEN.split(value):
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        code = part.startswith("`") and part.endswith("`")
        italic = part.startswith("*") and part.endswith("*") and not bold
        plain = part[2:-2] if bold else part[1:-1] if code or italic else part
        url_parts = URL_TOKEN.split(plain)
        for url_part in url_parts:
            if not url_part:
                continue
            run = paragraph.add_run(url_part)
            set_run_font(
                run,
                name="Consolas" if code else "Calibri",
                size=9.5 if code else default_size,
                color=BLUE if url_part.startswith(("http://", "https://")) else NAVY,
                bold=bold,
                italic=italic,
            )
            if url_part.startswith(("http://", "https://")):
                run.font.underline = True


def configure_styles(document: Document) -> None:
    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = NAVY
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.333

    for name, size, before, after, color in (
        ("Heading 1", 16, 18, 10, BLUE),
        ("Heading 2", 13, 12, 6, BLUE),
        ("Heading 3", 12, 8, 4, NAVY),
    ):
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    caption = styles["Caption"]
    caption.font.name = "Calibri"
    caption._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    caption.font.size = Pt(9)
    caption.font.color.rgb = MUTED
    caption.font.italic = True
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(10)
    caption.paragraph_format.line_spacing = 1.1


def parse_table(lines: list[str], index: int) -> tuple[list[list[str]], int]:
    rows = []
    while index < len(lines) and lines[index].strip().startswith("|"):
        cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            rows.append(cells)
        index += 1
    return rows, index


def table_widths(column_count: int) -> list[int]:
    patterns = {
        2: [3600, 5760],
        3: [5000, 2180, 2180],
        4: [4100, 1750, 1750, 1760],
        5: [3300, 1515, 1515, 1515, 1515],
    }
    if column_count in patterns:
        return patterns[column_count]
    base = 9360 // column_count
    widths = [base] * column_count
    widths[-1] += 9360 - sum(widths)
    return widths


def add_table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    column_count = len(rows[0])
    table = document.add_table(rows=len(rows), cols=column_count)
    table.style = "Table Grid"
    set_table_geometry(table, table_widths(column_count))
    for row_index, (word_row, values) in enumerate(zip(table.rows, rows)):
        prevent_row_split(word_row)
        if row_index == 0:
            set_repeat_table_header(word_row)
        for column_index, (cell, value) in enumerate(zip(word_row.cells, values)):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            set_cell_shading(cell, LIGHT_BLUE if row_index == 0 else WHITE)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if column_index == 0
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.1
            add_inline(paragraph, value, default_size=9)
            if row_index == 0:
                for run in paragraph.runs:
                    run.bold = True
                    run.font.color.rgb = NAVY
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)


def add_callout(document: Document, value: str) -> None:
    paragraph = document.add_paragraph()
    p_pr = paragraph._p.get_or_add_pPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), LIGHT_GRAY)
    p_pr.append(shading)
    borders = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), "2F6FAD")
    borders.append(left)
    p_pr.append(borders)
    paragraph.paragraph_format.left_indent = Inches(0.18)
    paragraph.paragraph_format.right_indent = Inches(0.12)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(10)
    add_inline(paragraph, value)


def add_figure(document: Document, alt: str, path_text: str) -> None:
    path = SOURCE.parent / path_text
    if path.suffix.lower() == ".svg":
        path = path.with_suffix(".png")
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(6.35))


def build() -> None:
    lines = SOURCE.read_text().splitlines()
    document = Document()
    document.core_properties.author = "Zachary Wilson"
    document.core_properties.last_modified_by = "Zachary Wilson"
    document.core_properties.title = (
        "Evidence-Gated Multimodal Recognition of Fine-Grained Industrial Assembly Actions"
    )
    document.core_properties.subject = "Human activity recognition research manuscript"
    document.core_properties.comments = "Working research manuscript."
    document.core_properties.created = datetime(2026, 7, 24)
    document.core_properties.modified = datetime(2026, 7, 24)
    section = document.sections[0]
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.35)
    configure_styles(document)

    header = section.header.paragraphs[0]
    header.text = "Evidence-Gated Multimodal Industrial Action Recognition"
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_run_font(header.runs[0], size=8.5, color=MUTED)
    add_page_number(section.footer.paragraphs[0])

    title_done = False
    index = 0
    paragraph_buffer: list[str] = []
    in_code = False
    code_buffer: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_buffer
        if not paragraph_buffer:
            return
        value = " ".join(part.strip() for part in paragraph_buffer)
        paragraph = document.add_paragraph()
        add_inline(paragraph, value)
        paragraph_buffer = []

    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if stripped.startswith("```"):
            flush_paragraph()
            if not in_code:
                in_code = True
                code_buffer = []
            else:
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.left_indent = Inches(0.2)
                paragraph.paragraph_format.right_indent = Inches(0.2)
                paragraph.paragraph_format.space_after = Pt(8)
                for line in code_buffer:
                    run = paragraph.add_run(line + "\n")
                    set_run_font(run, name="Consolas", size=8.5, color=NAVY)
                in_code = False
            index += 1
            continue
        if in_code:
            code_buffer.append(raw)
            index += 1
            continue
        if not stripped:
            flush_paragraph()
            index += 1
            continue
        if stripped.startswith("|") and index + 1 < len(lines) and lines[index + 1].strip().startswith("|"):
            flush_paragraph()
            rows, index = parse_table(lines, index)
            add_table(document, rows)
            continue
        image_match = re.fullmatch(r"!\[(.+?)\]\((.+?)\)", stripped)
        if image_match:
            flush_paragraph()
            add_figure(document, image_match.group(1), image_match.group(2))
            index += 1
            continue
        if stripped.startswith("# "):
            flush_paragraph()
            if not title_done:
                paragraph = document.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_before = Pt(10)
                paragraph.paragraph_format.space_after = Pt(10)
                paragraph.paragraph_format.keep_with_next = True
                run = paragraph.add_run(stripped[2:])
                set_run_font(run, size=24, color=NAVY, bold=True)
                title_done = True
            else:
                document.add_heading(stripped[2:], level=1)
            index += 1
            continue
        heading_match = re.fullmatch(r"(#{2,4})\s+(.+)", stripped)
        if heading_match:
            flush_paragraph()
            level = min(len(heading_match.group(1)) - 1, 3)
            heading_text = heading_match.group(2)
            if heading_text in {"References", "Appendix A. Evidence-status matrix"}:
                document.add_page_break()
            document.add_heading(heading_text, level=level)
            index += 1
            continue
        if stripped.startswith("> "):
            flush_paragraph()
            parts = [stripped[2:]]
            index += 1
            while index < len(lines) and lines[index].strip().startswith(">"):
                parts.append(lines[index].strip().lstrip(">").strip())
                index += 1
            add_callout(document, " ".join(parts))
            continue
        if re.fullmatch(r"\*\*.+\*\*", stripped) and not stripped.startswith("**Keywords"):
            flush_paragraph()
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(4)
            run = paragraph.add_run(stripped.strip("*"))
            set_run_font(run, size=11, color=MUTED, bold=True)
            index += 1
            continue
        if stripped.startswith("- "):
            flush_paragraph()
            paragraph = document.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.line_spacing = 1.208
            add_inline(paragraph, stripped[2:])
            index += 1
            continue
        numbered_match = re.match(r"^(\d+)\.\s+(.+)", stripped)
        if numbered_match:
            flush_paragraph()
            paragraph = document.add_paragraph(style="List Number")
            set_numbered_item_value(document, paragraph, int(numbered_match.group(1)))
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.line_spacing = 1.208
            add_inline(paragraph, numbered_match.group(2))
            index += 1
            continue
        if stripped.startswith("*Figure") or stripped.startswith("*Table"):
            flush_paragraph()
            caption_parts = [stripped]
            index += 1
            while not caption_parts[-1].endswith("*") and index < len(lines):
                caption_parts.append(lines[index].strip())
                index += 1
            paragraph = document.add_paragraph(style="Caption")
            add_inline(
                paragraph,
                " ".join(caption_parts).strip().strip("*"),
                default_size=9,
            )
            continue
        if stripped.startswith("\\[") or stripped.endswith("\\]"):
            flush_paragraph()
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(paragraph, stripped.strip("\\[]"))
            index += 1
            continue
        paragraph_buffer.append(raw)
        index += 1

    flush_paragraph()
    document.save(OUTPUT)
    print(f"PASS: wrote {OUTPUT}")


if __name__ == "__main__":
    build()
