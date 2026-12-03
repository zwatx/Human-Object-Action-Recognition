#!/usr/bin/env python3
"""Build the publication-style HAR manuscript as a deterministic DOCX."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "paper" / "causal_skeleton_appearance_paper.md"
OUTPUT = ROOT / "docs" / "paper" / "causal_skeleton_appearance_paper.docx"

# Base preset: narrative_proposal. Named override: academic_manuscript.
# The override keeps the preset's Letter/1-inch geometry and restrained tables
# while using conventional manuscript typography and compact paragraph rhythm.
INK = RGBColor(20, 24, 28)
MUTED = RGBColor(88, 96, 104)
LINK = RGBColor(27, 82, 138)
TABLE_HEADER = "ECEFF1"
TABLE_BODY = "FFFFFF"
TABLE_BORDER = "AEB6BF"
USABLE_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120

INLINE_TOKEN = re.compile(
    r"(\[[^\]]+\]\(https?://[^)]+\)|\*\*.+?\*\*|`.+?`|\*[^*].+?\*)"
)


def set_run_font(
    run,
    *,
    name: str = "Times New Roman",
    size: float | None = None,
    color: RGBColor | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
) -> None:
    run.font.name = name
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    r_fonts.set(qn("w:ascii"), name)
    r_fonts.set(qn("w:hAnsi"), name)
    r_fonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_widow_control(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    node = p_pr.find(qn("w:widowControl"))
    if node is None:
        node = OxmlElement("w:widowControl")
        p_pr.append(node)
    node.set(qn("w:val"), "1")


def add_hyperlink(paragraph, label: str, url: str, *, size: float) -> None:
    relationship_id = paragraph.part.relate_to(
        url,
        RELATIONSHIP_TYPE.HYPERLINK,
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relationship_id)
    run = OxmlElement("w:r")
    run_properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1B528A")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), "Times New Roman")
    fonts.set(qn("w:hAnsi"), "Times New Roman")
    font_size = OxmlElement("w:sz")
    font_size.set(qn("w:val"), str(round(size * 2)))
    font_size_complex = OxmlElement("w:szCs")
    font_size_complex.set(qn("w:val"), str(round(size * 2)))
    for node in (fonts, color, underline, font_size, font_size_complex):
        run_properties.append(node)
    run.append(run_properties)
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_inline(paragraph, value: str, *, default_size: float = 10.5) -> None:
    for part in INLINE_TOKEN.split(value):
        if not part:
            continue
        link_match = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", part)
        if link_match:
            add_hyperlink(
                paragraph,
                link_match.group(1),
                link_match.group(2),
                size=default_size,
            )
            continue
        bold = part.startswith("**") and part.endswith("**")
        code = part.startswith("`") and part.endswith("`")
        italic = part.startswith("*") and part.endswith("*") and not bold
        plain = part[2:-2] if bold else part[1:-1] if code or italic else part
        run = paragraph.add_run(plain)
        set_run_font(
            run,
            name="Courier New" if code else "Times New Roman",
            size=9 if code else default_size,
            color=INK,
            bold=bold,
            italic=italic,
        )


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run()
    for element_name, value in (
        ("w:fldChar", "begin"),
        ("w:instrText", " PAGE "),
        ("w:fldChar", "separate"),
        ("w:t", "1"),
        ("w:fldChar", "end"),
    ):
        element = OxmlElement(element_name)
        if element_name == "w:fldChar":
            element.set(qn("w:fldCharType"), value)
        else:
            element.text = value
        run._r.append(element)
    set_run_font(run, size=8.5, color=MUTED)


def configure_styles(document: Document) -> None:
    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.widow_control = True

    for name, size, before, after, bold, italic in (
        ("Heading 1", 12, 12, 5, True, False),
        ("Heading 2", 10.5, 9, 3, True, True),
        ("Heading 3", 10.5, 7, 3, True, False),
    ):
        style = styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
        style.font.size = Pt(size)
        style.font.bold = bold
        style.font.italic = italic
        style.font.color.rgb = INK
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.widow_control = True

    caption = styles["Caption"]
    caption.font.name = "Times New Roman"
    caption._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    caption._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    caption.font.size = Pt(8.5)
    caption.font.color.rgb = INK
    caption.font.italic = False
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(7)
    caption.paragraph_format.line_spacing = 1.0
    caption.paragraph_format.widow_control = True


def set_cell_margins(
    cell,
    *,
    top: int = 80,
    start: int = 120,
    bottom: int = 80,
    end: int = 120,
) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    margins = tc_pr.first_child_found_in("w:tcMar")
    if margins is None:
        margins = OxmlElement("w:tcMar")
        tc_pr.append(margins)
    for name, value in (
        ("top", top),
        ("start", start),
        ("bottom", bottom),
        ("end", end),
    ):
        node = margins.find(qn(f"w:{name}"))
        if node is None:
            node = OxmlElement(f"w:{name}")
            margins.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:cantSplit")
    node.set(qn("w:val"), "true")
    tr_pr.append(node)


def set_repeat_table_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    node = OxmlElement("w:tblHeader")
    node.set(qn("w:val"), "true")
    tr_pr.append(node)


def set_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        border = borders.find(qn(f"w:{edge}"))
        if border is None:
            border = OxmlElement(f"w:{edge}")
            borders.append(border)
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "6")
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), TABLE_BORDER)


def set_table_geometry(table, widths_dxa: list[int]) -> None:
    if sum(widths_dxa) != USABLE_WIDTH_DXA:
        raise ValueError(f"table widths must sum to {USABLE_WIDTH_DXA}: {widths_dxa}")
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(USABLE_WIDTH_DXA))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(TABLE_INDENT_DXA))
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
    set_table_borders(table)


def table_widths(column_count: int) -> list[int]:
    patterns = {
        2: [3000, 6360],
        3: [4400, 2480, 2480],
        4: [3300, 1760, 2200, 2100],
        5: [3300, 1515, 1515, 1515, 1515],
        6: [2700, 1332, 1332, 1332, 1332, 1332],
    }
    if column_count not in patterns:
        base = USABLE_WIDTH_DXA // column_count
        widths = [base] * column_count
        widths[-1] += USABLE_WIDTH_DXA - sum(widths)
        return widths
    return patterns[column_count]


def parse_table(lines: list[str], index: int) -> tuple[list[list[str]], int]:
    rows: list[list[str]] = []
    while index < len(lines) and lines[index].strip().startswith("|"):
        cells = [
            cell.strip()
            for cell in lines[index].strip().strip("|").split("|")
        ]
        if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            rows.append(cells)
        index += 1
    return rows, index


def add_table(document: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    column_count = len(rows[0])
    if any(len(row) != column_count for row in rows):
        raise ValueError("table rows have inconsistent column counts")
    table = document.add_table(rows=len(rows), cols=column_count)
    set_table_geometry(table, table_widths(column_count))
    for row_index, (word_row, values) in enumerate(zip(table.rows, rows)):
        prevent_row_split(word_row)
        if row_index == 0:
            set_repeat_table_header(word_row)
        for column_index, (cell, value) in enumerate(zip(word_row.cells, values)):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            set_cell_shading(cell, TABLE_HEADER if row_index == 0 else TABLE_BODY)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if column_index == 0
                else WD_ALIGN_PARAGRAPH.CENTER
            )
            paragraph.paragraph_format.space_before = Pt(0)
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.keep_together = True
            set_widow_control(paragraph)
            add_inline(paragraph, value, default_size=8.3)
            if row_index == 0:
                for run in paragraph.runs:
                    run.bold = True
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)


def add_figure(document: Document, path_text: str, *, alt_text: str) -> None:
    path = SOURCE.parent / path_text
    if path.suffix.lower() == ".svg":
        path = path.with_suffix(".png")
    if not path.is_file():
        raise FileNotFoundError(path)
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(6.3))
    for properties in run._r.xpath(".//wp:docPr"):
        properties.set("descr", alt_text)
        properties.set("title", alt_text)


def add_caption(document: Document, value: str, *, table_caption: bool) -> None:
    paragraph = document.add_paragraph(style="Caption")
    paragraph.paragraph_format.keep_with_next = table_caption
    paragraph.paragraph_format.keep_together = True
    add_inline(paragraph, value, default_size=8.5)


def build() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    lines = SOURCE.read_text().splitlines()
    document = Document()
    document.core_properties.author = "Zachary Wilson"
    document.core_properties.last_modified_by = "Zachary Wilson"
    document.core_properties.title = (
        "From Trimmed Clips to Causal Streams: Evidence-Gated "
        "Skeleton-Appearance Fusion for Industrial Action Recognition"
    )
    document.core_properties.subject = (
        "Causal multimodal industrial human action recognition"
    )
    document.core_properties.comments = "Publication-style research manuscript."
    document.core_properties.created = datetime(2026, 7, 27)
    document.core_properties.modified = datetime(2026, 7, 27)

    section = document.sections[0]
    section.top_margin = Inches(0.82)
    section.bottom_margin = Inches(0.78)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.4)
    section.footer_distance = Inches(0.4)
    configure_styles(document)

    header = section.header.paragraphs[0]
    header.text = "From Trimmed Clips to Causal Streams"
    header.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_run_font(header.runs[0], size=8.2, color=MUTED)
    add_page_number(section.footer.paragraphs[0])

    title_done = False
    author_done = False
    in_abstract = False
    in_references = False
    index = 0
    paragraph_buffer: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_buffer
        if not paragraph_buffer:
            return
        value = " ".join(part.strip() for part in paragraph_buffer)
        paragraph = document.add_paragraph()
        if in_abstract:
            paragraph.paragraph_format.left_indent = Inches(0.18)
            paragraph.paragraph_format.right_indent = Inches(0.18)
            paragraph.paragraph_format.line_spacing = 1.08
            paragraph.paragraph_format.space_after = Pt(5)
            add_inline(paragraph, value, default_size=9.5)
        elif in_references:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.left_indent = Inches(0.28)
            paragraph.paragraph_format.first_line_indent = Inches(-0.28)
            paragraph.paragraph_format.space_after = Pt(4)
            paragraph.paragraph_format.line_spacing = 1.0
            add_inline(paragraph, value, default_size=8.8)
        else:
            add_inline(paragraph, value)
            if "`" in value and (
                "/" in value or ".json" in value or ".mjs" in value
            ):
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        set_widow_control(paragraph)
        paragraph_buffer = []

    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        if not stripped:
            flush_paragraph()
            index += 1
            continue
        if (
            stripped.startswith("|")
            and index + 1 < len(lines)
            and lines[index + 1].strip().startswith("|")
        ):
            flush_paragraph()
            rows, index = parse_table(lines, index)
            add_table(document, rows)
            continue
        image_match = re.fullmatch(r"!\[(.+?)\]\((.+?)\)", stripped)
        if image_match:
            flush_paragraph()
            add_figure(
                document,
                image_match.group(2),
                alt_text=image_match.group(1),
            )
            index += 1
            continue
        if stripped.startswith("# "):
            flush_paragraph()
            if title_done:
                document.add_heading(stripped[2:], level=1)
            else:
                paragraph = document.add_paragraph()
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.space_before = Pt(8)
                paragraph.paragraph_format.space_after = Pt(8)
                paragraph.paragraph_format.keep_with_next = True
                run = paragraph.add_run(stripped[2:])
                set_run_font(run, size=19, color=INK, bold=True)
                title_done = True
            index += 1
            continue
        heading_match = re.fullmatch(r"(#{2,4})\s+(.+)", stripped)
        if heading_match:
            flush_paragraph()
            heading_text = heading_match.group(2)
            in_abstract = heading_text == "Abstract"
            if heading_text != "Abstract":
                in_abstract = False
            if heading_text == "References":
                in_references = True
            else:
                in_references = False
            if heading_text == "9. Conclusion":
                document.add_page_break()
            level = min(len(heading_match.group(1)) - 1, 3)
            heading = document.add_heading(heading_text, level=level)
            if heading_text == "Abstract":
                heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
                heading.paragraph_format.space_before = Pt(4)
                heading.paragraph_format.space_after = Pt(5)
            index += 1
            continue
        if (
            re.fullmatch(r"\*\*.+\*\*", stripped)
            and not stripped.startswith("**Index Terms")
            and not author_done
        ):
            flush_paragraph()
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(9)
            paragraph.paragraph_format.keep_with_next = True
            add_inline(paragraph, stripped, default_size=11)
            author_done = True
            index += 1
            continue
        if stripped.startswith("**Index Terms"):
            flush_paragraph()
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(1)
            paragraph.paragraph_format.space_after = Pt(9)
            add_inline(paragraph, stripped, default_size=9.3)
            index += 1
            continue
        if stripped.startswith("*Figure") or stripped.startswith("*Table"):
            flush_paragraph()
            caption_parts = [stripped]
            index += 1
            while not caption_parts[-1].endswith("*") and index < len(lines):
                caption_parts.append(lines[index].strip())
                index += 1
            caption_text = " ".join(caption_parts).strip().strip("*")
            add_caption(
                document,
                caption_text,
                table_caption=caption_text.startswith("Table"),
            )
            continue
        if stripped.startswith("$$") and stripped.endswith("$$"):
            flush_paragraph()
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.space_after = Pt(6)
            run = paragraph.add_run(stripped.strip("$").strip())
            set_run_font(run, name="Cambria Math", size=10.5, color=INK, italic=True)
            index += 1
            continue
        paragraph_buffer.append(raw)
        index += 1

    flush_paragraph()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT)
    print(f"PASS: wrote {OUTPUT}")


if __name__ == "__main__":
    build()
