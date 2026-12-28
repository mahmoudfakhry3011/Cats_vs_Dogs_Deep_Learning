"""Build the editable Word graduation report for the Cats vs Dogs project.

The script reads the verified project artifacts (evaluation metrics, training
histories, metadata and the dataset manifest) from ``D:\\Cats_vs_Dogs_storage``,
reuses the charts in ``outputs`` and the application screenshots, and writes
``Cats_vs_Dogs_Graduation_Report.docx`` to the project root.

Usage (from any directory):
    D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe scripts\\build_report.py
    ... scripts\\build_report.py --output "C:\\some\\path\\report.docx"

The script only reads checkpoints/metadata/artifacts; it never modifies the
dataset, the model checkpoints or the recorded evaluation outputs.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from docx import Document  # noqa: E402
from docx.enum.style import WD_STYLE_TYPE  # noqa: E402
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

# --------------------------------------------------------------------------
# Paths and verified data (read-only)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_ROOT = Path(os.environ.get("CATS_DOGS_STORAGE", r"D:\Cats_vs_Dogs_storage"))
OUTPUTS = STORAGE_ROOT / "outputs"
SCREENSHOTS = PROJECT_ROOT / "screenshots"
DEFAULT_OUTPUT = PROJECT_ROOT / "Cats_vs_Dogs_Graduation_Report.docx"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


EVAL = load_json(OUTPUTS / "eval_metrics.json")
MANIFEST = load_json(OUTPUTS / "data_manifest.json")
CNN_HIST = load_json(OUTPUTS / "cnn_history.json")
VGG_HIST = load_json(OUTPUTS / "vgg_history.json")
CNN_META = load_json(STORAGE_ROOT / "models" / "cnn_meta.json")
VGG_META = load_json(STORAGE_ROOT / "models" / "vgg_meta.json")

CNN = EVAL["models"]["cnn"]
VGG = EVAL["models"]["vgg16"]
COMP = EVAL["comparison"]

# --------------------------------------------------------------------------
# Colours and small formatting helpers
# --------------------------------------------------------------------------
NAVY_HEX = "1F3864"
NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
GREY = RGBColor(0x59, 0x59, 0x59)
MID_GREY = RGBColor(0x40, 0x40, 0x40)
DARK = RGBColor(0x1F, 0x29, 0x37)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BODY_FONT = "Calibri"
HEAD_FONT = "Calibri"
MONO_FONT = "Consolas"

ALIGN = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}

RICH_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")


def set_run_font(run, name=None, size=None, bold=None, italic=None, color=None):
    if name:
        run.font.name = name
        rpr = run._element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_rich_text(paragraph, text, size=None, color=None, bold=False, italic=False, font=None):
    """Add text with lightweight **bold** and `code` markup."""
    for part in RICH_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, name=font or BODY_FONT, size=size, bold=True, italic=italic, color=color)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, name=MONO_FONT, size=(size - 0.8) if size else 9.6, bold=bold, italic=italic, color=RGBColor(0x1F, 0x3A, 0x5F))
        else:
            run = paragraph.add_run(part)
            set_run_font(run, name=font or BODY_FONT, size=size, bold=bold, italic=italic, color=color)


def shade_cell(cell, fill_hex):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def set_cell_margins(cell, top=50, bottom=50, left=90, right=90):
    tc_pr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for edge, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tc_pr.append(mar)


def set_paragraph_shading(paragraph, fill_hex, border_hex="2E74B5"):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    for edge in ("top", "left", "bottom", "right"):
        border = OxmlElement(f"w:{edge}")
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), "4")
        border.set(qn("w:space"), "4")
        border.set(qn("w:color"), border_hex if edge == "left" else "D0D7E2")
        if edge == "left":
            border.set(qn("w:sz"), "18")
        p_bdr.append(border)
    p_pr.append(p_bdr)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    p_pr.append(shd)


def add_page_field(paragraph, instruction, placeholder="1"):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = placeholder
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(sep)
    run._r.append(text)
    run._r.append(end)


# --------------------------------------------------------------------------
# Report builder
# --------------------------------------------------------------------------
class ReportBuilder:
    def __init__(self):
        self.doc = Document()
        self.table_count = 0
        self.figure_count = 0
        self.toc_entries: list[tuple[int, str]] = []
        self.toc_anchor = None
        self._setup_page()
        self._setup_styles()
        self._setup_header_footer()

    # ----- document setup -------------------------------------------------
    def _setup_page(self):
        section = self.doc.sections[0]
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.0)
        section.header_distance = Cm(1.0)
        section.footer_distance = Cm(0.9)
        section.different_first_page_header_footer = True

    @staticmethod
    def _style_fonts(style, name):
        style.font.name = name
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rfonts.set(qn(attr), name)

    def _setup_styles(self):
        styles = self.doc.styles
        normal = styles["Normal"]
        self._style_fonts(normal, BODY_FONT)
        normal.font.size = Pt(11)
        normal.font.color.rgb = DARK
        normal.paragraph_format.line_spacing = 1.15
        normal.paragraph_format.space_after = Pt(6)
        normal.paragraph_format.space_before = Pt(0)

        h1 = styles["Heading 1"]
        self._style_fonts(h1, HEAD_FONT)
        h1.font.size = Pt(19)
        h1.font.bold = True
        h1.font.color.rgb = NAVY
        h1.paragraph_format.space_before = Pt(0)
        h1.paragraph_format.space_after = Pt(12)
        h1.paragraph_format.keep_with_next = True
        h1.paragraph_format.line_spacing = 1.0

        h2 = styles["Heading 2"]
        self._style_fonts(h2, HEAD_FONT)
        h2.font.size = Pt(13.5)
        h2.font.bold = True
        h2.font.color.rgb = BLUE
        h2.paragraph_format.space_before = Pt(14)
        h2.paragraph_format.space_after = Pt(4)
        h2.paragraph_format.keep_with_next = True
        h2.paragraph_format.line_spacing = 1.0

        for name, size, bold, before, after, indent, color in (
            ("TOC 1", 10.5, True, 6, 1, 0.0, NAVY),
            ("TOC 2", 10.0, False, 1, 0, 0.8, MID_GREY),
        ):
            st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = normal
            self._style_fonts(st, BODY_FONT)
            st.font.size = Pt(size)
            st.font.bold = bold
            st.font.color.rgb = color
            st.paragraph_format.left_indent = Cm(indent)
            st.paragraph_format.space_before = Pt(before)
            st.paragraph_format.space_after = Pt(after)
            st.paragraph_format.line_spacing = 1.0

    def _setup_header_footer(self):
        section = self.doc.sections[0]
        header = section.header.paragraphs[0]
        header.text = ""
        header.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = header.add_run("Cats vs Dogs Image Classification  |  Graduation Project Report")
        set_run_font(run, name=BODY_FONT, size=8.5, color=GREY)
        p_pr = header._p.get_or_add_pPr()
        p_bdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "4")
        bottom.set(qn("w:space"), "4")
        bottom.set(qn("w:color"), "BFC9D9")
        p_bdr.append(bottom)
        p_pr.append(p_bdr)

        footer = section.footer.paragraphs[0]
        footer.text = ""
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = footer.add_run("Page ")
        set_run_font(r, name=BODY_FONT, size=8.5, color=GREY)
        add_page_field(footer, "PAGE")
        r = footer.add_run(" of ")
        set_run_font(r, name=BODY_FONT, size=8.5, color=GREY)
        add_page_field(footer, "NUMPAGES")
        for run in footer.runs:
            set_run_font(run, name=BODY_FONT, size=8.5, color=GREY)

    # ----- primitives ------------------------------------------------------
    def p(self, text="", *, align="justify", size=None, bold=False, italic=False, color=None,
          space_before=None, space_after=None, indent=None, keep_with_next=False, style=None):
        par = self.doc.add_paragraph(style=style)
        par.paragraph_format.alignment = ALIGN[align]
        if space_before is not None:
            par.paragraph_format.space_before = Pt(space_before)
        if space_after is not None:
            par.paragraph_format.space_after = Pt(space_after)
        if indent is not None:
            par.paragraph_format.left_indent = Cm(indent)
        if keep_with_next:
            par.paragraph_format.keep_with_next = True
        add_rich_text(par, text, size=size, color=color, bold=bold, italic=italic)
        return par

    def h1(self, text, *, page_break=False, toc=True):
        par = self.doc.add_paragraph(style="Heading 1")
        par.paragraph_format.page_break_before = page_break
        run = par.add_run(text)
        set_run_font(run, name=HEAD_FONT, size=19, bold=True, color=NAVY)
        if toc:
            self.toc_entries.append((1, text))
        return par

    def h2(self, text, *, toc=True):
        par = self.doc.add_paragraph(style="Heading 2")
        run = par.add_run(text)
        set_run_font(run, name=HEAD_FONT, size=13.5, bold=True, color=BLUE)
        if toc:
            self.toc_entries.append((2, text))
        return par

    def lead(self, label, text, *, space_after=5):
        """A paragraph that starts with a bold lead-in label."""
        return self.p(f"**{label}** {text}", space_after=space_after)

    def bullets(self, items, *, indent=0.75, size=None, space_after=3):
        for item in items:
            par = self.doc.add_paragraph()
            pf = par.paragraph_format
            pf.alignment = ALIGN["left"]
            pf.left_indent = Cm(indent)
            pf.first_line_indent = Cm(-0.4)
            pf.space_after = Pt(space_after)
            pf.line_spacing = 1.1
            pf.tab_stops.add_tab_stop(Cm(indent), WD_TAB_ALIGNMENT.LEFT)
            add_rich_text(par, "•\t" + item, size=size)

    def numbered(self, items, *, indent=0.8, size=None, space_after=4):
        for idx, item in enumerate(items, 1):
            par = self.doc.add_paragraph()
            pf = par.paragraph_format
            pf.alignment = ALIGN["justify"]
            pf.left_indent = Cm(indent)
            pf.first_line_indent = Cm(-0.55)
            pf.space_after = Pt(space_after)
            pf.line_spacing = 1.12
            pf.tab_stops.add_tab_stop(Cm(indent), WD_TAB_ALIGNMENT.LEFT)
            add_rich_text(par, f"{idx}.\t" + item, size=size)

    def code(self, text):
        lines = text.strip("\n").splitlines()
        par = self.doc.add_paragraph()
        pf = par.paragraph_format
        pf.left_indent = Cm(0.25)
        pf.right_indent = Cm(0.25)
        pf.space_before = Pt(4)
        pf.space_after = Pt(9)
        pf.line_spacing = 1.0
        pf.keep_together = True
        set_paragraph_shading(par, "F4F6F9")
        for i, line in enumerate(lines):
            run = par.add_run(line)
            set_run_font(run, name=MONO_FONT, size=8.4, color=DARK)
            if i < len(lines) - 1:
                run.add_break()
        return par

    # ----- tables and figures ---------------------------------------------
    def table(self, caption, headers, rows, widths, *, align=None, font_size=8.8,
              first_col_bold=False, header_fill=NAVY_HEX, zebra=True):
        self.table_count += 1
        cap = self.doc.add_paragraph()
        cap.paragraph_format.keep_with_next = True
        cap.paragraph_format.space_before = Pt(6)
        cap.paragraph_format.space_after = Pt(3)
        cap.paragraph_format.line_spacing = 1.0
        r1 = cap.add_run(f"Table {self.table_count}. ")
        set_run_font(r1, name=BODY_FONT, size=9.2, bold=True, color=NAVY)
        r2 = cap.add_run(caption)
        set_run_font(r2, name=BODY_FONT, size=9.2, bold=False, color=MID_GREY)

        ncols = len(headers)
        tbl = self.doc.add_table(rows=1, cols=ncols)
        tbl.style = "Table Grid"
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        if align is None:
            align = ["left"] + ["center"] * (ncols - 1)

        # header row
        hdr = tbl.rows[0]
        tr_pr = hdr._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        th.set(qn("w:val"), "true")
        tr_pr.append(th)
        cs = OxmlElement("w:cantSplit")
        tr_pr.append(cs)
        for j, head in enumerate(headers):
            cell = hdr.cells[j]
            cell.width = Cm(widths[j])
            shade_cell(cell, header_fill)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            par = cell.paragraphs[0]
            for r in list(par.runs):
                r._element.getparent().remove(r._element)
            par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            run = par.add_run(str(head))
            set_run_font(run, name=BODY_FONT, size=font_size, bold=True, color=WHITE)

        for i, row in enumerate(rows):
            cells = tbl.add_row().cells
            tr_pr = tbl.rows[-1]._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            for j, value in enumerate(row):
                cell = cells[j]
                cell.width = Cm(widths[j])
                set_cell_margins(cell)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                if zebra and i % 2 == 1:
                    shade_cell(cell, "F2F5FA")
                par = cell.paragraphs[0]
                for r in list(par.runs):
                    r._element.getparent().remove(r._element)
                par.paragraph_format.alignment = ALIGN[align[j]]
                par.paragraph_format.space_after = Pt(0)
                par.paragraph_format.line_spacing = 1.0
                is_bold = first_col_bold and j == 0
                add_rich_text(par, str(value), size=font_size, bold=is_bold)

        # explicit grid widths
        for j, w in enumerate(widths):
            for cell in tbl.columns[j].cells:
                cell.width = Cm(w)

        # Keep small tables on a single page; large tables may split but repeat their header row.
        if len(rows) <= 8:
            for row_obj in tbl.rows[:-1]:
                for cell in row_obj.cells:
                    for par in cell.paragraphs:
                        par.paragraph_format.keep_with_next = True

        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.space_after = Pt(2)
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.line_spacing = 0.7
        return tbl

    def figure(self, source, caption, width_cm=15.5):
        self.figure_count += 1
        par = self.doc.add_paragraph()
        par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.space_before = Pt(6)
        par.paragraph_format.space_after = Pt(3)
        par.paragraph_format.keep_with_next = True
        run = par.add_run()
        if isinstance(source, Path):
            source = str(source)
        elif isinstance(source, (io.BytesIO, io.BufferedReader)):
            source.seek(0)
        run.add_picture(source, width=Cm(width_cm))
        cap = self.doc.add_paragraph()
        cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        cap.paragraph_format.line_spacing = 1.0
        r1 = cap.add_run(f"Figure {self.figure_count}. ")
        set_run_font(r1, name=BODY_FONT, size=9.2, bold=True, color=NAVY)
        r2 = cap.add_run(caption)
        set_run_font(r2, name=BODY_FONT, size=9.2, bold=False, color=MID_GREY)

    def screenshot_grid(self, items, *, width_cm=6.9):
        """Insert application screenshots in a borderless two-column grid with numbered captions."""
        tbl = self.doc.add_table(rows=0, cols=2)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        for start in range(0, len(items), 2):
            cells = tbl.add_row().cells
            tr_pr = tbl.rows[-1]._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            for offset in range(2):
                cell = cells[offset]
                cell.width = Cm(8.2)
                set_cell_margins(cell, top=40, bottom=40, left=70, right=70)
                cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
                idx = start + offset
                if idx >= len(items):
                    continue
                filename, caption = items[idx]
                self.figure_count += 1
                pic_par = cell.paragraphs[0]
                for r in list(pic_par.runs):
                    r._element.getparent().remove(r._element)
                pic_par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pic_par.paragraph_format.space_after = Pt(2)
                pic_par.paragraph_format.keep_with_next = True
                run = pic_par.add_run()
                run.add_picture(str(SCREENSHOTS / filename), width=Cm(width_cm))
                cap = cell.add_paragraph()
                cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.paragraph_format.space_after = Pt(10)
                cap.paragraph_format.line_spacing = 1.0
                r1 = cap.add_run(f"Figure {self.figure_count}. ")
                set_run_font(r1, name=BODY_FONT, size=8.3, bold=True, color=NAVY)
                r2 = cap.add_run(caption)
                set_run_font(r2, name=BODY_FONT, size=8.3, bold=False, color=MID_GREY)
        for col in tbl.columns:
            for cell in col.cells:
                cell.width = Cm(8.2)

    # ----- front matter ----------------------------------------------------
    def cover(self):
        for _ in range(3):
            sp = self.doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(10)
        p = self.p("GRADUATION PROJECT REPORT", align="center", size=13, bold=True, color=BLUE, space_after=12)
        p.paragraph_format.space_before = Pt(24)

        self.p("Cats vs Dogs Image Classification", align="center", size=30, bold=True, color=NAVY, space_after=10)
        self.p(
            "A Comparative Study of a From-Scratch Convolutional Neural Network and VGG16 Transfer Learning",
            align="center", size=15, italic=True, color=GREY, space_after=14,
        )
        rule = self.doc.add_paragraph()
        rule.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rule.paragraph_format.space_after = Pt(12)
        run = rule.add_run("─" * 34)
        set_run_font(run, name=BODY_FONT, size=11, color=BLUE)

        self.p(
            "Design, implementation, experimental evaluation and deployment of a binary image classifier "
            "with a FastAPI backend and a Streamlit web application",
            align="center", size=11.5, color=MID_GREY, space_after=54,
        )

        for label in ("Submitted by", "Student ID", "Supervisor", "Department / Programme", "Institution"):
            self.p(label, align="center", size=9.5, color=GREY, space_after=0)
            self.p("_" * 46, align="center", size=12, bold=True, color=NAVY, space_after=7)

        for _ in range(2):
            sp = self.doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(2)
        self.p("December 2026", align="center", size=11.5, bold=True, color=NAVY, space_after=0)

    def contents(self):
        self.h1("Table of Contents", page_break=True, toc=False)
        self.toc_anchor = self.doc.add_paragraph()
        self.toc_anchor.paragraph_format.space_after = Pt(0)

    def finalize_toc(self):
        for level, text in self.toc_entries:
            style = "TOC 1" if level == 1 else "TOC 2"
            par = self.toc_anchor.insert_paragraph_before(style=style)
            run = par.add_run(text)
            if level == 1:
                set_run_font(run, name=BODY_FONT, size=10.5, bold=True, color=NAVY)
            else:
                set_run_font(run, name=BODY_FONT, size=10.0, bold=False, color=MID_GREY)
        parent = self.toc_anchor._element.getparent()
        parent.remove(self.toc_anchor._element)
        self.toc_anchor = None

    def save(self, path: Path):
        props = self.doc.core_properties
        props.title = "Cats vs Dogs Image Classification — Graduation Project Report"
        props.subject = "Comparative study of a from-scratch CNN and VGG16 transfer learning"
        props.author = "Cats vs Dogs Graduation Project"
        props.last_modified_by = "Cats vs Dogs Graduation Project"
        props.keywords = "cats vs dogs; CNN; VGG16; transfer learning; PyTorch; FastAPI; Streamlit"
        props.comments = "Generated from verified project artifacts by scripts/build_report.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))


# --------------------------------------------------------------------------
# Generated workflow diagram
# --------------------------------------------------------------------------
def make_pipeline_diagram() -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(12.6, 4.3), dpi=200)
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    def box(x, y, w, h, lines, face, edge, title_color="#12233F"):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                               linewidth=1.4, edgecolor=edge, facecolor=face, zorder=2)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, lines, ha="center", va="center", fontsize=9.6,
                color=title_color, linespacing=1.35, fontweight="bold", zorder=3)

    def arrow(x1, y1, x2, y2):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                              linewidth=1.4, color="#5B6B82", zorder=1, shrinkA=0, shrinkB=0)
        ax.add_patch(arr)

    box(0.12, 1.58, 1.66, 1.18, "PetImages archive\n12,500 Cat + 12,500 Dog", "#E8F0FB", "#7AA2F7")
    box(2.02, 1.58, 1.92, 1.18, "Validation & cleaning\n24,998 usable RGB images\n(2 zero-byte files removed)", "#E8F0FB", "#7AA2F7")
    box(4.18, 1.58, 1.92, 1.18, "Stratified split (seed 42)\n17,498 train / 3,748 val\n3,752 independent test", "#E8F0FB", "#7AA2F7")

    box(6.46, 2.72, 1.92, 1.20, "CNN from scratch\n128 × 128 · 10 epochs\n8,482,626 parameters", "#FFF1E3", "#E8A15C")
    box(6.46, 0.36, 1.92, 1.20, "VGG16 transfer learning\n224 × 224 · 5 epochs\nfrozen ImageNet features", "#EEEAFB", "#9D8AD6")

    box(8.72, 1.58, 2.06, 1.18, "Independent test evaluation\naccuracy · P / R / F1\nconfusion matrices · charts", "#E7F6F2", "#5FB7A8")
    box(11.10, 1.58, 1.42, 1.18, "FastAPI\n+ Streamlit\nweb app", "#F2F5FA", "#8FA3BF")

    arrow(1.80, 2.17, 2.00, 2.17)
    arrow(3.96, 2.17, 4.16, 2.17)
    arrow(6.12, 2.28, 6.44, 3.10)
    arrow(6.12, 2.06, 6.44, 1.16)
    arrow(8.40, 3.12, 8.70, 2.36)
    arrow(8.40, 1.16, 8.70, 1.96)
    arrow(10.80, 2.17, 11.08, 2.17)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


# ==========================================================================
# DOCUMENT CONTENT
# ==========================================================================
rb = ReportBuilder()
rb.cover()
rb.contents()

# --- Abstract --------------------------------------------------------------
rb.h1("Abstract", page_break=True, toc=True)
rb.p(
    "This report documents the design, implementation, experimental evaluation, and deployment of a binary "
    "image-classification system that distinguishes cats from dogs. The project compares two convolutional "
    "approaches under the same data protocol: a small convolutional neural network (SimpleCNN) trained from "
    "random initialization, and VGG16 transfer learning in which ImageNet-pretrained convolutional features "
    "are frozen and a new classifier is trained on the target task. The publicly available Kaggle Cats and Dogs "
    "(PetImages) archive was validated, cleaned, and divided with a fixed seed into 17,498 training, 3,748 "
    "validation, and 3,752 test images (70/15/15, stratified by class, with no overlap). The from-scratch CNN "
    "was trained for 10 epochs at 128 × 128 pixels; the transfer-learning model was trained for 5 epochs at "
    "224 × 224 pixels with its batch size reduced from 16 to 4 to fit a 2 GB NVIDIA GeForce MX450 GPU."
)
rb.p(
    "Model selection used validation accuracy only. The best CNN checkpoint reached 86.50% validation accuracy "
    "(epoch 10) and 86.67% test accuracy (3,252 of 3,752 images; macro F1-score 0.8664). The best VGG16 "
    "checkpoint reached 98.88% validation accuracy (epoch 4) and 98.67% test accuracy (3,702 of 3,752 images; "
    "macro F1-score 0.9867). The resulting test-accuracy difference is 11.99 percentage points in favor of "
    "VGG16, equivalent to a 90% reduction in the number of test errors (from 500 to 50). Because the two "
    "models also differ in depth, input resolution, and pretrained weights, the result characterizes the two "
    "complete configurations rather than isolating a single causal factor."
)
rb.p(
    "Both trained checkpoints are served by a FastAPI inference backend and a Streamlit browser interface "
    "that support model selection, image upload validation, confidence display, and graceful handling of "
    "invalid or missing inputs. The API passed 53 of 53 automated checks, and the user interface was verified "
    "end-to-end for both models, unsupported or corrupt uploads, and backend-offline behavior. The report "
    "concludes that transfer learning offers a substantial accuracy advantage for this task on modest hardware, "
    "while the from-scratch CNN remains smaller, faster to train, and cheaper at inference."
)
kw = rb.p(
    "**Keywords:** image classification; convolutional neural networks; transfer learning; VGG16; PyTorch; "
    "FastAPI; Streamlit; model evaluation",
    align="left", size=10.5, color=MID_GREY, space_before=6, space_after=12,
)
kw.paragraph_format.left_indent = Cm(0.2)

# --- 1. Introduction -------------------------------------------------------
rb.h1("1. Introduction", page_break=True)
rb.h2("1.1 Background and Motivation")
rb.p(
    "Image classification is one of the foundational tasks of computer vision. Given a digital image, the task "
    "is to assign it to one of a predefined set of semantic categories. Early systems relied on hand-crafted "
    "features such as edges, colour histograms, or texture descriptors, followed by a conventional classifier. "
    "Deep convolutional neural networks (CNNs) changed this paradigm by learning hierarchical visual features "
    "directly from data (LeCun et al., 1998; Goodfellow et al., 2016). The watershed result of Krizhevsky et al. "
    "(2012) on ImageNet demonstrated that a sufficiently deep CNN trained on a large labelled dataset could "
    "outperform hand-engineered pipelines by a wide margin, and it established the convolutional architecture "
    "as the default tool for visual recognition."
)
rb.p(
    "Training a deep CNN from scratch, however, requires substantial labelled data, compute time, and careful "
    "regularization. When labelled data are limited or hardware is constrained, transfer learning is an "
    "attractive alternative: representations learned on a large source dataset are reused for a related target "
    "task (Pan & Yang, 2010). In feature-extraction transfer learning, a network pretrained on ImageNet "
    "(Deng et al., 2009) is used as a fixed feature extractor, and only a small new classifier is trained on "
    "the target data. Simonyan and Zisserman's VGG architecture (2014) is a widely used backbone for this "
    "purpose because its deep stack of small 3 × 3 convolutions produces strong, general-purpose visual "
    "features."
)
rb.p(
    "This project applies both paradigms to the same binary problem — deciding whether an image shows a cat "
    "or a dog — and carries the work through to a deployable application. Beyond comparing accuracy, the "
    "project treats reproducibility, honest evaluation, and usable software as first-class requirements: the "
    "data split is auditable, the test set is untouched during model selection, every reported metric is "
    "stored in machine-readable artifacts, and both models are exposed through a documented REST API and a "
    "web interface."
)

rb.h2("1.2 Project Context")
rb.p(
    "The work was carried out on a Windows 11 laptop with an NVIDIA GeForce MX450 GPU containing 2,048 MiB of "
    "VRAM, 8 logical CPU cores, and 15.79 GB of system RAM. This hardware profile is important context. It is "
    "sufficient to train a small CNN comfortably, but it cannot hold a standard VGG16 training batch of 16 "
    "images at 224 × 224 pixels. The project therefore combines a faithful implementation of the two model "
    "definitions with engineering decisions that make the pipeline robust on constrained hardware: storage of "
    "large files on a secondary drive, automatic batch-size halving on CUDA out-of-memory errors, memory "
    "cleanup between stages, and separate evaluation batch sizes for the two architectures."
)
rb.p(
    "The project brief fixed the model families, input resolutions, normalization, optimizer, learning rate, "
    "loss function, and epoch counts. Those settings were preserved. The one deliberate methodological "
    "adjustment was reducing the VGG16 training batch size from 16 to 4, because batch 16 is not feasible in "
    "2 GB of VRAM at 224 × 224. The original reference scripts are retained unchanged in "
    "`scripts/originals/` so that the evolution of the implementation can be audited."
)

rb.h2("1.3 Scope and Deliverables")
rb.p(
    "The project delivers four connected outputs. First, a reproducible data-preparation pipeline downloads, "
    "verifies, cleans, and splits the image archive while recording a manifest with class counts, overlap "
    "checks, and split-list hashes. Second, two trained and evaluated models are produced: SimpleCNN trained "
    "from scratch and a frozen-feature VGG16 transfer-learning model. Third, an evaluation suite reports "
    "accuracy, macro and weighted precision/recall/F1-score, per-class metrics, classification reports, "
    "confusion matrices, learning curves, and a comparison chart on the independent test set. Fourth, a "
    "FastAPI backend and a Streamlit frontend make both models usable from a browser with model selection, "
    "input validation, and clear error handling."
)
rb.p(
    "The task is closed-set binary classification. The system always returns either Cat or Dog, even for an "
    "image that contains neither; out-of-distribution detection is outside the scope and is discussed as a "
    "limitation and future direction. VGG16 is used strictly as a frozen feature extractor, not fine-tuned. "
    "All experiments use a single fixed train/validation/test split rather than cross-validation, so the "
    "reported numbers describe this specific, reproducible split."
)

rb.h2("1.4 Organisation of the Report")
rb.p(
    "Section 2 states the problem, and Section 3 lists the objectives. Section 4 reviews the background "
    "literature on CNNs, transfer learning, and VGG16. Sections 5 and 6 describe the dataset and its "
    "preprocessing. Sections 7 and 8 document the two model architectures and their training procedures, and "
    "Section 9 consolidates the training configuration. Section 10 explains the software architecture and "
    "implementation, and Section 11 presents the web application. Sections 12 to 15 report the experimental "
    "results, classification reports, confusion matrices, and the model comparison. Sections 16 to 19 provide "
    "the discussion, limitations, conclusion, and future work. Section 20 lists the references, and the "
    "appendices record a real API exchange, the artifact inventory, and reproduction commands."
)

# --- 2. Problem Statement --------------------------------------------------
rb.h1("2. Problem Statement")
rb.p(
    "The core problem is to learn a function `f(x) → {Cat, Dog}` from labelled photographs, where `x` is an "
    "RGB image of arbitrary size and content. The function must generalize to unseen images drawn from the "
    "same general domain. Cats and dogs are visually diverse: within each class there are many breeds, body "
    "sizes, fur lengths, coat colours, and markings, and the two classes share important visual regularities "
    "such as four legs, fur, pointed ears, and similar body shapes in certain poses. Photographs add further "
    "variation through viewpoint, illumination, scale, partial occlusion, motion blur, background clutter, "
    "and the presence of people or other objects."
)
rb.p(
    "A classifier can appear accurate while failing systematically. For example, a model may predict Cat for "
    "most ambiguous or unfamiliar images, which inflates Cat recall at the expense of Dog recall, or it may "
    "perform well on the validation set while generalizing less well to a test set that was never used for "
    "model selection. The project therefore treats the problem as two linked questions:"
)
rb.numbered([
    "**Predictive performance.** How accurately can a compact CNN trained from scratch classify cats and dogs "
    "when compared with a frozen ImageNet-pretrained VGG16 feature extractor, using identical data splits and "
    "an independent test set?",
    "**Error structure.** What kinds of errors does each model make? Are mistakes balanced between the two "
    "classes, or does a model lean toward one class?",
    "**Practical deployability.** Can both models be served reliably from a local web application on a "
    "2 GB-VRAM laptop, with sensible validation of user inputs and graceful behavior when the backend is "
    "unavailable?",
])
rb.p(
    "The practical constraint is as important as the statistical one: the solution must run end-to-end on the "
    "available laptop, not on a remote cluster. This affects the choice of batch sizes, the amount of "
    "augmentation, the inference concurrency design, and the way checkpoints and large files are stored. The "
    "project does not attempt to push benchmark accuracy to the state of the art; it compares two clearly "
    "specified approaches under a realistic resource budget and documents the result with enough detail to be "
    "checked and reused."
)

# --- 3. Project Objectives -------------------------------------------------
rb.h1("3. Project Objectives")
rb.p("The project pursues six specific objectives, which also define the structure of the evaluation:")
rb.numbered([
    "**Prepare a clean, auditable dataset.** Download the Cats and Dogs archive, verify its integrity, fully "
    "decode every image to detect corruption, remove invalid samples, and create stratified 70/15/15 "
    "train/validation/test splits with no overlap and a saved manifest.",
    "**Implement and train SimpleCNN from scratch.** Preserve the specified three-block convolutional "
    "architecture (32, 64, and 128 filters), 128 × 128 input, dense layer of 256 units, dropout of 0.5, Adam "
    "optimizer, batch size 32, and 10 epochs.",
    "**Implement and train VGG16 with transfer learning.** Start from ImageNet-pretrained torchvision VGG16 "
    "weights, freeze the convolutional features, replace the original classifier with 25,088 → 256 → 2, and "
    "train the new head at 224 × 224 for 5 epochs under the 2 GB VRAM constraint.",
    "**Evaluate both models rigorously on an independent test set.** Report validation accuracy separately "
    "from test accuracy, and compute accuracy, macro/weighted/per-class precision, recall and F1-score, "
    "classification reports, confusion matrices, learning curves, and a direct comparison chart.",
    "**Build a usable inference application.** Expose both checkpoints through a FastAPI service with health, "
    "model-listing, and prediction endpoints, and a Streamlit interface with model selection, image upload, "
    "confidence visualization, and user-friendly error handling.",
    "**Verify and document the system.** Test the API and user interface live, check determinism and "
    "checkpoint integrity, record logs and screenshots, and write a README and an academic report that "
    "reflect only verified results.",
])
rb.p(
    "**Success criteria.** The minimum technical success criteria were: (i) both models train to completion "
    "without CUDA out-of-memory failure; (ii) evaluation runs on the full 3,752-image test set for both "
    "models with class order verified; (iii) the API passes its automated checks and the web application "
    "produces correct predictions for sample cat and dog images with both models; and (iv) invalid inputs "
    "and backend outages produce clear messages rather than crashes. All of these criteria were met."
)

# --- 4. Literature Review and Background -----------------------------------
rb.h1("4. Literature Review and Background")
rb.h2("4.1 Convolutional Neural Networks")
rb.p(
    "A CNN is a neural network specialized for grid-structured data such as images. Its key operations are "
    "local convolution, parameter sharing, and spatial pooling. Convolutional filters slide across the input "
    "and learn local patterns; stacking layers allows the network to compose low-level edges and textures "
    "into higher-level parts and objects (LeCun et al., 1998). LeCun et al. applied convolutional networks "
    "with backpropagation to handwritten character recognition and established many of the architectural "
    "motifs still used today: alternating convolutions and pooling, followed by fully connected layers."
)
rb.p(
    "The modern deep-learning era began with AlexNet (Krizhevsky et al., 2012), which won the 2012 ImageNet "
    "Large Scale Visual Recognition Challenge by a large margin. AlexNet combined rectified linear units "
    "(ReLU), dropout regularization, data augmentation, large-scale GPU training, and a deep convolutional "
    "stack. Its success demonstrated that depth and data scale are decisive for visual recognition, and it "
    "inspired a family of deeper architectures. VGG16 (Simonyan & Zisserman, 2014) showed that depth can be "
    "increased systematically using small 3 × 3 convolutions while keeping the design simple. Later "
    "architectures such as ResNet introduced residual connections to train even deeper networks (He et al., "
    "2016). For the present project, VGG16 is particularly relevant because its convolutional features "
    "transfer well and because torchvision provides ready-to-use ImageNet-pretrained weights."
)
rb.p(
    "Two regularization techniques used in this project are especially relevant to the small from-scratch "
    "model. Dropout randomly zeroes activations during training, which discourages co-adaptation among neurons "
    "and reduces overfitting (Srivastava et al., 2014). The Adam optimizer adapts per-parameter step sizes "
    "using estimates of the first and second moments of the gradients (Kingma & Ba, 2015). Both are standard "
    "choices for small CNNs trained with cross-entropy loss."
)

rb.h2("4.2 Transfer Learning")
rb.p(
    "Transfer learning seeks to improve learning on a target domain by reusing knowledge from a source domain "
    "(Pan & Yang, 2010). In computer vision, the source is usually a large labelled dataset such as ImageNet "
    "(Deng et al., 2009), and the target is a smaller dataset with related visual content. Two common "
    "strategies are feature extraction and fine-tuning. In feature extraction, the pretrained network's "
    "parameters are frozen and treated as a fixed feature generator; only a new classifier on top is trained. "
    "In fine-tuning, some or all of the pretrained layers are updated with a small learning rate."
)
rb.p(
    "Sharif Razavian et al. (2014) showed that off-the-shelf CNN features extracted from an ImageNet-trained "
    "network already form an extremely strong baseline for many recognition tasks, even without task-specific "
    "fine-tuning. Yosinski et al. (2014) analyzed how transferability varies with layer depth and showed that "
    "features in the lower and middle layers tend to be general while higher layers are more task-specific. "
    "This motivates the design used here: keep the VGG16 convolutional stack frozen as a general feature "
    "extractor and train a compact task-specific head for the cat/dog decision. Feature extraction is also "
    "the most conservative choice on a 2 GB GPU, because gradients do not need to be stored or computed for "
    "the 14.7 million convolutional parameters."
)

rb.h2("4.3 The VGG16 Architecture")
rb.p(
    "VGG16, introduced by Simonyan and Zisserman (2014), is a 16-weight-layer network consisting of 13 "
    "convolutional layers and 3 fully connected layers. Its convolutional part is organized into five blocks, "
    "each with two or three 3 × 3 convolutions followed by a 2 × 2 max-pooling layer. The number of channels "
    "increases from 64 to 128, 256, 512, and 512. Using two or three 3 × 3 convolutions in place of a single "
    "larger convolution increases the effective receptive field while keeping the number of parameters and "
    "non-linearities favorable. The original classifier has three fully connected layers, the first two with "
    "4,096 units; this part accounts for most of the roughly 138 million parameters of the standard model."
)
rb.p(
    "In this project, the torchvision `vgg16` implementation with `VGG16_Weights.IMAGENET1K_V1` weights is "
    "used (Torchvision, n.d.). The original classifier is replaced by a small head for two classes, and all "
    "parameters of the convolutional `features` module are frozen. The modified network therefore has "
    "14,714,688 frozen feature parameters and 6,423,298 trainable classifier parameters, for a total of "
    "21,137,986 parameters. This is much smaller than the full original VGG16 because the large 4,096-unit "
    "fully connected layers are not retained."
)

rb.h2("4.4 Datasets and Evaluation Practice")
rb.p(
    "ImageNet (Deng et al., 2009) is the canonical large-scale image classification benchmark and the source "
    "of the pretrained VGG16 weights used here. It contains millions of labelled images across thousands of "
    "categories, which is why features learned on it generalize to many other visual tasks. The target "
    "dataset in this project comes from the Kaggle Dogs vs. Cats competition (Kaggle, 2013), distributed as "
    "the PetImages archive with 12,500 cat and 12,500 dog images. The classes are balanced, but the images "
    "vary widely in resolution, aspect ratio, and photographic quality. As with many web-sourced datasets, "
    "the labels are taken at face value; no manual label audit was performed here."
)
rb.p(
    "Evaluation practice matters as much as architecture. A clean protocol separates training data (used to "
    "fit parameters), validation data (used to choose checkpoints or hyperparameters), and test data (used "
    "once to estimate generalization). Reporting only the best validation score can overstate real-world "
    "performance, especially when many checkpoints are compared. This project therefore saves the best "
    "validation checkpoint, evaluates it once on the held-out test set, and reports both numbers separately. "
    "Macro-averaged precision, recall, and F1-score complement accuracy by weighting both classes equally, and "
    "a confusion matrix exposes the direction of errors. These metrics are computed with scikit-learn "
    "(Pedregosa et al., 2011)."
)

rb.h2("4.5 Positioning of the Present Project")
rb.p(
    "The project does not propose a new architecture. Its contribution is an integrated, reproducible "
    "comparison under a fixed brief and limited hardware, with the complete path from raw archive to a tested "
    "web application. Three aspects distinguish it from a typical notebook experiment. First, the data "
    "pipeline records a manifest with split hashes and overlap checks, so the evaluation cannot silently reuse "
    "training images. Second, the test set is evaluated separately from model selection, and both validation "
    "and test metrics are preserved in artifacts and reported side by side. Third, the application layer is "
    "treated as part of the deliverable and verified for model switching, invalid uploads, and backend "
    "failures, not merely demonstrated on one successful example."
)

# --- 5. Dataset Description ------------------------------------------------
rb.h1("5. Dataset Description")
rb.h2("5.1 Source and Composition")
rb.p(
    "The dataset is the Kaggle Cats and Dogs / PetImages archive (Kaggle, 2013), downloaded from the "
    "Microsoft-hosted archive (Microsoft, n.d.) defined in the project configuration. The archive file `kagglecatsanddogs_5340.zip` "
    "has a size of 824,887,076 bytes. It contains two folders, `PetImages/Cat` and `PetImages/Dog`, each "
    "holding 12,500 JPEG images, for a nominal total of 25,000 images. After validating every file, 24,998 "
    "usable images remain: 12,499 cats and 12,499 dogs. The two non-usable files are zero-byte images that "
    "cannot be decoded."
)
rb.table(
    "Composition of the Cats and Dogs dataset before and after validation.",
    ["Item", "Cat", "Dog", "Total", "Notes"],
    [
        ["Raw image files", "12,500", "12,500", "25,000", "Archive contents in PetImages"],
        ["Non-image files ignored", "—", "—", "2", "Cat/Thumbs.db, Dog/Thumbs.db"],
        ["Invalid images removed", "1", "1", "2", "Zero-byte files (see Table 2)"],
        ["Usable images", "12,499", "12,499", "24,998", "Used for splitting"],
    ],
    [4.0, 2.0, 2.0, 2.1, 6.1],
    align=["left", "center", "center", "center", "left"],
)
rb.table(
    "Images rejected during dataset validation.",
    ["Class", "File", "Size", "Reason", "Action"],
    [
        ["Cat", "666.jpg", "0 bytes", "Empty file; cannot be decoded", "Excluded from all splits"],
        ["Dog", "11702.jpg", "0 bytes", "Empty file; cannot be decoded", "Excluded from all splits"],
    ],
    [1.8, 2.6, 2.0, 5.0, 4.8],
    align=["center", "left", "center", "left", "left"],
)
rb.p(
    "The archive is publicly available through the Microsoft download link and is widely used in "
    "educational and benchmarking contexts. Users of this report should consult the original competition and "
    "archive pages for the terms of use; the project does not redistribute the images and keeps the raw "
    "archive and extracted splits in local storage outside the source folder."
)

rb.h2("5.2 Visual Characteristics and Challenges")
rb.p(
    "The images are natural photographs collected for a binary recognition task. They cover a wide range of "
    "breeds and mixed-breed animals, poses (standing, sitting, lying, close-ups of faces), indoor and outdoor "
    "settings, lighting conditions, and backgrounds that often contain people, furniture, grass, or other "
    "objects. Resolution and aspect ratio are not uniform; the pipeline resizes every image to a fixed "
    "square, so some geometric distortion is introduced for non-square originals. The data are balanced at "
    "the class level, which means plain accuracy is a meaningful headline metric and macro and weighted "
    "averages are numerically identical on the test set."
)
rb.p(
    "The main difficulty is intra-class variation combined with inter-class similarity. Long-haired cats and "
    "small dogs can share silhouette and texture cues, while unusual poses or partial views can hide the "
    "features that distinguish the species. In addition, image context can correlate with labels in ways that "
    "do not reflect the animal itself. These factors make the task a useful testbed for comparing a small "
    "model trained from scratch, which must learn visual features from the available data, with a pretrained "
    "deep model that already encodes rich generic visual representations."
)
rb.p(
    "No manual cleaning of mislabeled or ambiguous images was performed beyond format validation. This is "
    "consistent with the original dataset's use in education and with the project scope, but it means that a "
    "small amount of label noise may remain. That limitation is stated explicitly in Section 17 rather than "
    "estimated from the data."
)

# --- 6. Data Preprocessing -------------------------------------------------
rb.h1("6. Data Preprocessing")
rb.h2("6.1 Preprocessing Pipeline")
rb.p(
    "Data preparation is implemented in `scripts/prepare_data.py` and is designed to be idempotent: running "
    "it again with the same archive and seed detects that existing splits already match the computed "
    "assignment and avoids unnecessary copying. Large files are stored under "
    "`D:\\Cats_vs_Dogs_storage\\data`, keeping the source directory small. The pipeline performs the "
    "following steps in order:"
)
rb.numbered([
    "**Acquire the archive.** If the archive is missing or incomplete, it is downloaded from the configured "
    "URL with HTTP range resumption; if the complete archive already exists with the expected size, it is "
    "reused without downloading.",
    "**Verify and extract.** The ZIP archive's CRC is checked, and only the `PetImages/` entries are safely "
    "extracted to the raw data directory.",
    "**Validate every image.** Each candidate image is fully decoded with Pillow: it is opened, `verify()` "
    "is called, and it is then reopened, loaded, and converted to RGB to catch truncated or otherwise "
    "unreadable files.",
    "**Remove invalid content.** Non-image files and images that fail validation are excluded. The two "
    "zero-byte files were detected and removed before splitting.",
    "**Split per class.** Within each class, the sorted file names are shuffled with Python's `random.Random(42)` "
    "and divided into 70% training, 15% validation, and the remainder for testing.",
    "**Materialize and record.** Images are copied into `train`, `val`, and `test` class folders; overlap and "
    "coverage checks are run, and `data_manifest.json` is written atomically with counts and split-list hashes.",
])
rb.p(
    "Full decoding with Pillow (Pillow, n.d.) is a deliberate safeguard. Checking only file extensions or "
    "headers would not detect truncated JPEG data or zero-byte placeholders. In the archived data, the two "
    "zero-byte files are well-known problematic entries (Cat/666.jpg and Dog/11702.jpg); the pipeline detects "
    "them generically rather than hard-coding their names, and records them in the manifest after removal."
)

rb.h2("6.2 Stratified Train / Validation / Test Split")
rb.p(
    "The split is stratified by class and balanced: exactly half of each split belongs to each class. For a "
    "class with `n` usable images, the training count is `int(0.70 × n)`, the validation count is "
    "`int(0.15 × n)`, and the test set receives the remainder. With 12,499 images per class, this yields "
    "8,749 training, 1,874 validation, and 1,876 test images per class. The resulting totals are 17,498, "
    "3,748, and 3,752 images — approximately 70.00%, 14.99%, and 15.01% of the usable data."
)
rb.table(
    "Stratified dataset split used by both models.",
    ["Split", "Cat", "Dog", "Total", "Share of usable data", "Role"],
    [
        ["Training", "8,749", "8,749", "17,498", "70.00%", "Parameter fitting"],
        ["Validation", "1,874", "1,874", "3,748", "14.99%", "Checkpoint selection"],
        ["Test", "1,876", "1,876", "3,752", "15.01%", "Final evaluation only"],
        ["Total", "12,499", "12,499", "24,998", "100.00%", "All usable images"],
    ],
    [2.1, 1.9, 1.9, 2.0, 3.2, 5.1],
    align=["left", "center", "center", "center", "center", "left"],
    first_col_bold=True,
)
rb.p(
    "The seed is fixed at 42 and the assignment is deterministic for a given archive. The exact per-split "
    "file lists are hashed with SHA-256 in the manifest, so a later run can be compared without storing the "
    "lists themselves. Training used the training split only, checkpoints were selected using the validation "
    "split only, and the test split was reserved for the final evaluation. This separation is the basis for "
    "treating the test metrics as an unbiased estimate for these trained checkpoints."
)

rb.h2("6.3 Leakage and Integrity Checks")
rb.p(
    "The manifest reports `disjoint: true`, `covers_all_usable: true`, and 24,998 unique source images. An "
    "independent verification confirmed that the pairwise intersections of the training, validation, and "
    "test sets are empty and that their union contains every usable image exactly once. The corrupt zero-byte "
    "files are absent from all three splits. The manifest also records the class-to-index mapping "
    "`{Cat: 0, Dog: 1}` implied by the alphabetically sorted folder names used by torchvision's "
    "`ImageFolder` (Torchvision, n.d.)."
)
rb.p(
    "The idempotent re-run check is a practical integrity feature: when the existing split folders match the "
    "computed assignment, the script reports that they match and skips the copy step. This avoids accidental "
    "reshuffling between training and evaluation and keeps repeated runs fast and safe."
)

rb.h2("6.4 Input Transforms and Normalization")
rb.p(
    "Transforms are defined once in `scripts/config.py` and reused by training, evaluation, and the FastAPI "
    "backend. The two architectures require different input sizes and normalization constants. CNN inputs are "
    "128 × 128 pixels normalized with mean and standard deviation of 0.5 per channel; VGG16 inputs are "
    "224 × 224 pixels normalized with the ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation "
    "`[0.229, 0.224, 0.225]`. The training pipeline adds a random horizontal flip with probability 0.5; "
    "validation, test, and serving pipelines do not flip."
)
rb.table(
    "Preprocessing pipelines for the two models (shared between training, evaluation, and serving).",
    ["Model", "Stage", "Transform pipeline"],
    [
        ["CNN", "Training", "Resize((128, 128)) → RandomHorizontalFlip() → ToTensor() → Normalize(0.5, 0.5)"],
        ["CNN", "Validation / test / API", "Resize((128, 128)) → ToTensor() → Normalize(0.5, 0.5)"],
        ["VGG16", "Training", "Resize((224, 224)) → RandomHorizontalFlip() → ToTensor() → Normalize(ImageNet mean/std)"],
        ["VGG16", "Validation / test / API", "Resize((224, 224)) → ToTensor() → Normalize(ImageNet mean/std)"],
    ],
    [1.5, 3.6, 11.1],
    align=["center", "left", "left"],
)
rb.p(
    "Horizontal flipping is a label-preserving augmentation for cats and dogs and doubles the effective "
    "variation of the training images without changing the class. It is deliberately the only augmentation: "
    "the project brief specified a simple pipeline, and stronger augmentation would alter the training "
    "dynamics beyond the intended comparison. Keeping normalization identical between training and serving is "
    "essential because the checkpoints are sensitive to input scaling. Sharing the transform code in one "
    "module removes the risk of a mismatch between the evaluation script and the API."
)

# --- 7. CNN Architecture ---------------------------------------------------
rb.h1("7. CNN Architecture")
rb.h2("7.1 Network Design")
rb.p(
    "The from-scratch model, `SimpleCNN`, is a compact feed-forward convolutional network defined in "
    "`scripts/config.py`. It consists of three convolution–ReLU–pooling blocks followed by a flatten operation "
    "and two fully connected layers. Every convolution uses a 3 × 3 kernel with padding of 1, so spatial "
    "resolution is reduced only by the three 2 × 2 max-pooling layers: 128 → 64 → 32 → 16 pixels. The "
    "channel depth increases from 3 (RGB) to 32, 64, and 128. After the third block, the 128 × 16 × 16 "
    "activation map is flattened to 32,768 values and passed through a 256-unit hidden layer with ReLU and "
    "dropout of 0.5, followed by a two-unit output layer that produces the logits for Cat and Dog."
)
rb.table(
    "Layer-by-layer architecture of SimpleCNN and parameter counts.",
    ["Stage", "Layer / operation", "Output shape", "Parameters"],
    [
        ["1", "Conv2d(3 → 32, 3×3, padding 1) + ReLU + MaxPool2d(2)", "32 × 64 × 64", "896"],
        ["2", "Conv2d(32 → 64, 3×3, padding 1) + ReLU + MaxPool2d(2)", "64 × 32 × 32", "18,496"],
        ["3", "Conv2d(64 → 128, 3×3, padding 1) + ReLU + MaxPool2d(2)", "128 × 16 × 16", "73,856"],
        ["4", "Flatten", "32,768", "0"],
        ["5", "Linear(32768 → 256) + ReLU + Dropout(0.5)", "256", "8,388,864"],
        ["6", "Linear(256 → 2)", "2 logits (Cat, Dog)", "514"],
        ["", "**Total trainable parameters**", "", "**8,482,626**"],
    ],
    [1.3, 8.1, 3.4, 3.2],
    align=["center", "left", "center", "right"],
)
rb.p(
    "The design is intentionally small and easy to train. Its main capacity lies in the first fully connected "
    "layer, which accounts for 8,388,864 of the 8,482,626 parameters (about 98.9%). The convolutional part "
    "has only 93,248 parameters and must learn all visual features from the 17,498 training images. The "
    "dropout layer after the hidden representation is the principal regularizer, encouraging the dense layer "
    "not to rely on any small set of activations. The output layer is left unnormalized during training; "
    "softmax is applied only at inference to obtain probabilities."
)

rb.h2("7.2 Training Configuration")
rb.table(
    "Training configuration for the from-scratch CNN.",
    ["Setting", "Value"],
    [
        ["Model", "SimpleCNN (3 convolution blocks: 32, 64, 128 filters; dense 32,768 → 256 → 2)"],
        ["Input size", "128 × 128 × 3 RGB"],
        ["Normalization", "mean [0.5, 0.5, 0.5], standard deviation [0.5, 0.5, 0.5] per channel"],
        ["Training augmentation", "RandomHorizontalFlip (p = 0.5); no augmentation for validation or test"],
        ["Loss function", "CrossEntropyLoss"],
        ["Optimizer / learning rate", "Adam; learning rate 0.001; no scheduler or weight decay"],
        ["Batch size", "32 (training and validation)"],
        ["Epochs", "10"],
        ["Random seed", "42 (Python, NumPy, PyTorch, and CUDA)"],
        ["Device", "CUDA — NVIDIA GeForce MX450 (2,048 MiB)"],
        ["Checkpoint selection", "Highest validation accuracy; best and last checkpoints saved atomically"],
        ["Best validation accuracy", "0.864995 (86.50%), epoch 10"],
        ["Training time", "7.7 minutes total (44–49 seconds per epoch)"],
        ["Saved artifacts", "cnn_model.pth (33,935,205 bytes), cnn_last.pth, cnn_meta.json, cnn_history.json"],
    ],
    [4.2, 12.0],
    align=["left", "left"],
    first_col_bold=True,
)
rb.p(
    "Before training begins, the scripts seed the random-number generators and configure cuDNN benchmark mode "
    "when CUDA is available. A forward-pass shape check `(2, 3, 128, 128) → (2, 2)` is executed before the "
    "first epoch so that an architecture or data-shape mistake fails immediately with a clear message. The "
    "Adam optimizer (Kingma & Ba, 2015) updates all 8,482,626 weights with a fixed learning rate of 0.001. "
    "No learning-rate scheduler, early stopping, or class weighting is used; the best validation checkpoint "
    "is retained, which is the only form of model selection in this experiment."
)

rb.h2("7.3 Observed Training Behaviour")
rb.p(
    "The CNN improved steadily during the early epochs. Validation accuracy rose from 75.43% after epoch 1 "
    "to 86.15% after epoch 6, then plateaued with small fluctuations (86.37% at epoch 7, 85.41% at epoch 8, "
    "86.18% at epoch 9, and 86.50% at epoch 10). Training accuracy, by contrast, continued to climb to "
    "92.94% at epoch 10, and validation loss began to rise after epoch 6 (from 0.3265 to 0.3755), which is a "
    "classic sign of mild overfitting. Because the best validation accuracy occurred at the final epoch, the "
    "saved `cnn_model.pth` corresponds to epoch 10. Full per-epoch values and learning curves are reported in "
    "Section 12."
)

# --- 8. VGG16 Transfer Learning -------------------------------------------
rb.h1("8. VGG16 Transfer Learning")
rb.h2("8.1 Transfer-Learning Strategy")
rb.p(
    "The second model uses VGG16 (Simonyan & Zisserman, 2014) in a feature-extraction transfer-learning "
    "setup. A VGG16 network with ImageNet-pretrained weights is created through torchvision, all parameters "
    "of its convolutional `features` module are frozen (`requires_grad = False`), and the original "
    "three-layer 4,096-unit classifier is replaced with a compact head for two classes. The frozen "
    "convolutional stack acts as a fixed visual feature extractor: it never receives gradient updates, so "
    "training is cheaper in memory and less prone to overfitting on a dataset of this size. Only the new "
    "classifier learns the cat/dog decision boundary."
)
rb.p(
    "This strategy follows the feature-extraction paradigm described in the transfer-learning literature "
    "(Pan & Yang, 2010; Sharif Razavian et al., 2014; Yosinski et al., 2014). It is not fine-tuning: no "
    "convolutional layer is unfrozen, and the learning rate is not applied to pretrained weights. The choice "
    "is consistent with the project brief and with the 2 GB VRAM budget; fine-tuning deeper blocks is "
    "identified as future work."
)

rb.h2("8.2 Architecture and Parameter Accounting")
rb.p(
    "The backbone is created with `torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)` and the "
    "standard ImageNet preprocessing is used (224 × 224 input, ImageNet mean and standard deviation). For an "
    "input of that size, the last convolutional block produces a 512 × 7 × 7 feature map, which flattens to "
    "25,088 values. The new classifier maps this vector through a 256-unit ReLU layer with dropout 0.5 to a "
    "two-unit output layer."
)
rb.table(
    "Architecture and parameter accounting of the VGG16 transfer-learning model.",
    ["Component", "Detail", "Parameters", "Trainable"],
    [
        ["Feature extractor", "VGG16 convolutional stack (13 conv + 5 max-pool layers), ImageNet-pretrained, frozen", "14,714,688", "No"],
        ["Flattened features", "512 × 7 × 7 = 25,088 values per image", "0", "—"],
        ["Classifier layer 1", "Linear(25088 → 256) + ReLU", "6,422,784", "Yes"],
        ["Dropout", "Dropout(p = 0.5)", "0", "—"],
        ["Classifier layer 2", "Linear(256 → 2)", "514", "Yes"],
        ["**Total**", "**Frozen features + new classifier**", "**21,137,986**", "**6,423,298 trainable**"],
    ],
    [3.1, 7.6, 2.8, 2.7],
    align=["left", "left", "right", "center"],
)
rb.p(
    "The pretrained weights are cached locally under "
    "`D:\\Cats_vs_Dogs_storage\\torch_cache\\hub\\checkpoints\\vgg16-397923af.pth` "
    "(553,433,881 bytes; SHA-256 beginning `397923af` and ending `a5bf0`). The saved best checkpoint, "
    "`vgg_model.pth`, is 84,563,425 bytes. It stores the full state dictionary of the modified network — the "
    "frozen convolutional weights plus the trained classifier — not the original 4,096-unit VGG16 "
    "classifier, which is why it is smaller than the full standard VGG16. The checkpoint is loaded at "
    "serving time with `strict=True` after rebuilding the same architecture with `pretrained=False`."
)

rb.h2("8.3 Training Configuration")
rb.table(
    "Training configuration for the VGG16 transfer-learning model.",
    ["Setting", "Value"],
    [
        ["Backbone / weights", "torchvision vgg16; VGG16_Weights.IMAGENET1K_V1 (ImageNet); features frozen"],
        ["New classifier", "Linear(25088 → 256) + ReLU + Dropout(0.5) + Linear(256 → 2)"],
        ["Input size", "224 × 224 × 3 RGB"],
        ["Normalization", "mean [0.485, 0.456, 0.406], standard deviation [0.229, 0.224, 0.225] (ImageNet)"],
        ["Training augmentation", "RandomHorizontalFlip (p = 0.5); no augmentation for validation or test"],
        ["Loss function", "CrossEntropyLoss"],
        ["Optimizer / learning rate", "Adam; learning rate 0.001, applied only to the trainable classifier"],
        ["Batch size", "4 (reduced from the original 16 for the 2 GB GPU; automatic halving on OOM is implemented)"],
        ["Epochs", "5"],
        ["Random seed", "42"],
        ["Device", "CUDA — NVIDIA GeForce MX450 (2,048 MiB)"],
        ["Checkpoint selection", "Highest validation accuracy; best checkpoint at epoch 4"],
        ["Best validation accuracy", "0.988794 (98.88%), epoch 4; epoch 5 reached 0.987460 (98.75%)"],
        ["Training time", "37.9 minutes total (420.8–519.8 seconds per epoch)"],
        ["Saved artifacts", "vgg_model.pth (84,563,425 bytes), vgg_last.pth (135,954,069 bytes), vgg_meta.json, vgg_history.json"],
    ],
    [4.2, 12.0],
    align=["left", "left"],
    first_col_bold=True,
)
rb.p(
    "Only parameters with `requires_grad=True` are passed to the optimizer, so Adam maintains moment "
    "estimates for the 6,423,298 classifier parameters and not for the frozen 14,714,688 convolutional "
    "parameters. Dropout is active during training and disabled for validation, test, and inference through "
    "`model.eval()`. The best validation checkpoint is saved whenever validation accuracy improves; at "
    "epoch 4 the model reached 98.8794%, and epoch 5 did not exceed it, so `vgg_model.pth` holds epoch 4. "
    "The last checkpoint still stores the epoch-5 state and optimizer moments for resumption."
)

rb.h2("8.4 Training under a 2 GB VRAM Budget")
rb.p(
    "The original VGG16 training script specified a batch size of 16. On the 2,048 MiB MX450, activating "
    "VGG16 at 224 × 224 with batch 16 is not feasible, so the batch size was reduced to 4. This is the only "
    "methodology adjustment relative to the project brief. The VGG training script also includes an "
    "automatic out-of-memory recovery mechanism: if a CUDA allocation fails and the batch size is greater "
    "than 2, the batch is halved, the training state is rolled back to the start of the epoch, and the epoch "
    "is retried. In the final run, no OOM occurred at batch 4, so no automatic reduction was triggered. "
    "Evaluation uses a separate batch size of 8 for VGG16 (versus 32 for the CNN), selected to stay within "
    "the same memory budget; this affects only wall-clock evaluation time, not the computed metrics."
)
rb.p(
    "Reducing the batch size changes the number of optimizer steps per epoch (4,375 for VGG training at "
    "batch 4, compared with 547 for the CNN at batch 32) and can slightly affect optimization dynamics. The "
    "configuration should therefore be understood as VGG16 feature extraction under the stated hardware "
    "constraint, not as a literal reproduction of an unconstrained batch-16 experiment."
)

rb.h2("8.5 Observed Training Behaviour")
rb.p(
    "The transfer-learning model converged very quickly. After a single epoch it already reached 98.32% "
    "validation accuracy, and it improved to 98.80%, 98.83%, and 98.88% over the next three epochs. The "
    "lowest validation loss, 0.0441, also occurred at epoch 4. Epoch 5 showed a small decline in validation "
    "accuracy (98.75%) and an increase in validation loss (0.0560), while training accuracy rose slightly to "
    "98.36%. This pattern indicates that the frozen features already separate the classes well and that "
    "additional epochs provide little benefit. Early convergence is consistent with the transfer-learning "
    "literature: generic visual features learned on ImageNet are directly useful for a related natural-image "
    "task, so the new classifier needs only a small amount of adaptation."
)

# --- 9. Training Configuration --------------------------------------------
rb.h1("9. Training Configuration")
rb.h2("9.1 Consolidated Settings")
rb.p(
    "The following table consolidates the complete training configuration so that the two experiments can be "
    "compared at a glance. Values come from the saved model metadata, histories, and training logs. Both runs "
    "share the same training and validation splits, random seed, loss function, optimizer, learning rate, and "
    "image-flip augmentation; they differ in architecture, input resolution, normalization, batch size, "
    "epoch count, and which parameters are trainable."
)
rb.table(
    "Consolidated training configuration for the two models.",
    ["Aspect", "CNN (from scratch)", "VGG16 (transfer learning)"],
    [
        ["Architecture", "SimpleCNN: 3 conv blocks (32/64/128) + dense 256 + dropout 0.5", "VGG16 features (frozen) + dense 256 + dropout 0.5"],
        ["Input resolution", "128 × 128", "224 × 224"],
        ["Normalization", "mean 0.5, std 0.5", "ImageNet mean/std"],
        ["Training augmentation", "RandomHorizontalFlip (p = 0.5)", "RandomHorizontalFlip (p = 0.5)"],
        ["Loss function", "CrossEntropyLoss", "CrossEntropyLoss"],
        ["Optimizer / learning rate", "Adam / 0.001", "Adam / 0.001 (classifier only)"],
        ["Batch size", "32", "4 (reduced from 16 for 2 GB VRAM)"],
        ["Epochs", "10", "5"],
        ["Random seed", "42", "42"],
        ["Numerical precision", "FP32", "FP32"],
        ["Best validation accuracy", "86.50% (epoch 10)", "98.88% (epoch 4)"],
        ["Training time", "7.7 minutes", "37.9 minutes"],
        ["Best checkpoint size", "33,935,205 bytes", "84,563,425 bytes"],
    ],
    [3.7, 6.2, 6.3],
    align=["left", "left", "left"],
    first_col_bold=True,
)

rb.h2("9.2 Software and Hardware Environment")
rb.p(
    "All training and evaluation were performed on the same machine and software environment, which is "
    "recorded in the model metadata and the evaluation JSON. The environment was first validated with a "
    "dedicated smoke test (`scripts/smoke_test.py`) that checks PyTorch and torchvision versions, CUDA "
    "availability, real CUDA matrix multiplication and a convolution with backward pass, forward and "
    "backward passes for both architectures with peak GPU memory reporting, and the presence and class order "
    "of the dataset splits."
)
rb.table(
    "Hardware and software environment used for training, evaluation, and live testing.",
    ["Component", "Value"],
    [
        ["Operating system", "Windows 11 Pro, version 10.0.26300 (64-bit)"],
        ["CPU / RAM", "8 logical processors / 15.79 GB"],
        ["GPU", "NVIDIA GeForce MX450, 2,048 MiB VRAM, compute capability 7.5"],
        ["NVIDIA driver", "551.52 (CUDA 12.4 driver); PyTorch CUDA runtime 12.6 via minor-version compatibility"],
        ["Python", "3.13.14 (virtual environment at D:\\Cats_vs_Dogs_storage\\.venv)"],
        ["PyTorch / torchvision", "2.14.1+cu126 / 0.29.1+cu126 (cuDNN 91002)"],
        ["Supporting libraries", "NumPy 2.5.5, Pillow 13.0.0, scikit-learn 1.10.0, matplotlib 3.11.2"],
        ["Serving libraries", "FastAPI 0.168.5, Uvicorn 0.58.0, Streamlit 1.69.0, requests 2.34.2"],
        ["Storage", "Source on C:; environment, data, models, outputs, and caches on D:"],
    ],
    [4.2, 12.0],
    align=["left", "left"],
    first_col_bold=True,
)

rb.h2("9.3 Training Procedure and Reproducibility Safeguards")
rb.p(
    "Both training scripts were implemented with the same operational pattern. Existing valid checkpoints "
    "and histories cause the script to skip training unless `--force` is supplied; an interrupted run can be "
    "continued with `--resume`, which restores the last checkpoint, optimizer state, completed epoch, best "
    "accuracy, and history. Checkpoints and JSON files are written atomically (to a temporary file that is "
    "then replaced) so that a crash cannot leave a half-written checkpoint in place. Metadata files record "
    "the model name, architecture description, input size and normalization, class mapping, epochs, batch "
    "size, optimizer, learning rate, seed, best validation accuracy and epoch, training and validation "
    "sizes, checkpoint path, device, library versions, and update timestamp."
)
rb.p(
    "Data loaders use a fixed seed, shuffled training data, and deterministic ordering for validation. On "
    "CUDA, `torch.backends.cudnn.benchmark` is enabled to select fast convolution kernels. Random seeds make "
    "the pipeline reproducible in the usual sense, but benchmark mode can choose non-deterministic algorithms, "
    "so bit-for-bit identical weight trajectories across runs are not guaranteed. The saved checkpoints are "
    "therefore the authoritative source for every metric reported here; the evaluation itself is "
    "deterministic given those checkpoints."
)

# --- 10. Implementation and System Architecture ---------------------------
rb.h1("10. Implementation and System Architecture")
rb.h2("10.1 Repository and Storage Layout")
rb.p(
    "The project keeps source code and documentation on the C: drive and all large artifacts on the D: drive. "
    "Scripts resolve paths from a shared configuration module rather than the current working directory, so "
    "they can be launched from anywhere. The `CATS_DOGS_STORAGE` environment variable can relocate the "
    "storage root; `TORCH_HOME` is redirected to the D: cache before PyTorch is imported."
)
rb.code(
    """Cats_vs_Dogs_Deep_Learning\\
├── scripts\\                  config, prepare_data, train_cnn, train_vgg16, eval,
│                              smoke_test, main, app, test_api, build_report
│   └── originals\\             untouched reference scripts (train_cnn, train_vgg16, eval)
├── screenshots\\              10 screenshots of the live application (ui_01 ... ui_10)
├── sample_images\\             sample_cat.jpg, sample_dog.jpg (tested through API/UI)
├── .streamlit\\config.toml     Streamlit theme, 10 MB upload limit, file watcher disabled
├── data\\                      empty placeholder (all dataset files are on D:)
├── requirements.txt           pinned Python dependencies
├── README.md                  operational documentation
└── Cats_vs_Dogs_Graduation_Report.docx

D:\\Cats_vs_Dogs_storage\\
├── .venv\\                    Python 3.13 virtual environment
├── data\\raw\\                 archive and extracted PetImages
├── data\\train|val|test\\      17,498 / 3,748 / 3,752 images in Cat and Dog folders
├── models\\                   cnn_model.pth, vgg_model.pth, *_last.pth, *_meta.json
├── torch_cache\\              cached ImageNet VGG16 weights
├── pip_cache\\                pip wheel cache
└── outputs\\                  histories, charts, eval_metrics.json, eval_report.txt,
                               data_manifest.json, and run logs"""
)

rb.h2("10.2 Software Stack")
rb.table(
    "Technologies and libraries used in the project.",
    ["Layer", "Technology", "Version", "Role"],
    [
        ["Language", "Python", "3.13.14", "All scripts and services"],
        ["Deep learning", "PyTorch", "2.14.1+cu126", "Models, training, inference"],
        ["Models and data", "torchvision", "0.29.1+cu126", "VGG16 weights, ImageFolder, transforms"],
        ["Numerical arrays", "NumPy", "2.5.5", "Array operations and metric inputs"],
        ["Image I/O", "Pillow", "13.0.0", "Validation, decoding, RGB conversion"],
        ["Metrics", "scikit-learn", "1.10.0", "Accuracy, P/R/F1, classification report, confusion matrix"],
        ["Plotting", "matplotlib", "3.11.2", "Learning curves, confusion charts, comparison chart"],
        ["Backend", "FastAPI", "0.168.5", "REST endpoints and request validation"],
        ["ASGI server", "Uvicorn", "0.58.0", "Serves the API on 127.0.0.1:8000"],
        ["Upload forms", "python-multipart", "0.0.37", "Multipart form parsing"],
        ["Frontend", "Streamlit", "1.69.0", "Browser interface on 127.0.0.1:8501"],
        ["HTTP client", "requests", "2.34.2", "Frontend-to-backend calls and tests"],
        ["Documentation", "python-docx", "1.2.0", "Builds this Word report (not needed at runtime)"],
    ],
    [2.8, 3.1, 2.6, 7.7],
    align=["left", "left", "center", "left"],
)
rb.p(
    "The scientific Python stack consists of PyTorch (Paszke et al., 2019; PyTorch, n.d.), torchvision (Torchvision, n.d.), "
    "NumPy (Harris et al., 2020), Pillow (Pillow, n.d.), scikit-learn (Pedregosa et al., 2011), and "
    "matplotlib (Hunter, 2007). The serving layer uses FastAPI (FastAPI, n.d.), Uvicorn (Uvicorn, n.d.), and "
    "Streamlit (Streamlit, n.d.). All versions are pinned in `requirements.txt`, and `pip check` reported no "
    "broken requirements."
)

rb.h2("10.3 End-to-End Processing Pipeline")
rb.p(
    "Figure 1 summarizes the complete workflow. The raw archive is validated and cleaned, split once, and "
    "then consumed by two independent training branches. The resulting best checkpoints are evaluated on the "
    "untouched test split to produce metrics and charts, and are finally loaded by the FastAPI service that "
    "the Streamlit interface calls. The same configuration module defines the transforms used in training, "
    "evaluation, and serving, so all three stages see identical preprocessing."
)
rb.figure(make_pipeline_diagram(), "End-to-end workflow from the PetImages archive to the deployed web application.", width_cm=16.0)

rb.h2("10.4 Module Responsibilities")
rb.table(
    "Python modules in the scripts directory and their responsibilities.",
    ["Module", "Responsibility"],
    [
        ["config.py", "Shared paths, constants, transforms, model builders, device selection, seeding, OOM detection, atomic JSON/checkpoint helpers"],
        ["prepare_data.py", "Resumable download, ZIP verification and safe extraction, full image validation, stratified splitting, idempotent materialization, manifest"],
        ["train_cnn.py", "SimpleCNN training loop, validation, best/last checkpointing, history and metadata, skip/resume/force logic"],
        ["train_vgg16.py", "Frozen-feature VGG16 training loop with the same checkpointing, resumption, and OOM-halving logic"],
        ["eval.py", "Strict checkpoint loading, class-order verification, test-set inference, metrics, classification reports, confusion matrices, curves, comparison chart"],
        ["smoke_test.py", "Environment, CUDA, model forward/backward, and dataset sanity checks"],
        ["main.py", "FastAPI backend: model registry, health, model list, prediction, input validation, global inference lock, error mapping"],
        ["app.py", "Streamlit frontend: backend status, model choice, upload and preview, prediction card, error and offline handling"],
        ["test_api.py", "Automated end-to-end API checks against a running backend"],
        ["build_report.py", "Reads verified artifacts and generates this editable DOCX report"],
    ],
    [3.2, 13.0],
    align=["left", "left"],
    first_col_bold=True,
)
rb.p(
    "The three original scripts supplied with the project brief are preserved in `scripts/originals/` "
    "(`train_cnn.py`, `train_vgg16.py`, `eval.py`). The working modules keep their architectures and core "
    "hyperparameters but add path resolution, validation, checkpoint management, metadata, error handling, "
    "and serving support. All scripts use an `if __name__ == \"__main__\":` guard so that importing "
    "`config.py` or a model builder has no side effects beyond setting up paths and caches."
)

rb.h2("10.5 FastAPI Backend Design")
rb.p(
    "The backend is a single FastAPI application (`scripts/main.py`) served by Uvicorn on "
    "`127.0.0.1:8000`. At startup it resolves the device and attempts to load each checkpoint "
    "independently. A failure to load one model is recorded for that model only; the other model remains "
    "available. Checkpoints are loaded from a CPU mapping with `weights_only=True` and `strict=True`, and a "
    "forward pass on a dummy input verifies the output shape. If a model fails on CUDA during loading, the "
    "backend retries that model on CPU. Class order is read from `*_meta.json`, cross-checked against the "
    "training folder order, and recorded in the loaded model so that output indices always map to the "
    "correct class names."
)
rb.table(
    "REST API endpoints exposed by the FastAPI backend.",
    ["Method", "Path", "Purpose", "Main response fields"],
    [
        ["GET", "/", "Service metadata", "service, version, endpoints"],
        ["GET", "/health", "Backend and model status", "status, device, GPU, libraries, per-model availability, test metrics"],
        ["GET", "/models", "List model keys and availability", "display_name, available, error for cnn and vgg16"],
        ["POST", "/predict", "Classify one uploaded image", "model, predicted_class, confidence, probabilities, device, inference_ms"],
        ["GET", "/docs", "Swagger UI", "Interactive API documentation generated by FastAPI"],
    ],
    [1.5, 2.0, 4.4, 8.3],
    align=["center", "left", "left", "left"],
)
rb.p(
    "The `/health` endpoint reports a top-level `status` of `\"ok\"` whenever at least one model is loaded "
    "and `\"unavailable\"` when none is loaded; there is no intermediate status. `all_models_available` is "
    "true only when both models are ready, and `models_loaded`/`models_total` give the count. Each model "
    "entry contains its display name, availability, checkpoint path, device, class list, latest recorded "
    "test accuracy and macro F1-score (or null when evaluation has not been run), and an error message when "
    "it is unavailable. This design means a missing checkpoint for VGG16 does not take the CNN offline."
)
rb.p(
    "A single global `threading.Lock` (`INFERENCE_LOCK`) serializes all inference calls. FastAPI may run "
    "blocking endpoints in a worker thread pool, so concurrent HTTP requests can arrive at the same time; "
    "the lock ensures that only one forward pass executes at a time on the shared GPU. This is a simple and "
    "safe choice for a local, single-user application, and it prevents concurrent CUDA memory spikes. Its "
    "cost is that throughput does not increase with concurrent requests. The timing field `inference_ms` is "
    "measured inside the endpoint around the lock and forward pass, and the first call after startup is "
    "slower because of CUDA warm-up."
)

rb.h2("10.6 Input Validation and Error Handling")
rb.p(
    "Validation happens before any model execution. The backend accepts only the extensions `.jpg`, "
    "`.jpeg`, `.png`, `.bmp`, and `.webp`; it reads at most 10 MiB plus one byte to detect oversized uploads; "
    "it checks the pixel dimensions against a 50,000,000-pixel limit; and it fully decodes the image with "
    "Pillow, calls `verify()`, and converts it to RGB. Empty files, unsupported extensions, corrupt data, "
    "and oversized files are rejected with a specific HTTP status and a human-readable detail. A missing "
    "`file` form field is rejected by FastAPI's request validation with HTTP 422. The prediction endpoint "
    "also distinguishes a request for an unknown model name (400), a known but unavailable model (503), a "
    "CUDA out-of-memory condition (503 with cleanup), and an unexpected inference failure (500)."
)
rb.table(
    "Error conditions and the backend's responses.",
    ["Condition", "HTTP status", "Response detail (example / pattern)"],
    [
        ["Unknown model name", "400", "Unknown model '<name>'. Choose one of: cnn, vgg16."],
        ["Unsupported or missing extension", "400", "Unsupported file type '.txt'. Allowed: jpg, jpeg, png, bmp, webp."],
        ["Empty upload", "400", "Uploaded file is empty."],
        ["Corrupted / unreadable image", "400", "Invalid or corrupted image: <ExceptionType>: <message>"],
        ["File larger than 10 MB", "413", "Image is too large (<n> MB). Maximum size is 10 MB."],
        ["Image larger than 50 MP", "413", "Image resolution <w>x<h> is too large. Maximum is 50,000,000 pixels."],
        ["Missing file field", "422", "FastAPI request-validation error"],
        ["Model not loaded", "503", "Model '<key>' is not available: <reason>"],
        ["CUDA out of memory during inference", "503", "CUDA out of memory during inference. Free GPU memory or restart with CATS_DOGS_DEVICE=cpu."],
        ["Unexpected inference failure", "500", "Inference failed: <ExceptionType>: <message>"],
    ],
    [4.6, 1.7, 9.9],
    align=["left", "center", "left"],
)
rb.p(
    "Model aliases are resolved case-insensitively: `cnn` selects the from-scratch network, while `vgg16` "
    "and `vgg` select the transfer-learning model. If the `model` field is omitted, it defaults to `cnn`. "
    "The response model fixes the JSON schema, and all probabilities are softmax outputs rounded to six "
    "decimal places. The endpoint never modifies the uploaded file on disk; the image is processed from "
    "memory."
)

rb.h2("10.7 Configuration, Portability, and Security Scope")
rb.p(
    "The backend accepts `--host` and `--port` arguments (defaults `127.0.0.1` and `8000`). The environment "
    "variables `CATS_DOGS_DEVICE=cpu` (force CPU) and `CATS_DOGS_STORAGE` (relocate the storage root) are "
    "honoured by the shared configuration module. The frontend reads `CATS_DOGS_API_URL` to locate the "
    "backend. Streamlit is launched from the project root so that `.streamlit/config.toml` applies; that "
    "file sets the theme, disables the file watcher, and sets the maximum upload size to 10 MB."
)
rb.p(
    "The system is designed for local use on a trusted machine. It binds to localhost, has no authentication "
    "or authorization, no HTTPS termination, no request-rate limiting, and no CORS configuration for remote "
    "origins. The global inference lock provides basic resource protection rather than a full request queue. "
    "These choices are appropriate for a graduation demonstration and are recorded as limitations for any "
    "public deployment."
)

# --- 11. Web Application ---------------------------------------------------
rb.h1("11. Web Application")
rb.h2("11.1 Interface Overview")
rb.p(
    "The frontend is a Streamlit application (`scripts/app.py`) served at `http://127.0.0.1:8501`. It "
    "communicates with the FastAPI backend over HTTP and never loads the PyTorch checkpoints itself, so the "
    "backend remains the single source of model inference. The interface is organized into a sidebar for "
    "system status and model selection and a main area for upload, preview, classification, and results. A "
    "clean theme is configured in `.streamlit/config.toml`, and a five-second cache keeps health polling "
    "responsive without querying the backend on every interaction."
)

rb.h2("11.2 User Workflow")
rb.numbered([
    "**Check system status.** The sidebar shows whether the backend is online, the active device and GPU "
    "name, and a per-model readiness indicator (✅ when loaded, ⏳ otherwise) together with the recorded test "
    "accuracy. A **Refresh backend status** button forces a health refresh.",
    "**Select a model.** A radio control offers *CNN (from scratch)* and *VGG16 (transfer learning)*. A "
    "model information card below it summarizes the input size, architecture, parameter count, and "
    "training summary for the selected model.",
    "**Upload an image.** The uploader accepts JPG, PNG, BMP, and WEBP files. When a valid file is chosen, "
    "the main area shows a preview with the file name, pixel dimensions, and size.",
    "**Run classification.** The primary button is labeled with the active model, for example *Classify with "
    "VGG16 (transfer learning)*. The frontend sends the file and model key as a multipart POST to `/predict`.",
    "**Read the prediction card.** The result shows the predicted class with a cat or dog emoji, the "
    "confidence percentage, horizontal probability bars for Cat and Dog sorted from highest to lowest, a "
    "low-confidence warning when the top probability is below 60%, and a footer line with the model name, "
    "device, and inference time in milliseconds.",
    "**Compare models.** Switching the model or changing the uploaded image clears the previous result so "
    "that stale predictions are never shown; the user classifies again to obtain the new model's output.",
])

rb.h2("11.3 Sidebar Status and Offline Behaviour")
rb.p(
    "When the health call succeeds and the backend is serving, the sidebar displays **Backend online** in "
    "green along with the device (`cuda`) and GPU name. If the backend returns a non-OK status or cannot be "
    "reached, the sidebar changes to an offline/unavailable state in red and shows the error details and a "
    "start hint. If the user attempts to classify while the backend is unreachable, the application does "
    "not crash: the result area shows a clear message that the backend at `http://127.0.0.1:8000` cannot be "
    "reached, with guidance to start the API. After the backend is restarted, pressing **Refresh backend "
    "status** or reloading the page restores the online state and both models."
)

rb.h2("11.4 Error Handling in the Interface")
rb.p(
    "Upload errors are checked in the frontend before any request is sent. Empty files, files larger than "
    "10 MB, and files that Streamlit's uploader rejects because of type are reported directly in the main "
    "area. If an image has an allowed extension but cannot be decoded (for example, a corrupt `.jpg`), the "
    "backend returns HTTP 400 with an *Invalid or corrupted image* detail, which the frontend shows in an "
    "error alert. Server-side errors such as an unavailable model (503) or an internal failure (500) are "
    "also surfaced with the backend's detail message. The uploader and the backend therefore enforce the "
    "same limits at two layers: the UI provides immediate feedback, while the API remains safe when called "
    "directly."
)

rb.h2("11.5 Application Screenshots")
rb.p(
    "The screenshots in Figures 2 to 11 were captured from the live Streamlit application running in a "
    "browser, with the FastAPI backend serving both checkpoints on the MX450 GPU. No results were mocked or "
    "edited. The four prediction panels show both sample images classified by both models; the remaining "
    "panels show invalid uploads and backend-offline behavior."
)
rb.screenshot_grid([
    ("ui_01_home.png", "Home page: upload panel and application overview."),
    ("ui_02_sidebar_both_models.png", "Sidebar: backend online, both models ready, recorded test accuracies."),
    ("ui_03_cnn_cat.png", "CNN: sample_cat.jpg → Cat, confidence 100.00% (cuda)."),
    ("ui_06_cnn_dog.png", "CNN: sample_dog.jpg → Dog, confidence 91.00% (cuda)."),
    ("ui_04_vgg_cat.png", "VGG16: sample_cat.jpg → Cat, confidence 100.00% (cuda)."),
    ("ui_05_vgg_dog.png", "VGG16: sample_dog.jpg → Dog, confidence 100.00% (cuda)."),
    ("ui_07_invalid_corrupt_jpg.png", "Invalid upload: a corrupt .jpg is rejected with a clear error."),
    ("ui_08_unsupported_txt.png", "Unsupported upload: a .txt file is rejected by the uploader."),
    ("ui_09_backend_offline.png", "Backend stopped: sidebar shows offline state, error details, and start hint."),
    ("ui_10_backend_offline_predict_error.png", "Classify while offline: graceful error in the result area."),
])

rb.h2("11.6 Runtime Behaviour and End-to-End Verification")
rb.p(
    "The live system was tested with both services running and observed through the API, the browser "
    "interface, the server logs, and `nvidia-smi`. Both start commands were exercised from a clean shell: the "
    "backend loaded both checkpoints on CUDA and reported `status: ok`, `models_loaded: 2`; the frontend "
    "connected to it at `127.0.0.1:8501`. The automated API suite passed all 53 checks. The suite verifies "
    "the root, health, and model-listing schemas; predicts `sample_cat.jpg` and `sample_dog.jpg` correctly "
    "with both models; checks that the default model is CNN and the `vgg` alias resolves to VGG16; checks "
    "case-insensitive model names; and exercises input-validation and error responses."
)
rb.table(
    "Summary of end-to-end verification performed on the finished application.",
    ["Area", "Check performed", "Observed result"],
    [
        ["API functional suite", "test_api.py --require-cnn --require-vgg against the live backend", "53 passed, 0 failed"],
        ["Prediction consistency", "API probabilities compared with independent CPU inference from the same checkpoints", "Absolute difference below 2.4 × 10⁻⁷ for all four model × sample combinations"],
        ["Accepted formats", "JPG, PNG, BMP, WEBP uploads", "All accepted; predictions returned on cuda"],
        ["Invalid inputs", "Fake/corrupt/unsupported/empty files; >10 MB; missing file", "HTTP 400 / 413 / 422 as documented; no server errors"],
        ["Concurrency", "16 concurrent requests across 8 threads alternating models, then 6 sequential alternating requests", "All correct; GPU memory stable; requests serialized by the inference lock"],
        ["Browser UI", "Both models on both sample images; model switching; corrupt JPG; .txt upload", "Correct predictions; clear errors; result reset on model/image change"],
        ["Backend outage", "Stop API, observe sidebar and attempt classification, restart API", "Offline state and clear error shown; service recovered after restart"],
        ["GPU memory", "nvidia-smi after both models loaded and after prediction/concurrency tests", "274–394 MiB of 2,048 MiB; stable, no growth; utilization returned to 0%"],
        ["Logs", "API and Streamlit logs inspected after tests", "No tracebacks and no HTTP 500 responses"],
        ["Artifact integrity", "SHA-256 of checkpoints and evaluation artifacts before and after testing", "Unchanged; evaluation replays reproduced identical metrics"],
    ],
    [3.1, 6.3, 6.8],
    align=["left", "left", "left"],
)
rb.p(
    "These checks do not constitute a production load test. They do show that the delivered application "
    "works as documented for its intended local use, that both models can coexist in 2 GB of VRAM (peak "
    "reported use was well under half the available memory), and that common failure modes produce useful "
    "messages rather than crashes."
)

# --- 12. Experimental Results ---------------------------------------------
rb.h1("12. Experimental Results")
rb.h2("12.1 Evaluation Protocol")
rb.p(
    "Both saved best checkpoints were evaluated on the independent test split, which contains 3,752 images "
    "(1,876 cats and 1,876 dogs) and was never used for training, checkpoint selection, or any other "
    "decision. Evaluation is implemented in `scripts/eval.py`. The protocol has the following properties:"
)
rb.bullets([
    "**Checkpoints.** `cnn_model.pth` (best CNN validation epoch) and `vgg_model.pth` (best VGG16 validation "
    "epoch) are loaded with `strict=True` on CUDA; no checkpoint is modified by evaluation.",
    "**Preprocessing.** Each model receives exactly the transform used for its validation and serving "
    "inputs, without random flipping. Batches are not shuffled.",
    "**Class-order verification.** Before inference, the script verifies that the training, validation, and "
    "test folders, the two `ImageFolder` datasets, and both metadata files all map `Cat → 0` and `Dog → 1`. "
    "A mismatch aborts evaluation instead of silently swapping labels.",
    "**Batching and timing.** Evaluation batch size is 32 for the CNN and 8 for VGG16, with automatic "
    "halving available if CUDA runs out of memory (not triggered in the recorded run). Inference uses "
    "`torch.no_grad()`.",
    "**Metrics.** Accuracy, macro and weighted precision, recall and F1-score, per-class metrics, the "
    "scikit-learn classification report, and the 2 × 2 confusion matrix (rows = true class, columns = "
    "predicted class, order `[Cat, Dog]`) are computed on all 3,752 predictions.",
    "**Artifacts.** The complete results are written to `eval_metrics.json` and `eval_report.txt`, with "
    "curves and charts saved alongside them. The recorded run has `errors: []` and completed in 35.01 s "
    "(CNN) and 229.93 s (VGG16).",
])
rb.p(
    "Evaluation is deterministic given the checkpoints: a second complete run reproduced bit-identical "
    "metrics. Wall-clock evaluation times, by contrast, depend on machine load and batch size and should be "
    "read only as approximate measurements on this laptop."
)

rb.h2("12.2 Training Outcomes and Learning Curves")
rb.p(
    "The table below summarizes the best validation results from the training histories. Note that the CNN's best "
    "validation accuracy occurred at the final epoch (epoch 10), whereas VGG16 peaked at epoch 4 and "
    "declined slightly at epoch 5; in both cases the checkpoint stored as `*_model.pth` is the epoch that "
    "achieved the best validation accuracy."
)
rb.table(
    "Training outcomes recorded during the two runs (validation data only for model selection).",
    ["Model", "Best epoch", "Best val acc.", "Val loss at best epoch", "Final train acc.", "Final val acc.", "Training time"],
    [
        ["CNN", "10 of 10", "86.50%", "0.3755", "92.94%", "86.50%", "7.7 min"],
        ["VGG16", "4 of 5", "98.88%", "0.0441", "98.36% (epoch 5)", "98.75% (epoch 5)", "37.9 min"],
    ],
    [1.6, 1.7, 2.3, 2.6, 2.8, 2.8, 2.2],
    align=["left", "center", "center", "center", "center", "center", "center"],
    font_size=8.4,
)
rb.figure(OUTPUTS / "cnn_curves.png", "CNN training and validation loss (left) and accuracy (right) over 10 epochs.", width_cm=16.0)
rb.p(
    "The CNN curves show steady optimization of the training set: training loss falls from 0.5954 to 0.1816 "
    "and training accuracy rises from 67.37% to 92.94%. Validation loss decreases until epoch 6 (0.3265) "
    "and then trends upward to 0.3755, while validation accuracy oscillates in a narrow band before reaching "
    "its best value of 86.50% at epoch 10. The growing gap between training and validation performance is "
    "evidence of mild overfitting, which is expected for a small network trained from scratch with only "
    "horizontal flipping as augmentation."
)
rb.table(
    "CNN per-epoch training history (loss and accuracy on the 17,498 training and 3,748 validation images).",
    ["Epoch", "Train loss", "Val loss", "Train acc.", "Val acc."],
    [
        [
            str(i + 1),
            f"{CNN_HIST['train_loss'][i]:.4f}",
            f"{CNN_HIST['val_loss'][i]:.4f}",
            f"{CNN_HIST['train_acc'][i] * 100:.2f}%",
            f"**{CNN_HIST['val_acc'][i] * 100:.2f}%**" if i == 9 else f"{CNN_HIST['val_acc'][i] * 100:.2f}%",
        ]
        for i in range(len(CNN_HIST["train_loss"]))
    ],
    [2.2, 3.4, 3.4, 3.4, 3.4],
    align=["center", "center", "center", "center", "center"],
)
rb.figure(OUTPUTS / "vgg_curves.png", "VGG16 training and validation loss (left) and accuracy (right) over 5 epochs.", width_cm=16.0)
rb.p(
    "The VGG16 curves are qualitatively different. Both training and validation loss are low from the first "
    "epoch, and validation accuracy starts at 98.32%, reaches 98.88% at epoch 4, and dips slightly to 98.75% "
    "at epoch 5. The best validation loss also occurs at epoch 4 (0.0441), so accuracy and loss agree on "
    "the best checkpoint. The narrow gap between training and validation curves (98.36% versus 98.75% at "
    "epoch 5) suggests that the frozen features already provide a representation in which a small linear "
    "head generalizes well, and that additional epochs mostly add computation."
)
rb.table(
    "VGG16 per-epoch training history (loss and accuracy on the 17,498 training and 3,748 validation images).",
    ["Epoch", "Train loss", "Val loss", "Train acc.", "Val acc."],
    [
        [
            str(i + 1),
            f"{VGG_HIST['train_loss'][i]:.4f}",
            f"{VGG_HIST['val_loss'][i]:.4f}",
            f"{VGG_HIST['train_acc'][i] * 100:.2f}%",
            f"**{VGG_HIST['val_acc'][i] * 100:.2f}%**" if i == 3 else f"{VGG_HIST['val_acc'][i] * 100:.2f}%",
        ]
        for i in range(len(VGG_HIST["train_loss"]))
    ],
    [2.2, 3.4, 3.4, 3.4, 3.4],
    align=["center", "center", "center", "center", "center"],
)

rb.h2("12.3 Overall Test-Set Performance")
rb.p(
    "The next table reports the primary results on the independent test set. Validation and test values are shown "
    "in separate rows and must not be conflated: validation accuracy was used to select which checkpoint to "
    "keep, while test accuracy is the final estimate of performance on unseen data. The recorded evaluation "
    "timestamp is 2026-12-26T18:05:38+00:00."
)
rb.table(
    "Validation and independent test results for the two saved models.",
    ["Metric", "CNN (from scratch)", "VGG16 (transfer learning)"],
    [
        ["Best validation accuracy (history)", "86.50% (epoch 10)", "98.88% (epoch 4)"],
        ["Test images", "3,752", "3,752"],
        ["Correctly classified (test)", "**3,252**", "**3,702**"],
        ["Misclassified (test)", "500", "50"],
        ["**Test accuracy**", "**86.67%** (0.866738)", "**98.67%** (0.986674)"],
        ["Test precision — macro", "0.8704", "0.9867"],
        ["Test recall — macro", "0.8667", "0.9867"],
        ["Test F1-score — macro", "0.8664", "0.9867"],
        ["Weighted precision / recall / F1", "0.8704 / 0.8667 / 0.8664", "0.9867 / 0.9867 / 0.9867"],
        ["Evaluation wall time (recorded)", "35.01 s", "229.93 s"],
        ["Evaluation batch size", "32", "8"],
    ],
    [5.8, 5.1, 5.3],
    align=["left", "center", "center"],
    first_col_bold=False,
)
rb.p(
    "VGG16 classifies 3,702 of the 3,752 test images correctly (98.67%), compared with 3,252 (86.67%) for "
    "the from-scratch CNN. The absolute difference is 11.99 percentage points (0.119936), and the number of "
    "errors falls from 500 to 50, a 90% reduction. The macro F1-score shows the same picture: 0.9867 for "
    "VGG16 versus 0.8664 for the CNN, a gap of 0.1203. Because the test set is exactly balanced (1,876 "
    "images per class), weighted averages coincide with macro averages for both models."
)
rb.p(
    "Validation and test performance are consistent. The CNN's test accuracy is 0.17 percentage points "
    "above its best validation accuracy (86.67% versus 86.50%), and VGG16's test accuracy is 0.21 percentage "
    "points below its best validation accuracy (98.67% versus 98.88%). These small differences are "
    "reassuring: the checkpoint chosen on validation data generalizes at a similar level to the untouched "
    "test data, with no sign of an optimistic validation bias. The test set was not used to tune either "
    "model."
)

# --- 13. Classification Reports -------------------------------------------
rb.h1("13. Classification Reports")
rb.p(
    "The aggregate metrics in Section 12 treat both classes as equally important on average, but they do "
    "not show whether a model performs equally well on cats and dogs. The per-class classification reports "
    "below, computed with scikit-learn (Pedregosa et al., 2011), give precision, recall, and F1-score for "
    "each class together with support. Precision is the fraction of predicted cases of a class that are "
    "correct; recall is the fraction of true cases of a class that are found; F1-score is their harmonic "
    "mean. Support is the number of true test images in each class (1,876 for both)."
)

rb.h2("13.1 CNN Classification Report")
rb.table(
    "CNN classification report on the independent test set (3,752 images).",
    ["Class", "Precision", "Recall", "F1-score", "Support"],
    [
        ["Cat", "0.8337", "0.9163", "0.8730", "1,876"],
        ["Dog", "0.9071", "0.8172", "0.8598", "1,876"],
        ["Accuracy", "—", "—", "**0.8667**", "3,752"],
        ["Macro average", "0.8704", "0.8667", "0.8664", "3,752"],
        ["Weighted average", "0.8704", "0.8667", "0.8664", "3,752"],
    ],
    [3.8, 3.1, 3.1, 3.1, 3.1],
    align=["left", "center", "center", "center", "center"],
)
rb.p(
    "The CNN is noticeably asymmetric between the two classes. Its recall for cats is high at 0.9163: it "
    "correctly finds 91.63% of all cats. Its recall for dogs is much lower at 0.8172, meaning that nearly one "
    "in five dogs is labeled as a cat. Conversely, Dog precision (0.9071) is higher than Cat precision "
    "(0.8337), because the model's tendency to predict Cat produces many false Cat predictions that are "
    "actually dogs. In F1 terms, Cat reaches 0.8730 and Dog 0.8598. Because the test set is balanced, the "
    "macro averages (precision 0.8704, recall 0.8667, F1 0.8664) equal the weighted averages, and the "
    "overall accuracy (0.8667) equals the macro recall."
)
rb.p(
    "This pattern suggests that the from-scratch network has learned a decision boundary that leans toward "
    "Cat when the visual evidence is ambiguous or unfamiliar. The imbalance in errors is large enough to "
    "matter in practice: if the application were used to count dogs, the lower Dog recall would "
    "systematically undercount them, whereas Cat counts would be inflated by misclassified dogs."
)

rb.h2("13.2 VGG16 Classification Report")
rb.table(
    "VGG16 classification report on the independent test set (3,752 images).",
    ["Class", "Precision", "Recall", "F1-score", "Support"],
    [
        ["Cat", "0.9898", "0.9835", "0.9866", "1,876"],
        ["Dog", "0.9836", "0.9899", "0.9867", "1,876"],
        ["Accuracy", "—", "—", "**0.9867**", "3,752"],
        ["Macro average", "0.9867", "0.9867", "0.9867", "3,752"],
        ["Weighted average", "0.9867", "0.9867", "0.9867", "3,752"],
    ],
    [3.8, 3.1, 3.1, 3.1, 3.1],
    align=["left", "center", "center", "center", "center"],
)
rb.p(
    "VGG16 performs almost equally well on both classes. Cat precision is 0.9898 and Cat recall is 0.9835 "
    "(F1 0.9866); Dog precision is 0.9836 and Dog recall is 0.9899 (F1 0.9867). The asymmetry is very small "
    "and in the opposite direction to the CNN's: Dog recall is slightly higher than Cat recall, and Cat "
    "precision is slightly higher than Dog precision, indicating a mild tendency to predict Dog when "
    "uncertain. All macro and weighted averages round to 0.9867, and the accuracy of 0.9867 is therefore an "
    "accurate summary of performance on both classes."
)

rb.h2("13.3 Interpretation")
rb.p(
    "Comparing the two reports reveals that the VGG16 advantage is not limited to one class. The F1-score "
    "improves from 0.8730 to 0.9866 for Cat (+0.1136) and from 0.8598 to 0.9867 for Dog (+0.1269). The "
    "largest gain is in Dog recall, which rises by 17.27 percentage points, from 0.8172 to 0.9899. This is "
    "precisely the weakness of the from-scratch CNN, and it shows that the pretrained representation helps "
    "most on the class the small model found harder. A single-number comparison of accuracy would hide this "
    "structure; the per-class reports make it explicit."
)

# --- 14. Confusion Matrices ----------------------------------------------
rb.h1("14. Confusion Matrices")
rb.p(
    "A confusion matrix cross-tabulates true labels against predicted labels and therefore shows exactly "
    "which mistakes a model makes. In both matrices below, rows are the true class and columns are the "
    "predicted class, with class order `[Cat, Dog]`. The diagonal entries are correct predictions; the "
    "off-diagonal entries are the two types of error."
)

rb.h2("14.1 CNN Confusion Matrix")
rb.table(
    "CNN confusion matrix on the test set (rows: true class; columns: predicted class).",
    ["True class", "Predicted Cat", "Predicted Dog", "Row total"],
    [
        ["**Cat**", "**1,719**", "157", "1,876"],
        ["**Dog**", "343", "**1,533**", "1,876"],
        ["Column total", "2,062", "1,690", "**3,752**"],
    ],
    [3.6, 4.2, 4.2, 4.2],
    align=["left", "center", "center", "center"],
)
rb.figure(OUTPUTS / "cnn_confusion.png", "CNN test-set confusion matrix. Diagonal cells are correct predictions.", width_cm=11.5)
rb.p(
    "The CNN correctly classifies 1,719 of 1,876 cats (91.63%) and 1,533 of 1,876 dogs (81.72%). It makes "
    "157 cat-to-dog errors (8.37% of cats) and 343 dog-to-cat errors (18.28% of dogs), for 500 errors in "
    "total. The off-diagonal mass is more than twice as large in the Dog → Cat direction as in the Cat → Dog "
    "direction (343 versus 157). Of all CNN errors, 68.6% are dogs labeled as cats. The model predicts Cat "
    "2,062 times and Dog 1,690 times, even though the true test set has exactly 1,876 of each, which is a "
    "direct view of its Cat-leaning bias."
)

rb.h2("14.2 VGG16 Confusion Matrix")
rb.table(
    "VGG16 confusion matrix on the test set (rows: true class; columns: predicted class).",
    ["True class", "Predicted Cat", "Predicted Dog", "Row total"],
    [
        ["**Cat**", "**1,845**", "31", "1,876"],
        ["**Dog**", "19", "**1,857**", "1,876"],
        ["Column total", "1,864", "1,888", "**3,752**"],
    ],
    [3.6, 4.2, 4.2, 4.2],
    align=["left", "center", "center", "center"],
)
rb.figure(OUTPUTS / "vgg_confusion.png", "VGG16 test-set confusion matrix. Diagonal cells are correct predictions.", width_cm=11.5)
rb.p(
    "VGG16 correctly classifies 1,845 cats (98.35%) and 1,857 dogs (98.99%). It makes 31 cat-to-dog errors "
    "(1.65% of cats) and 19 dog-to-cat errors (1.01% of dogs), for 50 errors in total. The matrix is nearly "
    "symmetric: the difference between the two error directions is only 12 images, and the predicted class "
    "counts (1,864 cats and 1,888 dogs) are close to the true counts. The slight excess of Dog predictions "
    "is the source of the small recall/precision asymmetry noted in Section 13.2."
)

rb.h2("14.3 Comparative Error Analysis")
rb.p(
    "Comparing the two matrices shows where the 450 fewer errors of VGG16 come from. Cat-to-dog errors drop "
    "from 157 to 31 (126 fewer, an 80.3% reduction), while dog-to-cat errors drop from 343 to 19 (324 fewer, "
    "a 94.5% reduction). The CNN's dominant failure mode — calling a dog a cat — almost disappears in the "
    "transfer-learning model. The remaining 50 VGG16 errors are too few to reveal a strong systematic bias, "
    "although the slightly larger number of cats labeled as dogs (31 versus 19) is consistent with the "
    "per-class report."
)
rb.p(
    "These matrices are computed on the same 3,752 images for both models, so the comparison is paired at "
    "the dataset level. They describe the saved checkpoints only; a different training seed or split could "
    "change individual errors, especially the small off-diagonal counts."
)

# --- 15. CNN vs VGG16 Comparison ------------------------------------------
rb.h1("15. CNN vs VGG16 Comparison")
rb.h2("15.1 Quantitative Comparison")
rb.p(
    "The next table brings together accuracy, error structure, model size, training cost, and evaluation cost. "
    "The final column expresses VGG16 relative to the CNN; for accuracy and F1 the difference is in "
    "percentage points or metric units, while for size and time a ratio is more informative."
)
rb.table(
    "Head-to-head comparison of the two saved models (VGG16 relative to CNN in the final column).",
    ["Metric", "CNN (from scratch)", "VGG16 (transfer learning)", "VGG16 vs CNN"],
    [
        ["Best validation accuracy", "86.50% (epoch 10)", "98.88% (epoch 4)", "+12.38 pp"],
        ["**Independent test accuracy**", "**86.67%**", "**98.67%**", "**+11.99 pp**"],
        ["Correct / total (test)", "3,252 / 3,752", "3,702 / 3,752", "+450 correct"],
        ["Test errors", "500", "50", "−450 (90.0% fewer)"],
        ["Macro precision", "0.8704", "0.9867", "+0.1163"],
        ["Macro recall", "0.8667", "0.9867", "+0.1199"],
        ["Macro F1-score", "0.8664", "0.9867", "+0.1203"],
        ["Cat F1-score", "0.8730", "0.9866", "+0.1136"],
        ["Dog F1-score", "0.8598", "0.9867", "+0.1269"],
        ["Trainable parameters", "8,482,626", "6,423,298", "0.76× (fewer trainable)"],
        ["Total parameters", "8,482,626", "21,137,986", "2.49× larger"],
        ["Best checkpoint size", "33,935,205 bytes (33.94 MB)", "84,563,425 bytes (84.56 MB)", "2.49× larger"],
        ["Input resolution", "128 × 128", "224 × 224", "—"],
        ["Training time", "7.7 minutes", "37.9 minutes", "4.9× longer"],
        ["Evaluation time on test (batch 32 vs 8)", "35.01 s", "229.93 s", "6.6× longer"],
    ],
    [5.2, 3.9, 4.1, 3.0],
    align=["left", "center", "center", "center"],
    font_size=8.4,
)
rb.figure(OUTPUTS / "comparison.png", "Independent test accuracy of the from-scratch CNN (0.8667) and VGG16 transfer learning (0.9867).", width_cm=14.0)
rb.p(
    "The comparison chart makes the headline result visually clear: the VGG16 bar is more than 11 percentage "
    "points taller than the CNN bar. Both values are test-set accuracies from the saved best checkpoints; "
    "the corresponding validation accuracies are 86.50% and 98.88% respectively and are not plotted as test "
    "results."
)

rb.h2("15.2 Accuracy, Errors, and Class Balance")
rb.p(
    "VGG16 outperforms the CNN on every aggregate metric. The test accuracy gap is 11.99 percentage points, "
    "the macro F1 gap is 0.1203, and the error count is 10 times smaller (50 versus 500). The improvement is "
    "present in both classes, but it is largest for dogs: Dog F1 rises by 0.1269 and Dog recall by 17.27 "
    "percentage points, whereas Cat F1 rises by 0.1136 and Cat recall by 6.72 percentage points. The CNN "
    "was already good at finding cats; its weakness was over-predicting Cat for dogs. VGG16 corrects that "
    "imbalance, leaving only 19 dogs misclassified as cats and 31 cats misclassified as dogs."
)
rb.p(
    "A second difference is robustness of model selection. The CNN's best validation accuracy occurred at "
    "the final epoch even though validation loss had been rising for several epochs, so its optimum is "
    "rather flat and sensitive to the accuracy criterion. VGG16 reached its best validation accuracy and "
    "lowest validation loss at the same epoch (epoch 4), giving a clearer checkpoint choice. This does not "
    "change the headline numbers, but it suggests that the transfer-learning model is easier to train and "
    "select reliably."
)

rb.h2("15.3 Computational and Deployment Efficiency")
rb.p(
    "The accuracy advantage of VGG16 comes with higher computational cost. Training took 37.9 minutes for "
    "VGG16 versus 7.7 minutes for the CNN, about 4.9 times longer, even though VGG16 trained for only 5 "
    "epochs and updated fewer parameters. The reasons are the deeper 16-layer forward pass, the larger "
    "224 × 224 input, and the small batch size of 4, which produces 4,375 optimizer steps per epoch and "
    "limits GPU utilization on the laptop. The best VGG16 checkpoint is 84.56 MB, 2.49 times the CNN's "
    "33.94 MB, so it occupies more disk and takes longer to load. On the test set, the recorded evaluation "
    "took 229.93 s for VGG16 versus 35.01 s for the CNN, about 6.6 times longer; this comparison is "
    "confounded by the different evaluation batch sizes (8 versus 32), so it is an indication of relative "
    "cost on this machine rather than an architecture-only benchmark."
)
rb.p(
    "Both models are nevertheless practical on the target hardware. They fit simultaneously in the 2,048 "
    "MiB GPU (observed 274–394 MiB in use while serving both), and they can be served from the same process. "
    "In the recorded sample API calls, a warm CNN request returned in roughly 15 ms, while VGG16 calls took "
    "roughly 42–136 ms; the very first call after startup took about one second for the CNN because of "
    "CUDA warm-up. These single-request timings are indicative only; they were not measured as a benchmark "
    "and vary with GPU state and lock contention."
)

rb.h2("15.4 Validity and Fairness of the Comparison")
rb.p(
    "The comparison is fair in data and protocol: both models use exactly the same training, validation, "
    "and test images, the same loss function and optimizer, the same learning rate and seed, the same "
    "label-preserving augmentation, and the same evaluation procedure. Neither model was tuned on the test "
    "set. However, it is not a controlled single-variable experiment. VGG16 differs from the CNN not only "
    "in having pretrained weights, but also in depth (16 layers versus 3 convolution blocks), input "
    "resolution (224 versus 128 pixels), and effective batch size (4 versus 32). The observed 11.99-point "
    "gain therefore belongs to the complete VGG16 transfer-learning configuration, not to pretraining "
    "alone. Isolating the contribution of each factor would require additional experiments, such as a "
    "randomly initialized VGG16 trained from scratch or a from-scratch CNN evaluated at 224 × 224."
)
rb.p(
    "The results are based on a single fixed split and one training run per model. They are exact for the "
    "saved checkpoints and the specified test set, but they do not include confidence intervals, "
    "cross-validation, or multiple seeds. In particular, the small validation/test differences (0.17 and "
    "0.21 percentage points) show that the chosen checkpoints generalize consistently, but they do not "
    "quantify how much the numbers would vary under a different split. These points are revisited in "
    "Sections 16 and 17."
)

# --- 16. Discussion --------------------------------------------------------
rb.h1("16. Discussion")
rb.h2("16.1 Answers to the Research Questions")
rb.p(
    "The first research question asked how accurately a compact CNN trained from scratch classifies cats and "
    "dogs compared with a frozen ImageNet-pretrained VGG16 feature extractor. Under the protocol of this "
    "project, VGG16 is clearly more accurate: 98.67% versus 86.67% on the 3,752-image test set, a gap of "
    "11.99 percentage points and a 90% reduction in errors. Both results are consistent with their respective "
    "validation accuracies (98.88% and 86.50%), so the ranking is not an artifact of test-set selection."
)
rb.p(
    "The second question concerned the structure of errors. The CNN's errors are strongly asymmetric: it "
    "finds 91.63% of cats but only 81.72% of dogs, and 343 of its 500 errors are dogs labeled as cats. "
    "VGG16's errors are few and nearly balanced: 31 cats labeled as dogs and 19 dogs labeled as cats. The "
    "most important practical difference is therefore not just the average accuracy but the elimination of "
    "the CNN's systematic tendency to over-predict Cat."
)
rb.p(
    "The third question concerned deployability. Both checkpoints can be loaded in the same FastAPI process "
    "on a 2,048 MiB GPU, served to a Streamlit interface, and exercised end-to-end. The live application "
    "passed 53 of 53 automated API checks, produced the expected predictions for both sample images with "
    "both models, and handled invalid uploads and backend outages gracefully. The 2 GB memory budget is "
    "therefore sufficient for inference with both models; the heavier constraint is training VGG16, which "
    "required the reduced batch size and took substantially longer."
)

rb.h2("16.2 Why Transfer Learning Helps Here")
rb.p(
    "The size of the VGG16 advantage is plausible given the nature of the task. Natural photographs of cats "
    "and dogs share low- and mid-level visual structure with the ImageNet categories on which VGG16 was "
    "pretrained: fur textures, eyes, ears, snouts, body contours, and typical backgrounds. The convolutional "
    "filters learned on ImageNet already encode these regularities, so the new classifier only has to learn "
    "how to combine 25,088 high-level features into a cat/dog decision. The from-scratch CNN, by contrast, "
    "must learn every filter from 17,498 training images and only 10 epochs of optimization. It reaches a "
    "respectable 86.67% test accuracy, but it has no prior visual knowledge and is limited by its simple "
    "three-block design and modest augmentation."
)
rb.p(
    "This interpretation is consistent with prior work on transfer learning and off-the-shelf CNN features "
    "(Sharif Razavian et al., 2014; Yosinski et al., 2014), but it should not be pushed too far. The "
    "experiment did not include a randomly initialized VGG16 trained from scratch, so it cannot partition "
    "the 11.99-point gain among pretrained weights, network depth, input resolution, and effective batch "
    "size. What the experiment demonstrates is that the complete VGG16 transfer-learning configuration is "
    "far stronger for this task and hardware than the complete from-scratch baseline."
)

rb.h2("16.3 The CNN's Error Asymmetry and Mild Overfitting")
rb.p(
    "The CNN's per-class results deserve attention because they reveal a failure mode that aggregate "
    "accuracy only hints at. Dog recall is 0.8172, more than ten points below Cat recall (0.9163). One "
    "plausible explanation is that the network's limited capacity and short training schedule lead it to "
    "rely on features that are common among cats in the training data, so ambiguous dogs are pulled toward "
    "the Cat class. Whatever the cause, the effect is visible in the confusion matrix and in the predicted "
    "class counts (2,062 Cat predictions versus 1,690 Dog predictions, compared with 1,876 true images of "
    "each class)."
)
rb.p(
    "The curves also show mild overfitting: training accuracy rises to 92.94% while validation accuracy "
    "plateaus around 86%, and validation loss increases after epoch 6. The checkpoint chosen by the project's "
    "criterion (highest validation accuracy) is from epoch 10, where validation loss is 0.3755, noticeably "
    "above the 0.3265 minimum at epoch 6. This is not an error in the protocol — validation accuracy was the "
    "specified selection metric — but it illustrates why accuracy alone can be a noisy selection signal when "
    "probabilities are not well calibrated. With early stopping on validation loss, the selected checkpoint "
    "would differ; the project did not explore that alternative because it would depart from the brief."
)

rb.h2("16.4 Consistency and Trustworthiness of the Evaluation")
rb.p(
    "Several features of the evaluation increase confidence in the reported numbers. The test set is the "
    "same size and class balance for both models, the class order is verified across folders, datasets, and "
    "metadata before any metric is computed, and the checkpoints are loaded strictly. The test split was "
    "never used during training or checkpoint selection. Re-running the evaluation reproduced bit-identical "
    "metrics, which rules out nondeterminism in the evaluation code. The close agreement between validation "
    "and test scores for both models (within 0.21 percentage points) is what one would expect if the "
    "checkpoints generalize normally and the split is clean."
)
rb.p(
    "At the same time, a single split provides a point estimate, not a guarantee. The test set contains "
    "3,752 images, so the standard error of an accuracy near 87% or 99% is small but non-zero, and the "
    "images themselves are drawn from one particular archive and split. The project reports exact counts "
    "and per-class metrics for this split rather than claiming a population-level confidence interval. The "
    "comparison is therefore best read as a well-documented case study of two configurations, not as a "
    "universal ranking of CNNs and transfer learning."
)

rb.h2("16.5 Engineering and Deployment Findings")
rb.p(
    "From an engineering perspective, three findings stand out. First, centralizing paths, transforms, and "
    "model builders in `config.py` pays off: training, evaluation, and serving share one definition of "
    "preprocessing and class order, which removes a common source of silent bugs. Second, defensive loading "
    "and validation make the demo robust. Missing checkpoints are isolated per model, corrupt uploads are "
    "rejected before inference, and offline backend states are reported clearly in the UI. Third, a single "
    "global inference lock is adequate for a local application: 16 concurrent requests across 8 threads and "
    "6 sequential alternating requests all returned correct predictions, while GPU memory stayed stable at "
    "274–394 MiB. The cost is serialized inference, which would limit throughput under heavier load."
)
rb.p(
    "Streamlit proved sufficient for a clean single-page demonstration: model choice, upload preview, "
    "probability bars, and error messages can all be implemented without a separate frontend framework. The "
    "trade-off is limited control over layout and client-side state compared with a custom web application; "
    "for a graduation project, the gain in reliability and development speed outweighs that limitation."
)

rb.h2("16.6 Practical Recommendations")
rb.p(
    "For applications where classification accuracy is the priority and a machine with a few gigabytes of "
    "GPU memory or a reasonable CPU is available, the VGG16 transfer-learning model is the clear choice: it "
    "reduces test errors by 90% relative to the from-scratch baseline and gives balanced per-class "
    "performance. Its 84.56 MB checkpoint, longer loading time, and slower inference are modest costs for "
    "that gain on this hardware."
)
rb.p(
    "The from-scratch CNN remains useful when model size, training time, or inference latency dominate. It "
    "trains in under eight minutes on the laptop, occupies about 34 MB, and requires no downloaded "
    "pretrained weights. It would be the more practical option for a very constrained device or for "
    "teaching the fundamentals of CNN training, provided its Cat-leaning bias is acceptable or corrected "
    "with more data, stronger augmentation, or class-balanced training. Because the web application exposes "
    "both models side by side, users can compare them directly on the same image and see the trade-off for "
    "themselves."
)

# --- 17. Limitations -------------------------------------------------------
rb.h1("17. Limitations")
rb.p("The project has several limitations that bound how its results should be interpreted and reused.")
rb.bullets([
    "**Closed-set binary task.** The models always return Cat or Dog, even for a photo of another animal, a "
    "person, or an object. No out-of-distribution detector or rejection option is implemented, so a "
    "confident wrong answer is possible outside the two training classes.",
    "**Dataset scope and label quality.** All results come from the Kaggle/PetImages archive (Kaggle, 2013). "
    "Labels were accepted as provided after format validation; no manual audit for mislabeled or ambiguous "
    "images was performed. Performance on images from other sources, cameras, or distributions is not "
    "measured.",
    "**Single split and single run.** One fixed 70/15/15 split (seed 42) and one training run per model are "
    "reported. There is no k-fold cross-validation, no repeated-seed variance, and no confidence interval or "
    "significance test. The numbers are exact for these checkpoints and this test set, but their stability "
    "across splits is unquantified.",
    "**Confounded model comparison.** VGG16 differs from the CNN in pretrained weights, depth, input "
    "resolution, and effective batch size, not only in whether transfer learning is used. The 11.99-point "
    "gap describes the complete configurations; it cannot be attributed to a single factor, and no "
    "randomly-initialized VGG16 or 224 × 224 from-scratch CNN control was trained.",
    "**Frozen VGG16 only.** No convolutional layer was unfrozen, so the comparison does not test whether "
    "fine-tuning would improve VGG16 further. Feature extraction was chosen to match the project brief and "
    "the 2 GB memory budget.",
    "**Simple CNN training recipe.** The from-scratch CNN used a fixed learning rate, no learning-rate "
    "schedule, no early stopping, no batch normalization, no class weighting, and only horizontal-flip "
    "augmentation. Its 86.67% result is the outcome of that specified recipe, not the best achievable by a "
    "small CNN on this dataset.",
    "**Hardware-specific training configuration.** VGG16 training used batch size 4 instead of 16, and "
    "evaluation used batch size 8 for VGG16 versus 32 for the CNN, to fit 2,048 MiB of VRAM. Training and "
    "evaluation times are specific to this laptop and are not architecture-only benchmarks.",
    "**Local, unauthenticated web service.** The backend binds to localhost and has no authentication, "
    "HTTPS, rate limiting, or CORS policy for remote access. The FastAPI endpoints are synchronous and "
    "serialized by one global inference lock, so concurrent requests queue rather than execute in parallel. "
    "The system was tested with one browser session and a small concurrency test, not production load.",
    "**Calibration and confidence display.** Softmax probabilities are used directly as confidence without "
    "temperature scaling or other calibration (Guo et al., 2017). The 60% low-confidence warning in the UI "
    "is a heuristic, not a validated uncertainty threshold, and overconfident errors remain possible.",
    "**Fallback paths not exercised in live serving.** Per-model CUDA-to-CPU fallback, automatic "
    "batch-size halving on OOM, and the 503/500 error paths are implemented and unit-level sanity was "
    "performed, but they were not triggered during the recorded live run because CUDA and both checkpoints "
    "worked. Their behavior is therefore verified by code review rather than by a live incident.",
    "**Minor operational rough edges.** A few JPEGs emit harmless Pillow truncation warnings while still "
    "decoding correctly; the offline hint in the UI shows relative script paths and assumes the project root "
    "as working directory; and exact bitwise reproducibility of training is not guaranteed because cuDNN "
    "benchmark mode is enabled.",
])

# --- 18. Conclusion --------------------------------------------------------
rb.h1("18. Conclusion")
rb.p(
    "This project delivered a complete, reproducible pipeline for cat-versus-dog image classification and a "
    "working local web application for using the trained models. The dataset was verified image by image, "
    "two zero-byte files were removed, and 24,998 usable images were divided into stratified, disjoint "
    "training (17,498), validation (3,748), and test (3,752) sets with a fixed seed and a manifest recording "
    "the split hashes. A small CNN was trained from scratch for 10 epochs at 128 × 128, and a frozen "
    "ImageNet-pretrained VGG16 with a new 25,088 → 256 → 2 classifier was trained for 5 epochs at 224 × 224 "
    "with a batch size of 4 to fit the 2 GB GPU."
)
rb.p(
    "On the independent test set, the from-scratch CNN achieved 86.67% accuracy (3,252 of 3,752 images; "
    "macro F1 0.8664) after reaching 86.50% validation accuracy at epoch 10. VGG16 transfer learning achieved "
    "98.67% test accuracy (3,702 of 3,752 images; macro F1 0.9867) after reaching 98.88% validation accuracy "
    "at epoch 4. The 11.99-percentage-point difference corresponds to 450 fewer errors, a 90% reduction, and "
    "the confusion matrices show that the improvement is concentrated in the CNN's weakest area: dogs "
    "misclassified as cats. Validation and test results agree within 0.21 percentage points for both models, "
    "supporting the integrity of the split and checkpoint selection."
)
rb.p(
    "The comparative result is clear for this task and hardware: transfer learning from VGG16 is "
    "substantially more accurate and better balanced across classes, at the cost of a larger checkpoint, "
    "longer training, and slower inference. The from-scratch CNN remains a lightweight, fast-training "
    "alternative with respectable accuracy for its size. Both checkpoints were integrated into a FastAPI "
    "backend and Streamlit frontend, verified with 53 automated API checks and live browser tests including "
    "invalid uploads and backend outages. The project thus meets its objectives and, at the same time, "
    "documents its own limitations and the experiments needed to isolate the causes of the observed gap."
)

# --- 19. Future Work -------------------------------------------------------
rb.h1("19. Future Work")
rb.p("Several extensions would strengthen either the scientific comparison or the delivered application:")
rb.bullets([
    "**Fine-tune VGG16.** Unfreeze the deeper convolutional blocks and train them with a smaller or "
    "discriminative learning rate, comparing accuracy and cost against the frozen-feature baseline on the "
    "same split.",
    "**Run controlled ablations.** Train a randomly initialized VGG16 from scratch and a 224 × 224 "
    "from-scratch CNN to separate the effects of pretrained weights, depth, and input resolution. Compare "
    "batch sizes under a fixed optimization-step budget where hardware allows.",
    "**Strengthen the from-scratch baseline.** Add batch normalization, richer augmentation such as random "
    "resized crops, rotation, and colour jitter (Shorten & Khoshgoftaar, 2019), learning-rate scheduling, "
    "early stopping, and class-balanced loss or threshold tuning to address the Cat bias.",
    "**Evaluate modern backbones within the same memory budget.** Compare ResNet-style residual networks "
    "(He et al., 2016), EfficientNet (Tan & Le, 2019), or compact vision transformers using mixed precision "
    "and gradient checkpointing to fit 2 GB of VRAM.",
    "**Quantify uncertainty.** Use k-fold cross-validation or multiple seeds and report confidence "
    "intervals and paired significance tests across models. Add calibration analysis and temperature "
    "scaling to make confidence scores more trustworthy (Guo et al., 2017).",
    "**Test robustness and out-of-distribution behavior.** Evaluate on external cat/dog photographs and on "
    "non-target images, and add a rejection class or calibrated confidence threshold so the application can "
    "answer \"neither\" instead of forcing a Cat/Dog label.",
    "**Add explainability.** Integrate Grad-CAM or saliency maps (Selvaraju et al., 2017) into the web "
    "interface so users can see which image regions influenced each prediction, and use them to diagnose "
    "residual errors.",
    "**Harden and scale the application.** Add authentication, HTTPS, rate limiting, configurable CORS and "
    "host binding, structured logging, Docker packaging, model warm-up at startup, and an asynchronous or "
    "queued inference path. Optimize checkpoints with ONNX Runtime, quantization, or TorchScript for faster "
    "CPU and edge inference.",
    "**Enrich the user experience.** Offer side-by-side CNN/VGG16 predictions for the same upload, batch "
    "classification, probability history, and optional camera capture on mobile devices.",
])

# --- 20. References --------------------------------------------------------
rb.h1("20. References", page_break=True)
rb.p("References are listed in alphabetical order. Web resources were accessed in December 2026.", size=10, italic=True, color=GREY, space_after=8)
REFERENCES = [
    "Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In Proceedings of the 2009 IEEE Conference on Computer Vision and Pattern Recognition (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848",
    "FastAPI. (n.d.). FastAPI documentation. https://fastapi.tiangolo.com/",
    "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep learning. MIT Press. https://www.deeplearningbook.org/",
    "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In Proceedings of the 34th International Conference on Machine Learning (PMLR 70, pp. 1321–1330). https://proceedings.mlr.press/v70/guo17a.html",
    "Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., ... Oliphant, T. E. (2020). Array programming with NumPy. Nature, 585, 357–362. https://doi.org/10.1038/s41586-020-2649-2",
    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In Proceedings of the 2016 IEEE Conference on Computer Vision and Pattern Recognition (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90",
    "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. Computing in Science & Engineering, 9(3), 90–95. https://doi.org/10.1109/MCSE.2007.55",
    "Kaggle. (2013). Dogs vs. Cats [Competition dataset]. https://www.kaggle.com/c/dogs-vs-cats",
    "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In 3rd International Conference on Learning Representations (ICLR 2015). https://arxiv.org/abs/1412.6980",
    "Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. In Advances in Neural Information Processing Systems 25 (pp. 1097–1105). https://papers.nips.cc/paper/4824-imagenet-classification-with-deep-convolutional-neural-networks",
    "LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proceedings of the IEEE, 86(11), 2278–2324. https://doi.org/10.1109/5.726791",
    "Microsoft. (n.d.). Cats and Dogs dataset archive (kagglecatsanddogs_5340.zip). https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip",
    "Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. IEEE Transactions on Knowledge and Data Engineering, 22(10), 1345–1359. https://doi.org/10.1109/TKDE.2009.191",
    "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. In Advances in Neural Information Processing Systems 32. https://papers.nips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html",
    "Pillow. (n.d.). Pillow documentation. https://pillow.readthedocs.io/en/stable/",
    "PyTorch. (n.d.). PyTorch documentation. https://pytorch.org/docs/stable/index.html",
    "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In Proceedings of the 2017 IEEE International Conference on Computer Vision (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74",
    "Sharif Razavian, A., Azizpour, H., Sullivan, J., & Carlsson, S. (2014). CNN features off-the-shelf: An astounding baseline for recognition. In Proceedings of the 2014 IEEE Conference on Computer Vision and Pattern Recognition Workshops (pp. 806–813). https://doi.org/10.1109/CVPRW.2014.131",
    "Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. Journal of Big Data, 6, 60. https://doi.org/10.1186/s40537-019-0197-0",
    "Simonyan, K., & Zisserman, A. (2014). Very deep convolutional networks for large-scale image recognition. https://arxiv.org/abs/1409.1556",
    "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. Journal of Machine Learning Research, 15, 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html",
    "Streamlit. (n.d.). Streamlit documentation. https://docs.streamlit.io/",
    "Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In Proceedings of the 36th International Conference on Machine Learning (PMLR 97, pp. 6105–6114). https://proceedings.mlr.press/v97/tan19a.html",
    "Torchvision. (n.d.). Torchvision documentation: Models and pre-trained weights. https://pytorch.org/vision/stable/models.html",
    "Uvicorn. (n.d.). Uvicorn documentation. https://www.uvicorn.org/",
    "Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? In Advances in Neural Information Processing Systems 27 (pp. 3320–3328). https://papers.nips.cc/paper/5347-how-transferable-are-features-in-deep-neural-networks",
]
for ref in REFERENCES:
    par = rb.doc.add_paragraph()
    pf = par.paragraph_format
    pf.alignment = ALIGN["left"]
    pf.left_indent = Cm(0.8)
    pf.first_line_indent = Cm(-0.8)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.05
    add_rich_text(par, ref, size=10, color=DARK)

# --- Appendix A ------------------------------------------------------------
rb.h1("Appendix A. Example API Exchange", page_break=True)
rb.p(
    "The examples below are real exchanges with the locally running API during testing. The client snippet "
    "follows the pattern used in `scripts/test_api.py`. The response reports probabilities rounded to six "
    "decimal places; extreme values therefore appear as exactly 1.0 or 0.0."
)
rb.code(
    """import requests

with open(r"Cats_vs_Dogs_Deep_Learning\\sample_images\\sample_dog.jpg", "rb") as f:
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"file": ("sample_dog.jpg", f, "image/jpeg")},
        data={"model": "cnn"},
        timeout=120,
    )
print(response.status_code)
print(response.json())"""
)
rb.p("Recorded response for the CNN on `sample_dog.jpg`:")
rb.code(
    """{
  "model": "cnn",
  "display_name": "CNN (from scratch)",
  "predicted_class": "Dog",
  "confidence": 0.910006,
  "confidence_percent": 91.0,
  "probabilities": {"Cat": 0.089994, "Dog": 0.910006},
  "device": "cuda",
  "filename": "sample_dog.jpg",
  "inference_ms": 14.68
}"""
)
rb.table(
    "Recorded API predictions for the two sample test images with both models.",
    ["Model", "Image", "Predicted", "Confidence", "P(Cat) / P(Dog)", "inference_ms"],
    [
        ["cnn", "sample_cat.jpg", "Cat", "100.00%", "1.0 / 0.0", "1000.79 (first call)"],
        ["cnn", "sample_dog.jpg", "Dog", "91.00%", "0.089994 / 0.910006", "14.68"],
        ["vgg16", "sample_cat.jpg", "Cat", "100.00%", "1.0 / 0.0", "136.42"],
        ["vgg16", "sample_dog.jpg", "Dog", "100.00%", "0.0 / 1.0", "41.98"],
    ],
    [1.6, 3.0, 1.9, 2.0, 4.2, 3.4],
    align=["center", "left", "center", "center", "center", "center"],
    font_size=8.6,
)
rb.p(
    "The first call after startup is slower because CUDA kernels and memory are initialized. Latency varies "
    "with device state and lock contention; it is not a benchmark."
)

# --- Appendix B ------------------------------------------------------------
rb.h1("Appendix B. Reproducible Commands and Artifact Inventory")
rb.h2("B.1 Commands")
rb.p(
    "The commands below were used during the project. They are safe to re-run except for the training "
    "commands, which must only be run with `--force` if the checkpoints are intentionally to be replaced."
)
rb.code(
    """# 1) FastAPI backend (Terminal 1, any working directory)
D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe -u Cats_vs_Dogs_Deep_Learning\\scripts\\main.py

# 2) Streamlit frontend (Terminal 2, from the project root so .streamlit\\config.toml applies)
cd Cats_vs_Dogs_Deep_Learning
D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe -m streamlit run scripts\\app.py --server.port 8501 --server.address 127.0.0.1

# 3) Automated API suite against the running backend
D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe Cats_vs_Dogs_Deep_Learning\\scripts\\test_api.py --require-cnn --require-vgg

# 4) Read-only evaluation (rewrites metrics/charts in outputs; never modifies checkpoints)
D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe Cats_vs_Dogs_Deep_Learning\\scripts\\eval.py

# 5) Regenerate this report from the recorded artifacts
D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe Cats_vs_Dogs_Deep_Learning\\scripts\\build_report.py

# 6) Training scripts skip work when valid checkpoints/history already exist.
#    Add --force only to intentionally retrain (this replaces the saved checkpoints), or --resume to continue.
D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe Cats_vs_Dogs_Deep_Learning\\scripts\\train_cnn.py
D:\\Cats_vs_Dogs_storage\\.venv\\Scripts\\python.exe Cats_vs_Dogs_Deep_Learning\\scripts\\train_vgg16.py"""
)

rb.h2("B.2 Artifact Inventory")
rb.table(
    "Key project artifacts and their contents.",
    ["Artifact", "Location", "Contents"],
    [
        ["Dataset manifest", "D:\\...\\outputs\\data_manifest.json", "Archive size, counts, invalid images, splits, leakage checks, split-list SHA-256"],
        ["Evaluation metrics", "D:\\...\\outputs\\eval_metrics.json", "Accuracy, precision/recall/F1 (macro, weighted, per class), classification reports, confusion matrices, timings, class-order checks"],
        ["Evaluation report", "D:\\...\\outputs\\eval_report.txt", "Human-readable summary of the same evaluation"],
        ["Training histories", "D:\\...\\outputs\\cnn_history.json, vgg_history.json", "Per-epoch train/validation loss and accuracy"],
        ["Charts", "D:\\...\\outputs\\*_curves.png, *_confusion.png, comparison.png", "Learning curves, confusion-matrix heatmaps, test-accuracy comparison"],
        ["Best checkpoints", "D:\\...\\models\\cnn_model.pth, vgg_model.pth", "Saved state dictionaries used for evaluation and serving"],
        ["Model metadata", "D:\\...\\models\\cnn_meta.json, vgg_meta.json", "Architecture, preprocessing, hyperparameters, best validation accuracy, environment"],
        ["Run logs", "D:\\...\\outputs\\*.log", "Preparation, smoke test, training, evaluation, API, UI, and verification logs"],
        ["Application screenshots", "C:\\...\\Cats_vs_Dogs\\screenshots\\ui_*.png", "Ten screenshots of the live Streamlit application"],
        ["Operational documentation", "C:\\...\\Cats_vs_Dogs\\README.md", "Setup, run commands, API reference, results, and screenshot guide"],
    ],
    [2.9, 5.0, 8.3],
    align=["left", "left", "left"],
    font_size=8.4,
)
rb.p(
    "This DOCX report is generated from the JSON artifacts and charts listed above by `scripts/build_report.py`. "
    "If the underlying evaluation is ever intentionally regenerated, re-running the script rebuilds the report "
    "from the new artifacts.",
    space_before=4,
)

end_par = rb.p("— End of Report —", align="center", size=10, italic=True, color=GREY, space_before=18)

# --------------------------------------------------------------------------
# Finalize: build the contents list from recorded headings, then save
# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Cats vs Dogs graduation report (DOCX)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output .docx path")
    args = parser.parse_args()

    rb.finalize_toc()
    output_path = Path(args.output).resolve()
    rb.save(output_path)

    # Lightweight validation of the generated package
    check = Document(str(output_path))
    n_tables = len(check.tables)
    n_inline_shapes = len(check.inline_shapes)
    n_paragraphs = len(check.paragraphs)
    print(f"Wrote: {output_path}")
    print(f"Size: {output_path.stat().st_size:,} bytes")
    print(f"Contents: {n_paragraphs} paragraphs, {n_tables} tables, {n_inline_shapes} inline images")
    print(f"Numbered tables: {rb.table_count}; numbered figures: {rb.figure_count}")


if __name__ == "__main__":
    main()
