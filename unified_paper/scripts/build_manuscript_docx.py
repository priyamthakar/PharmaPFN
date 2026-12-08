#!/usr/bin/env python
"""Build the submission Word document from unified_paper/MANUSCRIPT.md.

Standard manuscript layout:
A4 with 1 in margins, Times New Roman 12 pt black everywhere, justified body at 1.5 lines with 6 pt
after, numbered bold headings, captions as Normal paragraphs with bold runs, Table Grid tables with
0.5 pt borders, no shading, a bold repeated header row and centred 12 pt cells, bold-italic table notes,
and NLM references with a 0.35 in hanging indent.

Supported Markdown subset (everything MANUSCRIPT.md uses):
    # title / ## level 1 / ### level 2 / #### level 3 headings
    paragraphs with **bold**, *italic*, <sub>, <sup>
    "- " bullets
    pipe tables, with "**Table n. ...**" caption above and "*Note.* ..." below; a row whose only
        filled cell is the first, written *label*, becomes a merged group row
    ![Figure n](figures/main/x.png) followed by a "**Figure n. ...**" caption
    <div class="equation">TEXT  (n)</div>
    numbered reference entries "n. text" inside the References section

Usage:
    python unified_paper/scripts/build_manuscript_docx.py [--md PATH] [--out PATH]

If the output file already exists and was not produced by this script, it is first copied to a
".stub_<date>.docx" backup next to it (once), so nothing is lost.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt, RGBColor, Twips
from PIL import Image

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DEFAULT_MD = PAPER / "MANUSCRIPT.md"
DEFAULT_OUT = PAPER / "ReleasePFN and FormulationPFN.docx"
GENERATOR_TAG = "build_manuscript_docx.py"

FONT = "Times New Roman"
SIZE = Pt(12)
BLACK = RGBColor(0, 0, 0)
PAGE_W, PAGE_H = Twips(11906), Twips(16838)  # A4
MARGIN = Inches(1)
TEXT_W_TWIPS = 11906 - 2 * 1440  # 9026 twips = 6.27 in
TEXT_W = Twips(TEXT_W_TWIPS)
MAX_FIG_H = Inches(8.0)

# House-format constants. The brief asked for header shading and right-aligned numbers; the house
# format (which governs) requires no shading and centred cells, so both are fixed here.
TABLE_SHADING = None
CELL_ALIGN = WD_ALIGN_PARAGRAPH.CENTER


# ----------------------------------------------------------------------------------------------
# Low-level formatting helpers
# ----------------------------------------------------------------------------------------------
def _rfonts(rpr):
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(att)) is not None:
            del rf.attrib[qn(att)]
    for att in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(att), FONT)


def _strip_color(rpr):
    for c in rpr.findall(qn("w:color")):
        rpr.remove(c)
    col = OxmlElement("w:color")
    col.set(qn("w:val"), "000000")
    rpr.append(col)


def style_font(style, bold=None, italic=None):
    f = style.font
    f.name, f.size, f.color.rgb = FONT, SIZE, BLACK
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    rpr = style.element.get_or_add_rPr()
    _rfonts(rpr)
    _strip_color(rpr)
    for cs in rpr.findall(qn("w:szCs")):  # template headings keep a 13-14 pt complex-script size
        cs.set(qn("w:val"), str(int(SIZE.pt * 2)))


def para_format(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.5, before=0, after=6, keep=False,
                left=None, first=None):
    pf = p.paragraph_format
    pf.alignment = align
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE if line != 1.0 else WD_LINE_SPACING.SINGLE
    pf.line_spacing = line
    pf.space_before, pf.space_after = Pt(before), Pt(after)
    pf.first_line_indent = Inches(0) if first is None else first
    if left is not None:
        pf.left_indent = left
    pf.keep_with_next = keep
    return p


def run_font(run, bold=False, italic=False, sub=False, sup=False):
    run.font.name, run.font.size, run.font.color.rgb = FONT, SIZE, BLACK
    run.bold, run.italic = bold or None, italic or None
    if sub:
        run.font.subscript = True
    elif sup:
        run.font.superscript = True
    _rfonts(run._element.get_or_add_rPr())


TOKEN = re.compile(r"(\*\*|\*|<sub>|</sub>|<sup>|</sup>)")
CITE_TOKEN = re.compile(r"(\(\d{1,2}(?:[,–]\s?\d{1,2})*\))")
ZOTERO_BIBL_MARKER = "[[ZOTERO_BIBL_PLACEHOLDER]]"


def _expand_cite_nums(cite_group: str) -> list[int]:
    inner = cite_group.strip()[1:-1]
    nums: list[int] = []
    for part in inner.replace(" ", "").split(","):
        if "–" in part:
            a, b = map(int, part.split("–"))
            nums.extend(range(a, b + 1))
        else:
            nums.append(int(part))
    return nums


def add_inline(p, text, bold=False, italic=False, zotero_map=None):
    """Add Markdown-subset text to paragraph p as formatted runs.

    When zotero_map ({'1': 'ITEMKEY', ...}) is provided, numeric in-text citations
    like '(1,2)' or '(14–16)' are emitted in dedicated TextRuns as
    '<zcite keys="..." num="..."/>' placeholders for zotero inject_citations.
    """
    b, i, stack = bold, italic, []
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok == "**":
            b = not b if not bold else True
        elif tok == "*":
            i = not i if not italic else True
        elif tok in ("<sub>", "<sup>"):
            stack.append(tok)
        elif tok in ("</sub>", "</sup>"):
            stack.pop()
        else:
            inner = stack[-1] if stack else None
            if zotero_map and inner is None:
                for piece in CITE_TOKEN.split(tok):
                    if not piece:
                        continue
                    if CITE_TOKEN.fullmatch(piece):
                        nums = _expand_cite_nums(piece)
                        keys = [zotero_map[str(n)] for n in nums]
                        tag = f'<zcite keys="{",".join(keys)}" num="{",".join(map(str, nums))}"/>'
                        run_font(p.add_run(tag), bold=b, italic=i)
                    else:
                        run_font(p.add_run(piece), bold=b, italic=i)
            else:
                run_font(p.add_run(tok), bold=b, italic=i, sub=inner == "<sub>", sup=inner == "<sup>")
    return p


def set_cell_margins_and_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    # 100 % width, fixed layout, centred
    w = tblPr.find(qn("w:tblW"))
    if w is None:
        w = OxmlElement("w:tblW")
        tblPr.append(w)
    w.set(qn("w:w"), "5000")
    w.set(qn("w:type"), "pct")
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblPr.append(lay)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")  # 0.5 pt
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
        borders.append(e)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)


def cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    c = OxmlElement("w:cantSplit")
    c.set(qn("w:val"), "true")
    trPr.append(c)


def plain(text):
    return re.sub(r"<[^>]+>|\*", "", text)


# ----------------------------------------------------------------------------------------------
# Document setup
# ----------------------------------------------------------------------------------------------
def new_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = PAGE_W, PAGE_H
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = MARGIN
    sec.header_distance = sec.footer_distance = Inches(1.25 / 2.54)
    st = doc.styles
    normal = st["Normal"]
    style_font(normal)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.line_spacing_rule, pf.line_spacing = WD_LINE_SPACING.MULTIPLE, 1.5
    pf.space_before, pf.space_after, pf.first_line_indent = Pt(0), Pt(6), Inches(0)
    for name, bold, italic, before, after in (("Heading 1", True, False, 18, 4), ("Heading 2", True, False, 12, 3),
                                              ("Heading 3", True, True, 12, 3)):
        s = st[name]
        style_font(s, bold=bold, italic=italic)
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
        s.paragraph_format.line_spacing = 1.5
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for name in ("Title", "List Bullet", "Table Grid"):
        if name in [x.name for x in st]:
            style_font(st[name]) if name != "Table Grid" else None
    if "Bibliography" not in [x.name for x in st]:
        from docx.enum.style import WD_STYLE_TYPE
        bib = st.add_style("Bibliography", WD_STYLE_TYPE.PARAGRAPH)
        bib.base_style = normal
    bib = st["Bibliography"]
    style_font(bib)
    bpf = bib.paragraph_format
    bpf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    bpf.line_spacing_rule, bpf.line_spacing = WD_LINE_SPACING.SINGLE, 1.0
    bpf.space_before, bpf.space_after = Pt(0), Pt(12)
    bpf.left_indent, bpf.first_line_indent = Inches(0.35), Inches(-0.35)
    bpf.tab_stops.add_tab_stop(Inches(0.35))
    dd = st.element.find(qn("w:docDefaults"))
    if dd is not None:
        rpr = dd.find(qn("w:rPrDefault") + "/" + qn("w:rPr"))
        if rpr is not None:
            _rfonts(rpr)
            for tag in ("w:sz", "w:szCs"):  # template default is 11 pt
                for el in rpr.findall(qn(tag)):
                    el.set(qn("w:val"), str(int(SIZE.pt * 2)))
    cp = doc.core_properties
    cp.title = "ReleasePFN and FormulationPFN"
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = f"Generated by {GENERATOR_TAG} from MANUSCRIPT.md"
    return doc


# ----------------------------------------------------------------------------------------------
# Block renderers
# ----------------------------------------------------------------------------------------------
CHAR_TW = 118   # approximate advance of one Times New Roman 12 pt character, in twips
CELL_PAD = 240  # left + right cell margins plus slack, in twips


def parse_table(lines):
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        rows.append(cells)
    assert all(len(r) == len(rows[0]) for r in rows), "ragged table"
    return rows


def _longest_token(text):
    # Word may break after spaces, hyphens, en dashes and slashes
    return max((len(t) for t in re.split(r"[ /\-–]", plain(text)) if t), default=1)


def column_widths(rows, avail):
    """Give every column room for its longest unbreakable token, then share the rest by content length."""
    ncol = len(rows[0])
    body = [r for r in rows[1:] if not _is_group(r)]
    mins, needs = [], []
    for j in range(ncol):
        tok = max(_longest_token(r[j]) for r in [rows[0]] + body)
        mins.append(tok * CHAR_TW + CELL_PAD)
        lens = sorted(len(plain(r[j])) for r in body) or [1]
        typical = lens[min(len(lens) - 1, int(0.75 * len(lens)))]  # 75th percentile cell length
        target = max(typical, 0.35 * len(plain(rows[0][j])))
        needs.append(max(mins[-1], min(target, 40) * CHAR_TW + CELL_PAD))
    if sum(mins) >= avail:
        return [int(avail * m / sum(mins)) for m in mins]
    extra = avail - sum(mins)
    gaps = [nd - m for nd, m in zip(needs, mins)]
    if sum(gaps) <= extra:
        rest = extra - sum(gaps)
        return [int(nd + rest * nd / sum(needs)) for nd in needs]
    return [int(m + extra * g / sum(gaps)) for m, g in zip(mins, gaps)]


def render_table(doc, lines, avail=TEXT_W_TWIPS):
    rows = parse_table(lines)
    ncol = len(rows[0])
    widths = column_widths(rows, avail)
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = doc.styles["Table Grid"]
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_cell_margins_and_borders(table)
    grid = table._tbl.tblGrid
    for gc, wd in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(wd))
    for i, r in enumerate(rows):
        row = table.rows[i]
        cant_split(row)
        if i == 0:
            repeat_header(row)
        if i > 0 and _is_group(r):
            merged = row.cells[0].merge(row.cells[-1])
            _fill_cell(merged, r[0], bold=False, width=sum(widths))
            continue
        for j, txt in enumerate(r):
            _fill_cell(row.cells[j], txt, bold=(i == 0), width=widths[j])
    return table


def _is_group(r):
    return bool(r[0]) and r[0].startswith("*") and not r[0].startswith("**") and all(not c for c in r[1:])


def _fill_cell(cell, text, bold, width):
    cell.width = Twips(width)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    para_format(p, align=CELL_ALIGN, line=1.0, before=0, after=2)
    add_inline(p, text, bold=bold)
    if TABLE_SHADING:  # house format: never shaded
        raise AssertionError("tables must not be shaded")


def render_equation(doc, inner):
    m = re.fullmatch(r"(.*?)\s+\((\d+)\)\s*", inner)
    eq, num = m.group(1), m.group(2)
    p = doc.add_paragraph()
    long = len(plain(eq)) > 70
    para_format(p, align=WD_ALIGN_PARAGRAPH.LEFT, line=1.0, before=6, after=6,
                left=Inches(0.4) if long else Inches(0))
    ts = p.paragraph_format.tab_stops
    if not long:
        ts.add_tab_stop(Twips(TEXT_W_TWIPS // 2), WD_TAB_ALIGNMENT.CENTER)
        run_font(p.add_run("\t"))
    ts.add_tab_stop(Twips(TEXT_W_TWIPS), WD_TAB_ALIGNMENT.RIGHT)
    add_inline(p, eq)
    run_font(p.add_run(f"\t({num})"))


def render_figure(doc, md_path, rel):
    img = (md_path.parent / rel).resolve()
    with Image.open(img) as im:
        w, h = im.size
    width = TEXT_W
    if Emu(int(width * h / w)) > MAX_FIG_H:
        width = Emu(int(MAX_FIG_H * w / h))
    p = doc.add_paragraph()
    para_format(p, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.0, before=6, after=6, keep=True)
    p.add_run().add_picture(str(img), width=width)


LAND_W_TWIPS = 16838 - 2 * 1440  # 13,958 twips = 9.69 in
WIDE_TABLE_COLS = 6              # tables with this many columns go on landscape pages


def _set_orientation(sectPr_holder_section, landscape):
    sec = sectPr_holder_section
    sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
    sec.page_width, sec.page_height = (PAGE_H, PAGE_W) if landscape else (PAGE_W, PAGE_H)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = MARGIN


def end_section_at(doc, paragraph):
    """Close the current section at `paragraph` (a copy of the body sectPr goes into its pPr)."""
    body_sectPr = doc.element.body.sectPr
    paragraph._p.get_or_add_pPr().append(copy.deepcopy(body_sectPr))


def _close_landscape(doc):
    """End the landscape section at the table note and continue in portrait. Returns False."""
    last = doc.element.body[-2]  # element before the body sectPr
    if last.tag != qn("w:p"):
        raise ValueError("a landscape table must be followed by its *Note.* paragraph")
    end_section_at(doc, doc.paragraphs[-1])
    _set_orientation(doc.sections[-1], landscape=False)
    return False


def build(md_path: Path, out: Path, zotero_map: dict[str, str] | None = None):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = new_document()
    section = None
    i, n = 0, len(lines)
    prev_kind = None
    landscape = False
    table_width = TEXT_W_TWIPS
    placed_bibl_marker = False
    while i < n:
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("# "):
            p = doc.add_paragraph()
            para_format(p, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5, before=0, after=6)
            add_inline(p, ln[2:], bold=True)
            prev_kind = "title"
        elif ln.startswith("#### "):
            add_inline(doc.add_paragraph(style="Heading 3"), ln[5:])
            prev_kind = "h"
        elif ln.startswith("### "):
            add_inline(doc.add_paragraph(style="Heading 2"), ln[4:])
            prev_kind = "h"
        elif ln.startswith("## "):
            section = ln[3:].strip()
            add_inline(doc.add_paragraph(style="Heading 1"), section)
            prev_kind = "h"
        elif ln.startswith("|"):
            block = []
            while i < n and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            render_table(doc, block, avail=table_width)
            prev_kind = "table"
            nxt = next((x for x in lines[i:] if x.strip()), "")
            if landscape and not nxt.startswith("*Note.*"):
                landscape, table_width = _close_landscape(doc), TEXT_W_TWIPS
            continue
        elif ln.startswith("!["):
            m = re.match(r"!\[[^\]]*\]\(([^)]+)\)", ln)
            render_figure(doc, md_path, m.group(1))
            prev_kind = "figure"
        elif ln.startswith('<div class="equation">'):
            inner = re.fullmatch(r'<div class="equation">(.*)</div>', ln.strip()).group(1)
            render_equation(doc, inner)
            prev_kind = "eq"
        elif ln.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            para_format(p)
            add_inline(p, ln[2:], zotero_map=zotero_map)
            prev_kind = "bullet"
        elif section and section.endswith("References") and re.match(r"\d+\. ", ln):
            if zotero_map:
                if not placed_bibl_marker:
                    p = doc.add_paragraph(style="Bibliography")
                    run_font(p.add_run(ZOTERO_BIBL_MARKER))
                    placed_bibl_marker = True
            else:
                num, rest = ln.split(". ", 1)
                p = doc.add_paragraph(style="Bibliography")
                run_font(p.add_run(f"{num}.\t"))
                add_inline(p, rest)
            prev_kind = "ref"
        elif ln.startswith("**Table "):
            header = next((x for x in lines[i + 1:] if x.strip()), "")
            if header.startswith("|") and len(parse_table([header])[0]) >= WIDE_TABLE_COLS and doc.paragraphs:
                end_section_at(doc, doc.paragraphs[-1])
                _set_orientation(doc.sections[-1], landscape=True)
                landscape, table_width = True, LAND_W_TWIPS
            p = doc.add_paragraph()
            para_format(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.15, before=5, after=3, keep=True)
            add_inline(p, ln, bold=True)
            prev_kind = "tcap"
        elif ln.startswith("*Note.*") and prev_kind == "table":
            p = doc.add_paragraph()
            para_format(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line=1.15, before=5, after=3)
            add_inline(p, ln, bold=True, italic=True)
            prev_kind = "tnote"
            if landscape:
                landscape, table_width = _close_landscape(doc), TEXT_W_TWIPS
        elif ln.startswith("**Figure ") and prev_kind == "figure":
            p = doc.add_paragraph()
            para_format(p)
            add_inline(p, ln, zotero_map=zotero_map)
            prev_kind = "fcap"
        elif ln.startswith("[") and ln.endswith("]") and prev_kind == "title":
            p = doc.add_paragraph()
            para_format(p, align=WD_ALIGN_PARAGRAPH.CENTER, line=1.5, before=0, after=6)
            add_inline(p, ln, bold=True)
            prev_kind = "authors"
        else:
            p = doc.add_paragraph()
            if section == "Abstract" and not ln.startswith("**Keywords:**"):
                para_format(p, line=1.15)
            else:
                para_format(p)
            use_z = zotero_map if (not section or not section.endswith("References")) else None
            add_inline(p, ln, zotero_map=use_z)
            prev_kind = "para"
        i += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    return doc


def backup_foreign_output(out: Path):
    """Keep one copy of a pre-existing output that this script did not write."""
    if not out.exists():
        return None
    try:
        existing = Document(str(out)).core_properties.comments or ""
    except Exception:  # unreadable: treat as foreign
        existing = ""
    if GENERATOR_TAG in existing:
        return None
    stamp = dt.datetime.fromtimestamp(out.stat().st_mtime).strftime("%Y-%m-%d")
    bak = out.with_name(f"{out.stem}.stub_{stamp}.docx")
    if not bak.exists():
        shutil.copy2(out, bak)
    return bak


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--md", type=Path, default=DEFAULT_MD)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--zotero-map", type=Path, default=None,
                    help="JSON file with {'refs': {'1': 'ITEMKEY', ...}} to emit <zcite> tags")
    a = ap.parse_args(argv)
    zotero_map = None
    if a.zotero_map:
        raw = json.loads(a.zotero_map.read_text(encoding="utf-8"))
        zotero_map = raw["refs"] if "refs" in raw else raw
    bak = backup_foreign_output(a.out)
    if bak:
        print(f"backed up existing {a.out.name} -> {bak.name}")
    doc = build(a.md, a.out, zotero_map=zotero_map)
    print(f"wrote {a.out} ({len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables, "
          f"{len(doc.inline_shapes)} figures)")


if __name__ == "__main__":
    main()
