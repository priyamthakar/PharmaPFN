#!/usr/bin/env python
"""Finalize a Zotero-injected manuscript .docx so that:

1. The ADDIN ZOTERO_BIBL field appended by zotero inject_citations is relocated into
   the '6. References' section (replacing [[ZOTERO_BIBL_PLACEHOLDER]], before
   '7. Supporting information').
2. Its cached field display contains the 41 formatted NLM references from MANUSCRIPT.md
   in 'Bibliography' style (Times New Roman 12 pt black), structured as a native
   multi-paragraph Word complex field (begin/instrText/separate on Ref 1, end on Ref 41)
   so the bibliography renders immediately AND refreshes cleanly in-place when the user
   clicks Zotero -> Refresh in Microsoft Word.
3. All other OOXML ZIP parts (images, styles, customXml, relationships) are preserved
   byte-for-byte.

Usage:
    python finalize_zotero_docx.py --cited STAGING_CITED.docx --md MANUSCRIPT.md --out FINAL.docx
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from lxml import etree

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
W = f"{{{W_NS}}}"
MARKER = "[[ZOTERO_BIBL_PLACEHOLDER]]"
TOKEN = re.compile(r"(\*\*|\*|<sub>|</sub>|<sup>|</sup>)")


def _make_rpr(bold: bool = False, italic: bool = False, sub: bool = False, sup: bool = False) -> etree._Element:
    rpr = etree.Element(W + "rPr")
    rf = etree.SubElement(rpr, W + "rFonts")
    for att in ("ascii", "hAnsi", "eastAsia", "cs"):
        rf.set(W + att, "Times New Roman")
    if bold:
        etree.SubElement(rpr, W + "b")
    if italic:
        etree.SubElement(rpr, W + "i")
    col = etree.SubElement(rpr, W + "color")
    col.set(W + "val", "000000")
    sz = etree.SubElement(rpr, W + "sz")
    sz.set(W + "val", "24")
    sz_cs = etree.SubElement(rpr, W + "szCs")
    sz_cs.set(W + "val", "24")
    if sub:
        va = etree.SubElement(rpr, W + "vertAlign")
        va.set(W + "val", "subscript")
    elif sup:
        va = etree.SubElement(rpr, W + "vertAlign")
        va.set(W + "val", "superscript")
    return rpr


def _make_text_run(text: str, bold: bool = False, italic: bool = False, sub: bool = False, sup: bool = False) -> etree._Element:
    r = etree.Element(W + "r")
    r.append(_make_rpr(bold=bold, italic=italic, sub=sub, sup=sup))
    parts = text.split("\t")
    for idx, part in enumerate(parts):
        if idx > 0:
            etree.SubElement(r, W + "tab")
        if part:
            t = etree.SubElement(r, W + "t")
            if part[0].isspace() or part[-1].isspace():
                t.set(f"{{{XML_NS}}}space", "preserve")
            t.text = part
    return r


def _make_fld_run(fld_type: str) -> etree._Element:
    r = etree.Element(W + "r")
    fc = etree.SubElement(r, W + "fldChar")
    fc.set(W + "fldCharType", fld_type)
    return r


def _make_instr_run(instr: str) -> etree._Element:
    r = etree.Element(W + "r")
    it = etree.SubElement(r, W + "instrText")
    it.set(f"{{{XML_NS}}}space", "preserve")
    it.text = instr
    return r


def _add_inline_runs(p: etree._Element, text: str) -> None:
    b, i, stack = False, False, []
    for tok in TOKEN.split(text):
        if not tok:
            continue
        if tok == "**":
            b = not b
        elif tok == "*":
            i = not i
        elif tok in ("<sub>", "<sup>"):
            stack.append(tok)
        elif tok in ("</sub>", "</sup>"):
            stack.pop()
        else:
            inner = stack[-1] if stack else None
            p.append(_make_text_run(tok, bold=b, italic=i, sub=inner == "<sub>", sup=inner == "<sup>"))


def _extract_refs(md_path: Path) -> list[tuple[str, str]]:
    md = md_path.read_text(encoding="utf-8")
    part = md.split("\n## 6. References", 1)[1].split("\n## 7.", 1)[0]
    refs: list[tuple[str, str]] = []
    for ln in part.splitlines():
        if re.match(r"\d+\. ", ln):
            num, rest = ln.split(". ", 1)
            refs.append((num, rest))
    return refs


def _make_bib_paragraph(num: str, rest: str, instr: str | None = None, close_field: bool = False) -> etree._Element:
    p = etree.Element(W + "p")
    ppr = etree.SubElement(p, W + "pPr")
    ps = etree.SubElement(ppr, W + "pStyle")
    ps.set(W + "val", "Bibliography")
    if instr is not None:
        p.append(_make_fld_run("begin"))
        p.append(_make_instr_run(instr))
        p.append(_make_fld_run("separate"))
    p.append(_make_text_run(f"{num}.\t"))
    _add_inline_runs(p, rest)
    if close_field:
        p.append(_make_fld_run("end"))
    return p


def finalize(cited_docx: Path, md_path: Path, out_docx: Path) -> None:
    refs = _extract_refs(md_path)
    if not refs:
        raise ValueError(f"No references found in {md_path}")

    with zipfile.ZipFile(cited_docx, "r") as zin:
        doc_xml = zin.read("word/document.xml")
        other_entries = [(info, zin.read(info.filename)) for info in zin.infolist() if info.filename != "word/document.xml"]

    root = etree.fromstring(doc_xml)
    body = root.find(W + "body")
    if body is None:
        raise ValueError("Missing w:body in document.xml")

    # 1. Locate and remove the appended ZOTERO_BIBL paragraph at the end of body
    bibl_instr = None
    bibl_para = None
    for p in list(body.findall(W + "p")):
        instrs = [el.text or "" for el in p.findall(f".//{W}instrText")]
        joined = "".join(instrs)
        if "ZOTERO_BIBL" in joined:
            bibl_instr = joined
            bibl_para = p
            break
    if bibl_para is None or bibl_instr is None:
        raise ValueError("No ADDIN ZOTERO_BIBL field found in cited .docx")
    body.remove(bibl_para)

    # 2. Locate the [[ZOTERO_BIBL_PLACEHOLDER]] paragraph inside 6. References
    marker_para = None
    for p in list(body.findall(W + "p")):
        txt = "".join(t.text or "" for t in p.findall(f".//{W}t"))
        if MARKER in txt:
            marker_para = p
            break
    if marker_para is None:
        raise ValueError(f"Marker paragraph {MARKER!r} not found in document.xml")

    idx = list(body).index(marker_para)
    body.remove(marker_para)

    # 3. Insert the 41 Bibliography-styled paragraphs wrapped in the ZOTERO_BIBL complex field
    for k, (num, rest) in enumerate(refs):
        p = _make_bib_paragraph(
            num,
            rest,
            instr=bibl_instr if k == 0 else None,
            close_field=(k == len(refs) - 1),
        )
        body.insert(idx + k, p)

    new_doc_xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_docx, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in other_entries:
            zout.writestr(info, data)
        zout.writestr("word/document.xml", new_doc_xml)

    # Sanity check counts
    xml_str = new_doc_xml.decode("utf-8")
    n_items = xml_str.count("ADDIN ZOTERO_ITEM CSL_CITATION")
    n_bibl = xml_str.count("ADDIN ZOTERO_BIBL")
    n_zcite = xml_str.count("<zcite")
    print(f"Finalized {out_docx}: {n_items} ZOTERO_ITEM fields, {n_bibl} ZOTERO_BIBL field "
          f"(wrapping {len(refs)} Bibliography paragraphs), {n_zcite} leftover <zcite tags")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cited", type=Path, required=True)
    ap.add_argument("--md", type=Path, default=Path(__file__).resolve().parent.parent / "MANUSCRIPT.md")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "ReleasePFN and FormulationPFN.docx")
    a = ap.parse_args()
    finalize(a.cited, a.md, a.out)


if __name__ == "__main__":
    main()
