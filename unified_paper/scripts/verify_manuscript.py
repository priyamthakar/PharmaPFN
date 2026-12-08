#!/usr/bin/env python
"""Read-only audit of unified_paper/MANUSCRIPT.md and the generated Word file.

  A  Numbers. Tables 1-4 in the Markdown must equal the tables rebuilt from the frozen CSVs by
     manuscript_values.py, and every value in manuscript_values.registry() must appear verbatim.
  B  Wording guardrails. Forbidden phrasings and required qualifiers from the audit guardrails.
     Every pattern rule is first run on a planted violation and on a clean sentence (self-test),
     so a rule that silently matches nothing fails loudly.
  C  Word file. Opens in python-docx; all headings, 5 tables (Tables 1-4 + SI Table 5) whose cell
     text equals the Markdown, exactly 5 inline images, Table/Figure captions, no Markdown residue,
     Times New Roman 12 pt black, A4 with 1 in margins, no page numbers, 41 references.

Prints word counts and a PASS/FAIL line per check. Exit code 0 only when every check passes.
This script never writes to any file.

Usage: python verify_manuscript.py [--md MANUSCRIPT.md] [--docx "ReleasePFN and FormulationPFN.docx"]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(HERE))

MD_DEFAULT = PAPER / "MANUSCRIPT.md"
DOCX_DEFAULT = PAPER / "ReleasePFN and FormulationPFN.docx"
TITLE = ("ReleasePFN and FormulationPFN: Pretrained Prior-Fitted Models for Few-Shot Cross-Lab "
         "Formulation Transfer and Drug-Release Forecasting")
N_REFS = 41
EXPECTED_HEADINGS = [
    "Abstract",
    "1. Introduction",
    "2. Results",
    "2.1 Model architecture, benchmark corpora and split design",
    "2.2 Factorial ablation of synthetic prior components",
    "2.3 Cross-study prediction of static formulation properties",
    "2.4 Forecasting polymeric drug-release profiles from early timepoints",
    "2.5 Predictive uncertainty, context scaling and data-overlap audits",
    "3. Discussion",
    "3.1 Role of simulated between-group shifts",
    "3.2 Trade-off between physical regularity and average error",
    "3.3 Practical model selection across data regimes",
    "3.4 Study limitations",
    "3.5 Follow-up sensitivity experiments",
    "3.6 Conclusions and future outlook",
    "4. Methods",
    "4.1 Network architecture and output distribution",
    "4.2 Static formulation prior and pretraining",
    "4.3 Longitudinal release prior and pretraining",
    "4.4 Factorial experimental design",
    "4.5 Static formulation benchmarks and baselines",
    "4.6 Drug-release benchmarks and baselines",
    "4.7 Ensembling and multi-context bagging",
    "4.8 Active learning, conformal f<sub>2</sub> bounds and overlap audits",
    "4.9 Statistical analysis",
    "5. Data and code availability",
    "6. References",
    "7. Supporting information",
]
# Prose scope for the pattern rules: every section except References. Repository paths are allowed
# only inside the cells of SI Table 5 (checked separately), never in prose, captions or notes.
FILE_SECTIONS = ("6.",)

# Phrases the guardrails require verbatim (guardrails 2-8 of the carbon audit, Section 5.3).
REQUIRED = {
    "title": TITLE,
    "AL: full lowest MAE-AUC counts": "on 5/9 (uncertainty) and 6/9 (random) endpoints",
    "AL: four pre-registered learners": "among the four pre-registered learners (full, generic, Gaussian process and ExtraTrees)",
    "AL: exploratory batch-only": "exploratory batch-only achieved lower MAE-AUC than full on 7/9 and 6/9 endpoints",
    "AL: 0 of 36 BH-significant": "0 BH-significant differences among the 36 comparisons",
    "Spearman: 278 paired folds": "278",
    "Spearman: constant K = 10 folds": "115 of the 393",
    "Spearman: LiposomeDB constant folds": "109 of the 180",
    "Spearman: TabICLv2 296 folds": "296 folds",
    "ResidualCatBoost MAE/rho": "0.7809",
    "ResidualCatBoost rho": "0.1059",
    "ResidualRidge MAE": "0.8151",
    "ResidualRidge rho": "0.2854",
    "ReleasePFN seed": "20261202",
    "BH family size 1,620": "1,620",
    "BH family size 2,295": "2,295",
    "Weibull fallback splits": "46, 51, 181 and 836",
    "K2 without fallbacks LODGO": "−0.0979",
    "K2 without fallbacks LOFO": "−0.1148",
    "K2 matched comparisons none nominal": "none reached nominal p < 0.05",
    "K5 Weibull": "0.1519",
    "K5 all-source LightGBM": "0.1188",
    "fixed-grid check": "0.2287",
    "leakage: static identifiers": "0 shared row identifiers across 5,895 fold boundaries",
    "leakage: descriptor overlap": "16,692 of 273,840 query-row evaluations (6.10%",
    "leakage: release target curves": "0 target curves in the source context",
    "leakage: LODGO groups": "0 held-out drug–polymer groups in LODGO source contexts",
    "leakage: support timepoints": "0 support timepoints at or after the first query time",
    "leakage: no laboratory hold-out": "Neither LODGO nor LOFO holds out an identified laboratory",
    "two networks, not one model": "not one general-purpose model",
}

# ----------------------------------------------------------------------------------------------
# Markdown helpers
# ----------------------------------------------------------------------------------------------
TAG = re.compile(r"<[^>]+>")


def plain(text: str) -> str:
    """Markdown/HTML inline markup removed, as the docx builder renders it."""
    return TAG.sub("", text).replace("**", "").replace("*", "")


def sections(md: str) -> list[tuple[str, str]]:
    """[(H2 heading text, body)] in order; the title block is keyed ''."""
    out, cur, buf = [], "", []
    for line in md.splitlines():
        if line.startswith("## "):
            out.append((cur, "\n".join(buf)))
            cur, buf = line[3:].strip(), []
        else:
            buf.append(line)
    out.append((cur, "\n".join(buf)))
    return out


def body_before_refs(md: str) -> str:
    return md.split("\n## 6. References")[0]


def is_nonprose(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") or s.startswith("![") or s.startswith('<div class="equation">')


def paragraphs(md: str, skip_sections: tuple[str, ...] = ("6.",)) -> list[str]:
    """Prose paragraphs (headings, captions and notes included; tables, images, equations excluded)."""
    out = []
    for head, body in sections(md):
        if head.startswith(skip_sections):
            continue
        if head:
            out.append(head)
        for block in re.split(r"\n\s*\n", body):
            lines = [ln for ln in block.splitlines() if ln.strip() and not is_nonprose(ln)]
            if lines:
                out.append(" ".join(ln.strip() for ln in lines))
    return out


SENT = re.compile(r"(?<=[.;?!])\s+(?=[A-Z(\[0-9−])")


def sentences(par: str) -> list[str]:
    return [s for s in SENT.split(par) if s.strip()]


def md_tables(md: str) -> dict[str, list[str]]:
    """{'Table n': [row lines]} for each table that follows a bold 'Table n.' caption."""
    out, lines, i = {}, md.splitlines(), 0
    while i < len(lines):
        m = re.match(r"\*\*(Table \d+)\.", lines[i])
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            rows = []
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(lines[j].rstrip())
                j += 1
            out[m.group(1)] = rows
            i = j
        else:
            i += 1
    return out


def table_cells(rows: list[str]) -> list[list[str]]:
    cells = []
    for r in rows:
        parts = [c.strip() for c in r.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in parts):
            continue
        cells.append(parts)
    return cells


def references(md: str) -> list[str]:
    part = md.split("\n## 6. References", 1)[1].split("\n## 7.", 1)[0]
    return [ln for ln in part.splitlines() if re.match(r"\d+\. ", ln)]


CITE = re.compile(r"\((\d{1,2}(?:[,–]\s?\d{1,2})*)\)")


def citation_order(md: str) -> list[int]:
    """Reference numbers in order of first citation in the text before References."""
    seen = []
    for line in body_before_refs(md).splitlines():
        s = line.strip()
        if s.startswith(("|", "#", '<div class="equation">')):
            continue
        for grp in CITE.findall(s):
            for part in grp.replace(" ", "").split(","):
                if "–" in part:
                    a, b = map(int, part.split("–"))
                    nums = range(a, b + 1)
                else:
                    nums = [int(part)]
                for n in nums:
                    if n not in seen:
                        seen.append(n)
    return seen


def words(text: str) -> int:
    """Whitespace-separated tokens that contain a letter or digit (so '−0.0636' and '(5/9' count)."""
    return sum(1 for t in plain(text).split() if re.search(r"\w", t))


# ----------------------------------------------------------------------------------------------
# B. Wording rules: each takes a prose paragraph and returns violation snippets
# ----------------------------------------------------------------------------------------------
AL_CONTEXT = re.compile(r"active learning|MAE-AUC|acquisition", re.I)


def r_all_endpoints(par):
    """'across all 9 endpoints' anywhere; 'all nine' or '9/9' inside an active-learning sentence."""
    hits = re.findall(r"[^.]*\bacross all (?:9|nine) (?:static )?endpoints\b[^.]*", par, re.I)
    hits += [s for s in sentences(par)
             if AL_CONTEXT.search(s) and re.search(r"\b9/9\b|\ball (?:9|nine)\b", s, re.I)]
    return hits


def r_zero_leakage(par):
    return re.findall(r"[^.]*(?:\b(?:zero|no) (?:data )?leakage\b|leakage[- ]free|free (?:of|from) leakage"
                      r"|without (?:any )?leakage)[^.]*", par, re.I)


def r_calibrated(par):
    return re.findall(r"[^.]*\b(?:well-)?calibrated\b[^.]*", par, re.I)


def r_foundation(par):
    return re.findall(r"[^.]*(?:foundation model|general-purpose foundation)[^.]*", par, re.I)


K0 = re.compile(r"\bK = 0\b|K<sub>early</sub> = 0\b|zero-shot|without (?:any )?(?:target )?(?:labels?|observations?)", re.I)
BETTER = re.compile(r"outperform\w*|\bbeat(?:s)?\b|\bsuperior\b|more accurate than|better than|"
                    r"lower (?:error|MAE) than|\bmost accurate\b|\bbest\b|\blowest\b|\bled\b|\bleading\b", re.I)
PFN = re.compile(r"FormulationPFN|ReleasePFN|\bPFN\b|\bfull(?![-\w])|batch-only|assay-shift-only|mixture-only|"
                 r"kinetics-only|\bgeneric(?![-\w])|8-bag")
NEG = re.compile(r"\b(?:not|no|neither|nor|never|none|less)\b", re.I)


def r_k0_superiority(par):
    bad = []
    for s in sentences(par):
        if not K0.search(s):
            continue
        for v in BETTER.finditer(s):
            subj = [m for m in PFN.finditer(s[: v.start()])]
            # a negator just before the model name ("no FormulationPFN arm", "Neither PFN") or
            # between it and the comparative verb ("full was not more accurate") clears the sentence
            if subj and not NEG.search(s[max(0, subj[-1].start() - 15): v.start()]):
                bad.append(s)
                break
    return bad


def r_tabicl_unpaired(par):
    bad = []
    for s in sentences(par):
        if "0.2234" in s:
            if not ("296" in s and re.search(r"\b18\b", s)):
                bad.append(s)
            elif re.search(r"0\.2296|0\.1790|ensemble", s):
                bad.append(s)
    return bad


def r_external_all_k(par):
    """External results at K_early = 1 need K_early = 0 and 2 beside them, and the paragraph that
    reports them must say no external curve is evaluable at K_early = 3 or 5."""
    if "0.2196" in par and not ("0.3436" in par and "0.3913" in par and "K<sub>early</sub> = 3 or 5" in par):
        return [par[:160]]
    if re.search(r"external|microsphere", par, re.I) and "K<sub>early</sub> = 1" in par:
        if not ("K<sub>early</sub> = 0" in par and "K<sub>early</sub> = 2" in par):
            return [par[:160]]
    return []


FILE_RE = re.compile(r"\b[\w.-]+\.(?:csv|json|npz|py|png|pdf|svg|md|pt|ckpt|ya?ml|txt|parquet|docx)\b", re.I)


def r_files_underscores(par):
    return [m.group(0) for m in FILE_RE.finditer(par)] + [w for w in re.findall(r"\S*_\S*", par)]


def r_dashes(par):
    return [s for s in sentences(par) if "—" in s or "↔" in s]


def r_nominal_90(par):
    bad = []
    for m in re.finditer(r"90% (?:prediction )?intervals?", par, re.I):
        before = par[max(0, m.start() - 40): m.start()]
        if not re.search(r"nominal\s+$", before, re.I):
            bad.append(par[max(0, m.start() - 60): m.end() + 20])
    return bad


RULES = [
    # name, rule, scope ('prose' excludes Sections 5-7, 'all' excludes References only),
    # planted violation, clean sentence
    ("AL: no 'across all 9 endpoints'", r_all_endpoints, "prose",
     "In active learning, full had the lowest MAE-AUC on 9/9 endpoints.",
     "The paired shift main effect lowered MAE on all nine endpoints."),
    ("no blanket 'zero leakage'", r_zero_leakage, "all",
     "The benchmark has zero leakage.", "Static folds had 0 shared row identifiers."),
    ("no 'calibrated' intervals", r_calibrated, "all",
     "FormulationPFN gives calibrated 90% intervals.", "Nominal 90% prediction intervals covered 88.1%."),
    ("no 'foundation model' claim", r_foundation, "all",
     "We present a single general-purpose foundation model.", "They are two task-specific networks."),
    ("no K=0 superiority", r_k0_superiority, "prose",
     "At K = 0, FormulationPFN outperformed DummyMedian.",
     "At K = 0, no FormulationPFN arm was more accurate than DummyMedian."),
    ("TabICLv2 0.2234 not compared unpaired", r_tabicl_unpaired, "prose",
     "TabICLv2 reached 0.2234 against 0.2296 for the ensemble.",
     "TabICLv2's ρ of 0.2234 was averaged over 296 folds, 18 of which are constant."),
    ("external K=1 reported with K=0 and K=2", r_external_all_k, "prose",
     "On the external corpus at K<sub>early</sub> = 1, full reached 0.2196.",
     "On the external corpus, full reached 0.3436 at K<sub>early</sub> = 0, 0.2196 at K<sub>early</sub> = 1 "
     "and 0.3913 at K<sub>early</sub> = 2; no curve is evaluable at K<sub>early</sub> = 3 or 5."),
    ("no filenames or underscores in prose", r_files_underscores, "prose",
     "Results are in table1_overall_by_k.csv.", "Results are in Supplementary Table S4."),
    ("no em dash or ↔ outside References", r_dashes, "all",
     "The shift bundle — not the structural one — helped.", "The shift bundle, not the structural one, helped."),
    ("'90% interval' always 'nominal'", r_nominal_90, "all",
     "Release 90% intervals undercovered.", "Release nominal 90% prediction intervals undercovered."),
]


def self_test() -> list[str]:
    fails = []
    for name, rule, _, bad, good in RULES:
        if not rule(bad):
            fails.append(f"rule '{name}' missed its planted violation")
        if rule(good):
            fails.append(f"rule '{name}' fired on its clean sentence: {rule(good)}")
    probe = "x " * 10
    missing = [k for k, v in REQUIRED.items() if v in probe]
    if missing:
        fails.append(f"required-phrase check matched an empty probe: {missing}")
    return fails


# ----------------------------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.rows: list[tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, detail: str = ""):
        self.rows.append((name, ok, detail))

    def print(self):
        for name, ok, detail in self.rows:
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
        n_fail = sum(not ok for _, ok, _ in self.rows)
        print(f"\n{len(self.rows) - n_fail}/{len(self.rows)} checks passed")
        return n_fail == 0


def check_numbers(md: str, rep: Report):
    import manuscript_values as mv

    tabs = md_tables(md)
    for name, build in mv.TABLES.items():
        got = "\n".join(tabs.get(name, []))
        ok = got == build().strip()
        detail = "" if ok else ("missing" if not got else "differs from the table rebuilt from CSVs")
        rep.add(f"A {name} equals CSV rebuild", ok, detail)
    missing, n = [], 0
    for ident, src, fn in mv.registry():
        n += 1
        try:
            v = str(fn())
        except Exception as e:  # a source that no longer supports the stated value
            missing.append(f"{ident} ({src}): {type(e).__name__}: {e}")
            continue
        if v not in md:
            missing.append(f"{ident} ({src}) -> {v!r}")
    rep.add(f"A {n} registry values recomputed from CSV/JSON/summary and found verbatim", not missing,
            "; ".join(missing[:8]))


def check_wording(md: str, rep: Report):
    st = self_test()
    rep.add(f"B self-test of {len(RULES)} pattern rules on planted violations", not st, "; ".join(st))
    prose_all = paragraphs(md, ("6.",))
    prose_main = paragraphs(md, FILE_SECTIONS)
    for name, rule, scope, _, _ in RULES:
        pars = prose_main if scope == "prose" else prose_all
        hits = [h for p in pars for h in rule(p)]
        rep.add(f"B {name}", not hits, " | ".join(h.strip()[:140] for h in hits[:4]))
    # Every table and figure is cited in prose outside its own caption (journal requirement).
    cited_text = " ".join(p for p in prose_all if not re.match(r"\*\*(Table|Figure) \d+\.", p))
    uncited = []
    for kind, n in [("Table", i) for i in range(1, 6)] + [("Figure", i) for i in range(1, 6)]:
        single = re.search(rf"\b{kind} {n}(?![\d–])", cited_text)
        ranged = any(int(a) <= n <= int(b) for a, b in re.findall(rf"\b{kind}s (\d+)–(\d+)", cited_text))
        if not single and not ranged:
            uncited.append(f"{kind} {n}")
    rep.add("B every Table 1-5 and Figure 1-5 cited in the text", not uncited, ", ".join(uncited))
    # Tables 1-4 cells: no filenames or underscores either.
    cell_hits = []
    for name, rows in md_tables(md).items():
        if name == "Table 5":  # the SI guide maps items to files by design
            continue
        for row in table_cells(rows):
            for c in row:
                cell_hits += r_files_underscores(c)
    rep.add("B no filenames or underscores in Tables 1-4", not cell_hits, ", ".join(cell_hits[:6]))
    miss = [k for k, v in REQUIRED.items() if v not in md]
    rep.add(f"B {len(REQUIRED)} required guardrail phrases present", not miss, "; ".join(miss))
    # Headings in the Markdown.
    heads = [ln.lstrip("#").strip() for ln in md.splitlines() if ln.startswith("## ") or ln.startswith("### ")]
    miss_h = [h for h in EXPECTED_HEADINGS if h not in heads]
    extra_h = [h for h in heads if h not in EXPECTED_HEADINGS]
    rep.add("B Markdown has all required headings and no others", not miss_h and not extra_h,
            f"missing {miss_h} extra {extra_h}" if (miss_h or extra_h) else "")
    # References and citation order (NLM numbering by first appearance).
    refs = references(md)
    order = citation_order(md)
    ok = len(refs) == N_REFS and sorted(order) == list(range(1, N_REFS + 1)) and order == sorted(order)
    rep.add(f"B {N_REFS} references, each cited, numbered by first citation", ok,
            "" if ok else f"{len(refs)} refs, cited {sorted(set(order))[:5]}..., order ok={order == sorted(order)}")


# '](' only as a link target ("](figures/x.png)"); equation (16) legitimately renders "clip[0, 1]( ...".
MD_RESIDUE = re.compile(r"\*\*|__|`|\$|</?su[bp]>|<div|!\[|\]\([^\s)]+\)|^#|^\s*\||\|:?-{3,}|\{\{TABLE", re.M)


def check_docx(md: str, path: Path, rep: Report):
    try:
        import docx
        from docx.shared import Twips
        d = docx.Document(str(path))
    except Exception as e:
        rep.add("C docx opens in python-docx", False, f"{type(e).__name__}: {e}")
        return
    rep.add("C docx opens in python-docx", True, path.name)
    paras = d.paragraphs
    texts = [p.text for p in paras]

    # Headings: present with a heading style.
    styled = {p.text.strip(): p.style.name for p in paras}
    miss = [h for h in [plain(x) for x in EXPECTED_HEADINGS]
            if h not in styled or not styled[h].startswith("Heading")]
    rep.add(f"C all {len(EXPECTED_HEADINGS)} headings present with heading styles", not miss, "; ".join(miss))
    rep.add("C title paragraph", any(t.strip() == TITLE for t in texts))

    # Tables: count and cell text.
    tabs = md_tables(md)
    rep.add("C 5 tables (Tables 1-4 and SI Table 5)", len(d.tables) == 5 and len(tabs) == 5,
            f"docx {len(d.tables)}, markdown {len(tabs)}")
    diffs = []
    for k, (name, rows) in enumerate(tabs.items()):
        if k >= len(d.tables):
            break
        want = [[plain(c) for c in r] for r in table_cells(rows)]
        got = [[c.text for c in r.cells] for r in d.tables[k].rows]
        if len(want) != len(got):
            diffs.append(f"{name}: {len(got)} rows vs {len(want)}")
            continue
        for i, (w, g) in enumerate(zip(want, got)):
            if all(not c for c in w[1:]) and w[0]:  # merged group or label row
                if g[0] != w[0]:
                    diffs.append(f"{name} row {i}: {g[0]!r} vs {w[0]!r}")
            elif g != w:
                diffs.append(f"{name} row {i}")
    rep.add("C docx table cells equal the Markdown tables", not diffs, "; ".join(diffs[:5]))

    # Figures.
    shapes = d.inline_shapes
    rep.add("C exactly 5 inline images", len(shapes) == 5, f"{len(shapes)} found")
    too_wide = [i for i, s in enumerate(shapes, 1) if s.width > Twips(9026) + 635]
    rep.add("C images fit the portrait text width", not too_wide, f"figures {too_wide}")

    # Captions.
    caps = {f"Table {i}.": 0 for i in range(1, 6)} | {f"Figure {i}.": 0 for i in range(1, 6)}
    for t in texts:
        for c in caps:
            if t.startswith(c):
                caps[c] += 1
    bad = [f"{c} x{n}" for c, n in caps.items() if n != 1]
    rep.add("C one caption each for Tables 1-5 and Figures 1-5", not bad, ", ".join(bad))

    # Markdown residue in paragraphs and table cells.
    cell_text = [c.text for t in d.tables for r in t.rows for c in r.cells]
    residue = [t[:80] for t in texts + cell_text if MD_RESIDUE.search(t)]
    rep.add("C no Markdown markers in text", not residue, " | ".join(residue[:4]))
    dash = [t[:80] for t in texts + cell_text if ("—" in t or "↔" in t)]
    rep.add("C no em dash or ↔ in docx text", not dash, " | ".join(dash[:3]))

    # Typography from the XML: fonts, size, colour, over the body, docDefaults and every style the
    # body uses (with its basedOn chain and the default styles). Unused template styles never render.
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    by_id = {s.get(W + "styleId"): s for s in d.styles.element.findall(W + "style")}
    todo = {el.get(W + "val") for t in ("pStyle", "rStyle", "tblStyle") for el in d.element.iter(W + t)}
    todo |= {sid for sid, s in by_id.items() if s.get(W + "default") == "1"}
    used = set()
    while todo:
        sid = todo.pop()
        if sid in used or sid not in by_id:
            continue
        used.add(sid)
        base = by_id[sid].find(W + "basedOn")
        if base is not None:
            todo.add(base.get(W + "val"))
    roots = [d.element, d.styles.element.find(W + "docDefaults")] + [by_id[s] for s in sorted(used)]
    roots = [r for r in roots if r is not None]
    fonts, sizes, colours, themes = set(), set(), set(), 0
    for root in roots:
        for el in root.iter(W + "rFonts"):
            for att in ("ascii", "hAnsi", "cs", "eastAsia"):
                v = el.get(W + att)
                if v:
                    fonts.add(v)
            themes += sum(1 for a in el.attrib if a.endswith("Theme"))
        for tag in ("sz", "szCs"):
            for el in root.iter(W + tag):
                sizes.add(el.get(W + "val"))
        for el in root.iter(W + "color"):
            colours.add(el.get(W + "val"))
    rep.add(f"C fonts are Times New Roman only (body, docDefaults, {len(used)} used styles)",
            fonts <= {"Times New Roman"} and themes == 0, f"fonts {sorted(fonts)}, theme attributes {themes}")
    rep.add("C all text 12 pt", sizes <= {"24"}, f"half-point sizes {sorted(sizes)}")
    rep.add("C all text black", colours <= {"000000", "auto"}, f"colours {sorted(colours)}")

    # Page setup: A4 (portrait or landscape), 1 in margins, no page numbers.
    bad_pages = []
    for i, s in enumerate(d.sections):
        dims = {round(s.page_width / 635), round(s.page_height / 635)}
        margins = {round(m / 635) for m in (s.left_margin, s.right_margin, s.top_margin, s.bottom_margin)}
        if dims != {11906, 16838} or margins != {1440}:
            bad_pages.append(f"section {i}: {dims} margins {margins}")
    rep.add(f"C {len(d.sections)} sections are A4 with 1 in margins", not bad_pages, "; ".join(bad_pages))
    page_fields = 0
    for s in d.sections:
        for part in (s.footer, s.header):
            xml = part._element.xml if part is not None else ""
            page_fields += len(re.findall(r"\bPAGE\b", xml))
    rep.add("C no page numbers in headers or footers", page_fields == 0, f"{page_fields} PAGE fields")

    # References (Microsoft Word renames custom "Bibliography" to "Bibliography1" on save).
    bib = [p for p in paras if p.style.name in ("Bibliography", "Bibliography1")]
    rep.add(f"C {N_REFS} references in Bibliography style", len(bib) == N_REFS, f"{len(bib)} found")


def word_counts(md: str) -> dict[str, int]:
    secs = dict(sections(md))
    abstract = "\n".join(ln for ln in secs["Abstract"].splitlines()
                         if ln.strip() and not ln.startswith("**Keywords"))
    main = [p for h, b in sections(md) if h[:2] in ("1.", "2.", "3.")
            for p in paragraphs(f"## {h}\n{b}", ()) if not re.match(r"\*\*(Table|Figure) \d+\.|\*Note\.\*", p)
            and p != h]
    methods = [p for h, b in sections(md) if h.startswith("4.") for p in paragraphs(f"## {h}\n{b}", ()) if p != h]
    return {
        "abstract": words(abstract),
        "main text, Sections 1-3 (prose only; no tables, captions or notes)": sum(map(words, main)),
        "Methods, Section 4 (prose only)": sum(map(words, methods)),
        "whole document (all text, tables and references)": words(md),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--md", type=Path, default=MD_DEFAULT)
    ap.add_argument("--docx", type=Path, default=DOCX_DEFAULT)
    a = ap.parse_args()
    md = a.md.read_text(encoding="utf-8")
    rep = Report()
    check_numbers(md, rep)
    check_wording(md, rep)
    check_docx(md, a.docx, rep)
    print("Word counts")
    for k, v in word_counts(md).items():
        print(f"  {k}: {v:,}")
    print()
    sys.exit(0 if rep.print() else 1)


if __name__ == "__main__":
    main()
