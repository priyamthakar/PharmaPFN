#!/usr/bin/env python
"""Build the four main manuscript tables (Markdown) and the numeric registry from audited data.

Every number in Tables 1-4 of ``unified_paper/MANUSCRIPT.md`` is generated here from the audited
CSVs in ``unified_paper/tables`` (plus the per-fold results used by ``build_main_figures.py`` for
matched-fold Spearman, deduplicated MAE and latency). ``verify_manuscript.py`` regenerates the
tables and compares them byte-for-byte with the manuscript, then checks every registry value.

Usage:
    python unified_paper/scripts/manuscript_values.py            # print Tables 1-4
    python unified_paper/scripts/manuscript_values.py --registry # print the registry
"""
from __future__ import annotations

import argparse
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TAB_F = ROOT / "unified_paper" / "tables" / "formulation_pfn"
TAB_R = ROOT / "unified_paper" / "tables" / "release_pfn"
RES_R = ROOT / "release_pfn" / "results"
SUMMARY = ROOT / "UNIFIED_RESULTS_SUMMARY.md"
SYNTH = ROOT / "unified_paper" / "table_unified_cross_modality_synthesis.csv"

LODGO, LOFO, EXT = "lai_bannigan_lodgo", "lai_bannigan_lofo", "microsphere_lit_ext"
RT = {
    "generic": "release_pfn_4m_generic_s20261202_final",
    "kinetics_only": "release_pfn_4m_kinetics_only_s20261202_final",
    "assay_shift_only": "release_pfn_4m_assay_shift_only_s20261202_final",
    "full": "release_pfn_4m_full_s20261202_final",
    "bag8": "release_pfn_4m_full_s20261202_bag8",
}
MINUS = "−"


# ----------------------------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------------------------
def num(x: float, nd: int = 4, sign: bool = False) -> str:
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", MINUS)


def ci(x, lo, hi, nd=4, sign=False) -> str:
    return f"{num(x, nd, sign)} [{num(lo, nd, sign)}, {num(hi, nd, sign)}]"


def thousands(n) -> str:
    return f"{int(round(n)):,}"


def pval(p: float) -> str:
    """Nominal p / BH q in manuscript style: 2.8 × 10<sup>−7</sup> or 0.0020."""
    if p >= 1e-3:
        return f"{p:.4f}" if p < 0.1 else f"{p:.2f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10<sup>{MINUS}{abs(int(e))}</sup>"


def md_table(header: list[str], rows: list[list[str]], left: tuple = (0,)) -> str:
    al = [":---" if i in left else "---:" for i in range(len(header))]
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(al) + "|"]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return "\n".join(out)


def group_row(label: str, ncol: int) -> list[str]:
    return [f"*{label}*"] + [""] * (ncol - 1)


# ----------------------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def t1f():
    t = csv(TAB_F / "table1_overall_by_k.csv")
    return t[t.eval_regime == "study_disjoint"]


def t1f_val(run, k, col="rel_mae_vs_dummy"):
    d = t1f()
    r = d[(d.run_name == run) & (d.k == k)]
    assert len(r) == 1, (run, k)
    return r.iloc[0][col]


def s7_val(analysis, series, metric="rel_mae_vs_dummy", k=10, col="estimate"):
    d = csv(TAB_F / "table_s7_secondary_analyses.csv")
    r = d[(d.analysis == analysis) & (d.scope == "overall") & (d.series == series) & (d.metric == metric) & (d.k == k)]
    assert len(r) == 1, (analysis, series, metric, k, len(r))
    return r.iloc[0][col]


def rsum(regime, tag, k, metric="mae", variant="pava_mono", bag=False):
    d = csv(RES_R / "bagged_stats" / "summary_by_regime.csv") if bag else csv(TAB_R / "final_stats_summary_by_regime.csv")
    r = d[(d.regime == regime) & (d.model_tag == tag) & (d.k_early == k) & (d.metric == metric) & (d.curve_variant == variant)]
    if len(r) == 0:
        return np.nan
    assert len(r) == 1, (regime, tag, k, metric)
    return r.iloc[0]["mean"], r.iloc[0]["ci95_low"], r.iloc[0]["ci95_high"]


def rfact(k, metric, contrast, regime=LODGO):
    d = csv(TAB_R / "final_stats_factorial_ablation_2x2.csv")
    r = d[(d.regime == regime) & (d.k_early == k) & (d.metric == metric) & (d.contrast == contrast) & (d.curve_variant == "pava_mono")]
    assert len(r) == 1, (k, metric, contrast)
    return r.iloc[0]


def rpaired(regime, k, model, baseline, metric="mae"):
    d = csv(TAB_R / "final_stats_paired_stats_vs_baselines.csv")
    r = d[(d.regime == regime) & (d.k_early == k) & (d.model_tag == model) & (d.baseline_tag == baseline)
          & (d.metric == metric) & (d.curve_variant == "pava_mono")]
    assert len(r) == 1, (regime, k, model, baseline, metric, len(r))
    return r.iloc[0]


def rpoint(tag, k=5, regime=LODGO):
    d = csv(TAB_R / "table_pointwise_pava_and_horizon_sensitivity.csv")
    r = d[(d.model_tag == tag) & (d.regime == regime) & (d.k_early == k)]
    assert len(r) == 1
    return r.iloc[0]


@lru_cache(maxsize=1)
def static_k10():
    """Matched 278-fold Spearman, deduplicated MAE and latency, via the figure script's code."""
    sys.path.insert(0, str(HERE))
    import build_main_figures as b  # noqa: E402  (same aggregation as Figures 3 and 5)
    return b.static_k10_stats()


@lru_cache(maxsize=1)
def fixed_grid_mae():
    """Raw LODGO MAE on the fixed K_early = 5 query points (2,693 points, 176 curves)."""
    out = {}
    for arm in ("assay_shift_only", "full"):
        d = pd.read_csv(RES_R / "release_pfn" / f"{RT[arm]}_pointwise.csv.gz")
        d = d[d.regime == LODGO]
        keys = ["target_curve_id", "target_row_id", "target_group_id"]
        k5 = d[d.k_early == 5][keys].drop_duplicates()
        m = d.merge(k5, on=keys)
        m["ae"] = (m.pred_raw - m.y_true).abs()
        g = (m.groupby(["k_early", "target_group_id", "target_curve_id"]).ae.mean()
             .groupby(level=[0, 1]).mean().groupby(level=0).mean())
        out[arm] = g.to_dict()
        out[arm + "_n"] = (len(k5), k5.target_curve_id.nunique())
    return out


# ----------------------------------------------------------------------------------------
# Table 1: corpora, endpoints and split boundaries
# ----------------------------------------------------------------------------------------
ENDPOINT = {"Particle size": "Particle size", "Polydispersity index": "Polydispersity index",
            "Zeta potential": "Zeta potential", "Encapsulation efficiency": "Encapsulation efficiency",
            "Log viscosity": "Viscosity (log<sub>10</sub> cP)", "Normalized luminescence": "Normalized luminescence"}
GROUP = {"source_doi": "source DOI", "source_family_id": "source family",
         "paper_doi, fallback to study": "paper DOI", "Publication_PMID": "publication PMID"}


def table1() -> str:
    s1 = csv(TAB_F / "table_s1_cohort_and_benchmarks.csv")
    rows = []
    for _, r in s1.iterrows():
        ep = ENDPOINT[r.endpoint]
        if r.endpoint != "Log viscosity" and r.unit not in ("unitless",):
            ep = f"{ep} ({r.unit})"
        rows.append(["Static", r.corpus, ep, thousands(r.total_rows), str(int(r.n_features)),
                     f"{100 * r.missing_fraction:.1f}",
                     f"{int(r.total_studies)} ({int(r.eligible_kshot_studies)}), {GROUP[r.group_definition]}",
                     f"{thousands(r.kshot_folds)} folds"])
    prov = csv(TAB_R / "table1_dataset_provenance.csv").set_index("dataset")
    audit = csv(TAB_R / "table1b_split_context_audit.csv")
    nb = audit[audit.regime.isin([LODGO, LOFO])].groupby("regime").n_splits.sum()
    ne = int(audit[audit.regime == EXT].n_splits.sum())
    b, e = prov.loc["lai_bannigan"], prov.loc["microsphere_lit_ext"]
    rows.append(["Longitudinal", "Bannigan et al. (PLGA/PLA)", "Fractional release",
                 f"{thousands(b.rows)} ({int(b.curves)} curves)", str(int(b.n_features)), f"{100 * b.feature_missing_rate:.1f}",
                 f"{int(b.groups)} drug–polymer groups",
                 f"{int(nb[LODGO])} LODGO + {int(nb[LOFO])} LOFO splits"])
    rows.append(["Longitudinal", "External microspheres", "Fractional release",
                 f"{thousands(e.rows)} ({int(e.curves)} curves)", str(int(e.n_features)), f"{100 * e.feature_missing_rate:.1f}",
                 f"{int(e.groups)} DOIs", f"{ne} external splits"])
    total = int(s1.kshot_folds.sum()) + int(nb.sum()) + ne
    rows.append(["**Total**", "", "", "", "", "", "", f"**{thousands(total)} split instances**"])
    header = ["Modality", "Corpus", "Endpoint", "Rows", "Descriptors", "Missing (%)",
              "Groups (eligible), grouping key", "Evaluation splits"]
    return md_table(header, rows, left=(0, 1, 2, 6, 7))


# ----------------------------------------------------------------------------------------
# Table 2: cross-modality 2 x 2 factorial
# ----------------------------------------------------------------------------------------
def table2() -> str:
    arms = [("generic", "generic", "generic", "off", "off"),
            ("mixture-only / kinetics-only", "mixture_only", "kinetics_only", "on", "off"),
            ("batch-only / assay-shift-only", "batch_only", "assay_shift_only", "off", "on"),
            ("full / full", "full", "full", "on", "on")]
    rows = []
    for label, fr, rr, a, bb in arms:
        fs = ci(t1f_val(fr, 10), t1f_val(fr, 10, "rel_mae_vs_dummy_ci95_lo"), t1f_val(fr, 10, "rel_mae_vs_dummy_ci95_hi"))
        m = rsum(LODGO, RT[rr], 5)
        f2 = rsum(LODGO, RT[rr], 5, "f2_all")[0]
        p = rpoint(RT[rr])
        rows.append([label, a, bb, fs, ci(*m), f"{f2:.2f}", f"{100 * p.raw_gt_1_frac:.2f}",
                     f"{100 * p.raw_mono_viol_pair_frac:.2f}"])
    t2 = csv(TAB_F / "table2_rq2_factorial_ablation.csv")
    c = t2[(t2.analysis == "contrast") & (t2.k == 10) & (t2.metric == "mae")]
    rows.append(group_row("Paired main effects", 8))
    for label, term_f, term_r in [("Shift bundle (B) main effect", "batch_shift_main_effect", "assay_shift_main"),
                                  ("Structural bundle (A) main effect", "mixture_main_effect", "kinetics_main")]:
        cc = c[c.term == term_f]
        neg, sig = int((cc.diff_mean < 0).sum()), int(((cc.diff_mean < 0) & (cc.p_adj_bh < 0.05)).sum())
        mae = rfact(5, "mae", term_r)
        f2 = rfact(5, "f2_all", term_r)
        rows.append([label, "", "", f"{neg}/9 endpoints lower MAE; {sig}/9 BH q < 0.05",
                     f"{ci(mae.estimate, mae.ci95_low, mae.ci95_high, sign=True)}; p = {pval(mae.wilcoxon_pvalue)}",
                     f"{ci(f2.estimate, f2.ci95_low, f2.ci95_high, nd=2, sign=True)}", "n/a", "n/a"])
    header = ["Arm (FormulationPFN / ReleasePFN)", "Structural bundle (A)", "Shift bundle (B)",
              "FormulationPFN relative MAE, K = 10 [95% CI]",
              "ReleasePFN MAE, K<sub>early</sub> = 5 [95% CI]", "ReleasePFN f<sub>2</sub>, K<sub>early</sub> = 5",
              "Raw predictions > 1.0 (%)", "Raw monotonicity violations (%)"]
    return md_table(header, rows, left=(0, 1, 2))


# ----------------------------------------------------------------------------------------
# Table 3: static K = 10 comparison
# ----------------------------------------------------------------------------------------
STATIC_ROWS = [  # (label, key in static_k10 stats, K=0 source)
    ("FormulationPFN batch-only (GPU)", "batch_only", ("t1", "batch_only")),
    ("FormulationPFN full, seed 42 (GPU)", "full", ("t1", "full")),
    ("FormulationPFN full, seed 43 (GPU)", "seed43", ("s7", "matched_30k_seed43")),
    ("FormulationPFN full, seed 44 (GPU)", "seed44", ("s7", "matched_30k_seed44")),
    ("FormulationPFN full, 3-seed mixture-CDF ensemble", "ensemble3", ("s7", "matched_30k_ensemble")),
    ("ResidualCatBoost (CPU)", "ResidualCatBoost", ("t1", "ResidualCatBoost")),
    ("ResidualRidge (CPU)", "ResidualRidge", ("t1", "ResidualRidge")),
    ("TabICLv2 (GPU)", "TabICLv2", ("t1", "TabICLv2")),
    ("CatBoost (CPU)", "CatBoost", ("t1", "CatBoost")),
    ("XGBoost (CPU)", "XGBoost", ("t1", "XGBoost")),
    ("LightGBM (CPU)", "LightGBM", ("t1", "LightGBM")),
    ("Gaussian process (CPU)", "GP", ("t1", "GP")),
    ("Ridge (CPU)", "Ridge", ("t1", "Ridge")),
    ("DummyMedian", "DummyMedian", ("t1", "DummyMedian")),
]


def table3() -> str:
    s = static_k10()
    rows = []
    for label, key, (src, name) in STATIC_ROWS:
        k0 = t1f_val(name, 0) if src == "t1" else s7_val("seed_stability_and_ensemble", name, k=0)
        rel = s["rel"][key]
        rho = s["rho"].get(key)
        nfin = s["n_finite"].get(key)
        rho_s = "n/a" if rho is None or not np.isfinite(rho[0]) else num(rho[0])
        if rho is not None and nfin is not None and np.isfinite(rho[0]) and int(nfin) < 278:
            rho_s += f" ({int(nfin)})"
        ded = num(s["dedup"][key][0])
        if key in s["lat"].index and key != "ensemble3":
            lat = s["lat"].loc[key]
            lat_s = f"{lat.predict_seconds:.4f} / {lat.total_seconds:.4f}"
            if key == "ResidualCatBoost":
                lat_s += "†"
        else:
            lat_s = "n/a"
        rows.append([label, num(k0), ci(*rel), rho_s, ded, lat_s])
    header = ["Model", "Relative MAE, K = 0", "Relative MAE, K = 10 [95% CI]",
              "Spearman ρ, K = 10 (278 matched folds)", "Deduplicated relative MAE, K = 10",
              "Median predict / fit + predict per fold (s)"]
    return md_table(header, rows)


# ----------------------------------------------------------------------------------------
# Table 4: release forecasting
# ----------------------------------------------------------------------------------------
def _rrow(label, ctx, regime, tag, ks, bag=False, f2=True):
    cells = []
    for k in (0, 1, 2, 3, 5):
        v = rsum(regime, tag, k, bag=bag) if k in ks else np.nan
        cells.append("n/a" if not isinstance(v, tuple) else num(v[0]))
    f2v = rsum(regime, tag, 5, "f2_all", bag=bag) if f2 else np.nan
    cells.append("n/a" if not isinstance(f2v, tuple) else f"{f2v[0]:.2f}")
    return [label, ctx] + cells


def table4() -> str:
    K5, K2 = (0, 1, 2, 3, 5), (0, 1, 2)
    rows = [group_row("Bannigan corpus, LODGO (34 held-out drug–polymer groups)", 8)]
    rows += [
        _rrow("ReleasePFN assay-shift-only", "single packed context", LODGO, RT["assay_shift_only"], K5),
        _rrow("ReleasePFN full", "single packed context", LODGO, RT["full"], K5),
        _rrow("ReleasePFN full, 8-bag", "8 bounded source bags", LODGO, RT["bag8"], K5, bag=True),
        _rrow("Weibull fit (source-initialized)", "matched", LODGO, "mechanistic_fit", K5),
        _rrow("XGBoost", "matched", LODGO, "xgboost", K5),
        _rrow("LightGBM", "matched", LODGO, "lightgbm", K5),
        _rrow("Ridge", "matched", LODGO, "ridge", K5),
        _rrow("MeanCurve", "matched", LODGO, "mean_curve", K5),
        _rrow("LightGBM", "all source rows", LODGO, "lightgbm_all_source", K5),
        _rrow("XGBoost", "all source rows", LODGO, "xgboost_all_source", K5),
    ]
    rows.append(group_row("Bannigan corpus, LOFO (181 held-out formulations)", 8))
    rows += [
        _rrow("ReleasePFN assay-shift-only", "single packed context", LOFO, RT["assay_shift_only"], K5),
        _rrow("ReleasePFN full, 8-bag", "8 bounded source bags", LOFO, RT["bag8"], K5, bag=True),
        _rrow("Weibull fit (source-initialized)", "matched", LOFO, "mechanistic_fit", K5),
        _rrow("XGBoost", "matched", LOFO, "xgboost", K5),
        _rrow("LightGBM", "all source rows", LOFO, "lightgbm_all_source", K5),
    ]
    rows.append(group_row("External microsphere corpus (4 curves in 3 DOIs; 2 curves in 1 DOI at K<sub>early</sub> = 2)", 8))
    rows += [
        _rrow("ReleasePFN full", "single packed context", EXT, RT["full"], K2, f2=False),
        _rrow("ReleasePFN full, 8-bag", "8 bounded source bags", EXT, RT["bag8"], K2, bag=True, f2=False),
        _rrow("ReleasePFN assay-shift-only", "single packed context", EXT, RT["assay_shift_only"], K2, f2=False),
        _rrow("ReleasePFN kinetics-only", "single packed context", EXT, RT["kinetics_only"], K2, f2=False),
        _rrow("MeanCurve", "matched", EXT, "mean_curve", K2, f2=False),
        _rrow("Weibull fit (source-initialized)", "matched", EXT, "mechanistic_fit", K2, f2=False),
        _rrow("XGBoost", "matched", EXT, "xgboost", K2, f2=False),
        _rrow("XGBoost", "all source rows", EXT, "xgboost_all_source", K2, f2=False),
    ]
    header = ["Model", "Source context", "K<sub>early</sub> = 0", "K<sub>early</sub> = 1", "K<sub>early</sub> = 2",
              "K<sub>early</sub> = 3", "K<sub>early</sub> = 5", "f<sub>2</sub>, K<sub>early</sub> = 5"]
    return md_table(header, rows, left=(0, 1))


TABLES = {"Table 1": table1, "Table 2": table2, "Table 3": table3, "Table 4": table4}


# ----------------------------------------------------------------------------------------
# Registry of prose values: (id, manuscript string, source, recompute -> string)
# ----------------------------------------------------------------------------------------
def _summary_has(s: str) -> str:
    txt = SUMMARY.read_text(encoding="utf-8")
    if s.replace(MINUS, "-") not in txt.replace(MINUS, "-").replace("−", "-"):
        raise AssertionError(f"{s!r} not in UNIFIED_RESULTS_SUMMARY.md")
    return s


def registry():
    """Return (id, source, callable returning the exact string expected in the manuscript)."""
    S = static_k10
    al = lambda: csv(TAB_F / "table4_rq4_calibration_and_al.csv")  # noqa: E731
    R = []
    add = lambda i, src, fn: R.append((i, src, fn))  # noqa: E731
    # --- benchmark scale
    add("static folds", "table_s1", lambda: thousands(csv(TAB_F / "table_s1_cohort_and_benchmarks.csv").kshot_folds.sum()))
    add("K10 folds", "table1_overall_by_k", lambda: str(int(t1f_val("full", 10, "n_folds"))))
    add("K10 publications", "table1_overall_by_k", lambda: str(int(t1f_val("full", 10, "n_studies"))))
    add("release splits", "table1b", lambda: thousands(csv(TAB_R / "table1b_split_context_audit.csv").query("regime != @EXT").n_splits.sum()))
    add("total splits", "table_s1+table1b", lambda: thousands(csv(TAB_F / "table_s1_cohort_and_benchmarks.csv").kshot_folds.sum() + csv(TAB_R / "table1b_split_context_audit.csv").n_splits.sum()))
    add("LODGO K5 curves", "table1b", lambda: str(int(csv(TAB_R / "table1b_split_context_audit.csv").query("regime == @LODGO and k_early == 5").n_splits.iloc[0])))
    add("LOFO eligible siblings", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("869 / 899") and "869/899")
    add("LOFO packed siblings", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("367 / 899") and "367/899")
    add("collisions", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("16,692 / 273,840") and "16,692 of 273,840")
    add("collision pct", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("6.10%") and "6.10%")
    add("raw hash matches", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("7,552") and "7,552")
    add("fold boundaries", "table_s5", lambda: thousands(csv(TAB_F / "table_s5_rq5_collisions_summary.csv").query("analysis == 'hash_boundary'").n_fold_boundaries.sum()))
    add("row-id intersections", "table_s5", lambda: str(int(csv(TAB_F / "table_s5_rq5_collisions_summary.csv").query("analysis == 'hash_boundary'").row_id_intersection_count.sum())))
    # --- static headline values
    for run, k in [("full", 0), ("full", 10), ("batch_only", 10), ("batch_only", 0), ("TabICLv2", 10), ("ResidualCatBoost", 10),
                   ("ResidualRidge", 10), ("generic", 10), ("mixture_only", 10), ("CatBoost", 10), ("CatBoost", 0)]:
        add(f"rel {run} K{k}", "table1_overall_by_k", lambda run=run, k=k: num(t1f_val(run, k)))
    add("ResidualCatBoost rho K0", "table1_overall_by_k", lambda: num(t1f_val("ResidualCatBoost", 0, "spearman_rho")))
    add("TabICLv2 unpaired rho", "table1_overall_by_k", lambda: num(t1f_val("TabICLv2", 10, "spearman_rho")))
    add("TabICLv2 unpaired folds", "table1_overall_by_k", lambda: str(int(393 - t1f_val("TabICLv2", 10, "n_undefined_spearman"))))
    for key in ["ResidualRidge", "TabICLv2", "batch_only", "ensemble3", "full", "ResidualCatBoost", "seed43", "seed44", "CatBoost", "XGBoost"]:
        add(f"rho278 {key}", "per-fold results (build_main_figures)", lambda key=key: num(S()["rho"][key][0]))
    add("constant folds", "per-fold results", lambda: str(S()["n_const"]))
    add("ensemble rel", "table_s7", lambda: num(s7_val("seed_stability_and_ensemble", "matched_30k_ensemble")))
    add("seed43 rel", "table_s7", lambda: num(s7_val("seed_stability_and_ensemble", "matched_30k_seed43")))
    add("seed44 rel", "table_s7", lambda: num(s7_val("seed_stability_and_ensemble", "matched_30k_seed44")))
    add("ensemble rho CI", "table_s7", lambda: f"[{num(s7_val('seed_stability_and_ensemble', 'matched_30k_ensemble', 'spearman_rho', col='ci95_lo'))}, {num(s7_val('seed_stability_and_ensemble', 'matched_30k_ensemble', 'spearman_rho', col='ci95_hi'))}]")
    add("ensemble K3 NLL", "table_s7", lambda: num(s7_val("seed_stability_and_ensemble", "matched_30k_ensemble_minus_seed42", "nll", k=3, col="diff_mean")))
    add("ensemble K3 NLL q", "table_s7", lambda: f"q = {s7_val('seed_stability_and_ensemble', 'matched_30k_ensemble_minus_seed42', 'nll', k=3, col='p_adj_bh'):.3f}")
    for ser, nm in [("matched_30k_seed42", "92.2%"), ("matched_30k_seed43", "93.0%"), ("matched_30k_seed44", "92.1%")]:
        add(f"cov {ser}", "table_s7", lambda ser=ser: f"{100 * s7_val('seed_stability_and_ensemble', ser, 'coverage_90'):.1f}%")
    for ser in ["full_target_flag", "full_study_code", "batch_only_target_flag", "batch_only_study_code"]:
        add(f"mask {ser}", "table_s7", lambda ser=ser: num(s7_val("metadata_masking", ser, col="diff_mean"), sign=True))
    add("mask full target CI", "table_s7", lambda: f"[{num(s7_val('metadata_masking', 'full_target_flag', col='diff_ci_low'), sign=True)}, {num(s7_val('metadata_masking', 'full_target_flag', col='diff_ci_high'), sign=True)}]")
    for ser in ["full", "generic", "TabICLv2", "ResidualCatBoost"]:
        add(f"cap1500 {ser}", "table_s7", lambda ser=ser: num(s7_val("long_context_cap1500", ser, col="diff_mean"), sign=True))
    add("latency full predict", "per-fold results", lambda: f"{S()['lat'].loc['full', 'predict_seconds']:.4f} s")
    add("latency TabICLv2 predict", "per-fold results", lambda: f"{S()['lat'].loc['TabICLv2', 'predict_seconds']:.4f} s")
    add("latency ratio predict", "per-fold results", lambda: f"{S()['lat'].loc['TabICLv2', 'predict_seconds'] / S()['lat'].loc['full', 'predict_seconds']:.2f}×")
    add("latency ratio total", "per-fold results", lambda: f"{S()['lat'].loc['TabICLv2', 'total_seconds'] / S()['lat'].loc['full', 'total_seconds']:.2f}×")
    add("dedup full", "per-fold results", lambda: num(S()["dedup"]["full"][0]))
    add("dedup batch", "per-fold results", lambda: num(S()["dedup"]["batch_only"][0]))
    add("dedup rcat", "per-fold results", lambda: num(S()["dedup"]["ResidualCatBoost"][0]))
    add("dedup tabicl", "per-fold results", lambda: num(S()["dedup"]["TabICLv2"][0]))
    # --- static coverage & active learning
    def cov_range():
        t = al(); c = t[(t.analysis == "calibration") & (t.run_name == "full") & (t.k == 10) & (t.eval_regime == "study_disjoint")]
        return f"{100 * c.coverage_90.min():.1f}%–{100 * c.coverage_90.max():.1f}%"
    add("static coverage range", "table4", cov_range)

    def al_wins(policy):
        t = al(); a = t[t.analysis == "fixed_test_mae_auc"].copy()
        # two 'pfn' learner blocks: rows 738-746 are full, rows 747-755 are generic (run_name column)
        a["who"] = np.where(a.learner == "pfn", a.run_name, a.learner)
        col = f"{policy}_auc"
        best = a.loc[a.groupby("task_name")[col].idxmin()]
        return f"{int((best.who == 'full').sum())}/9"
    add("AL full uncertainty", "table4", lambda: al_wins("uncertainty"))
    add("AL full random", "table4", lambda: al_wins("random"))
    add("AL BH family", "table4", lambda: str(int(al().query("analysis == 'fixed_test_mae_auc'").p_adj_bh.notna().sum())))
    add("AL min q", "table4", lambda: f"{al().query('analysis == \"fixed_test_mae_auc\"').p_adj_bh.min():.2f}")
    add("BH family table2", "table2", lambda: thousands(csv(TAB_F / "table2_rq2_factorial_ablation.csv").p_adj_bh.notna().sum()))
    add("BH family table3", "table3", lambda: thousands(csv(TAB_F / "table3_paired_wilcoxon_vs_baselines.csv").query("test_family == 'baseline_study_disjoint'").p_adj_bh.notna().sum()))
    # --- release headline values
    for arm in ["generic", "kinetics_only", "assay_shift_only", "full"]:
        add(f"LODGO K5 {arm}", "final_stats_summary_by_regime", lambda arm=arm: num(rsum(LODGO, RT[arm], 5)[0]))
    add("LODGO K0 assay", "final_stats_summary_by_regime", lambda: num(rsum(LODGO, RT["assay_shift_only"], 0)[0]))
    add("LODGO K0 xgb", "final_stats_summary_by_regime", lambda: num(rsum(LODGO, "xgboost", 0)[0]))
    add("LODGO K0 lgbm", "final_stats_summary_by_regime", lambda: num(rsum(LODGO, "lightgbm", 0)[0]))
    add("shift main K5", "factorial_2x2", lambda: num(rfact(5, "mae", "assay_shift_main").estimate, sign=True))
    add("shift main K5 p", "factorial_2x2", lambda: pval(rfact(5, "mae", "assay_shift_main").wilcoxon_pvalue))
    add("shift main K2", "factorial_2x2", lambda: num(rfact(2, "mae", "assay_shift_main").estimate, sign=True))
    add("shift main K2 p", "factorial_2x2", lambda: pval(rfact(2, "mae", "assay_shift_main").wilcoxon_pvalue))
    add("shift main K0", "factorial_2x2", lambda: num(rfact(0, "mae", "assay_shift_main").estimate, sign=True))
    add("kinetics main K5", "factorial_2x2", lambda: num(rfact(5, "mae", "kinetics_main").estimate, sign=True))
    add("kinetics main K5 p", "factorial_2x2", lambda: f"p = {rfact(5, 'mae', 'kinetics_main').wilcoxon_pvalue:.4f}")
    add("shift f2 K5", "factorial_2x2", lambda: num(rfact(5, "f2_all", "assay_shift_main").estimate, nd=2, sign=True))
    add("interaction K5", "factorial_2x2", lambda: num(rfact(5, "mae", "interaction").estimate, sign=True))
    add("K2 assay", "final_stats_summary_by_regime", lambda: num(rsum(LODGO, RT["assay_shift_only"], 2)[0]))
    add("K2 weibull", "final_stats_summary_by_regime", lambda: num(rsum(LODGO, "mechanistic_fit", 2)[0]))
    add("K2 crossover diff", "paired_stats", lambda: num(rpaired(LODGO, 2, RT["assay_shift_only"], "mechanistic_fit").difference, sign=True))
    add("K2 crossover CI", "paired_stats", lambda: (lambda r: f"[{num(r.ci95_low, sign=True)}, {num(r.ci95_high, sign=True)}]")(rpaired(LODGO, 2, RT["assay_shift_only"], "mechanistic_fit")))
    add("K2 crossover p", "paired_stats", lambda: f"p = {rpaired(LODGO, 2, RT['assay_shift_only'], 'mechanistic_fit').wilcoxon_pvalue:.4f}")
    add("K2 crossover f2", "paired_stats", lambda: num(rpaired(LODGO, 2, RT["assay_shift_only"], "mechanistic_fit", "f2_all").difference, nd=2, sign=True))
    add("K2 LOFO diff", "paired_stats", lambda: num(rpaired(LOFO, 2, RT["assay_shift_only"], "mechanistic_fit").difference, sign=True))
    add("K2 LOFO p", "paired_stats", lambda: f"p = {rpaired(LOFO, 2, RT['assay_shift_only'], 'mechanistic_fit').wilcoxon_pvalue:.4f}")

    def k2_wins():
        t = csv(TAB_R / "table_lodgo_k2_group_crossover.csv")
        return f"{int((t.delta_mae_assay_vs_mech < 0).sum())}/{len(t)}"
    add("K2 group wins", "table_lodgo_k2_group_crossover", k2_wins)
    add("K5 weibull", "final_stats_summary_by_regime", lambda: num(rsum(LODGO, "mechanistic_fit", 5)[0]))
    add("K5 weibull vs assay", "paired_stats", lambda: f"by {num(rpaired(LODGO, 5, RT['assay_shift_only'], 'mechanistic_fit').difference)}")
    add("K5 weibull vs assay p", "paired_stats", lambda: f"p = {rpaired(LODGO, 5, RT['assay_shift_only'], 'mechanistic_fit').wilcoxon_pvalue:.4f}")
    add("K5 lgbm all", "final_stats_summary_by_regime", lambda: num(rsum(LODGO, "lightgbm_all_source", 5)[0]))
    add("matched ML min p", "paired_stats", lambda: f"{min(rpaired(rg, k, RT['assay_shift_only'], b).wilcoxon_pvalue for rg in (LODGO, LOFO) for k in (2, 3, 5) for b in ('xgboost', 'lightgbm', 'ridge')):.4f}")
    add("matched ML all lower", "paired_stats", lambda: f"{sum(rpaired(rg, k, RT['assay_shift_only'], b).difference < 0 for rg in (LODGO, LOFO) for k in (2, 3, 5) for b in ('xgboost', 'lightgbm', 'ridge'))}/18")
    add("top group xgb 1", "table_lodgo_k2_group_crossover", lambda: (lambda r: f"{r.mae_xgb:.4f} versus {r.mae_pfn_assay:.4f}")(csv(TAB_R / "table_lodgo_k2_group_crossover.csv").iloc[0]))
    add("top group xgb 2", "table_lodgo_k2_group_crossover", lambda: (lambda r: f"{r.mae_xgb:.4f} versus {r.mae_pfn_assay:.4f}")(csv(TAB_R / "table_lodgo_k2_group_crossover.csv").iloc[1]))
    add("overshoot assay", "pointwise table", lambda: f"{100 * rpoint(RT['assay_shift_only']).raw_gt_1_frac:.2f}%")
    add("overshoot full", "pointwise table", lambda: f"{100 * rpoint(RT['full']).raw_gt_1_frac:.2f}%")
    add("overshoot assay n", "pointwise table", lambda: f"{round(rpoint(RT['assay_shift_only']).raw_gt_1_frac * 2693)}/2,693")
    add("overshoot full n", "pointwise table", lambda: f"{round(rpoint(RT['full']).raw_gt_1_frac * 2693)}/2,693")
    add("max pred assay", "pointwise table", lambda: f"{rpoint(RT['assay_shift_only']).raw_max_pred:.3f}")
    add("max pred full", "pointwise table", lambda: f"{rpoint(RT['full']).raw_max_pred:.3f}")
    add("mono assay", "pointwise table", lambda: f"{100 * rpoint(RT['assay_shift_only']).raw_mono_viol_pair_frac:.2f}%")
    add("mono full", "pointwise table", lambda: f"{100 * rpoint(RT['full']).raw_mono_viol_pair_frac:.2f}%")
    add("mono pairs", "pointwise table", lambda: thousands(rpoint(RT['full']).raw_mono_viol_count / rpoint(RT['full']).raw_mono_viol_pair_frac))
    add("t>120 full", "pointwise table", lambda: num(rpoint(RT["full"]).mae_pava_gt_120d))
    add("t>120 assay", "pointwise table", lambda: num(rpoint(RT["assay_shift_only"]).mae_pava_gt_120d))
    add("t>120 assay raw", "pointwise table", lambda: num(rpoint(RT["assay_shift_only"]).mae_raw_gt_120d))
    add("bag8 K5 mae", "bagged_stats", lambda: num(rsum(LODGO, RT["bag8"], 5, bag=True)[0]))
    add("bag8 K5 cov", "bagged_stats", lambda: f"{100 * rsum(LODGO, RT['bag8'], 5, 'cov90', 'raw', bag=True)[0]:.1f}%")
    add("full K5 cov", "final_stats_summary_by_regime", lambda: f"{100 * rsum(LODGO, RT['full'], 5, 'cov90', 'raw')[0]:.1f}%")
    add("release single cov range", "final_stats_summary_by_regime", lambda: (lambda v: f"{100 * min(v):.1f}%–{100 * max(v):.1f}%")([rsum(r, RT[a], 5, "cov90", "raw")[0] for r in (LODGO, LOFO) for a in ("assay_shift_only", "full")]))
    add("bag8 cov range", "bagged_stats", lambda: (lambda v: f"{100 * min(v):.1f}%–{100 * max(v):.1f}%")([rsum(r, RT["bag8"], 5, "cov90", "raw", bag=True)[0] for r in (LODGO, LOFO)]))
    add("bag8 width", "bagged_stats", lambda: f"{rsum(LODGO, RT['full'], 5, 'width90', 'raw')[0]:.3f} to {rsum(LODGO, RT['bag8'], 5, 'width90', 'raw', bag=True)[0]:.3f}")
    # --- external stress test
    for tag, k in [(RT["full"], 0), (RT["full"], 1), (RT["full"], 2), ("mean_curve", 0), ("xgboost", 0), (RT["assay_shift_only"], 1),
                   ("xgboost_all_source", 1), ("xgboost", 1), ("mean_curve", 2), ("mechanistic_fit", 2), (RT["assay_shift_only"], 2)]:
        add(f"ext {tag} K{k}", "final_stats_summary_by_regime", lambda tag=tag, k=k: num(rsum(EXT, tag, k)[0]))
    add("ext bag8 K1", "bagged_stats", lambda: num(rsum(EXT, RT["bag8"], 1, bag=True)[0]))
    # --- conformal
    def conf_range():
        c = csv(TAB_R / "table_conformal_f2_summary.csv")
        c = c[(c.valid == True) & (c.curve_variant == "pava_mono") & (c.regime != EXT)]  # noqa: E712
        return f"{len(c)} valid bounded-PAVA strata"
    add("conformal strata", "table_conformal_f2_summary", conf_range)

    def conf_cov():
        c = csv(TAB_R / "table_conformal_f2_summary.csv")
        c = c[(c.valid == True) & (c.curve_variant == "pava_mono") & (c.regime != EXT)]  # noqa: E712
        return f"from {100 * c.group_coverage.min():.1f}% to {100 * c.group_coverage.max():.1f}%"
    add("conformal coverage", "table_conformal_f2_summary", conf_cov)
    add("conformal certify", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("0 / 3,056") and "0 of 3,056")
    # --- fixed-grid check (recomputed from pointwise predictions)
    for arm in ("assay_shift_only", "full"):
        for k in (0, 1, 2, 5):
            add(f"fixed grid {arm} K{k}", "pointwise predictions", lambda arm=arm, k=k: num(fixed_grid_mae()[arm][k]))
    # --- synthesis CSV cross-check
    add("synth TabICLv2 matched rho", "synthesis csv", lambda: num(csv(SYNTH).query("metric == 'spearman_rho_matched'").value.iloc[1]))
    _extra_registry(add)
    return R


AUDIT_JSON = RES_R / "final_stats" / "conformal_f2_audit.json"
BLUEPRINT = ROOT / "MANUSCRIPT_BLUEPRINT.md"
RELEASE_SUMMARY = ROOT / "release_pfn" / "PAPER_RESULTS_SUMMARY.md"


def _doc_has(path: Path, s: str, out: str | None = None) -> str:
    txt = path.read_text(encoding="utf-8").replace(MINUS, "-")
    if s.replace(MINUS, "-") not in txt:
        raise AssertionError(f"{s!r} not in {path.name}")
    return s if out is None else out


def _conformal_bounds():
    import json
    rows = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    lbs = [float(t["lower_bound"]) for r in rows if r["curve_variant"] == "pava_mono" and r["valid"] and r["regime"] != EXT
           for t in r["test_curves"]]
    return lbs


def _extra_registry(add):
    """Prose values added while drafting Sections 2-4 (each recomputed from its source)."""
    S = static_k10
    s7 = lambda a, ser, m="rel_mae_vs_dummy", k=10, col="estimate": s7_val(a, ser, m, k, col)  # noqa: E731
    for run, k in [("full", 1), ("full", 3), ("full", 5), ("batch_only", 1), ("batch_only", 3), ("batch_only", 5),
                   ("generic", 0), ("mixture_only", 0), ("GP", 0), ("TabICLv2", 0), ("XGBoost", 10), ("GP", 10)]:
        add(f"rel {run} K{k}", "table1_overall_by_k", lambda run=run, k=k: num(t1f_val(run, k)))
    add("ensemble K0", "table_s7", lambda: num(s7("seed_stability_and_ensemble", "matched_30k_ensemble", k=0)))
    add("ensemble rel CI", "table_s7", lambda: ci(s7("seed_stability_and_ensemble", "matched_30k_ensemble"),
                                                  s7("seed_stability_and_ensemble", "matched_30k_ensemble", col="ci95_lo"),
                                                  s7("seed_stability_and_ensemble", "matched_30k_ensemble", col="ci95_hi")))
    for ser in ("TabICLv2", "GP"):
        def cov(ser=ser):
            t = csv(TAB_F / "table4_rq4_calibration_and_al.csv")
            c = t[(t.analysis == "calibration") & (t.run_name == ser) & (t.k == 10) & (t.eval_regime == "study_disjoint")]
            return f"{100 * c.coverage_90.min():.1f}%–{100 * c.coverage_90.max():.1f}%"
        add(f"static coverage {ser}", "table4", cov)
    for step in (7500, 15000, 22500):
        add(f"checkpoint {step}", "table_s7", lambda step=step: num(s7("checkpoint_scaling", f"step_{step}")))
    E = "matched_30k_ensemble_minus_seed42"
    add("ensemble rel diff", "table_s7", lambda: num(s7("seed_stability_and_ensemble", E, col="diff_mean"), sign=True))
    add("ensemble rel diff q", "table_s7", lambda: f"q = {s7('seed_stability_and_ensemble', E, col='p_adj_bh'):.2f}")
    add("ensemble cov diff", "table_s7", lambda: num(s7("seed_stability_and_ensemble", E, "coverage_90", col="diff_mean"), sign=True))
    add("ensemble cov diff q", "table_s7", lambda: f"q = {s7('seed_stability_and_ensemble', E, 'coverage_90', col='p_adj_bh'):.4f}")
    for ser in ("full_study_code", "batch_only_study_code"):
        add(f"mask q {ser}", "table_s7", lambda ser=ser: f"q = {s7('metadata_masking', ser, col='p_adj_bh'):.3f}")
    for ser in ("full_target_flag", "batch_only_target_flag"):
        add(f"mask q {ser}", "table_s7", lambda ser=ser: f"q = {pval(s7('metadata_masking', ser, col='p_adj_bh'))}")
    add("mask batch target CI", "table_s7", lambda: f"[{num(s7('metadata_masking', 'batch_only_target_flag', col='diff_ci_low'), sign=True)}, {num(s7('metadata_masking', 'batch_only_target_flag', col='diff_ci_high'), sign=True)}]")
    for ser in ("full", "generic"):
        add(f"cap1500 CI {ser}", "table_s7", lambda ser=ser: f"[{num(s7('long_context_cap1500', ser, col='diff_ci_low'))}, {num(s7('long_context_cap1500', ser, col='diff_ci_high'))}]")
    for ser, nd in (("full", 4), ("generic", 4), ("TabICLv2", 3)):
        add(f"cap1500 q {ser}", "table_s7", lambda ser=ser, nd=nd: f"q = {s7('long_context_cap1500', ser, col='p_adj_bh'):.{nd}f}")

    def tabicl_wins():
        t = csv(TAB_F / "table3_paired_wilcoxon_vs_baselines.csv")
        x = t[(t.test_family == "baseline_study_disjoint") & (t.primary == "full") & (t.baseline == "TabICLv2")
              & (t.metric == "mae") & (t.p_adj_bh < 0.05)]
        return (f"full had {int((x.diff_mean < 0).sum())} endpoint-level MAE wins with BH q < 0.05 across all K and "
                f"TabICLv2 had {int((x.diff_mean > 0).sum())} ({int(((x.diff_mean < 0) & (x.k == 10)).sum())}/9 wins for full at K = 10)")
    add("TabICLv2 wins", "table3", tabicl_wins)
    for val in ("0.8512", "0.8443", "0.8459", "−0.0979", "−0.1148"):
        add(f"summary {val}", "UNIFIED_RESULTS_SUMMARY", lambda val=val: _summary_has(val))
    add("LiposomeDB constant folds", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("109/180") and "109 of the 180")
    add("long-horizon overshoot", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("48.25%"))
    add("long-horizon points", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("114") and "6 curves, 114 points")
    add("antibody folds", "UNIFIED_RESULTS_SUMMARY", lambda: _summary_has("165") and "165 folds from 11 studies")
    add("bag source rows", "MANUSCRIPT_BLUEPRINT", lambda: _doc_has(BLUEPRINT, "7.3% → 58.0%", "from 7.3% to 58.0%"))
    add("salt", "release PAPER_RESULTS_SUMMARY", lambda: _doc_has(RELEASE_SUMMARY, "< 0.0015", "less than 0.0015"))
    add("log1p range", "table_log1p_descriptor_sensitivity", lambda: (lambda d: f"by {num(-d.max())} to {num(-d.min())}")(
        csv(TAB_R / "table_log1p_descriptor_sensitivity.csv").query("k_early == 5 and curve_variant == 'pava_mono' and scope == 'all_34_groups'").delta_mae))
    # release factorial and paired values quoted in Sections 2.2 and 2.4
    add("shift main K1", "factorial_2x2", lambda: num(rfact(1, "mae", "assay_shift_main").estimate, sign=True))
    add("shift main K5 LOFO", "factorial_2x2", lambda: num(rfact(5, "mae", "assay_shift_main", LOFO).estimate, sign=True))
    add("shift main K5 crps", "factorial_2x2", lambda: num(rfact(5, "crps", "assay_shift_main").estimate, sign=True))
    add("shift main K5 cov", "factorial_2x2", lambda: num(rfact(5, "cov90", "assay_shift_main").estimate, sign=True))
    add("shift main K0 p", "factorial_2x2", lambda: f"p = {rfact(0, 'mae', 'assay_shift_main').wilcoxon_pvalue:.4f}")
    add("interaction K5 p", "factorial_2x2", lambda: f"p = {rfact(5, 'mae', 'interaction').wilcoxon_pvalue:.4f}")
    add("kinetics f2 K5", "factorial_2x2", lambda: f"lowered f<sub>2</sub> by {abs(rfact(5, 'f2_all', 'kinetics_main').estimate):.2f}")
    add("K3 vs weibull", "paired_stats", lambda: num(rpaired(LODGO, 3, RT["assay_shift_only"], "mechanistic_fit").difference, sign=True))
    add("K3 vs weibull p", "paired_stats", lambda: f"p = {rpaired(LODGO, 3, RT['assay_shift_only'], 'mechanistic_fit').wilcoxon_pvalue:.4f}")
    add("K5 lgbm all diff", "paired_stats", lambda: num(rpaired(LODGO, 5, RT["assay_shift_only"], "lightgbm_all_source").difference, sign=True))
    add("K0 xgb diff", "paired_stats", lambda: num(rpaired(LODGO, 0, RT["assay_shift_only"], "xgboost").difference, sign=True))
    add("K0 xgb p", "paired_stats", lambda: f"p = {rpaired(LODGO, 0, RT['assay_shift_only'], 'xgboost').wilcoxon_pvalue:.4f}")
    def top_groups():
        t = csv(TAB_R / "table_lodgo_k2_group_crossover.csv").sort_values("delta_mae_assay_vs_mech").reset_index(drop=True)
        g = t.iloc[:2]
        return (f"({g.target_group_id[0]} and {g.target_group_id[1]}), matched XGBoost was more accurate still "
                f"({g.mae_xgb[0]:.4f} versus {g.mae_pfn_assay[0]:.4f} and {g.mae_xgb[1]:.4f} versus {g.mae_pfn_assay[1]:.4f})")
    add("top groups", "table_lodgo_k2_group_crossover", top_groups)
    for arm in ("assay_shift_only", "full"):
        add(f"fixed grid {arm} K3", "pointwise predictions", lambda arm=arm: num(fixed_grid_mae()[arm][3]))
    add("fixed grid n", "pointwise predictions", lambda: (lambda n: f"{n[0]:,} points in {n[1]} curves")(fixed_grid_mae()["full_n"]))
    add("bag8 nll", "bagged_stats", lambda: f"from {num(rsum(LODGO, RT['full'], 5, 'nll', 'raw')[0], 3, sign=True)} to {num(rsum(LODGO, RT['bag8'], 5, 'nll', 'raw', bag=True)[0], 3, sign=True)}")
    add("bag8 cov change", "bagged_stats", lambda: f"from {100 * rsum(LODGO, RT['full'], 5, 'cov90', 'raw')[0]:.1f}% to {100 * rsum(LODGO, RT['bag8'], 5, 'cov90', 'raw', bag=True)[0]:.1f}%")
    def ext_points():
        p = csv(TAB_R / "table_external_per_curve.csv")
        n = p[p.k_early == 0].drop_duplicates("target_curve_id").n_points
        words = {3: "three", 4: "four", 5: "five"}
        return f"only {words[int(n.min())]} or {words[int(n.max())]} positive timepoints per curve"
    add("external timepoints", "table_external_per_curve", ext_points)
    # mAb antibody-disjoint regime (table_s6)
    def s6(run, regime, k):
        d = csv(TAB_F / "table_s6_mab_antibody_disjoint.csv")
        r = d[(d.run_name == run) & (d.eval_regime == regime) & (d.k == k) & (d.summary_scope == "multi_study_clustered")]
        assert len(r) == 1
        return r.iloc[0].mae
    add("antibody full", "table_s6", lambda: f"({s6('full', 'target_antibody_adaptation', 10):.4f} versus {s6('full', 'study_disjoint', 10):.4f} log<sub>10</sub> cP)")
    add("antibody TabICLv2", "table_s6", lambda: f"({s6('TabICLv2', 'target_antibody_adaptation', 10):.4f})")
    # conformal lower bounds (per-evaluation audit JSON)
    add("conformal n", "conformal_f2_audit.json", lambda: (lambda l: f"0 of {len(l):,} test evaluations had a lower bound of f<sub>2</sub> ≥ 50" if max(l) < 50 else "FAIL")(_conformal_bounds()))
    add("conformal max", "conformal_f2_audit.json", lambda: f"the largest lower bound was {max(_conformal_bounds()):.2f}")
    add("conformal negative", "conformal_f2_audit.json", lambda: (lambda l: f"{sum(x < 0 for x in l):,} of {len(l):,} ({100 * sum(x < 0 for x in l) / len(l):.1f}%) were negative")(_conformal_bounds()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", action="store_true")
    a = ap.parse_args(argv)
    if a.registry:
        for i, src, fn in registry():
            print(f"{i:32s} {fn()!s:40s} [{src}]")
        return
    for name, fn in TABLES.items():
        print(f"\n<!-- {name} -->\n{fn()}\n")


if __name__ == "__main__":
    main()
