#!/usr/bin/env python
"""Build the five unified PharmaPFN main figures (FormulationPFN + ReleasePFN).

Every plotted number is read from the audited tables in ``unified_paper/tables`` or the raw
results in ``formulation_pfn/results`` and ``release_pfn/results``. Statistics that are not in
a table (matched 278-fold Spearman, full-context deduplicated MAE, fold latency, the
3-seed-ensemble K curve) are recomputed with the exact aggregation of
``formulation_pfn/scripts/06_aggregate_and_stats.py``; Weibull trajectories are recomputed
with the project's ``MechanisticCurveFitBaseline`` and checked against the stored per-curve MAE.
The AUDIT block asserts every headline value against expected values hard-coded from
``UNIFIED_RESULTS_SUMMARY.md``, ``MANUSCRIPT_BLUEPRINT.md`` and the audited tables, and stops the
build if data and text disagree.

Outputs (never touching the SHA-locked legacy figures):
    unified_paper/figures/main/fig{1..5}_*.{pdf,svg,png}

Usage:
    python unified_paper/scripts/build_main_figures.py [--only fig1 fig4] [--no-qc]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TAB_F = ROOT / "unified_paper" / "tables" / "formulation_pfn"
TAB_R = ROOT / "unified_paper" / "tables" / "release_pfn"
RES_F = ROOT / "formulation_pfn" / "results"
RES_R = ROOT / "release_pfn" / "results"
OUT = ROOT / "unified_paper" / "figures" / "main"
sys.path.insert(0, str(ROOT / "formulation_pfn" / "src"))
sys.path.insert(0, str(ROOT / "release_pfn" / "src"))

from formulation_pfn.datasets import canonicalize_doi  # noqa: E402
from release_pfn import load_release_dataset, project_monotonic_release  # noqa: E402
from release_pfn.baselines import MechanisticCurveFitBaseline  # noqa: E402

# --------------------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------------------
FIG_W = 180.0  # mm, double-column
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "axes.labelpad": 2.0,
    "lines.linewidth": 1.1, "lines.markersize": 3.4, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.handlelength": 1.8,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3, "legend.handletextpad": 0.5,
    "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.hashsalt": "pharmapfn",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.default": "regular", "axes.unicode_minus": True,
    "savefig.dpi": 300, "hatch.linewidth": 0.5,
})

# Okabe-Ito colour key, one colour per factorial arm in every figure.
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73",
          yellow="#F0E442", blue="#0072B2", verm="#D55E00", purple="#CC79A7")
COL = dict(generic="#7F7F7F", struct=OI["orange"], shift=OI["blue"], full=OI["verm"],
           multi=OI["purple"], tabicl=OI["green"], rcat=OI["sky"], rridge=OI["black"],
           weibull=OI["black"], xgb=OI["sky"], ridge="#8C8C8C", lgbm=OI["green"],
           gp=OI["sky"], et=OI["black"], ink="#222222", grey="#9A9A9A", light="#D9D9D9")
ARM_COLOR = {"generic": COL["generic"], "mixture_only": COL["struct"], "kinetics_only": COL["struct"],
             "batch_only": COL["shift"], "assay_shift_only": COL["shift"], "full": COL["full"]}
ARM_F = {"generic": "generic", "mixture_only": "mixture only", "batch_only": "batch only", "full": "full"}
ARM_R = {"generic": "generic", "kinetics_only": "kinetics only",
         "assay_shift_only": "assay-shift only", "full": "full"}

TASKS = ["liposomedb_size_nm", "liposomedb_pdi", "liposomedb_zeta_mv", "liposomedb_ee_pct",
         "lnp_atlas_size_nm", "lnp_atlas_pdi", "lnp_atlas_ee_pct", "lnpdb_luminescence_norm",
         "mabvisc_log10_cp_by_source"]
TASK_LABEL = {
    "liposomedb_size_nm": "LiposomeDB · size", "liposomedb_pdi": "LiposomeDB · PDI",
    "liposomedb_zeta_mv": "LiposomeDB · zeta potential", "liposomedb_ee_pct": "LiposomeDB · EE",
    "lnp_atlas_size_nm": "LNP-Atlas · size", "lnp_atlas_pdi": "LNP-Atlas · PDI",
    "lnp_atlas_ee_pct": "LNP-Atlas · EE", "lnpdb_luminescence_norm": "LNPDB · luminescence",
    "mabvisc_log10_cp_by_source": "mAbViscFormDB · viscosity",
}
RT = {  # ReleasePFN model tags on disk
    "generic": "release_pfn_4m_generic_s20261202_final",
    "kinetics_only": "release_pfn_4m_kinetics_only_s20261202_final",
    "assay_shift_only": "release_pfn_4m_assay_shift_only_s20261202_final",
    "full": "release_pfn_4m_full_s20261202_final",
    "bag8": "release_pfn_4m_full_s20261202_bag8",
}
LODGO, LOFO = "lai_bannigan_lodgo", "lai_bannigan_lofo"
FALLBACK_SPLITS = (46, 51, 181, 836)  # documented Weibull optimisation-limit fallbacks

# --------------------------------------------------------------------------------------
# Audit: every headline is asserted against UNIFIED_RESULTS_SUMMARY.md before plotting
# --------------------------------------------------------------------------------------
AUDIT_LOG: list[tuple[str, float, float, bool]] = []


def audit(name, value, expected, tol=6e-4):
    ok = bool(np.isfinite(value) and abs(float(value) - float(expected)) <= tol)
    AUDIT_LOG.append((name, float(value), float(expected), ok))
    if not ok:
        raise AssertionError(f"AUDIT FAILED: {name}: computed {value!r} vs documented {expected!r}")
    return value


# --------------------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------------------
def new_fig(h_mm):
    fig = plt.figure(figsize=(FIG_W / 25.4, h_mm / 25.4))
    fig._hmm = h_mm
    return fig


def axmm(fig, x, ytop, w, h, **kw):
    """Axes placed in millimetres from the figure's top-left corner."""
    H = fig._hmm
    return fig.add_axes([x / FIG_W, (H - ytop - h) / H, w / FIG_W, h / H], **kw)


def ftext(fig, x, ytop, s, **kw):
    kw.setdefault("ha", "left")
    kw.setdefault("va", "top")
    return fig.text(x / FIG_W, 1 - ytop / fig._hmm, s, **kw)


def panel(fig, x, ytop, letter, title=None):
    ftext(fig, x, ytop, letter, fontsize=8, fontweight="bold")
    if title:
        ftext(fig, x + 4.2, ytop + 0.1, title, fontsize=7.5, fontweight="bold")


def sci(x, digits=1):
    """Format a p/q value with a mathtext power of ten (e.g. 2.8×10^-7)."""
    if x >= 1e-3:
        return f"{x:.4f}" if x < 0.01 else f"{x:.3f}"
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}×10$^{{{int(e)}}}$"


def signed(x, nd=4):
    return f"{x:+.{nd}f}".replace("-", "−")


def repel(ys, gap):
    """Shift sorted label positions apart by at least ``gap`` (data units)."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for _ in range(200):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            if out[b] - out[a] < gap:
                mid = (out[a] + out[b]) / 2
                out[a], out[b] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    return out


def errbar(ax, x, y, lo, hi, color, marker="o", ls="-", label=None, mfc=None, ms=3.4, lw=1.1, z=3):
    y, lo, hi = map(np.asarray, (y, lo, hi))
    ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color, marker=marker, ls=ls, lw=lw, ms=ms,
                mfc=mfc if mfc is not None else color, mec=color, mew=0.8, capsize=1.4,
                elinewidth=0.7, capthick=0.7, label=label, zorder=z)


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    meta_pdf = {"Creator": "unified_paper/scripts/build_main_figures.py", "CreationDate": None}
    fig.savefig(OUT / f"{stem}.pdf", metadata=meta_pdf)
    fig.savefig(OUT / f"{stem}.svg", metadata={"Date": None})
    fig.savefig(OUT / f"{stem}.png", dpi=300, metadata={"Software": "matplotlib"})


# --------------------------------------------------------------------------------------
# Static (FormulationPFN) data
# --------------------------------------------------------------------------------------
KEYS = ["task_name", "target_study", "seed", "k", "eval_regime", "fold"]


def _publication(task, study):
    study = re.sub(r"(?:[|:#/_-]+)" + re.escape(task) + r"$", "", study.strip(), flags=re.I)
    return re.sub(r"^pmid\s*[:=]\s*(?=\d+$)", "", canonicalize_doi(study))


def _load_split(dirname, rename=None):
    df = pd.read_csv(RES_F / dirname / "per_split_metrics.csv", keep_default_na=False, low_memory=False,
                     dtype={c: str for c in ["task_name", "target_study", "fold", "run_name", "model"]})
    for c in ["mae", "spearman_rho", "mae_dedup_full_ctx", "predict_seconds", "fit_seconds", "k", "seed"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[df["status"] != "ok", ["mae", "spearman_rho", "mae_dedup_full_ctx"]] = np.nan
    if rename:
        df["run_name"] = rename
    return df[df["eval_regime"] == "study_disjoint"].copy()


@lru_cache(maxsize=1)
def static_evals():
    frames = [_load_split("eval_baselines"), _load_split("eval_ablation_full"),
              _load_split("eval_ablation_batch_only"),
              _load_split("eval_secondary_full_3seed_ensemble", "ensemble3"),
              _load_split("eval_secondary_full_seed43", "seed43"),
              _load_split("eval_secondary_full_seed44", "seed44")]
    return pd.concat(frames, ignore_index=True)


def overall(folds, metric, relative=True, nboot=1000):
    """Task-balanced, publication-cluster bootstrap mean (06_aggregate_and_stats._overall)."""
    folds = folds.copy()
    folds["publication"] = [_publication(t, s) for t, s in zip(folds.task_name, folds.target_study)]
    if relative:
        dummy = folds.loc[folds.run_name == "DummyMedian", KEYS + [metric]].rename(columns={metric: "dummy"})
        folds = folds.merge(dummy, on=KEYS, how="left", validate="many_to_one")
        folds["v"] = folds[metric] / folds["dummy"].where(folds["dummy"] > 0)
    else:
        folds["v"] = folds[metric]
    ck = ["publication", "task_name", "run_name"]
    cl = folds.groupby(ck + ["seed"])["v"].mean().groupby(level=ck).mean()
    axes = [sorted(folds[c].unique()) for c in ck]
    cl = cl.reindex(pd.MultiIndex.from_product(axes, names=ck))
    n = len(axes[0])
    rng = np.random.default_rng(42)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), nboot)])
    cube = cl.to_numpy().reshape(*(len(a) for a in axes))
    valid = np.isfinite(cube)
    tot = weights @ np.where(valid, cube, 0).reshape(n, -1)
    cnt = weights @ valid.reshape(n, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vals = (tot / cnt).reshape(len(weights), *cube.shape[1:])
    out = {}
    for i, run in enumerate(axes[2]):
        v = vals[:, :, i]
        obs = np.isfinite(v[0])
        if not obs.any():
            continue
        draws = v[:, obs].mean(axis=1)
        boot = draws[1:][np.isfinite(draws[1:])]
        out[run] = (draws[0], *np.quantile(boot, [0.025, 0.975]))
    return out


@lru_cache(maxsize=1)
def table1():
    t = pd.read_csv(TAB_F / "table1_overall_by_k.csv")
    return t[t.eval_regime == "study_disjoint"].copy()


def t1_series(run):
    d = table1()[table1().run_name == run].sort_values("k")
    return (d.k.to_numpy(), d.rel_mae_vs_dummy.to_numpy(), d.rel_mae_vs_dummy_ci95_lo.to_numpy(),
            d.rel_mae_vs_dummy_ci95_hi.to_numpy())


@lru_cache(maxsize=1)
def s7():
    return pd.read_csv(TAB_F / "table_s7_secondary_analyses.csv")


def s7_row(analysis, series, metric="rel_mae_vs_dummy", k=10):
    d = s7()
    r = d[(d.analysis == analysis) & (d.scope == "overall") & (d.series == series) & (d.metric == metric) & (d.k == k)]
    assert len(r) == 1, (analysis, series, metric, len(r))
    return r.iloc[0]


@lru_cache(maxsize=1)
def static_k10_stats():
    ev = static_evals()
    k10 = ev[ev.k == 10]
    rel = overall(k10, "mae")
    const = k10[(k10.run_name == "full") & k10.spearman_rho.isna()][KEYS]
    m = k10.merge(const.assign(_const=1), on=KEYS, how="left")
    m.loc[m._const == 1, "spearman_rho"] = np.nan
    rho = overall(m, "spearman_rho", relative=False)
    n_finite = m[m.run_name != "DummyMedian"].groupby("run_name").spearman_rho.count().to_dict()
    dedup = overall(k10, "mae_dedup_full_ctx")
    k10 = k10.assign(total_seconds=k10.fit_seconds + k10.predict_seconds)
    lat = k10.groupby("run_name")[["predict_seconds", "total_seconds"]].median()
    dev = k10.groupby("run_name").device.agg(lambda s: s.mode().iat[0])
    return dict(rel=rel, rho=rho, n_const=len(const), n_finite=n_finite, dedup=dedup, lat=lat, dev=dev,
                n_folds=int((k10.run_name == "full").sum()))


@lru_cache(maxsize=1)
def ensemble_k_curve():
    ev = static_evals()
    rows = {}
    for k, g in ev.groupby("k"):
        o = overall(g, "mae")
        rows[int(k)] = o["ensemble3"]
        # reproducibility check against the audited table
        _, est, _, _ = t1_series("full")
        ks = list(t1_series("full")[0])
        assert abs(o["full"][0] - est[ks.index(k)]) < 1e-9
    ks = sorted(rows)
    arr = np.array([rows[k] for k in ks])
    return np.array(ks), arr[:, 0], arr[:, 1], arr[:, 2]


# --------------------------------------------------------------------------------------
# Release (ReleasePFN) data
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def r_summary():
    a = pd.read_csv(RES_R / "final_stats" / "summary_by_regime.csv")
    b = pd.read_csv(RES_R / "bagged_stats" / "summary_by_regime.csv")
    return pd.concat([a, b[b.model_tag == RT["bag8"]]], ignore_index=True)


def r_series(regime, tag, metric="mae", variant="pava_mono"):
    d = r_summary()
    d = d[(d.regime == regime) & (d.model_tag == tag) & (d.metric == metric) & (d.curve_variant == variant)]
    d = d.sort_values("k_early")
    return d.k_early.to_numpy(), d["mean"].to_numpy(), d.ci95_low.to_numpy(), d.ci95_high.to_numpy()


def r_value(regime, tag, k, metric="mae", variant="pava_mono"):
    ks, m, lo, hi = r_series(regime, tag, metric, variant)
    i = list(ks).index(k)
    return m[i], lo[i], hi[i]


@lru_cache(maxsize=1)
def r_factorial():
    return pd.read_csv(TAB_R / "final_stats_factorial_ablation_2x2.csv")


@lru_cache(maxsize=1)
def r_splits():
    return json.loads((ROOT / "release_pfn/data/benchmarks/eval_splits.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def r_dataset():
    return load_release_dataset(ROOT / "release_pfn/data/benchmarks/lai_bannigan.npz")


@lru_cache(maxsize=4)
def r_pointwise(tag):
    sub = "bagged_sensitivity" if tag == RT["bag8"] else "release_pfn"
    return pd.read_csv(RES_R / sub / f"{tag}_pointwise.csv.gz", dtype={"target_curve_id": str})


@lru_cache(maxsize=8)
def r_curve_preds(path_key):
    paths = {"assay": RES_R / "release_pfn" / f"{RT['assay_shift_only']}_predictions.csv",
             "full": RES_R / "release_pfn" / f"{RT['full']}_predictions.csv",
             "mech": RES_R / "baselines" / "mechanistic_fit_predictions.csv",
             "mean": RES_R / "baselines" / "mean_curve_predictions.csv",
             "xgb": RES_R / "baselines" / "xgboost_predictions.csv"}
    return pd.read_csv(paths[path_key], dtype={"target_curve_id": str, "target_group_id": str})


def weibull_fit(split, t_eval):
    ds = r_dataset()
    r2i = {int(r): i for i, r in enumerate(ds.row_id)}
    src = np.array([r2i[r] for r in split["src_row_ids"]], dtype=np.intp)
    early = np.array([r2i[r] for r in split["target_support_row_ids"]], dtype=np.intp)
    query = np.array([r2i[r] for r in split["target_query_row_ids"]], dtype=np.intp)
    model = MechanisticCurveFitBaseline()
    args = (ds.X_form[src], ds.time_days[src], ds.release_frac[src], ds.curve_id[src], ds.X_form[query[0]],
            ds.time_days[early], ds.release_frac[early])
    return model.predict(*args, np.asarray(t_eval, dtype=float)), model.predict(*args, ds.time_days[query])


@lru_cache(maxsize=1)
def trajectory_selection():
    """Deterministic, performance-spanning choice of four LODGO K_early=3 curves.

    Candidates: one curve per drug-polymer group (first in frozen split order) with >= 6 future
    points spanning >= 14 days. The curves whose MAE(full, bounded PAVA) lies nearest the
    20/40/60/80 % quantiles of the candidates' MAE distribution are shown; the extreme tails
    (best and worst ~20 %) are therefore never drawn, and their range is printed for the caption.
    """
    ds = r_dataset()
    r2i = {int(r): i for i, r in enumerate(ds.row_id)}
    splits = r_splits()[LODGO]
    full = r_curve_preds("full")
    mech = r_curve_preds("mech")
    sel = lambda d: d[(d.regime == LODGO) & (d.k_early == 3) & (d.curve_variant == "pava_mono")].set_index("split_idx")
    full, mech = sel(full), sel(mech)
    rows, seen = [], set()
    for idx, sp in enumerate(splits):
        if sp["k_early"] != 3 or sp["target_group_id"] in seen:
            continue
        q = [r2i[r] for r in sp["target_query_row_ids"]]
        t = ds.time_days[q]
        if len(q) < 6 or t.max() - t.min() < 14:
            continue
        seen.add(sp["target_group_id"])
        rows.append(dict(split_idx=idx, group=sp["target_group_id"], curve=str(sp["target_curve_id"]),
                         mae_full=full.loc[idx, "mae"], delta=full.loc[idx, "mae"] - mech.loc[idx, "mae"]))
    cand = pd.DataFrame(rows).sort_values("mae_full").reset_index(drop=True)
    picks = []
    for q in (0.2, 0.4, 0.6, 0.8):
        target = cand.mae_full.quantile(q)
        order = (cand.mae_full - target).abs().sort_values().index
        picks.append(next(i for i in order if i not in picks))
    print(f"[fig4C] {len(cand)} candidate curves; full bounded-PAVA MAE min {cand.mae_full.min():.3f}, "
          f"median {cand.mae_full.median():.3f}, max {cand.mae_full.max():.3f}")
    return cand.loc[picks].reset_index(drop=True), len(cand)


# ======================================================================================
# FIGURE 1 - architecture and paired factorial design (schematic)
# ======================================================================================
def _rbox(ax, x, y, w, h, fc, ec="none", lw=0.6, r=1.2, z=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                       zorder=z, ls=ls)
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color=COL["ink"], lw=0.8, z=4, style="-|>", ms=6, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms, lw=lw,
                                 color=color, zorder=z, shrinkA=0, shrinkB=0, linestyle=ls))


def _t(ax, x, y, s, size=7, ha="left", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, zorder=kw.pop("zorder", 6), **kw)


def _grid(ax, x, y, ncol, nrow, cw, ch, row_fc, last_fc=None, ec="white", lw=0.5, z=3):
    """Cell table; row 0 is the top row. ``row_fc`` gives one face colour per row."""
    for r in range(nrow):
        for c in range(ncol):
            fc = row_fc[r]
            if last_fc is not None and c == ncol - 1:
                fc = last_fc[r]
            ax.add_patch(Rectangle((x + c * cw, y + (nrow - 1 - r) * ch), cw, ch, fc=fc, ec=ec, lw=lw, zorder=z))


def _layer_stack(ax, x, y, w, h, name, color):
    for i in range(3):
        _rbox(ax, x + 1.2 * (2 - i), y + 1.2 * i, w - 2.4, h - 2.4, fc="white", ec=color, lw=0.8, r=1.0, z=3 + i)
    # text centred on the front (upper-left) box
    _t(ax, x + (w - 2.4) / 2, y + 2.4 + (h - 2.4) / 2, name, ha="center", size=7, fontweight="bold",
       color=COL["ink"], zorder=9, linespacing=1.0)


def _plus(ax, x, y):
    _t(ax, x, y, "+", ha="center", size=8, fontweight="bold", color="#555555")


def _token_strip(ax, x, y, segs, h=6.4):
    cx = x
    for label, w, fc in segs:
        _rbox(ax, cx, y, w, h, fc=fc, ec="white", lw=0.6, r=0.8, z=3)
        _t(ax, cx + w / 2, y + h / 2, label, ha="center", size=7, color=COL["ink"], linespacing=0.95)
        cx += w + 0.7
    return cx


def _bar_glyph(ax, x, y, w, h, color, n=16, tails=True):
    """Schematic 100-bin bar distribution with half-normal tails (illustrative shape only)."""
    xs = np.linspace(-2.4, 2.4, n)
    dens = 0.65 * np.exp(-0.5 * ((xs + 0.6) / 0.7) ** 2) + 0.45 * np.exp(-0.5 * ((xs - 1.0) / 0.6) ** 2)
    dens = dens / dens.max()
    pad = 3.0 if tails else 0.0
    bw = (w - 2 * pad) / n
    for i, d in enumerate(dens):
        ax.add_patch(Rectangle((x + pad + i * bw, y), bw * 0.92, d * h, fc=color, ec="none", alpha=0.85, zorder=4))
    if tails:
        tx = np.linspace(0, pad, 30)
        lh = dens[0] * h
        ax.plot(x + pad - tx, y + lh * np.exp(-0.5 * (tx / 1.3) ** 2), color=color, lw=0.9, zorder=4)
        rh = dens[-1] * h
        ax.plot(x + w - pad + tx, y + rh * np.exp(-0.5 * (tx / 1.3) ** 2), color=color, lw=0.9, zorder=4)
    ax.plot([x, x + w], [y, y], color=COL["ink"], lw=0.6, zorder=4)


def fig1_example_curve():
    """Fig. 1B example: of the four Fig. 4C curves, the one with the highest final observed release."""
    sel, _ = trajectory_selection()
    ds = r_dataset()
    r2i = {int(r): i for i, r in enumerate(ds.row_id)}
    best, best_y = None, -1.0
    for _, row in sel.iterrows():
        sp = r_splits()[LODGO][int(row.split_idx)]
        q = np.array([r2i[r] for r in sp["target_query_row_ids"]])
        yl = ds.release_frac[q][np.argmax(ds.time_days[q])]
        if yl > best_y:
            best, best_y = int(row.split_idx), yl
    return best


def fig1():
    H = 138.0
    fig = new_fig(H)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, H)
    ax.axis("off")
    Y = lambda ytop: H - ytop  # noqa: E731  (mm from the top -> data y)
    ctx_fc, sup_fc, qry_fc, y_fc = "#E3E3E3", "#BFBFBF", "white", "#4D4D4D"
    grey = "#555555"
    ink = COL["ink"]

    # ---------------- Panel A: static cross-lab transfer ----------------
    panel(fig, 2, 2, "A", "Static cross-lab formulation transfer")
    ftext(fig, 6.2, 7.6, "FormulationPFN · 4.11 M parameters · FFN 512", fontsize=7, color=grey)
    _t(ax, 4, Y(15), "Source studies", fontweight="bold", va="top")
    _t(ax, 4, Y(18.6), "other publications", va="top", color=grey)
    _t(ax, 34, Y(15), "Held-out target study", fontweight="bold", va="top")
    _t(ax, 34, Y(18.6), "unseen publication", va="top", color=grey)
    cw, ch = 3.0, 2.6
    for j in range(3):  # j = 0 back card, j = 2 front card
        gx, gy = 5 + 2.2 * (2 - j), Y(46) + 2.2 * j
        ax.add_patch(Rectangle((gx - 0.6, gy - 0.6), 6 * cw + 1.2, 5 * ch + 1.2, fc="white", ec="#BBBBBB",
                               lw=0.5, zorder=2 + 2 * j))
        _grid(ax, gx, gy, 6, 5, cw, ch, [ctx_fc] * 5, last_fc=["#9E9E9E"] * 5, z=3 + 2 * j)
    _t(ax, 4, Y(49.6), "labelled rows, many labs", va="top", color=grey)
    _plus(ax, 31.0, Y(37.3))
    tx0, tb = 34.0, Y(49.0)
    _grid(ax, tx0, tb, 6, 7, cw, ch, [sup_fc] * 3 + [qry_fc] * 4, last_fc=[y_fc] * 3 + ["white"] * 4,
          ec="#9E9E9E", lw=0.4)
    for r in range(4):
        _t(ax, tx0 + 5 * cw + cw / 2, tb + (3 - r) * ch + ch / 2, "?", ha="center", size=7, color=grey)
    bnd = tb + 4 * ch  # support / query boundary
    bx = tx0 + 6 * cw + 1.0
    ax.plot([bx, bx + 0.8, bx + 0.8], [tb + 7 * ch, tb + 7 * ch, bnd + 0.25], color=ink, lw=0.6)
    ax.plot([bx + 0.8, bx + 0.8, bx], [bnd - 0.25, tb, tb], color=ink, lw=0.6)
    _t(ax, bx + 1.6, tb + 5.5 * ch, "$K$ labelled")
    _t(ax, bx + 1.6, tb + 2.0 * ch, "queries")
    mx, mw, mh = 69.5, 20.0, 15.0
    my = bnd - (2.4 + (mh - 2.4) / 2)
    _arrow(ax, bx + 0.8, bnd, mx - 0.2, bnd)
    _layer_stack(ax, mx, my, mw, mh, "Formulation\nPFN", ink)
    _arrow(ax, mx + mw / 2, my - 0.8, mx + mw / 2, my - 5.0)
    _bar_glyph(ax, mx + 1.0, my - 14.3, mw - 2.0, 8.5, COL["full"])
    _t(ax, mx + mw / 2, my - 15.6, "predictive\ndistribution\nper query", ha="center", va="top", linespacing=0.95)
    _t(ax, 4, Y(61.0), "Row token = descriptors + metadata", fontweight="bold")
    _token_strip(ax, 4, Y(70.5), [("descriptors\n$x_1 \\ldots x_d$", 15, "#E3E3E3"),
                                  ("target-\nstudy flag", 13, "#CFE3F2"), ("study\ncode", 10, "#CFE3F2"),
                                  ("$y$", 6, "#BDBDBD")])

    # ---------------- Panel B: longitudinal release ----------------
    panel(fig, 93, 2, "B", "Longitudinal depot release forecasting")
    ftext(fig, 97.2, 7.6, "ReleasePFN · 4.97 M parameters · FFN 768", fontsize=7, color=grey)
    sp = r_splits()[LODGO][fig1_example_curve()]
    ds = r_dataset()
    r2i = {int(r): i for i, r in enumerate(ds.row_id)}
    src = np.array([r2i[r] for r in sp["src_row_ids"]])
    sup = np.array([r2i[r] for r in sp["target_support_row_ids"]])
    qry = np.array([r2i[r] for r in sp["target_query_row_ids"]])
    _t(ax, 95, Y(15), "Source curves", fontweight="bold", va="top")
    _t(ax, 95, Y(18.6), "other drug–polymer groups", va="top", color=grey)
    _t(ax, 131, Y(15), "Target curve", fontweight="bold", va="top")
    _t(ax, 131, Y(18.6), "held-out group", va="top", color=grey)
    a1 = axmm(fig, 98, 25.0, 23, 19)
    for cid in pd.unique(ds.curve_id[src]):
        rr = src[ds.curve_id[src] == cid]
        o = np.argsort(ds.time_days[rr])
        a1.plot(ds.time_days[rr][o], ds.release_frac[rr][o], color="#A6A6A6", lw=0.6)
    a2 = axmm(fig, 131, 25.0, 26, 19)
    t3 = ds.time_days[sup].max()
    tmax = max(ds.time_days[qry].max(), ds.time_days[src].max()) * 1.08
    a2.axvspan(t3, tmax, color="#F2F2F2", zorder=0, lw=0)
    a2.axvline(t3, color=ink, ls="--", lw=0.6)
    a2.plot(ds.time_days[qry], ds.release_frac[qry], "o", mfc="white", mec=ink, ms=2.4, mew=0.6)
    a2.plot(ds.time_days[sup], ds.release_frac[sup], "*", color=ink, ms=5.5, mew=0)
    for a in (a1, a2):
        a.set_xscale("function", functions=(np.log1p, np.expm1))
        a.set_ylim(-0.03, 1.08)
        a.set_xlim(0, tmax)
        a.set_xticks([])
        a.set_yticks([0, 1])
        a.tick_params(labelsize=7, length=1.8, pad=1)
        a.set_xlabel("time (log scale)", fontsize=7, labelpad=1.5)
    a1.set_ylabel("released", fontsize=7, labelpad=0.5)
    a2.annotate("$K_{\\mathrm{early}}$ = 3", (t3, 1.04), xytext=(2.0, 0.0), textcoords="offset points",
                fontsize=7, ha="left", va="top")
    a2.text(0.97, 0.05, "forecast", fontsize=7, ha="right", va="bottom", color=grey, transform=a2.transAxes)
    _plus(ax, 126.0, Y(34.5))
    mx2, mw2 = 162.0, 16.0
    my2 = Y(34.5) - (2.4 + (mh - 2.4) / 2)
    _arrow(ax, 158.2, Y(34.5), mx2 - 0.2, Y(34.5))
    _layer_stack(ax, mx2, my2, mw2, mh, "Release\nPFN", ink)
    _arrow(ax, mx2 + mw2 / 2, my2 - 0.8, mx2 + mw2 / 2, Y(47.4))
    _rbox(ax, 159.0, Y(55.6), 19.5, 8.0, fc="#FBE3D6", ec=COL["full"], lw=0.7, r=1.0)
    _t(ax, 168.75, Y(51.6), "bounded [0, 1]\nisotonic PAVA", ha="center", linespacing=1.0)
    _t(ax, 97, Y(61.0), "Row token = descriptors + time + metadata", fontweight="bold")
    _token_strip(ax, 97, Y(70.5), [("descriptors\n$x_1 \\ldots x_d$", 15, "#E3E3E3"), ("log1p($t$)", 11.5, "#E3E3E3"),
                                   ("target-\ncurve flag", 12.5, "#CFE3F2"), ("target-\ngroup flag", 12.5, "#CFE3F2"),
                                   ("curve\ncode", 9, "#CFE3F2"), ("$y$", 5.5, "#BDBDBD")])

    # ---------------- Panel C: backbone + factorial ----------------
    panel(fig, 2, 76, "C", "Shared backbone design (two independently pretrained networks)")
    # cell tokens
    gx, gy, cs0 = 4.0, 16.0, 3.0
    _t(ax, gx, 48.8, "Cell tokens", fontweight="bold")
    _t(ax, gx, 45.2, "rows × columns", color=grey)
    _grid(ax, gx, gy, 5, 8, cs0, cs0, [ctx_fc] * 5 + ["white"] * 3, last_fc=[y_fc] * 5 + ["white"] * 3,
          ec="#9E9E9E", lw=0.4)
    ax.plot([gx + 15.6] * 2, [gy + 9.2, gy + 24.0], color=ink, lw=0.6)
    ax.plot([gx + 15.6] * 2, [gy, gy + 8.8], color=ink, lw=0.6)
    _t(ax, gx + 16.3, gy + 16.5, "context", rotation=90, ha="left")
    _t(ax, gx + 16.3, gy + 4.5, "query", rotation=90, ha="left")
    _arrow(ax, 23.6, 28.0, 27.8, 28.0)
    # backbone block
    bx0, by0, bw, bh = 28.0, 8.0, 56.0, 44.0
    _rbox(ax, bx0, by0, bw, bh, fc="#F7F7F7", ec="#8C8C8C", lw=0.7, r=2.0, z=1)
    _t(ax, bx0 + 2, 48.8, "Pre-LN residual block × 8", fontweight="bold")
    _t(ax, bx0 + 2, 45.2, "width $d$ = 192 · $H$ = 6 heads", color=grey)
    sub = [("Feature self-attention", "within each row"),
           ("Row attention", "queries see context only"),
           ("Feed-forward (GELU)", "FFN 512 (F) · 768 (R)")]
    sbx, sbw, sbh = bx0 + 2, 30.0, 8.6
    for i, (h1, h2) in enumerate(sub):
        yy = 33.2 - i * 11.2
        _rbox(ax, sbx, yy, sbw, sbh, fc="white", ec="#8C8C8C", lw=0.6, r=1.0, z=3)
        _t(ax, sbx + 1.6, yy + 5.9, h1, fontweight="bold")
        _t(ax, sbx + 1.6, yy + 2.4, h2, color="#444444")
        if i < 2:
            _arrow(ax, sbx + sbw / 2, yy - 0.2, sbx + sbw / 2, yy - 2.4, lw=0.7, ms=5)
    # row-attention mask glyph (rows = queries of attention, columns = keys)
    cs, n_ctx, n_q = 1.55, 5, 3
    nm = n_ctx + n_q
    mxg, myg = 66.0, 22.0 + sbh / 2 - nm * cs / 2
    for r in range(nm):
        for c in range(nm):
            allowed = c < n_ctx
            ax.add_patch(Rectangle((mxg + c * cs, myg + (nm - 1 - r) * cs), cs, cs,
                                   fc=(COL["shift"] if allowed else "white"), ec="#BFBFBF", lw=0.3, zorder=4,
                                   alpha=0.85 if allowed else 1))
    mcx = mxg + nm * cs / 2
    ax.plot([sbx + sbw, mxg - 0.4], [22.0 + sbh / 2] * 2, color="#8C8C8C", lw=0.5, zorder=3)
    _t(ax, mcx, myg + nm * cs + 0.8, "row-attention\nmask", ha="center", va="bottom", linespacing=1.0)
    _t(ax, mcx, myg - 0.9, "context keys only", ha="center", va="top", color="#444444")
    _t(ax, mcx, myg - 4.4, "no query→query", ha="center", va="top", color="#444444")
    # distributional head
    _arrow(ax, bx0 + bw + 0.6, 28.0, bx0 + bw + 4.4, 28.0)
    hx = bx0 + bw + 5.0
    _t(ax, hx, 48.8, "Output head", fontweight="bold")
    _t(ax, hx, 45.2, "100-bin bar distribution", color=grey)
    _t(ax, hx, 41.6, "half-normal tails", color=grey)
    _bar_glyph(ax, hx, 24.0, 23.0, 12.0, COL["full"])
    _t(ax, hx + 11.5, 21.8, "$p(y \\mid x, \\mathrm{context})$", ha="center", va="top")

    # paired factorial
    fx = 117.0
    _t(ax, fx, 58.8, "Paired 2 × 2 synthetic-prior factorial", size=7.5, fontweight="bold", va="top")
    cwf, chf = 25.0, 13.0
    c0x, r0y = 128.0, 21.5
    _t(ax, c0x + cwf, 53.2, "Factor B · between-group shift bundle", ha="center")
    _t(ax, c0x + cwf / 2, 49.6, "off", ha="center", color="#444444")
    _t(ax, c0x + 1.5 * cwf, 49.6, "on", ha="center", color="#444444")
    _t(ax, fx + 3.4, r0y + chf, "Factor A · structural bundle", ha="center", rotation=90)
    _t(ax, c0x - 1.6, r0y + 1.5 * chf, "off", ha="right", color="#444444")
    _t(ax, c0x - 1.6, r0y + 0.5 * chf, "on", ha="right", color="#444444")
    cells = {(0, 0): ("generic", "generic", "generic"),
             (1, 0): ("mixture_only", "mixture only", "kinetics only"),
             (0, 1): ("batch_only", "batch only", "assay-shift only"),
             (1, 1): ("full", "full", "full")}
    for (a, b), (arm, fname, rname) in cells.items():
        x = c0x + b * cwf
        y = r0y + (1 - a) * chf
        col = ARM_COLOR[arm]
        ax.add_patch(Rectangle((x, y), cwf, chf, fc=matplotlib.colors.to_rgba(col, 0.13), ec="white", lw=1.2,
                               zorder=2))
        ax.add_patch(Rectangle((x + 0.6, y + chf - 2.2), cwf - 1.2, 1.6, fc=col, ec="none", zorder=3))
        _t(ax, x + 1.6, y + chf - 5.4, f"F  {fname}")
        _t(ax, x + 1.6, y + chf - 9.4, f"R  {rname}")
    notes = ["F = FormulationPFN arm · R = ReleasePFN arm",
             "A: mixture (F) / release-kinetics (R) families",
             "B: batch (F) / assay (R) shifts"]
    for i, s in enumerate(notes):
        _t(ax, fx, 17.6 - 3.5 * i, s, va="top", color=ink if i == 0 else "#444444")
    return fig


# ======================================================================================
# FIGURE 2 - cross-modality factorial ablation
# ======================================================================================
def fig2():
    H = 178.0
    fig = new_fig(H)
    t1 = table1()

    # ---------- A: static factorial K curves ----------
    panel(fig, 2, 2, "A", "FormulationPFN · factorial arms")
    ax = axmm(fig, 14, 12, 71, 56)
    arms = ["generic", "mixture_only", "batch_only", "full"]
    offs = np.linspace(-0.27, 0.27, 4)
    ends = {}
    for arm, dx in zip(arms, offs):
        k, m, lo, hi = t1_series(arm)
        errbar(ax, k + dx, m, lo, hi, ARM_COLOR[arm])
        ends[arm] = m[-1]
    ax.plot([-0.6, 10.4], [1.0, 1.0], color=COL["ink"], ls=(0, (4, 2)), lw=0.7, zorder=1)
    lab_items = [(f"{ARM_F[a]} {ends[a]:.3f}", ends[a], ARM_COLOR[a]) for a in arms]
    lab_items.append(("dummy median 1.000", 1.0, COL["ink"]))
    ys = repel([v for _, v, _ in lab_items], 0.062)
    for (txt, _, color), y in zip(lab_items, ys):
        ax.text(10.6, y, txt, fontsize=7, va="center", ha="left", color=color)
    ax.set_xlim(-0.6, 15.8)
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.spines["bottom"].set_bounds(-0.6, 10.4)
    ax.set_ylim(0.66, 1.75)
    ax.set_xlabel("Labelled target formulations, $K$")
    ax.set_ylabel("Relative MAE (vs dummy median)")
    n_pub = int(t1[(t1.run_name == "full") & (t1.k == 10)].rel_mae_vs_dummy_n_studies.iat[0])
    n_fold = int(t1[(t1.run_name == "full") & (t1.k == 10)].n_folds.iat[0])
    audit("FormulationPFN K=10 publications", n_pub, 78, 0)
    ax.text(0.99, 0.98, f"{n_fold} folds · {n_pub} publications per $K$\n95% cluster-bootstrap CIs",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#444444")
    for arm, exp in [("generic", 1.0016), ("mixture_only", 0.9762), ("batch_only", 0.7745), ("full", 0.7849)]:
        audit(f"static K=10 {arm}", ends[arm], exp)

    # ---------- B: per-endpoint forest of K=10 main effects on MAE ----------
    panel(fig, 93, 2, "B", "FormulationPFN · paired $K$ = 10 main effects on MAE")
    f = pd.read_csv(TAB_F / "table2_rq2_factorial_ablation.csv")
    f = f[(f.k == 10) & (f.metric == "mae") & (f.analysis == "contrast")]
    ax = axmm(fig, 131, 17, 45, 51)
    eff = {"batch_shift_main_effect": (COL["shift"], -0.19, "shift bundle (B)"),
           "mixture_main_effect": (COL["struct"], +0.19, "structural bundle (A)")}
    counts = {}
    for term, (color, dy, _) in eff.items():
        d = f[f.term == term].set_index("task_name").loc[TASKS]
        pct = 100 * d.diff_mean / d.mean_b
        lo, hi = 100 * d.diff_ci_low / d.mean_b, 100 * d.diff_ci_high / d.mean_b
        sig = d.p_adj_bh < 0.05
        ypos = np.arange(len(TASKS)) + dy
        ax.hlines(ypos, lo, hi, color=color, lw=0.8, zorder=2)
        ax.scatter(pct[sig], ypos[sig.to_numpy()], s=13, marker="o", fc=color, ec=color, lw=0.8, zorder=3)
        ax.scatter(pct[~sig], ypos[~sig.to_numpy()], s=13, marker="o", fc="white", ec=color, lw=0.8, zorder=3)
        counts[term] = (int((d.diff_mean < 0).sum()), int(sig.sum()))
    audit("static shift main effect negative endpoints", counts["batch_shift_main_effect"][0], 9, 0)
    audit("static shift main effect BH q<0.05", counts["batch_shift_main_effect"][1], 5, 0)
    audit("static mixture main effect negative endpoints", counts["mixture_main_effect"][0], 1, 0)
    audit("static mixture main effect BH q<0.05", counts["mixture_main_effect"][1], 0, 0)
    ax.axvline(0, color=COL["ink"], lw=0.6, zorder=1)
    ax.set_yticks(range(len(TASKS)))
    ax.set_yticklabels([TASK_LABEL[t] for t in TASKS])
    ax.set_ylim(len(TASKS) - 0.45, -0.55)
    ax.set_xlabel("Main effect on MAE (% of factor-off MAE)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color="#EEEEEE", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    s_neg, s_sig = counts["batch_shift_main_effect"]
    m_neg, m_sig = counts["mixture_main_effect"]
    ftext(fig, 131, 9.0, f"shift bundle: {s_neg}/9 < 0 · {s_sig}/9 BH $q$ < 0.05", fontsize=7, color=COL["shift"])
    ftext(fig, 131, 12.4, f"structural bundle: {m_neg}/9 < 0 · {m_sig}/9 BH $q$ < 0.05", fontsize=7,
          color=COL["struct"])
    h = [Line2D([], [], marker="o", ls="", mfc="#555555", mec="#555555", ms=3.6, label="BH $q$ < 0.05"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="#555555", ms=3.6, label="n.s.")]
    ax.legend(handles=h, loc="lower left", fontsize=7, handletextpad=0.2, borderaxespad=0.3, ncol=1)

    # ---------- C: release factorial K curves + K=5 contrast forest ----------
    panel(fig, 2, 88, "C", "ReleasePFN · factorial arms (LODGO)")
    ax = axmm(fig, 14, 98, 71, 40)
    rarms = ["generic", "kinetics_only", "assay_shift_only", "full"]
    offs = np.linspace(-0.16, 0.16, 4)
    ends = {}
    for arm, dx in zip(rarms, offs):
        k, m, lo, hi = r_series(LODGO, RT[arm])
        errbar(ax, k + dx, m, lo, hi, ARM_COLOR[arm])
        ends[arm] = m[-1]
    ys = repel([ends[a] for a in rarms], 0.0145)
    for arm, y in zip(rarms, ys):
        ax.text(5.35, y, f"{ARM_R[arm]} {ends[arm]:.3f}", fontsize=7, va="center", ha="left", color=ARM_COLOR[arm])
    ax.set_xlim(-0.35, 8.3)
    ax.spines["bottom"].set_bounds(-0.35, 5.25)
    ax.set_xticks([0, 1, 2, 3, 5])
    ax.set_xlabel("Revealed early timepoints, $K_{\\mathrm{early}}$")
    ax.set_ylabel("Group-macro MAE\n(bounded PAVA)")
    ax.text(0.99, 0.99, "34 groups · 95% group-bootstrap CIs\ntraining seed 20261202",
            transform=ax.transAxes, ha="right", va="top", fontsize=7, color="#444444")
    for arm, exp in [("generic", 0.2323), ("kinetics_only", 0.2862), ("assay_shift_only", 0.1856), ("full", 0.2058)]:
        audit(f"release LODGO K=5 {arm}", ends[arm], exp)
    fx = r_factorial()
    fx = fx[(fx.regime == LODGO) & (fx.k_early == 5) & (fx.curve_variant == "pava_mono") & (fx.metric == "mae")]
    axf = axmm(fig, 37, 148, 24, 18)
    rows = [("assay_shift_main", "shift bundle (B)", COL["shift"]),
            ("kinetics_main", "kinetics bundle (A)", COL["struct"])]
    for i, (c, lab, color) in enumerate(rows):
        r = fx[fx.contrast == c].iloc[0]
        axf.plot([r.ci95_low, r.ci95_high], [i, i], color=color, lw=0.9)
        axf.plot(r.estimate, i, "o", color=color, ms=3.8)
        btr = matplotlib.transforms.blended_transform_factory(axf.transAxes, axf.transData)
        axf.text(1.04, i - 0.2, signed(r.estimate), fontsize=7, va="center", ha="left", color=color, transform=btr)
        axf.text(1.04, i + 0.2, f"nominal $p$ = {sci(r.wilcoxon_pvalue)}", fontsize=7, va="center", ha="left",
                 color=color, transform=btr)
        if c == "assay_shift_main":
            audit("release assay_shift_main K=5", r.estimate, -0.0636)
            audit("release assay_shift_main p", r.wilcoxon_pvalue, 2.765e-7, 5e-9)
        else:
            audit("release kinetics_main K=5", r.estimate, 0.0370)
            audit("release kinetics_main p", r.wilcoxon_pvalue, 0.0313, 5e-5)
    axf.axvline(0, color=COL["ink"], lw=0.6)
    axf.set_yticks([0, 1])
    axf.set_yticklabels([r[1] for r in rows])
    for tl, r in zip(axf.get_yticklabels(), rows):
        tl.set_color(r[2])
    axf.tick_params(axis="y", length=0)
    axf.set_ylim(1.5, -0.5)
    axf.set_xlim(-0.11, 0.07)
    axf.set_xticks([-0.1, -0.05, 0, 0.05])
    axf.set_xticklabels(["−0.1", "−0.05", "0", "0.05"])
    axf.set_xlabel("Main effect on MAE at $K_{\\mathrm{early}}$ = 5")
    axf.spines["left"].set_visible(False)

    # ---------- D: physical regularisation trade-off + t > 120 d ----------
    panel(fig, 93, 88, "D", "ReleasePFN · physical regularisation (LODGO, $K_{\\mathrm{early}}$ = 5)")
    pw = pd.read_csv(TAB_R / "table_pointwise_pava_and_horizon_sensitivity.csv")
    pw = pw[(pw.regime == LODGO) & (pw.k_early == 5)].set_index("model_tag")
    n_pts = len(r_pointwise(RT["full"]).query("regime == @LODGO and k_early == 5"))
    audit("release K=5 LODGO query points", n_pts, 2693, 0)
    order = ["generic", "kinetics_only", "assay_shift_only", "full"]
    metrics = [("raw_gt_1_frac", f"Raw predictions > 1.0 (% of {n_pts:,} points)", 98),
               ("raw_mono_viol_pair_frac", "Raw adjacent monotonicity violations (%)", 124)]
    for key, title, ytop in metrics:
        a = axmm(fig, 122, ytop, 40, 15)
        vals = [100 * pw.loc[RT[o], key] for o in order]
        a.barh(range(4), vals, color=[ARM_COLOR[o] for o in order], height=0.68, zorder=2)
        for i, v in enumerate(vals):
            a.text(v + 0.25, i, f"{v:.2f}%", va="center", ha="left", fontsize=7)
        a.set_yticks(range(4))
        a.set_yticklabels([ARM_R[o] for o in order])
        a.set_ylim(3.6, -0.6)
        a.set_xlim(0, 12.5)
        a.tick_params(axis="y", length=0)
        ftext(fig, 97.2, ytop - 5.0, title, fontsize=7, fontweight="bold")
        if key == "raw_gt_1_frac":
            audit("overshoot assay_shift_only", vals[2], 10.10, 0.006)
            audit("overshoot full", vals[3], 0.82, 0.006)
        else:
            audit("mono viol assay_shift_only", vals[2], 0.91, 0.006)
            audit("mono viol full", vals[3], 4.93, 0.006)
    # long-horizon case study
    full_pw = r_pointwise(RT["full"])
    late = full_pw[(full_pw.regime == LODGO) & (full_pw.k_early == 5) & (full_pw.time_days > 120)]
    groups = late.target_group_id.unique()
    assert len(groups) == 1
    a = axmm(fig, 122, 154, 40, 15)
    case = [("assay_shift_only", "assay-shift only"), ("full", "full")]
    for i, (arm, lab) in enumerate(case):
        raw, pav = pw.loc[RT[arm], "mae_raw_gt_120d"], pw.loc[RT[arm], "mae_pava_gt_120d"]
        a.barh(i - 0.21, raw, height=0.38, color="white", ec=ARM_COLOR[arm], lw=0.8, hatch="//////", zorder=2)
        a.barh(i + 0.21, pav, height=0.38, color=ARM_COLOR[arm], zorder=2)
        a.text(raw + 0.008, i - 0.21, f"{raw:.4f}", va="center", fontsize=7)
        a.text(pav + 0.008, i + 0.21, f"{pav:.4f}", va="center", fontsize=7)
        if arm == "full":
            audit("t>120 full PAVA", pav, 0.1114)
        else:
            audit("t>120 assay PAVA", pav, 0.2160)
            audit("t>120 assay raw", raw, 0.4020)
    a.set_yticks([0, 1])
    a.set_yticklabels([c[1] for c in case])
    a.set_ylim(1.62, -0.62)
    a.set_xlim(0, 0.52)
    a.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    a.tick_params(axis="y", length=0)
    a.set_xlabel("MAE beyond 120 d")
    hr = [Patch(fc="white", ec="#555555", lw=0.8, hatch="//////", label="raw"),
          Patch(fc="#555555", label="bounded PAVA")]
    a.legend(handles=hr, loc="lower right", fontsize=7, handlelength=1.4, borderaxespad=0.1)
    ftext(fig, 97.2, 147.8, f"$t$ > 120 d case · {groups[0]} ({late.target_curve_id.nunique()} curves, "
          f"{len(late)} points, 1 group)", fontsize=7, fontweight="bold")
    return fig


# ======================================================================================
# FIGURE 3 - static transfer, baselines and mechanism
# ======================================================================================
def fig3():
    H = 160.0
    fig = new_fig(H)
    st = static_k10_stats()

    # ---------- A: K curves, 7 representative models ----------
    panel(fig, 2, 2, "A", "FormulationPFN vs representative baselines")
    ax = axmm(fig, 14, 12, 72, 58)
    series = [("batch_only", "FormulationPFN batch only", COL["shift"], "o", "-"),
              ("full", "FormulationPFN full (seed 42)", COL["full"], "o", "-"),
              ("ensemble3", "full, 3-seed ensemble", COL["multi"], "D", "-"),
              ("ResidualCatBoost", "ResidualCatBoost", COL["rcat"], "s", "--"),
              ("ResidualRidge", "ResidualRidge", COL["rridge"], "^", "--"),
              ("TabICLv2", "TabICLv2", COL["tabicl"], "v", "--")]
    offs = np.linspace(-0.33, 0.33, len(series))
    for (run, lab, color, mk, ls), dx in zip(series, offs):
        k, m, lo, hi = ensemble_k_curve() if run == "ensemble3" else t1_series(run)
        errbar(ax, k + dx, m, lo, hi, color, marker=mk, ls=ls, label=lab, ms=3.2, lw=1.0)
    ax.axhline(1.0, color=COL["ink"], ls=(0, (4, 2)), lw=0.7, zorder=1)
    ax.text(7.6, 1.012, "dummy median", fontsize=7, ha="center", va="bottom")
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_xlim(-0.7, 10.7)
    ax.set_ylim(0.62, 1.95)
    ax.set_xlabel("Labelled target formulations, $K$")
    ax.set_ylabel("Relative MAE (vs dummy median)")
    ax.legend(loc="upper right", fontsize=7, ncol=1, handlelength=2.2)
    audit("ensemble K=10 rel MAE", ensemble_k_curve()[1][-1], 0.7983)
    audit("ensemble K=10 rel MAE vs table S7", ensemble_k_curve()[1][-1],
          s7_row("seed_stability_and_ensemble", "matched_30k_ensemble").estimate, 1e-6)

    # ---------- B: accuracy vs within-study ranking ----------
    panel(fig, 95, 2, "B", "$K$ = 10 accuracy vs within-study ranking")
    ax = axmm(fig, 108, 12, 68, 58)
    rel, rho = st["rel"], st["rho"]
    audit("constant X_qry folds", st["n_const"], 115, 0)
    pts = [("ResidualCatBoost", COL["rcat"], "s", "ResidualCatBoost\n(scalar offset)", (6, -8), "left", "center"),
           ("ResidualRidge", COL["rridge"], "^", "ResidualRidge\n(shrunk linear slope)", (6, 0), "left", "center"),
           ("TabICLv2", COL["tabicl"], "v", "TabICLv2", (0, 5), "center", "bottom"),
           ("batch_only", COL["shift"], "o", "batch only", (0, 5), "center", "bottom"),
           ("ensemble3", COL["multi"], "D", "full, 3-seed\nensemble", (6, 3), "left", "center")]
    expected = {"ResidualCatBoost": (0.7809, 0.1059), "ResidualRidge": (0.8151, 0.2854),
                "TabICLv2": (0.8980, 0.2582), "batch_only": (0.7745, 0.2469), "ensemble3": (0.7983, 0.2296)}
    for run, color, mk, lab, off, ha, va in pts:
        x, y = rel[run][0], rho[run][0]
        audit(f"{run} K=10 rel MAE", x, expected[run][0])
        audit(f"{run} matched rho", y, expected[run][1])
        ax.plot(x, y, marker=mk, color=color, ms=5.2, ls="", zorder=4, mec="white" if mk != "^" else color, mew=0.4)
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=7, ha=ha, va=va,
                    color=color if color != OI["black"] else COL["ink"], linespacing=1.0)
    seeds = [("full", "42"), ("seed43", "43"), ("seed44", "44")]
    sx = [rel[s][0] for s, _ in seeds]
    sy = [rho[s][0] for s, _ in seeds]
    for (s, n), exp in zip(seeds, [(0.7849, 0.1790), (0.8023, 0.1727), (0.8427, 0.2124)]):
        audit(f"full seed {n} rel", rel[s][0], exp[0])
        audit(f"full seed {n} rho", rho[s][0], exp[1])
    ax.plot(sx, sy, color=COL["full"], lw=0.6, ls=":", zorder=2)
    ax.plot(sx, sy, "o", mfc="white", mec=COL["full"], ms=4.2, mew=0.9, zorder=3)
    for x, y, (_, n) in zip(sx, sy, seeds):
        ax.annotate(n, (x, y), xytext=(0, -7.5), textcoords="offset points", fontsize=7, ha="center",
                    color=COL["full"])
    ax.annotate("single-seed full\n(seeds 42, 43, 44)", (sx[2], sy[2]), xytext=(4, 7), textcoords="offset points",
                fontsize=7, ha="left", color=COL["full"])
    ax.set_xlim(0.755, 0.925)
    ax.set_ylim(0.075, 0.315)
    ax.set_xlabel("Relative MAE at $K$ = 10 (lower is better)")
    ax.set_ylabel(f"Within-study Spearman ρ\n({st['n_finite']['full']} varied-query folds)")
    ax.annotate("", xy=(0.762, 0.306), xytext=(0.785, 0.284),
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=0.7, mutation_scale=6))
    ax.text(0.7855, 0.281, "better", fontsize=7, color="#777777", va="top", ha="center")

    # ---------- C: metadata masking ----------
    panel(fig, 2, 86, "C", "Metadata masking at $K$ = 10")
    ax = axmm(fig, 44, 98, 38, 34)
    mk_rows = [("full_target_flag", "full · target-study flag", COL["full"], 0.1949),
               ("full_study_code", "full · study code", COL["full"], 0.0015),
               ("batch_only_target_flag", "batch only · target-study flag", COL["shift"], 0.1779),
               ("batch_only_study_code", "batch only · study code", COL["shift"], 0.0047)]
    for i, (series_, lab, color, exp) in enumerate(mk_rows):
        r = s7_row("metadata_masking", series_)
        audit(f"mask {series_}", r.diff_mean, exp)
        ax.barh(i, r.diff_mean, color=color if "target" in series_ else "white", ec=color, lw=0.8, height=0.62,
                zorder=2)
        ax.plot([r.diff_ci_low, r.diff_ci_high], [i, i], color=COL["ink"], lw=0.7, zorder=3)
        ax.text(max(r.diff_ci_high, r.diff_mean) + 0.008, i, f"{signed(r.diff_mean)}\nBH $q$ = {sci(r.p_adj_bh)}",
                va="center", fontsize=7, linespacing=0.95)
    ax.axvline(0, color=COL["ink"], lw=0.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels([m[1] for m in mk_rows])
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(-0.01, 0.42)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Δ relative MAE when masked")

    # ---------- D: latency ----------
    panel(fig, 95, 86, "D", "Pooled $K$ = 10 fold latency (median)")
    lat, dev = st["lat"], st["dev"]
    models = [("full", "FormulationPFN full"), ("TabICLv2", "TabICLv2"), ("XGBoost", "XGBoost"),
              ("CatBoost", "CatBoost"), ("LightGBM", "LightGBM"), ("Ridge", "Ridge")]
    ax = axmm(fig, 128, 98, 40, 40)
    for i, (run, lab) in enumerate(models):
        p, t = lat.loc[run, "predict_seconds"], lat.loc[run, "total_seconds"]
        color = COL["full"] if run == "full" else (COL["tabicl"] if run == "TabICLv2" else "#8C8C8C")
        ax.barh(i - 0.19, p, height=0.36, color=color, zorder=2)
        ax.barh(i + 0.19, t, height=0.36, color="white", ec=color, lw=0.8, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 30)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([f"{lab} ({'GPU' if dev[run] == 'cuda' else 'CPU'})" for run, lab in models])
    ax.set_ylim(len(models) - 0.45, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Seconds per fold (log scale)")
    rp = lat.loc["TabICLv2", "predict_seconds"] / lat.loc["full", "predict_seconds"]
    rt = lat.loc["TabICLv2", "total_seconds"] / lat.loc["full", "total_seconds"]
    audit("latency full predict", lat.loc["full", "predict_seconds"], 0.02654, 1e-5)
    audit("latency TabICLv2 predict", lat.loc["TabICLv2", "predict_seconds"], 0.56694, 1e-5)
    audit("latency full total", lat.loc["full", "total_seconds"], 0.02744, 1e-5)
    audit("latency TabICLv2 total", lat.loc["TabICLv2", "total_seconds"], 1.26168, 1e-5)
    audit("latency ratio predict", rp, 21.36, 0.006)
    audit("latency ratio total", rt, 45.98, 0.006)
    for i, run in enumerate(["full", "TabICLv2"]):
        p, t = lat.loc[run, "predict_seconds"], lat.loc[run, "total_seconds"]
        ax.text(t * 1.35, i + 0.19, f"{t:.4f} s", va="center", fontsize=7)
        ax.text(p * 1.35, i - 0.19, f"{p:.4f} s", va="center", fontsize=7)
    h = [Patch(fc="#8C8C8C", ec="#8C8C8C", label="predict only"),
         Patch(fc="white", ec="#8C8C8C", lw=0.8, label="fit + predict")]
    ax.legend(handles=h, loc="lower right", fontsize=7, handlelength=1.2)
    ftext(fig, 98, 148.5, "TabICLv2 / FormulationPFN median latency:", fontsize=7, fontweight="bold")
    ftext(fig, 98, 152.2, f"{rp:.2f}× (predict) · {rt:.2f}× (fit + predict)", fontsize=7)
    ftext(fig, 98, 155.9, f"{st['n_folds']} folds · PFN and TabICLv2 on GPU, others on CPU", fontsize=7,
          color="#444444")
    return fig


# ======================================================================================
# FIGURE 4 - release trajectories and K=2 crossover
# ======================================================================================
REL_SERIES = [("assay_shift_only", "assay-shift only", COL["shift"], "o", "-"),
              ("full", "full", COL["full"], "o", "-"),
              ("bag8", "full, 8-bag", COL["multi"], "D", "-"),
              ("mechanistic_fit", "Weibull fit", COL["weibull"], "s", "--"),
              ("xgboost", "XGBoost (matched)", COL["xgb"], "d", "--"),
              ("ridge", "Ridge (matched)", COL["ridge"], "v", "--"),
              ("lightgbm_all_source", "LightGBM (all-source)", COL["lgbm"], "P", ":")]


def fig4():
    H = 214.0
    fig = new_fig(H)

    # ---------- A: LODGO + LOFO MAE vs K_early ----------
    panel(fig, 2, 2, "A", "ReleasePFN vs baselines across revealed early timepoints")
    offs = np.linspace(-0.24, 0.24, len(REL_SERIES))
    axes = []
    for j, (regime, name) in enumerate([(LODGO, "LODGO (held-out drug–polymer group)"),
                                        (LOFO, "LOFO (held-out formulation)")]):
        ax = axmm(fig, 14 + j * 59, 14, 50, 48)
        axes.append(ax)
        for (tag, lab, color, mk, ls), dx in zip(REL_SERIES, offs):
            k, m, lo, hi = r_series(regime, RT.get(tag, tag))
            errbar(ax, k + dx, m, lo, hi, color, marker=mk, ls=ls, label=lab if j == 0 else None, ms=3.0,
                   lw=0.95)
        ax.set_xticks([0, 1, 2, 3, 5])
        ax.set_xlim(-0.45, 5.45)
        ax.set_ylim(0.05, 0.39)
        ax.set_xlabel("Revealed early timepoints, $K_{\\mathrm{early}}$")
        ax.set_title(name, fontsize=7, loc="left", pad=2)
        if j == 0:
            ax.set_ylabel("Group-macro MAE (bounded PAVA)")
    audit("LODGO K=5 Weibull", r_value(LODGO, "mechanistic_fit", 5)[0], 0.1519)
    audit("LODGO K=5 LightGBM all-source", r_value(LODGO, "lightgbm_all_source", 5)[0], 0.1188)
    audit("LODGO K=5 bag8", r_value(LODGO, RT["bag8"], 5)[0], 0.1948)
    audit("LODGO K=0 XGBoost", r_value(LODGO, "xgboost", 0)[0], 0.2256)
    audit("LODGO K=0 assay", r_value(LODGO, RT["assay_shift_only"], 0)[0], 0.2608)
    h, l = axes[0].get_legend_handles_labels()
    leg = fig.legend(h, l, loc="upper left", bbox_to_anchor=(133 / FIG_W, 1 - 16 / H), fontsize=7,
                     handlelength=2.4, title=None)
    ftext(fig, 134, 13, "ReleasePFN (solid) · baselines (dashed)", fontsize=7, color="#444444")
    ftext(fig, 134, 52, "95% group-bootstrap CIs\nmatched = same packed source\ncontext as ReleasePFN\nall-source baseline: dotted",
          fontsize=7, color="#444444", linespacing=1.0)

    # ---------- B: K=2 crossover waterfall ----------
    panel(fig, 2, 72, "B", "LODGO $K_{\\mathrm{early}}$ = 2 crossover vs Weibull")
    x = pd.read_csv(TAB_R / "table_lodgo_k2_group_crossover.csv").sort_values("delta_mae_assay_vs_mech")
    x = x.reset_index(drop=True)
    # fallback splits -> groups, recomputed from per-curve predictions
    mech, mean = r_curve_preds("mech"), r_curve_preds("mean")
    sel = lambda d: d[(d.regime == LODGO) & (d.k_early == 2) & (d.curve_variant == "raw")].set_index("split_idx")
    mm_, mc_ = sel(mech), sel(mean)
    fb = mm_.index[np.isclose(mm_.mae, mc_.loc[mm_.index, "mae"])]
    audit("Weibull fallback splits", len(fb), 4, 0)
    assert tuple(sorted(fb)) == FALLBACK_SPLITS
    fb_groups = mm_.loc[fb, "target_group_id"].value_counts().to_dict()
    assay = r_curve_preds("assay")
    a2 = assay[(assay.regime == LODGO) & (assay.k_early == 2) & (assay.curve_variant == "pava_mono")].set_index(
        "split_idx")
    m2 = mech[(mech.regime == LODGO) & (mech.k_early == 2) & (mech.curve_variant == "pava_mono")].set_index("split_idx")
    j = a2[["target_group_id", "mae"]].join(m2[["mae"]], rsuffix="_m")
    j["d"] = j.mae - j.mae_m
    d_all = j.groupby("target_group_id").d.mean().mean()
    d_ex = j.drop(index=list(FALLBACK_SPLITS)).groupby("target_group_id").d.mean().mean()
    wins = int((x.delta_mae_assay_vs_mech < 0).sum())
    ps = pd.read_csv(RES_R / "final_stats" / "paired_stats_vs_baselines.csv")
    p2 = ps[(ps.regime == LODGO) & (ps.k_early == 2) & (ps.curve_variant == "pava_mono") & (ps.metric == "mae") &
            (ps.model_tag == RT["assay_shift_only"]) & (ps.baseline_tag == "mechanistic_fit")].iloc[0]
    audit("K=2 crossover mean delta", d_all, -0.1014)
    audit("K=2 crossover table mean delta", x.delta_mae_assay_vs_mech.mean(), -0.1014)
    audit("K=2 crossover excl fallbacks", d_ex, -0.0979)
    audit("K=2 crossover wins", wins, 22, 0)
    audit("K=2 crossover p", p2.wilcoxon_pvalue, 0.0020, 1e-4)
    audit("K=2 assay mean", p2.model_mean, 0.2162)
    audit("K=2 Weibull mean", p2.baseline_mean, 0.3175)
    ax = axmm(fig, 33, 93, 52, 100)
    n = len(x)
    ypos = np.arange(n)
    colors = [COL["shift"] if v < 0 else "#A6A6A6" for v in x.delta_mae_assay_vs_mech]
    ax.barh(ypos, x.delta_mae_assay_vs_mech, color=colors, height=0.72, zorder=2)
    ax.plot(x.mae_xgb - x.mae_mech, ypos, "d", color=COL["xgb"], mec="white", mew=0.3, ms=3.6, zorder=3)
    ax.axvline(0, color=COL["ink"], lw=0.6, zorder=4)
    labels = [g + (" *" if g in fb_groups else "") for g in x.target_group_id]
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_ylim(n - 0.4, -0.6)
    ax.tick_params(axis="y", length=0, pad=1)
    ax.set_xlim(-0.62, 0.42)
    ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2, 0.4])
    ax.set_xlabel("ΔMAE vs Weibull (per group)")
    ax.grid(axis="x", color="#EEEEEE", lw=0.5, zorder=0)
    hb = [Patch(fc=COL["shift"], label="assay-shift only − Weibull (ReleasePFN better)"),
          Patch(fc="#A6A6A6", label="assay-shift only − Weibull (Weibull better)"),
          Line2D([], [], marker="d", ls="", color=COL["xgb"], mec="white", mew=0.3, ms=4.2,
                 label="XGBoost (matched) − Weibull")]
    fig.legend(handles=hb, loc="upper left", bbox_to_anchor=(6 / FIG_W, 1 - 80.5 / H), fontsize=7,
               handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)
    fbtxt = ", ".join(f"{g} ({c})" for g, c in sorted(fb_groups.items(), key=lambda kv: (-kv[1], kv[0])))
    ftext(fig, 6.2, 76.6, f"{wins}/{n} groups favour ReleasePFN · mean Δ = {signed(d_all)} · "
          f"nominal $p$ = {p2.wilcoxon_pvalue:.4f}", fontsize=7)
    ftext(fig, 4, 202.4, f"* Weibull fell back to MeanCurve on {len(FALLBACK_SPLITS)} splits:", fontsize=7,
          color="#444444")
    ftext(fig, 4, 205.9, f"   {fbtxt}", fontsize=7, color="#444444")
    ftext(fig, 4, 209.4, f"   excluding these splits, mean Δ = {signed(d_ex)}", fontsize=7, color="#444444")

    # ---------- C: K=3 trajectories ----------
    panel(fig, 91, 72, "C", "Representative LODGO $K_{\\mathrm{early}}$ = 3 trajectories")
    sel, ncand = trajectory_selection()
    splits = r_splits()[LODGO]
    ds = r_dataset()
    r2i = {int(r): i for i, r in enumerate(ds.row_id)}
    pw_full, pw_assay, pw_bag = r_pointwise(RT["full"]), r_pointwise(RT["assay_shift_only"]), r_pointwise(RT["bag8"])
    mech3 = mech[(mech.regime == LODGO) & (mech.k_early == 3) & (mech.curve_variant == "raw")].set_index("split_idx")
    full3 = r_curve_preds("full")
    full3 = full3[(full3.regime == LODGO) & (full3.k_early == 3) & (full3.curve_variant == "pava_mono")].set_index(
        "split_idx")
    pos = [(101, 88), (141, 88), (101, 141), (141, 141)]
    for (px, py), (_, row) in zip(pos, sel.iterrows()):
        idx = int(row.split_idx)
        sp = splits[idx]
        ax = axmm(fig, px, py, 35, 37)
        sup = np.array([r2i[r] for r in sp["target_support_row_ids"]])
        qry = np.array([r2i[r] for r in sp["target_query_row_ids"]])
        tq, yq = ds.time_days[qry], ds.release_frac[qry]
        t3 = ds.time_days[sup].max()
        get = lambda pw: pw[(pw.regime == LODGO) & (pw.k_early == 3) & (pw.split_idx == idx)].sort_values("time_days")
        pf, pa, pb = get(pw_full), get(pw_assay), get(pw_bag)
        assert np.allclose(pf.time_days.to_numpy(), np.sort(tq))
        dense = np.unique(np.concatenate([np.expm1(np.linspace(0, np.log1p(tq.max() * 1.02), 160)), tq]))
        wd, wq = weibull_fit(sp, dense)
        w_mae = float(np.mean(np.abs(yq - wq)))
        audit(f"Weibull recompute split {idx}", w_mae, mech3.loc[idx, "mae"], 1e-6)
        ax.fill_between(pf.time_days, pf.q05, pf.q95, color=COL["full"], alpha=0.16, lw=0, zorder=1)
        ax.plot(pb.time_days, pb.q05, color=COL["multi"], lw=0.8, ls=(0, (2.5, 1.5)), zorder=2)
        ax.plot(pb.time_days, pb.q95, color=COL["multi"], lw=0.8, ls=(0, (2.5, 1.5)), zorder=2)
        ax.plot(dense, wd, color=COL["weibull"], lw=0.9, ls="--", zorder=3)
        ax.plot(pa.time_days, pa.pred_pava_mono, color=COL["shift"], lw=1.0, zorder=4)
        ax.plot(pf.time_days, pf.pred_pava_mono, color=COL["full"], lw=1.2, zorder=5)
        ax.plot(tq, yq, "o", mfc="white", mec=COL["ink"], ms=2.6, mew=0.6, zorder=6)
        ax.plot(ds.time_days[sup], ds.release_frac[sup], "*", color=COL["ink"], ms=6.5, mew=0, zorder=7)
        ax.axvline(t3, color=COL["ink"], ls=(0, (3, 2)), lw=0.6, zorder=2)
        ax.set_xscale("function", functions=(np.log1p, np.expm1))
        tmax = tq.max()
        ticks = [t for t in (0, 1, 3, 7, 14, 30, 60, 120) if t <= tmax * 1.02]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlim(0, tmax * 1.05)
        ax.set_ylim(-0.02, 1.1)
        ax.set_yticks([0, 0.5, 1.0])
        if px == 101:
            ax.set_ylabel("Fraction released")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Time (days, log1p axis)")
        f_mae = full3.loc[idx, "mae"]
        ax.set_title(f"{row.group} · curve {row.curve}\nMAE: full {f_mae:.3f} · Weibull {w_mae:.3f}", fontsize=7,
                     loc="left", pad=2.5, linespacing=1.1)
    hc = [Line2D([], [], marker="*", ls="", color=COL["ink"], ms=6.5, label="revealed early points"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=COL["ink"], ms=3, label="observed future points"),
          Line2D([], [], color=COL["ink"], ls=(0, (3, 2)), lw=0.7, label="conditioning cutoff"),
          Line2D([], [], color=COL["weibull"], lw=0.9, ls="--", label="Weibull fit"),
          Line2D([], [], color=COL["full"], lw=1.2, label="full · PAVA"),
          Patch(fc=COL["full"], alpha=0.16, label="full · nominal 90% PI (raw)"),
          Line2D([], [], color=COL["multi"], lw=0.8, ls=(0, (2.5, 1.5)), label="full 8-bag · nominal 90% PI"),
          Line2D([], [], color=COL["shift"], lw=1.0, label="assay-shift only · PAVA")]
    fig.legend(handles=hc, loc="upper left", bbox_to_anchor=(99 / FIG_W, 1 - 190 / H), ncol=2, fontsize=7,
               handlelength=2.0, columnspacing=1.2, borderaxespad=0.0)
    return fig


# ======================================================================================
# FIGURE 5 - uncertainty, context scaling, active learning, conformal and dedup audits
# ======================================================================================
def fig5():
    H = 190.0
    fig = new_fig(H)
    t4 = pd.read_csv(TAB_F / "table4_rq4_calibration_and_al.csv")

    # ---------- A: empirical coverage of nominal 90% PIs ----------
    panel(fig, 2, 2, "A", "Static $K$ = 10 coverage of nominal 90% PIs")
    cal = t4[(t4.analysis == "calibration") & (t4.k == 10) & (t4.eval_regime == "study_disjoint")]
    ax = axmm(fig, 40, 14, 46, 60)
    models = [("full", "FormulationPFN full", COL["full"], "o", -0.22),
              ("GP", "GP", COL["gp"], "s", 0.0), ("TabICLv2", "TabICLv2", COL["tabicl"], "v", 0.22)]
    for run, lab, color, mk, dy in models:
        d = cal[cal.run_name == run].set_index("task_name").loc[TASKS]
        y = np.arange(len(TASKS)) + dy
        ax.errorbar(100 * d.coverage_90, y, xerr=[100 * (d.coverage_90 - d.coverage_90_ci95_lo),
                                                  100 * (d.coverage_90_ci95_hi - d.coverage_90)],
                    fmt=mk, color=color, ms=3.2, elinewidth=0.7, capsize=1.2, label=lab, mec=color)
        if run == "full":
            lo_, hi_ = 100 * d.coverage_90.min(), 100 * d.coverage_90.max()
            audit("static full coverage min", lo_, 88.1, 0.06)
            audit("static full coverage max", hi_, 96.7, 0.06)
    ax.axvline(90, color=COL["ink"], ls=(0, (4, 2)), lw=0.7)
    ax.set_yticks(range(len(TASKS)))
    ax.set_yticklabels([TASK_LABEL[t] for t in TASKS])
    ax.set_ylim(len(TASKS) - 0.4, -0.6)
    ax.set_xlim(70, 101.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Empirical coverage (%)")
    ax.grid(axis="y", color="#EEEEEE", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(14 / FIG_W, 1 - 86.0 / H), bbox_transform=fig.transFigure,
              ncol=3, fontsize=7, handletextpad=0.3, borderaxespad=0.0, columnspacing=1.2)
    ax.text(90.4, -0.55, "nominal 90%", fontsize=7, va="bottom", ha="left")
    ftext(fig, 40, 82.0, f"full: {lo_:.1f}%–{hi_:.1f}% across endpoints", fontsize=7, color=COL["full"])

    # ---------- B: context scaling asymmetry ----------
    panel(fig, 93, 2, "B", "Context scaling (uncrossed cross-modality observations)")
    ftext(fig, 97.2, 9.5, "Static · source cap 256 → 1,500 rows ($K$ = 10)", fontsize=7, fontweight="bold")
    ax = axmm(fig, 124, 15, 40, 22)
    cap = [("full", "FormulationPFN full", COL["full"], 0.1246), ("generic", "generic", COL["generic"], 0.2876),
           ("TabICLv2", "TabICLv2", COL["tabicl"], 0.0905), ("ResidualCatBoost", "ResidualCatBoost", COL["rcat"], 0.0054)]
    for i, (s, lab, color, exp) in enumerate(cap):
        r = s7_row("long_context_cap1500", s)
        audit(f"cap1500 {s}", r.diff_mean, exp)
        ax.barh(i, r.diff_mean, color=color, height=0.62, zorder=2)
        ax.plot([r.diff_ci_low, r.diff_ci_high], [i, i], color=COL["ink"], lw=0.7, zorder=3)
        ax.text(r.diff_ci_high + 0.012, i, f"{signed(r.diff_mean)} (BH $q$ = {sci(r.p_adj_bh)})", va="center",
                fontsize=7)
    ax.axvline(0, color=COL["ink"], lw=0.6)
    ax.set_yticks(range(4))
    ax.set_yticklabels([c[1] for c in cap])
    ax.set_ylim(3.6, -0.6)
    ax.set_xlim(-0.03, 0.75)
    ax.set_xticks([0, 0.2, 0.4])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Δ relative MAE (cap 1,500 − cap 256)")
    ftext(fig, 97.2, 47.5, "Release · single context vs 8 bounded source bags (LODGO)", fontsize=7, fontweight="bold")
    m1 = r_value(LODGO, RT["full"], 5)
    m8 = r_value(LODGO, RT["bag8"], 5)
    c1 = r_value(LODGO, RT["full"], 5, "cov90", "raw")
    c8 = r_value(LODGO, RT["bag8"], 5, "cov90", "raw")
    sp = r_splits()[LODGO]
    src1 = float(np.mean([len(s["src_row_ids"]) / s["all_src_row_ids_count"] for s in sp]))
    bagcov = json.loads((RES_R / "bagged_sensitivity" / f"{RT['bag8']}_bag_coverage.json").read_text())
    src8 = bagcov["regimes"][LODGO]["mean_unique_source_row_coverage"]
    audit("bag8 MAE single", m1[0], 0.2058)
    audit("bag8 MAE bag", m8[0], 0.1948)
    audit("raw cov90 single", 100 * c1[0], 63.4, 0.06)
    audit("raw cov90 bag8", 100 * c8[0], 86.9, 0.06)
    audit("source coverage single", 100 * src1, 7.3, 0.05)
    audit("source coverage bag8", 100 * src8, 58.0, 0.05)
    ax = axmm(fig, 104, 54, 22, 22)
    for i, (m, color, mfc) in enumerate([(m1, COL["full"], "white"), (m8, COL["multi"], COL["multi"])]):
        ax.errorbar(i, m[0], yerr=[[m[0] - m[1]], [m[2] - m[0]]], fmt="o", color=color, mfc=mfc, ms=4,
                    elinewidth=0.8, capsize=1.5, mew=0.9)
        ax.text(i + 0.12, m[0], f"{m[0]:.4f}", fontsize=7, va="center", ha="left")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["single", "8-bag"])
    ax.set_xlim(-0.35, 1.9)
    ax.set_ylim(0.165, 0.24)
    ax.set_ylabel("MAE, $K_{\\mathrm{early}}$ = 5\n(bounded PAVA)")
    ax = axmm(fig, 140, 54, 36, 22)
    groups = [("raw nominal-90%\nPI coverage", 100 * c1[0], 100 * c8[0]), ("source rows\nseen", 100 * src1, 100 * src8)]
    for i, (lab, v1, v8) in enumerate(groups):
        ax.bar(i - 0.19, v1, width=0.36, color="white", ec=COL["full"], lw=0.8, zorder=2)
        ax.bar(i + 0.19, v8, width=0.36, color=COL["multi"], zorder=2)
        for xb, v, inside_col in ((i - 0.19, v1, COL["ink"]), (i + 0.19, v8, "white")):
            if v > 20:  # value inside the bar top, clear of the nominal-90% line
                ax.text(xb, v - 2.5, f"{v:.1f}", ha="center", va="top", fontsize=7, color=inside_col)
            else:
                ax.text(xb, v + 2, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    ax.axhline(90, color=COL["ink"], ls=(0, (4, 2)), lw=0.6, xmax=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel("%")
    hb = [Patch(fc="white", ec=COL["full"], lw=0.8, label="full, single context"),
          Patch(fc=COL["multi"], label="full, 8-bag"),
          Line2D([], [], color=COL["ink"], ls=(0, (4, 2)), lw=0.6, label="nominal 90%")]
    fig.legend(handles=hb, loc="upper left", bbox_to_anchor=(104 / FIG_W, 1 - 85.5 / H), ncol=3, fontsize=7,
               handlelength=1.4, columnspacing=1.0, borderaxespad=0.0)

    # ---------- C: paired fixed-test active learning ----------
    panel(fig, 2, 96, "C", "Fixed-test active learning (285 paired episodes)")
    al = t4[t4.analysis == "fixed_test_mae_auc"].copy()
    bo = pd.read_csv(RES_F / "active_learning_batch_only" / "active_learning_auc_summary.csv")
    locked = {"full": "full", "generic": "generic", "GP": "GP", "ExtraTrees": "ExtraTrees"}
    learners = [("generic", "generic", COL["generic"], "o", "white"), ("GP", "GP", COL["gp"], "s", None),
                ("ExtraTrees", "ExtraTrees", COL["et"], "^", None),
                ("batch_only", "batch only (exploratory)", COL["shift"], "D", "white")]
    wins, bo_lower = {}, {}
    for j, pol in enumerate(["uncertainty", "random"]):
        ax = axmm(fig, 40 + j * 25, 106, 21, 52)
        piv = al.pivot_table(index="task_name", columns="run_name", values=f"{pol}_auc").loc[TASKS]
        best = piv[list(locked)].idxmin(axis=1)
        wins[pol] = int((best == "full").sum())
        bov = bo.set_index("task_name").loc[TASKS, f"{pol}_auc"]
        bo_lower[pol] = int((bov < piv["full"]).sum())
        for (lname, lab, color, mk, mfc), dy in zip(learners, (-0.27, -0.09, 0.09, 0.27)):
            vals = (bov if lname == "batch_only" else piv[lname]) / piv["full"]
            ax.plot(vals, np.arange(len(TASKS)) + dy, marker=mk, ls="", color=color, mfc=mfc or color, mec=color,
                    ms=3.2, mew=0.8, label=lab, zorder=3)
        for i, t in enumerate(TASKS):
            if best[t] == "full":
                ax.plot(1.0, i, marker="o", color=COL["full"], ms=4.2, zorder=4)
        ax.axvline(1.0, color=COL["full"], lw=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(0.68, 1.6)
        ax.set_xticks([0.7, 1.0, 1.4])
        ax.set_xticklabels(["0.7", "1", "1.4"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(len(TASKS) - 0.4, -0.6)
        ax.set_yticks(range(len(TASKS)))
        ax.set_yticklabels([TASK_LABEL[t] for t in TASKS] if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color="#EEEEEE", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(f"{pol} sampling", fontsize=7, pad=2)
        if j == 0:
            ax.set_xlabel("MAE-AUC relative to full", x=1.1)
    audit("AL full wins uncertainty", wins["uncertainty"], 5, 0)
    audit("AL full wins random", wins["random"], 6, 0)
    audit("AL batch_only lower uncertainty", bo_lower["uncertainty"], 7, 0)
    audit("AL batch_only lower random", bo_lower["random"], 6, 0)
    # within-learner BH family (36 locked learner x endpoint tests)
    pv = []
    for dname in ["active_learning_full", "active_learning_generic", "active_learning_gp", "active_learning_extratrees"]:
        pv.extend(pd.read_csv(RES_F / dname / "active_learning_auc_summary.csv").wilcoxon_p_value.tolist())
    pv = np.asarray(pv)
    o = np.argsort(pv, kind="stable")
    adj = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
    qv = np.minimum(1, np.minimum.accumulate(adj[::-1])[::-1])
    n_bh = int((qv < 0.05).sum())
    audit("AL within-learner BH wins", n_bh, 0, 0)
    hl = [Line2D([], [], marker="o", ls="", color=COL["full"], ms=4.2, label="full lowest of 4 locked learners")]
    hl += [Line2D([], [], marker=mk, ls="", color=c, mfc=mfc or c, mec=c, ms=3.4, label=lab)
           for _, lab, c, mk, mfc in learners]
    fig.legend(handles=hl, loc="upper left", bbox_to_anchor=(4 / FIG_W, 1 - 166.0 / H), ncol=2, fontsize=7,
               handlelength=1.0, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.0)
    ftext(fig, 4, 177.6, f"full lowest of 4 locked learners: {wins['uncertainty']}/9 (uncertainty), "
          f"{wins['random']}/9 (random)", fontsize=7)
    ftext(fig, 4, 181.1, f"exploratory batch only < full: {bo_lower['uncertainty']}/9 (uncertainty), "
          f"{bo_lower['random']}/9 (random)", fontsize=7)
    ftext(fig, 4, 184.6, f"within-learner uncertainty vs random: {n_bh}/{len(pv)} BH $q$ < 0.05", fontsize=7,
          color="#444444")

    # ---------- D: conformal f2 audit + full-context deduplication ----------
    panel(fig, 93, 96, "D", "Audits: conformal $f_2$ and full-context deduplication")
    cf = pd.read_csv(TAB_R / "table_conformal_f2_summary.csv")
    cf = cf[(cf.curve_variant == "pava_mono") & (cf.valid)]
    ax = axmm(fig, 111, 109.5, 65, 28)
    kpos = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4}
    slots = np.linspace(-0.38, 0.38, 8)  # one slot per arm x regime, so no marker hides another
    arm_i = {"generic": 0, "kinetics_only": 1, "assay_shift_only": 2, "full": 3}
    inv = {v: k for k, v in RT.items()}
    for _, r in cf.iterrows():
        arm = inv[r.model_tag]
        filled = r.regime == LODGO
        xx = kpos[int(r.k_early)] + slots[2 * arm_i[arm] + (0 if filled else 1)]
        ax.plot(xx, 100 * r.group_coverage, marker="o" if filled else "s", ls="", ms=2.8,
                mfc=ARM_COLOR[arm] if filled else "white", mec=ARM_COLOR[arm], mew=0.7, zorder=3)
    ax.axhline(90, color=COL["ink"], ls=(0, (4, 2)), lw=0.7, zorder=1)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0", "1", "2", "3", "5"])
    ax.set_xlim(-0.55, 4.55)
    ax.set_ylim(72, 103)
    ax.set_xlabel("$K_{\\mathrm{early}}$")
    ax.set_ylabel("Group coverage of\n$f_2$ lower bound (%)")
    audit("conformal strata", len(cf), 40, 0)
    audit("conformal min coverage", 100 * cf.group_coverage.min(), 76.5, 0.06)
    audit("conformal max coverage", 100 * cf.group_coverage.max(), 100.0, 1e-9)
    aud = json.loads((RES_R / "final_stats" / "conformal_f2_audit.json").read_text())
    n_eval = sum(len(r["test_curves"]) for r in aud if r.get("valid") and r["curve_variant"] == "pava_mono")
    n_cert = sum(int(c["lower_bound"] >= 50) for r in aud if r.get("valid") and r["curve_variant"] == "pava_mono"
                 for c in r["test_curves"])
    audit("conformal evaluations", n_eval, 3056, 0)
    audit("conformal certifying", n_cert, 0, 0)
    ax.text(0.985, 0.04, f"{len(cf)} bounded-PAVA strata: {100 * cf.group_coverage.min():.1f}%–"
            f"{100 * cf.group_coverage.max():.1f}%\n{n_cert:,}/{n_eval:,} evaluations certify $f_2$ ≥ 50",
            transform=ax.transAxes, fontsize=7, va="bottom", ha="right", linespacing=1.1)
    hd = [Line2D([], [], marker="o", ls="", mfc="#555555", mec="#555555", ms=3.2, label="LODGO"),
          Line2D([], [], marker="s", ls="", mfc="white", mec="#555555", ms=3.2, label="LOFO")]
    hd += [Line2D([], [], marker="s", ls="", color=ARM_COLOR[a], ms=3.6, label=ARM_R[a])
           for a in ["generic", "kinetics_only", "assay_shift_only", "full"]]
    fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(111 / FIG_W, 1 - 101.0 / H), ncol=3, fontsize=7,
               handlelength=0.8, columnspacing=1.2, handletextpad=0.3, borderaxespad=0.0)
    st = static_k10_stats()
    ftext(fig, 97.2, 149.0, "Full-context deduplication ($K$ = 10)", fontsize=7, fontweight="bold")
    ax = axmm(fig, 128, 157.5, 38, 22)
    dd = [("batch_only", "batch only", COL["shift"], 0.7888), ("full", "full", COL["full"], 0.8324),
          ("ResidualCatBoost", "ResidualCatBoost", COL["rcat"], 0.8379),
          ("ResidualRidge", "ResidualRidge", COL["rridge"], 0.8794), ("TabICLv2", "TabICLv2", COL["tabicl"], 0.9403)]
    for i, (run, lab, color, exp) in enumerate(dd):
        e, lo, hi = st["dedup"][run]
        audit(f"dedup full ctx {run}", e, exp)
        base = st["rel"][run][0]
        ax.plot([lo, hi], [i, i], color=color, lw=0.8, zorder=2)
        ax.plot(e, i, "o", color=color, ms=3.8, zorder=3)
        ax.plot(base, i, "|", color=color, ms=5, mew=1.0, zorder=3)
        ax.text(1.03, i, f"{e:.4f}", transform=matplotlib.transforms.blended_transform_factory(ax.transAxes,
                ax.transData), fontsize=7, va="center", ha="left", color=color if color != OI["black"] else COL["ink"])
    ax.set_yticks(range(len(dd)))
    ax.set_yticklabels([d[1] for d in dd])
    ax.set_ylim(len(dd) - 0.4, -0.6)
    ax.set_xlim(0.65, 1.2)
    ax.set_xticks([0.7, 0.9, 1.1])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Relative MAE, $K$ = 10")
    hdd = [Line2D([], [], marker="o", ls="-", color="#555555", ms=3.8, lw=0.8, label="deduplicated (95% CI)"),
           Line2D([], [], marker="|", ls="", color="#555555", ms=5, mew=1.0, label="original")]
    ax.legend(handles=hdd, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, fontsize=7, handlelength=1.4,
              columnspacing=1.2, borderaxespad=0.0)
    return fig


# ======================================================================================
# QC: text overlap / clipping / identifier scan
# ======================================================================================
def qc(fig, name):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    undrawn = set()  # tick labels outside the view interval are never rendered
    for a in fig.axes:
        for axis in (a.xaxis, a.yaxis):
            shown = a.axison and axis.get_visible()
            drawn = {id(lab) for tk in axis._update_ticks() for lab in (tk.label1, tk.label2)} if shown else set()
            undrawn.update(id(lab) for tk in axis.get_major_ticks() + axis.get_minor_ticks()
                           for lab in (tk.label1, tk.label2) if id(lab) not in drawn)
    texts = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if not t.get_visible() or not s.strip() or id(t) in undrawn:
            continue
        bb = t.get_window_extent(rend)
        if bb.width <= 0 or bb.height <= 0:
            continue
        texts.append((s, bb))
    issues = []
    for s, bb in texts:
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1:
            issues.append(f"CLIP  {s!r}")
        plain = re.sub(r"\$[^$]*\$", "", s)
        if "_" in plain or "s2026" in plain or re.search(r"\bnan\b", plain):
            issues.append(f"RAWID {s!r}")
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i][1], texts[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.5 and oy > 1.5:
                issues.append(f"OVERLAP {texts[i][0]!r} <> {texts[j][0]!r} ({ox:.0f}x{oy:.0f}px)")
    sizes = sorted({round(t.get_fontsize(), 1) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})
    print(f"[QC] {name}: {len(texts)} text items, font sizes {sizes}, {len(issues)} issue(s)")
    for line in issues:
        print("   ", line)
    return issues


FIGS = {
    "fig1": ("fig1_architecture_and_factorial_design", fig1),
    "fig2": ("fig2_cross_modality_factorial_ablation", fig2),
    "fig3": ("fig3_static_transfer_baselines_mechanism", fig3),
    "fig4": ("fig4_release_trajectories_and_k2_crossover", fig4),
    "fig5": ("fig5_uncertainty_context_al_conformal", fig5),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(FIGS))
    ap.add_argument("--no-qc", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    total = 0
    for key in args.only or list(FIGS):
        stem, fn = FIGS[key]
        fig = fn()
        if not args.no_qc:
            total += len(qc(fig, stem))
        save(fig, stem)
        plt.close(fig)
        print(f"wrote {OUT / stem}.{{pdf,svg,png}}")
    print(f"AUDIT: {sum(ok for *_, ok in AUDIT_LOG)}/{len(AUDIT_LOG)} headline checks passed")
    if not args.no_qc:
        print(f"QC: {total} text issue(s) flagged")


if __name__ == "__main__":
    main()
