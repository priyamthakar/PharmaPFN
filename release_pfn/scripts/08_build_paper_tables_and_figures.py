"""Build publication-ready tables (CSV/MD/LaTeX) and 300-DPI figures for ReleasePFN.

Consumes:
- data/benchmarks/benchmark_inventory.json, eval_splits.json, lai_bannigan.npz, microsphere_lit_ext.npz
- results/final_stats/ (summary_by_regime.csv, paired_stats_vs_baselines.csv,
  factorial_ablation_2x2.csv, conformal_f2_audit.json, leakage_audit.json, completeness_audit.json)
- results/release_pfn/ (*_predictions.csv, *_pointwise.csv.gz)
- results/baselines/ and results/baselines_all_source/
- checkpoints/dev_4m_*/train_metrics.jsonl (optional, for learning curves)
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_pfn import (
    compute_fda_f2, load_release_dataset, project_monotonic_release,
)


def build_table1_dataset_provenance(benchmarks_dir: Path, out_dir: Path) -> pd.DataFrame:
    inv = json.loads((benchmarks_dir / "benchmark_inventory.json").read_text(encoding="utf-8"))
    splits = json.loads((benchmarks_dir / "eval_splits.json").read_text(encoding="utf-8"))
    rows = []
    for name in ("lai_bannigan", "microsphere_lit_ext"):
        path = benchmarks_dir / f"{name}.npz"
        if not path.is_file():
            continue
        ds = load_release_dataset(path)
        pos_t = ds.time_days[ds.time_days > 0]
        rows.append({
            "dataset": name,
            "rows": int(len(ds.row_id)),
            "curves": int(np.unique(ds.curve_id).size),
            "groups": int(np.unique(ds.group_id).size),
            "n_features": int(len(ds.feature_names)),
            "feature_missing_rate": float(np.isnan(ds.X_form).mean()),
            "min_pos_time_days": float(pos_t.min()) if pos_t.size else np.nan,
            "median_pos_time_days": float(np.median(pos_t)) if pos_t.size else np.nan,
            "max_time_days": float(ds.time_days.max()),
            "max_release_frac": float(ds.release_frac.max()),
            "n_rows_above_1": int((ds.release_frac > 1.0).sum()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "table1_dataset_provenance.csv", index=False)

    # Also compute regime & sibling-packing exposure table
    lai = load_release_dataset(benchmarks_dir / "lai_bannigan.npz")
    row_to_idx = {int(r): i for i, r in enumerate(lai.row_id)}
    pack_rows = []
    for regime, recs in splits.items():
        if not recs:
            continue
        by_k = {}
        for sp in recs:
            by_k.setdefault(sp["k_early"], []).append(sp)
        for k, k_recs in sorted(by_k.items()):
            n_src_rows = [len(sp["src_row_ids"]) for sp in k_recs]
            n_src_curves = [len(set(lai.curve_id[[row_to_idx[r] for r in sp["src_row_ids"]]])) for sp in k_recs]
            has_elig_sib = [sp["n_same_group_siblings"] > 0 for sp in k_recs]
            has_packed_sib = [
                bool(np.any(lai.group_id[[row_to_idx[r] for r in sp["src_row_ids"]]] == sp["target_group_id"]))
                for sp in k_recs
            ]
            pack_rows.append({
                "regime": regime,
                "k_early": k,
                "n_splits": len(k_recs),
                "n_groups": len({sp["target_group_id"] for sp in k_recs}),
                "median_packed_src_rows": float(np.median(n_src_rows)),
                "median_packed_src_curves": float(np.median(n_src_curves)),
                "eligible_sibling_frac": float(np.mean(has_elig_sib)),
                "packed_sibling_frac": float(np.mean(has_packed_sib)),
            })
    pack_df = pd.DataFrame(pack_rows)
    pack_df.to_csv(out_dir / "table1b_split_context_audit.csv", index=False)
    return df


def build_sibling_stratified_lofo(benchmarks_dir: Path, pred_dirs: list[Path], out_dir: Path) -> pd.DataFrame:
    lai = load_release_dataset(benchmarks_dir / "lai_bannigan.npz")
    row_to_idx = {int(r): i for i, r in enumerate(lai.row_id)}
    splits = json.loads((benchmarks_dir / "eval_splits.json").read_text(encoding="utf-8"))["lai_bannigan_lofo"]
    packed_sib = {
        idx: bool(np.any(lai.group_id[[row_to_idx[r] for r in sp["src_row_ids"]]] == sp["target_group_id"]))
        for idx, sp in enumerate(splits)
    }
    frames = []
    for d in pred_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*_predictions.csv")):
            df = pd.read_csv(p)
            sub = df[(df["regime"] == "lai_bannigan_lofo") & (df["curve_variant"] == "pava_mono")].copy()
            if not sub.empty:
                sub["packed_sibling_present"] = sub["split_idx"].map(packed_sib)
                frames.append(sub)
    if not frames:
        return pd.DataFrame()
    all_lofo = pd.concat(frames, ignore_index=True)
    # Group-macro within each stratum
    grp = (
        all_lofo.groupby(["model_tag", "k_early", "packed_sibling_present", "target_group_id"], as_index=False)[
            ["mae", "rmse", "f2_all", "f2_ge_50_rate"]
        ].mean()
        .groupby(["model_tag", "k_early", "packed_sibling_present"], as_index=False)[
            ["mae", "rmse", "f2_all", "f2_ge_50_rate"]
        ].mean()
    )
    grp.to_csv(out_dir / "table_lofo_sibling_stratified.csv", index=False)
    return grp


def build_pointwise_sensitivities(pfn_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Compute upper-unbounded PAVA and >120-day horizon sensitivity from saved pointwise exports."""
    if not pfn_dir.is_dir():
        return pd.DataFrame()
    rows = []
    for path in sorted(pfn_dir.glob("*_pointwise.csv.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            df = pd.read_csv(fh)
        if df.empty:
            continue
        tag = str(df["model_tag"].iloc[0])
        for (regime, k_early), grp in df.groupby(["regime", "k_early"], sort=True):
            # Per-curve raw vs bounded PAVA vs upper-unbounded PAVA
            curve_stats = []
            for (gid, cid), c in grp.groupby(["target_group_id", "target_curve_id"], sort=False):
                t = c["time_days"].to_numpy(dtype=float)
                y = c["y_true"].to_numpy(dtype=float)
                raw = c["pred_raw"].to_numpy(dtype=float)
                bounded = c["pred_pava_mono"].to_numpy(dtype=float)
                unbounded = project_monotonic_release(raw, t, clip_low=0.0, clip_high=None)
                curve_stats.append({
                    "group_id": gid,
                    "mae_raw": float(np.mean(np.abs(y - raw))),
                    "mae_pava_bounded": float(np.mean(np.abs(y - bounded))),
                    "mae_pava_unbounded": float(np.mean(np.abs(y - unbounded))),
                    "f2_raw": compute_fda_f2(y, raw, t, scale="fraction"),
                    "f2_pava_bounded": compute_fda_f2(y, bounded, t, scale="fraction"),
                    "f2_pava_unbounded": compute_fda_f2(y, unbounded, t, scale="fraction"),
                })
            cdf = pd.DataFrame(curve_stats).groupby("group_id").mean().mean()
            over120 = grp[grp["time_days"] > 120.0]
            oob_gt1 = (grp["pred_raw"] > 1.0).mean()
            oob_lt0 = (grp["pred_raw"] < 0.0).mean()
            # Count raw adjacent decreases > 1e-7 across curves
            mono_viols = 0
            mono_pairs = 0
            for _, c in grp.groupby(["target_group_id", "target_curve_id"], sort=False):
                cs = c.sort_values("time_days")["pred_raw"].to_numpy(dtype=float)
                if len(cs) >= 2:
                    mono_pairs += len(cs) - 1
                    mono_viols += int(np.sum(np.diff(cs) < -1e-7))
            rows.append({
                "model_tag": tag, "regime": regime, "k_early": int(k_early),
                **{k: float(v) for k, v in cdf.items()},
                "raw_gt_1_frac": float(oob_gt1),
                "raw_lt_0_frac": float(oob_lt0),
                "raw_max_pred": float(grp["pred_raw"].max()),
                "raw_mono_viol_count": int(mono_viols),
                "raw_mono_viol_pair_frac": float(mono_viols / max(1, mono_pairs)),
                "n_points_gt_120d": int(len(over120)),
                "n_curves_gt_120d": int(over120["target_curve_id"].nunique()) if len(over120) else 0,
                "n_groups_gt_120d": int(over120["target_group_id"].nunique()) if len(over120) else 0,
                "raw_gt_1_frac_gt_120d": float((over120["pred_raw"] > 1.0).mean()) if len(over120) else np.nan,
                "mae_raw_gt_120d": float(np.mean(np.abs(over120["y_true"] - over120["pred_raw"]))) if len(over120) else np.nan,
                "mae_pava_gt_120d": float(np.mean(np.abs(over120["y_true"] - over120["pred_pava_mono"]))) if len(over120) else np.nan,
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out.to_csv(out_dir / "table_pointwise_pava_and_horizon_sensitivity.csv", index=False)
    return out


def format_main_tables(stats_dir: Path, out_dir: Path) -> None:
    summary_path = stats_dir / "summary_by_regime.csv"
    if not summary_path.is_file():
        return
    df = pd.read_csv(summary_path)
    for regime in ("lai_bannigan_lodgo", "lai_bannigan_lofo", "microsphere_lit_ext"):
        sub = df[(df["regime"] == regime) & (df["curve_variant"] == "pava_mono")]
        if sub.empty:
            continue
        for metric in ("mae", "f2_all", "f2_ema85", "f2_ge_50_rate", "crps", "cov90"):
            m = sub[sub["metric"] == metric].copy()
            if m.empty or m["mean"].isna().all():
                continue
            fmt = (lambda r: f"{r['mean']:.4f} [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]") if metric in ("mae", "crps", "cov90", "f2_ge_50_rate") else (lambda r: f"{r['mean']:.2f} [{r['ci95_low']:.2f}, {r['ci95_high']:.2f}]")
            m["cell"] = m.apply(fmt, axis=1)
            piv = m.pivot(index="model_tag", columns="k_early", values="cell")
            piv.to_csv(out_dir / f"table_{regime}_{metric}_ci.csv")


def make_figures(stats_dir: Path, pfn_dir: Path, checkpoints_dir: Path, out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipping figure rendering")
        return

    display_names = {
        "release_pfn_4m_generic_s20261202_final": "ReleasePFN (generic)",
        "release_pfn_4m_kinetics_only_s20261202_final": "ReleasePFN (kinetics_only)",
        "release_pfn_4m_assay_shift_only_s20261202_final": "ReleasePFN (assay_shift_only)",
        "release_pfn_4m_full_s20261202_final": "ReleasePFN (full)",
        "xgboost": "XGBoost (matched)",
        "lightgbm": "LightGBM (matched)",
        "mechanistic_fit": "Mechanistic fit (Weibull)",
        "lightgbm_all_source": "LightGBM (all-source)",
    }

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary_path = stats_dir / "summary_by_regime.csv"
    if summary_path.is_file():
        df = pd.read_csv(summary_path)
        for metric, ylabel in (("mae", "Group-Macro MAE (fraction)"), ("f2_all", "Group-Macro Similarity Factor $f_2$ (all points)")):
            fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300, sharey=False)
            for ax, (regime, title) in zip(axes, (("lai_bannigan_lodgo", "LODGO (Unseen Drug–Polymer Groups)"),
                                                  ("lai_bannigan_lofo", "LOFO (Unseen Formulations)"))):
                sub = df[(df["regime"] == regime) & (df["curve_variant"] == "pava_mono") & (df["metric"] == metric)]
                for tag, grp in sub.groupby("model_tag"):
                    is_pfn = tag.startswith("release_pfn")
                    if not (is_pfn or tag in ("xgboost", "lightgbm", "mechanistic_fit", "lightgbm_all_source")):
                        continue
                    grp = grp.sort_values("k_early")
                    lw = 2.4 if ("assay_shift_only" in tag or "full" in tag) else (1.7 if is_pfn else 1.4)
                    ls = "--" if "all_source" in tag else "-"
                    (line,) = ax.plot(
                        grp["k_early"], grp["mean"], marker="o", linewidth=lw, linestyle=ls,
                        label=display_names.get(tag, tag),
                    )
                    if "assay_shift_only" in tag or "full" in tag or tag == "lightgbm_all_source":
                        ax.fill_between(
                            grp["k_early"], grp["ci95_low"], grp["ci95_high"],
                            color=line.get_color(), alpha=0.14,
                        )
                ax.set_title(title)
                ax.set_xlabel("$K_{\\mathrm{early}}$ revealed positive timepoints")
                ax.set_ylabel(ylabel)
                ax.set_xticks([0, 1, 2, 3, 5])
                ax.grid(alpha=0.25)
            axes[1].legend(fontsize=7.5, loc="best")
            fig.tight_layout()
            fig.savefig(fig_dir / f"fig_k_curves_{metric}.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

    # Synthetic learning curves if checkpoints exist
    if checkpoints_dir.is_dir():
        logs = sorted(checkpoints_dir.glob("dev_4m_*/train_metrics.jsonl"))
        if logs:
            fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
            for lp in logs:
                recs = [json.loads(line) for line in lp.read_text(encoding="utf-8").splitlines() if line.strip()]
                val_recs = [r for r in recs if "val_nll" in r]
                if val_recs:
                    ax.plot([r["step"] for r in val_recs], [r["val_nll"] for r in val_recs],
                            marker=".", label=lp.parent.name)
            ax.set_xlabel("Optimizer step")
            ax.set_ylabel("Synthetic validation NLL (own prior)")
            ax.set_title("ReleasePFN 2x2 Factorial Validation Learning Curves")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(fig_dir / "fig_synthetic_learning_curves.png", dpi=300, bbox_inches="tight")
            plt.close(fig)

    # Factorial 2x2 interaction figure if factorial_ablation_2x2.csv is non-empty
    fac_path = stats_dir / "factorial_ablation_2x2.csv"
    if fac_path.is_file():
        fac = pd.read_csv(fac_path)
        if not fac.empty:
            for metric, ylabel in (("mae", "Group-Macro MAE (fraction)"), ("f2_all", "Group-Macro Similarity Factor $f_2$ (all points)")):
                sub = fac[(fac["regime"] == "lai_bannigan_lodgo") & (fac["curve_variant"] == "pava_mono") & (fac["metric"] == metric)]
                if sub.empty:
                    continue
                first_seed = sorted(sub["training_seed"].unique())[0]
                s0 = sub[(sub["training_seed"] == first_seed) & (sub["contrast"] == "interaction")].sort_values("k_early")
                if not s0.empty:
                    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
                    for arm, lbl in (("generic", "Generic (Off/Off)"), ("kinetics_only", "Kinetics Only (On/Off)"),
                                     ("assay_shift_only", "Assay Shift Only (Off/On)"), ("full", "Full Prior (On/On)")):
                        ax.plot(s0["k_early"], s0[arm], marker="o", linewidth=2.0, label=lbl)
                    ax.set_xlabel("$K_{\\mathrm{early}}$ revealed positive timepoints")
                    ax.set_ylabel(ylabel)
                    ax.set_title(f"2x2 Matched Factorial Prior Ablation — LODGO (seed {first_seed})")
                    ax.set_xticks([0, 1, 2, 3, 5])
                    ax.grid(alpha=0.25)
                    ax.legend(fontsize=8.5)
                    fig.tight_layout()
                    fig.savefig(fig_dir / f"fig_factorial_2x2_{metric}.png", dpi=300, bbox_inches="tight")
                    plt.close(fig)

    # Trajectory illustration figure (4 quantile-selected LODGO curves at K=3 + all 4 external curves)
    if pfn_dir.is_dir():
        full_pw = sorted(pfn_dir.glob("*full*_pointwise.csv.gz"))
        if full_pw:
            with gzip.open(full_pw[0], "rt", encoding="utf-8") as fh:
                pw = pd.read_csv(fh)
            lodgo_k3 = pw[(pw["regime"] == "lai_bannigan_lodgo") & (pw["k_early"] == 3)]
            if not lodgo_k3.empty:
                c_mae = lodgo_k3.groupby("target_curve_id").apply(
                    lambda g: float(np.mean(np.abs(g["y_true"] - g["pred_pava_mono"]))),
                    include_groups=False,
                ).sort_values()
                picks = [c_mae.index[int(round(q * (len(c_mae) - 1)))] for q in (0.15, 0.40, 0.65, 0.90)]
                fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), dpi=300)
                for ax, cid, q_lbl in zip(axes.flat, picks, ("p15", "p40", "p65", "p90")):
                    g = lodgo_k3[lodgo_k3["target_curve_id"] == cid].sort_values("time_days")
                    ax.fill_between(g["time_days"], g["q05"], g["q95"], alpha=0.2, label="Raw 90% PI")
                    ax.plot(g["time_days"], g["y_true"], "ko-", markersize=4, label="Observed")
                    ax.plot(g["time_days"], g["pred_raw"], "--", linewidth=1.2, label="Raw mean")
                    ax.plot(g["time_days"], g["pred_pava_mono"], "-", linewidth=2.0, label="Bounded PAVA")
                    ax.set_title(f"LODGO K=3 · Curve {cid} ({q_lbl} MAE={c_mae.loc[cid]:.3f})")
                    ax.set_xlabel("Time (days)")
                    ax.set_ylabel("Cumulative release fraction")
                    ax.set_ylim(-0.05, 1.15)
                    ax.grid(alpha=0.25)
                axes[0, 0].legend(fontsize=7.5, loc="lower right")
                fig.tight_layout()
                fig.savefig(fig_dir / "fig_trajectories_lodgo_k3.png", dpi=300, bbox_inches="tight")
                plt.close(fig)

            ext_k0 = pw[(pw["regime"] == "microsphere_lit_ext") & (pw["k_early"] == 0)]
            if not ext_k0.empty:
                cids = sorted(ext_k0["target_curve_id"].unique())
                fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.5), dpi=300)
                for ax, cid in zip(axes.flat, cids[:4]):
                    g = ext_k0[ext_k0["target_curve_id"] == cid].sort_values("time_days")
                    try:
                        doi, form_label, _ = json.loads(str(cid))
                        short_form = form_label if len(form_label) <= 34 else form_label[:31] + "..."
                        sub_title = f"External K=0 · {doi}\n{short_form}"
                    except (ValueError, TypeError):
                        sub_title = f"External K=0 · {str(cid)[:40]}"
                    ax.fill_between(g["time_days"], g["q05"], g["q95"], alpha=0.2, label="Raw 90% PI")
                    ax.plot(g["time_days"], g["y_true"], "ko-", markersize=4, label="Observed")
                    ax.plot(g["time_days"], g["pred_raw"], "--", linewidth=1.2, label="Raw mean")
                    ax.plot(g["time_days"], g["pred_pava_mono"], "-", linewidth=2.0, label="Bounded PAVA")
                    ax.set_title(sub_title, fontsize=9)
                    ax.set_xlabel("Time (days)")
                    ax.set_ylabel("Cumulative release fraction")
                    ax.set_ylim(-0.05, 1.15)
                    ax.grid(alpha=0.25)
                axes[0, 0].legend(fontsize=7.5, loc="lower right")
                fig.tight_layout()
                fig.savefig(fig_dir / "fig_trajectories_external_k0.png", dpi=300, bbox_inches="tight")
                plt.close(fig)


def build_conformal_table(stats_dir: Path, out_dir: Path) -> None:
    path = stats_dir / "conformal_f2_audit.json"
    if not path.is_file():
        return
    records = json.loads(path.read_text(encoding="utf-8"))
    if not records:
        return
    rows = []
    for r in records:
        lbs = [c["lower_bound"] for c in r.get("test_curves", []) if isinstance(c["lower_bound"], (int, float))]
        rows.append({
            "regime": r["regime"], "k_early": r["k_early"], "curve_variant": r["curve_variant"],
            "model_tag": r["model_tag"], "valid": r["valid"],
            "n_cal_groups": r["n_calibration_groups"], "n_test_groups": r["n_test_groups"],
            "q_hat": r["q_hat"], "group_coverage": r["group_coverage"],
            "median_lower_bound": float(np.median(lbs)) if lbs else np.nan,
            "mean_lower_bound": float(np.mean(lbs)) if lbs else np.nan,
        })
    pd.DataFrame(rows).to_csv(out_dir / "table_conformal_f2_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks-dir", type=Path, default=ROOT / "data" / "benchmarks")
    parser.add_argument("--stats-dir", type=Path, default=ROOT / "results" / "final_stats")
    parser.add_argument("--pfn-dir", type=Path, default=ROOT / "results" / "release_pfn")
    parser.add_argument("--pred-dirs", nargs="+", type=Path, default=[
        ROOT / "results" / "release_pfn",
        ROOT / "results" / "baselines",
        ROOT / "results" / "baselines_all_source",
    ])
    parser.add_argument("--checkpoints-dir", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "paper_tables")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    build_table1_dataset_provenance(args.benchmarks_dir, args.out_dir)
    build_sibling_stratified_lofo(args.benchmarks_dir, args.pred_dirs, args.out_dir)
    build_pointwise_sensitivities(args.pfn_dir, args.out_dir)
    format_main_tables(args.stats_dir, args.out_dir)
    build_conformal_table(args.stats_dir, args.out_dir)
    make_figures(args.stats_dir, args.pfn_dir, args.checkpoints_dir, args.out_dir)
    print(f"Wrote paper tables and figures to {args.out_dir}")


if __name__ == "__main__":
    main()
