"""Manuscript analysis: Held-out DP_Group K=2 crossover vs matched mechanistic fit
with elapsed sampling time (t_2) and remaining prediction horizon (t_max - t_2),
external 4-curve per-curve breakdown, post-hoc 4-arm log1p descriptor sensitivity
table, and final analysis SHA-256 manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_pfn import load_release_dataset, paired_wilcoxon_test


def build_lodgo_k2_group_crossover(out_dir: Path) -> pd.DataFrame:
    ds = load_release_dataset(ROOT / "data" / "benchmarks" / "lai_bannigan.npz")
    splits = json.loads((ROOT / "data" / "benchmarks" / "eval_splits.json").read_text(encoding="utf-8"))["lai_bannigan_lodgo"]
    r2i = {int(r): i for i, r in enumerate(ds.row_id)}

    meta_rows = []
    for idx, sp in enumerate(splits):
        if sp["k_early"] != 2:
            continue
        sup = [r2i[r] for r in sp["target_support_row_ids"]]
        qry = [r2i[r] for r in sp["target_query_row_ids"]]
        t2 = float(ds.time_days[sup[-1]])
        tmax = float(ds.time_days[qry[-1]])
        meta_rows.append({
            "split_idx": idx,
            "target_curve_id": str(sp["target_curve_id"]),
            "target_group_id": str(sp["target_group_id"]),
            "t2_days": t2,
            "tmax_days": tmax,
            "remaining_horizon_days": tmax - t2,
            "n_future_points": len(qry),
        })
    meta = pd.DataFrame(meta_rows)

    def load_k2(path: Path, col: str) -> pd.DataFrame:
        df = pd.read_csv(path, dtype={"target_curve_id": str, "target_group_id": str})
        sub = df[(df["regime"] == "lai_bannigan_lodgo") & (df["k_early"] == 2) & (df["curve_variant"] == "pava_mono")]
        return sub[["split_idx", "mae", "f2_all"]].rename(columns={"mae": f"mae_{col}", "f2_all": f"f2_{col}"})

    m = meta.merge(load_k2(ROOT / "results/release_pfn/release_pfn_4m_assay_shift_only_s20261202_final_predictions.csv", "pfn_assay"), on="split_idx")
    m = m.merge(load_k2(ROOT / "results/release_pfn/release_pfn_4m_full_s20261202_final_predictions.csv", "pfn_full"), on="split_idx")
    m = m.merge(load_k2(ROOT / "results/baselines/mechanistic_fit_predictions.csv", "mech"), on="split_idx")
    m = m.merge(load_k2(ROOT / "results/baselines/xgboost_predictions.csv", "xgb"), on="split_idx")
    m["delta_mae_assay_vs_mech"] = m["mae_pfn_assay"] - m["mae_mech"]
    m["delta_f2_assay_vs_mech"] = m["f2_pfn_assay"] - m["f2_mech"]

    grp = m.groupby("target_group_id", as_index=False).agg(
        n_curves=("target_curve_id", "count"),
        median_t2_days=("t2_days", "median"),
        median_tmax_days=("tmax_days", "median"),
        median_remaining_horizon_days=("remaining_horizon_days", "median"),
        mae_pfn_assay=("mae_pfn_assay", "mean"),
        mae_pfn_full=("mae_pfn_full", "mean"),
        mae_mech=("mae_mech", "mean"),
        mae_xgb=("mae_xgb", "mean"),
        delta_mae_assay_vs_mech=("delta_mae_assay_vs_mech", "mean"),
        f2_pfn_assay=("f2_pfn_assay", "mean"),
        f2_mech=("f2_mech", "mean"),
        delta_f2_assay_vs_mech=("delta_f2_assay_vs_mech", "mean"),
    ).sort_values("delta_mae_assay_vs_mech")
    grp.to_csv(out_dir / "table_lodgo_k2_group_crossover.csv", index=False)

    # Render publication figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(9.5, 8.0), dpi=300)
        y = np.arange(len(grp))
        colors = ["#1b9e77" if v < 0 else "#d95f02" for v in grp["delta_mae_assay_vs_mech"]]
        ax.barh(y, grp["delta_mae_assay_vs_mech"], color=colors, alpha=0.88)
        ax.axvline(0.0, color="black", linewidth=1.0)
        labels = [
            f"{r.target_group_id} (n={r.n_curves}, t2={r.median_t2_days:.1f}d, rem={r.median_remaining_horizon_days:.0f}d)"
            for r in grp.itertuples()
        ]
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xlabel(
            "Group MAE difference: ReleasePFN (assay_shift_only) − Mechanistic Weibull fit\n(< 0 favors ReleasePFN)",
            fontsize=9.5,
        )
        ax.set_title(
            "LODGO K=2 Held-Out Drug–Polymer Group Benefit vs. Mechanistic Fit\n"
            "(34 groups, nominal two-sided Wilcoxon p = 0.0020)",
            fontsize=11,
        )
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_lodgo_k2_group_crossover.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        pass
    return grp


def build_external_per_curve_table(out_dir: Path) -> pd.DataFrame:
    rows = []
    files = [
        ("pfn_generic", ROOT / "results/release_pfn/release_pfn_4m_generic_s20261202_final_predictions.csv"),
        ("pfn_kinetics_only", ROOT / "results/release_pfn/release_pfn_4m_kinetics_only_s20261202_final_predictions.csv"),
        ("pfn_assay_shift_only", ROOT / "results/release_pfn/release_pfn_4m_assay_shift_only_s20261202_final_predictions.csv"),
        ("pfn_full", ROOT / "results/release_pfn/release_pfn_4m_full_s20261202_final_predictions.csv"),
        ("pfn_full_bag8", ROOT / "results/bagged_sensitivity/release_pfn_4m_full_s20261202_bag8_predictions.csv"),
        ("xgboost", ROOT / "results/baselines/xgboost_predictions.csv"),
        ("mechanistic_fit", ROOT / "results/baselines/mechanistic_fit_predictions.csv"),
        ("lightgbm_all_source", ROOT / "results/baselines_all_source/lightgbm_all_source_predictions.csv"),
    ]
    for label, path in files:
        if not path.is_file():
            continue
        df = pd.read_csv(path, dtype={"target_curve_id": str, "target_group_id": str})
        sub = df[(df["regime"] == "microsphere_lit_ext") & (df["curve_variant"] == "pava_mono")].copy()
        sub["label"] = label
        rows.append(sub[["label", "k_early", "target_group_id", "target_curve_id", "n_points", "mae", "f2_all", "cov90", "crps"]])
    ext = pd.concat(rows, ignore_index=True)
    ext.to_csv(out_dir / "table_external_per_curve.csv", index=False)
    return ext


def build_log1p_descriptor_sensitivity_table(out_dir: Path) -> pd.DataFrame:
    """Compare locked vs. post-hoc log1p(Polymer_MW, SA-V, Drug_Mw, Drug_TPSA)
    predictions across all four matched factorial arms on LODGO K in {0, 5},
    reporting both all 34 held-out DP_Groups and the 33-group cohort excluding PTX-PLGA.
    """
    arms = ("generic", "kinetics_only", "assay_shift_only", "full")
    rows = []
    for arm in arms:
        base_path = ROOT / "results" / "release_pfn" / f"release_pfn_4m_{arm}_s20261202_final_predictions.csv"
        log_path = ROOT / "results" / "log1p_sensitivity" / f"release_pfn_4m_{arm}_s20261202_log1p_lodgo_k05_predictions.csv"
        if not (base_path.is_file() and log_path.is_file()):
            continue
        base_df = pd.read_csv(base_path, dtype={"target_curve_id": str, "target_group_id": str})
        log_df = pd.read_csv(log_path, dtype={"target_curve_id": str, "target_group_id": str})

        for k in (0, 5):
            for variant in ("raw", "pava_mono"):
                b = base_df[
                    (base_df["regime"] == "lai_bannigan_lodgo")
                    & (base_df["k_early"] == k)
                    & (base_df["curve_variant"] == variant)
                ].copy()
                l = log_df[
                    (log_df["regime"] == "lai_bannigan_lodgo")
                    & (log_df["k_early"] == k)
                    & (log_df["curve_variant"] == variant)
                ].copy()
                m = b.merge(
                    l,
                    on=["split_idx", "target_curve_id", "target_group_id"],
                    suffixes=("_base", "_log1p"),
                )
                if m.empty:
                    continue
                for scope, sub in (
                    ("all_34_groups", m),
                    ("excl_PTX_PLGA_33_groups", m[m["target_group_id"] != "PTX-PLGA"]),
                ):
                    g = sub.groupby("target_group_id", as_index=False).agg(
                        mae_base=("mae_base", "mean"),
                        mae_log1p=("mae_log1p", "mean"),
                        f2_base=("f2_all_base", "mean"),
                        f2_log1p=("f2_all_log1p", "mean"),
                        cov90_base=("cov90_base", "mean"),
                        cov90_log1p=("cov90_log1p", "mean"),
                        crps_base=("crps_base", "mean"),
                        crps_log1p=("crps_log1p", "mean"),
                    )
                    _, p_mae = paired_wilcoxon_test(
                        {r.target_group_id: [r.mae_log1p] for r in g.itertuples()},
                        {r.target_group_id: [r.mae_base] for r in g.itertuples()},
                    )
                    _, p_f2 = paired_wilcoxon_test(
                        {r.target_group_id: [r.f2_log1p] for r in g.itertuples()},
                        {r.target_group_id: [r.f2_base] for r in g.itertuples()},
                    )
                    mae_base = float(g["mae_base"].mean())
                    mae_log1p = float(g["mae_log1p"].mean())
                    f2_base = float(g["f2_base"].mean())
                    f2_log1p = float(g["f2_log1p"].mean())
                    rows.append({
                        "arm": arm,
                        "k_early": k,
                        "curve_variant": variant,
                        "scope": scope,
                        "n_groups": int(len(g)),
                        "mae_base": mae_base,
                        "mae_log1p": mae_log1p,
                        "delta_mae": mae_log1p - mae_base,
                        "wilcoxon_p_mae": float(p_mae),
                        "f2_base": f2_base,
                        "f2_log1p": f2_log1p,
                        "delta_f2": f2_log1p - f2_base,
                        "wilcoxon_p_f2": float(p_f2),
                        "cov90_base": float(g["cov90_base"].mean()),
                        "cov90_log1p": float(g["cov90_log1p"].mean()),
                        "crps_base": float(g["crps_base"].mean()),
                        "crps_log1p": float(g["crps_log1p"].mean()),
                    })
    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df.to_csv(out_dir / "table_log1p_descriptor_sensitivity.csv", index=False)
    return out_df


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_final_analysis_manifest(out_dir: Path) -> dict:
    """Record SHA-256 digests of final analysis scripts, configs, aggregated stats,
    sensitivity outputs, and generated paper tables/figures.
    """
    manifest_path = out_dir / "final_analysis_manifest.json"
    groups = {
        "scripts": sorted((ROOT / "scripts").glob("*.py")),
        "configs": sorted((ROOT / "configs").glob("*.json")),
        "final_stats": sorted((ROOT / "results" / "final_stats").glob("*")),
        "bagged_stats": sorted((ROOT / "results" / "bagged_stats").glob("*")),
        "log1p_sensitivity": sorted((ROOT / "results" / "log1p_sensitivity").glob("*.csv")),
        "paper_tables": sorted(p for p in out_dir.glob("*") if p.is_file() and p != manifest_path),
        "paper_figures": sorted((out_dir / "figures").glob("*.png")) if (out_dir / "figures").is_dir() else [],
    }
    payload = {"root": str(ROOT), "files": {}}
    for section, paths in groups.items():
        payload["files"][section] = {}
        for p in paths:
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            payload["files"][section][rel] = {
                "size_bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main():
    out_dir = ROOT / "results" / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    grp = build_lodgo_k2_group_crossover(out_dir)
    n_win = int((grp["delta_mae_assay_vs_mech"] < 0).sum())
    print(f"LODGO K=2 crossover: assay_shift_only beats mechanistic_fit on {n_win}/{len(grp)} groups "
          f"(mean delta MAE = {grp['delta_mae_assay_vs_mech'].mean():+.4f})")
    print("\nTop 8 groups benefiting most from ReleasePFN at K=2:")
    print(grp.head(8)[["target_group_id", "n_curves", "median_t2_days", "median_remaining_horizon_days",
                       "mae_pfn_assay", "mae_mech", "delta_mae_assay_vs_mech"]].to_string(index=False))
    print("\nBottom 5 groups (favoring mechanistic fit at K=2):")
    print(grp.tail(5)[["target_group_id", "n_curves", "median_t2_days", "median_remaining_horizon_days",
                       "mae_pfn_assay", "mae_mech", "delta_mae_assay_vs_mech"]].to_string(index=False))
    build_external_per_curve_table(out_dir)
    log_df = build_log1p_descriptor_sensitivity_table(out_dir)
    print(f"\nRebuilt table_log1p_descriptor_sensitivity.csv ({len(log_df)} rows)")
    manifest = write_final_analysis_manifest(out_dir)
    total_hashed = sum(len(v) for v in manifest["files"].values())
    print(f"Saved K=2 crossover, external per-curve, log1p sensitivity, and manifest ({total_hashed} files) to {out_dir}")


if __name__ == "__main__":
    main()
