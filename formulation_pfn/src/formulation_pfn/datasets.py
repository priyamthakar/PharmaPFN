"""
Read-only loaders for the 4 real formulation benchmark corpora + RDKit mixture descriptors
and deterministic study-disjoint K-shot splitting.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

LIPOSOME_PATH = Path(r"E:\Liposome Model\data\liposomedb_v0_2\public_cc_by\liposomedb_v0_2_public.csv")
MAB_VISC_PATH = Path(r"E:\mAbViscFormDB\data\exports\viscosity_benchmark.csv")
MAB_SEQ_PATH = Path(r"E:\mAbViscFormDB\data\model_inputs\sequence_viscosity.csv")
LNP_ATLAS_PATH = Path(r"D:\Python Projects\LNP-Atlas-New-Submission\lnp-cross-lab-benchmark\01_data_and_curation\LNP_Atlas_Clean_Cohort_712.csv")
LNPDB_PATH = Path(r"D:\Python Projects\LNPDB-WSP\data\LNPDB.csv")


@dataclass
class BenchmarkTask:
    name: str
    X: np.ndarray
    y: np.ndarray
    study_ids: np.ndarray
    feature_names: List[str]
    target_name: str
    row_ids: np.ndarray
    raw_formulation_hashes: np.ndarray
    packed_feature_hashes: np.ndarray
    antibody_ids: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.study_ids = _validated_ids(self.study_ids, f"{self.name}: study_id")
        self.row_ids = _validated_ids(self.row_ids, f"{self.name}: row_id")
        self.raw_formulation_hashes = _unicode_array(self.raw_formulation_hashes)
        self.packed_feature_hashes = _unicode_array(self.packed_feature_hashes)
        if self.antibody_ids is not None:
            self.antibody_ids = _unicode_array([_clean_id(value) for value in self.antibody_ids])


_MISSING_IDS = {"", "nan", "none", "null", "<na>"}
_DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)\s*", re.IGNORECASE)
_INDETERMINATE = "INDETERMINATE:all_raw_fields_missing"
_STRING_ARRAY_FIELDS = ("study_ids", "row_ids", "raw_formulation_hashes", "packed_feature_hashes")


def _clean_id(value: object) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip()
    return "" if value.casefold() in _MISSING_IDS else value


def canonicalize_doi(value: object) -> str:
    """Return a canonical study DOI, or an empty string for missing values."""
    doi = _clean_id(value).lower()
    while match := _DOI_PREFIX.match(doi):
        doi = doi[match.end():].strip()
    return _clean_id(doi)


def _unicode_array(values: object) -> np.ndarray:
    arr = np.asarray(values, dtype=str)
    assert arr.dtype.kind == "U"
    return arr


def _validated_ids(values: Iterable[object], label: str) -> np.ndarray:
    ids = [_clean_id(value) for value in values]
    for index, value in enumerate(ids):
        if not value:
            raise ValueError(f"{label} is missing at row {index}")
    return _unicode_array(ids)


def _canonical_float_array(values: np.ndarray, dtype: str) -> np.ndarray:
    arr = np.array(values, dtype=dtype, order="C", copy=True)
    arr[arr == 0] = 0
    # Write the quiet NaN payload explicitly, including on big-endian hosts.
    uint_dtype, nan_bits = ("<u4", 0x7FC00000) if dtype == "<f4" else ("<u8", 0x7FF8000000000000)
    arr.view(uint_dtype)[np.isnan(arr)] = nan_bits
    return arr


def _packed_feature_hashes(X: np.ndarray) -> np.ndarray:
    return _unicode_array([hashlib.sha256(row.tobytes()).hexdigest() for row in _canonical_float_array(X, "<f4")])


def _raw_formulation_hashes(df: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Hash named raw fields using NFC text and sorted, compact UTF-8 JSON.

    Missing fields are omitted. Field names retain the source units and text
    retains case, so this detects exact matches without guessing unit conversions.
    """
    hashes = []
    for row in df.reindex(columns=columns).itertuples(index=False, name=None):
        fields = {}
        for name, value in zip(columns, row):
            cleaned = _clean_id(value)
            if cleaned:
                fields[name] = unicodedata.normalize("NFC", cleaned)
        payload = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        hashes.append(hashlib.sha256(payload.encode("utf-8")).hexdigest() if fields else _INDETERMINATE)
    return _unicode_array(hashes)


def _make_task(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    keep: np.ndarray,
    feature_names: List[str],
    target_name: str,
    study_ids: pd.Series,
    row_ids: pd.Series,
    raw_hashes: np.ndarray,
    packed_hashes: np.ndarray,
    antibody_ids: Optional[pd.Series] = None,
) -> BenchmarkTask:
    return BenchmarkTask(
        name=name,
        X=X[keep],
        y=y[keep],
        study_ids=study_ids[keep].to_numpy(),
        feature_names=list(feature_names),
        target_name=target_name,
        row_ids=row_ids[keep].to_numpy(),
        raw_formulation_hashes=raw_hashes[keep],
        packed_feature_hashes=packed_hashes[keep],
        antibody_ids=None if antibody_ids is None else antibody_ids[keep].to_numpy(),
    )


def save_packed_task(task: BenchmarkTask, path: Path) -> None:
    """Save a benchmark using numeric and native NumPy Unicode arrays."""
    study_ids = _validated_ids(task.study_ids, f"{task.name}: study_id")
    arrays = {field: _unicode_array(getattr(task, field)) for field in _STRING_ARRAY_FIELDS}
    arrays["study_ids"] = study_ids
    if task.antibody_ids is not None:
        arrays["antibody_ids"] = _unicode_array([_clean_id(value) for value in task.antibody_ids])
    np.savez_compressed(
        path,
        X=np.asarray(task.X, dtype=np.float32),
        y=np.asarray(task.y, dtype=np.float64 if np.asarray(task.y).dtype.itemsize > 4 else np.float32),
        task_name=_unicode_array([task.name]),
        feature_names=_unicode_array(task.feature_names),
        target_name=_unicode_array([task.target_name]),
        **arrays,
    )


def load_packed_task(path: Path) -> BenchmarkTask:
    """Load a Unicode benchmark archive with object deserialization disabled."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        fields = [*_STRING_ARRAY_FIELDS, "feature_names", "target_name"]
        fields.extend(field for field in ("task_name", "antibody_ids") if field in archive)
        arrays = {}
        for field in fields:
            arr = archive[field]
            if arr.dtype.kind != "U" or arr.ndim != 1:
                raise ValueError(f"{path.name}: {field} must be a one-dimensional Unicode array")
            arrays[field] = arr
        name = arrays.pop("task_name", _unicode_array([path.stem])).item()
        X, y = archive["X"], archive["y"]
        if X.ndim != 2 or y.shape != (len(X),):
            raise ValueError(f"{path.name}: X and y must have shapes (n_rows, n_features) and (n_rows,)")
        feature_names = arrays.pop("feature_names").tolist()
        target_name = arrays.pop("target_name").item()
        if len(feature_names) != X.shape[1]:
            raise ValueError(f"{path.name}: feature_names length does not match X")
        for field, arr in arrays.items():
            if len(arr) != len(X):
                raise ValueError(f"{path.name}: {field} length does not match X")
        return BenchmarkTask(name=name, X=X, y=y, feature_names=feature_names, target_name=target_name, **arrays)


def load_packed_tasks(benchmark_dir: Path) -> Dict[str, BenchmarkTask]:
    """Load all packed tasks in filename order, keyed by task name."""
    tasks = {}
    for path in sorted(Path(benchmark_dir).glob("*.npz")):
        task = load_packed_task(path)
        if task.name in tasks:
            raise ValueError(f"Duplicate packed task name: {task.name}")
        tasks[task.name] = task
    return tasks


@lru_cache(maxsize=8192)
def _rdkit_8d(smiles: str) -> Tuple[float, ...]:
    if not smiles or not isinstance(smiles, str):
        return (np.nan,) * 8
    parts = [p.strip() for p in re.split(r"[|;]", smiles) if p.strip()]
    vecs = []
    for p in parts:
        mol = Chem.MolFromSmiles(p)
        if mol is None:
            continue
        vecs.append(
            (
                float(Descriptors.MolWt(mol)),
                float(Descriptors.MolLogP(mol)),
                float(Descriptors.TPSA(mol)),
                float(Descriptors.NumHDonors(mol)),
                float(Descriptors.NumHAcceptors(mol)),
                float(Descriptors.NumRotatableBonds(mol)),
                float(Descriptors.RingCount(mol)),
                float(Descriptors.FractionCSP3(mol)),
            )
        )
    if not vecs:
        return (np.nan,) * 8
    arr = np.mean(np.asarray(vecs, dtype=np.float64), axis=0)
    return tuple(float(v) for v in arr)


def _featurize_smiles_series(series: pd.Series, prefix: str) -> Tuple[np.ndarray, List[str]]:
    names = [f"{prefix}_{d}" for d in ("mw", "logp", "tpsa", "hbd", "hba", "rotb", "rings", "fsp3")]
    mat = np.array([_rdkit_8d(str(v) if pd.notna(v) else "") for v in series], dtype=np.float32).reshape(-1, 8)
    return mat, names


def _parse_numeric_shear(val: object) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    try:
        return float(s)
    except ValueError:
        pass
    m = re.match(r"^([0-9eE.+_-]+)-([0-9eE.+_-]+)$", s)
    if m:
        try:
            a, b = float(m.group(1)), float(m.group(2))
            return 0.5 * (a + b)
        except ValueError:
            return np.nan
    return np.nan


def _protein_seq_features(heavy: str, light: str, ph: float) -> Tuple[float, ...]:
    seq = (str(heavy) if pd.notna(heavy) else "") + (str(light) if pd.notna(light) else "")
    seq = re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", seq.upper())
    if len(seq) < 20:
        return (np.nan,) * 5
    n = float(len(seq))
    arom = sum(seq.count(a) for a in "FWY") / n
    hydro = sum(seq.count(a) for a in "AILMFWV") / n
    # Approximate net charge at buffer pH using standard sidechain pKa values
    p_val = float(ph) if np.isfinite(ph) else 6.0
    pos = (
        seq.count("K") / (1.0 + 10.0 ** (p_val - 10.5))
        + seq.count("R") / (1.0 + 10.0 ** (p_val - 12.5))
        + seq.count("H") / (1.0 + 10.0 ** (p_val - 6.0))
    )
    neg = (
        seq.count("D") / (1.0 + 10.0 ** (3.9 - p_val))
        + seq.count("E") / (1.0 + 10.0 ** (4.2 - p_val))
    )
    net_charge = pos - neg
    charge_density = net_charge / n
    return (n, float(arom), float(hydro), float(net_charge), float(charge_density))


def _encode_cat_codes(series: pd.Series) -> np.ndarray:
    """Assign sorted category codes over the whole input corpus before splitting.

    The vocabulary is shared by all folds and uses no outcomes. Missing values
    stay NaN. These fixed codes are part of the packed predictor vector.
    """
    s = series.astype("string").fillna("__MISSING__")
    codes, _ = pd.factorize(s, sort=True)
    out = codes.astype(np.float32)
    out[s == "__MISSING__"] = np.nan
    return out


def load_liposomedb_tasks(path: Path = LIPOSOME_PATH) -> List[BenchmarkTask]:
    """Pack endpoints with a sorted categorical vocabulary fit on the full corpus."""
    df = pd.read_csv(path, low_memory=False)
    study_ids = df["source_doi"].map(canonicalize_doi)

    lip_mat, lip_names = _featurize_smiles_series(df["lipid_smiles_canonical"], "lipid")
    crg_mat, crg_names = _featurize_smiles_series(df["cargo_smiles_canonical"], "cargo")
    proc_cols = ["flow_rate_ratio_aq_org", "total_flow_rate_ml_min", "temperature_c", "ph"]
    proc_mat = df[proc_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    cat_cols = ["has_lipid_mixture", "protocol_family", "preparation_method", "cargo_class"]
    cat_mat = np.column_stack(
        [
            pd.to_numeric(df["has_lipid_mixture"].astype(float), errors="coerce").to_numpy(dtype=np.float32),
            _encode_cat_codes(df["protocol_family"]),
            _encode_cat_codes(df["preparation_method"]),
            _encode_cat_codes(df["cargo_class"]),
        ]
    )

    X_all = np.hstack([lip_mat, crg_mat, proc_mat, cat_mat]).astype(np.float32)
    feat_names = lip_names + crg_names + proc_cols + cat_cols
    raw_hashes = _raw_formulation_hashes(df, [
        "lipid_composition_raw", "lipid_names_canonical", "lipid_smiles_canonical",
        "cargo_name_raw", "cargo_name_canonical", "cargo_smiles_canonical",
        "loading_mode", "protocol_family", "preparation_method", *proc_cols,
    ])
    packed_hashes = _packed_feature_hashes(X_all)

    tasks: List[BenchmarkTask] = []
    for ep_col, task_name in [
        ("particle_size_nm", "liposomedb_size_nm"),
        ("pdi", "liposomedb_pdi"),
        ("zeta_potential_mv", "liposomedb_zeta_mv"),
        ("encapsulation_efficiency_pct", "liposomedb_ee_pct"),
    ]:
        y_raw = pd.to_numeric(df[ep_col], errors="coerce").to_numpy(dtype=np.float32)
        valid = np.isfinite(y_raw)
        tasks.append(
            _make_task(
                task_name, X_all, y_raw, valid, feat_names, ep_col,
                study_ids, df["record_id"], raw_hashes, packed_hashes,
            )
        )
    return tasks


def load_mabvisc_tasks(bench_path: Path = MAB_VISC_PATH, seq_path: Path = MAB_SEQ_PATH) -> List[BenchmarkTask]:
    """Pack viscosity with sorted category codes across baseline-eligible rows."""
    df = pd.read_csv(bench_path, low_memory=False)
    df = df[df["baseline_include"] == True].copy().reset_index(drop=True)  # noqa: E712

    # Merge heavy/light sequences when available
    if seq_path.exists():
        seq_df = pd.read_csv(seq_path, usecols=["measurement_id", "heavy_sequence", "light_sequence"], low_memory=False)
        seq_df = seq_df.drop_duplicates("measurement_id")
        df = df.merge(seq_df, on="measurement_id", how="left")
    else:
        df["heavy_sequence"] = np.nan
        df["light_sequence"] = np.nan

    num_cols = [
        "antibody_concentration_mg_ml",
        "viscosity_temperature_C",
        "pH",
        "buffer_concentration_mM",
        "salt_concentration_mM",
        "ionic_strength_mM",
    ]
    num_mat = df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    shear = np.array([_parse_numeric_shear(v) for v in df["shear_rate_s_inv"]], dtype=np.float32).reshape(-1, 1)

    seq_mat = np.array(
        [
            _protein_seq_features(h, l, ph)
            for h, l, ph in zip(df["heavy_sequence"], df["light_sequence"], pd.to_numeric(df["pH"], errors="coerce"))
        ],
        dtype=np.float32,
    ).reshape(-1, 5)
    seq_names = ["seq_len", "seq_arom_frac", "seq_hydro_frac", "seq_net_charge", "seq_charge_density"]

    # Excipient presence indicators from component_names
    comp = df["component_names"].fillna("").astype(str).str.lower()
    exc_cols = ["has_histidine", "has_arginine", "has_sucrose", "has_trehalose", "has_polysorbate", "has_nacl"]
    exc_mat = np.column_stack(
        [
            comp.str.contains("histidine").to_numpy(dtype=np.float32),
            comp.str.contains("arginine").to_numpy(dtype=np.float32),
            comp.str.contains("sucrose").to_numpy(dtype=np.float32),
            comp.str.contains("trehalose").to_numpy(dtype=np.float32),
            comp.str.contains("polysorbate").to_numpy(dtype=np.float32),
            comp.str.contains("sodium chloride|nacl").to_numpy(dtype=np.float32),
        ]
    )
    cat_mat = np.column_stack(
        [
            _encode_cat_codes(df["buffer_name"]),
            _encode_cat_codes(df["salt_name"]),
            _encode_cat_codes(df["viscosity_method"]),
        ]
    )

    X_all = np.hstack([num_mat, shear, seq_mat, exc_mat, cat_mat]).astype(np.float32)
    feat_names = num_cols + ["shear_rate_s_inv"] + seq_names + exc_cols + ["buffer_name", "salt_name", "viscosity_method"]
    y_raw = pd.to_numeric(df["log10_viscosity_cP"], errors="coerce").to_numpy(dtype=np.float32)
    valid = np.isfinite(y_raw)
    raw_hashes = _raw_formulation_hashes(df, [
        "antibody_name", "buffer_name", "salt_name", "component_names",
        "component_concentrations", "shear_rate_s_inv", "viscosity_method", *num_cols,
    ])

    return [
        _make_task(
            "mabvisc_log10_cp_by_source", X_all, y_raw, valid, feat_names, "log10_viscosity_cP",
            df["source_family_id"], df["measurement_id"], raw_hashes, _packed_feature_hashes(X_all),
            df.get("antibody_id", pd.Series("", index=df.index)),
        )
    ]


def _parse_molar_ratios(series: pd.Series) -> np.ndarray:
    out = np.full((len(series), 4), np.nan, dtype=np.float32)
    for i, val in enumerate(series):
        if pd.isna(val):
            continue
        parts = [p.strip() for p in str(val).split(":")]
        if len(parts) != 4:
            continue
        try:
            nums = np.array([float(x) for x in parts], dtype=np.float32)
            s = float(nums.sum())
            out[i] = nums / s if s > 0 else nums
        except ValueError:
            continue
    return out


def load_lnp_atlas_tasks(path: Path = LNP_ATLAS_PATH) -> List[BenchmarkTask]:
    df = pd.read_csv(path, low_memory=False)
    study_ids = df.get("paper_doi", pd.Series("", index=df.index)).map(canonicalize_doi)
    if "study" in df:
        study_ids = study_ids.where(study_ids.ne(""), df["study"].map(canonicalize_doi))
    ion_mat, ion_names = _featurize_smiles_series(df["clean_ionizable_smiles"], "ion")
    hlp_mat, hlp_names = _featurize_smiles_series(df["clean_helper_smiles"], "hlp")
    peg_mat, peg_names = _featurize_smiles_series(df["clean_peg_smiles"], "peg")
    ratios = _parse_molar_ratios(df["lipid_molar_ratio"])
    ratio_names = ["mol_frac_ion", "mol_frac_hlp", "mol_frac_chol", "mol_frac_peg"]
    proc_cols = ["Process_FlowRate_clean", "Process_Ratio_AqOrg_clean", "Process_pH_clean", "Process_Is_Microfluidic_clean"]
    proc_mat = df[proc_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    X_all = np.hstack([ratios, proc_mat, ion_mat, hlp_mat, peg_mat]).astype(np.float32)
    feat_names = ratio_names + proc_cols + ion_names + hlp_names + peg_names
    raw_hashes = _raw_formulation_hashes(df, [
        "ionizable_lipid_original", "helper_lipid_original", "sterol_lipid_original", "peg_lipid_original",
        "ionizable_lipid", "helper_lipid", "sterol_lipid", "peg_lipid",
        "ionizable_lipid_smiles", "helper_lipid_smiles", "sterol_lipid_smiles", "peg_lipid_smiles",
        "lipid_molar_ratio", "nucleic_acid_sequence", "target_type",
        "synth_method_raw", "tfr_raw", "frr_raw", "aq_raw",
    ])
    packed_hashes = _packed_feature_hashes(X_all)

    tasks: List[BenchmarkTask] = []
    for ep_col, task_name in [
        ("size_nm_clean", "lnp_atlas_size_nm"),
        ("pdi_std", "lnp_atlas_pdi"),
        ("encapsulation_efficiency_percent_std", "lnp_atlas_ee_pct"),
    ]:
        y_raw = pd.to_numeric(df[ep_col], errors="coerce").to_numpy(dtype=np.float32)
        valid = np.isfinite(y_raw)
        tasks.append(
            _make_task(
                task_name, X_all, y_raw, valid, feat_names, ep_col,
                study_ids, df["lnp_id"], raw_hashes, packed_hashes,
            )
        )
    return tasks


def load_lnpdb_tasks(path: Path = LNPDB_PATH) -> List[BenchmarkTask]:
    """Pack one homogeneous assay with sorted categories across its full cohort."""
    df = pd.read_csv(path, low_memory=False)
    df = df[df["Experiment_method"] == "luminescence_normalized"].copy().reset_index(drop=True)

    num_cols = [
        "IL_molratio",
        "IL_to_nucleicacid_massratio",
        "IL_to_nucleicacid_chargeratio",
        "HL_molratio",
        "CHL_molratio",
        "PEG_molratio",
        "fifthcomponent_molratio",
        "Dose_ug_nucleicacid",
        "Heavy.Atoms",
        "Rings",
        "Aromatic.Rings",
        "Rotatable.Bonds",
        "van.der.Waals.Molecular.Volume",
        "Topological.Polar.Surface.Area",
        "Hydrogen.Bond.Donors",
        "Hydrogen.Bond.Acceptors",
        "LogP",
        "Molar.Refractivity",
        "Fraction.sp3.Carbons",
        "sp3.Carbons",
        "Nitrogen.Count",
        "Molecular.Weight",
        "has_ester",
        "has_carbonate",
        "has_disulfide",
    ]
    num_mat = df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    cat_cols = ["Model_type", "Route_of_administration", "Cargo", "Mixing_method", "Aqueous_buffer"]
    cat_mat = np.column_stack([_encode_cat_codes(df[c]) for c in cat_cols])

    X_all = np.hstack([num_mat, cat_mat]).astype(np.float32)
    feat_names = num_cols + cat_cols
    y_raw = pd.to_numeric(df["Experiment_value"], errors="coerce").to_numpy(dtype=np.float32)
    # Explicitly drop rows without a study key before converting IDs to Unicode.
    study_ids = df["Publication_PMID"].map(_clean_id)
    valid = np.isfinite(y_raw) & study_ids.ne("").to_numpy()
    raw_hashes = _raw_formulation_hashes(df, [
        "IL_name", "IL_SMILES", "IL_protonated_SMILES", "IL_head_name", "IL_head_SMILES",
        "IL_linker_name", "IL_linker_SMILES",
        *[f"IL_tail{i}_{field}" for i in range(1, 5) for field in ("name", "SMILES")],
        "HL_name", "HL_SMILES", "CHL_name", "CHL_SMILES", "PEG_name", "PEG_SMILES",
        "fifthcomponent_name", "fifthcomponent_SMILES", *num_cols[:8], *cat_cols,
        "Dialysis_buffer", "Cargo_type", "Model", "Model_target",
    ])

    return [
        _make_task(
            "lnpdb_luminescence_norm", X_all, y_raw, valid, feat_names, "Experiment_value",
            study_ids, df["LNP_ID"], raw_hashes, _packed_feature_hashes(X_all),
        )
    ]


def load_all_real_tasks() -> List[BenchmarkTask]:
    return (
        load_liposomedb_tasks()
        + load_mabvisc_tasks()
        + load_lnp_atlas_tasks()
        + load_lnpdb_tasks()
    )


def iter_cross_lab_kshot_splits(
    task: BenchmarkTask,
    ks: Sequence[int] = (0, 1, 3, 5, 10),
    min_study_rows: int = 15,
    seeds: Sequence[int] = (42, 43, 44),
    max_source_rows: int = 256,
) -> Iterator[Dict[str, object]]:
    """Generate study-disjoint folds with a fixed query pool and nested support."""
    yield from make_cross_lab_kshot_splits(
        [task], ks=ks, min_study_rows=min_study_rows, seeds=seeds, max_source_rows=max_source_rows,
    )["splits"]


def subsample_source_indices(
    src_indices: np.ndarray, study_ids: np.ndarray, max_source_rows: int, rng: np.random.Generator,
) -> np.ndarray:
    """Shuffle studies and their rows, then sample in study round-robin order."""
    if max_source_rows < 1:
        raise ValueError("max_source_rows must be at least 1")
    grouped = defaultdict(list)
    for idx in src_indices:
        grouped[study_ids[idx]].append(idx)
    study_order = rng.permutation(sorted(grouped))[:max_source_rows]
    queues = deque(deque(rng.permutation(grouped[study])) for study in study_order)
    selected = []
    while queues and len(selected) < max_source_rows:
        rows = queues.popleft()
        selected.append(rows.popleft())
        if rows:
            queues.append(rows)
    return np.asarray(selected, dtype=np.intp)


def task_fingerprint(task: BenchmarkTask) -> str:
    """Hash ordered task identity, row/study IDs, float32 predictors, and outcomes."""
    metadata = json.dumps(
        [task.name, _unicode_array(task.row_ids).tolist(), _unicode_array(task.study_ids).tolist(),
         np.shape(task.X), np.shape(task.y)],
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(len(metadata).to_bytes(8, "little"))
    digest.update(metadata)
    digest.update(_canonical_float_array(task.X, "<f4").tobytes())
    digest.update(_canonical_float_array(task.y, "<f8").tobytes())
    return digest.hexdigest()


def _task_map(tasks) -> Dict[str, BenchmarkTask]:
    if isinstance(tasks, BenchmarkTask):
        return {tasks.name: tasks}
    values = tasks.values() if isinstance(tasks, Mapping) else tasks
    by_name = {}
    for task in values:
        if task.name in by_name:
            raise ValueError(f"Duplicate task name: {task.name}")
        by_name[task.name] = task
    return by_name


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _split_settings(ks, seeds, max_source_rows) -> Tuple[List[int], List[int], int]:
    ks, seeds = list(ks), list(seeds)
    for name, values in (("ks", ks), ("seeds", seeds)):
        if not values or any(not _is_int(v) or v < 0 for v in values) or len(set(values)) != len(values):
            raise ValueError(f"{name} must contain unique nonnegative integers")
    if not _is_int(max_source_rows) or max_source_rows < 1:
        raise ValueError("max_source_rows must be a positive integer")
    return sorted(map(int, ks)), list(map(int, seeds)), int(max_source_rows)


def _fold_id(task_name: str, target_study: str, seed: int, k: int) -> str:
    return f"{task_name}::study={target_study}::seed={seed}::k={k}"


def _new_manifest(tasks, ks, seeds, max_source_rows) -> dict:
    ks, seeds, max_source_rows = _split_settings(ks, seeds, max_source_rows)
    return {
        "schema_version": "2.0",
        "max_source_rows": max_source_rows,
        "ks": ks,
        "seeds": seeds,
        "task_fingerprints": {name: task_fingerprint(task) for name, task in tasks.items()},
        "splits": [],
    }


def _append_task_splits(manifest, task, min_study_rows, antibody_ids=None, exclude_unknown_source=False):
    if not _is_int(min_study_rows) or min_study_rows < 1:
        raise ValueError("min_study_rows must be a positive integer")
    study_ids = _validated_ids(task.study_ids, f"{task.name}: study_id")
    grouped = defaultdict(list)
    for idx, study in enumerate(study_ids):
        grouped[study].append(idx)
    max_k = max(manifest["ks"])
    retained_counts, excluded_counts = [], Counter()
    for study, rows in sorted(grouped.items()):
        fold_count = len(manifest["seeds"]) * len(manifest["ks"])
        if len(rows) < min_study_rows or len(rows) <= max_k:
            excluded_counts["insufficient_target_rows"] += fold_count
            continue
        src = np.flatnonzero(study_ids != study)
        n_source_study_disjoint = len(src)
        if antibody_ids is not None:
            # At max K, support and query partition all rows in the held-out study.
            target_antibodies = np.unique(antibody_ids[rows])
            target_antibodies = target_antibodies[target_antibodies != ""]
            keep = ~np.isin(antibody_ids[src], target_antibodies)
            if exclude_unknown_source:
                keep &= antibody_ids[src] != ""
            src = src[keep]
        if not len(src):
            reason = "no_antibody_disjoint_source" if n_source_study_disjoint else "no_study_disjoint_source"
            excluded_counts[reason] += fold_count
            continue

        for seed in manifest["seeds"]:
            digest = hashlib.sha256(f"{task.name}:{study}:{seed}".encode("utf-8")).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:4], "little"))
            target = rng.permutation(rows)
            query = target[max_k:].tolist()
            sampled = subsample_source_indices(src, study_ids, manifest["max_source_rows"], rng).tolist()
            for k in manifest["ks"]:
                manifest["splits"].append({
                    "fold": _fold_id(task.name, study, seed, k),
                    "task_name": task.name,
                    "target_study": str(study),
                    "seed": seed,
                    "k": k,
                    "src_indices": sampled.copy(),
                    "support_indices": target[:k].tolist(),
                    "query_indices": query.copy(),
                })
            if antibody_ids is not None:
                retained_counts.append({
                    "target_study": str(study), "seed": seed,
                    "n_source_study_disjoint": n_source_study_disjoint,
                    "n_source_after_antibody_filter": len(src),
                    "n_source_retained": len(sampled),
                })
    return retained_counts, dict(excluded_counts)


def make_cross_lab_kshot_splits(
    tasks,
    ks: Sequence[int] = (0, 1, 3, 5, 10),
    min_study_rows: int = 15,
    seeds: Sequence[int] = (42, 43, 44),
    max_source_rows: int = 256,
) -> dict:
    """Build a JSON-ready v2 manifest from a task, task sequence, or task mapping."""
    tasks = _task_map(tasks)
    manifest = _new_manifest(tasks, ks, seeds, max_source_rows)
    for _, task in sorted(tasks.items()):
        _append_task_splits(manifest, task, min_study_rows)
    return manifest


def make_antibody_disjoint_splits(
    task: BenchmarkTask,
    ks: Sequence[int] = (0, 1, 3, 5, 10),
    min_study_rows: int = 15,
    seeds: Sequence[int] = (42, 43, 44),
    max_source_rows: int = 256,
    exclude_unknown_source: bool = False,
) -> Tuple[dict, dict]:
    """Hold out the target study and its known antibodies across all K values.

    Empty IDs never identify an antibody match. Unknown source IDs are retained
    by default, and the audit records the selected policy.
    """
    if task.name != "mabvisc_log10_cp_by_source" or task.antibody_ids is None:
        raise ValueError("Antibody-disjoint splits require mabvisc_log10_cp_by_source with antibody_ids")
    if np.shape(task.antibody_ids) != (len(task.X),):
        raise ValueError("antibody_ids length does not match the task row count")
    antibody_ids = _unicode_array([_clean_id(value) for value in task.antibody_ids])
    manifest = _new_manifest({task.name: task}, ks, seeds, max_source_rows)
    retained, excluded = _append_task_splits(
        manifest, task, min_study_rows, antibody_ids, exclude_unknown_source,
    )
    return manifest, {
        "exclude_unknown_source": bool(exclude_unknown_source),
        "retained_source_counts": retained,
        "n_retained_folds": len(manifest["splits"]),
        "n_excluded_folds": sum(excluded.values()),
        "excluded_folds_by_reason": excluded,
    }


def _validated_split_indices(split, field, n_rows, fold) -> list:
    indices = split.get(field)
    if not isinstance(indices, list) or any(not _is_int(idx) for idx in indices):
        raise ValueError(f"{fold}: {field} must be a list of integer row indices")
    for idx in indices:
        if not 0 <= idx < n_rows:
            raise ValueError(f"{fold}: {field} contains out-of-bounds index {idx} for {n_rows} rows")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{fold}: {field} contains duplicate indices")
    return indices


def validate_split_manifest(manifest, tasks, expected_tasks=None) -> None:
    """Raise a diagnostic ValueError for an invalid, stale, or inconsistent v2 manifest."""
    if not isinstance(manifest, Mapping) or manifest.get("schema_version") != "2.0":
        raise ValueError("split manifest schema_version must be '2.0'")
    for field, kind in (("ks", list), ("seeds", list), ("task_fingerprints", Mapping), ("splits", list)):
        if not isinstance(manifest.get(field), kind):
            raise ValueError(f"split manifest {field} must be a {kind.__name__}")
    ks, seeds, cap = _split_settings(manifest["ks"], manifest["seeds"], manifest.get("max_source_rows"))
    tasks = _task_map(tasks)
    fingerprints = manifest["task_fingerprints"]
    studies = {}
    for name, fingerprint in fingerprints.items():
        if name not in tasks:
            raise ValueError(f"Unknown task in task_fingerprints: {name}")
        task = tasks[name]
        if fingerprint != task_fingerprint(task):
            raise ValueError(f"Task fingerprint mismatch: {name}")
        studies[name] = _validated_ids(task.study_ids, f"{name}: study_id")

    seen_folds, seen_tasks, groups = set(), set(), defaultdict(dict)
    for split in manifest["splits"]:
        if not isinstance(split, Mapping):
            raise ValueError("Each split must be a mapping")
        fold, name, target, seed, k = (split.get(key) for key in ("fold", "task_name", "target_study", "seed", "k"))
        if not isinstance(name, str) or name not in tasks:
            raise ValueError(f"{fold}: unknown task {name!r}")
        if name not in fingerprints:
            raise ValueError(f"{fold}: missing task fingerprint for {name}")
        if not isinstance(target, str) or _clean_id(target) != target or not target:
            raise ValueError(f"{fold}: invalid target_study {target!r}")
        if not _is_int(seed) or seed not in seeds or not _is_int(k) or k not in ks:
            raise ValueError(f"{fold}: k and seed must belong to the manifest ks and seeds")
        if not isinstance(fold, str) or not fold.strip():
            raise ValueError("Each split must have a nonempty string fold ID")
        if fold in seen_folds:
            raise ValueError(f"{fold}: duplicate fold ID")
        seen_folds.add(fold)
        seen_tasks.add(name)

        n_rows = len(tasks[name].X)
        fields = ("src_indices", "support_indices", "query_indices")
        src, support, query = [_validated_split_indices(split, field, n_rows, fold) for field in fields]
        for left, right, a, b in (
            (fields[0], fields[1], src, support),
            (fields[0], fields[2], src, query),
            (fields[1], fields[2], support, query),
        ):
            overlap = set(a).intersection(b)
            if overlap:
                raise ValueError(f"{fold}: {left} and {right} overlap at index {min(overlap)}")
        if not 1 <= len(src) <= cap:
            raise ValueError(f"{fold}: src_indices must contain between 1 and {cap} rows")
        if len(support) != k:
            raise ValueError(f"{fold}: support_indices must contain k={k} rows, found {len(support)}")
        if not query:
            raise ValueError(f"{fold}: query_indices must contain at least one row")
        for field, indices, is_target in zip(fields, (src, support, query), (False, True, True)):
            bad = [idx for idx in indices if (studies[name][idx] == target) != is_target]
            if bad:
                condition = "must belong to" if is_target else "must be outside"
                raise ValueError(f"{fold}: {field} index {bad[0]} {condition} target_study {target!r}")
        group = groups[name, target, seed]
        if k in group:
            raise ValueError(f"{fold}: duplicate split for task, target study, seed and k")
        group[k] = (fold, src, support, query)

    for (name, target, seed), group in groups.items():
        if set(group) != set(ks):
            raise ValueError(f"{name}::study={target}::seed={seed}: missing k values {sorted(set(ks) - set(group))}")
        _, first_src, _, first_query = group[ks[0]]
        _, _, last_support, _ = group[ks[-1]]
        for k, (fold, src, support, query) in group.items():
            if src != first_src or query != first_query:
                raise ValueError(f"{fold}: src_indices and query_indices must be identical across k")
            if support != last_support[:k]:
                raise ValueError(f"{fold}: support_indices must be nested prefixes across k")
    if expected_tasks is not None:
        expected = {expected_tasks} if isinstance(expected_tasks, str) else set(expected_tasks)
        missing = expected - seen_tasks
        if missing:
            raise ValueError(f"Missing expected tasks in splits: {', '.join(sorted(missing))}")


_COLLISION_COUNTS = (
    "row_id_intersection_count", "shared_raw_hashes", "shared_packed_hashes",
    "n_evaluation_rows", "affected_raw_rows", "affected_packed_rows", "affected_rows",
    "n_query", "affected_raw_query_rows", "affected_packed_query_rows", "affected_query_rows",
    "raw_colliding_pairs", "packed_colliding_pairs", "both_match_pairs",
    "packed_only_pairs", "raw_only_pairs", "indeterminate_raw_pairs",
)
_PAIR_COUNTS = _COLLISION_COUNTS[-6:]


def _known_raw_hash(value: str) -> bool:
    return bool(value) and not value.startswith("INDETERMINATE:")


def get_non_duplicate_query_mask(
    task: BenchmarkTask, src_indices: Sequence[int], query_indices: Sequence[int],
) -> np.ndarray:
    """Keep query rows with no determinate raw match in the given source rows."""
    source_hashes = {task.raw_formulation_hashes[idx] for idx in src_indices}
    source_hashes = {value for value in source_hashes if _known_raw_hash(value)}
    return np.asarray([task.raw_formulation_hashes[idx] not in source_hashes for idx in query_indices], dtype=bool)


def _audit_boundary(task, left, right, context, n_query):
    left_row_ids = set(task.row_ids[left])
    intersecting = left_row_ids.intersection(task.row_ids[right])
    if intersecting:
        raise AssertionError(f"{context['fold']} {context['boundary']}: row-ID intersection contains {min(intersecting)!r}")

    left_raw = task.raw_formulation_hashes[left]
    left_packed = task.packed_feature_hashes[left]
    raw_counts, packed_counts, joint_counts, unknown_counts = Counter(), Counter(left_packed), Counter(), Counter()
    for raw, packed in zip(left_raw, left_packed):
        if _known_raw_hash(raw):
            raw_counts[raw] += 1
            joint_counts[raw, packed] += 1
        else:
            unknown_counts[packed] += 1

    is_test = context["boundary"].endswith("-test")
    raw_shared, packed_shared, rows = set(), set(), []
    totals = Counter(dict.fromkeys(_COLLISION_COUNTS, 0))
    totals.update(n_evaluation_rows=len(right), n_query=n_query)
    for index in right:
        raw, packed = task.raw_formulation_hashes[index], task.packed_feature_hashes[index]
        raw_pairs, packed_pairs = raw_counts[raw], packed_counts[packed]
        if not (raw_pairs or packed_pairs):
            continue
        both = joint_counts[raw, packed]
        indeterminate = unknown_counts[packed] if _known_raw_hash(raw) else packed_pairs
        pairs = dict(zip(_PAIR_COUNTS, (
            raw_pairs, packed_pairs, both, packed_pairs - both - indeterminate, raw_pairs - both, indeterminate,
        )))
        if raw_pairs:
            raw_shared.add(raw)
        if packed_pairs:
            packed_shared.add(packed)
        totals.update(pairs)
        totals.update(affected_rows=1, affected_raw_rows=bool(raw_pairs), affected_packed_rows=bool(packed_pairs))
        rows.append({
            **context, "row_index": index, "row_id": str(task.row_ids[index]), "is_query": is_test,
            "raw_formulation_hash": str(raw), "packed_feature_hash": str(packed), **pairs,
        })
    totals["shared_raw_hashes"] = len(raw_shared)
    totals["shared_packed_hashes"] = len(packed_shared)
    if is_test:
        for field in ("affected", "affected_raw", "affected_packed"):
            totals[f"{field}_query_rows"] = totals[f"{field}_rows"]
    return {**context, **totals}, rows


def audit_manifest_collisions(manifest, tasks) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Audit the three boundaries in every fold of a validated v2 manifest.

    The fold table has one record per boundary. The row table has one record
    per affected support or query row and boundary, with counts of matching
    rows on the other side. Agreement counts partition the union of matching
    pairs. Indeterminate raw pairs match on packed predictors and have at
    least one unknown raw hash. Boundary totals count repeated fold exposures.
    """
    tasks = _task_map(tasks)
    validate_split_manifest(manifest, tasks)
    per_fold, row_level = [], []
    unique_query_hits = {name: set() for name in ("raw", "packed", "either")}
    boundaries = (
        ("source-support", "src_indices", "support_indices"),
        ("source-test", "src_indices", "query_indices"),
        ("support-test", "support_indices", "query_indices"),
    )
    context_keys = ("fold", "task_name", "target_study", "seed", "k", "boundary")
    n_query = 0
    for split in manifest["splits"]:
        task = tasks[split["task_name"]]
        n_query += len(split["query_indices"])
        context = {key: split[key] for key in context_keys[:-1]}
        for boundary, left, right in boundaries:
            metrics, rows = _audit_boundary(
                task, split[left], split[right], {**context, "boundary": boundary}, len(split["query_indices"]),
            )
            per_fold.append(metrics)
            row_level.extend(rows)
            if boundary.endswith("-test"):
                for row in rows:
                    key = (split["fold"], row["row_index"])
                    unique_query_hits["either"].add(key)
                    if row["raw_colliding_pairs"]:
                        unique_query_hits["raw"].add(key)
                    if row["packed_colliding_pairs"]:
                        unique_query_hits["packed"].add(key)

    per_fold_df = pd.DataFrame(per_fold, columns=[*context_keys, *_COLLISION_COUNTS])
    row_level_df = pd.DataFrame(
        row_level, columns=[
            *context_keys, "row_index", "row_id", "is_query",
            "raw_formulation_hash", "packed_feature_hash", *_PAIR_COUNTS,
        ],
    )
    summary = {
        "n_folds": len(manifest["splits"]),
        "n_query": n_query,
        "affected_query_rows": len(unique_query_hits["either"]),
        "affected_raw_query_rows": len(unique_query_hits["raw"]),
        "affected_packed_query_rows": len(unique_query_hits["packed"]),
        "by_boundary": {
            boundary: {
                field: int(total)
                for field, total in per_fold_df.loc[per_fold_df["boundary"] == boundary, list(_COLLISION_COUNTS)].sum().items()
            }
            for boundary, _, _ in boundaries
        },
    }
    return per_fold_df, row_level_df, summary
