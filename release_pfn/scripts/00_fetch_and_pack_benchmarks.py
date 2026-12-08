"""Fetch, validate and freeze the ReleasePFN evaluation benchmarks."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from release_pfn.datasets import (
    ReleaseDataset, audit_split_leakage, build_eval_splits, save_release_dataset,
)

RAW = ROOT / "data" / "raw"
PACKED = ROOT / "data" / "benchmarks"
MICROSPHERE_CSV = Path(r"E:\Microsphere model\data\curated\microsphere_llm_release_rows.csv")
GITHUB = "https://raw.githubusercontent.com/the-matter-lab/long-acting-injectables/main"
ZENODO = "https://zenodo.org/api/records/7309021/files"
FEATURES = (
    "LA/GA", "Polymer_MW", "CL Ratio", "Drug_Tm", "Drug_Pka",
    "Initial D/M ratio", "DLC", "SA-V", "SE", "Drug_Mw",
    "Drug_TPSA", "Drug_NHA", "Drug_LogP",
)
MILESTONES = ("T=0.25", "T=0.5", "T=1.0")
KEY = ["Experimental_index", "Time"]
BANNIGAN_DOI = "10.1038/s41467-022-35343-w"
DAYS_PER_UNIT = {
    "min": 1 / 1440, "h": 1 / 24, "hr": 1 / 24, "hour": 1 / 24, "hours": 1 / 24,
    "d": 1, "day": 1, "days": 1, "wk": 7, "week": 7, "weeks": 7,
}


def read_workbook(content):
    """Read the first worksheet of the published single-sheet OOXML exports."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(BytesIO(content)) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            table = ET.fromstring(book.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in item.findall(".//s:t", ns))
                       for item in table]
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall("s:sheetData/s:row", ns):
        values = []
        for cell in row.findall("s:c", ns):
            col = 0
            for letter in re.match(r"[A-Z]+", cell.attrib["r"]).group():
                col = col * 26 + ord(letter) - ord("A") + 1
            values.extend([None] * (col - len(values)))
            kind = cell.get("t")
            value = cell.findtext("s:v", namespaces=ns)
            if kind == "s":
                value = strings[int(value)]
            elif kind == "inlineStr":
                value = "".join(t.text or "" for t in cell.findall(".//s:t", ns))
            values[col - 1] = value
        rows.append(values)
    return pd.DataFrame(rows[1:], columns=rows[0])


def fetch_bannigan(name, urls):
    required = ["Experimental_index", "DP_Group", "Time", "Release", *FEATURES]
    errors = []
    for url in urls:
        try:
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            content = response.content
            if content.startswith(b"PK\x03\x04"):
                frame = read_workbook(content)
                file_format = "xlsx"
            else:
                separator = "\t" if url.split("/")[-2].endswith(".tsv") or url.endswith(".tsv") else ","
                frame = pd.read_csv(BytesIO(content), sep=separator, encoding="utf-8-sig")
                file_format = "tsv" if separator == "\t" else "csv"
            if not set(required).issubset(frame.columns):
                raise ValueError("benchmark columns missing")
            frame = frame.drop(columns=list(MILESTONES), errors="ignore")[required]
            for column in (*KEY, "Release", *FEATURES):
                frame[column] = pd.to_numeric(frame[column], errors="raise")
            if frame.empty or not np.isfinite(frame[KEY + ["Release"]]).to_numpy().all():
                raise ValueError("benchmark contains empty or invalid observations")
            if frame["DP_Group"].isna().any():
                raise ValueError("benchmark contains missing DP_Group values")
            (RAW / name).write_bytes(content)
            return frame, {
                "url": url,
                "format": file_format,
                "sha256": sha256(content).hexdigest(),
                "rows": len(frame),
                "curves": int(frame["Experimental_index"].nunique()),
                "groups": int(frame["DP_Group"].nunique()),
                "duplicate_rows": int(frame.duplicated(KEY).sum()),
            }
        except (requests.RequestException, ValueError, KeyError, BadZipFile, ET.ParseError) as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError(f"Could not download {name}: " + " | ".join(errors))


def make_dataset(frame, name):
    return ReleaseDataset(
        X_form=frame[list(FEATURES)].to_numpy(),
        time_days=frame["Time"].to_numpy(), release_frac=frame["Release"].to_numpy(),
        curve_id=frame["Experimental_index"].to_numpy(), group_id=frame["DP_Group"].to_numpy(),
        source_id=frame["Source"].to_numpy(), row_id=np.arange(len(frame), dtype=np.int32),
        feature_names=np.asarray(FEATURES), dataset_name=name,
    )


def pack_primary(frame):
    static = ["DP_Group", *FEATURES]
    if (frame.groupby("Experimental_index")[static].nunique(dropna=False) > 1).any().any():
        raise ValueError("Bannigan curve has inconsistent static descriptors")
    duplicates = frame[frame.duplicated(KEY, keep=False)]
    details = []
    for (curve, time), rows in duplicates.groupby(KEY, sort=True):
        details.append({
            "Experimental_index": int(curve), "Time": float(time),
            "input_release_fractions": rows["Release"].tolist(),
            "averaged_release_fraction": float(rows["Release"].mean()),
            "rows_removed": len(rows) - 1,
        })
    packed = frame.groupby(KEY, as_index=False).agg(
        {"Release": "mean", **dict.fromkeys(static, "first")},
    )
    packed["Source"] = BANNIGAN_DOI
    return make_dataset(packed, "lai_bannigan"), details


def number(value):
    if isinstance(value, bool):
        return np.nan
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def microsphere_features(row):
    mw = number(row.get("polymer_mw"))
    mw_unit = row.get("polymer_mw_unit", "").strip().casefold()
    factors = {"da": 1, "g/mol": 1, "kda": 1000, "kg/mol": 1000}
    mw_da = mw * factors[mw_unit] if mw > 0 and mw_unit in factors else np.nan

    ratio_text = row.get("lactide_glycolide_ratio", "").strip()
    ratio_parts = re.split(r"[:/]", ratio_text)
    la_ga = np.nan
    if len(ratio_parts) == 2:
        la, ga = map(number, ratio_parts)
        if la >= 0 and ga > 0:
            la_ga = la / ga
    elif len(ratio_parts) == 1:
        ratio = number(ratio_text)
        if ratio >= 0:
            la_ga = ratio

    loading = number(row.get("measured_drug_loading_pct"))
    if not 0 <= loading <= 100:
        loading = number(row.get("drug_loading_pct"))
    return {"Polymer_MW": mw_da, "LA/GA": la_ga,
            "DLC": loading / 100 if 0 <= loading <= 100 else np.nan}


def verified_points(raw):
    try:
        points = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(points, list):
        return []
    verified = []
    for point in points:
        if not isinstance(point, dict) or point.get("is_cumulative") is not True:
            continue
        unit = str(point.get("time_unit", "")).strip().casefold()
        time, release = number(point.get("time_value")), number(point.get("release_pct"))
        if unit not in DAYS_PER_UNIT or not time > 0 or not 0 <= release <= 115:
            continue
        days = time * DAYS_PER_UNIT[unit]
        if 0 < days <= np.finfo(np.float32).max and np.float32(days) > 0:
            verified.append((float(np.float32(days)), release / 100))
    return verified


def pack_microsphere(path):
    report = {"input_present": path.is_file(), "eligible_verified_curves": 0}
    if not path.is_file():
        return None, report
    payload = path.read_bytes()
    report["input_sha256"] = sha256(payload).hexdigest()
    frame = pd.read_csv(BytesIO(payload), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    report["input_rows"] = len(frame)
    observations = defaultdict(lambda: defaultdict(list))
    descriptors = defaultdict(list)
    for row in frame.to_dict("records"):
        doi = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", row["doi"].strip().lower())
        label = row["formulation_label"].strip()
        if not re.fullmatch(r"10\.\d{4,9}/\S+", doi) or not label:
            continue
        points = verified_points(row["release_timepoints_json"])
        if len({time for time, _ in points}) < 3:
            continue
        condition = tuple(row.get(column, "").strip() for column in (
            "release_medium", "release_medium_ph", "release_temperature_c",
        ))
        key = (doi, label, condition)
        for time, release in points:
            observations[key][time].append(release)
        descriptors[key].append(microsphere_features(row))

    report["curves_passing_point_filters"] = len(observations)
    report["duplicate_rows_removed"] = sum(
        len(releases) - 1 for curve in observations.values() for releases in curve.values()
    )
    external_dois = {doi for doi, _, _ in observations}
    report["doi_overlap_audit"] = {
        "bannigan_publication_doi": BANNIGAN_DOI,
        "publication_doi_matches": sorted(external_dois & {BANNIGAN_DOI}),
        "bannigan_row_level_dois_available": False,
    }
    if len(observations) < 3:
        return None, report
    records = []
    for key, points in sorted(observations.items()):
        doi, _, _ = key
        curve_id = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
        static = dict.fromkeys(FEATURES, np.nan)
        for feature in descriptors[key][0]:
            values = {row[feature] for row in descriptors[key] if np.isfinite(row[feature])}
            if len(values) == 1:
                static[feature] = values.pop()
        for time, releases in sorted(points.items()):
            records.append({
                **static, "Experimental_index": curve_id, "DP_Group": doi, "Source": doi,
                "Time": time, "Release": float(np.mean(releases)),
            })
    report["eligible_verified_curves"] = len(observations)
    return make_dataset(pd.DataFrame(records), "microsphere_lit_ext"), report


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def dataset_inventory(ds, path):
    return {
        "rows": len(ds.row_id), "curves": int(np.unique(ds.curve_id).size),
        "groups": int(np.unique(ds.group_id).size),
        "max_release_fraction": float(str(ds.release_frac.max())),
        "release_fraction_above_one_count": int(np.sum(ds.release_frac > 1)),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PACKED.mkdir(parents=True, exist_ok=True)
    primary, primary_info = fetch_bannigan("Dataset_17_feat.csv", (
        f"{GITHUB}/few_shot_models/Dataset_17_feat.csv",
        f"{ZENODO}/Dataset_17_feat.tsv/content",
    ))
    crosscheck, crosscheck_info = fetch_bannigan("Dataset_14_feat.tsv", (
        f"{GITHUB}/zero_shot_models/Dataset_14_feat.tsv",
        f"{ZENODO}/Dataset_14_feat.tsv/content",
    ))
    identities = ["Experimental_index", "DP_Group"]
    primary_curves = set(primary[identities].itertuples(index=False, name=None))
    crosscheck_curves = set(crosscheck[identities].itertuples(index=False, name=None))
    lai, dedup = pack_primary(primary)
    external, external_info = pack_microsphere(MICROSPHERE_CSV)
    inventory = {
        "downloads": {"Dataset_17_feat.csv": primary_info, "Dataset_14_feat.tsv": crosscheck_info},
        "bannigan_crosscheck": {
            "shared_curve_group_identities": len(primary_curves & crosscheck_curves),
            "primary_only_identities": len(primary_curves - crosscheck_curves),
            "crosscheck_only_identities": len(crosscheck_curves - primary_curves),
        },
        "bannigan_milestone_columns_excluded": list(MILESTONES),
        "bannigan_deduplicated_rows": sum(row["rows_removed"] for row in dedup),
        "bannigan_deduplication_details": dedup,
        "microsphere_lit_ext": external_info,
    }
    datasets = [lai] if external is None else [lai, external]
    splits = {
        "lai_bannigan_lodgo": build_eval_splits(lai, regime="lodgo"),
        "lai_bannigan_lofo": build_eval_splits(lai, regime="lofo"),
    }
    audit = {key: audit_split_leakage(lai, records) for key, records in splits.items()}
    if external is not None:
        splits[external.dataset_name] = build_eval_splits(external, regime="lodgo", source_ds=lai)
        audit[external.dataset_name] = audit_split_leakage(
            external, splits[external.dataset_name], source_ds=lai,
        )
    if any(not result["valid"] for result in audit.values()):
        raise RuntimeError(f"Split leakage audit failed: {audit}")

    inventory["packed"] = {}
    for ds in datasets:
        path = PACKED / f"{ds.dataset_name}.npz"
        save_release_dataset(path, ds)
        inventory["packed"][ds.dataset_name] = dataset_inventory(ds, path)
    split_path = PACKED / "eval_splits.json"
    json_file(split_path, splits)
    inventory["eval_splits_sha256"] = sha256(split_path.read_bytes()).hexdigest()
    inventory["leakage_audit"] = audit
    json_file(PACKED / "benchmark_inventory.json", inventory)
    print(json.dumps(inventory, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()

