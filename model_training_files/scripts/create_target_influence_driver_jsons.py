"""
Create target_influence_analysis_summary.json and five_target_driver_analysis_summary.json
for the FuncGPT / functional-material ML pipeline.

What this script does
---------------------
1. Loads target CSVs:
   - mp_dielectric_full_database.csv
   - mp_piezoelectric_full_database.csv
   - ferroelectrics_ext_crystal_functional.csv

2. Loads cached feature CSVs when available:
   - ml_results/features/dielectric_formula_features_best_of_both.csv
   - ml_results/features/piezoelectric_formula_features_best_of_both.csv
   - ml_results/features/ferroelectric_formula_features_leakage_safe_best_of_both.csv

3. Computes, for each target:
   - distribution statistics and outlier thresholds
   - feature correlations / mutual information / top-decile AUC
   - top selected feature CSVs
   - high-value element enrichment
   - high-value point-group / crystal-system enrichment when available
   - top outlier table for e_ij_max

4. Writes two JSON files:
   - target_influence_analysis_summary.json
   - five_target_driver_analysis_summary.json

The second JSON is intentionally pipeline-friendly: it uses the enrichment and
feature-influence results to define high-response prior features for model
training. It does not contain per-sample target values.

Example
-------
python create_target_influence_driver_jsons.py \
  --base-dir /home/compassion/members_directory/sachin_poudel/MPEA_multifunctional/mp_output \
  --output-dir /home/compassion/members_directory/sachin_poudel/MPEA_multifunctional/mp_output/ml_results/metrics

In Jupyter:
-----------
from create_target_influence_driver_jsons import create_jsons
summary_paths = create_jsons(
    base_dir="/home/compassion/members_directory/sachin_poudel/MPEA_multifunctional/mp_output",
    output_dir="/home/compassion/members_directory/sachin_poudel/MPEA_multifunctional/mp_output/ml_results/metrics",
)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
EPS = 1e-12

TARGET_LABELS = {
    "eps_electronic_avg": r"$\epsilon_e$",
    "eps_ionic_avg": r"$\epsilon_i$",
    "eps_total_avg": r"$\epsilon_{total}$",
    "e_ij_max": r"$e_{ij}^{\max}$",
    "polarization_uC_cm2": r"$P$",
    "polar_bandgap_eV": r"$E_g^p$",
}

# Pipeline uses these five by default for driver analysis.
FIVE_TARGETS = [
    "eps_electronic_avg",
    "eps_ionic_avg",
    "e_ij_max",
    "polarization_uC_cm2",
    "polar_bandgap_eV",
]

LEAKAGE_PATTERNS = [
    r"^eps_total_", r"^eps_electronic_", r"^eps_ionic_",
    r"^e_ij", r"^d_ij", r"^piezo", r"^polarization", r"^polar_", r"^nonpolar_",
    r"energy_diff", r"f_score", r"cl_score", r"mad_", r"bandgap", r"homo", r"lumo",
    r"target", r"label",
]

SELF_TARGET_PRED_PATTERNS = {
    "eps_electronic_avg": [r"predicted_eps_electronic", r"log10_predicted_eps_electronic"],
    "eps_ionic_avg": [r"predicted_eps_ionic", r"log10_predicted_eps_ionic"],
    "eps_total_avg": [r"predicted_eps_total", r"log10_predicted_eps_total"],
    "e_ij_max": [r"predicted_e_ij", r"predicted_piezo"],
    "polarization_uC_cm2": [r"predicted_ferro_polarization", r"predicted_polarization"],
    "polar_bandgap_eV": [r"predicted_ferro_polar_bandgap", r"predicted_polar_bandgap"],
}

ELEMENT_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")
PG_RE = re.compile(r"point_group='([^']+)'")
CS_RE = re.compile(r"crystal_system=<CrystalSystem\.([^:>]+)")

# Useful element groups for high-response priors.
ELEMENT_GROUPS = {
    "alkali": {"Li", "Na", "K", "Rb", "Cs", "Fr"},
    "alkaline": {"Be", "Mg", "Ca", "Sr", "Ba", "Ra"},
    "transition_metal": {
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
        "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    },
    "d0_cation": {"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W"},
    "lone_pair": {"Bi", "Pb", "Sn", "Sb", "Te", "Tl", "Se"},
    "heavy_polarizable": {"I", "Br", "Te", "Se", "Sb", "Bi", "Pb", "Sn", "Tl", "Ba", "Cs", "Hg", "Au", "Pt"},
    "light_wide_gap": {"Li", "Be", "B", "C", "N", "O", "F", "Mg", "Al", "Si", "P"},
    "chalcogen": {"O", "S", "Se", "Te", "Po"},
    "halogen": {"F", "Cl", "Br", "I", "At"},
    "pnictogen": {"N", "P", "As", "Sb", "Bi"},
}


def clean_numeric_value(x: Any) -> float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.lower() in {"", "n/a", "nan", "none", "null"}:
        return np.nan
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    return float(m.group()) if m else np.nan


def parse_formula(formula: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for el, num in ELEMENT_RE.findall(str(formula)):
        val = float(num) if num else 1.0
        out[el] = out.get(el, 0.0) + val
    return out


def formula_fraction(formula: Any, elements: Iterable[str]) -> float:
    comp = parse_formula(formula)
    total = sum(comp.values())
    if total <= 0:
        return 0.0
    elements = set(elements)
    return float(sum(v for e, v in comp.items() if e in elements) / total)


def formula_element_fraction(formula: Any, element: str) -> float:
    return formula_fraction(formula, {element})


def extract_pg(x: Any) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x)
    m = PG_RE.search(s)
    if m:
        return m.group(1)
    # If direct point-group column is passed, keep it.
    if s in {"1", "-1", "2", "m", "2/m", "222", "mm2", "mmm", "4", "-4", "4/m", "422", "4mm", "-42m", "4/mmm", "3", "-3", "32", "3m", "-3m", "6", "-6", "6/m", "622", "6mm", "-6m2", "6/mmm", "23", "m-3", "432", "-43m", "m-3m"}:
        return s
    return None


def extract_cs(x: Any) -> Optional[str]:
    if pd.isna(x):
        return None
    s = str(x)
    m = CS_RE.search(s)
    if m:
        return m.group(1).lower()
    low = s.lower()
    for cs in ["cubic", "hexagonal", "trigonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic"]:
        if cs in low:
            return cs
    return None


def read_csv_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        return pd.read_csv(path)
    return None


def normalize_formula_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "formula" not in df.columns and "Formula" in df.columns:
        df["formula"] = df["Formula"]
    return df


def merge_features_with_targets(features: Optional[pd.DataFrame], targets: pd.DataFrame, target_cols: Sequence[str]) -> pd.DataFrame:
    targets = normalize_formula_col(targets)
    if features is None:
        return targets.copy()
    features = normalize_formula_col(features)
    df = features.copy()
    # Merge missing target/raw columns into feature table.
    keys = []
    for k in ["material_id", "Identifier", "formula"]:
        if k in df.columns and k in targets.columns:
            keys.append(k)
    key = keys[0] if keys else None
    raw_cols = [c for c in list(target_cols) + ["formula", "Formula", "material_id", "Identifier", "symmetry", "point_group", "crystal_system"] if c in targets.columns]
    if key is not None:
        add = targets[raw_cols].drop_duplicates(subset=[key])
        missing_cols = [c for c in add.columns if c not in df.columns or c in target_cols]
        use_cols = [key] + [c for c in missing_cols if c != key]
        df = df.drop(columns=[c for c in target_cols if c in df.columns], errors="ignore")
        df = df.merge(add[use_cols], on=key, how="left")
    else:
        for c in target_cols:
            if c not in df.columns and c in targets.columns and len(targets) == len(df):
                df[c] = targets[c].values
    return normalize_formula_col(df)


def prepare_datasets(base_dir: Path, features_dir: Path) -> Dict[str, pd.DataFrame]:
    dielectric_raw = read_csv_if_exists(base_dir / "mp_dielectric_full_database.csv")
    piezo_raw = read_csv_if_exists(base_dir / "mp_piezoelectric_full_database.csv")
    ferro_raw = read_csv_if_exists(base_dir / "ferroelectrics_ext_crystal_functional.csv")

    dielectric_feat = read_csv_if_exists(features_dir / "dielectric_formula_features_best_of_both.csv")
    piezo_feat = read_csv_if_exists(features_dir / "piezoelectric_formula_features_best_of_both.csv")
    ferro_feat = read_csv_if_exists(features_dir / "ferroelectric_formula_features_leakage_safe_best_of_both.csv")

    data: Dict[str, pd.DataFrame] = {}
    if dielectric_raw is not None:
        d = merge_features_with_targets(
            dielectric_feat,
            dielectric_raw,
            ["eps_electronic_avg", "eps_ionic_avg", "eps_total_avg"],
        )
        data["dielectric"] = d

    if piezo_raw is not None:
        p = merge_features_with_targets(piezo_feat, piezo_raw, ["e_ij_max"])
        data["piezo"] = p

    if ferro_raw is not None:
        fraw = ferro_raw.copy()
        if "polarization_uC_cm2" not in fraw.columns and "Polarization" in fraw.columns:
            fraw["polarization_uC_cm2"] = fraw["Polarization"].apply(clean_numeric_value)
        if "polar_bandgap_eV" not in fraw.columns and "Polar_bandgap" in fraw.columns:
            fraw["polar_bandgap_eV"] = fraw["Polar_bandgap"].apply(clean_numeric_value)
        f = merge_features_with_targets(ferro_feat, fraw, ["polarization_uC_cm2", "polar_bandgap_eV"])
        if "polarization_uC_cm2" not in f.columns and "Polarization" in f.columns:
            f["polarization_uC_cm2"] = f["Polarization"].apply(clean_numeric_value)
        if "polar_bandgap_eV" not in f.columns and "Polar_bandgap" in f.columns:
            f["polar_bandgap_eV"] = f["Polar_bandgap"].apply(clean_numeric_value)
        data["ferro"] = f

    return data


def target_to_dataset(target: str) -> str:
    if target.startswith("eps_"):
        return "dielectric"
    if target == "e_ij_max":
        return "piezo"
    return "ferro"


def transform_for_association(y: np.ndarray, target: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    if target in {"eps_electronic_avg", "eps_total_avg"}:
        return np.log10(np.clip(y, 1e-12, None))
    if target == "eps_ionic_avg":
        return np.log10(np.clip(y, 0, None) + 1e-3)
    if target == "e_ij_max":
        return np.log10(np.clip(y, 0, None) + 1e-3)
    if target == "polarization_uC_cm2":
        return np.log10(np.clip(y, 0, None) + 1.0)
    return y


def is_leakage_feature(col: str, target: str) -> bool:
    c = str(col)
    low = c.lower()
    # raw target-like columns are always unsafe for influence feature selection.
    if c == target:
        return True
    for pat in LEAKAGE_PATTERNS:
        if re.search(pat, low):
            # Allow predicted priors from other upstream targets, but not self-target predicted columns.
            if "predicted" in low or "prior" in low:
                break
            return True
    for pat in SELF_TARGET_PRED_PATTERNS.get(target, []):
        if re.search(pat, low):
            return True
    return False


def numeric_feature_columns(df: pd.DataFrame, target: str) -> List[str]:
    exclude = {
        "material_id", "Identifier", "formula", "Formula", "symmetry", "point_group", "crystal_system",
        "spacegroup_number", "spacegroup_symbol", "max_direction", "strain_for_max",
        "Polarization", "Polar_bandgap", "Nonpolar_bandgap", "Energy_diff",
    }
    cols: List[str] = []
    for c in df.columns:
        if c in exclude:
            continue
        if is_leakage_feature(c, target):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    # Stable de-duplication
    return list(dict.fromkeys(cols))


def safe_corr(x: np.ndarray, y: np.ndarray, method: str) -> float:
    try:
        s1 = pd.Series(x)
        s2 = pd.Series(y)
        return float(s1.corr(s2, method=method))
    except Exception:
        return np.nan


def compute_feature_influence(df: pd.DataFrame, target: str, top_n: int = 80) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cols = numeric_feature_columns(df, target)
    work = df[[target] + cols].copy()
    work[target] = pd.to_numeric(work[target], errors="coerce")
    work = work[work[target].notna()].replace([np.inf, -np.inf], np.nan)
    if len(work) < 40 or not cols:
        return pd.DataFrame(), pd.DataFrame()

    y_orig = work[target].values.astype(float)
    y_assoc = transform_for_association(y_orig, target)
    valid_y = np.isfinite(y_assoc)
    work = work.loc[valid_y].reset_index(drop=True)
    y_orig = y_orig[valid_y]
    y_assoc = y_assoc[valid_y]
    cols = [c for c in cols if c in work.columns]

    # Remove all-NaN / constant columns.
    good_cols = []
    for c in cols:
        x = pd.to_numeric(work[c], errors="coerce")
        if x.notna().sum() >= max(20, int(0.1 * len(work))) and float(x.fillna(x.median()).var()) > 1e-12:
            good_cols.append(c)
    cols = good_cols
    if not cols:
        return pd.DataFrame(), pd.DataFrame()

    Xdf = work[cols].apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler()
    X = scaler.fit_transform(imputer.fit_transform(Xdf))

    rows: List[Dict[str, Any]] = []
    y_high = (y_orig >= np.nanquantile(y_orig, 0.90)).astype(int)

    mi = np.zeros(len(cols))
    try:
        sample_idx = np.arange(len(y_assoc))
        if len(sample_idx) > 10000:
            rng = np.random.default_rng(RANDOM_STATE)
            sample_idx = rng.choice(sample_idx, 10000, replace=False)
        mi_sub = mutual_info_regression(X[sample_idx], y_assoc[sample_idx], random_state=RANDOM_STATE)
        mi = np.nan_to_num(mi_sub, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        pass

    et_imp = np.zeros(len(cols))
    try:
        reg = ExtraTreesRegressor(
            n_estimators=350,
            max_features=0.65,
            min_samples_leaf=max(1, int(0.004 * len(y_assoc))),
            random_state=RANDOM_STATE,
            n_jobs=-1,
            bootstrap=True,
        )
        reg.fit(X, y_assoc)
        et_imp = np.nan_to_num(reg.feature_importances_, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        pass

    clf_imp = np.zeros(len(cols))
    if y_high.sum() >= 10 and (1 - y_high).sum() >= 10:
        try:
            clf = ExtraTreesClassifier(
                n_estimators=300,
                max_features=0.65,
                min_samples_leaf=max(1, int(0.003 * len(y_high))),
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight="balanced_subsample",
                bootstrap=True,
            )
            clf.fit(X, y_high)
            clf_imp = np.nan_to_num(clf.feature_importances_, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            pass

    for j, c in enumerate(cols):
        x_raw = Xdf[c].values.astype(float)
        pear = safe_corr(x_raw, y_assoc, "pearson")
        spear = safe_corr(x_raw, y_assoc, "spearman")
        auc = np.nan
        try:
            xv = np.nan_to_num(x_raw, nan=np.nanmedian(x_raw))
            if len(np.unique(xv)) > 2 and len(np.unique(y_high)) == 2:
                auc0 = roc_auc_score(y_high, xv)
                auc = float(max(auc0, 1.0 - auc0))
        except Exception:
            pass
        rows.append({
            "target": target,
            "feature": c,
            "pearson_log_or_raw": pear,
            "spearman_log_or_raw": spear,
            "abs_spearman": abs(spear) if np.isfinite(spear) else 0.0,
            "mutual_info": float(mi[j]),
            "extra_trees_importance": float(et_imp[j]),
            "top_decile_auc_abs": auc,
            "top_decile_classifier_importance": float(clf_imp[j]),
        })

    inf = pd.DataFrame(rows)
    # Normalize selected measures for a combined score.
    for c in ["abs_spearman", "mutual_info", "extra_trees_importance", "top_decile_classifier_importance"]:
        mx = float(inf[c].max()) if c in inf.columns and len(inf) else 0.0
        inf[f"{c}_norm"] = inf[c] / mx if mx > 0 else 0.0
    auc_score = inf["top_decile_auc_abs"].fillna(0.5).clip(0.5, 1.0)
    inf["top_decile_auc_norm"] = (auc_score - 0.5) / 0.5
    inf["combined_score"] = (
        0.25 * inf["abs_spearman_norm"]
        + 0.20 * inf["mutual_info_norm"]
        + 0.30 * inf["extra_trees_importance_norm"]
        + 0.15 * inf["top_decile_classifier_importance_norm"]
        + 0.10 * inf["top_decile_auc_norm"]
    )
    inf = inf.sort_values("combined_score", ascending=False).reset_index(drop=True)
    selected = inf.head(top_n).copy()
    return inf, selected


def distribution_summary(df: pd.DataFrame, target: str) -> Dict[str, Any]:
    y = pd.to_numeric(df[target], errors="coerce").dropna().astype(float).values
    if len(y) == 0:
        return {"target": target, "label": TARGET_LABELS.get(target, target), "n": 0}
    q1, q3 = np.quantile(y, [0.25, 0.75])
    iqr = q3 - q1
    iqr_upper = q3 + 1.5 * iqr
    extreme_upper = q3 + 3.0 * iqr
    return {
        "target": target,
        "label": TARGET_LABELS.get(target, target),
        "n": int(len(y)),
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "std": float(np.std(y, ddof=1)) if len(y) > 1 else 0.0,
        "min": float(np.min(y)),
        "q75": float(q3),
        "q90": float(np.quantile(y, 0.90)),
        "q95": float(np.quantile(y, 0.95)),
        "q99": float(np.quantile(y, 0.99)),
        "max": float(np.max(y)),
        "iqr_upper": float(iqr_upper),
        "extreme_upper": float(extreme_upper),
        "n_iqr_outliers": int(np.sum(y > iqr_upper)),
        "n_extreme_outliers": int(np.sum(y > extreme_upper)),
        "skew": float(pd.Series(y).skew()) if len(y) > 2 else np.nan,
        "kurtosis": float(pd.Series(y).kurt()) if len(y) > 3 else np.nan,
    }


def element_enrichment(df: pd.DataFrame, target: str, min_n: int = 5) -> pd.DataFrame:
    if "formula" not in df.columns:
        return pd.DataFrame()
    tmp = df[["formula", target]].copy()
    tmp[target] = pd.to_numeric(tmp[target], errors="coerce")
    tmp = tmp[tmp[target].notna()].copy()
    if len(tmp) < 30:
        return pd.DataFrame()
    thr = float(tmp[target].quantile(0.90))
    tmp["is_high"] = tmp[target] >= thr
    global_rate = float(tmp["is_high"].mean())
    all_elements = sorted({el for f in tmp["formula"] for el in parse_formula(f).keys()})
    rows = []
    for el in all_elements:
        frac = tmp["formula"].apply(lambda f: formula_element_fraction(f, el)).values
        present = frac > 0
        n = int(present.sum())
        if n < min_n:
            continue
        high_n = int(tmp.loc[present, "is_high"].sum())
        high_rate = float(high_n / max(n, 1))
        enr = high_rate / max(global_rate, EPS)
        rows.append({
            "target": target,
            "element": el,
            "n": n,
            "high_n": high_n,
            "high_rate": high_rate,
            "global_high_rate": global_rate,
            "enrichment_ratio": float(enr),
            "median_with_element": float(tmp.loc[present, target].median()),
            "mean_with_element": float(tmp.loc[present, target].mean()),
            "q90_threshold": thr,
            "mean_fraction": float(np.mean(frac[present])) if n else 0.0,
        })
    return pd.DataFrame(rows).sort_values(["enrichment_ratio", "high_n"], ascending=False).reset_index(drop=True)


def chemical_family_enrichment(df: pd.DataFrame, target: str, min_n: int = 5) -> pd.DataFrame:
    if "formula" not in df.columns:
        return pd.DataFrame()
    tmp = df[["formula", target]].copy()
    tmp[target] = pd.to_numeric(tmp[target], errors="coerce")
    tmp = tmp[tmp[target].notna()].copy()
    if len(tmp) < 30:
        return pd.DataFrame()
    thr = float(tmp[target].quantile(0.90))
    tmp["is_high"] = tmp[target] >= thr
    global_rate = float(tmp["is_high"].mean())
    rows = []
    for fam, els in ELEMENT_GROUPS.items():
        frac = tmp["formula"].apply(lambda f: formula_fraction(f, els)).values
        present = frac > 0
        n = int(present.sum())
        if n < min_n:
            continue
        high_n = int(tmp.loc[present, "is_high"].sum())
        high_rate = float(high_n / max(n, 1))
        rows.append({
            "target": target,
            "family": fam,
            "n": n,
            "high_n": high_n,
            "high_rate": high_rate,
            "global_high_rate": global_rate,
            "enrichment_ratio": float(high_rate / max(global_rate, EPS)),
            "median": float(tmp.loc[present, target].median()),
            "mean": float(tmp.loc[present, target].mean()),
            "mean_fraction": float(np.mean(frac[present])) if n else 0.0,
            "q90_threshold": thr,
        })
    return pd.DataFrame(rows).sort_values(["enrichment_ratio", "high_n"], ascending=False).reset_index(drop=True)


def add_symmetry_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "PG" not in df.columns:
        if "point_group" in df.columns:
            df["PG"] = df["point_group"].apply(extract_pg)
        elif "symmetry" in df.columns:
            df["PG"] = df["symmetry"].apply(extract_pg)
    if "CS" not in df.columns:
        if "crystal_system" in df.columns:
            df["CS"] = df["crystal_system"].apply(extract_cs)
        elif "symmetry" in df.columns:
            df["CS"] = df["symmetry"].apply(extract_cs)
    if "CySm" not in df.columns and "CS" in df.columns and "PG" in df.columns:
        df["CySm"] = df["CS"].fillna("unknown").astype(str) + " | " + df["PG"].fillna("unknown").astype(str)
    return df


def category_enrichment(df: pd.DataFrame, target: str, category_col: str, min_n: int = 5) -> pd.DataFrame:
    if category_col not in df.columns:
        return pd.DataFrame()
    tmp = df[[category_col, target]].copy()
    tmp[target] = pd.to_numeric(tmp[target], errors="coerce")
    tmp = tmp[tmp[target].notna() & tmp[category_col].notna()].copy()
    if len(tmp) < 30:
        return pd.DataFrame()
    thr = float(tmp[target].quantile(0.90))
    tmp["is_high"] = tmp[target] >= thr
    global_rate = float(tmp["is_high"].mean())
    rows = []
    for cat, g in tmp.groupby(category_col):
        n = len(g)
        if n < min_n:
            continue
        high_n = int(g["is_high"].sum())
        high_rate = float(high_n / max(n, 1))
        rows.append({
            "target": target,
            "category_column": category_col,
            "category": str(cat),
            "n": int(n),
            "high_n": high_n,
            "high_rate": high_rate,
            "global_high_rate": global_rate,
            "enrichment_ratio": float(high_rate / max(global_rate, EPS)),
            "median": float(g[target].median()),
            "mean": float(g[target].mean()),
            "q90_threshold": thr,
        })
    return pd.DataFrame(rows).sort_values(["enrichment_ratio", "high_n"], ascending=False).reset_index(drop=True)


def target_pair_correlations(all_targets: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in FIVE_TARGETS if c in all_targets.columns]
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            tmp = all_targets[[a, b]].dropna()
            if len(tmp) < 20:
                continue
            ya = transform_for_association(tmp[a].values.astype(float), a)
            yb = transform_for_association(tmp[b].values.astype(float), b)
            m = np.isfinite(ya) & np.isfinite(yb)
            if m.sum() < 20:
                continue
            rows.append({
                "target_a": a,
                "target_b": b,
                "n": int(m.sum()),
                "pearson": float(pd.Series(ya[m]).corr(pd.Series(yb[m]), method="pearson")),
                "spearman": float(pd.Series(ya[m]).corr(pd.Series(yb[m]), method="spearman")),
            })
    return pd.DataFrame(rows).sort_values("spearman", key=lambda s: s.abs(), ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def make_all_target_table(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for key, df in data.items():
        if "formula" not in df.columns:
            continue
        keep = ["formula"] + [t for t in FIVE_TARGETS if t in df.columns]
        sub = df[keep].copy()
        for t in keep[1:]:
            sub[t] = pd.to_numeric(sub[t], errors="coerce")
        frames.append(sub)
    if not frames:
        return pd.DataFrame()
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="formula", how="outer", suffixes=("", "_dup"))
        for c in list(out.columns):
            if c.endswith("_dup"):
                base = c[:-4]
                if base in out.columns:
                    out[base] = out[base].combine_first(out[c])
                else:
                    out[base] = out[c]
                out = out.drop(columns=[c])
    return out.drop_duplicates("formula")


def safe_records(df: pd.DataFrame, n: Optional[int] = None) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    if n is not None:
        df = df.head(n)
    return json.loads(df.replace([np.inf, -np.inf], np.nan).where(pd.notna(df), None).to_json(orient="records"))


def create_jsons(base_dir: str | Path, output_dir: str | Path | None = None, top_n_features: int = 80) -> Dict[str, str]:
    base_dir = Path(base_dir)
    features_dir = base_dir / "ml_results" / "features"
    output_dir = Path(output_dir) if output_dir is not None else base_dir / "ml_results" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_datasets(base_dir, features_dir)
    if not data:
        raise FileNotFoundError(f"No target datasets found under {base_dir}")

    # Add symmetry helper columns where possible.
    for k in list(data.keys()):
        data[k] = add_symmetry_columns(data[k])

    coverage: List[Dict[str, Any]] = []
    feature_tables: Dict[str, pd.DataFrame] = {}
    selected_tables: Dict[str, pd.DataFrame] = {}
    element_tables: Dict[str, pd.DataFrame] = {}
    family_tables: Dict[str, pd.DataFrame] = {}
    sym_tables: List[pd.DataFrame] = []
    per_target: Dict[str, Any] = {}

    for target in FIVE_TARGETS:
        key = target_to_dataset(target)
        if key not in data or target not in data[key].columns:
            continue
        df = data[key].copy()
        df[target] = pd.to_numeric(df[target], errors="coerce")
        df = df[df[target].notna()].copy()
        if len(df) < 20:
            continue

        cov = distribution_summary(df, target)
        coverage.append(cov)

        inf, selected = compute_feature_influence(df, target, top_n=top_n_features)
        feature_tables[target] = inf
        selected_tables[target] = selected
        if not inf.empty:
            inf.to_csv(output_dir / f"feature_influence_{target}.csv", index=False)
        if not selected.empty:
            # Names used by the training pipeline when selected_feature_csv_dir is passed.
            short = {
                "eps_electronic_avg": "epsilon_e",
                "eps_ionic_avg": "epsilon_i",
                "eps_total_avg": "epsilon_total",
                "e_ij_max": "eij_max",
                "polarization_uC_cm2": "polarization",
                "polar_bandgap_eV": "polar_bandgap",
            }.get(target, target)
            selected[["feature", "combined_score", "spearman_log_or_raw", "mutual_info", "extra_trees_importance", "top_decile_auc_abs"]].to_csv(
                output_dir / f"{short}_selected_top_features.csv",
                index=False,
            )

        elem = element_enrichment(df, target, min_n=5)
        fam = chemical_family_enrichment(df, target, min_n=5)
        element_tables[target] = elem
        family_tables[target] = fam

        cat_frames = []
        for col in ["PG", "CS", "CySm"]:
            ce = category_enrichment(df, target, col, min_n=5)
            if not ce.empty:
                cat_frames.append(ce)
                sym_tables.append(ce)
        sym = pd.concat(cat_frames, ignore_index=True) if cat_frames else pd.DataFrame()

        per_target[target] = {
            "coverage": cov,
            "top_combined_influence_features": safe_records(inf, 30),
            "top_selected_features": safe_records(selected, 80),
            "element_tail_enrichment_top": safe_records(elem, 40),
            "chemical_family_tail_enrichment_top": safe_records(fam, 30),
            "symmetry_tail_enrichment_top": safe_records(sym, 60),
        }

    # Output CSV summaries.
    coverage_df = pd.DataFrame(coverage)
    coverage_df.to_csv(output_dir / "target_distribution_summary.csv", index=False)

    all_elem = pd.concat([v for v in element_tables.values() if not v.empty], ignore_index=True) if any(not v.empty for v in element_tables.values()) else pd.DataFrame()
    if not all_elem.empty:
        all_elem.to_csv(output_dir / "high_value_element_enrichment.csv", index=False)

    all_fam = pd.concat([v for v in family_tables.values() if not v.empty], ignore_index=True) if any(not v.empty for v in family_tables.values()) else pd.DataFrame()
    if not all_fam.empty:
        all_fam.to_csv(output_dir / "high_value_chemical_family_enrichment.csv", index=False)

    all_sym = pd.concat(sym_tables, ignore_index=True) if sym_tables else pd.DataFrame()
    if not all_sym.empty:
        all_sym.to_csv(output_dir / "high_value_symmetry_enrichment.csv", index=False)

    # e_ij top outliers table.
    if "piezo" in data and "e_ij_max" in data["piezo"].columns:
        p = data["piezo"].copy()
        p["e_ij_max"] = pd.to_numeric(p["e_ij_max"], errors="coerce")
        p = p[p["e_ij_max"].notna()].sort_values("e_ij_max", ascending=False)
        keep = [c for c in ["material_id", "formula", "e_ij_max", "PG", "CS", "CySm"] if c in p.columns]
        p[keep].head(80).to_csv(output_dir / "eij_max_top_outliers.csv", index=False)

    all_targets = make_all_target_table(data)
    pair_corr = target_pair_correlations(all_targets)
    if not pair_corr.empty:
        pair_corr.to_csv(output_dir / "target_pair_correlations.csv", index=False)

    # Main influence summary JSON.
    target_influence = {
        "analysis_name": "Five-target functional-material influence analysis",
        "targets": {t: TARGET_LABELS[t] for t in FIVE_TARGETS},
        "coverage": coverage,
        "target_pair_correlations": safe_records(pair_corr, None),
        "element_tail_enrichment": safe_records(all_elem, None),
        "chemical_family_tail_enrichment": safe_records(all_fam, None),
        "symmetry_tail_enrichment": safe_records(all_sym, None),
        "per_target": per_target,
        "notes": [
            "Feature influence is computed after leakage filtering; self-target predicted columns are excluded.",
            "High-value enrichment uses target >= q90 for each target.",
            "The JSON is intended for model interpretation and for building optional high-response priors, not as a per-sample target feature.",
        ],
    }

    target_json = output_dir / "target_influence_analysis_summary.json"
    with open(target_json, "w") as f:
        json.dump(target_influence, f, indent=2)

    # Pipeline-friendly driver summary JSON.  This format matches the training
    # pipeline's interpretation-bias loader: it expects top-level lists named
    # element_tail_enrichment, chemical_family_tail_enrichment, and symmetry_tail_enrichment.
    driver_summary = {
        "analysis_name": "Five-target driver analysis summary for interpretation-bias priors",
        "source": "create_target_influence_driver_jsons.py",
        "targets": {t: TARGET_LABELS[t] for t in FIVE_TARGETS},
        "coverage": coverage,
        "target_pair_correlations": safe_records(pair_corr, None),
        "element_tail_enrichment": safe_records(all_elem, None),
        "chemical_family_tail_enrichment": safe_records(all_fam, None),
        "symmetry_tail_enrichment": safe_records(all_sym, None),
        "target_feature_drivers": {
            t: safe_records(feature_tables.get(t, pd.DataFrame()), 80) for t in FIVE_TARGETS if t in feature_tables
        },
        "selected_feature_priority": {
            t: [str(x) for x in selected_tables[t]["feature"].head(top_n_features).tolist()] for t in selected_tables if not selected_tables[t].empty
        },
        "recommended_high_response_priors": {
            "eps_ionic_avg": ["heavy_polarizable", "transition_metal", "d0_cation", "oxide", "perovskite_like", "PG/CS enrichment"],
            "e_ij_max": ["predicted_eps_ionic_avg", "PG/CS enrichment", "d0_cation", "oxide_d0", "transition_metal", "Nb", "electronegativity spread"],
            "polarization_uC_cm2": ["PG/CS enrichment", "chalcogen", "nitride_d0", "electronegativity_max", "group_max"],
            "polar_bandgap_eV": ["light_wide_gap", "fluoride", "halide", "electronegativity descriptors"],
            "eps_electronic_avg": ["electronegativity descriptors", "band/electronic structure descriptors", "composition spread"],
        },
        "notes": [
            "This compact JSON is used by the pipeline to create interpretation-bias prior features and sample weighting.",
            "It contains only aggregate enrichment and feature ranking, not row-wise target values.",
            "For strict prospective tests, disable interpretation-bias priors in the training pipeline.",
        ],
    }

    driver_json = output_dir / "five_target_driver_analysis_summary.json"
    with open(driver_json, "w") as f:
        json.dump(driver_summary, f, indent=2)

    # Human-readable markdown report.
    report = output_dir / "target_influence_report.md"
    with open(report, "w") as f:
        f.write("# Five-target influence analysis\n\n")
        f.write(f"Output directory: `{output_dir}`\n\n")
        if not coverage_df.empty:
            f.write("## Target coverage and distribution\n\n")
            f.write(coverage_df[["target", "n", "median", "q90", "q95", "q99", "max", "n_iqr_outliers", "n_extreme_outliers"]].to_markdown(index=False))
            f.write("\n\n")
        if not pair_corr.empty:
            f.write("## Strongest target-pair correlations\n\n")
            f.write(pair_corr.head(12).to_markdown(index=False))
            f.write("\n\n")
        f.write("## Output files\n\n")
        for name in [
            "target_distribution_summary.csv",
            "feature_influence_<target>.csv",
            "*_selected_top_features.csv",
            "high_value_element_enrichment.csv",
            "high_value_chemical_family_enrichment.csv",
            "high_value_symmetry_enrichment.csv",
            "eij_max_top_outliers.csv",
            "target_influence_analysis_summary.json",
            "five_target_driver_analysis_summary.json",
        ]:
            f.write(f"- `{name}`\n")

    return {
        "target_influence_analysis_summary": str(target_json),
        "five_target_driver_analysis_summary": str(driver_json),
        "report": str(report),
        "output_dir": str(output_dir),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Create target influence and driver-summary JSONs")
    p.add_argument("--base-dir", type=str, required=True, help="Directory containing mp_*.csv files")
    p.add_argument("--output-dir", type=str, default=None, help="Directory where JSON/CSV reports are written")
    p.add_argument("--top-n-features", type=int, default=80)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = create_jsons(args.base_dir, args.output_dir, args.top_n_features)
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
