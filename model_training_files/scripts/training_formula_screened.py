"""
Formula-screened functional-material ML training pipeline.

The retained path is:

    formula descriptors -> CS/PG priors -> dielectric regression
    -> ferroelectric regression -> piezoelectric e_ij_max regression

Hard-target regressions use feature-family selection, selected-feature priors,
ionic component-consistency export, ordinal regime modeling, driver-tail
experts, piezo hurdle features, and validation tail-ratio calibration.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import random
import re
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

N_CPU = max(1, os.cpu_count() or 1)
N_THREADS = max(1, min(16, N_CPU - 1 if N_CPU > 1 else 1))
CPU_THREADS = N_THREADS  # Backward-compatible alias used by ionic original-scale auxiliary models
os.environ.setdefault("OMP_NUM_THREADS", str(N_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(N_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(N_THREADS))
os.environ.setdefault("NUMEXPR_NUM_THREADS", str(N_THREADS))

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from pymatgen.core import Composition
    PYMATGEN_AVAILABLE = True
except Exception:
    PYMATGEN_AVAILABLE = False

try:
    import matminer  # noqa: F401
    MATMINER_AVAILABLE = True
except Exception:
    MATMINER_AVAILABLE = False

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import VarianceThreshold, f_classif, f_regression, mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge, RidgeCV, LinearRegression, HuberRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    fbeta_score,
    hamming_loss,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import GroupShuffleSplit, KFold, StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, RobustScaler, StandardScaler

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except Exception:
    LIGHTGBM_AVAILABLE = False

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False


# GLOBALS

RANDOM_STATE = 42
DEVICE = "cpu"
USE_AMP = False
NUM_WORKERS = 0
START_TIME = time.time()

DIELECTRIC_LOG_OFFSET = 1e-3
PIEZO_ZERO_THRESHOLD = 1e-3
FERRO_POLARIZATION_OFFSET = 1.0

# CRYSTALLOGRAPHY

FUNCTIONAL_CLUSTER_MAP = {
    "-1": "centrosymmetric",
    "2/m": "centrosymmetric",
    "mmm": "centrosymmetric",
    "4/m": "centrosymmetric",
    "4/mmm": "centrosymmetric",
    "-3": "centrosymmetric",
    "-3m": "centrosymmetric",
    "6/m": "centrosymmetric",
    "6/mmm": "centrosymmetric",
    "m-3": "centrosymmetric",
    "m-3m": "centrosymmetric",
    "432": "nonpolar_optically_active",
    "-4": "nonpolar_piezo_achiral",
    "-42m": "nonpolar_piezo_achiral",
    "-6": "nonpolar_piezo_achiral",
    "-6m2": "nonpolar_piezo_achiral",
    "-43m": "nonpolar_piezo_achiral",
    "222": "nonpolar_piezo_chiral",
    "422": "nonpolar_piezo_chiral",
    "32": "nonpolar_piezo_chiral",
    "622": "nonpolar_piezo_chiral",
    "23": "nonpolar_piezo_chiral",
    "m": "polar_achiral",
    "mm2": "polar_achiral",
    "4mm": "polar_achiral",
    "3m": "polar_achiral",
    "6mm": "polar_achiral",
    "1": "polar_chiral",
    "2": "polar_chiral",
    "4": "polar_chiral",
    "3": "polar_chiral",
    "6": "polar_chiral",
}

POINT_GROUP_TO_CRYSTAL_SYSTEM = {
    "1": "triclinic",
    "-1": "triclinic",
    "2": "monoclinic",
    "m": "monoclinic",
    "2/m": "monoclinic",
    "222": "orthorhombic",
    "mm2": "orthorhombic",
    "mmm": "orthorhombic",
    "4": "tetragonal",
    "-4": "tetragonal",
    "4/m": "tetragonal",
    "422": "tetragonal",
    "4mm": "tetragonal",
    "-42m": "tetragonal",
    "4/mmm": "tetragonal",
    "3": "trigonal",
    "-3": "trigonal",
    "32": "trigonal",
    "3m": "trigonal",
    "-3m": "trigonal",
    "6": "hexagonal",
    "-6": "hexagonal",
    "6/m": "hexagonal",
    "622": "hexagonal",
    "6mm": "hexagonal",
    "-6m2": "hexagonal",
    "6/mmm": "hexagonal",
    "23": "cubic",
    "m-3": "cubic",
    "432": "cubic",
    "-43m": "cubic",
    "m-3m": "cubic",
}

CRYSTAL_SYSTEM_PG_GROUPS = {
    "triclinic": ["1", "-1"],
    "monoclinic": ["2", "m", "2/m"],
    "orthorhombic": ["222", "mm2", "mmm"],
    "tetragonal": ["4", "-4", "4/m", "422", "4mm", "-42m", "4/mmm"],
    "trigonal": ["3", "-3", "32", "3m", "-3m"],
    "hexagonal": ["6", "-6", "6/m", "622", "6mm", "-6m2", "6/mmm"],
    "cubic": ["23", "m-3", "432", "-43m", "m-3m"],
}

CLUSTER_SIGNATURES = {
    "centrosymmetric": {
        "dielectric_allowed": 1,
        "piezoelectric_allowed": 0,
        "pyroelectric_allowed": 0,
        "shg_allowed": 0,
        "pockels_allowed": 0,
        "optical_activity_allowed": 0,
        "polar_allowed": 0,
        "chiral_allowed": 0,
    },
    "nonpolar_optically_active": {
        "dielectric_allowed": 1,
        "piezoelectric_allowed": 0,
        "pyroelectric_allowed": 0,
        "shg_allowed": 1,
        "pockels_allowed": 0,
        "optical_activity_allowed": 1,
        "polar_allowed": 0,
        "chiral_allowed": 1,
    },
    "nonpolar_piezo_achiral": {
        "dielectric_allowed": 1,
        "piezoelectric_allowed": 1,
        "pyroelectric_allowed": 0,
        "shg_allowed": 1,
        "pockels_allowed": 1,
        "optical_activity_allowed": 0,
        "polar_allowed": 0,
        "chiral_allowed": 0,
    },
    "nonpolar_piezo_chiral": {
        "dielectric_allowed": 1,
        "piezoelectric_allowed": 1,
        "pyroelectric_allowed": 0,
        "shg_allowed": 1,
        "pockels_allowed": 1,
        "optical_activity_allowed": 1,
        "polar_allowed": 0,
        "chiral_allowed": 1,
    },
    "polar_achiral": {
        "dielectric_allowed": 1,
        "piezoelectric_allowed": 1,
        "pyroelectric_allowed": 1,
        "shg_allowed": 1,
        "pockels_allowed": 1,
        "optical_activity_allowed": 0,
        "polar_allowed": 1,
        "chiral_allowed": 0,
    },
    "polar_chiral": {
        "dielectric_allowed": 1,
        "piezoelectric_allowed": 1,
        "pyroelectric_allowed": 1,
        "shg_allowed": 1,
        "pockels_allowed": 1,
        "optical_activity_allowed": 1,
        "polar_allowed": 1,
        "chiral_allowed": 1,
    },
}

FUNCTIONAL_TARGETS = [
    "piezoelectric_allowed",
    "pyroelectric_allowed",
    "shg_allowed",
    "pockels_allowed",
    "optical_activity_allowed",
]

PG_ORDER = [
    "1", "-1", "2", "m", "2/m", "222", "mm2", "mmm",
    "4", "-4", "4/m", "422", "4mm", "-42m", "4/mmm",
    "3", "-3", "32", "3m", "-3m",
    "6", "-6", "6/m", "622", "6mm", "-6m2", "6/mmm",
    "23", "m-3", "432", "-43m", "m-3m",
]

# UTILITIES

def status(msg: str) -> None:
    print(f"\n[{(time.time() - START_TIME) / 60:7.2f} min] {msg}", flush=True)


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_json_safe(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): make_json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [make_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return make_json_safe(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    if o is None or isinstance(o, (str, int, float, bool)):
        return o
    # Never allow fitted model/preprocessor objects to break JSON reports.
    # Full fitted objects are saved separately with joblib/torch; JSON summaries
    # should only contain metrics and plain metadata.
    return f"<{o.__class__.__name__}>"


def save_json(o: Any, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(make_json_safe(o), f, indent=2)


def metrics_only_results(results: Any) -> Any:
    """Return only serializable metrics from nested stage results.

    Regression stage functions keep fitted suites in memory for immediate use,
    but the final pipeline JSON should not try to serialize PyTorch models,
    LightGBM objects, or TargetAwareCompressor instances.
    """
    if isinstance(results, dict):
        if "metrics" in results and set(results.keys()) <= {"metrics", "suite"}:
            return metrics_only_results(results["metrics"])
        return {k: metrics_only_results(v) for k, v in results.items() if k != "suite"}
    if isinstance(results, list):
        return [metrics_only_results(v) for v in results]
    return results


# Training-time plotting is provided by scripts/training_plots.py and rebound near the formula-only wrapper.

def reduced_formula_safe(formula: Any) -> str:
    if not PYMATGEN_AVAILABLE:
        return str(formula)
    try:
        return Composition(str(formula)).reduced_formula
    except Exception:
        return str(formula)


def clean_numeric_value(x: Any) -> float:
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    if s.lower() in ["n/a", "nan", "none", ""]:
        return np.nan
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    return float(m.group()) if m else np.nan


def deduplicate_columns(df: pd.DataFrame, tag: str = "") -> pd.DataFrame:
    if not df.columns.duplicated().any():
        return df
    n = int(df.columns.duplicated().sum())
    print(f"  Removed {n} duplicated columns from {tag} input", flush=True)
    return df.loc[:, ~df.columns.duplicated()].copy()


def setup_dirs(base_dir: Path) -> Dict[str, Path]:
    out = base_dir / "ml_results"
    dirs = {
        "base": base_dir,
        "results": out,
        "features": out / "features",
        "models": out / "models",
        "figures": out / "figures",
        "metrics": out / "metrics",
        "splits": out / "splits",
        "reports": out / "reports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def setup_paths(base_dir: Path) -> Dict[str, Path]:
    return {
        "point_groups": base_dir / "mp_alloys_point_groups.csv",
        "dielectric": base_dir / "mp_dielectric_full_database.csv",
        "piezoelectric": base_dir / "mp_piezoelectric_full_database.csv",
        "ferroelectric": base_dir / "ferroelectrics_ext_crystal_functional.csv",
    }


def _candidate_driver_generator_scripts(base_dir: Path, args: argparse.Namespace) -> List[Path]:
    """Candidate locations for create_target_influence_driver_jsons.py.

    In notebook usage the script is usually saved next to this pipeline file,
    next to the notebook/current working directory, or inside the project base
    directory.  The generator is optional: if it is missing, the pipeline still
    runs with built-in driver features.
    """
    paths: List[Path] = []
    explicit = getattr(args, "driver_analysis_script", None)
    if explicit:
        paths.append(Path(explicit))
    try:
        paths.append(Path(__file__).resolve().parent / "create_target_influence_driver_jsons.py")
    except Exception:
        pass
    paths.extend([
        Path.cwd() / "create_target_influence_driver_jsons.py",
        base_dir / "create_target_influence_driver_jsons.py",
        base_dir.parent / "create_target_influence_driver_jsons.py",
        Path("/mnt/data/create_target_influence_driver_jsons.py"),
    ])
    out: List[Path] = []
    seen = set()
    for q in paths:
        qs = str(q)
        if qs not in seen:
            out.append(q)
            seen.add(qs)
    return out


def maybe_generate_driver_analysis_files(base_dir: Path, dirs: Dict[str, Path], args: argparse.Namespace) -> Dict[str, str]:
    """Run create_target_influence_driver_jsons.py before training when needed.

    Outputs are stored in ``base_dir/ml_results/metrics`` by default.  The
    created files include both JSON summaries and the selected-feature CSVs used
    by the feature-family selector.  This function is intentionally non-fatal:
    if the generator is unavailable or fails, the main ML pipeline continues.
    """
    if not bool(getattr(args, "generate_driver_analysis", True)):
        return {}

    output_dir = Path(getattr(args, "driver_analysis_output_dir", "") or dirs["metrics"])
    output_dir.mkdir(parents=True, exist_ok=True)
    expected = [
        output_dir / "target_influence_analysis_summary.json",
        output_dir / "five_target_driver_analysis_summary.json",
        output_dir / "eij_max_selected_top_features.csv",
        output_dir / "epsilon_i_selected_top_features.csv",
        output_dir / "polarization_selected_top_features.csv",
    ]
    force = bool(getattr(args, "force_generate_driver_analysis", False))
    if (not force) and all(q.exists() for q in expected):
        print(f"  driver-analysis files already available in: {output_dir}", flush=True)
        if not getattr(args, "driver_analysis_json", None):
            args.driver_analysis_json = str(output_dir / "five_target_driver_analysis_summary.json")
        if not getattr(args, "selected_feature_csv_dir", None):
            args.selected_feature_csv_dir = str(output_dir)
        return {"output_dir": str(output_dir), "skipped": "already_exists"}

    script = None
    for cand in _candidate_driver_generator_scripts(base_dir, args):
        if cand.exists():
            script = cand
            break
    if script is None:
        print("  driver-analysis generator script not found; continuing without regenerating JSON/CSV driver files", flush=True)
        return {}

    status(f"Generating target influence/driver JSONs using {script.name}")
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("create_target_influence_driver_jsons", str(script))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import generator script: {script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "create_jsons"):
            raise AttributeError("Generator script does not define create_jsons(...)")
        created = mod.create_jsons(
            base_dir=base_dir,
            output_dir=output_dir,
            top_n_features=int(getattr(args, "driver_analysis_top_n_features", 80)),
        )
        # Make the new files the primary source for the training pipeline.
        five = output_dir / "five_target_driver_analysis_summary.json"
        full = output_dir / "target_influence_analysis_summary.json"
        if five.exists():
            args.driver_analysis_json = str(five)
        elif full.exists():
            args.driver_analysis_json = str(full)
        args.selected_feature_csv_dir = str(output_dir)
        print(f"  target influence/driver files written to: {output_dir}", flush=True)
        return {str(k): str(v) for k, v in (created or {}).items()}
    except SystemExit as e:
        print(f"  Warning: driver-analysis generator exited early: {e}", flush=True)
    except Exception as e:
        print(f"  Warning: driver-analysis generation failed: {e}", flush=True)
    return {}


def safe_read_csv(path: Path, required: bool = True) -> Optional[pd.DataFrame]:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required CSV missing: {path}")
        print(f"Optional CSV missing: {path}")
        return None
    return pd.read_csv(path)


def group_split_indices(
    df: pd.DataFrame,
    y: Optional[np.ndarray],
    formula_col: str,
    test_size: float,
    seed: int,
    stratify: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(df))
    groups = None
    if formula_col in df.columns:
        groups = np.asarray([reduced_formula_safe(x) for x in df[formula_col].astype(str).values])
    if groups is not None and len(np.unique(groups)) > 20:
        try:
            gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            return next(gss.split(idx, y if y is not None else idx, groups=groups))
        except Exception:
            pass
    try:
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=stratify)
    except Exception:
        return train_test_split(idx, test_size=test_size, random_state=seed, stratify=None)


def make_strata(y: np.ndarray, bins: int = 8) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    try:
        q = pd.qcut(y, q=min(bins, max(2, len(np.unique(y)))), labels=False, duplicates="drop")
        q = np.asarray(q)
        q = np.where(pd.isna(q), 0, q).astype(int)
        return q
    except Exception:
        return np.zeros(len(y), dtype=int)


# TARGET TRANSFORMS

def transform_target(y: np.ndarray, target: str) -> np.ndarray:
    y = np.asarray(y, dtype=float)

    if target in ["eps_total_avg", "eps_electronic_avg"]:
        y = np.where(y <= 0, np.nan, y)
        return np.log10(y)

    if target == "eps_ionic_avg":
        y = np.where(y < 0, np.nan, y)
        return np.log10(y + DIELECTRIC_LOG_OFFSET)

    if target == "e_ij_max":
        y = np.where(y < PIEZO_ZERO_THRESHOLD, 0.0, y)
        return np.log10(y + PIEZO_ZERO_THRESHOLD)

    if target == "polarization_uC_cm2":
        y = np.where(y < 0, np.nan, y)
        return np.log10(y + FERRO_POLARIZATION_OFFSET)

    if target == "polar_bandgap_eV":
        return y

    if target == "energy_diff_eV_atom":
        return np.sign(y) * np.log1p(np.abs(y))

    return y


def inverse_transform_target(y_trans: np.ndarray, target: str) -> np.ndarray:
    y_trans = np.asarray(y_trans, dtype=float)

    if target in ["eps_total_avg", "eps_electronic_avg"]:
        return 10.0 ** y_trans

    if target == "eps_ionic_avg":
        return np.clip((10.0 ** y_trans) - DIELECTRIC_LOG_OFFSET, 0.0, None)

    if target == "e_ij_max":
        return np.clip((10.0 ** y_trans) - PIEZO_ZERO_THRESHOLD, 0.0, None)

    if target == "polarization_uC_cm2":
        return np.clip((10.0 ** y_trans) - FERRO_POLARIZATION_OFFSET, 0.0, None)

    if target == "polar_bandgap_eV":
        return y_trans

    if target == "energy_diff_eV_atom":
        return np.sign(y_trans) * np.expm1(np.abs(y_trans))

    return y_trans


# FEATURE ENGINEERING
# Formula feature construction and cache refresh are centralized in scripts/featurize.py.

def add_functional_labels(df: pd.DataFrame, pg_col: str = "point_group") -> pd.DataFrame:
    df = df.copy()
    df[pg_col] = df[pg_col].astype(str)
    df["crystal_system"] = df[pg_col].map(POINT_GROUP_TO_CRYSTAL_SYSTEM)
    df["functional_cluster"] = df[pg_col].map(FUNCTIONAL_CLUSTER_MAP)
    df = df[df["crystal_system"].notna()].copy()
    df["functional_cluster"] = df["functional_cluster"].fillna("centrosymmetric")
    for t in ["dielectric_allowed", "polar_allowed", "chiral_allowed", *FUNCTIONAL_TARGETS]:
        df[t] = df["functional_cluster"].map(lambda c: CLUSTER_SIGNATURES.get(c, {}).get(t, 0)).astype(int)
    return df.reset_index(drop=True)


def get_numeric_feature_columns(
    df: pd.DataFrame,
    exclude: Optional[Iterable[str]] = None,
    exclude_true_symmetry: bool = True,
) -> List[str]:
    ex = {
        "material_id", "Identifier",
        "formula", "Formula",
        "composition",
        "elements",
        "symmetry",
        "point_group", "spacegroup_number", "spacegroup_symbol", "crystal_system",
        "functional_cluster",
        "dielectric_allowed", "polar_allowed", "chiral_allowed", *FUNCTIONAL_TARGETS,
        "eps_total_avg", "eps_electronic_avg", "eps_ionic_avg",
        "eps_total_xx", "eps_total_yy", "eps_total_zz",
        "eps_electronic_xx", "eps_electronic_yy", "eps_electronic_zz",
        "eps_ionic_xx", "eps_ionic_yy", "eps_ionic_zz",
        "e_ij_max", "d33_computed",
        "polarization_uC_cm2", "polar_bandgap_eV", "nonpolar_bandgap_eV", "energy_diff_eV_atom",
        "Polarization", "Polar_bandgap", "Nonpolar_bandgap", "Energy_diff",
        "max_direction", "strain_for_max",
    }
    if exclude:
        ex.update(set(exclude))
    if not exclude_true_symmetry:
        ex -= {"point_group", "spacegroup_number", "spacegroup_symbol", "crystal_system"}
    cols = []
    for c in df.columns:
        if c in ex:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return list(dict.fromkeys(cols))


# FEATURE SELECTION / COMPRESSION


def regression_feature_priority_multiplier(feature_name: str, compressor_name: str) -> float:
    """Prior-aware feature ranking boost for physically important cascaded priors.

    This does not use the target values of validation/test samples. It only tells
    the target-aware selector not to discard known high-value priors such as
    predicted polar bandgap, predicted electronic dielectric, and predicted
    symmetry probabilities for e_ij_max.  It also protects electronic-dielectric
    and symmetry priors for ionic dielectric and polarization regressions.
    """
    f = str(feature_name)
    n = str(compressor_name)
    mult = 1.0

    # e_ij_max: prioritize polar distortion/electronic dielectric/symmetry.
    if "piezoelectric_e_ij_max" in n:
        if any(tok in f for tok in [
            "predicted_ferro_polar_bandgap_eV", "log10_predicted_ferro_polar_bandgap_eV",
            "predicted_ferro_polarization_uC_cm2", "log10_predicted_ferro_polarization",
            "ferro_prior_product", "ferro_polar_bandgap_x_eps_electronic",
        ]):
            mult *= 7.5
        if any(tok in f for tok in [
            "predicted_eps_electronic_avg", "log10_predicted_eps_electronic_avg",
            "confidence_weighted_eps_electronic", "dielectric_electronic_x_",
        ]):
            mult *= 6.5
        if f.startswith("crystal_sys_prob_") or f.startswith("pg_prob_") or f.startswith("pg_prior_"):
            mult *= 5.5
        if any(tok in f for tok in ["point_group_confidence", "crystal_system_confidence", "functional_cluster_confidence"]):
            mult *= 5.0
        if any(tok in f for tok in [
            "oxide_d0", "oxide_lone_pair", "polar_softness", "piezo_polar", "piezo_oxide",
            "d0_fraction", "lone_pair_fraction", "high_polarizability", "ionic_softness",
            "driver_high_eij_score", "driver_high_eps_ionic_score", "nitride_d0_interaction",
            "oxide_d0_interaction", "d0_cation_fraction", "lone_pair_cation_fraction",
            "oxide_lone_pair_interaction", "driver_polar_softness_score",
            "piezo_coupled_", "predicted_eps_ionic_residual",
            "piezo_struct_", "BiTiO", "aurivillius", "perovskite_soft",
        ]):
            mult *= 5.2

    # Ionic dielectric: ionic part is lattice-mediated, so symmetry/electronic
    # dielectric/polar-softness features should not be lost during selection.
    elif "dielectric_ionic" in n:
        if any(tok in f for tok in [
            "predicted_eps_electronic_avg", "log10_predicted_eps_electronic_avg",
            "confidence_weighted_eps_electronic", "dielectric_electronic_x_",
        ]):
            mult *= 5.0
        if f.startswith("crystal_sys_prob_") or f.startswith("pg_prob_") or f.startswith("pg_prior_"):
            mult *= 3.5
        if any(tok in f for tok in [
            "oxide_d0", "oxide_lone_pair", "polar_softness", "ionic_softness",
            "d0_fraction", "lone_pair_fraction", "high_polarizability", "ferro_like",
            "driver_high_eps_ionic_score", "driver_ionic_softness_score", "oxide_d0_interaction",
            "nitride_d0_interaction", "d0_cation_fraction", "oxide_lone_pair_interaction",
            "lone_pair_cation_fraction", "predicted_eps_ionic_residual",
        ]):
            mult *= 2.8

    # Ferroelectric polarization: keep symmetry/electronic-dielectric and polar
    # chemistry proxies under small-data feature pressure.
    elif "ferroelectric_polarization" in n:
        if any(tok in f for tok in [
            "predicted_eps_electronic_avg", "log10_predicted_eps_electronic_avg",
            "confidence_weighted_eps_electronic",
        ]):
            mult *= 4.5
        if f.startswith("crystal_sys_prob_") or f.startswith("pg_prob_") or f.startswith("pg_prior_"):
            mult *= 3.5
        if any(tok in f for tok in [
            "oxide_d0", "oxide_lone_pair", "polar_softness", "ferro_oxide",
            "d0_fraction", "lone_pair_fraction", "high_polarizability", "ionic_softness",
            "driver_high_polarization_score", "driver_high_polar_bandgap_score",
            "nitride_d0_interaction", "light_wide_gap_fraction", "pnictogen_frac",
        ]):
            mult *= 2.6

    # Polar bandgap already performs well; keep electronic descriptors but do not
    # overconstrain it.
    elif "ferroelectric_polar_bandgap" in n:
        if any(tok in f for tok in ["predicted_eps_electronic_avg", "log10_predicted_eps_electronic_avg"]):
            mult *= 2.8
        if any(tok in f for tok in ["driver_high_polar_bandgap_score", "light_wide_gap_fraction", "fluoride_fraction", "halide_fraction"]):
            mult *= 3.2
        if f.startswith("crystal_sys_prob_") or f.startswith("pg_prob_"):
            mult *= 1.8

    return float(mult)


class TargetAwareCompressor:
    """
    Impute -> variance filter -> target-aware ranking -> optional PCA/PLS -> optional robust scaling.

    Default for high-accuracy regressions is method='none'.
    PLS/PCA can be enabled for small data or downstream compact models.
    """

    def __init__(
        self,
        task: str,
        max_selected: int,
        name: str,
        method: str = "none",
        reduced_dim: int = 64,
        pca_variance_floor: float = 0.98,
        scale: bool = True,
        missing_threshold: float = 0.60,
        corr_threshold: float = 0.98,
        random_state: int = RANDOM_STATE,
        report_dir: Optional[Path] = None,
        use_tree_score: bool = True,
    ):
        self.task = task
        self.max_selected = max_selected
        self.name = name
        self.method = method
        self.reduced_dim = reduced_dim
        self.pca_variance_floor = pca_variance_floor
        self.scale = scale
        self.missing_threshold = missing_threshold
        self.corr_threshold = corr_threshold
        self.random_state = random_state
        self.report_dir = report_dir
        self.use_tree_score = use_tree_score

        self.imputer = SimpleImputer(strategy="median")
        self.var = VarianceThreshold(1e-12)
        self.scaler = RobustScaler()
        self.reducer = None

    @staticmethod
    def _to_numeric(X: pd.DataFrame) -> pd.DataFrame:
        X = deduplicate_columns(X, "compressor")
        return X.apply(lambda s: pd.to_numeric(s, errors="coerce").astype(float))

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "TargetAwareCompressor":
        X = self._to_numeric(X.copy())
        self.columns_in_ = list(X.columns)

        status(f"{self.name}: selecting from {X.shape[0]} x {X.shape[1]}")
        miss = X.isna().mean()
        self.cols_miss_ = [c for c in X.columns if float(miss[c]) <= self.missing_threshold]
        X = X[self.cols_miss_]

        Xi = self.imputer.fit_transform(X)
        Xv = self.var.fit_transform(Xi)
        self.cols_var_ = [c for c, keep in zip(self.cols_miss_, self.var.get_support()) if keep]

        n = Xv.shape[1]
        y_arr = np.asarray(y).reshape(-1) if y is not None else None
        score = np.zeros(n, dtype=float)

        if y_arr is not None and len(np.unique(y_arr[np.isfinite(y_arr)])) > 1:
            valid = np.isfinite(y_arr)
            Xs = Xv[valid]
            ys = y_arr[valid]
            if len(ys) > 20000:
                rng = np.random.default_rng(self.random_state)
                idx = rng.choice(len(ys), 20000, replace=False)
                Xs = Xs[idx]
                ys = ys[idx]
            try:
                if self.task == "classification":
                    f, _ = f_classif(Xs, ys.astype(int))
                    mi = mutual_info_classif(Xs, ys.astype(int), random_state=self.random_state, discrete_features=False)
                else:
                    f, _ = f_regression(Xs, ys)
                    mi = mutual_info_regression(Xs, ys, random_state=self.random_state, discrete_features=False)
                f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)
                mi = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
                f = f / (np.nanmax(f) + 1e-12)
                mi = mi / (np.nanmax(mi) + 1e-12)

                # Nonlinear feature relevance: univariate F/MI often misses
                # threshold and interaction effects that dominate dielectric and
                # piezoelectric responses.  A shallow ExtraTrees probe gives a
                # low-cost nonlinear importance score used only for ranking.
                tree_score = np.zeros_like(f, dtype=float)
                if self.use_tree_score and self.task == "regression" and Xs.shape[0] >= 80 and Xs.shape[1] >= 8:
                    try:
                        probe = ExtraTreesRegressor(
                            n_estimators=220,
                            max_features=min(0.75, max(0.25, 80.0 / max(Xs.shape[1], 1))),
                            min_samples_leaf=max(1, int(0.003 * Xs.shape[0])),
                            bootstrap=True,
                            random_state=self.random_state,
                            n_jobs=N_THREADS,
                        )
                        probe.fit(Xs, ys)
                        tree_score = np.nan_to_num(probe.feature_importances_, nan=0.0, posinf=0.0, neginf=0.0)
                        tree_score = tree_score / (np.nanmax(tree_score) + 1e-12)
                    except Exception:
                        tree_score = np.zeros_like(f, dtype=float)

                if self.task == "regression":
                    score = 0.40 * f + 0.25 * mi + 0.35 * tree_score
                else:
                    score = 0.65 * f + 0.35 * mi
            except Exception:
                score = np.nan_to_num(np.var(Xs, axis=0), nan=0.0)

        # Physics-prior score boost.  This explicitly gives higher selection
        # weight to predicted polar bandgap, predicted electronic dielectric,
        # and predicted CS/PG probabilities for e_ij_max, and analogous priors
        # for ionic dielectric and ferroelectric polarization.
        try:
            mult = np.asarray([regression_feature_priority_multiplier(c, self.name) for c in self.cols_var_], dtype=float)
            if self.task == "regression" and len(mult) == len(score):
                score = score * mult + 1e-4 * (mult - 1.0)
        except Exception:
            pass

        order = np.argsort(score)[::-1]
        keep = order[: min(self.max_selected, n)]
        self.selected_idx_ = np.asarray(keep, dtype=int)
        self.selected_features_ = [self.cols_var_[i] for i in self.selected_idx_]

        Xsel = Xv[:, self.selected_idx_].astype(np.float32)
        if self.scale:
            Xsel = self.scaler.fit_transform(Xsel).astype(np.float32)

        self.reducer_info_ = {
            "raw_dim": len(self.columns_in_),
            "selected_dim": int(Xsel.shape[1]),
            "final_dim": int(Xsel.shape[1]),
            "method": self.method,
            "pca_explained_variance": np.nan,
            "pls_mean_abs_corr": np.nan,
        }

        if self.method == "pca":
            max_components = min(self.reduced_dim, Xsel.shape[1], Xsel.shape[0] - 1)
            pca_full = PCA(n_components=max_components, random_state=self.random_state)
            Z = pca_full.fit_transform(Xsel)
            var = float(np.sum(pca_full.explained_variance_ratio_))
            self.reducer = pca_full
            self.reducer_info_["final_dim"] = int(Z.shape[1])
            self.reducer_info_["pca_explained_variance"] = var
            print(
                f"[{self.name}] raw {len(self.columns_in_)} -> selected {len(self.selected_features_)} "
                f"-> PCA {Z.shape[1]} features (var={var:.3f})",
                flush=True,
            )
        elif self.method == "pls":
            if y_arr is None:
                self.method = "none"
            else:
                max_components = min(self.reduced_dim, Xsel.shape[1], Xsel.shape[0] - 2)
                if max_components >= 1:
                    self.reducer = PLSRegression(n_components=max_components, scale=False)
                    self.reducer.fit(Xsel, y_arr.reshape(-1, 1))
                    Z = self.reducer.transform(Xsel)
                    corrs = []
                    for j in range(Z.shape[1]):
                        try:
                            r = np.corrcoef(Z[:, j], y_arr)[0, 1]
                        except Exception:
                            r = np.nan
                        if np.isfinite(r):
                            corrs.append(abs(r))
                    self.reducer_info_["final_dim"] = int(Z.shape[1])
                    self.reducer_info_["pls_mean_abs_corr"] = float(np.mean(corrs)) if corrs else np.nan
                    print(
                        f"[{self.name}] raw {len(self.columns_in_)} -> selected {len(self.selected_features_)} "
                        f"-> PLS {Z.shape[1]} features (mean|r_y|={self.reducer_info_['pls_mean_abs_corr']:.3f})",
                        flush=True,
                    )
                else:
                    self.reducer = None
        else:
            print(
                f"[{self.name}] raw {len(self.columns_in_)} -> selected {len(self.selected_features_)} "
                f"features used directly (no PCA/PLS)",
                flush=True,
            )

        if self.report_dir:
            safe = re.sub(r"[^A-Za-z0-9_]+", "_", self.name)
            pd.DataFrame({"feature": self.selected_features_}).to_csv(self.report_dir / f"{safe}_selected_features.csv", index=False)

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = self._to_numeric(X.copy())
        for c in self.columns_in_:
            if c not in X.columns:
                X[c] = np.nan
        X = X[self.columns_in_]
        Xi = self.imputer.transform(X[self.cols_miss_])
        Xv = self.var.transform(Xi)
        Xsel = Xv[:, self.selected_idx_].astype(np.float32)
        if self.scale:
            Xsel = self.scaler.transform(Xsel).astype(np.float32)
        if self.reducer is not None:
            Xsel = self.reducer.transform(Xsel).astype(np.float32)
        return np.nan_to_num(Xsel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


    def fit_transform(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> np.ndarray:
        self.fit(X, y)
        return self.transform(X)


# CLASSIFICATION

def _make_binary_lgbm(pos: int, neg: int, seed: int, rare: bool = False) -> Any:
    if not LIGHTGBM_AVAILABLE:
        raise RuntimeError("LightGBM is required for classification heads.")
    ratio = neg / max(pos, 1)
    spw = float(np.clip(np.log1p(ratio) * 2.0, 1.0, 500.0))
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1200 if not rare else 1600,
        learning_rate=0.035 if not rare else 0.028,
        num_leaves=48 if not rare else 40,
        max_depth=8 if not rare else 7,
        min_child_samples=10 if not rare else 5,
        subsample=0.92,
        colsample_bytree=0.90,
        reg_alpha=0.15,
        reg_lambda=6.0,
        scale_pos_weight=spw,
        random_state=seed,
        n_jobs=N_THREADS,
        force_col_wise=True,
        verbose=-1,
    )


def optimize_threshold_f2(y_true: np.ndarray, prob: np.ndarray, beta: float = 2.0) -> Tuple[float, Dict[str, float]]:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    grid = np.unique(np.concatenate([np.linspace(0.01, 0.99, 80), np.quantile(prob, np.linspace(0.01, 0.99, 60))]))
    best_t, best_score = 0.5, -np.inf
    best = {}
    for t in grid:
        pred = (prob >= t).astype(int)
        f2 = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        bacc = balanced_accuracy_score(y_true, pred)
        score = 0.70 * f2 + 0.30 * bacc
        if score > best_score:
            best_score = score
            best_t = float(t)
            best = {
                "threshold": float(t),
                "f2": float(f2),
                "balanced_accuracy": float(bacc),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "accuracy": float(accuracy_score(y_true, pred)),
            }
    return best_t, best


def predict_head_probability(head: Dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    pre = head["preprocessor"]
    Xh = pre.transform(X[head["feature_cols"]])
    model = head["model"]
    prob = model.predict_proba(Xh)[:, 1]
    return np.asarray(prob, dtype=float)


def fit_binary_head(
    Xtr_df: pd.DataFrame,
    Xva_df: pd.DataFrame,
    ytr: np.ndarray,
    yva: np.ndarray,
    name: str,
    seed: int,
    max_features: int,
    report_dir: Path,
    calibrate: bool = False,
) -> Dict[str, Any]:
    pos = int(np.sum(ytr == 1))
    neg = int(np.sum(ytr == 0))
    rare = pos < 1000
    pre = TargetAwareCompressor(
        task="classification",
        max_selected=max_features,
        name=f"{name}_head_preprocessor",
        method="none",
        scale=False,
        corr_threshold=0.98,
        random_state=seed,
        report_dir=report_dir,
    )
    Xtr = pre.fit_transform(Xtr_df, ytr)
    Xva = pre.transform(Xva_df)

    # Small oversampling only for ultra-rare labels.
    Xfit, yfit = Xtr, ytr
    if pos < 100:
        rng = np.random.default_rng(seed)
        idx_pos = np.where(ytr == 1)[0]
        if len(idx_pos):
            n_syn = min(400, max(80 - pos, 0))
            boot = rng.choice(idx_pos, size=n_syn, replace=True)
            noise = rng.normal(0, 0.015, size=(n_syn, Xtr.shape[1])).astype(np.float32)
            Xfit = np.vstack([Xtr, Xtr[boot] + noise])
            yfit = np.concatenate([ytr, np.ones(n_syn, dtype=int)])

    clf = _make_binary_lgbm(pos=max(int(np.sum(yfit == 1)), 1), neg=max(int(np.sum(yfit == 0)), 1), seed=seed, rare=rare)
    clf.fit(
        Xfit, yfit,
        eval_set=[(Xva, yva)],
        callbacks=[lgb.early_stopping(80, verbose=False)] if LIGHTGBM_AVAILABLE else None,
    )

    if calibrate and len(np.unique(yva)) == 2:
        try:
            cal = CalibratedClassifierCV(clf, method="sigmoid", cv="prefit")
            cal.fit(Xva, yva)
            clf = cal
        except Exception:
            pass

    prob_va = clf.predict_proba(Xva)[:, 1]
    thr, val_metrics = optimize_threshold_f2(yva, prob_va, beta=2.0)
    val_metrics["average_precision"] = float(average_precision_score(yva, prob_va)) if len(np.unique(yva)) == 2 else np.nan
    val_metrics["support_train"] = int(pos)
    val_metrics["neg_train"] = int(neg)
    val_metrics["selected_features"] = int(len(pre.selected_features_))

    print(
        f"      selected={len(pre.selected_features_)}, thr={thr:.3f}, "
        f"val_bal_acc={val_metrics['balanced_accuracy']:.3f}, "
        f"val_f2={val_metrics['f2']:.3f}, AP={val_metrics['average_precision']:.3f}",
        flush=True,
    )

    return {
        "name": name,
        "preprocessor": pre,
        "model": clf,
        "threshold": thr,
        "val_metrics": val_metrics,
        "feature_cols": list(Xtr_df.columns),
    }


def aggregate_formula_level(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    work = df.copy()
    work["formula_reduced"] = work["formula"].map(reduced_formula_safe)
    first_cols = ["formula"] + list(feature_cols)
    first = work.groupby("formula_reduced", sort=False)[first_cols].first().reset_index()
    pgl = work.groupby("formula_reduced", sort=False)["point_group"].agg(lambda x: sorted(set(map(str, x)))).reset_index(name="point_group_list")
    csl = work.groupby("formula_reduced", sort=False)["crystal_system"].agg(lambda x: sorted(set(map(str, x)))).reset_index(name="crystal_system_list")
    pgp = work.groupby("formula_reduced", sort=False)["point_group"].agg(lambda x: x.mode().iloc[0]).reset_index(name="point_group_primary")
    csp = work.groupby("formula_reduced", sort=False)["crystal_system"].agg(lambda x: x.mode().iloc[0]).reset_index(name="crystal_system_primary")
    clp = work.groupby("formula_reduced", sort=False)["functional_cluster"].agg(lambda x: x.mode().iloc[0]).reset_index(name="functional_cluster_primary")
    return first.merge(pgl, on="formula_reduced").merge(csl, on="formula_reduced").merge(pgp, on="formula_reduced").merge(csp, on="formula_reduced").merge(clp, on="formula_reduced")


def multilabel_topk_hit(Y: np.ndarray, prob: np.ndarray, k: int) -> float:
    hits, n = 0, 0
    for i in range(Y.shape[0]):
        true = set(np.where(Y[i] == 1)[0])
        if not true:
            continue
        pred = set(np.argsort(prob[i])[-k:])
        hits += int(bool(true & pred))
        n += 1
    return hits / max(n, 1)


def normalize_rows(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, 1e-12, None)
    return P / P.sum(axis=1, keepdims=True)


def apply_topk_crystal_system_mask(pg_prob: np.ndarray, cs_prob: np.ndarray, pg_classes: Sequence[str], cs_classes: Sequence[str], top_k: int = 2) -> np.ndarray:
    out = np.zeros_like(pg_prob, dtype=float)
    for i in range(pg_prob.shape[0]):
        allowed = set()
        for cs_idx in np.argsort(cs_prob[i])[-top_k:]:
            allowed.update(CRYSTAL_SYSTEM_PG_GROUPS.get(str(cs_classes[cs_idx]), []))
        mask = np.array([pg in allowed for pg in pg_classes], dtype=bool)
        if not mask.any():
            out[i] = pg_prob[i]
        else:
            out[i, mask] = pg_prob[i, mask]
            if out[i].sum() <= 0:
                out[i, mask] = 1.0
    return normalize_rows(out)


def cluster_prob_from_pg(pg_prob: np.ndarray, pg_classes: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    cluster_classes = sorted(set(FUNCTIONAL_CLUSTER_MAP.values()))
    out = np.zeros((pg_prob.shape[0], len(cluster_classes)), dtype=float)
    for j, cl in enumerate(cluster_classes):
        idx = [i for i, pg in enumerate(pg_classes) if FUNCTIONAL_CLUSTER_MAP.get(pg) == cl]
        if idx:
            out[:, j] = pg_prob[:, idx].sum(axis=1)
    return normalize_rows(out), cluster_classes


def metric_multilabel(prefix: str, Y: np.ndarray, P: np.ndarray, thresholds: Optional[np.ndarray] = None) -> Dict[str, float]:
    if thresholds is None:
        thresholds = np.full(Y.shape[1], 0.5)
    pred = (P >= thresholds.reshape(1, -1)).astype(int)
    per_acc = []
    per_bacc = []
    per_f1 = []
    for j in range(Y.shape[1]):
        per_acc.append(accuracy_score(Y[:, j], pred[:, j]))
        per_bacc.append(balanced_accuracy_score(Y[:, j], pred[:, j]))
        per_f1.append(f1_score(Y[:, j], pred[:, j], zero_division=0))
    return {
        f"{prefix}_binary_subset_accuracy": float(accuracy_score(Y, pred)),
        f"{prefix}_binary_hamming_loss": float(hamming_loss(Y, pred)),
        f"{prefix}_binary_micro_f1": float(f1_score(Y, pred, average="micro", zero_division=0)),
        f"{prefix}_binary_macro_f1": float(f1_score(Y, pred, average="macro", zero_division=0)),
        f"{prefix}_binary_weighted_f1": float(f1_score(Y, pred, average="weighted", zero_division=0)),
        f"{prefix}_binary_mean_binary_accuracy": float(np.mean(per_acc)),
        f"{prefix}_binary_mean_binary_balanced_accuracy": float(np.mean(per_bacc)),
        f"{prefix}_binary_mean_binary_f1": float(np.mean(per_f1)),
        f"{prefix}_binary_top1_hit_multilabel": float(multilabel_topk_hit(Y, P, 1)),
        f"{prefix}_binary_top2_hit_multilabel": float(multilabel_topk_hit(Y, P, 2)),
        f"{prefix}_binary_top3_hit_multilabel": float(multilabel_topk_hit(Y, P, 3)),
        f"{prefix}_binary_top5_hit_multilabel": float(multilabel_topk_hit(Y, P, min(5, Y.shape[1]))),
    }


def train_point_group_classifier(df_feat: pd.DataFrame, dirs: Dict[str, Path], args: argparse.Namespace) -> Tuple[Dict[str, Any], pd.DataFrame]:
    status("STAGE I: binary crystal-system and binary point-group relevance classification")
    df = add_functional_labels(df_feat, "point_group")
    feat_cols = get_numeric_feature_columns(df, exclude_true_symmetry=True)
    grouped = aggregate_formula_level(df, feat_cols)

    pg_classes = [p for p in PG_ORDER if p in set(df["point_group"].astype(str))]
    cs_classes = sorted(df["crystal_system"].astype(str).unique())
    cluster_classes = sorted(set(FUNCTIONAL_CLUSTER_MAP.values()))

    pg_to_i = {p: i for i, p in enumerate(pg_classes)}
    cs_to_i = {c: i for i, c in enumerate(cs_classes)}
    cl_to_i = {c: i for i, c in enumerate(cluster_classes)}

    Ypg = np.zeros((len(grouped), len(pg_classes)), dtype=int)
    for i, lst in enumerate(grouped["point_group_list"]):
        for pg in lst:
            if pg in pg_to_i:
                Ypg[i, pg_to_i[pg]] = 1

    Ycs = np.zeros((len(grouped), len(cs_classes)), dtype=int)
    for i, lst in enumerate(grouped["crystal_system_list"]):
        for cs in lst:
            if cs in cs_to_i:
                Ycs[i, cs_to_i[cs]] = 1

    ypg_primary = np.array([pg_to_i[p] for p in grouped["point_group_primary"].astype(str)])
    ycs_primary = np.array([cs_to_i[c] for c in grouped["crystal_system_primary"].astype(str)])
    ycl_primary = np.array([cl_to_i[c] for c in grouped["functional_cluster_primary"].astype(str)])

    tv, te = group_split_indices(grouped, ypg_primary, "formula_reduced", args.test_size, args.random_state, stratify=ypg_primary)
    tvdf = grouped.iloc[tv].reset_index(drop=True)
    tr_rel, va_rel = group_split_indices(tvdf, ypg_primary[tv], "formula_reduced", args.val_size, args.random_state + 1, stratify=ypg_primary[tv])
    tr = tv[tr_rel]
    va = tv[va_rel]

    Xall = grouped[feat_cols]
    Xtr, Xva, Xte = Xall.iloc[tr], Xall.iloc[va], Xall.iloc[te]

    status("Training per-head target-aware binary CS relevance models")
    cs_heads = []
    cs_prob_te_raw = np.zeros((len(te), len(cs_classes)), dtype=float)
    cs_prob_all_raw = np.zeros((len(grouped), len(cs_classes)), dtype=float)
    cs_thr = []
    for j, cs in enumerate(cs_classes):
        ytr, yva = Ycs[tr, j], Ycs[va, j]
        pos, neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
        print(f"  CS {j+1:02d}/{len(cs_classes)} {cs:>12s}: pos={pos}, neg={neg}, neg/pos={neg/max(pos,1):.1f}", flush=True)
        head = fit_binary_head(
            Xtr, Xva, ytr, yva, f"CS_{cs}",
            seed=args.random_state + 100 + j,
            max_features=args.max_features_cs_head,
            report_dir=dirs["metrics"],
            calibrate=args.calibrate_classification,
        )
        cs_heads.append(head)
        cs_thr.append(head["threshold"])
        cs_prob_te_raw[:, j] = predict_head_probability(head, Xte)
        cs_prob_all_raw[:, j] = predict_head_probability(head, Xall)
    cs_prob_te_bin = normalize_rows(cs_prob_te_raw)
    cs_prob_all_bin = normalize_rows(cs_prob_all_raw)

    status("Training direct multiclass CS classifier")
    cs_pre = TargetAwareCompressor(
        "classification", args.max_features_cs_head, "CS_multiclass_preprocessor",
        method="none", scale=False, report_dir=dirs["metrics"],
    )
    Xtr_cs_mc = cs_pre.fit_transform(Xtr, ycs_primary[tr])
    Xva_cs_mc = cs_pre.transform(Xva)
    Xte_cs_mc = cs_pre.transform(Xte)
    Xall_cs_mc = cs_pre.transform(Xall)

    cs_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(cs_classes),
        n_estimators=1200,
        learning_rate=0.035,
        num_leaves=64,
        max_depth=9,
        min_child_samples=10,
        subsample=0.90,
        colsample_bytree=0.90,
        reg_alpha=0.15,
        reg_lambda=6.0,
        class_weight="balanced",
        random_state=args.random_state + 100,
        n_jobs=N_THREADS,
        force_col_wise=True,
        verbose=-1,
    )
    cs_model.fit(
        Xtr_cs_mc, ycs_primary[tr],
        eval_set=[(Xva_cs_mc, ycs_primary[va])],
        callbacks=[lgb.early_stopping(80, verbose=False)] if LIGHTGBM_AVAILABLE else None,
    )
    cs_prob_te = normalize_rows(cs_model.predict_proba(Xte_cs_mc))
    cs_prob_all = normalize_rows(cs_model.predict_proba(Xall_cs_mc))

    status("Training direct functional-cluster classifier")
    fc_pre = TargetAwareCompressor(
        "classification", args.max_features_cls, "Functional_cluster_preprocessor",
        method="none", scale=False, report_dir=dirs["metrics"],
    )
    Xtr_fc = fc_pre.fit_transform(Xtr, ycl_primary[tr])
    Xva_fc = fc_pre.transform(Xva)
    Xte_fc = fc_pre.transform(Xte)
    Xall_fc = fc_pre.transform(Xall)

    fc_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(cluster_classes),
        n_estimators=1200,
        learning_rate=0.035,
        num_leaves=56,
        max_depth=9,
        min_child_samples=10,
        subsample=0.90,
        colsample_bytree=0.90,
        reg_alpha=0.15,
        reg_lambda=6.0,
        class_weight="balanced",
        random_state=args.random_state + 250,
        n_jobs=N_THREADS,
        force_col_wise=True,
        verbose=-1,
    )
    fc_model.fit(Xtr_fc, ycl_primary[tr], eval_set=[(Xva_fc, ycl_primary[va])], callbacks=[lgb.early_stopping(80, verbose=False)])
    fc_prob_te = fc_model.predict_proba(Xte_fc)
    fc_prob_all = fc_model.predict_proba(Xall_fc)

    Xall_pg = Xall.copy()
    for j, cs in enumerate(cs_classes):
        Xall_pg[f"cs_prior_{cs}"] = cs_prob_all[:, j]
    Xtr_pg = Xall_pg.iloc[tr]
    Xva_pg = Xall_pg.iloc[va]
    Xte_pg = Xall_pg.iloc[te]

    status("Training per-head target-aware binary PG relevance models")
    pg_heads = []
    pg_prob_te_raw = np.zeros((len(te), len(pg_classes)), dtype=float)
    pg_prob_all_raw = np.zeros((len(grouped), len(pg_classes)), dtype=float)
    pg_thr = []
    pg_head_rows = []
    for j, pg in enumerate(pg_classes):
        ytr, yva = Ypg[tr, j], Ypg[va, j]
        pos, neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
        print(f"  PG {j+1:02d}/{len(pg_classes)} {pg:>8s}: pos={pos}, neg={neg}, neg/pos={neg/max(pos,1):.1f}", flush=True)
        head = fit_binary_head(
            Xtr_pg, Xva_pg, ytr, yva, f"PG_{pg.replace('/', '_')}",
            seed=args.random_state + 300 + j,
            max_features=args.max_features_pg_head,
            report_dir=dirs["metrics"],
            calibrate=args.calibrate_classification,
        )
        pg_heads.append(head)
        pg_thr.append(head["threshold"])
        pg_prob_te_raw[:, j] = predict_head_probability(head, Xte_pg)
        pg_prob_all_raw[:, j] = predict_head_probability(head, Xall_pg)
        pg_head_rows.append({"point_group": pg, **head["val_metrics"]})

    pg_prob_te_bin = normalize_rows(pg_prob_te_raw)
    pg_prob_all_bin = normalize_rows(pg_prob_all_raw)

    status("Training direct multiclass PG classifier")
    pg_pre = TargetAwareCompressor(
        "classification", args.max_features_pg_head, "PG_multiclass_preprocessor",
        method="none", scale=False, report_dir=dirs["metrics"],
    )
    Xtr_pg_mc = pg_pre.fit_transform(Xtr_pg, ypg_primary[tr])
    Xva_pg_mc = pg_pre.transform(Xva_pg)
    Xte_pg_mc = pg_pre.transform(Xte_pg)
    Xall_pg_mc = pg_pre.transform(Xall_pg)

    pg_model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(pg_classes),
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=80,
        max_depth=10,
        min_child_samples=8,
        subsample=0.90,
        colsample_bytree=0.90,
        reg_alpha=0.20,
        reg_lambda=8.0,
        class_weight="balanced",
        random_state=args.random_state + 300,
        n_jobs=N_THREADS,
        force_col_wise=True,
        verbose=-1,
    )
    pg_model.fit(
        Xtr_pg_mc, ypg_primary[tr],
        eval_set=[(Xva_pg_mc, ypg_primary[va])],
        callbacks=[lgb.early_stopping(80, verbose=False)] if LIGHTGBM_AVAILABLE else None,
    )
    pg_prob_te = normalize_rows(pg_model.predict_proba(Xte_pg_mc))
    pg_prob_all = normalize_rows(pg_model.predict_proba(Xall_pg_mc))

    if args.pg_hierarchy_mask == "topk":
        pg_prob_te = apply_topk_crystal_system_mask(pg_prob_te, cs_prob_te, pg_classes, cs_classes, top_k=args.pg_hierarchy_topk)
        pg_prob_all = apply_topk_crystal_system_mask(pg_prob_all, cs_prob_all, pg_classes, cs_classes, top_k=args.pg_hierarchy_topk)
        pg_prob_te_bin = apply_topk_crystal_system_mask(pg_prob_te_bin, cs_prob_te_bin, pg_classes, cs_classes, top_k=args.pg_hierarchy_topk)
        pg_prob_all_bin = apply_topk_crystal_system_mask(pg_prob_all_bin, cs_prob_all_bin, pg_classes, cs_classes, top_k=args.pg_hierarchy_topk)

    cs_pred_primary = cs_prob_te.argmax(axis=1)
    pg_pred_primary = pg_prob_te.argmax(axis=1)
    fc_pred_direct = fc_prob_te.argmax(axis=1)
    fc_prob_pg_te, cluster_from_pg_classes = cluster_prob_from_pg(pg_prob_te, pg_classes)
    pg_cluster_aligned = np.zeros_like(fc_prob_te)
    for j, c in enumerate(cluster_classes):
        if c in cluster_from_pg_classes:
            pg_cluster_aligned[:, j] = fc_prob_pg_te[:, cluster_from_pg_classes.index(c)]
    fc_prob_hybrid_te = normalize_rows(args.functional_direct_weight * fc_prob_te + (1 - args.functional_direct_weight) * pg_cluster_aligned)
    fc_pred_hybrid = fc_prob_hybrid_te.argmax(axis=1)

    metrics = {
        "n_formula_groups": int(len(grouped)),
        "n_original_rows": int(len(df)),
        "architecture": "per-head binary CS + per-head binary PG + F2 thresholds + top-k CS hierarchy + direct functional cluster",
        "cs_primary_accuracy": float(accuracy_score(ycs_primary[te], cs_pred_primary)),
        "cs_primary_balanced_accuracy": float(balanced_accuracy_score(ycs_primary[te], cs_pred_primary)),
        "cs_primary_macro_f1": float(f1_score(ycs_primary[te], cs_pred_primary, average="macro", zero_division=0)),
        "cs_primary_mcc": float(matthews_corrcoef(ycs_primary[te], cs_pred_primary)),
        "pg_primary_accuracy_from_binary_heads": float(accuracy_score(ypg_primary[te], pg_pred_primary)),
        "pg_primary_balanced_accuracy_from_binary_heads": float(balanced_accuracy_score(ypg_primary[te], pg_pred_primary)),
        "pg_primary_macro_f1_from_binary_heads": float(f1_score(ypg_primary[te], pg_pred_primary, average="macro", zero_division=0)),
        "pg_primary_mcc": float(matthews_corrcoef(ypg_primary[te], pg_pred_primary)),
        "pg_top1_hit_multilabel": float(multilabel_topk_hit(Ypg[te], pg_prob_te_bin, 1)),
        "pg_top3_hit_multilabel": float(multilabel_topk_hit(Ypg[te], pg_prob_te_bin, 3)),
        "functional_cluster_direct_accuracy": float(accuracy_score(ycl_primary[te], fc_pred_direct)),
        "functional_cluster_direct_balanced_accuracy": float(balanced_accuracy_score(ycl_primary[te], fc_pred_direct)),
        "functional_cluster_direct_macro_f1": float(f1_score(ycl_primary[te], fc_pred_direct, average="macro", zero_division=0)),
        "functional_cluster_hybrid_accuracy": float(accuracy_score(ycl_primary[te], fc_pred_hybrid)),
        "functional_cluster_hybrid_balanced_accuracy": float(balanced_accuracy_score(ycl_primary[te], fc_pred_hybrid)),
        "functional_cluster_hybrid_macro_f1": float(f1_score(ycl_primary[te], fc_pred_hybrid, average="macro", zero_division=0)),
        "crystal_system_multilabel": metric_multilabel("crystal_system", Ycs[te], cs_prob_te_bin, np.asarray(cs_thr)),
        "point_group_multilabel": metric_multilabel("point_group", Ypg[te], pg_prob_te_bin, np.asarray(pg_thr)),
        "pg_classes": pg_classes,
        "cs_classes": cs_classes,
        "cluster_classes": cluster_classes,
    }

    print("\nStage I metrics:")
    print(json.dumps(make_json_safe(metrics), indent=2))
    save_json(metrics, dirs["metrics"] / "stage1_classification_metrics.json")
    pd.DataFrame(pg_head_rows).to_csv(dirs["metrics"] / "stage1_pg_per_head_validation_metrics.csv", index=False)

    pg_rows = []
    for j, pg in enumerate(pg_classes):
        pred = (pg_prob_te_raw[:, j] >= pg_thr[j]).astype(int)
        pg_rows.append({
            "class": pg,
            "support": int(Ypg[te, j].sum()),
            "threshold": float(pg_thr[j]),
            "binary_accuracy": float(accuracy_score(Ypg[te, j], pred)),
            "binary_balanced_accuracy": float(balanced_accuracy_score(Ypg[te, j], pred)),
            "binary_f1": float(f1_score(Ypg[te, j], pred, zero_division=0)),
            "average_precision": float(average_precision_score(Ypg[te, j], pg_prob_te_raw[:, j])) if len(np.unique(Ypg[te, j])) == 2 else np.nan,
        })
    pd.DataFrame(pg_rows).to_csv(dirs["metrics"] / "stage1_pg_per_class_test_metrics.csv", index=False)

    cs_rows = []
    for j, cs in enumerate(cs_classes):
        pred = (cs_prob_te_bin[:, j] >= cs_thr[j]).astype(int)
        cs_rows.append({
            "class": cs,
            "support": int(Ycs[te, j].sum()),
            "threshold": float(cs_thr[j]),
            "binary_accuracy": float(accuracy_score(Ycs[te, j], pred)),
            "binary_balanced_accuracy": float(balanced_accuracy_score(Ycs[te, j], pred)),
            "binary_f1": float(f1_score(Ycs[te, j], pred, zero_division=0)),
            "average_precision": float(average_precision_score(Ycs[te, j], cs_prob_te_bin[:, j])) if len(np.unique(Ycs[te, j])) == 2 else np.nan,
        })
    pd.DataFrame(cs_rows).to_csv(dirs["metrics"] / "stage1_cs_per_class_test_metrics.csv", index=False)

    pred_formula = grouped[["formula_reduced"]].copy()
    for j, cs in enumerate(cs_classes):
        pred_formula[f"crystal_sys_prob_{cs}"] = cs_prob_all[:, j]
    for j, pg in enumerate(pg_classes):
        pred_formula[f"pg_prob_{pg}"] = pg_prob_all[:, j]
    pred_formula["crystal_system_pred"] = np.asarray(cs_classes)[cs_prob_all.argmax(axis=1)]
    pred_formula["crystal_system_confidence"] = cs_prob_all.max(axis=1)
    pred_formula["point_group_pred"] = np.asarray(pg_classes)[pg_prob_all.argmax(axis=1)]
    pred_formula["point_group_confidence"] = pg_prob_all.max(axis=1)
    top = np.sort(pg_prob_all, axis=1)
    pred_formula["point_group_margin_top1_top2"] = top[:, -1] - top[:, -2]

    fc_prob_pg_all, cluster_from_pg_classes = cluster_prob_from_pg(pg_prob_all, pg_classes)
    fc_prob_all_aligned = np.zeros((len(grouped), len(cluster_classes)), dtype=float)
    for j, c in enumerate(cluster_classes):
        if c in cluster_from_pg_classes:
            fc_prob_all_aligned[:, j] = fc_prob_pg_all[:, cluster_from_pg_classes.index(c)]
    for j, c in enumerate(cluster_classes):
        pred_formula[f"functional_cluster_prob_from_pg_{c}"] = fc_prob_all_aligned[:, j]
        pred_formula[f"functional_cluster_prob_direct_{c}"] = fc_prob_all[:, j]
    fc_hyb_all = normalize_rows(args.functional_direct_weight * fc_prob_all + (1 - args.functional_direct_weight) * fc_prob_all_aligned)
    for j, c in enumerate(cluster_classes):
        pred_formula[f"functional_cluster_prob_{c}"] = fc_hyb_all[:, j]
    pred_formula["functional_cluster_pred_direct"] = np.asarray(cluster_classes)[fc_prob_all.argmax(axis=1)]
    pred_formula["functional_cluster_pred_hybrid"] = np.asarray(cluster_classes)[fc_hyb_all.argmax(axis=1)]
    pred_formula["functional_cluster_confidence_direct"] = fc_prob_all.max(axis=1)
    pred_formula["functional_cluster_confidence_hybrid"] = fc_hyb_all.max(axis=1)

    for t in FUNCTIONAL_TARGETS:
        cols = [
            f"pg_prob_{pg}" for pg in pg_classes
            if FUNCTIONAL_CLUSTER_MAP.get(pg) and CLUSTER_SIGNATURES[FUNCTIONAL_CLUSTER_MAP[pg]].get(t, 0) == 1
        ]
        pred_formula[f"pg_prior_{t}"] = pred_formula[cols].sum(axis=1) if cols else 0.0
        pred_formula[f"functional_prob_{t}"] = pred_formula[f"pg_prior_{t}"].clip(0, 1)
        pred_formula[f"functional_pred_{t}"] = (pred_formula[f"functional_prob_{t}"] >= 0.5).astype(int)

    shared = df.copy()
    shared["formula_reduced"] = shared["formula"].map(reduced_formula_safe)
    shared = shared.merge(pred_formula, on="formula_reduced", how="left")
    shared = shared.drop(columns=["formula_reduced"], errors="ignore")
    shared.to_csv(dirs["features"] / "shared_labeled_with_symmetry_priors_best_of_both.csv", index=False)

    joblib.dump({
        "cs_heads": cs_heads,
        "pg_heads": pg_heads,
        "cs_model": cs_model,
        "cs_preprocessor": cs_pre,
        "pg_model": pg_model,
        "pg_preprocessor": pg_pre,
        "fc_preprocessor": fc_pre,
        "fc_model": fc_model,
        "cs_feature_cols": list(Xtr.columns),
        "pg_feature_cols": list(Xtr_pg.columns),
        "fc_feature_cols": list(Xtr.columns),
        "feature_cols": feat_cols,
        "pg_classes": pg_classes,
        "cs_classes": cs_classes,
        "cluster_classes": cluster_classes,
        "symmetry_mode": "direct_multiclass",
        "metrics": metrics,
    }, dirs["models"] / "stage1_symmetry_classifier.joblib", compress=3)

    return {"metrics": metrics}, shared


def add_functional_predictions_from_pg(shared: pd.DataFrame, metric_dir: Path) -> Tuple[Dict[str, Any], pd.DataFrame]:
    status("STAGE III: hybrid functional eligibility from point-group and direct-cluster probabilities")
    shared = shared.copy()
    y_true_cols = [c for c in FUNCTIONAL_TARGETS if c in shared.columns]
    if y_true_cols:
        y_true = shared[y_true_cols].astype(int).values
        y_pred = shared[[f"functional_pred_{c}" for c in y_true_cols]].astype(int).values
        metrics = {
            "subset_accuracy_full_table": float(accuracy_score(y_true, y_pred)),
            "hamming_loss_full_table": float(hamming_loss(y_true, y_pred)),
            "micro_f1_full_table": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "macro_f1_full_table": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        }
    else:
        metrics = {}
    save_json(metrics, metric_dir / "stage3_functional_eligibility_metrics.json")
    return {"metrics": metrics}, shared




# ENHANCED REGRESSION HELPERS

class StackingEnsemble:
    """Validation-fitted linear stacker for regression model outputs.

    The base models are trained on the training split. Their validation
    predictions are used to fit a regularized Ridge meta-model. This is more
    flexible than inverse-MAE weighting and usually improves the combined model
    when tree and neural predictions have different bias patterns.
    """

    def __init__(self, alphas: Optional[np.ndarray] = None):
        self.alphas = alphas if alphas is not None else np.logspace(-4, 3, 20)
        self.model: Optional[RidgeCV] = None
        self.names: List[str] = []

    def fit(self, preds: Dict[str, np.ndarray], y: np.ndarray) -> "StackingEnsemble":
        self.names = sorted(preds.keys())
        X = np.column_stack([np.asarray(preds[n], dtype=float) for n in self.names])
        self.model = RidgeCV(alphas=self.alphas)
        self.model.fit(X, np.asarray(y, dtype=float))
        return self

    def predict(self, preds: Dict[str, np.ndarray]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("StackingEnsemble must be fitted before prediction.")
        X = np.column_stack([np.asarray(preds[n], dtype=float) for n in self.names])
        return self.model.predict(X)

    def weights(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        return {n: float(w) for n, w in zip(self.names, self.model.coef_)}




class PositiveStackingEnsemble:
    """Non-negative validation stacker for difficult skewed regressions.

    Ridge stacking can assign negative weights when validation predictions are
    correlated.  For e_ij_max this often amplifies noise from weak NN members.
    This stacker keeps only non-negative model contributions and is therefore
    safer for positive physical properties.
    """

    def __init__(self):
        self.model: Optional[LinearRegression] = None
        self.names: List[str] = []
        self.intercept_: float = 0.0

    def fit(self, preds: Dict[str, np.ndarray], y: np.ndarray) -> "PositiveStackingEnsemble":
        self.names = sorted(preds.keys())
        X = np.column_stack([np.asarray(preds[n], dtype=float) for n in self.names])
        self.model = LinearRegression(positive=True)
        self.model.fit(X, np.asarray(y, dtype=float))
        self.intercept_ = float(self.model.intercept_)
        return self

    def predict(self, preds: Dict[str, np.ndarray]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("PositiveStackingEnsemble must be fitted before prediction.")
        X = np.column_stack([np.asarray(preds[n], dtype=float) for n in self.names])
        return self.model.predict(X)

    def weights(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        out = {n: float(w) for n, w in zip(self.names, self.model.coef_)}
        out["intercept"] = self.intercept_
        return out

class TailGateMetaCalibrator:
    """Leakage-safe tail-gated meta-calibrator for skewed functional targets.

    A repeated failure mode is that the base ensemble can fit the
    transformed target reasonably, but original-scale high-tail samples remain
    underpredicted.  This calibrator does not use validation/test targets as
    features.  It learns tail classifiers only on the training split and then
    fits a small positive meta-model on the validation split using:

        base prediction, base prediction squared, and high-tail probabilities.

    The calibrator is only accepted if it improves validation MAE by a tolerance.
    It is intentionally simple to avoid fitting another large model on the small
    validation set.
    """

    def __init__(
        self,
        target: str,
        quantiles: Sequence[float] = (0.75, 0.85, 0.90, 0.95),
        min_pos: int = 20,
        random_state: int = RANDOM_STATE,
    ):
        self.target = target
        self.quantiles = list(quantiles)
        self.min_pos = int(min_pos)
        self.random_state = int(random_state)
        self.thresholds_: Dict[str, float] = {}
        self.thresholds_trans_: Dict[str, float] = {}
        self.classifiers_: Dict[str, Any] = {}
        self.meta_: Optional[Any] = None
        self.feature_names_: List[str] = []
        self.fitted_: bool = False
        self.validation_mae_before_: float = np.nan
        self.validation_mae_after_: float = np.nan

    def _fit_classifier(self, X: np.ndarray, y_binary: np.ndarray, seed: int) -> Optional[Any]:
        pos = int(y_binary.sum())
        neg = int(len(y_binary) - pos)
        if pos < self.min_pos or neg < self.min_pos:
            return None
        if LIGHTGBM_AVAILABLE:
            ratio = float(neg / max(pos, 1))
            clf = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=900,
                learning_rate=0.018,
                num_leaves=20,
                max_depth=5,
                min_child_samples=max(5, min(20, pos // 3)),
                subsample=0.90,
                colsample_bytree=0.75,
                reg_alpha=0.45,
                reg_lambda=10.0,
                scale_pos_weight=float(np.clip(np.sqrt(ratio), 1.0, 60.0)),
                random_state=seed,
                n_jobs=N_THREADS,
                force_col_wise=True,
                verbose=-1,
            )
        else:
            clf = ExtraTreesClassifier(
                n_estimators=500,
                max_features=0.55,
                min_samples_leaf=max(1, min(5, pos // 20)),
                random_state=seed,
                n_jobs=N_THREADS,
                class_weight="balanced",
            )
        try:
            clf.fit(X, y_binary)
            return clf
        except Exception:
            return None

    def _tail_prob_features(self, X: np.ndarray) -> Tuple[List[str], np.ndarray]:
        cols = []
        mats = []
        for name, clf in self.classifiers_.items():
            try:
                if hasattr(clf, "predict_proba"):
                    p = clf.predict_proba(X)[:, 1]
                else:
                    p = clf.predict(X).astype(float)
                p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
                cols.append(f"p_{name}")
                mats.append(p)
            except Exception:
                continue
        if not mats:
            return [], np.empty((X.shape[0], 0), dtype=float)
        return cols, np.column_stack(mats)

    def _make_meta_features(self, X: np.ndarray, base_pred_t: np.ndarray) -> np.ndarray:
        base = np.asarray(base_pred_t, dtype=float).reshape(-1)
        names, P = self._tail_prob_features(X)
        feats = [base, base ** 2, np.tanh(base)]
        feat_names = ["base", "base_sq", "tanh_base"]
        if P.shape[1]:
            for j, nm in enumerate(names):
                p = P[:, j]
                feats.append(p)
                feats.append(base * p)
                # Add a soft lift toward the target transformed quantile.  This
                # is useful when the regressor identifies the tail class but
                # still predicts a conservative magnitude.
                qkey = nm.replace("p_q", "q")
                qt = self.thresholds_trans_.get(qkey, float(np.nanmedian(base)))
                feats.append(np.maximum(base, qt) * p)
                feat_names.extend([nm, f"base_x_{nm}", f"lift_x_{nm}"])
        F = np.column_stack(feats)
        F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
        self.feature_names_ = feat_names
        return F

    def fit(
        self,
        X_train: np.ndarray,
        y_train_original: np.ndarray,
        y_train_trans: np.ndarray,
        X_val: np.ndarray,
        base_val_t: np.ndarray,
        y_val_t: np.ndarray,
    ) -> "TailGateMetaCalibrator":
        yorig = np.asarray(y_train_original, dtype=float).reshape(-1)
        ytrt = np.asarray(y_train_trans, dtype=float).reshape(-1)
        self.classifiers_ = {}
        self.thresholds_ = {}
        self.thresholds_trans_ = {}
        for i, q in enumerate(self.quantiles):
            thr = float(np.quantile(yorig, q))
            thr_t = float(np.quantile(ytrt, q))
            key = f"q{int(round(q * 100))}"
            self.thresholds_[key] = thr
            self.thresholds_trans_[key] = thr_t
            yb = (yorig >= thr).astype(int)
            clf = self._fit_classifier(X_train, yb, self.random_state + 17 * (i + 1))
            if clf is not None:
                self.classifiers_[key] = clf
        if not self.classifiers_ or len(y_val_t) < 35:
            return self
        Fv = self._make_meta_features(X_val, base_val_t)
        yv = np.asarray(y_val_t, dtype=float).reshape(-1)
        self.validation_mae_before_ = float(mean_absolute_error(yv, base_val_t))
        try:
            # Positive LinearRegression preserves physical monotonicity of the
            # base model and tail probabilities.  Ridge fallback is used only if
            # the positive solver fails.
            meta = LinearRegression(positive=True)
            meta.fit(Fv, yv)
            pred = meta.predict(Fv)
        except Exception:
            meta = RidgeCV(alphas=np.logspace(-3, 3, 13))
            meta.fit(Fv, yv)
            pred = meta.predict(Fv)
        self.validation_mae_after_ = float(mean_absolute_error(yv, pred))
        self.meta_ = meta
        self.fitted_ = True
        return self

    def predict(self, X: np.ndarray, base_pred_t: np.ndarray) -> np.ndarray:
        base = np.asarray(base_pred_t, dtype=float).reshape(-1)
        if not self.fitted_ or self.meta_ is None:
            return base
        F = self._make_meta_features(X, base)
        try:
            pred = np.asarray(self.meta_.predict(F), dtype=float).reshape(-1)
            # Avoid extreme extrapolation in transformed space.
            lo = np.minimum(base, np.nanpercentile(base, 1)) - 0.75
            hi = np.maximum(base, np.nanpercentile(base, 99)) + 0.95
            pred = np.clip(pred, lo, hi)
            return pred
        except Exception:
            return base

    def info(self) -> Dict[str, Any]:
        return {
            "used": bool(self.fitted_),
            "target": self.target,
            "quantiles": self.quantiles,
            "thresholds": self.thresholds_,
            "classifiers": list(self.classifiers_.keys()),
            "validation_mae_before": self.validation_mae_before_,
            "validation_mae_after": self.validation_mae_after_,
            "feature_names": self.feature_names_,
        }


def enhanced_target_cleaning(df: pd.DataFrame, target: str, args: argparse.Namespace) -> pd.DataFrame:
    """Optional target-specific cleaning used before train/val/test split.

    The function keeps the original physical target column but removes or clips
    the pathological numerical range that destabilizes log-space regressions.
    For dielectric targets the previous cap/outlier settings are retained. For
    e_ij_max, near-zero DFT noise can optionally be removed or set to zero.
    """
    df = df.copy()
    df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df[df[target].notna()].copy()

    if target == "e_ij_max":
        if getattr(args, "piezo_remove_near_zero", False):
            before = len(df)
            df = df[df[target] > args.piezo_zero_floor].copy()
            print(f"  piezo target cleaning: removed {before - len(df)} near-zero samples <= {args.piezo_zero_floor}", flush=True)
        else:
            df.loc[df[target] < args.piezo_zero_floor, target] = 0.0
        if getattr(args, "piezo_cap_quantile", None) is not None and len(df) > 100:
            cap = float(df[target].quantile(args.piezo_cap_quantile))
            n = int((df[target] > cap).sum())
            if getattr(args, "piezo_cap_mode", "clip") == "clip":
                df[target] = df[target].clip(upper=cap)
                print(f"  piezo target cleaning: clipped {n} samples above q={args.piezo_cap_quantile} ({cap:.4g})", flush=True)
            elif getattr(args, "piezo_cap_mode", "clip") == "remove":
                before = len(df)
                df = df[df[target] <= cap].copy()
                print(f"  piezo target cleaning: removed {before - len(df)} samples above q={args.piezo_cap_quantile} ({cap:.4g})", flush=True)

    if target == "polarization_uC_cm2":
        df = df[df[target] >= 0].copy()
        if getattr(args, "ferro_polarization_cap_quantile", None) is not None and len(df) > 80:
            cap = float(df[target].quantile(args.ferro_polarization_cap_quantile))
            n = int((df[target] > cap).sum())
            if getattr(args, "ferro_cap_mode", "clip") == "clip":
                df[target] = df[target].clip(upper=cap)
                print(f"  ferro polarization cleaning: clipped {n} samples above q={args.ferro_polarization_cap_quantile} ({cap:.4g})", flush=True)
            elif getattr(args, "ferro_cap_mode", "clip") == "remove":
                before = len(df)
                df = df[df[target] <= cap].copy()
                print(f"  ferro polarization cleaning: removed {before - len(df)} samples above q={args.ferro_polarization_cap_quantile} ({cap:.4g})", flush=True)

    return df.reset_index(drop=True)

# PYTORCH REGRESSION


def make_tail_weights(y_trans: np.ndarray, tail_alpha: float = 2.5, confidence: Optional[np.ndarray] = None) -> np.ndarray:
    y = np.asarray(y_trans, dtype=float).reshape(-1)
    ranks = pd.Series(y).rank(pct=True).values
    w = 1.0 + tail_alpha * (ranks ** 2.0)
    if len(y) > 20:
        q90 = np.quantile(y, 0.90)
        q95 = np.quantile(y, 0.95)
        w[y >= q90] *= 1.5
        w[y >= q95] *= 1.5
    if confidence is not None:
        conf = np.asarray(confidence, dtype=float)
        if conf.ndim > 1:
            conf = conf[:, 0]
        conf = np.nan_to_num(conf, nan=0.5)
        if len(conf) == len(w):
            w *= 0.75 + 1.25 * np.clip(conf, 0.0, 1.0)
    return (w / np.mean(w)).astype(np.float32)


# Regression diagnostic plotting is centralized in scripts/training_plots.py.

def eval_reg(y_true: np.ndarray, pred: np.ndarray, y_t: np.ndarray, pred_t: np.ndarray) -> Dict[str, float]:
    out = {
        "r2_original": float(r2_score(y_true, pred)),
        "r2_transformed": float(r2_score(y_t, pred_t)),
        "mae": float(mean_absolute_error(y_true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
    }
    for q in [0.80, 0.90, 0.95]:
        thr = np.quantile(y_true, q)
        m = y_true >= thr
        if m.sum():
            out[f"tail_q{int(q*100)}_n"] = int(m.sum())
            out[f"tail_q{int(q*100)}_mae"] = float(mean_absolute_error(y_true[m], pred[m]))
            out[f"tail_q{int(q*100)}_rmse"] = float(np.sqrt(mean_squared_error(y_true[m], pred[m])))
            out[f"tail_q{int(q*100)}_bias"] = float(np.mean(pred[m] - y_true[m]))
    # Range-wise metrics for piezoelectric screening.  These bins match the
    # common reporting practice for MP piezoelectric data and expose whether
    # the model works only for the dense low-response region or also for
    # high-response candidates.
    if len(y_true) and np.nanmax(y_true) <= 25:  # harmless for eij; skipped for huge dielectric scales
        ranges = [
            ("range_0_1", y_true < 1.0),
            ("range_1_3", (y_true >= 1.0) & (y_true <= 3.0)),
            ("range_3_5", (y_true > 3.0) & (y_true <= 5.0)),
            ("range_gt5", y_true > 5.0),
        ]
        for name, m in ranges:
            if int(np.sum(m)) > 0:
                out[f"{name}_n"] = int(np.sum(m))
                out[f"{name}_mae"] = float(mean_absolute_error(y_true[m], pred[m]))
                out[f"{name}_bias"] = float(np.mean(pred[m] - y_true[m]))
    return out


def clean_target_dataframe(
    df: pd.DataFrame,
    target: str,
    cap: Optional[float] = None,
    cap_mode: str = "none",
    outlier_quantile: Optional[float] = None,
    fill_missing_polarization: bool = False,
) -> pd.DataFrame:
    df = df.copy()
    df[target] = pd.to_numeric(df[target], errors="coerce")

    # Enhanced target cleaning for skewed small-property regressions.
    # This preserves leakage safety and is applied before transform/splitting.
    class _ArgsProxy:
        pass

    if target in ["e_ij_max", "polarization_uC_cm2"]:
        # train_regression_suite may attach the active args object globally here.
        active_args = globals().get("_ACTIVE_REGRESSION_ARGS", None)
        if active_args is not None:
            df = enhanced_target_cleaning(df, target, active_args)

    if target == "polarization_uC_cm2" and fill_missing_polarization:
        df[target] = df[target].fillna(0.0)

    df = df[df[target].notna()].copy()

    if target in ["eps_total_avg", "eps_electronic_avg"]:
        df = df[df[target] > 0].copy()
    elif target in ["eps_ionic_avg", "e_ij_max", "polarization_uC_cm2", "polar_bandgap_eV"]:
        df = df[df[target] >= 0].copy()

    # Avoid double tail suppression for piezo/ferro targets already handled by
    # enhanced_target_cleaning.  Dielectric keeps its explicit high-cap filter.
    if outlier_quantile is not None and len(df) > 100 and target not in ["e_ij_max", "polarization_uC_cm2"]:
        q = df[target].quantile(outlier_quantile)
        before = len(df)
        df = df[df[target] <= q].copy()
        print(f"  outlier filter for {target}: removed {before - len(df)} / {before} rows; kept {len(df)}", flush=True)

    if cap is not None and cap_mode != "none":
        before = len(df)
        if cap_mode == "remove":
            df = df[df[target] <= cap].copy()
            print(f"  cap filter for {target}: removed {before - len(df)} rows with {target} > {cap}", flush=True)
        elif cap_mode == "clip":
            df[target] = df[target].clip(upper=cap)
            print(f"  cap clipping for {target}: clipped values above {cap}", flush=True)

    yt = transform_target(df[target].values, target)
    m = np.isfinite(yt)
    return df.loc[m].reset_index(drop=True)







USER_SELECTED_FEATURE_LISTS: Dict[str, List[str]] = {}


def _read_feature_names_from_csv(path: Path, core_only: bool = False, max_n: int = 80) -> List[str]:
    """Read user target-correlation selected-feature CSVs robustly.

    Supported schemas include columns named feature, features, feature_name,
    selected_feature, column, descriptor, or any first string-like column.
    Self-target/leakage names are filtered later by remove_leakage_feature_names.
    """
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    if df.empty:
        return []
    if core_only and "selected_core" in df.columns:
        try:
            df = df[df["selected_core"].astype(bool)].copy()
        except Exception:
            pass
    candidates = ["feature", "features", "feature_name", "selected_feature", "column", "descriptor", "name"]
    col = next((c for c in candidates if c in df.columns), None)
    if col is None:
        # Pick the first object/string column, otherwise the first column.
        str_cols = [c for c in df.columns if df[c].dtype == object]
        col = str_cols[0] if str_cols else df.columns[0]
    vals = []
    for x in df[col].tolist():
        if pd.isna(x):
            continue
        s = str(x).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            continue
        vals.append(s)
    # Stable de-duplication.
    out = []
    seen = set()
    for v in vals:
        if v not in seen:
            out.append(v)
            seen.add(v)
        if len(out) >= int(max_n):
            break
    return out


def _selected_feature_candidate_paths(args: argparse.Namespace, base_dir: Path, target_key: str) -> List[Path]:
    explicit_map = {
        "eps_electronic_avg": getattr(args, "epsilon_e_selected_features_csv", ""),
        "eps_ionic_avg": getattr(args, "epsilon_i_selected_features_csv", ""),
        "e_ij_max": getattr(args, "eij_selected_features_csv", ""),
        "polarization_uC_cm2": getattr(args, "polarization_selected_features_csv", ""),
        "polar_bandgap_eV": getattr(args, "polar_bandgap_selected_features_csv", ""),
    }
    fname_map = {
        "eps_electronic_avg": ["epsilon_e_selected_top_features.csv", "eps_electronic_selected_top_features.csv", "eps_electronic_avg_selected_top_features.csv"],
        "eps_ionic_avg": ["epsilon_i_selected_top_features.csv", "eps_ionic_selected_top_features.csv", "eps_ionic_avg_selected_top_features.csv"],
        "e_ij_max": ["eij_max_selected_top_features.csv", "e_ij_max_selected_top_features.csv", "piezoelectric_eij_selected_top_features.csv"],
        "polarization_uC_cm2": ["polarization_selected_top_features.csv", "ferro_polarization_selected_top_features.csv", "polarization_uC_cm2_selected_top_features.csv"],
        "polar_bandgap_eV": ["polar_bandgap_selected_top_features.csv", "polar_bandgap_eV_selected_top_features.csv"],
    }
    dirs = []
    if getattr(args, "selected_feature_csv_dir", ""):
        dirs.append(Path(args.selected_feature_csv_dir))
    dirs.extend([
        base_dir / "ml_results" / "metrics",
        base_dir / "ml_results" / "features",
        base_dir,
        Path.cwd(),
        Path("/mnt/data"),
    ])
    paths: List[Path] = []
    ex = explicit_map.get(target_key, "")
    if ex:
        paths.append(Path(ex))
    for d in dirs:
        for fn in fname_map.get(target_key, []):
            paths.append(d / fn)
    out = []
    seen = set()
    for q in paths:
        qs = str(q)
        if qs not in seen:
            out.append(q)
            seen.add(qs)
    return out


def _parse_selected_feature_caps(args: argparse.Namespace) -> Dict[str, int]:
    caps = {
        "eps_electronic_avg": int(getattr(args, "selected_feature_cap_eps_electronic", 40)),
        "eps_ionic_avg": int(getattr(args, "selected_feature_cap_eps_ionic", 60)),
        "e_ij_max": int(getattr(args, "selected_feature_cap_eij", 70)),
        "polarization_uC_cm2": int(getattr(args, "selected_feature_cap_polarization", 35)),
        "polar_bandgap_eV": int(getattr(args, "selected_feature_cap_polar_bandgap", 80)),
    }
    txt = str(getattr(args, "selected_feature_caps", "") or "").strip()
    if txt:
        for part in txt.split(","):
            if ":" not in part:
                continue
            k, v = part.split(":", 1)
            k = k.strip()
            try:
                caps[k] = int(float(v.strip()))
            except Exception:
                pass
    return caps


def load_user_selected_feature_lists(args: argparse.Namespace, base_dir: Path) -> Dict[str, List[str]]:
    """Load optional target-correlation selected-feature CSVs.

    Loaded features are used by FeatureFamilySelectorCompressor as
    soft-priority features, not mandatory hard inputs.
    """
    global USER_SELECTED_FEATURE_LISTS
    USER_SELECTED_FEATURE_LISTS = {}
    if not bool(getattr(args, "use_selected_feature_csvs", True)):
        print("  user selected-feature CSVs disabled", flush=True)
        return USER_SELECTED_FEATURE_LISTS
    caps = _parse_selected_feature_caps(args)
    rows = []
    for target_key in ["eps_electronic_avg", "eps_ionic_avg", "e_ij_max", "polarization_uC_cm2", "polar_bandgap_eV"]:
        features: List[str] = []
        used_path = None
        for cand in _selected_feature_candidate_paths(args, base_dir, target_key):
            fs = _read_feature_names_from_csv(
                cand,
                core_only=bool(getattr(args, "selected_feature_core_only", False)),
                max_n=min(int(getattr(args, "max_external_selected_features", 80)), int(caps.get(target_key, 80))),
            )
            if fs:
                features = fs
                used_path = cand
                break
        USER_SELECTED_FEATURE_LISTS[target_key] = features
        rows.append((target_key, len(features), str(used_path) if used_path else "not_found"))
    print("  Loaded user target-correlation selected-feature CSVs:", flush=True)
    for target_key, n, path in rows:
        print(f"    {target_key}: {n} safe priority features ({path})", flush=True)
    return USER_SELECTED_FEATURE_LISTS


def _approx_match_selected_features(selected: Sequence[str], available: Sequence[str], max_matches_per_feature: int = 2) -> List[str]:
    """Map selected CSV feature names onto actual dataframe columns.

    Exact matches are preferred.  If not present, we try safe substring matches,
    useful because matminer/cache column names sometimes differ by prefixes.
    """
    avail = list(available)
    avail_set = set(avail)
    out: List[str] = []
    seen = set()
    for raw in selected:
        s = str(raw).strip()
        if not s:
            continue
        matches: List[str] = []
        if s in avail_set:
            matches = [s]
        else:
            s_low = s.lower()
            matches = [c for c in avail if c.lower() == s_low]
            if not matches:
                if len(s_low) >= 4:
                    matches = [c for c in avail if s_low in c.lower() or c.lower() in s_low]
        for m in matches[:max_matches_per_feature]:
            if m not in seen:
                out.append(m)
                seen.add(m)
    return out


class FeatureFamilySelectorCompressor(TargetAwareCompressor):
    """Compatibility feature-family selector used by the streamlined pipeline.

    Some earlier monolithic versions used a larger class named
    FeatureFamilySelectorCompressor. This implementation keeps the public
    interface compact: target-aware nonlinear/F/MI ranking, protected
    high-response priors via regression_feature_priority_multiplier, and no
    global PCA by default.
    """

    def __init__(
        self,
        target: str,
        prefix: str,
        args: argparse.Namespace,
        name: str,
        max_selected: int,
        random_state: int = RANDOM_STATE,
        report_dir: Optional[Path] = None,
    ):
        super().__init__(
            task="regression",
            max_selected=int(max_selected),
            name=name,
            method="none",
            reduced_dim=int(getattr(args, "reg_reduced_dim", 96)),
            scale=False,
            missing_threshold=0.65,
            corr_threshold=0.98,
            random_state=random_state,
            report_dir=report_dir,
            use_tree_score=True,
        )
        self.target = target
        self.prefix = prefix
        self.args = args

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "FeatureFamilySelectorCompressor":
        super().fit(X, y)
        # Soft-prioritize user selected target-correlation features by ensuring
        # exact/approximate matches are appended to the selected set before the
        # max_selected budget is finalized.  This avoids the missing-function
        try:
            selected = USER_SELECTED_FEATURE_LISTS.get(self.target, []) if bool(getattr(self.args, "use_selected_feature_csvs", True)) else []
            if selected:
                matches = _approx_match_selected_features(
                    selected,
                    self.cols_var_,
                    max_matches_per_feature=int(getattr(self.args, "max_approx_matches_per_selected_feature", 2)),
                )
                if matches:
                    idx_map = {c: i for i, c in enumerate(self.cols_var_)}
                    current = list(self.selected_features_)
                    # Put matched priority features first, followed by the normal ranking.
                    merged = []
                    seen = set()
                    for c in matches + current:
                        if c in idx_map and c not in seen:
                            merged.append(c)
                            seen.add(c)
                        if len(merged) >= int(self.max_selected):
                            break
                    self.selected_features_ = merged
                    self.selected_idx_ = np.asarray([idx_map[c] for c in merged], dtype=int)
                    print(f"[{self.name}] user-selected priority features included: {len(set(matches) & set(merged))}", flush=True)
        except Exception as e:
            print(f"[{self.name}] warning: user-selected feature merge skipped: {e}", flush=True)
        return self


def _safe_series_num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default).astype(float)


def _sum_probability_columns(df: pd.DataFrame, prefix: str, labels: Sequence[str]) -> pd.Series:
    cols = [f"{prefix}{g}" for g in labels if f"{prefix}{g}" in df.columns]
    if not cols:
        return pd.Series(0.0, index=df.index, dtype=float)
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).clip(0.0, 1.0)


def add_piezo_high_response_structural_family_features(df: pd.DataFrame, formula_col: str = "formula") -> pd.DataFrame:
    """Add compact high-response structural-family features for e_ij_max.

    The parity plots show two errors: high true eij values are compressed, and
    some low/mid samples are overpredicted.  More generic descriptors are not
    solving this.  This block encodes exactly the families repeatedly enriched
    in high piezoelectric response: polar non-centrosymmetric point groups,
    mm2/3m/4mm/6mm, orthorhombic/trigonal/tetragonal systems, Bi-Ti-O,
    oxide+d0, lone-pair oxide, perovskite-like and Aurivillius-like chemistry.
    It remains leakage-safe: no e_ij_max target value is used.
    """
    if formula_col not in df.columns:
        return df
    out = df.copy()

    # Symmetry probability blocks from predicted stage-I probabilities only.
    polar_pg = ["1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"]
    high_pg = ["mm2", "3m", "4mm", "6mm", "m", "1", "2", "3", "4", "6"]
    best_article_pg = ["mm2", "3m"]
    piezo_allowed_pg = ["1", "2", "m", "222", "mm2", "4", "-4", "422", "4mm", "-42m", "3", "32", "3m", "6", "-6", "622", "6mm", "-6m2", "23", "-43m"]
    centrosym_pg = ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"]
    out["piezo_struct_prob_polar_pg"] = _sum_probability_columns(out, "pg_prob_", polar_pg)
    out["piezo_struct_prob_high_response_pg"] = _sum_probability_columns(out, "pg_prob_", high_pg)
    out["piezo_struct_prob_mm2_3m"] = _sum_probability_columns(out, "pg_prob_", best_article_pg)
    out["piezo_struct_prob_piezo_allowed_pg"] = _sum_probability_columns(out, "pg_prob_", piezo_allowed_pg)
    out["piezo_struct_prob_centrosym_pg"] = _sum_probability_columns(out, "pg_prob_", centrosym_pg)

    out["piezo_struct_prob_orthorhombic"] = _safe_series_num(out, "crystal_sys_prob_orthorhombic")
    out["piezo_struct_prob_trigonal"] = _safe_series_num(out, "crystal_sys_prob_trigonal")
    out["piezo_struct_prob_tetragonal"] = _safe_series_num(out, "crystal_sys_prob_tetragonal")
    out["piezo_struct_prob_high_response_cs"] = (
        out["piezo_struct_prob_orthorhombic"] + out["piezo_struct_prob_trigonal"] + out["piezo_struct_prob_tetragonal"]
    ).clip(0.0, 1.0)

    # Formula-family chemistry.  Fractions are computed directly so these
    # features remain present even if cached matminer features differ.
    records = []
    A_site = {"Ba", "Sr", "Ca", "Pb", "Bi", "Na", "K", "La"}
    B_site = {"Ti", "Zr", "Hf", "Nb", "Ta", "W", "Mo", "V", "Fe", "Mn"}
    for f in out[formula_col].astype(str).values:
        x = _parse_formula_counts_for_features(f)
        frac = lambda s: float(sum(v for k, v in x.items() if k in s))
        bi = float(x.get("Bi", 0.0)); ti = float(x.get("Ti", 0.0)); o = float(x.get("O", 0.0))
        pb = float(x.get("Pb", 0.0)); ba = float(x.get("Ba", 0.0)); sr = float(x.get("Sr", 0.0)); ca = float(x.get("Ca", 0.0))
        na = float(x.get("Na", 0.0)); kk = float(x.get("K", 0.0))
        d0 = frac({"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W"})
        lone = frac({"Bi", "Pb", "Sn", "Sb", "Te", "Tl", "Se"})
        a_site = frac(A_site); b_site = frac(B_site)
        alkaline_large = ba + sr + ca
        alkali_mix = na + kk
        # Perovskite-like is intentionally soft/probabilistic.  Aurivillius-like
        # favors Bi-rich Ti oxides with layered A-site chemistry.
        perov = o * a_site * b_site * (1.0 + d0)
        auriv = o * ti * bi * (1.0 + alkaline_large + pb) * (1.0 + lone)
        records.append({
            "piezo_struct_frac_Bi": bi,
            "piezo_struct_frac_Ti": ti,
            "piezo_struct_frac_O": o,
            "piezo_struct_frac_Pb": pb,
            "piezo_struct_frac_large_A_site": alkaline_large,
            "piezo_struct_frac_NaK": alkali_mix,
            "piezo_struct_frac_d0": d0,
            "piezo_struct_frac_lone_pair": lone,
            "piezo_struct_BiTiO_score": bi * ti * o,
            "piezo_struct_BiTiO_lone_d0_score": bi * ti * o * (1.0 + lone + d0),
            "piezo_struct_perovskite_soft_score": perov,
            "piezo_struct_aurivillius_soft_score": auriv,
            "piezo_struct_A_B_O_balance": min(a_site, b_site, o) if x else 0.0,
        })
    chem = pd.DataFrame(records, index=out.index)
    out = pd.concat([out, chem], axis=1)

    # Couplings with dielectric and ferroelectric priors.  Use all ionic priors
    # because direct and residual estimates carry different information.
    ionic_cols = [c for c in [
        "predicted_eps_ionic_avg", "predicted_eps_ionic_avg_direct", "predicted_eps_ionic_avg_from_total_residual"
    ] if c in out.columns]
    for col in ionic_cols:
        ei = _safe_series_num(out, col).clip(lower=0.0)
        logei = np.log10(ei + DIELECTRIC_LOG_OFFSET)
        base = col.replace("predicted_", "")
        out[f"piezo_struct_log_{base}"] = logei
        out[f"piezo_struct_log_{base}_x_high_pg"] = logei * out["piezo_struct_prob_high_response_pg"]
        out[f"piezo_struct_log_{base}_x_mm2_3m"] = logei * out["piezo_struct_prob_mm2_3m"]
        out[f"piezo_struct_log_{base}_x_BiTiO"] = logei * out["piezo_struct_BiTiO_score"]
        out[f"piezo_struct_log_{base}_x_aurivillius"] = logei * out["piezo_struct_aurivillius_soft_score"]
        out[f"piezo_struct_log_{base}_x_perovskite"] = logei * out["piezo_struct_perovskite_soft_score"]

    if "predicted_ferro_polarization_uC_cm2" in out.columns:
        pol = np.log10(_safe_series_num(out, "predicted_ferro_polarization_uC_cm2").clip(lower=0.0) + 1.0)
    elif "predicted_polarization_uC_cm2" in out.columns:
        pol = np.log10(_safe_series_num(out, "predicted_polarization_uC_cm2").clip(lower=0.0) + 1.0)
    else:
        pol = pd.Series(0.0, index=out.index)
    out["piezo_struct_logP_x_high_pg"] = pol * out["piezo_struct_prob_high_response_pg"]
    out["piezo_struct_logP_x_mm2_3m"] = pol * out["piezo_struct_prob_mm2_3m"]
    out["piezo_struct_logP_x_BiTiO"] = pol * out["piezo_struct_BiTiO_score"]

    if "predicted_ferro_polar_bandgap_eV" in out.columns:
        egp = _safe_series_num(out, "predicted_ferro_polar_bandgap_eV").clip(lower=0.0)
        out["piezo_struct_Egp_x_BiTiO"] = egp * out["piezo_struct_BiTiO_score"]
        out["piezo_struct_Egp_x_high_pg"] = egp * out["piezo_struct_prob_high_response_pg"]

    # Penalty/contrast features help reduce false positives in low-response
    # materials that have some high-response chemistry but centrosymmetric/cubic
    # probability or low polar probability.
    out["piezo_struct_high_minus_centrosym"] = out["piezo_struct_prob_high_response_pg"] - out["piezo_struct_prob_centrosym_pg"]
    out["piezo_struct_chem_x_high_minus_centrosym"] = out["piezo_struct_BiTiO_lone_d0_score"] * out["piezo_struct_high_minus_centrosym"]
    out["piezo_struct_screening_score"] = (
        1.6 * out["piezo_struct_prob_mm2_3m"]
        + 1.1 * out["piezo_struct_prob_high_response_cs"]
        + 2.2 * out["piezo_struct_BiTiO_score"]
        + 1.4 * out["piezo_struct_aurivillius_soft_score"]
        + 1.1 * out["piezo_struct_perovskite_soft_score"]
        - 0.9 * out["piezo_struct_prob_centrosym_pg"]
    )
    return out.replace([np.inf, -np.inf], np.nan)

def make_regression_models(regime: str, seed: int, model_list: str) -> Dict[str, Any]:
    models: Dict[str, Any] = {}
    items = [x.strip() for x in model_list.split(",") if x.strip()]
    for name in items:
        if name == "xgb":
            if not XGBOOST_AVAILABLE:
                continue
            models[name] = xgb.XGBRegressor(
                objective="reg:squarederror", n_estimators=1800, learning_rate=0.018,
                max_depth=5 if regime != "small" else 4, min_child_weight=2.0,
                subsample=0.86, colsample_bytree=0.82, reg_alpha=0.15, reg_lambda=8.0,
                tree_method="hist", random_state=seed + 301, n_jobs=N_THREADS,
            )
        elif name == "xgb_tail":
            if not XGBOOST_AVAILABLE:
                continue
            models[name] = xgb.XGBRegressor(
                objective="reg:pseudohubererror", n_estimators=2200, learning_rate=0.014,
                max_depth=5 if regime != "small" else 4, min_child_weight=1.0,
                subsample=0.90, colsample_bytree=0.78, reg_alpha=0.25, reg_lambda=10.0,
                tree_method="hist", random_state=seed + 302, n_jobs=N_THREADS,
            )
        elif name == "catboost":
            if not CATBOOST_AVAILABLE:
                continue
            models[name] = CatBoostRegressor(
                loss_function="MAE", iterations=1600, learning_rate=0.025, depth=6 if regime != "small" else 5,
                l2_leaf_reg=10.0, random_seed=seed + 303, verbose=False, allow_writing_files=False,
                thread_count=N_THREADS,
            )
        elif name == "lgbm_huber":
            if not LIGHTGBM_AVAILABLE:
                continue
            models[name] = lgb.LGBMRegressor(
                objective="huber", alpha=0.85, n_estimators=2200, learning_rate=0.016,
                num_leaves=36 if regime != "small" else 28, max_depth=8 if regime != "small" else 6,
                min_child_samples=5, subsample=0.88, colsample_bytree=0.80,
                reg_alpha=0.55, reg_lambda=16.0, bagging_freq=5, bagging_seed=seed,
                random_state=seed + 304, n_jobs=N_THREADS, force_col_wise=True, verbose=-1,
            )
        elif name == "lgbm_q90":
            if not LIGHTGBM_AVAILABLE:
                continue
            models[name] = lgb.LGBMRegressor(
                objective="quantile", alpha=0.90, n_estimators=2400, learning_rate=0.014,
                num_leaves=32 if regime != "small" else 24, max_depth=8 if regime != "small" else 6,
                min_child_samples=4, subsample=0.90, colsample_bytree=0.78,
                reg_alpha=0.75, reg_lambda=18.0, bagging_freq=5, bagging_seed=seed,
                random_state=seed + 305, n_jobs=N_THREADS, force_col_wise=True, verbose=-1,
            )
        elif name == "lgbm_q95":
            if not LIGHTGBM_AVAILABLE:
                continue
            models[name] = lgb.LGBMRegressor(
                objective="quantile", alpha=0.95, n_estimators=2400, learning_rate=0.014,
                num_leaves=28 if regime != "small" else 20, max_depth=7 if regime != "small" else 5,
                min_child_samples=4, subsample=0.90, colsample_bytree=0.76,
                reg_alpha=0.85, reg_lambda=20.0, bagging_freq=5, bagging_seed=seed,
                random_state=seed + 306, n_jobs=N_THREADS, force_col_wise=True, verbose=-1,
            )
        elif name == "lgbm_q80":
            if not LIGHTGBM_AVAILABLE:
                continue
            models[name] = lgb.LGBMRegressor(
                objective="quantile", alpha=0.80,
                n_estimators=2200, learning_rate=0.018,
                num_leaves=40 if regime == "medium" else 28,
                max_depth=8 if regime == "medium" else 6,
                min_child_samples=4 if regime == "medium" else 6,
                subsample=0.88, colsample_bytree=0.82,
                reg_alpha=0.55, reg_lambda=14.0,
                bagging_freq=5, bagging_seed=seed,
                random_state=seed + 71, n_jobs=N_THREADS,
                force_col_wise=True, verbose=-1,
            )
        elif name == "extra_trees_deep":
            models[name] = ExtraTreesRegressor(
                n_estimators=300, max_features=0.55,
                min_samples_leaf=1, min_samples_split=2,
                max_depth=None, bootstrap=True,
                random_state=seed + 72, n_jobs=N_THREADS,
            )
        elif name == "lgbm_l2":
            if not LIGHTGBM_AVAILABLE:
                continue
            models[name] = lgb.LGBMRegressor(
                objective="regression",
                n_estimators=2400 if regime == "dielectric" else 2100,
                learning_rate=0.018,
                num_leaves=56 if regime == "dielectric" else (40 if regime == "medium" else 32),
                max_depth=10 if regime == "dielectric" else (8 if regime == "medium" else 7),
                min_child_samples=6 if regime == "dielectric" else (5 if regime == "medium" else 4),
                subsample=0.88,
                colsample_bytree=0.84,
                reg_alpha=0.15,
                reg_lambda=10.0,
                bagging_freq=5,
                bagging_seed=seed,
                random_state=seed + 91,
                n_jobs=N_THREADS,
                force_col_wise=True,
                verbose=-1,
            )
        elif name.startswith("lgbm"):
            if not LIGHTGBM_AVAILABLE:
                continue
            if regime == "dielectric":
                models[name] = lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=1800,
                    learning_rate=0.025,
                    num_leaves=48,
                    max_depth=9,
                    min_child_samples=8,
                    subsample=0.90,
                    colsample_bytree=0.88,
                    reg_alpha=0.20,
                    reg_lambda=8.0,
                    random_state=seed + len(models),
                    n_jobs=N_THREADS,
                    force_col_wise=True,
                    verbose=-1,
                )
            else:
                models[name] = lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=2000,
                    learning_rate=0.020,
                    num_leaves=36 if regime == "medium" else 32,
                    max_depth=8 if regime == "medium" else 7,
                    min_child_samples=6 if regime == "medium" else 4,
                    subsample=0.85,
                    colsample_bytree=0.82,
                    reg_alpha=0.40,
                    reg_lambda=12.0,
                    bagging_freq=5,
                    bagging_seed=seed,
                    random_state=seed + len(models),
                    n_jobs=N_THREADS,
                    force_col_wise=True,
                    verbose=-1,
                )
        elif name == "extra_trees":
            models[name] = ExtraTreesRegressor(
                n_estimators=250,
                max_features=0.70 if regime == "dielectric" else 0.60,
                min_samples_leaf=1 if regime in ["dielectric", "medium"] else 2,
                min_samples_split=2,
                max_depth=None if regime == "dielectric" else 25,
                bootstrap=True,
                random_state=seed + 20,
                n_jobs=N_THREADS,
            )
        elif name == "hist_gbr":
            models[name] = HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=800,
                learning_rate=0.025,
                max_leaf_nodes=63 if regime == "medium" else 31,
                max_depth=12 if regime == "medium" else None,
                min_samples_leaf=3 if regime == "medium" else 5,
                l2_regularization=0.10,
                random_state=seed + 30,
            )
        elif name == "ridge":
            models[name] = RidgeCV(alphas=np.logspace(-4, 4, 25))
    return models



def prune_validation_models(
    preds_val: Dict[str, np.ndarray],
    preds_test: Dict[str, np.ndarray],
    y_val: np.ndarray,
    target: str,
    min_keep: int = 3,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """Remove weak base learners before stacking.

    The current logs show torch members with negative validation R2 for e_ij_max.
    Allowing such models into a small validation stacker can degrade the final
    ensemble.  This function keeps the strongest models by validation MAE and
    only retains poor models if too few alternatives are available.
    """
    if len(preds_val) <= min_keep:
        return preds_val, preds_test, {"used": False, "reason": "too_few_models"}
    rows = []
    for name, pv in preds_val.items():
        try:
            mae = float(mean_absolute_error(y_val, pv))
            r2 = float(r2_score(y_val, pv)) if len(np.unique(y_val)) > 1 else np.nan
        except Exception:
            mae, r2 = np.inf, -np.inf
        rows.append((name, mae, r2))
    rows_sorted = sorted(rows, key=lambda x: x[1])
    best_mae = rows_sorted[0][1]
    keep = []
    for name, mae, r2 in rows_sorted:
        # For e_ij_max, weak NN members often have negative validation R2.
        # Keep models near the best validation MAE or any model with positive R2.
        if target == "e_ij_max":
            if (mae <= 1.25 * best_mae and r2 > -0.05) or len(keep) < min_keep:
                keep.append(name)
        else:
            if mae <= 1.40 * best_mae or len(keep) < min_keep:
                keep.append(name)
    keep = sorted(set(keep))
    return ({k: preds_val[k] for k in keep}, {k: preds_test[k] for k in keep},
            {"used": True, "kept": keep, "validation": [{"name": n, "mae": m, "r2": r} for n, m, r in rows_sorted]})


def add_piezo_tail_expert_predictions(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    ytr: np.ndarray,
    yva: np.ndarray,
    yorig_tr: np.ndarray,
    seed: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    """Train tail-focused expert regressors for e_ij_max in transformed space.

    These experts do not use target information from validation/test samples.
    They only reweight the training split toward the upper response region and
    produce additional validation/test predictions that the stacker can use.
    """
    out_va: Dict[str, np.ndarray] = {}
    out_te: Dict[str, np.ndarray] = {}
    info: Dict[str, Any] = {"used": False}
    if not LIGHTGBM_AVAILABLE or len(ytr) < 200:
        return out_va, out_te, info, {}
    yorig_tr = np.asarray(yorig_tr, dtype=float)
    q70 = float(np.quantile(yorig_tr, 0.70))
    q85 = float(np.quantile(yorig_tr, 0.85))
    q93 = float(np.quantile(yorig_tr, 0.93))
    w = np.ones(len(ytr), dtype=float)
    w[yorig_tr >= q70] *= 2.0
    w[yorig_tr >= q85] *= 3.0
    w[yorig_tr >= q93] *= 4.0
    w = w / np.mean(w)

    experts: Dict[str, Any] = {}
    experts["piezo_tail_lgbm_l1"] = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=2600, learning_rate=0.014,
        num_leaves=28, max_depth=7, min_child_samples=5,
        subsample=0.90, colsample_bytree=0.78,
        reg_alpha=0.80, reg_lambda=18.0,
        bagging_freq=5, bagging_seed=seed,
        random_state=seed + 610, n_jobs=N_THREADS,
        force_col_wise=True, verbose=-1,
    )
    experts["piezo_tail_lgbm_q85"] = lgb.LGBMRegressor(
        objective="quantile", alpha=0.85, n_estimators=2600, learning_rate=0.014,
        num_leaves=28, max_depth=7, min_child_samples=5,
        subsample=0.90, colsample_bytree=0.78,
        reg_alpha=0.80, reg_lambda=18.0,
        bagging_freq=5, bagging_seed=seed,
        random_state=seed + 611, n_jobs=N_THREADS,
        force_col_wise=True, verbose=-1,
    )
    experts["piezo_tail_extra_trees"] = ExtraTreesRegressor(
        n_estimators=250, max_features=0.55, min_samples_leaf=1,
        min_samples_split=2, max_depth=None, bootstrap=True,
        random_state=seed + 612, n_jobs=N_THREADS,
    )
    fitted = []
    fitted_models: Dict[str, Any] = {}
    for name, model in experts.items():
        try:
            if isinstance(model, lgb.LGBMRegressor):
                model.fit(
                    Xtr, ytr, sample_weight=w,
                    eval_set=[(Xva, yva)],
                    callbacks=[lgb.early_stopping(120, verbose=False)],
                )
            else:
                model.fit(Xtr, ytr, sample_weight=w)
            out_va[name] = model.predict(Xva)
            out_te[name] = model.predict(Xte)
            fitted.append(name)
            fitted_models[name] = model
        except Exception as e:
            print(f"  Warning: piezo tail expert {name} failed: {e}", flush=True)
    info = {"used": bool(fitted), "experts": fitted, "q70": q70, "q85": q85, "q93": q93}
    return out_va, out_te, info, fitted_models


def add_driver_tail_expert_predictions(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    ytr: np.ndarray,
    yva: np.ndarray,
    yorig_tr: np.ndarray,
    target: str,
    seed: int,
    args: argparse.Namespace,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    """Target-driver tail experts for difficult skewed regressions.

    The uploaded robust driver analysis shows that the main error source is the
    high-value tail.  This helper adds target-specific tree specialists trained
    only on the training split.  It is used for eps_ionic_avg, P, and e_ij_max.
    It does not use validation/test targets as features.
    """
    out_va: Dict[str, np.ndarray] = {}
    out_te: Dict[str, np.ndarray] = {}
    fitted_models: Dict[str, Any] = {}
    info: Dict[str, Any] = {"used": False, "target": target}
    if len(ytr) < 120:
        info["reason"] = "too_few_samples"
        return out_va, out_te, info, fitted_models

    yorig = np.asarray(yorig_tr, dtype=float)
    q75 = float(np.quantile(yorig, 0.75))
    q85 = float(np.quantile(yorig, 0.85))
    q92 = float(np.quantile(yorig, 0.92))
    q97 = float(np.quantile(yorig, 0.97))
    w = np.ones(len(ytr), dtype=float)

    if target == "eps_ionic_avg":
        # Ionic dielectric is the noisiest and most tail dominated.
        w[yorig >= q75] *= 2.0
        w[yorig >= q85] *= 3.0
        w[yorig >= q92] *= 4.0
        w[yorig >= q97] *= 5.0
        prefix = "ionic_driver_tail"
    elif target == "eps_total_avg":
        # Total dielectric is used as the residual prior for eps_i.  If this
        # pre-model collapses the high tail, the derived ionic prior also
        # collapses.  Treat it with the same tail-specialist logic, but slightly
        # softer than eps_i because epsilon_e already explains part of total.
        w[yorig >= q75] *= 1.7
        w[yorig >= q85] *= 2.4
        w[yorig >= q92] *= 3.2
        w[yorig >= q97] *= 4.0
        prefix = "total_dielectric_driver_tail"
    elif target == "polarization_uC_cm2":
        w[yorig >= q75] *= 1.8
        w[yorig >= q85] *= 2.5
        w[yorig >= q92] *= 3.2
        prefix = "polarization_driver_tail"
    elif target == "e_ij_max":
        w[yorig >= q75] *= 2.2
        w[yorig >= q85] *= 3.6
        w[yorig >= q92] *= 5.0
        prefix = "eij_driver_tail"
    else:
        info["reason"] = "target_not_configured"
        return out_va, out_te, info, fitted_models

    w = w / np.mean(w)
    experts: Dict[str, Any] = {}

    if LIGHTGBM_AVAILABLE:
        experts[f"{prefix}_lgbm_l1"] = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=2800, learning_rate=0.012,
            num_leaves=36 if target != "polarization_uC_cm2" else 24,
            max_depth=8 if target != "polarization_uC_cm2" else 6,
            min_child_samples=4 if target == "e_ij_max" else 8,
            subsample=0.90, colsample_bytree=0.78, reg_alpha=0.75, reg_lambda=18.0,
            bagging_freq=5, bagging_seed=seed, random_state=seed + 801,
            n_jobs=N_THREADS, force_col_wise=True, verbose=-1,
        )
        experts[f"{prefix}_lgbm_q90"] = lgb.LGBMRegressor(
            objective="quantile", alpha=0.90, n_estimators=2800, learning_rate=0.012,
            num_leaves=32 if target != "polarization_uC_cm2" else 22,
            max_depth=8 if target != "polarization_uC_cm2" else 6,
            min_child_samples=4 if target == "e_ij_max" else 8,
            subsample=0.90, colsample_bytree=0.76, reg_alpha=0.85, reg_lambda=20.0,
            bagging_freq=5, bagging_seed=seed, random_state=seed + 802,
            n_jobs=N_THREADS, force_col_wise=True, verbose=-1,
        )
        if target in ["eps_ionic_avg", "eps_total_avg", "e_ij_max"] and not (target == "eps_total_avg" and "pre_for_ionic" in str(prefix)):
            experts[f"{prefix}_lgbm_q95"] = lgb.LGBMRegressor(
                objective="quantile", alpha=0.95, n_estimators=2600, learning_rate=0.012,
                num_leaves=28, max_depth=7, min_child_samples=4, subsample=0.90,
                colsample_bytree=0.74, reg_alpha=1.0, reg_lambda=22.0, bagging_freq=5,
                bagging_seed=seed, random_state=seed + 803, n_jobs=N_THREADS,
                force_col_wise=True, verbose=-1,
            )

    if XGBOOST_AVAILABLE:
        experts[f"{prefix}_xgb_huber"] = xgb.XGBRegressor(
            objective="reg:pseudohubererror", n_estimators=2200, learning_rate=0.012,
            max_depth=5 if target != "polarization_uC_cm2" else 4, min_child_weight=1.0,
            subsample=0.90, colsample_bytree=0.76, reg_alpha=0.35, reg_lambda=12.0,
            tree_method="hist", random_state=seed + 804, n_jobs=N_THREADS,
        )

    experts[f"{prefix}_extra_trees"] = ExtraTreesRegressor(
        n_estimators=250, max_features=0.55, min_samples_leaf=1 if target != "polarization_uC_cm2" else 2,
        min_samples_split=2, max_depth=None if target != "polarization_uC_cm2" else 18,
        bootstrap=True, random_state=seed + 805, n_jobs=N_THREADS,
    )

    fitted = []
    for name, model in experts.items():
        try:
            if LIGHTGBM_AVAILABLE and isinstance(model, lgb.LGBMRegressor):
                model.fit(
                    Xtr, ytr, sample_weight=w,
                    eval_set=[(Xva, yva)],
                    callbacks=[lgb.early_stopping(150, verbose=False)],
                )
            elif XGBOOST_AVAILABLE and isinstance(model, xgb.XGBRegressor):
                try:
                    model.fit(
                        Xtr, ytr, sample_weight=w,
                        eval_set=[(Xva, yva)],
                        early_stopping_rounds=150,
                        verbose=False,
                    )
                except Exception:
                    try:
                        model.fit(Xtr, ytr, sample_weight=w)
                    except TypeError:
                        model.fit(Xtr, ytr)
            elif CATBOOST_AVAILABLE and isinstance(model, CatBoostRegressor):
                try:
                    model.fit(
                        Xtr, ytr,
                        eval_set=[(Xva, yva)],
                        early_stopping_rounds=100,
                        verbose=False,
                    )
                except Exception:
                    model.fit(Xtr, ytr)
            else:
                try:
                    model.fit(Xtr, ytr, sample_weight=w)
                except TypeError:
                    model.fit(Xtr, ytr)
            out_va[name] = model.predict(Xva)
            out_te[name] = model.predict(Xte)
            fitted_models[name] = model
            fitted.append(name)
        except Exception as e:
            print(f"  Warning: driver tail expert {name} failed for {target}: {e}", flush=True)

    info = {"used": bool(fitted), "target": target, "experts": fitted, "q75": q75, "q85": q85, "q92": q92, "q97": q97}
    return out_va, out_te, info, fitted_models



class OrdinalRegimeCalibratedMoE:
    """Rank-first, regime-aware calibrated model for skewed functional targets.

    This model is designed for eps_ionic_avg, polarization_uC_cm2 and e_ij_max,
    where logs showed that single continuous regressors collapse the high tail.
    It learns q75/q90/q95 membership probabilities, separate magnitude models
    for bulk/high/top regimes, and a leakage-safe isotonic calibration from
    validation predictions to original-scale values.

    The public ``predict`` method returns transformed-space predictions so it
    can be used inside the existing stacking/pruning infrastructure.
    """

    def __init__(self, target: str, seed: int = 42):
        self.target = target
        self.seed = int(seed)
        self.used_ = False
        self.info_: Dict[str, Any] = {"used": False}
        self.thresholds_: Dict[str, float] = {}
        self.regressors_: Dict[str, Any] = {}
        self.classifiers_: Dict[str, Any] = {}
        self.iso_: Any = None
        self.raw_lo_: float = 0.0
        self.raw_hi_: float = 1.0

    def _new_lgbm_reg(self, role: str, objective: str = "huber", alpha: Optional[float] = None):
        if not LIGHTGBM_AVAILABLE:
            return ExtraTreesRegressor(
                n_estimators=900,
                max_features=0.65 if role in ["global", "bulk"] else 0.82,
                min_samples_leaf=1 if role in ["high", "top"] else 2,
                bootstrap=True,
                random_state=self.seed + abs(hash(role)) % 10000,
                n_jobs=N_THREADS,
            )
        params = dict(
            n_estimators=2600 if role in ["global", "bulk"] else 2200,
            learning_rate=0.012,
            num_leaves=36 if role in ["global", "bulk"] else 28,
            max_depth=8 if role in ["global", "bulk"] else 6,
            min_child_samples=8 if role in ["global", "bulk"] else 4,
            subsample=0.90,
            colsample_bytree=0.82 if role in ["global", "bulk"] else 0.88,
            reg_alpha=0.55 if role in ["global", "bulk"] else 0.85,
            reg_lambda=14.0 if role in ["global", "bulk"] else 18.0,
            bagging_freq=5,
            bagging_seed=self.seed + 37,
            random_state=self.seed + abs(hash(role)) % 10000,
            n_jobs=N_THREADS,
            force_col_wise=True,
            verbose=-1,
        )
        if objective == "quantile":
            params["objective"] = "quantile"
            params["alpha"] = float(alpha if alpha is not None else 0.90)
        elif objective == "l1":
            params["objective"] = "regression_l1"
        else:
            params["objective"] = "huber"
        return lgb.LGBMRegressor(**params)

    def _new_classifier(self, pos_rate: float, salt: int):
        pos_rate = float(np.clip(pos_rate, 1e-4, 1 - 1e-4))
        spw = float(np.clip((1.0 - pos_rate) / pos_rate, 1.0, 80.0))
        if LIGHTGBM_AVAILABLE:
            return lgb.LGBMClassifier(
                objective="binary",
                n_estimators=1100,
                learning_rate=0.018,
                num_leaves=28,
                max_depth=7,
                min_child_samples=5,
                subsample=0.90,
                colsample_bytree=0.86,
                reg_alpha=0.35,
                reg_lambda=9.0,
                scale_pos_weight=spw,
                bagging_freq=5,
                bagging_seed=self.seed + salt,
                random_state=self.seed + salt,
                n_jobs=N_THREADS,
                force_col_wise=True,
                verbose=-1,
            )
        return ExtraTreesClassifier(
            n_estimators=900,
            max_features=0.72,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            bootstrap=True,
            random_state=self.seed + salt,
            n_jobs=N_THREADS,
        )

    def _fit_any(self, model: Any, X: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None, Xva: Optional[np.ndarray] = None, yva: Optional[np.ndarray] = None):
        if LIGHTGBM_AVAILABLE and isinstance(model, (lgb.LGBMRegressor, lgb.LGBMClassifier)) and Xva is not None and yva is not None:
            try:
                model.fit(
                    X, y, sample_weight=w,
                    eval_set=[(Xva, yva)],
                    callbacks=[lgb.early_stopping(100, verbose=False)],
                )
                return model
            except Exception:
                pass
        try:
            model.fit(X, y, sample_weight=w)
        except TypeError:
            model.fit(X, y)
        return model

    def _predict_proba(self, clf: Any, X: np.ndarray, fallback: float) -> np.ndarray:
        if clf is None:
            return np.full(X.shape[0], float(fallback), dtype=float)
        try:
            p = clf.predict_proba(X)
            if getattr(p, "ndim", 1) == 2 and p.shape[1] > 1:
                return np.asarray(p[:, 1], dtype=float)
        except Exception:
            pass
        try:
            return np.asarray(clf.predict(X), dtype=float)
        except Exception:
            return np.full(X.shape[0], float(fallback), dtype=float)

    def fit(
        self,
        Xtr: np.ndarray,
        ytr_trans: np.ndarray,
        ytr_orig: np.ndarray,
        Xva: Optional[np.ndarray] = None,
        yva_trans: Optional[np.ndarray] = None,
        yva_orig: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ):
        Xtr = np.asarray(Xtr, dtype=float)
        ytr_trans = np.asarray(ytr_trans, dtype=float)
        ytr_orig = np.asarray(ytr_orig, dtype=float)
        n = len(ytr_orig)
        if n < 120:
            self.info_ = {"used": False, "reason": "too_few_samples", "n": int(n)}
            return self
        if sample_weight is None:
            sample_weight = np.ones(n, dtype=float)
        else:
            sample_weight = np.asarray(sample_weight, dtype=float)

        # Regime thresholds. These are computed only on the training split.
        q75 = float(np.quantile(ytr_orig, 0.75))
        q90 = float(np.quantile(ytr_orig, 0.90))
        q95 = float(np.quantile(ytr_orig, 0.95))
        self.thresholds_ = {"q75": q75, "q90": q90, "q95": q95}

        masks = {
            "bulk": ytr_orig <= q75,
            "high": ytr_orig >= q75,
            "top": ytr_orig >= q90,
            "extreme": ytr_orig >= q95,
        }

        # Prepare validation subsets for early stopping if validation data is available
        Xva_bulk, yva_bulk = None, None
        Xva_high, yva_high = None, None
        Xva_top, yva_top = None, None

        if Xva is not None and yva_orig is not None and yva_trans is not None:
            mask_va_bulk = yva_orig <= q75
            if mask_va_bulk.sum() >= 10:
                Xva_bulk = Xva[mask_va_bulk]
                yva_bulk = yva_trans[mask_va_bulk]

            mask_va_high = yva_orig >= q75
            if mask_va_high.sum() >= 10:
                Xva_high = Xva[mask_va_high]
                yva_high = yva_trans[mask_va_high]

            mask_va_top = yva_orig >= q90
            if mask_va_top.sum() >= 10:
                Xva_top = Xva[mask_va_top]
                yva_top = yva_trans[mask_va_top]

        # Global and local regressors in transformed space.
        self.regressors_["global"] = self._fit_any(
            self._new_lgbm_reg("global", "huber"), Xtr, ytr_trans, sample_weight,
            Xva=Xva, yva=yva_trans
        )

        if masks["bulk"].sum() >= 80:
            self.regressors_["bulk"] = self._fit_any(
                self._new_lgbm_reg("bulk", "huber"), Xtr[masks["bulk"]], ytr_trans[masks["bulk"]], sample_weight[masks["bulk"]],
                Xva=Xva_bulk, yva=yva_bulk
            )
        else:
            self.regressors_["bulk"] = self.regressors_["global"]

        # High/top experts are intentionally quantile-biased to prevent mean-regression shrinkage.
        if masks["high"].sum() >= 60:
            wh = sample_weight[masks["high"]].copy()
            wh[ytr_orig[masks["high"]] >= q90] *= 1.8
            self.regressors_["high"] = self._fit_any(
                self._new_lgbm_reg("high", "quantile", 0.78 if self.target == "polarization_uC_cm2" else 0.82),
                Xtr[masks["high"]], ytr_trans[masks["high"]], wh,
                Xva=Xva_high, yva=yva_high
            )
        else:
            self.regressors_["high"] = self.regressors_["global"]

        top_train = masks["top"] if masks["top"].sum() >= 40 else masks["high"]
        if top_train.sum() >= 40:
            wt = sample_weight[top_train].copy()
            wt[ytr_orig[top_train] >= q95] *= 2.2
            Xva_t = Xva_top if Xva_top is not None else Xva_high
            yva_t = yva_top if yva_top is not None else yva_high
            self.regressors_["top"] = self._fit_any(
                self._new_lgbm_reg("top", "quantile", 0.90 if self.target != "polarization_uC_cm2" else 0.84),
                Xtr[top_train], ytr_trans[top_train], wt,
                Xva=Xva_t, yva=yva_t
            )
        else:
            self.regressors_["top"] = self.regressors_["high"]

        # Ordinal high-value classifiers.  These do the ranking/gating task.
        for name, thr, salt in [("q75", q75, 751), ("q90", q90, 901), ("q95", q95, 951)]:
            yy = (ytr_orig >= thr).astype(int)
            if len(np.unique(yy)) == 2 and yy.sum() >= 15:
                yy_va = (yva_orig >= thr).astype(int) if yva_orig is not None else None
                clf = self._new_classifier(float(yy.mean()), salt)
                self.classifiers_[name] = self._fit_any(clf, Xtr, yy, sample_weight, Xva=Xva, yva=yy_va)

        self.raw_lo_ = float(max(0.0, np.nanpercentile(ytr_orig, 0.1)))
        # Allow modest extrapolation, but not arbitrary explosion.
        self.raw_hi_ = float(np.nanpercentile(ytr_orig, 99.7) * 1.20 + 1e-12)

        # Fit isotonic calibration on validation data when provided. This maps
        # raw MoE original-scale predictions into calibrated original-scale y.
        if Xva is not None and yva_orig is not None and len(yva_orig) >= 30:
            try:
                raw_va = self._predict_original_uncalibrated(np.asarray(Xva, dtype=float))
                # Isotonic requires increasing x. Duplicates are acceptable.
                self.iso_ = IsotonicRegression(out_of_bounds="clip", increasing=True)
                self.iso_.fit(raw_va, np.asarray(yva_orig, dtype=float))
            except Exception as e:
                self.iso_ = None
                self.info_["isotonic_error"] = str(e)

        self.used_ = True
        self.info_.update({
            "used": True,
            "target": self.target,
            "architecture": "ordinal_q75_q90_q95_gates_plus_regime_regressors_plus_isotonic_calibration",
            "n": int(n),
            "thresholds": self.thresholds_,
            "n_bulk": int(masks["bulk"].sum()),
            "n_high": int(masks["high"].sum()),
            "n_top": int(masks["top"].sum()),
            "n_extreme": int(masks["extreme"].sum()),
            "classifiers": sorted(self.classifiers_.keys()),
            "regressors": sorted(self.regressors_.keys()),
            "isotonic_calibration": bool(self.iso_ is not None),
        })
        return self

    def _predict_original_uncalibrated(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        pg = inverse_transform_target(np.asarray(self.regressors_["global"].predict(X), dtype=float), self.target)
        pb = inverse_transform_target(np.asarray(self.regressors_["bulk"].predict(X), dtype=float), self.target)
        ph = inverse_transform_target(np.asarray(self.regressors_["high"].predict(X), dtype=float), self.target)
        pt = inverse_transform_target(np.asarray(self.regressors_["top"].predict(X), dtype=float), self.target)

        p75 = np.clip(self._predict_proba(self.classifiers_.get("q75"), X, 0.25), 0.0, 1.0)
        p90 = np.clip(self._predict_proba(self.classifiers_.get("q90"), X, 0.10), 0.0, 1.0)
        p95 = np.clip(self._predict_proba(self.classifiers_.get("q95"), X, 0.05), 0.0, 1.0)
        p90 = np.minimum(p90, p75)
        p95 = np.minimum(p95, p90)

        # Ordered mixture.  q95 is not a separate regressor, but increases top weight.
        w_bulk = np.clip(1.0 - p75, 0.0, 1.0)
        w_high = np.clip(p75 - p90, 0.0, 1.0)
        w_top = np.clip(p90, 0.0, 1.0)
        local = w_bulk * pb + w_high * ph + w_top * pt

        # A small q95 lift is applied in original units to reduce systematic high-tail bias.
        lift_strength = 0.18 if self.target == "e_ij_max" else (0.12 if self.target == "eps_ionic_avg" else 0.08)
        local = local * (1.0 + lift_strength * p95)

        # Anchor to global model.  More local weight for eij because symmetry/regime is dominant.
        alpha = 0.74 if self.target == "e_ij_max" else (0.64 if self.target == "eps_ionic_avg" else 0.58)
        raw = (1.0 - alpha) * pg + alpha * local
        return np.clip(raw, self.raw_lo_, self.raw_hi_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.used_:
            raise RuntimeError("OrdinalRegimeCalibratedMoE is not fitted")
        raw = self._predict_original_uncalibrated(X)
        if self.iso_ is not None:
            try:
                raw = self.iso_.predict(raw)
            except Exception:
                pass
        raw = np.clip(raw, 0.0, self.raw_hi_)
        return transform_target(raw, self.target)


def add_ordinal_regime_moe_predictions(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    ytr_trans: np.ndarray,
    yva_trans: np.ndarray,
    ytr_original: np.ndarray,
    yva_original: np.ndarray,
    sample_weight: Optional[np.ndarray],
    target: str,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    moe = OrdinalRegimeCalibratedMoE(target=target, seed=seed)
    moe.fit(Xtr, ytr_trans, ytr_original, Xva=Xva, yva_trans=yva_trans, yva_orig=yva_original, sample_weight=sample_weight)
    if not getattr(moe, "used_", False):
        return {}, {}, moe.info_, {}
    name = f"ordinal_regime_moe_{target}"
    return {name: moe.predict(Xva)}, {name: moe.predict(Xte)}, moe.info_, {name: moe}



_SYM_PG_RE = re.compile(r"point_group='([^']+)'")
_SYM_CS_RE = re.compile(r"crystal_system=<CrystalSystem\.([^:>]+)")


def _extract_target_point_group_from_symmetry(x: Any) -> Optional[str]:
    if pd.isna(x):
        return None
    m = _SYM_PG_RE.search(str(x))
    return str(m.group(1)) if m else None


def _extract_target_crystal_system_from_symmetry(x: Any) -> Optional[str]:
    if pd.isna(x):
        return None
    m = _SYM_CS_RE.search(str(x))
    if m:
        return str(m.group(1)).lower()
    # fallback for strings containing CrystalSystem.trig: 'Trigonal'
    sx = str(x).lower()
    for cs in ["cubic", "hexagonal", "trigonal", "tetragonal", "orthorhombic", "monoclinic", "triclinic"]:
        if cs in sx:
            return cs
    return None


def add_true_target_symmetry_priors(df: pd.DataFrame, symmetry_col: str = "symmetry") -> pd.DataFrame:
    """Add structure-known symmetry priors from the target-table symmetry string.

    These are not target-value leakage, but they are structural labels.  Use them
    for structure-known MP benchmarking.  Disable with --strict-formula-screening
    when the model must be pure formula-level screening.
    """
    out = df.copy()
    if symmetry_col not in out.columns:
        return out
    out["true_point_group"] = out[symmetry_col].apply(_extract_target_point_group_from_symmetry).astype(object)
    out["true_crystal_system"] = out[symmetry_col].apply(_extract_target_crystal_system_from_symmetry).astype(object)
    # One-hot true symmetry priors.  Prefixes are protected by filter_piezo_feature_columns.
    if out["true_point_group"].notna().any():
        dpg = pd.get_dummies(out["true_point_group"].fillna("unknown").astype(str), prefix="true_pg_prob", dtype=float)
        out = pd.concat([out, dpg], axis=1)
    if out["true_crystal_system"].notna().any():
        dcs = pd.get_dummies(out["true_crystal_system"].fillna("unknown").astype(str), prefix="true_crystal_sys_prob", dtype=float)
        out = pd.concat([out, dcs], axis=1)
    return out


def _smooth_group_stat(cat: np.ndarray, y: np.ndarray, stat: str = "mean", min_count: int = 5) -> Dict[str, float]:
    cat = pd.Series(cat).fillna("unknown").astype(str)
    y = np.asarray(y, dtype=float)
    global_mean = float(np.mean(y))
    global_q90 = float(np.quantile(y, 0.90))
    out: Dict[str, float] = {}
    for g, idx in cat.groupby(cat).groups.items():
        yy = y[list(idx)]
        n = len(yy)
        if stat == "median":
            raw = float(np.median(yy))
            glob = float(np.median(y))
        elif stat == "q90":
            raw = float(np.quantile(yy, 0.90)) if n >= 3 else global_q90
            glob = global_q90
        elif stat == "tail_rate":
            thr = global_q90
            raw = float(np.mean(yy >= thr))
            glob = float(np.mean(y >= thr))
        else:
            raw = float(np.mean(yy))
            glob = global_mean
        # Empirical-Bayes smoothing avoids unstable rare point groups.
        lam = n / (n + min_count)
        out[str(g)] = float(lam * raw + (1 - lam) * glob)
    return out


def _map_stat(cat_values: np.ndarray, mapping: Dict[str, float], default: float) -> np.ndarray:
    return pd.Series(cat_values).fillna("unknown").astype(str).map(mapping).fillna(default).astype(float).values


def _weighted_probability_target_prior(
    probs: pd.DataFrame,
    y_train: np.ndarray,
    probs_train: pd.DataFrame,
    stat: str = "mean",
    min_mass: float = 5.0,
) -> np.ndarray:
    """Expected target statistic under predicted PG/CS probability vector.

    For each probability column c, estimate E[y|c] from the training split using
    probability weights.  This turns noisy 32 PG probabilities into a compact
    target-aware symmetry prior without looking at validation/test targets.
    """
    y_train = np.asarray(y_train, dtype=float)
    global_val = float(np.mean(y_train)) if stat == "mean" else float(np.quantile(y_train, 0.90))
    vals = []
    for c in probs.columns:
        w = np.asarray(probs_train[c].values, dtype=float)
        mass = float(np.sum(w))
        if mass < min_mass:
            vals.append(global_val)
            continue
        if stat == "tail_rate":
            thr = float(np.quantile(y_train, 0.90))
            vals.append(float(np.sum(w * (y_train >= thr)) / max(mass, 1e-12)))
        elif stat == "q90":
            # Approximate weighted high statistic by using samples with sufficient membership.
            q = np.quantile(w, 0.70)
            mask = w >= max(q, 1e-6)
            vals.append(float(np.quantile(y_train[mask], 0.90)) if mask.sum() >= 8 else global_val)
        else:
            vals.append(float(np.sum(w * y_train) / max(mass, 1e-12)))
    vals = np.asarray(vals, dtype=float)
    P = probs.values.astype(float)
    rs = P.sum(axis=1)
    rs[rs <= 0] = 1.0
    return (P @ vals) / rs


def append_symmetry_target_prior_features(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    y_trans: np.ndarray,
    y_original: np.ndarray,
    target: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Optional[StandardScaler]]:
    """Append compact train-only target-statistic priors from symmetry columns.

    This is designed for the persistent failure mode in the logs: high-value
    samples are ranked moderately in log space but underpredicted in original
    units.  The features provide smoothed PG/CS baseline, q90 and tail-rate
    priors fitted only on the training split.
    """
    added_train: List[np.ndarray] = []
    added_val: List[np.ndarray] = []
    added_test: List[np.ndarray] = []
    names: List[str] = []
    info: Dict[str, Any] = {"used": False, "features": []}

    def _add(name: str, tr: np.ndarray, va: np.ndarray, te: np.ndarray) -> None:
        added_train.append(np.asarray(tr, dtype=float).reshape(-1))
        added_val.append(np.asarray(va, dtype=float).reshape(-1))
        added_test.append(np.asarray(te, dtype=float).reshape(-1))
        names.append(name)

    # True target-table symmetry categories when available.
    for cat_col in ["true_point_group", "point_group", "true_crystal_system", "crystal_system"]:
        if cat_col not in df.columns:
            continue
        tr_cat = df.iloc[train_idx][cat_col].values
        va_cat = df.iloc[val_idx][cat_col].values
        te_cat = df.iloc[test_idx][cat_col].values
        if pd.Series(tr_cat).nunique(dropna=True) < 2:
            continue
        for stat in ["mean", "median", "q90", "tail_rate"]:
            mp = _smooth_group_stat(tr_cat, y_trans[train_idx], stat=stat, min_count=8)
            default = float(np.mean(y_trans[train_idx])) if stat in ["mean", "median"] else (float(np.quantile(y_trans[train_idx], 0.90)) if stat == "q90" else 0.10)
            _add(f"sym_target_{cat_col}_{stat}", _map_stat(tr_cat, mp, default), _map_stat(va_cat, mp, default), _map_stat(te_cat, mp, default))

    # Predicted/true probability priors.  These work in formula-screening mode too.
    prob_groups = {
        "pg": [c for c in df.columns if str(c).startswith("pg_prob_")],
        "cs": [c for c in df.columns if str(c).startswith("crystal_sys_prob_")],
        "true_pg": [c for c in df.columns if str(c).startswith("true_pg_prob_")],
        "true_cs": [c for c in df.columns if str(c).startswith("true_crystal_sys_prob_")],
    }
    for label, cols in prob_groups.items():
        cols = list(dict.fromkeys(cols))
        if len(cols) < 2:
            continue
        P_tr = df.iloc[train_idx][cols].fillna(0.0).astype(float)
        P_va = df.iloc[val_idx][cols].fillna(0.0).astype(float)
        P_te = df.iloc[test_idx][cols].fillna(0.0).astype(float)
        _add(f"sym_prob_{label}_expected_mean", _weighted_probability_target_prior(P_tr, y_trans[train_idx], P_tr, "mean"), _weighted_probability_target_prior(P_va, y_trans[train_idx], P_tr, "mean"), _weighted_probability_target_prior(P_te, y_trans[train_idx], P_tr, "mean"))
        _add(f"sym_prob_{label}_expected_q90", _weighted_probability_target_prior(P_tr, y_trans[train_idx], P_tr, "q90"), _weighted_probability_target_prior(P_va, y_trans[train_idx], P_tr, "q90"), _weighted_probability_target_prior(P_te, y_trans[train_idx], P_tr, "q90"))
        _add(f"sym_prob_{label}_expected_tail_rate", _weighted_probability_target_prior(P_tr, y_trans[train_idx], P_tr, "tail_rate"), _weighted_probability_target_prior(P_va, y_trans[train_idx], P_tr, "tail_rate"), _weighted_probability_target_prior(P_te, y_trans[train_idx], P_tr, "tail_rate"))
        for arr, nm in [(P_tr, "train"), (P_va, "val"), (P_te, "test")]:
            pass
        # Confidence/entropy from the probability vector.
        def conf_entropy(P: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
            A = P.values.astype(float)
            s = A.sum(axis=1, keepdims=True)
            s[s <= 0] = 1.0
            A = A / s
            conf = np.max(A, axis=1)
            ent = -np.sum(A * np.log(np.clip(A, 1e-12, None)), axis=1) / np.log(max(A.shape[1], 2))
            return conf, ent
        tr_conf, tr_ent = conf_entropy(P_tr); va_conf, va_ent = conf_entropy(P_va); te_conf, te_ent = conf_entropy(P_te)
        _add(f"sym_prob_{label}_confidence", tr_conf, va_conf, te_conf)
        _add(f"sym_prob_{label}_entropy", tr_ent, va_ent, te_ent)

    if not added_train:
        return Xtr, Xva, Xte, info, None
    Ztr = np.column_stack(added_train)
    Zva = np.column_stack(added_val)
    Zte = np.column_stack(added_test)
    sc = StandardScaler()
    Ztr = sc.fit_transform(np.nan_to_num(Ztr, nan=np.nanmedian(Ztr)))
    Zva = sc.transform(np.nan_to_num(Zva, nan=np.nanmedian(Ztr)))
    Zte = sc.transform(np.nan_to_num(Zte, nan=np.nanmedian(Ztr)))
    info = {"used": True, "n_features": int(Ztr.shape[1]), "features": names, "target": target}
    return np.hstack([Xtr, Ztr]), np.hstack([Xva, Zva]), np.hstack([Xte, Zte]), info, sc




_DRIVER_ANALYSIS_CACHE: Dict[str, Any] = {"loaded": False, "data": None, "path": None}


def _candidate_driver_analysis_paths(args: argparse.Namespace) -> List[Path]:
    paths: List[Path] = []
    p0 = getattr(args, "driver_analysis_json", None)
    if p0:
        paths.append(Path(p0))
    base_dir = Path(getattr(args, "base_dir", "./mp_output"))
    paths.extend([
        base_dir / "target_influence_analysis_summary.json",
        base_dir / "five_target_driver_analysis_summary.json",
        base_dir / "ml_results" / "metrics" / "target_influence_analysis_summary.json",
        base_dir / "ml_results" / "metrics" / "five_target_driver_analysis_summary.json",
        base_dir.parent / "target_influence_analysis_summary.json",
        base_dir.parent / "five_target_driver_analysis_summary.json",
        Path("target_influence_analysis_summary.json"),
        Path("five_target_driver_analysis_summary.json"),
        Path("/mnt/data/target_influence_analysis_summary.json"),
        Path("/mnt/data/five_target_driver_analysis_summary.json"),
    ])
    # Keep order but remove duplicates.
    out: List[Path] = []
    seen = set()
    for q in paths:
        qs = str(q)
        if qs not in seen:
            out.append(q)
            seen.add(qs)
    return out


def load_driver_analysis(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    """Load five-target driver analysis if available.

    The analysis is used only to create optional expert-prior features.  These
    priors are not raw target values for individual samples; they are robust
    enrichment statistics by element/chemistry/symmetry class.  For strict
    prospective benchmarking, disable them with --disable-interpretation-bias.
    """
    global _DRIVER_ANALYSIS_CACHE
    if _DRIVER_ANALYSIS_CACHE.get("loaded"):
        return _DRIVER_ANALYSIS_CACHE.get("data")
    data = None
    used = None
    for q in _candidate_driver_analysis_paths(args):
        try:
            if q.exists():
                with open(q, "r") as f:
                    data = json.load(f)
                used = q
                break
        except Exception:
            continue
    _DRIVER_ANALYSIS_CACHE = {"loaded": True, "data": data, "path": str(used) if used else None}
    if data is not None:
        print(f"  interpretation-bias driver analysis loaded: {used}", flush=True)
    else:
        print("  interpretation-bias driver analysis not found; using built-in driver scores only", flush=True)
    return data


def _analysis_rows(data: Optional[Dict[str, Any]], key: str, target: str) -> List[Dict[str, Any]]:
    if not data:
        return []
    rows = data.get(key, []) or []
    return [r for r in rows if str(r.get("target", "")) == str(target)]


def _safe_log2_enrichment(x: Any) -> float:
    try:
        v = float(x)
        if not np.isfinite(v) or v <= 0:
            return 0.0
        return float(np.log2(max(v, 1e-6)))
    except Exception:
        return 0.0


def _make_enrichment_maps(data: Optional[Dict[str, Any]], target: str) -> Dict[str, Dict[str, float]]:
    """Return element/chemical/PG/CS enrichment maps for one target."""
    maps: Dict[str, Dict[str, float]] = {"element": {}, "chemical": {}, "pg": {}, "cs": {}}
    if not data:
        return maps
    for r in _analysis_rows(data, "element_tail_enrichment", target):
        try:
            if int(r.get("n", 0)) >= 15 and float(r.get("enrichment", 0.0)) > 0:
                maps["element"][str(r.get("element"))] = _safe_log2_enrichment(r.get("enrichment"))
        except Exception:
            pass
    for r in _analysis_rows(data, "chemical_factor_tail_enrichment", target):
        try:
            if int(r.get("n", 0)) >= 15 and float(r.get("enrichment", 0.0)) > 0:
                col = str(r.get("factor_col"))
                maps["chemical"][col] = _safe_log2_enrichment(r.get("enrichment"))
        except Exception:
            pass
    for r in _analysis_rows(data, "point_group_tail_enrichment", target):
        try:
            if int(r.get("n", 0)) >= 15 and float(r.get("enrichment", 0.0)) > 0:
                maps["pg"][str(r.get("group"))] = _safe_log2_enrichment(r.get("enrichment"))
        except Exception:
            pass
    for r in _analysis_rows(data, "crystal_system_tail_enrichment", target):
        try:
            if int(r.get("n", 0)) >= 15 and float(r.get("enrichment", 0.0)) > 0:
                maps["cs"][str(r.get("group")).lower()] = _safe_log2_enrichment(r.get("enrichment"))
        except Exception:
            pass
    return maps


def _fallback_enrichment_maps(target: str) -> Dict[str, Dict[str, float]]:
    """Built-in priors distilled from the current robust-driver analysis.

    Values are log2(enrichment)-like weights.  They are intentionally modest and
    are used as features/weights, not as direct target offsets.
    """
    if target == "eps_ionic_avg":
        return {
            "element": {"Ti": 1.56, "Nb": 1.57, "Zr": 1.56, "W": 1.17, "La": 1.03, "Nd": 1.13, "Sm": 1.00, "Sc": 0.75, "Ta": 0.65, "Hf": 0.65},
            "chemical": {"oxide_d0": 1.69, "nitride_d0": 1.51, "has_d0_cation": 1.35, "has_lone_pair_cation": 1.20, "oxide_lone_pair": 1.19, "has_heavy_polarizable": 0.64},
            "pg": {"4mm": 0.51, "4/mmm": 0.38, "m-3m": 0.35, "1": 0.20, "-3m": 0.18, "mmm": 0.18, "4": 0.13},
            "cs": {"tetragonal": 0.28, "cubic": 0.18},
        }
    if target == "e_ij_max":
        return {
            "element": {"Ti": 1.70, "Nb": 1.50, "Zr": 1.35, "Ta": 1.15, "Hf": 1.05, "W": 0.90, "Bi": 0.65, "Pb": 0.55},
            "chemical": {"oxide_d0": 1.72, "nitride_d0": 1.58, "has_d0_cation": 1.42, "oxide_lone_pair": 1.23, "has_lone_pair_cation": 0.58, "has_transition_metal": 0.44, "has_oxide": 0.42},
            "pg": {"1": 0.94, "4mm": 0.56, "m": 0.49, "4": 0.47, "mm2": 0.46, "3m": 0.42, "6": 0.37, "3": 0.34, "2": 0.32},
            "cs": {"triclinic": 0.55, "tetragonal": 0.28, "monoclinic": 0.25, "orthorhombic": 0.20},
        }
    if target == "polarization_uC_cm2":
        return {
            "element": {"N": 2.58, "B": 1.3, "P": 1.0, "Al": 0.8, "Ga": 0.7, "Sc": 0.55},
            "chemical": {"has_nitride": 2.59, "nitride_d0": 2.78, "has_pnictide": 1.01, "has_light_wide_gap_chemistry": 1.25, "has_d0_cation": 0.23},
            "pg": {"mm2": 0.47, "3m": 0.41},
            "cs": {"orthorhombic": 0.38, "trigonal": 0.25},
        }
    if target == "polar_bandgap_eV":
        return {
            "element": {"F": 2.0, "O": 0.6, "N": 0.4, "B": 0.35, "Al": 0.25},
            "chemical": {"has_light_wide_gap_chemistry": 2.69, "has_fluoride": 2.05, "fluoride_light_widegap_interaction": 1.3, "has_oxide": 0.37},
            "pg": {"6": 0.19, "2": 0.14, "1": 0.23, "3": 0.14, "mm2": 0.06},
            "cs": {"hexagonal": 0.12, "monoclinic": 0.10, "orthorhombic": 0.06},
        }
    return {"element": {}, "chemical": {}, "pg": {}, "cs": {}}


def _formula_element_weight_score(formulas: Sequence[Any], weights: Dict[str, float]) -> np.ndarray:
    scores: List[float] = []
    for f in formulas:
        try:
            d = parse_formula_dict(str(f))
            tot = float(sum(d.values()))
            if tot <= 0:
                scores.append(0.0)
            else:
                scores.append(float(sum((amt / tot) * weights.get(el, 0.0) for el, amt in d.items())))
        except Exception:
            scores.append(0.0)
    return np.asarray(scores, dtype=float)


def _chemical_weight_score(df: pd.DataFrame, weights: Dict[str, float]) -> np.ndarray:
    if not weights:
        return np.zeros(len(df), dtype=float)
    s = np.zeros(len(df), dtype=float)
    for c, w in weights.items():
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce").fillna(0.0).values.astype(float)
            s += float(w) * vals
    return s


def _probability_weighted_group_score(df: pd.DataFrame, prefix: str, weights: Dict[str, float]) -> np.ndarray:
    if not weights:
        return np.zeros(len(df), dtype=float)
    s = np.zeros(len(df), dtype=float)
    for g, w in weights.items():
        # predicted columns use sanitized PG text exactly after prefix; true columns are one-hot.
        candidates = [f"{prefix}{g}", f"{prefix}{str(g).lower()}"]
        # If slash columns were sanitized by pandas/cache in a future run, try variants too.
        sanitized = re.sub(r"[^0-9A-Za-z_\-]", "_", str(g))
        candidates.extend([f"{prefix}{sanitized}", f"{prefix}{sanitized.lower()}"])
        for c in candidates:
            if c in df.columns:
                s += float(w) * pd.to_numeric(df[c], errors="coerce").fillna(0.0).values.astype(float)
                break
    return s


def build_interpretation_bias_feature_frame(
    df: pd.DataFrame,
    target: str,
    formula_col: str,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Create expert-prior features from target-driver interpretation.

    These are appended after feature selection/compression.  Therefore strong
    priors such as oxide+d0, nitride+d0, d0 cations, lone-pair cations, and
    high-response point groups cannot be removed by generic MI/F selection.
    """
    if not getattr(args, "interpretation_bias", True):
        return pd.DataFrame(index=df.index), {"used": False}
    data = load_driver_analysis(args)
    maps = _make_enrichment_maps(data, target)
    if not any(maps[k] for k in maps):
        maps = _fallback_enrichment_maps(target)
    else:
        # If the JSON is incomplete for a specific map, merge in fallback with
        # lower priority.  This keeps the pipeline usable with different summary
        # versions.
        fb = _fallback_enrichment_maps(target)
        for k in maps:
            tmp = dict(fb.get(k, {}))
            tmp.update(maps.get(k, {}))
            maps[k] = tmp
    if not any(maps[k] for k in maps):
        return pd.DataFrame(index=df.index), {"used": False, "reason": "no_maps"}

    out = pd.DataFrame(index=df.index)
    formulas = df[formula_col].values if formula_col in df.columns else [""] * len(df)
    elem_score = _formula_element_weight_score(formulas, maps["element"])
    chem_score = _chemical_weight_score(df, maps["chemical"])

    # Expected PG/CS enrichment using predicted probabilities and, when present,
    # true target-table symmetry one-hots.  True one-hots are structural labels,
    # not target values; disable with --strict-formula-screening.
    pg_score_pred = _probability_weighted_group_score(df, "pg_prob_", maps["pg"])
    pg_score_prior = _probability_weighted_group_score(df, "pg_prior_", maps["pg"])
    pg_score_true = _probability_weighted_group_score(df, "true_pg_prob_", maps["pg"])
    cs_score_pred = _probability_weighted_group_score(df, "crystal_sys_prob_", maps["cs"])
    cs_score_true = _probability_weighted_group_score(df, "true_crystal_sys_prob_", maps["cs"])

    # Take the strongest available symmetry signal; using max avoids diluting a
    # known symmetry label with a noisy predicted probability vector.
    pg_score = np.maximum.reduce([pg_score_pred, pg_score_prior, pg_score_true])
    cs_score = np.maximum(cs_score_pred, cs_score_true)
    sym_score = 0.75 * pg_score + 0.25 * cs_score

    # Preserve both individual and combined priors.
    out[f"interp_{target}_element_enrichment_score"] = elem_score
    out[f"interp_{target}_chemical_enrichment_score"] = chem_score
    out[f"interp_{target}_pg_enrichment_score"] = pg_score
    out[f"interp_{target}_cs_enrichment_score"] = cs_score
    out[f"interp_{target}_symmetry_enrichment_score"] = sym_score
    out[f"interp_{target}_chem_sym_product"] = chem_score * (1.0 + np.maximum(sym_score, 0.0))
    out[f"interp_{target}_element_sym_product"] = elem_score * (1.0 + np.maximum(sym_score, 0.0))
    out[f"interp_{target}_combined_high_magnitude_prior"] = (
        0.34 * elem_score + 0.38 * chem_score + 0.28 * sym_score
    )

    # Target-specific interaction priors from the analysis.
    if target == "e_ij_max":
        if "predicted_eps_ionic_avg" in df.columns:
            ei = np.log10(np.clip(pd.to_numeric(df["predicted_eps_ionic_avg"], errors="coerce").fillna(0.0).values, 0.0, None) + DIELECTRIC_LOG_OFFSET)
            out[f"interp_{target}_ionic_softness_prior"] = ei * (1.0 + out[f"interp_{target}_combined_high_magnitude_prior"].values)
        if "predicted_polarization_uC_cm2" in df.columns:
            pp = np.log10(np.clip(pd.to_numeric(df["predicted_polarization_uC_cm2"], errors="coerce").fillna(0.0).values, 0.0, None) + 1.0)
            out[f"interp_{target}_polar_distortion_prior"] = pp * (1.0 + np.maximum(sym_score, 0.0))
    elif target == "eps_ionic_avg":
        if "predicted_eps_electronic_avg" in df.columns:
            ee = np.log10(np.clip(pd.to_numeric(df["predicted_eps_electronic_avg"], errors="coerce").fillna(0.0).values, 1e-9, None))
            out[f"interp_{target}_electronic_softness_prior"] = ee * (1.0 + chem_score)
    elif target == "polarization_uC_cm2":
        if "predicted_eps_electronic_avg" in df.columns:
            ee = np.log10(np.clip(pd.to_numeric(df["predicted_eps_electronic_avg"], errors="coerce").fillna(0.0).values, 1e-9, None))
            out[f"interp_{target}_polar_electronic_prior"] = ee * (1.0 + sym_score)

    # Clean and optionally clip so a single prior does not dominate trees.
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    clip = float(getattr(args, "interpretation_bias_clip", 5.0))
    if clip > 0:
        out = out.clip(lower=-clip, upper=clip)
    info = {
        "used": True,
        "target": target,
        "n_features": int(out.shape[1]),
        "features": list(out.columns),
        "analysis_path": _DRIVER_ANALYSIS_CACHE.get("path"),
        "n_element_weights": int(len(maps["element"])),
        "n_chemical_weights": int(len(maps["chemical"])),
        "n_pg_weights": int(len(maps["pg"])),
        "n_cs_weights": int(len(maps["cs"])),
    }
    return out, info


def append_interpretation_bias_priors(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    df: pd.DataFrame,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    target: str,
    formula_col: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Optional[StandardScaler]]:
    if not getattr(args, "interpretation_bias", True) or target not in ["eps_ionic_avg", "e_ij_max", "polarization_uC_cm2", "polar_bandgap_eV"]:
        return Xtr, Xva, Xte, {"used": False}, None
    B, info = build_interpretation_bias_feature_frame(df, target, formula_col, args)
    if B.empty or not info.get("used", False):
        return Xtr, Xva, Xte, info, None
    sc = StandardScaler()
    Ztr = sc.fit_transform(B.iloc[train_idx].values.astype(float))
    Zva = sc.transform(B.iloc[val_idx].values.astype(float))
    Zte = sc.transform(B.iloc[test_idx].values.astype(float))
    return np.hstack([Xtr, Ztr]), np.hstack([Xva, Zva]), np.hstack([Xte, Zte]), info, sc


def interpretation_prior_sample_weight_multiplier(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    target: str,
    formula_col: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Increase training attention on samples with high expert-prior probability.

    This is not target leakage at the sample level.  It uses only formula,
    predicted/known symmetry labels, and the robust enrichment interpretation.
    """
    if not getattr(args, "interpretation_bias_weighting", True) or target not in ["eps_ionic_avg", "e_ij_max", "polarization_uC_cm2"]:
        return np.ones(len(train_idx), dtype=float), {"used": False}
    B, info = build_interpretation_bias_feature_frame(df, target, formula_col, args)
    if B.empty or not info.get("used", False):
        return np.ones(len(train_idx), dtype=float), info
    prior_col = f"interp_{target}_combined_high_magnitude_prior"
    if prior_col not in B.columns:
        return np.ones(len(train_idx), dtype=float), {**info, "weighting_used": False}
    s = B.iloc[train_idx][prior_col].values.astype(float)
    if np.nanmax(s) - np.nanmin(s) < 1e-12:
        return np.ones(len(train_idx), dtype=float), {**info, "weighting_used": False}
    # Convert prior score into a smooth 1..(1+strength) multiplier.
    q10, q90 = np.nanquantile(s, [0.10, 0.90])
    z = (s - q10) / max(q90 - q10, 1e-9)
    z = np.clip(z, 0.0, 1.0)
    strength = float(getattr(args, "interpretation_bias_weight_strength", 0.75))
    mult = 1.0 + strength * z
    mult = mult / np.mean(mult)
    return mult.astype(float), {**info, "weighting_used": True, "strength": strength, "min_multiplier": float(mult.min()), "max_multiplier": float(mult.max())}




# ORIGINAL-SCALE AUXILIARY MODELS FOR HIGH-TAIL IONIC DIELECTRIC

def _safe_transform_prediction_to_target_space(y_pred_original: np.ndarray, target: str) -> np.ndarray:
    """Convert an original-scale prediction into the pipeline target-transform space."""
    y_pred_original = np.asarray(y_pred_original, dtype=float)
    if target in ["eps_total_avg", "eps_electronic_avg"]:
        y_pred_original = np.clip(y_pred_original, 1e-9, None)
    elif target == "eps_ionic_avg":
        y_pred_original = np.clip(y_pred_original, 0.0, None)
    elif target == "e_ij_max":
        y_pred_original = np.clip(y_pred_original, 0.0, None)
    elif target == "polarization_uC_cm2":
        y_pred_original = np.clip(y_pred_original, 0.0, None)
    return transform_target(y_pred_original, target)


def _ionic_original_tail_weights(y_original: np.ndarray, base_weight: Optional[np.ndarray] = None) -> np.ndarray:
    """Original-scale tail weights for eps_ionic_avg auxiliary regressors."""
    y = np.asarray(y_original, dtype=float)
    rank = pd.Series(y).rank(pct=True).values.astype(float)
    w = 1.0 + 4.0 * np.clip(rank - 0.55, 0, None) ** 2 / (0.45 ** 2)
    for q, mult in [(0.80, 1.35), (0.90, 1.75), (0.95, 2.20), (0.98, 2.80)]:
        try:
            w[y >= np.quantile(y, q)] *= mult
        except Exception:
            pass
    if base_weight is not None:
        w = w * np.asarray(base_weight, dtype=float)
    w = np.asarray(w, dtype=float)
    return (w / np.nanmean(w)).astype(float)


def add_original_scale_auxiliary_predictions(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    y_original_train: np.ndarray,
    target: str,
    seed: int,
    base_weight: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any], Dict[str, Any]]:
    """
    Add target-specific auxiliary models trained in a less-compressed original-scale
    target representation. For eps_ionic_avg, the standard log10 target can give
    acceptable transformed R2 while strongly underpredicting the original-scale
    high tail. These auxiliary models are trained on sqrt/log1p original values,
    then converted back into the pipeline transformed target space for normal
    pruning/stacking.
    """
    if target not in ["eps_ionic_avg", "eps_total_avg"]:
        return {}, {}, {"used": False}, {}

    y = np.asarray(y_original_train, dtype=float)
    y = np.clip(y, 0.0, None)
    w = _ionic_original_tail_weights(y, base_weight=base_weight)
    val_preds: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}
    models: Dict[str, Any] = {}
    info: Dict[str, Any] = {
        "used": True,
        "target": target,
        "strategy": "sqrt/log1p original-scale auxiliary models converted to the pipeline target-transform space",
        "models": [],
    }

    # sqrt target keeps more original-scale high-tail contrast than pure log10.
    y_sqrt = np.sqrt(y)
    y_log1p = np.log1p(y)
    aux_prefix = "ionic" if target == "eps_ionic_avg" else "total_dielectric"

    if LIGHTGBM_AVAILABLE:
        configs = [
            (f"{aux_prefix}_sqrt_lgbm_l2", y_sqrt, {
                "objective": "regression", "metric": "l1", "n_estimators": 1800,
                "learning_rate": 0.018, "num_leaves": 48, "max_depth": -1,
                "min_child_samples": 10, "subsample": 0.88, "colsample_bytree": 0.80,
                "reg_alpha": 0.15, "reg_lambda": 8.0, "random_state": seed + 11,
                "n_jobs": max(1, min(8, CPU_THREADS)), "verbose": -1,
            }),
            (f"{aux_prefix}_log1p_lgbm_huber", y_log1p, {
                "objective": "huber", "alpha": 0.85, "metric": "l1", "n_estimators": 1800,
                "learning_rate": 0.018, "num_leaves": 56, "max_depth": -1,
                "min_child_samples": 8, "subsample": 0.90, "colsample_bytree": 0.82,
                "reg_alpha": 0.10, "reg_lambda": 6.0, "random_state": seed + 12,
                "n_jobs": max(1, min(8, CPU_THREADS)), "verbose": -1,
            }),
        ]
        for name, yy, params in configs:
            try:
                mdl = lgb.LGBMRegressor(**params)
                mdl.fit(Xtr, yy, sample_weight=w)
                pv = mdl.predict(Xva)
                pt = mdl.predict(Xte)
                if "sqrt" in name:
                    pv_orig = np.square(np.clip(pv, 0.0, None))
                    pt_orig = np.square(np.clip(pt, 0.0, None))
                else:
                    pv_orig = np.expm1(pv)
                    pt_orig = np.expm1(pt)
                val_preds[name] = _safe_transform_prediction_to_target_space(pv_orig, target)
                test_preds[name] = _safe_transform_prediction_to_target_space(pt_orig, target)
                models[name] = mdl
                info["models"].append(name)
            except Exception as e:
                info.setdefault("errors", {})[name] = str(e)

    # ExtraTrees on sqrt target is often robust for non-smooth chemistry/tail rules.
    try:
        et = ExtraTreesRegressor(
            n_estimators=900, max_features=0.70, min_samples_leaf=2,
            min_samples_split=3, bootstrap=True, random_state=seed + 21,
            n_jobs=max(1, min(8, CPU_THREADS)),
        )
        et.fit(Xtr, y_sqrt, sample_weight=w)
        pv_orig = np.square(np.clip(et.predict(Xva), 0.0, None))
        pt_orig = np.square(np.clip(et.predict(Xte), 0.0, None))
        name = f"{aux_prefix}_sqrt_extra_trees"
        val_preds[name] = _safe_transform_prediction_to_target_space(pv_orig, target)
        test_preds[name] = _safe_transform_prediction_to_target_space(pt_orig, target)
        models[name] = et
        info["models"].append(name)
    except Exception as e:
        info.setdefault("errors", {})["ionic_sqrt_extra_trees"] = str(e)

    if not val_preds:
        info["used"] = False
    return val_preds, test_preds, info, models


def apply_ionic_component_consistency_correction(comp: pd.DataFrame, args: argparse.Namespace) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Correct exported ionic dielectric predictions using component consistency:
    eps_total = eps_electronic + eps_ionic.  The direct eps_ionic model often has
    good log-space ranking but underpredicts the original-scale high tail.  A
    residual estimate from the direct total model can recover some tail magnitude.
    This is applied only to exported priors/downstream features; original direct
    ionic metrics remain reported separately.
    """
    df = comp.copy()
    required = {"predicted_eps_ionic_avg", "predicted_eps_electronic_avg", "predicted_eps_total_avg_direct"}
    if not required.issubset(df.columns):
        return df, {"used": False, "reason": "missing required component predictions"}

    direct = pd.to_numeric(df["predicted_eps_ionic_avg"], errors="coerce").fillna(0.0).clip(lower=0.0).values
    elec = pd.to_numeric(df["predicted_eps_electronic_avg"], errors="coerce").fillna(0.0).clip(lower=0.0).values
    total = pd.to_numeric(df["predicted_eps_total_avg_direct"], errors="coerce").fillna(0.0).clip(lower=0.0).values
    residual = np.clip(total - elec, 0.0, None)

    # Smoothly increase residual contribution only for high predicted-residual candidates.
    log_res = np.log10(residual + DIELECTRIC_LOG_OFFSET)
    log_dir = np.log10(direct + DIELECTRIC_LOG_OFFSET)
    rank_res = pd.Series(log_res).rank(pct=True).values.astype(float)
    rank_dir = pd.Series(log_dir).rank(pct=True).values.astype(float)
    tail_rank = np.maximum(rank_res, rank_dir)
    # Stronger residual contribution: latest logs showed the direct ionic model
    # had a much too low median while the total-minus-electronic residual was
    # closer to the physical ionic scale.
    # useful ranking, but the total-minus-electronic residual is usually much
    # closer to the true ionic scale.  Use a high residual weight by default,
    # especially in the upper tail.
    base_w = float(getattr(args, "ionic_residual_base_weight", 0.72))
    tail_extra = float(getattr(args, "ionic_residual_tail_extra", 0.23))
    w_res = base_w + tail_extra / (1.0 + np.exp(-16.0 * (tail_rank - 0.74)))
    w_res = np.clip(w_res, 0.0, 0.96)
    # If the residual is smaller than the direct model, do not force a strong downward correction.
    w_res = np.where(residual < direct, np.minimum(w_res, 0.30), w_res)
    blend = (1.0 - w_res) * direct + w_res * residual
    blend = np.clip(blend, 0.0, None)

    # The training metrics are still reported from the direct model, but the
    # exported eps_i prior used by e_ij_max should not collapse when both the
    # residual estimate and high-response chemistry/symmetry scores indicate a
    # soft-lattice candidate.  This is deliberately small and gated to the top
    # residual/direct ranks to avoid inflating the bulk.
    if getattr(args, "ionic_export_tail_uplift", True):
        try:
            score_cols = [
                c for c in [
                    "driver_high_eps_ionic_score", "driver_ionic_softness_score",
                    "has_d0_cation", "oxide_d0_interaction", "nitride_d0_interaction",
                    "has_lone_pair_cation", "has_heavy_polarizable",
                ] if c in df.columns
            ]
            if score_cols:
                S = df[score_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).values
                if S.size:
                    # robust min-max by columns, then mean
                    lo = np.nanpercentile(S, 5, axis=0)
                    hi = np.nanpercentile(S, 95, axis=0)
                    Sn = np.clip((S - lo) / (hi - lo + 1e-9), 0.0, 1.0)
                    driver_gate = np.nanmean(Sn, axis=1)
                else:
                    driver_gate = np.zeros(len(df), dtype=float)
            else:
                driver_gate = np.zeros(len(df), dtype=float)
            residual_gate = 1.0 / (1.0 + np.exp(-18.0 * (tail_rank - 0.84)))
            positive_residual_gate = (residual >= direct).astype(float)
            max_lift = float(getattr(args, "ionic_export_tail_uplift_strength", 0.16))
            uplift = 1.0 + max_lift * residual_gate * (0.35 + 0.65 * driver_gate) * positive_residual_gate
            blend = np.clip(blend * uplift, 0.0, None)
        except Exception:
            pass

    df["predicted_eps_ionic_avg_direct"] = direct
    df["predicted_eps_ionic_avg_from_total_residual"] = residual
    df["predicted_eps_ionic_avg"] = blend
    df["log10_predicted_eps_ionic_avg"] = np.log10(blend + DIELECTRIC_LOG_OFFSET)
    info = {
        "used": True,
        "mean_residual_weight": float(np.mean(w_res)),
        "q90_residual_weight": float(np.quantile(w_res, 0.90)),
        "median_direct": float(np.median(direct)),
        "median_residual": float(np.median(residual)),
        "median_blend": float(np.median(blend)),
        "export_tail_uplift": bool(getattr(args, "ionic_export_tail_uplift", True)),
    }
    print(f"  ionic component-consistency correction applied: {info}", flush=True)
    return df, info


def apply_validation_tail_ratio_calibration(
    pred_val_t: np.ndarray,
    pred_test_t: np.ndarray,
    y_val_original: np.ndarray,
    target: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Original-scale multiplicative upper-tail calibration.

    This is deliberately different from the existing additive transformed-space
    bias.  The persistent failure in eps_i and e_ij_max is multiplicative tail
    compression: high samples are ranked reasonably but their magnitudes are too
    small.  We fit a guarded ratio on the validation tail, accept it only if it
    improves the validation original-scale tail without hurting global MAE, and
    then apply the same ratio to the predicted test tail.
    """
    info: Dict[str, Any] = {"used": False}
    if target not in ["eps_ionic_avg", "e_ij_max"] or not getattr(args, "tail_ratio_calibration", True):
        return pred_val_t, pred_test_t, info
    try:
        pv_orig = inverse_transform_target(pred_val_t, target)
        pt_orig = inverse_transform_target(pred_test_t, target)
        yv = np.asarray(y_val_original, dtype=float)
        q = 0.88 if target == "eps_ionic_avg" else 0.85
        strength = float(getattr(args, "tail_ratio_strength_ionic", 0.45)) if target == "eps_ionic_avg" else float(getattr(args, "tail_ratio_strength_piezo", 0.35))
        if len(yv) < 30 or strength <= 0:
            return pred_val_t, pred_test_t, info
        true_tail = yv >= np.quantile(yv, q)
        pred_tail_val = pv_orig >= np.quantile(pv_orig, q)
        # Use the true validation tail to estimate the magnitude compression;
        # apply to the predicted tail to avoid using test labels.
        fit_mask = true_tail & np.isfinite(pv_orig) & (pv_orig > 1e-12)
        if int(fit_mask.sum()) < 8:
            fit_mask = true_tail & np.isfinite(pv_orig) & (pv_orig > 1e-12)
        if int(fit_mask.sum()) < 8:
            return pred_val_t, pred_test_t, info
        ratios = np.clip(yv[fit_mask] / np.maximum(pv_orig[fit_mask], 1e-9), 0.25, 8.0)
        raw_ratio = float(np.nanmedian(ratios))
        factor = float(np.clip(raw_ratio ** strength, 0.85, 2.40 if target == "eps_ionic_avg" else 1.85))
        if not np.isfinite(factor) or factor <= 0:
            return pred_val_t, pred_test_t, info
        cand_val_orig = pv_orig.copy()
        cand_test_orig = pt_orig.copy()
        # Apply gradually above the predicted q threshold, not as a hard jump.
        val_thr = float(np.quantile(pv_orig, q))
        test_thr = float(np.quantile(pt_orig, q))
        val_gate = 1.0 / (1.0 + np.exp(-8.0 * (np.log1p(pv_orig) - np.log1p(val_thr))))
        test_gate = 1.0 / (1.0 + np.exp(-8.0 * (np.log1p(pt_orig) - np.log1p(test_thr))))
        cand_val_orig = pv_orig * (1.0 + (factor - 1.0) * val_gate)
        cand_test_orig = pt_orig * (1.0 + (factor - 1.0) * test_gate)
        cand_val_t = transform_target(cand_val_orig, target)
        cand_test_t = transform_target(cand_test_orig, target)

        base_global = float(mean_absolute_error(yv, pv_orig))
        cand_global = float(mean_absolute_error(yv, cand_val_orig))
        base_tail = float(mean_absolute_error(yv[true_tail], pv_orig[true_tail]))
        cand_tail = float(mean_absolute_error(yv[true_tail], cand_val_orig[true_tail]))
        base_bias = float(np.mean(pv_orig[true_tail] - yv[true_tail]))
        cand_bias = float(np.mean(cand_val_orig[true_tail] - yv[true_tail]))
        accept = (cand_tail <= base_tail * 0.985 or abs(cand_bias) <= abs(base_bias) * 0.90) and cand_global <= base_global * 1.035
        info = {
            "used": bool(accept), "attempted": True, "quantile": q,
            "raw_ratio": raw_ratio, "factor": factor, "strength": strength,
            "base_global_mae": base_global, "candidate_global_mae": cand_global,
            "base_tail_mae": base_tail, "candidate_tail_mae": cand_tail,
            "base_tail_bias": base_bias, "candidate_tail_bias": cand_bias,
            "n_tail_fit": int(fit_mask.sum()),
        }
        if accept:
            return cand_val_t, cand_test_t, info
        info["used"] = False
        return pred_val_t, pred_test_t, info
    except Exception as e:
        return pred_val_t, pred_test_t, {"used": False, "error": str(e)}



# ORIGINAL-SCALE HARD-TARGET ENSEMBLE SELECTION

def _hard_target_original_score(y_true_orig: np.ndarray, y_pred_orig: np.ndarray, target: str) -> Dict[str, float]:
    """Original-scale validation score for high-tail dominated targets."""
    y_true_orig = np.asarray(y_true_orig, dtype=float).reshape(-1)
    y_pred_orig = np.asarray(y_pred_orig, dtype=float).reshape(-1)
    m = np.isfinite(y_true_orig) & np.isfinite(y_pred_orig)
    y_true_orig = y_true_orig[m]
    y_pred_orig = y_pred_orig[m]
    if len(y_true_orig) < 5:
        return {"score": np.inf, "mae": np.inf, "rmse": np.inf, "tail_q90_mae": np.inf, "tail_q90_bias_abs": np.inf}
    mae = float(mean_absolute_error(y_true_orig, y_pred_orig))
    rmse = float(np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)))
    q = 0.90 if target in ["eps_ionic_avg", "eps_total_avg", "e_ij_max"] else 0.85
    mt = y_true_orig >= np.quantile(y_true_orig, q)
    if int(mt.sum()) >= 2:
        tail_mae = float(mean_absolute_error(y_true_orig[mt], y_pred_orig[mt]))
        tail_bias_abs = float(abs(np.mean(y_pred_orig[mt] - y_true_orig[mt])))
    else:
        tail_mae = mae
        tail_bias_abs = abs(float(np.mean(y_pred_orig - y_true_orig)))
    if target == "e_ij_max":
        score = 0.32 * mae + 0.18 * rmse + 0.36 * tail_mae + 0.14 * tail_bias_abs
    elif target in ["eps_ionic_avg", "eps_total_avg"]:
        score = 0.28 * mae + 0.18 * rmse + 0.38 * tail_mae + 0.16 * tail_bias_abs
    else:
        score = 0.55 * mae + 0.25 * rmse + 0.20 * tail_mae
    return {"score": float(score), "mae": mae, "rmse": rmse, "tail_q90_mae": tail_mae, "tail_q90_bias_abs": tail_bias_abs}


def select_original_scale_hard_target_ensemble(
    preds_val_t: Dict[str, np.ndarray],
    preds_test_t: Dict[str, np.ndarray],
    base_val_t: np.ndarray,
    base_test_t: np.ndarray,
    y_val_original: np.ndarray,
    target: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Select hard-target ensembles by original physical units, not only log-space.

    Some targets can have acceptable transformed R2 but weak original-scale
    high-tail behavior. This selector evaluates the base stack, individual
    models, inverse-error top-k mixtures, and global+tail mixtures on the
    validation fold in original units.
    """
    if not getattr(args, "original_scale_ensemble_selection", True):
        return base_val_t, base_test_t, {"used": False, "reason": "disabled"}
    # Ionic is kept with the transformed-space stack plus guarded tail
    # corrections unless explicitly enabled.
    if target == "eps_ionic_avg" and not bool(getattr(args, "allow_original_scale_selector_for_ionic", False)):
        return base_val_t, base_test_t, {"used": False, "reason": "disabled_for_ionic"}
    # The more stable path is the transformed-space stack unless explicitly enabled.
    if target == "e_ij_max" and not bool(getattr(args, "allow_original_scale_selector_for_piezo", False)):
        return base_val_t, base_test_t, {"used": False, "reason": "disabled_for_piezo"}
    if target not in ["eps_total_avg", "e_ij_max"]:
        return base_val_t, base_test_t, {"used": False, "reason": "target_not_configured"}
    if not preds_val_t:
        return base_val_t, base_test_t, {"used": False, "reason": "no_predictions"}

    yv = np.asarray(y_val_original, dtype=float).reshape(-1)
    candidates: Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = {}
    candidates["base_stack_transformed"] = (np.asarray(base_val_t, dtype=float), np.asarray(base_test_t, dtype=float), {"type": "base"})

    single_scores = []
    for n, pv_t in preds_val_t.items():
        if n not in preds_test_t:
            continue
        try:
            pv_o = inverse_transform_target(pv_t, target)
            sc = _hard_target_original_score(yv, pv_o, target)
            single_scores.append((n, sc["score"], sc))
            # but held-out R2 collapsed.  Use singles only to construct diverse
            # top-k/blended ensembles; singles remain eligible for eps_total.
            if target != "e_ij_max":
                candidates[f"single::{n}"] = (np.asarray(pv_t, dtype=float), np.asarray(preds_test_t[n], dtype=float), {"type": "single", "model": n})
        except Exception:
            continue
    single_scores = sorted(single_scores, key=lambda z: z[1])

    for k in [2, 3, 4, 6, 8]:
        top = single_scores[:min(k, len(single_scores))]
        if len(top) < 2:
            continue
        names = [n for n, _, _ in top]
        losses = np.asarray([max(v, 1e-9) for _, v, _ in top], dtype=float)
        weights = 1.0 / losses
        weights = weights / weights.sum()
        pv = np.zeros_like(base_val_t, dtype=float)
        pt = np.zeros_like(base_test_t, dtype=float)
        for w, n in zip(weights, names):
            pv += float(w) * np.asarray(preds_val_t[n], dtype=float)
            pt += float(w) * np.asarray(preds_test_t[n], dtype=float)
        candidates[f"orig_inverse_top{k}"] = (pv, pt, {"type": "weighted_topk", "models": names, "weights": weights.tolist()})

    if len(single_scores) >= 2 and len(yv) >= 20:
        qtail = 0.90 if target in ["eps_ionic_avg", "eps_total_avg", "e_ij_max"] else 0.85
        mt = yv >= np.quantile(yv, qtail)
        tail_rows = []
        for n, _, _ in single_scores:
            try:
                pv_o = inverse_transform_target(preds_val_t[n], target)
                tmae = float(mean_absolute_error(yv[mt], pv_o[mt])) if int(mt.sum()) else np.inf
                tail_rows.append((n, tmae))
            except Exception:
                pass
        tail_rows = sorted(tail_rows, key=lambda z: z[1])
        if tail_rows:
            n_global = single_scores[0][0]
            n_tail = tail_rows[0][0]
            for tw in [0.35, 0.50, 0.65, 0.80]:
                pv = (1.0 - tw) * np.asarray(preds_val_t[n_global], dtype=float) + tw * np.asarray(preds_val_t[n_tail], dtype=float)
                pt = (1.0 - tw) * np.asarray(preds_test_t[n_global], dtype=float) + tw * np.asarray(preds_test_t[n_tail], dtype=float)
                candidates[f"global_tail_blend_{tw:.2f}"] = (pv, pt, {"type": "global_tail_blend", "global": n_global, "tail": n_tail, "tail_weight": tw})

    evaluated = []
    for name, (pv_t, pt_t, meta) in candidates.items():
        try:
            pv_o = inverse_transform_target(pv_t, target)
            sc = _hard_target_original_score(yv, pv_o, target)
            evaluated.append((name, sc["score"], sc, pv_t, pt_t, meta))
        except Exception:
            continue
    if not evaluated:
        return base_val_t, base_test_t, {"used": False, "reason": "all_candidates_failed"}
    evaluated = sorted(evaluated, key=lambda z: z[1])
    base_score = _hard_target_original_score(yv, inverse_transform_target(base_val_t, target), target)
    best_name, best_score, best_metrics, best_val_t, best_test_t, best_meta = evaluated[0]
    accept_tol = float(getattr(args, "original_scale_selector_accept_tol", 1.002))
    top_report = [{"name": n, **m} for n, _, m, _, _, _ in evaluated[:8]]
    # unstable model that degraded the held-out piezo regression.
    base_mae_t = float(mean_absolute_error(transform_target(yv, target), base_val_t))
    best_mae_t = float(mean_absolute_error(transform_target(yv, target), best_val_t))
    t_tol = float(getattr(args, "original_scale_selector_transformed_tol_piezo", 1.020 if target == "e_ij_max" else 1.050))
    if best_score <= base_score["score"] * accept_tol and best_mae_t <= base_mae_t * t_tol:
        return best_val_t, best_test_t, {
            "used": True,
            "selected": best_name,
            "base_score": base_score,
            "selected_score": best_metrics,
            "selected_meta": best_meta,
            "top_candidates": top_report,
        }
    return base_val_t, base_test_t, {
        "used": False,
        "reason": "base_not_beaten_or_transformed_guard",
        "base_transformed_mae": base_mae_t,
        "best_transformed_mae": best_mae_t,
        "transformed_tol": t_tol,
        "base_score": base_score,
        "best_candidate": {"name": best_name, **best_metrics, "meta": best_meta},
        "top_candidates": top_report,
    }



def apply_guarded_monotone_original_calibration(
    pred_val_t: np.ndarray,
    pred_test_t: np.ndarray,
    y_val_original: np.ndarray,
    target: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Leakage-safe validation monotone calibration in original units.

    The key failure mode for eps_ionic_avg and e_ij_max is reasonable
    transformed-space R2 but compressed original-scale high tails. A
    small isotonic map fitted only on the validation fold can correct monotone
    shrinkage without replacing the ensemble architecture. The calibrated
    prediction is blended with the base prediction and accepted only if
    validation original-scale tail/global metrics improve.
    """
    if target not in ["eps_ionic_avg", "e_ij_max"]:
        return pred_val_t, pred_test_t, {"used": False, "reason": "target_not_configured"}
    if not bool(getattr(args, "monotone_original_calibration", True)):
        return pred_val_t, pred_test_t, {"used": False, "reason": "disabled"}
    try:
        yv = np.asarray(y_val_original, dtype=float).reshape(-1)
        pv_base_t = np.asarray(pred_val_t, dtype=float).reshape(-1)
        pt_base_t = np.asarray(pred_test_t, dtype=float).reshape(-1)
        pv_base_o = inverse_transform_target(pv_base_t, target)
        pt_base_o = inverse_transform_target(pt_base_t, target)
        m = np.isfinite(yv) & np.isfinite(pv_base_o)
        if int(m.sum()) < 40:
            return pred_val_t, pred_test_t, {"used": False, "reason": "too_few_validation_points"}
        yv_m = yv[m]
        pv_m = pv_base_o[m]
        # Rank-tail weights: calibration should learn high-response expansion,
        # but not sacrifice the whole validation distribution.
        ranks = pd.Series(yv_m).rank(pct=True).values.astype(float)
        alpha = float(getattr(args, "monotone_tail_weight_alpha", 3.0 if target == "e_ij_max" else 2.5))
        sw = 1.0 + alpha * np.clip((ranks - 0.65) / 0.35, 0.0, 1.0) ** 2
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(pv_m, yv_m, sample_weight=sw)
        cal_val_o_full = iso.predict(pv_base_o)
        cal_test_o_full = iso.predict(pt_base_o)
        # Do not extrapolate beyond a controlled validation envelope.  This is
        # especially important for e_ij_max after q99 target clipping.
        hi = float(np.nanpercentile(yv_m, float(getattr(args, "monotone_clip_percentile", 99.2))))
        lo = float(max(0.0, np.nanpercentile(yv_m, 0.1)))
        cal_val_o_full = np.clip(cal_val_o_full, lo, hi)
        cal_test_o_full = np.clip(cal_test_o_full, lo, hi)

        base_score = _hard_target_original_score(yv, pv_base_o, target)
        base_t_mae = float(mean_absolute_error(transform_target(yv, target), pv_base_t))
        qtail = 0.90
        mt = yv >= np.quantile(yv, qtail)
        base_bias = float(np.mean(pv_base_o[mt] - yv[mt])) if np.any(mt) else 0.0
        strengths = [float(x) for x in getattr(args, "monotone_blend_grid", "0.20,0.35,0.50,0.65").split(",") if str(x).strip()]
        best = None
        rows = []
        for st in strengths:
            st = min(max(st, 0.0), 1.0)
            cand_val_o = (1.0 - st) * pv_base_o + st * cal_val_o_full
            cand_test_o = (1.0 - st) * pt_base_o + st * cal_test_o_full
            cand_val_t = transform_target(cand_val_o, target)
            cand_test_t = transform_target(cand_test_o, target)
            sc = _hard_target_original_score(yv, cand_val_o, target)
            cand_t_mae = float(mean_absolute_error(transform_target(yv, target), cand_val_t))
            cand_bias = float(np.mean(cand_val_o[mt] - yv[mt])) if np.any(mt) else 0.0
            row = {"strength": st, **sc, "transformed_mae": cand_t_mae, "tail_bias": cand_bias}
            rows.append(row)
            if best is None or sc["score"] < best[0]["score"]:
                best = (sc, cand_val_t, cand_test_t, cand_t_mae, cand_bias, st)
        if best is None:
            return pred_val_t, pred_test_t, {"used": False, "reason": "no_candidate"}
        best_sc, best_val_t, best_test_t, best_t_mae, best_bias, best_strength = best
        accept_tol = float(getattr(args, "monotone_accept_tol", 0.995))
        t_tol = float(getattr(args, "monotone_transformed_tol", 1.025 if target == "e_ij_max" else 1.018))
        bias_ok = abs(best_bias) <= max(abs(base_bias) * float(getattr(args, "monotone_bias_tol", 0.98)), 1e-12)
        score_ok = best_sc["score"] <= base_score["score"] * accept_tol
        tail_ok = best_sc["tail_q90_mae"] <= base_score["tail_q90_mae"] * float(getattr(args, "monotone_tail_mae_tol", 0.985))
        transformed_ok = best_t_mae <= base_t_mae * t_tol
        # Accept if original score improves and transformed-space fit is not
        # damaged, or if the high-tail MAE and bias both improve.
        if transformed_ok and (score_ok or (tail_ok and bias_ok)):
            return best_val_t, best_test_t, {
                "used": True,
                "target": target,
                "strength": best_strength,
                "base_score": base_score,
                "selected_score": best_sc,
                "base_transformed_mae": base_t_mae,
                "selected_transformed_mae": best_t_mae,
                "base_tail_bias": base_bias,
                "selected_tail_bias": best_bias,
                "candidate_rows": rows,
            }
        return pred_val_t, pred_test_t, {
            "used": False,
            "reason": "guard_rejected",
            "base_score": base_score,
            "best_score": best_sc,
            "base_transformed_mae": base_t_mae,
            "best_transformed_mae": best_t_mae,
            "base_tail_bias": base_bias,
            "best_tail_bias": best_bias,
            "candidate_rows": rows,
        }
    except Exception as e:
        return pred_val_t, pred_test_t, {"used": False, "error": str(e)}

def train_regression_suite(
    df_feat: pd.DataFrame,
    target: str,
    feature_cols: Sequence[str],
    formula_col: str,
    prefix: str,
    regime: str,
    args: argparse.Namespace,
    dirs: Dict[str, Path],
    seed: int,
    final_fit: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    df = df_feat.copy()
    feature_cols = list(dict.fromkeys([c for c in feature_cols if c in df.columns]))
    df = deduplicate_columns(df, f"{prefix}_{target}")
    aux_cols = [c for c in ["point_group_confidence", "point_group", "crystal_system", "true_point_group", "true_crystal_system"] if c in df.columns]
    df = df[feature_cols + [target, formula_col] + aux_cols].copy()
    globals()["_ACTIVE_REGRESSION_ARGS"] = args
    df = clean_target_dataframe(
        df,
        target,
        cap=(args.dielectric_cap if target.startswith("eps_") else None),
        cap_mode=(args.dielectric_cap_mode if target.startswith("eps_") else "none"),
        outlier_quantile=(args.dielectric_outlier_quantile if target.startswith("eps_") else (args.piezo_outlier_quantile if target == "e_ij_max" else args.ferro_outlier_quantile)),
    )

    status(f"Preparing regression {prefix}:{target}: {len(df)} samples")
    if len(df) < 30:
        return {"target": target, "skipped": True, "n": int(len(df))}, {}

    Xdf = df[feature_cols].copy()
    y_original = df[target].astype(float).values
    y_trans = transform_target(y_original, target)

    strata = make_strata(y_trans, bins=8)
    train_val_idx, test_idx = group_split_indices(df, y_trans, formula_col, args.test_size, seed, stratify=strata)
    tvdf = df.iloc[train_val_idx].reset_index(drop=True)
    tr_rel, va_rel = group_split_indices(tvdf, y_trans[train_val_idx], formula_col, args.val_size, seed + 1, stratify=strata[train_val_idx])
    train_idx = train_val_idx[tr_rel]
    val_idx = train_val_idx[va_rel]

    compression_recommendation: Dict[str, Any] = {"used": False, "reason": "disabled_in_streamlined_pipeline"}

    if target.startswith("eps_"):
        max_sel = args.max_features_dielectric
    elif target == "e_ij_max":
        max_sel = args.max_features_piezo
    elif target == "polar_bandgap_eV":
        max_sel = getattr(args, "max_features_polar_bandgap", args.max_features_small)
    elif regime == "small":
        max_sel = args.max_features_small
    else:
        max_sel = args.max_features_reg

    pre = FeatureFamilySelectorCompressor(
        target=target,
        prefix=prefix,
        args=args,
        name=f"{prefix}_{target}_compressor",
        max_selected=max_sel,
        random_state=seed,
        report_dir=dirs["metrics"],
    )
    Xtr = pre.fit_transform(Xdf.iloc[train_idx], y_trans[train_idx])
    Xva = pre.transform(Xdf.iloc[val_idx])
    Xte = pre.transform(Xdf.iloc[test_idx])

    sym_target_prior_info: Dict[str, Any] = {"used": False}
    sym_target_prior_scaler = None
    if getattr(args, "symmetry_target_priors", True) and target in ["e_ij_max"]:
        before_sym_prior_dim = Xtr.shape[1]
        Xtr, Xva, Xte, sym_target_prior_info, sym_target_prior_scaler = append_symmetry_target_prior_features(
            Xtr, Xva, Xte, df, train_idx, val_idx, test_idx, y_trans, y_original, target
        )
        if sym_target_prior_info.get("used"):
            print(
                f"  {prefix}:{target} added leakage-safe symmetry target-prior features: "
                f"{before_sym_prior_dim} -> {Xtr.shape[1]} dimensions | n={sym_target_prior_info.get('n_features')}",
                flush=True,
            )

    # selection/compression so expert-derived high-magnitude indicators cannot
    # be discarded by MI/F-score filtering.
    interpretation_bias_info: Dict[str, Any] = {"used": False}
    interpretation_bias_scaler = None
    if getattr(args, "interpretation_bias", True) and target in ["eps_ionic_avg", "polarization_uC_cm2", "e_ij_max", "polar_bandgap_eV"]:
        before_bias_dim = Xtr.shape[1]
        Xtr, Xva, Xte, interpretation_bias_info, interpretation_bias_scaler = append_interpretation_bias_priors(
            Xtr, Xva, Xte, df, train_idx, val_idx, test_idx, target, formula_col, args
        )
        if interpretation_bias_info.get("used"):
            print(
                f"  {prefix}:{target} added interpretation-bias priors: "
                f"{before_bias_dim} -> {Xtr.shape[1]} dimensions | n={interpretation_bias_info.get('n_features')}",
                flush=True,
            )

    hurdle_info: Dict[str, Any] = {"used": False}
    if target == "e_ij_max" and getattr(args, "piezo_hurdle_meta", True):
        before_dim = Xtr.shape[1]
        Xtr, Xva, Xte, hurdle_info = append_piezo_hurdle_meta_features(
            Xtr, Xva, Xte, y_original[train_idx], seed=seed + 909
        )
        print(
            f"  {prefix}:{target} added leakage-safe hurdle meta-features: "
            f"{before_dim} -> {Xtr.shape[1]} dimensions | {hurdle_info}",
            flush=True,
        )

    print(
        f"  {prefix}:{target} regression input dimension: {Xtr.shape[1]} features "
        f"(raw={len(feature_cols)}, selected={pre.reducer_info_['selected_dim']}, method={pre.reducer_info_['method']})",
        flush=True,
    )

    y_scaler = StandardScaler()
    ytr_s = y_scaler.fit_transform(y_trans[train_idx].reshape(-1, 1)).reshape(-1)
    yva_s = y_scaler.transform(y_trans[val_idx].reshape(-1, 1)).reshape(-1)

    conf = None
    if "point_group_confidence" in df.columns:
        conf = df.iloc[train_idx]["point_group_confidence"].values
    if target.startswith("eps_"):
        tail_alpha = args.tail_alpha_dielectric
    elif target == "e_ij_max":
        tail_alpha = args.tail_alpha_piezo
    elif target in ["polarization_uC_cm2", "polar_bandgap_eV", "energy_diff_eV_atom"]:
        tail_alpha = args.tail_alpha_ferro
    else:
        tail_alpha = args.tail_alpha
    wtr = make_tail_weights(y_trans[train_idx], tail_alpha=tail_alpha, confidence=conf)
    interpretation_weight_info: Dict[str, Any] = {"used": False}
    if getattr(args, "interpretation_bias_weighting", True) and target in ["eps_ionic_avg", "eps_total_avg", "polarization_uC_cm2", "e_ij_max"]:
        try:
            prior_mult, interpretation_weight_info = interpretation_prior_sample_weight_multiplier(
                df, train_idx, target, formula_col, args
            )
            if interpretation_weight_info.get("weighting_used"):
                wtr = wtr * prior_mult
                wtr = (wtr / np.mean(wtr)).astype(float)
                print(
                    f"  {prefix}:{target} applied interpretation-prior sample weighting: "
                    f"x[{interpretation_weight_info.get('min_multiplier'):.2f}, {interpretation_weight_info.get('max_multiplier'):.2f}]",
                    flush=True,
                )
        except Exception as e:
            interpretation_weight_info = {"used": False, "error": str(e)}
            print(f"  Warning: interpretation-prior weighting failed for {target}: {e}", flush=True)

    torch_members = 0
    torch_models: List[Any] = []
    preds_val_trans: Dict[str, np.ndarray] = {}
    preds_test_trans: Dict[str, np.ndarray] = {}

    # Classical models use the selected original feature-family matrix.
    Xtr_tree = Xtr
    Xva_tree = Xva
    Xte_tree = Xte
    tree_pre = None

    model_list = args.dielectric_classical_models if target.startswith("eps_") else args.reg_classical_models
    classical = make_regression_models(regime, seed + 2000, model_list)
    for name, model in classical.items():
        try:
            if LIGHTGBM_AVAILABLE and isinstance(model, lgb.LGBMRegressor):
                model.fit(
                    Xtr_tree, y_trans[train_idx],
                    eval_set=[(Xva_tree, y_trans[val_idx])],
                    callbacks=[lgb.early_stopping(100, verbose=False)],
                    sample_weight=wtr,
                )
            elif XGBOOST_AVAILABLE and isinstance(model, xgb.XGBRegressor):
                try:
                    model.fit(
                        Xtr_tree, y_trans[train_idx],
                        eval_set=[(Xva_tree, y_trans[val_idx])],
                        early_stopping_rounds=100,
                        verbose=False,
                        sample_weight=wtr,
                    )
                except Exception:
                    try:
                        model.fit(Xtr_tree, y_trans[train_idx], sample_weight=wtr)
                    except TypeError:
                        model.fit(Xtr_tree, y_trans[train_idx])
            elif CATBOOST_AVAILABLE and isinstance(model, CatBoostRegressor):
                try:
                    model.fit(
                        Xtr_tree, y_trans[train_idx],
                        eval_set=[(Xva_tree, y_trans[val_idx])],
                        early_stopping_rounds=80,
                        verbose=False,
                    )
                except Exception:
                    model.fit(Xtr_tree, y_trans[train_idx])
            else:
                try:
                    model.fit(Xtr_tree, y_trans[train_idx], sample_weight=wtr)
                except TypeError:
                    model.fit(Xtr_tree, y_trans[train_idx])
            preds_val_trans[name] = model.predict(Xva_tree)
            preds_test_trans[name] = model.predict(Xte_tree)
        except Exception as e:
            print(f"  Warning: classical model {name} failed for {target}: {e}", flush=True)

    # Original-scale auxiliary members for eps_ionic_avg. These are trained on
    # sqrt/log1p original units and converted back into transformed target space
    # before pruning/stacking.  They specifically address low original-scale R2
    # caused by high-tail underprediction.
    original_aux_info: Dict[str, Any] = {"used": False}
    if target in ["eps_ionic_avg", "eps_total_avg"] and getattr(args, "ionic_original_scale_aux", True) and not (target == "eps_total_avg" and "pre_for_ionic" in str(prefix)):
        try:
            va_aux, te_aux, original_aux_info, aux_models = add_original_scale_auxiliary_predictions(
                Xtr_tree, Xva_tree, Xte_tree, y_original[train_idx], target,
                seed + 7070, base_weight=wtr,
            )
            preds_val_trans.update(va_aux)
            preds_test_trans.update(te_aux)
            classical.update(aux_models)
            print(f"  {prefix}:{target} added original-scale auxiliary models: {original_aux_info}", flush=True)
        except Exception as e:
            original_aux_info = {"used": False, "error": str(e)}
            print(f"  Warning: original-scale auxiliary models failed for {target}: {e}", flush=True)

    # Target-driver tail experts.  The uploaded five-target analysis shows that
    # eps_ionic_avg, polarization, and e_ij_max errors are dominated by the
    # high-response tail.  These experts are fitted only on the training split
    # and exposed as additional validation/test predictions for stacking.
    tail_expert_info: Dict[str, Any] = {"used": False}
    if target in ["eps_ionic_avg", "eps_total_avg", "polarization_uC_cm2", "e_ij_max"] and not (target == "eps_total_avg" and "pre_for_ionic" in str(prefix)):
        try:
            va_tail, te_tail, tail_expert_info, tail_expert_models = add_driver_tail_expert_predictions(
                Xtr_tree, Xva_tree, Xte_tree, y_trans[train_idx], y_trans[val_idx],
                y_original[train_idx], target, seed + 4040, args,
            )
            preds_val_trans.update(va_tail)
            preds_test_trans.update(te_tail)
            classical.update(tail_expert_models)
            print(f"  {prefix}:{target} added driver-tail experts: {tail_expert_info}", flush=True)
        except Exception as e:
            print(f"  Warning: driver-tail experts failed for {target}: {e}", flush=True)

    # Keep the previous e_ij_max-specific experts as a second specialist layer.
    if target == "e_ij_max" and getattr(args, "piezo_tail_experts", True):
        try:
            va_tail2, te_tail2, tail_expert_info2, tail_expert_models2 = add_piezo_tail_expert_predictions(
                Xtr_tree, Xva_tree, Xte_tree, y_trans[train_idx], y_trans[val_idx],
                y_original[train_idx], seed + 5050, args,
            )
            preds_val_trans.update(va_tail2)
            preds_test_trans.update(te_tail2)
            classical.update(tail_expert_models2)
            tail_expert_info = {"driver_tail": tail_expert_info, "piezo_specialists": tail_expert_info2}
            print(f"  {prefix}:{target} added extra piezo specialists: {tail_expert_info2}", flush=True)
        except Exception as e:
            print(f"  Warning: piezo tail experts failed: {e}", flush=True)

    moe_info: Dict[str, Any] = {"used": False, "reason": "removed_in_streamlined_pipeline"}

    # architecture for regime-distributed targets.  It is trained on the same
    # mandatory-prior feature matrix used by the ordinary stack, but it predicts
    # through q75/q90/q95 gates and regime-specific regressors with isotonic
    # original-scale calibration.
    ordinal_moe_info: Dict[str, Any] = {"used": False}
    if getattr(args, "ordinal_regime_moe", True) and target in ["eps_ionic_avg", "polarization_uC_cm2", "e_ij_max"]:
        try:
            va_ord, te_ord, ordinal_moe_info, ordinal_models = add_ordinal_regime_moe_predictions(
                Xtr, Xva, Xte,
                y_trans[train_idx], y_trans[val_idx],
                y_original[train_idx], y_original[val_idx],
                wtr, target, seed + 8080,
            )
            preds_val_trans.update(va_ord)
            preds_test_trans.update(te_ord)
            classical.update(ordinal_models)
            print(f"  {prefix}:{target} added ordinal-regime calibrated MoE: {ordinal_moe_info}", flush=True)
        except Exception as e:
            ordinal_moe_info = {"used": False, "error": str(e)}
            print(f"  Warning: ordinal-regime calibrated MoE failed for {target}: {e}", flush=True)

    # Drop weak validation models before stacking; this prevents negative-R2 NN
    # members from degrading e_ij_max.
    preds_val_trans, preds_test_trans, model_pruning_info = prune_validation_models(
        preds_val_trans, preds_test_trans, y_trans[val_idx], target, min_keep=3
    )

    # Validation-based stacking ensemble. The stacker is fitted in transformed
    # target space using validation predictions from the neural and tree models.
    val_names = sorted(list(preds_val_trans.keys()))
    stacker = None
    residual_calibrator = None
    try:
        if target == "e_ij_max":
            stacker = PositiveStackingEnsemble().fit(preds_val_trans, y_trans[val_idx])
        else:
            stacker = StackingEnsemble().fit(preds_val_trans, y_trans[val_idx])
        pred_val_t = stacker.predict(preds_val_trans)
        pred_test_t = stacker.predict(preds_test_trans)
        weights_dict = stacker.weights()

        # Guard against validation overfitting in the stacker.  This is important
        # for small/skewed targets such as polarization and e_ij_max, where a
        # validation-fitted meta-model can occasionally be worse than the best
        # individual tree/tail expert.  If stacking does not beat the best member
        # by a small margin, use an inverse-MAE weighted average of the top models.
        single_rows = []
        for _n, _pv in preds_val_trans.items():
            _mae = float(mean_absolute_error(y_trans[val_idx], _pv))
            single_rows.append((_n, _mae))
        if single_rows:
            single_rows = sorted(single_rows, key=lambda z: z[1])
            best_single_mae = single_rows[0][1]
            stack_mae = float(mean_absolute_error(y_trans[val_idx], pred_val_t))
            if stack_mae > best_single_mae * getattr(args, "stacking_fallback_tol", 1.015):
                top_names = [n for n, _ in single_rows[:max(1, min(getattr(args, "stacking_fallback_topk", 4), len(single_rows)))]]
                top_losses = np.asarray([dict(single_rows)[n] for n in top_names], dtype=float)
                inv = 1.0 / np.maximum(top_losses, 1e-8)
                ww = inv / inv.sum()
                pred_val_t = np.zeros(len(val_idx), dtype=float)
                pred_test_t = np.zeros(len(test_idx), dtype=float)
                for _w, _n in zip(ww, top_names):
                    pred_val_t += _w * preds_val_trans[_n]
                    pred_test_t += _w * preds_test_trans[_n]
                weights_dict = {_n: float(_w) for _n, _w in zip(top_names, ww)}
                stacker = None
                print(f"  {prefix}:{target} stacker fallback used: stack_MAE={stack_mae:.4f}, best_single_MAE={best_single_mae:.4f}, kept={top_names}", flush=True)
    except Exception as e:
        print(f"  Warning: stacking failed for {target}: {e}. Falling back to inverse-MAE ensemble.", flush=True)
        val_losses = []
        for name in val_names:
            val_losses.append(mean_absolute_error(y_trans[val_idx], preds_val_trans[name]))
        inv = 1.0 / np.maximum(np.asarray(val_losses), 1e-8)
        weights = (inv / inv.sum()).tolist()
        pred_val_t = np.zeros(len(val_idx), dtype=float)
        pred_test_t = np.zeros(len(test_idx), dtype=float)
        for w, name in zip(weights, val_names):
            pred_val_t += w * preds_val_trans[name]
            pred_test_t += w * preds_test_trans[name]
        weights_dict = {n: float(w) for n, w in zip(val_names, weights)}

    # final model is no longer selected only by transformed-space MAE, which was
    # masking high-tail collapse in eps_i and e_ij_max.
    original_scale_selector_info: Dict[str, Any] = {"used": False}
    if target in ["eps_ionic_avg", "eps_total_avg", "e_ij_max"] and not (target == "eps_total_avg" and "pre_for_ionic" in str(prefix)):
        try:
            before_orig_score = _hard_target_original_score(y_original[val_idx], inverse_transform_target(pred_val_t, target), target)
            pred_val_t, pred_test_t, original_scale_selector_info = select_original_scale_hard_target_ensemble(
                preds_val_trans, preds_test_trans, pred_val_t, pred_test_t, y_original[val_idx], target, args
            )
            after_orig_score = _hard_target_original_score(y_original[val_idx], inverse_transform_target(pred_val_t, target), target)
            if original_scale_selector_info.get("used"):
                print(
                    f"  {prefix}:{target} original-scale ensemble selected {original_scale_selector_info.get('selected')}: "
                    f"score {before_orig_score.get('score'):.4f} -> {after_orig_score.get('score'):.4f}; "
                    f"tail90_MAE {before_orig_score.get('tail_q90_mae'):.4f} -> {after_orig_score.get('tail_q90_mae'):.4f}",
                    flush=True,
                )
        except Exception as e:
            original_scale_selector_info = {"used": False, "error": str(e)}
            print(f"  Warning: original-scale ensemble selection failed for {target}: {e}", flush=True)

    # correction because it explicitly learns whether a sample belongs to the
    # high-response regime, then lets a small positive meta-model raise the
    # predicted transformed value only when the tail classifiers support it.
    tail_gate_info: Dict[str, Any] = {"used": False}
    tail_gate_calibrator = None
    if getattr(args, "tail_gate_calibration", True) and target in ["e_ij_max", "eps_ionic_avg"]:
        try:
            qset = (0.70, 0.80, 0.90, 0.95) if target == "e_ij_max" else (0.75, 0.85, 0.92, 0.97)
            tail_gate_calibrator = TailGateMetaCalibrator(
                target=target,
                quantiles=qset,
                min_pos=getattr(args, "tail_gate_min_pos", 18),
                random_state=seed + 8080,
            ).fit(
                Xtr, y_original[train_idx], y_trans[train_idx],
                Xva, pred_val_t, y_trans[val_idx],
            )
            if tail_gate_calibrator.fitted_:
                candidate_val_t = tail_gate_calibrator.predict(Xva, pred_val_t)
                base_mae = float(mean_absolute_error(y_trans[val_idx], pred_val_t))
                cand_mae = float(mean_absolute_error(y_trans[val_idx], candidate_val_t))
                tol = getattr(args, "tail_gate_accept_tol", 1.010)

                # also when it reduces original-scale high-tail error/bias without
                # hurting bulk MAE much.  This targets the repeated failure mode
                # in the logs: q80/q90 samples are systematically underpredicted.
                yv_orig = y_original[val_idx]
                base_orig = inverse_transform_target(pred_val_t, target)
                cand_orig = inverse_transform_target(candidate_val_t, target)
                qtail = float(getattr(args, "tail_gate_accept_quantile", 0.90))
                m_tail = yv_orig >= np.quantile(yv_orig, qtail) if len(yv_orig) >= 20 else np.ones(len(yv_orig), dtype=bool)
                base_orig_mae = float(mean_absolute_error(yv_orig, base_orig))
                cand_orig_mae = float(mean_absolute_error(yv_orig, cand_orig))
                base_tail_mae = float(mean_absolute_error(yv_orig[m_tail], base_orig[m_tail])) if np.any(m_tail) else base_orig_mae
                cand_tail_mae = float(mean_absolute_error(yv_orig[m_tail], cand_orig[m_tail])) if np.any(m_tail) else cand_orig_mae
                base_tail_bias = float(np.mean(base_orig[m_tail] - yv_orig[m_tail])) if np.any(m_tail) else 0.0
                cand_tail_bias = float(np.mean(cand_orig[m_tail] - yv_orig[m_tail])) if np.any(m_tail) else 0.0
                improves_tail = (cand_tail_mae <= base_tail_mae * getattr(args, "tail_gate_tail_mae_tol", 0.985)) and (cand_orig_mae <= base_orig_mae * getattr(args, "tail_gate_global_orig_tol", 1.030))
                improves_bias = abs(cand_tail_bias) <= abs(base_tail_bias) * getattr(args, "tail_gate_tail_bias_tol", 0.970) and (cand_orig_mae <= base_orig_mae * getattr(args, "tail_gate_global_orig_tol", 1.030))
                # For active hard targets, require either tail MAE/bias improvement,
                # or a global gain that does not worsen the original-scale tail.
                global_gain = cand_mae <= base_mae * tol
                tail_not_worse = cand_tail_mae <= base_tail_mae * 1.005 and abs(cand_tail_bias) <= max(abs(base_tail_bias) * 1.05, 1e-12)
                improves_global = global_gain and tail_not_worse and (cand_orig_mae <= base_orig_mae * getattr(args, "tail_gate_global_orig_tol", 1.030))
                if improves_global or improves_tail or improves_bias:
                    pred_val_t = candidate_val_t
                    pred_test_t = tail_gate_calibrator.predict(Xte, pred_test_t)
                    tail_gate_info = tail_gate_calibrator.info()
                    tail_gate_info.update({
                        "accepted": True,
                        "accept_reason": "global" if improves_global else ("tail_mae" if improves_tail else "tail_bias"),
                        "base_original_mae": base_orig_mae,
                        "candidate_original_mae": cand_orig_mae,
                        "base_tail_mae": base_tail_mae,
                        "candidate_tail_mae": cand_tail_mae,
                        "base_tail_bias": base_tail_bias,
                        "candidate_tail_bias": cand_tail_bias,
                    })
                    print(f"  {prefix}:{target} tail-gate calibration accepted ({tail_gate_info['accept_reason']}): val_MAE {base_mae:.4f} -> {cand_mae:.4f}; tail_MAE {base_tail_mae:.4f} -> {cand_tail_mae:.4f}", flush=True)
                else:
                    tail_gate_info = tail_gate_calibrator.info()
                    tail_gate_info.update({
                        "accepted": False,
                        "base_original_mae": base_orig_mae,
                        "candidate_original_mae": cand_orig_mae,
                        "base_tail_mae": base_tail_mae,
                        "candidate_tail_mae": cand_tail_mae,
                        "base_tail_bias": base_tail_bias,
                        "candidate_tail_bias": cand_tail_bias,
                    })
                    tail_gate_calibrator = None
                    print(f"  {prefix}:{target} tail-gate calibration rejected: val_MAE {base_mae:.4f} -> {cand_mae:.4f}; tail_MAE {base_tail_mae:.4f} -> {cand_tail_mae:.4f}", flush=True)
        except Exception as e:
            tail_gate_info = {"used": False, "error": str(e)}
            tail_gate_calibrator = None
            print(f"  Warning: tail-gate calibration failed for {target}: {e}", flush=True)

    # hard targets.  This addresses magnitude compression in original units and
    # is accepted only if validation high-tail error/bias improves.
    tail_ratio_info: Dict[str, Any] = {"used": False}
    if target in ["eps_ionic_avg", "e_ij_max"]:
        pred_val_t, pred_test_t, tail_ratio_info = apply_validation_tail_ratio_calibration(
            pred_val_t, pred_test_t, y_original[val_idx], target, args
        )
        if tail_ratio_info.get("attempted"):
            print(
                f"  {prefix}:{target} tail-ratio calibration "
                f"{'accepted' if tail_ratio_info.get('used') else 'rejected'}: "
                f"tail_MAE {tail_ratio_info.get('base_tail_mae'):.4f} -> {tail_ratio_info.get('candidate_tail_mae'):.4f}; "
                f"factor={tail_ratio_info.get('factor'):.3f}",
                flush=True,
            )

    monotone_calibration_info: Dict[str, Any] = {"used": False}
    if target in ["eps_ionic_avg", "e_ij_max"]:
        pred_val_t, pred_test_t, monotone_calibration_info = apply_guarded_monotone_original_calibration(
            pred_val_t, pred_test_t, y_original[val_idx], target, args
        )
        if monotone_calibration_info.get("used"):
            print(
                f"  {prefix}:{target} monotone original-scale calibration accepted: "
                f"strength={monotone_calibration_info.get('strength')}; "
                f"tail90_MAE {monotone_calibration_info.get('base_score', {}).get('tail_q90_mae'):.4f} -> "
                f"{monotone_calibration_info.get('selected_score', {}).get('tail_q90_mae'):.4f}",
                flush=True,
            )
        elif monotone_calibration_info.get("reason") not in ["target_not_configured", "disabled"]:
            print(f"  {prefix}:{target} monotone original-scale calibration rejected: {monotone_calibration_info.get('reason', monotone_calibration_info)}", flush=True)

    residual_used = False
    residual_calibrator = None

    # Mild upper-tail bias correction as a final safeguard.  Unlike the previous
    # this target-specific because eps_i and e_ij_max are persistently
    # underpredicted in the q90 tail, while polarization/bandgap should remain
    try:
        yv = y_trans[val_idx]
        if target == "eps_ionic_avg":
            q_bias = float(getattr(args, "tail_bias_quantile_ionic", 0.85))
            strength = float(getattr(args, "tail_bias_strength_ionic", getattr(args, "tail_bias_strength", 0.25)))
        elif target == "e_ij_max":
            q_bias = float(getattr(args, "tail_bias_quantile_piezo", 0.85))
            strength = float(getattr(args, "tail_bias_strength_piezo", getattr(args, "tail_bias_strength", 0.25)))
        else:
            q_bias = 0.80
            strength = float(getattr(args, "tail_bias_strength", 0.14))
        tail_mask = yv >= np.quantile(yv, q_bias)
        if int(tail_mask.sum()) >= 8 and strength > 0:
            tail_bias = float(np.mean(yv[tail_mask] - pred_val_t[tail_mask]))
            high_pred = pred_test_t >= np.quantile(pred_test_t, q_bias)
            pred_test_t = pred_test_t.copy()
            pred_test_t[high_pred] += strength * tail_bias
    except Exception:
        pass

    pred_test = inverse_transform_target(pred_test_t, target)
    metrics = eval_reg(y_original[test_idx], pred_test, y_trans[test_idx], pred_test_t)
    metrics.update({
        "target": target,
        "prefix": prefix,
        "n_after_cleaning": int(len(df)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_features_raw": int(len(feature_cols)),
        "n_features_selected_before_reduction": int(pre.reducer_info_["selected_dim"]),
        "n_features_final_reduced": int(pre.reducer_info_["final_dim"]),
        "reduction_method_used": pre.reducer_info_["method"],
        "torch_models": 0,
        "classical_models": list(classical.keys()),
        "ensemble_model_names": val_names,
        "ensemble_weights": make_json_safe(weights_dict),
        "residual_correction_used": bool(residual_used),
        "piezo_hurdle_meta_features": make_json_safe(hurdle_info),
        "piezo_tail_experts": make_json_safe(tail_expert_info),
        "three_stage_tail_moe": make_json_safe(moe_info),
        "ordinal_regime_moe": make_json_safe(ordinal_moe_info),
        "symmetry_target_priors": make_json_safe(sym_target_prior_info),
        "interpretation_bias_priors": make_json_safe(interpretation_bias_info),
        "interpretation_bias_weighting": make_json_safe(interpretation_weight_info),
        "tail_gate_calibration": make_json_safe(tail_gate_info),
        "tail_ratio_calibration": make_json_safe(tail_ratio_info),
        "monotone_original_calibration": make_json_safe(monotone_calibration_info),
        "model_pruning": make_json_safe(model_pruning_info),
        "original_scale_ensemble_selection": make_json_safe(original_scale_selector_info),
        "target_transform": {
            "eps_total_avg": "log10",
            "eps_electronic_avg": "log10",
            "eps_ionic_avg": "log10(y+1e-3)",
            "e_ij_max": "log10(y+1e-3)",
            "polarization_uC_cm2": "log10(y+1)",
            "polar_bandgap_eV": "identity",
            "energy_diff_eV_atom": "signed_log1p",
        }.get(target, "identity"),
        "compression_recommendation": make_json_safe(compression_recommendation),
    })

    pred_df = pd.DataFrame({
        "y_true_original": y_original[test_idx],
        "y_pred_original": pred_test,
        "y_true_transformed": y_trans[test_idx],
        "y_pred_transformed": pred_test_t,
    })
    pred_df.to_csv(dirs["metrics"] / f"{prefix}_{target}_predictions.csv", index=False)
    save_json(metrics, dirs["metrics"] / f"{prefix}_{target}_metrics.json")
    fig_prefix = dirs["figures"] / f"{prefix}_{target}"
    plot_parity(y_original[test_idx], pred_test, fig_prefix.with_name(fig_prefix.name + "_parity.png"), f"{prefix}: {target}", target)
    plot_residual_vs_true(y_original[test_idx], pred_test, fig_prefix.with_name(fig_prefix.name + "_residual_vs_true.png"), f"{prefix}: {target}", target)
    plot_prediction_distribution(y_original[test_idx], pred_test, fig_prefix.with_name(fig_prefix.name + "_distribution.png"), f"{prefix}: {target}", target)
    plot_range_mae(y_original[test_idx], pred_test, fig_prefix.with_name(fig_prefix.name + "_range_mae.png"), f"{prefix}: {target}", target)

    suite = {
        "preprocessor": pre,
        "tree_preprocessor": tree_pre,
        "sym_target_prior_scaler": sym_target_prior_scaler,
        "sym_target_prior_info": sym_target_prior_info,
        "interpretation_bias_scaler": interpretation_bias_scaler,
        "interpretation_bias_info": interpretation_bias_info,
        "formula_col": formula_col,
        "args_runtime": args,
        "y_scaler": y_scaler,
        "torch_models": torch_models,
        "classical_models": classical,
        "feature_cols": feature_cols,
        "target": target,
        "target_transform": metrics["target_transform"],
        "ensemble_model_names": val_names,
        "ensemble_weights": weights_dict,
        "stacker": stacker,
        "residual_calibrator": residual_calibrator,
        "tail_gate_calibrator": tail_gate_calibrator,
        "hurdle_info": hurdle_info,
        "tail_expert_info": tail_expert_info,
        "three_stage_tail_moe_info": moe_info,
        "ordinal_regime_moe_info": ordinal_moe_info,
        "model_pruning_info": model_pruning_info,
        "original_scale_selector_info": original_scale_selector_info,
        "metrics": metrics,
    }
    # Do not serialize live runtime objects such as argparse.Namespace or runtime models.
    joblib.dump({k: v for k, v in suite.items() if k not in ["torch_models", "args_runtime"]}, dirs["models"] / f"{prefix}_{target}_metadata.joblib", compress=3)

    print(pd.DataFrame([metrics]))
    return metrics, suite


# CROSS-STAGE FEATURE MERGING

def add_predicted_symmetry_to_df(target: pd.DataFrame, shared: pd.DataFrame, id_col: str, formula_col: str) -> pd.DataFrame:
    target = target.copy()
    shared = shared.copy()
    pred_cols = [c for c in shared.columns if c.startswith(("pg_prob_", "pg_prior_", "crystal_sys_prob_", "functional_cluster_prob_", "functional_prob_", "functional_pred_"))]
    pred_cols += [
        c for c in [
            "material_id", "formula", "point_group_confidence", "point_group_margin_top1_top2",
            "crystal_system_confidence", "functional_cluster_confidence_hybrid"
        ] if c in shared.columns
    ]
    pred_cols = list(dict.fromkeys(pred_cols))

    if id_col in target.columns and "material_id" in shared.columns:
        target = target.merge(shared[pred_cols].drop_duplicates("material_id"), left_on=id_col, right_on="material_id", how="left", suffixes=("", "_sym"))
        target = target.drop(columns=["material_id_sym"], errors="ignore")

    num_cols = [c for c in pred_cols if c not in ["material_id", "formula"] and c in shared.columns and pd.api.types.is_numeric_dtype(shared[c])]
    if formula_col in target.columns and "formula" in shared.columns and num_cols:
        avg = shared.groupby("formula")[num_cols].mean().reset_index().rename(columns={"formula": formula_col})
        target = target.merge(avg, on=formula_col, how="left", suffixes=("", "_formula"))
        for c in num_cols:
            fc = f"{c}_formula"
            if fc in target.columns:
                if c not in target.columns:
                    target[c] = np.nan
                target[c] = target[c].fillna(target[fc])
                target = target.drop(columns=[fc], errors="ignore")
    for c in num_cols:
        if c in target.columns:
            target[c] = target[c].fillna(shared[c].median())
    return target


def add_dielectric_component_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add safe dielectric prior features.

    This function intentionally never assumes that ``predicted_eps_total_avg``
    already exists. During component training the electronic and ionic models are
    fitted before the total dielectric export is created. In that intermediate
    state we construct a temporary component-sum total whenever electronic and
    ionic predictions are both available. This fixes the previous KeyError while
    preserving the physically meaningful component representation.
    """
    df = df.copy()

    # Make sure prediction columns are numeric when present.
    for c in [
        "predicted_eps_electronic_avg", "predicted_eps_ionic_avg",
        "predicted_eps_total_avg", "predicted_eps_total_avg_direct",
        "predicted_eps_total_avg_pre_for_ionic",
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # If total is not available yet but both components are, use the component sum.
    if (
        "predicted_eps_total_avg" not in df.columns
        and "predicted_eps_electronic_avg" in df.columns
        and "predicted_eps_ionic_avg" in df.columns
    ):
        df["predicted_eps_total_avg"] = (
            df["predicted_eps_electronic_avg"].fillna(0.0).clip(lower=0.0)
            + df["predicted_eps_ionic_avg"].fillna(0.0).clip(lower=0.0)
        )

    for c in ["predicted_eps_electronic_avg", "predicted_eps_ionic_avg", "predicted_eps_total_avg"]:
        if c in df.columns:
            df[f"log10_{c}"] = np.log10(np.clip(df[c].astype(float).values, 1e-9, None))

    for c in ["predicted_eps_total_avg_direct", "predicted_eps_total_avg_pre_for_ionic"]:
        if c in df.columns:
            df[f"log10_{c}"] = np.log10(np.clip(df[c].astype(float).values, 1e-9, None))
            if "predicted_eps_electronic_avg" in df.columns:
                res = np.clip(df[c].astype(float).values - df["predicted_eps_electronic_avg"].astype(float).fillna(0.0).values, 0.0, None)
                cname = c.replace("predicted_eps_total_avg", "predicted_eps_ionic_residual")
                df[cname] = res
                df[f"log10_{cname}"] = np.log10(res + DIELECTRIC_LOG_OFFSET)
                df[f"{cname}_to_elec"] = res / (df["predicted_eps_electronic_avg"].astype(float).values + 1e-9)

    # Fractions and ratios are only created when both components are present.
    if "predicted_eps_electronic_avg" in df.columns and "predicted_eps_ionic_avg" in df.columns:
        if "predicted_eps_total_avg" in df.columns:
            denom = df["predicted_eps_total_avg"].astype(float).values + 1e-9
        else:
            denom = (
                df["predicted_eps_electronic_avg"].astype(float).fillna(0.0).values
                + df["predicted_eps_ionic_avg"].astype(float).fillna(0.0).values
                + 1e-9
            )
        df["predicted_dielectric_elec_frac"] = df["predicted_eps_electronic_avg"].astype(float).values / denom
        df["predicted_dielectric_ionic_frac"] = df["predicted_eps_ionic_avg"].astype(float).values / denom
        df["predicted_dielectric_ionic_to_elec"] = (
            df["predicted_eps_ionic_avg"].astype(float).values
            / (df["predicted_eps_electronic_avg"].astype(float).values + 1e-9)
        )

    if "point_group_confidence" in df.columns:
        if "predicted_eps_total_avg" in df.columns:
            df["confidence_weighted_dielectric"] = df["predicted_eps_total_avg"] * df["point_group_confidence"]
        if "predicted_eps_electronic_avg" in df.columns:
            df["confidence_weighted_eps_electronic"] = df["predicted_eps_electronic_avg"] * df["point_group_confidence"]

    # analysis show that eps_i and e_ij_max are strongly related, but simple
    # stacking tends to underpredict the upper tail.  These descriptors expose
    # nonlinear ionic-response and high-response chemistry interactions as
    # ordinary tree features instead of hiding them inside the generic selector.
    if "predicted_eps_ionic_avg" in df.columns:
        ei = pd.to_numeric(df["predicted_eps_ionic_avg"], errors="coerce").fillna(0.0).clip(lower=0.0).values.astype(float)
        log_ei = np.log10(ei + DIELECTRIC_LOG_OFFSET)
        df["piezo_coupled_log_eps_i"] = log_ei
        df["piezo_coupled_log_eps_i_sq"] = log_ei ** 2
        df["piezo_coupled_sqrt_eps_i"] = np.sqrt(ei)
        df["piezo_coupled_eps_i_tail_gate"] = 1.0 / (1.0 + np.exp(-5.0 * (log_ei - np.nanmedian(log_ei))))
        for gate_col in [
            "driver_high_eij_score", "driver_high_eps_ionic_score", "driver_ionic_softness_score",
            "driver_polar_softness_score", "pg_prior_piezoelectric_allowed",
            "functional_prob_piezoelectric_allowed", "point_group_confidence",
            "d0_cation_fraction", "lone_pair_cation_fraction", "oxide_d0_interaction",
            "nitride_d0_interaction", "oxide_lone_pair_interaction",
        ]:
            if gate_col in df.columns:
                g = pd.to_numeric(df[gate_col], errors="coerce").fillna(0.0).values.astype(float)
                safe = gate_col.replace(" ", "_").replace("/", "_")
                df[f"piezo_coupled_log_eps_i_x_{safe}"] = log_ei * g
                df[f"piezo_coupled_tail_eps_i_x_{safe}"] = df["piezo_coupled_eps_i_tail_gate"].values * g

    # Functional/symmetry interactions. These help piezo/ferro models use only the
    # stable electronic dielectric prior when electronic_only=True, while dielectric
    # component models can still use total/component priors internally.
    for t in ["piezoelectric_allowed", "pyroelectric_allowed", "pockels_allowed", "shg_allowed", "optical_activity_allowed"]:
        pc = f"pg_prior_{t}"
        if pc in df.columns:
            if "predicted_eps_total_avg" in df.columns:
                df[f"dielectric_total_x_{pc}"] = df["predicted_eps_total_avg"] * df[pc]
            if "predicted_eps_electronic_avg" in df.columns:
                df[f"dielectric_electronic_x_{pc}"] = df["predicted_eps_electronic_avg"] * df[pc]
                df[f"log_eps_electronic_x_{pc}"] = np.log10(np.clip(df["predicted_eps_electronic_avg"], 1e-9, None)) * df[pc]

    return df.replace([np.inf, -np.inf], np.nan)


def merge_dielectric_predictions(
    target: pd.DataFrame,
    diel_pred: Optional[pd.DataFrame],
    id_col: str,
    formula_col: str,
    electronic_only: bool = False,
) -> pd.DataFrame:
    """Merge predicted dielectric priors into a target dataframe.

    electronic_only=True is used for piezoelectric and ferroelectric regressions.
    This prevents predicted ionic/total dielectric constants from becoming shortcut
    features for downstream functional targets, while still passing the more
    stable electronic dielectric baseline.
    """
    target = target.copy()
    if diel_pred is None or len(diel_pred) == 0:
        return target

    if electronic_only:
        keep_value_cols = ["predicted_eps_electronic_avg"]
    else:
        keep_value_cols = [
            "predicted_eps_total_avg",
            "predicted_eps_electronic_avg",
            "predicted_eps_ionic_avg",
        ]
    pred_cols = ["material_id", "formula"] + keep_value_cols
    pred_cols = [c for c in pred_cols if c in diel_pred.columns]

    if id_col in target.columns and "material_id" in diel_pred.columns:
        target = target.merge(diel_pred[pred_cols].drop_duplicates("material_id"), left_on=id_col, right_on="material_id", how="left", suffixes=("", "_diel"))
        target = target.drop(columns=["material_id_diel", "formula_diel"], errors="ignore")

    val_cols = [c for c in pred_cols if c not in ["material_id", "formula"]]
    if formula_col in target.columns and "formula" in diel_pred.columns and val_cols:
        avg = diel_pred.groupby("formula")[val_cols].mean().reset_index().rename(columns={"formula": formula_col})
        target = target.merge(avg, on=formula_col, how="left", suffixes=("", "_formula"))
        for c in val_cols:
            fc = f"{c}_formula"
            if fc in target.columns:
                if c not in target.columns:
                    target[c] = np.nan
                target[c] = target[c].fillna(target[fc])
                target = target.drop(columns=[fc], errors="ignore")

    for c in val_cols:
        if c in target.columns:
            target[c] = target[c].fillna(diel_pred[c].median())

    target = add_dielectric_component_features(target)

    if electronic_only:
        # Strict downstream schema: keep electronic dielectric features only.
        drop_cols = [c for c in target.columns if (
            c.startswith("predicted_eps_ionic")
            or c.startswith("predicted_eps_total")
            or c.startswith("log10_predicted_eps_ionic")
            or c.startswith("log10_predicted_eps_total")
            or c.startswith("predicted_dielectric_ionic")
            or c.startswith("predicted_dielectric_elec_frac")
            or c.startswith("confidence_weighted_dielectric")
            or c.startswith("dielectric_total_x_pg_prior_")
        )]
        target = target.drop(columns=drop_cols, errors="ignore")

    return target


def _expected_n_features(model: Any) -> Optional[int]:
    """Return fitted feature count for sklearn-like models and custom wrappers.

    OrdinalRegimeCalibratedMoE stores fitted estimators inside ``regressors_``
    and classifiers inside ``classifiers_``; those nested estimators still need
    the original feature count at prediction time.
    """
    for attr in ["n_features_in_", "n_features_"]:
        try:
            v = getattr(model, attr, None)
            if v is not None:
                return int(v)
        except Exception:
            pass

    # Custom ordinal/regime wrapper.  Prefer its global regressor because all
    # internal regressors/classifiers are trained on the same matrix.
    try:
        regs = getattr(model, "regressors_", None)
        if isinstance(regs, dict):
            for key in ["global", "bulk", "high", "top"]:
                est = regs.get(key)
                v = getattr(est, "n_features_in_", None) if est is not None else None
                if v is not None:
                    return int(v)
    except Exception:
        pass

    try:
        clfs = getattr(model, "classifiers_", None)
        if isinstance(clfs, dict):
            for est in clfs.values():
                v = getattr(est, "n_features_in_", None) if est is not None else None
                if v is not None:
                    return int(v)
    except Exception:
        pass

    # Some wrappers keep the real estimator inside attributes.
    for attr in ["model", "regressor", "estimator", "base_estimator"]:
        try:
            inner = getattr(model, attr, None)
            if inner is not None:
                v = getattr(inner, "n_features_in_", None)
                if v is not None:
                    return int(v)
        except Exception:
            pass
    return None


def _match_feature_count(X: np.ndarray, expected: Optional[int]) -> np.ndarray:
    """Pad or truncate as a last-resort guard against old metadata/schema drift.

    The preferred path is exact feature reconstruction.  This fallback prevents
    a crash when cached suites were trained before a feature-pipeline patch and
    a model expects a slightly different number of columns.  Missing columns are
    filled with zero, which corresponds to the mean value for standardized
    appended priors.
    """
    if expected is None or X.shape[1] == expected:
        return X
    if X.shape[1] < expected:
        return np.hstack([X, np.zeros((X.shape[0], expected - X.shape[1]), dtype=float)])
    return X[:, :expected]


def _append_prediction_time_interpretation_bias(
    X: np.ndarray,
    suite: Dict[str, Any],
    df: pd.DataFrame,
    target: str,
) -> np.ndarray:
    """Recreate interpretation-bias priors during inference/export.

    Bias priors are appended after generic feature selection. The
    original prediction path only applied the generic preprocessor, so models
    trained with appended priors could receive fewer features during export
    (e.g. 508 instead of 517), causing ExtraTrees/RandomForest feature-count
    errors.  This function rebuilds the same interpretation-bias feature block
    and applies the training scaler stored in the suite.
    """
    info = suite.get("interpretation_bias_info", {}) or {}
    sc = suite.get("interpretation_bias_scaler", None)
    if not info.get("used", False) or sc is None:
        return X
    args = suite.get("args_runtime", None)
    formula_col = suite.get("formula_col", "formula")
    if args is None or formula_col not in df.columns:
        # If the runtime args are unavailable, append mean-standardized zeros so
        # models trained with these priors still receive the expected schema.
        n = int(info.get("n_features", 0) or 0)
        return np.hstack([X, np.zeros((X.shape[0], n), dtype=float)]) if n > 0 else X
    try:
        B, binfo = build_interpretation_bias_feature_frame(df, target, formula_col, args)
        n_expected = int(info.get("n_features", B.shape[1]) or B.shape[1])
        if B.empty:
            Z = np.zeros((X.shape[0], n_expected), dtype=float)
        else:
            # Align to the stored feature list if available. Missing columns are
            # filled with zero before StandardScaler transformation.
            cols = info.get("features", None)
            if cols:
                for c in cols:
                    if c not in B.columns:
                        B[c] = 0.0
                B = B[list(cols)]
            Z = sc.transform(B.values.astype(float))
        return np.hstack([X, Z])
    except Exception:
        n = int(info.get("n_features", 0) or 0)
        return np.hstack([X, np.zeros((X.shape[0], n), dtype=float)]) if n > 0 else X


def predict_suite_on_dataframe(suite: Dict[str, Any], df: pd.DataFrame, target: str) -> np.ndarray:
    Xdf = df[suite["feature_cols"]].copy()
    pre = suite["preprocessor"]

    # Generic compressed/selected input.
    X_base = pre.transform(Xdf)

    # Recreate post-selection priors appended during training.
    X_full = _append_prediction_time_interpretation_bias(X_base, suite, df, target)

    # Piezo hurdle meta-features were appended after interpretation priors in
    # training, so apply them to the full post-selection matrix.
    if suite.get("target") == "e_ij_max" and suite.get("hurdle_info") is not None:
        X_full = apply_piezo_hurdle_meta_features(X_full, suite.get("hurdle_info"))

    # Separate tree input used when tree_uncompressed=True.  For safety, also
    # build an interpretation-augmented tree matrix; some cached/classical
    # models may have been trained with the augmented schema while others used
    # the unaugmented selected-original schema.
    X_tree = None
    X_tree_full = None
    if suite.get("tree_preprocessor") is not None:
        try:
            X_tree = suite["tree_preprocessor"].transform(Xdf)
            X_tree_full = _append_prediction_time_interpretation_bias(X_tree, suite, df, target)
        except Exception:
            X_tree = None
            X_tree_full = None

    preds = []
    names = suite["ensemble_model_names"]
    weights = suite.get("ensemble_weights", None)
    y_scaler = suite["y_scaler"]

    pred_map: Dict[str, np.ndarray] = {}
    for name in names:
        if name in suite["classical_models"]:
            model = suite["classical_models"][name]
            expected = _expected_n_features(model)
            candidates = []
            if X_tree is not None:
                candidates.append(X_tree)
            if X_tree_full is not None:
                candidates.append(X_tree_full)
            candidates.extend([X_full, X_base])
            Xt = None
            for cand in candidates:
                if cand is not None and (expected is None or cand.shape[1] == expected):
                    Xt = cand
                    break
            if Xt is None:
                # Last-resort shape guard for cached schema drift.
                Xt = _match_feature_count(X_full, expected)
            pp = model.predict(Xt)
            pred_map[name] = pp
            preds.append(pp)

    if not preds:
        raise RuntimeError(f"No valid prediction members available for target {target}.")

    # Some stackers were trained with tail experts. Make sure all model names
    # required by the stacker are available before using it; otherwise fall back
    # to the available weighted ensemble instead of failing at inference time.
    if suite.get("stacker") is not None and all(n in pred_map for n in suite["stacker"].names):
        pred_t = suite["stacker"].predict(pred_map)
    elif isinstance(weights, dict):
        available_names = [n for n in names if n in pred_map]
        w = np.asarray([weights.get(n, 0.0) for n in available_names], dtype=float)
        if np.sum(np.abs(w)) <= 1e-12:
            w = np.ones(len(available_names), dtype=float) / max(len(available_names), 1)
        pred_t = np.average(np.vstack([pred_map[n] for n in available_names]), axis=0, weights=w)
    else:
        w = np.asarray(weights, dtype=float) if weights is not None else None
        if w is not None and len(w) != len(preds):
            w = None
        pred_t = np.average(np.vstack(preds), axis=0, weights=w)

    # Reapply accepted tail-gate calibration before residual correction.
    tgc = suite.get("tail_gate_calibrator", None)
    if tgc is not None and getattr(tgc, "fitted_", False):
        try:
            pred_t = tgc.predict(_match_feature_count(X_full, _expected_n_features(tgc)), pred_t)
        except Exception:
            try:
                pred_t = tgc.predict(X_full, pred_t)
            except Exception:
                pass

    # Reapply the residual-tail calibration used during validation/test.
    rc = suite.get("residual_calibrator", None)
    if rc is not None and getattr(rc, "fitted_", False):
        try:
            pred_t = rc.predict(X_full, pred_t)
        except Exception:
            pass
    return inverse_transform_target(pred_t, target)


# PIEZOELECTRIC-SPECIFIC AUXILIARY FEATURES

def append_piezo_hurdle_meta_features(
    Xtr: np.ndarray,
    Xva: np.ndarray,
    Xte: np.ndarray,
    ytr_original: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Append leakage-safe target-derived meta-features for e_ij_max.

    e_ij_max has a mixed distribution: near-zero numerical noise, a dense low
    response region, and a small high-response tail.  A single smooth regressor
    often collapses this tail.  This helper learns only from the training split
    and adds out-of-fold probabilities for three regimes to the training matrix:
    non-zero response, upper-quartile response, and upper-decile response.  The
    validation/test probabilities are generated by classifiers fitted on the full
    training split, so no validation/test target leakage is introduced.
    """
    y = np.asarray(ytr_original, dtype=float).reshape(-1)
    if len(y) < 80 or Xtr.shape[1] < 2:
        return Xtr, Xva, Xte, {"used": False, "reason": "too_few_samples_or_features"}

    thresholds = {
        "nonzero": float(PIEZO_ZERO_THRESHOLD),
        "q75": float(np.quantile(y, 0.75)),
        "q90": float(np.quantile(y, 0.90)),
    }
    meta_tr = []
    meta_va = []
    meta_te = []
    models_info: Dict[str, Any] = {"used": True, "thresholds": thresholds, "models": [], "feature_order": list(thresholds.keys())}

    for k, thr in thresholds.items():
        cls_y = (y > thr).astype(int)
        if cls_y.sum() < 8 or cls_y.sum() > len(cls_y) - 8:
            meta_tr.append(np.full(len(Xtr), cls_y.mean(), dtype=float))
            meta_va.append(np.full(len(Xva), cls_y.mean(), dtype=float))
            meta_te.append(np.full(len(Xte), cls_y.mean(), dtype=float))
            models_info[f"{k}_skipped"] = True
            models_info["models"].append(None)
            continue

        oof = np.zeros(len(Xtr), dtype=float)
        splitter = KFold(n_splits=min(5, max(3, int(np.sqrt(len(Xtr)) // 10))), shuffle=True, random_state=seed)
        for fold, (ii, jj) in enumerate(splitter.split(Xtr), 1):
            if LIGHTGBM_AVAILABLE:
                clf = lgb.LGBMClassifier(
                    objective="binary",
                    n_estimators=700,
                    learning_rate=0.025,
                    num_leaves=24,
                    max_depth=6,
                    min_child_samples=8,
                    subsample=0.86,
                    colsample_bytree=0.86,
                    reg_alpha=0.3,
                    reg_lambda=8.0,
                    scale_pos_weight=float((len(ii) - cls_y[ii].sum()) / max(cls_y[ii].sum(), 1)),
                    random_state=seed + 100 * fold,
                    n_jobs=N_THREADS,
                    force_col_wise=True,
                    verbose=-1,
                )
            else:
                clf = ExtraTreesRegressor(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_leaf=4,
                    random_state=seed + 100 * fold,
                    n_jobs=N_THREADS,
                )
            clf.fit(Xtr[ii], cls_y[ii])
            if hasattr(clf, "predict_proba"):
                oof[jj] = clf.predict_proba(Xtr[jj])[:, 1]
            else:
                oof[jj] = np.clip(clf.predict(Xtr[jj]), 0.0, 1.0)

        if LIGHTGBM_AVAILABLE:
            final = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=900,
                learning_rate=0.022,
                num_leaves=28,
                max_depth=7,
                min_child_samples=7,
                subsample=0.88,
                colsample_bytree=0.88,
                reg_alpha=0.25,
                reg_lambda=9.0,
                scale_pos_weight=float((len(cls_y) - cls_y.sum()) / max(cls_y.sum(), 1)),
                random_state=seed + 777,
                n_jobs=N_THREADS,
                force_col_wise=True,
                verbose=-1,
            )
        else:
            final = ExtraTreesRegressor(
                n_estimators=500,
                max_depth=12,
                min_samples_leaf=3,
                random_state=seed + 777,
                n_jobs=N_THREADS,
            )
        final.fit(Xtr, cls_y)
        models_info["models"].append(final)
        if hasattr(final, "predict_proba"):
            pva = final.predict_proba(Xva)[:, 1]
            pte = final.predict_proba(Xte)[:, 1]
        else:
            pva = np.clip(final.predict(Xva), 0.0, 1.0)
            pte = np.clip(final.predict(Xte), 0.0, 1.0)
        meta_tr.append(oof)
        meta_va.append(pva)
        meta_te.append(pte)
        models_info[f"{k}_positive_rate"] = float(cls_y.mean())

    Mtr = np.column_stack(meta_tr).astype(np.float32)
    Mva = np.column_stack(meta_va).astype(np.float32)
    Mte = np.column_stack(meta_te).astype(np.float32)
    # Include interaction of high-tail probability and upper-tail score by product.
    if Mtr.shape[1] >= 3:
        Mtr = np.column_stack([Mtr, Mtr[:, 1] * Mtr[:, 2]]).astype(np.float32)
        Mva = np.column_stack([Mva, Mva[:, 1] * Mva[:, 2]]).astype(np.float32)
        Mte = np.column_stack([Mte, Mte[:, 1] * Mte[:, 2]]).astype(np.float32)
    return np.column_stack([Xtr, Mtr]), np.column_stack([Xva, Mva]), np.column_stack([Xte, Mte]), models_info



def apply_piezo_hurdle_meta_features(X: np.ndarray, hurdle_info: Optional[Dict[str, Any]]) -> np.ndarray:
    """Append stored high-response probabilities during inference."""
    if not hurdle_info or not hurdle_info.get("used", False):
        return X
    models = hurdle_info.get("models", [])
    cols = []
    for model in models:
        if model is None:
            cols.append(np.zeros(len(X), dtype=float))
        elif hasattr(model, "predict_proba"):
            cols.append(model.predict_proba(X)[:, 1])
        else:
            cols.append(np.clip(model.predict(X), 0.0, 1.0))
    if not cols:
        return X
    M = np.column_stack(cols).astype(np.float32)
    if M.shape[1] >= 3:
        M = np.column_stack([M, M[:, 1] * M[:, 2]]).astype(np.float32)
    return np.column_stack([X, M]).astype(np.float32)

def merge_ferroelectric_predictions(
    target: pd.DataFrame,
    ferro_pred: Optional[pd.DataFrame],
    id_col: str,
    formula_col: str,
) -> pd.DataFrame:
    """Merge predicted ferroelectric priors into piezoelectric inputs.

    Only predicted quantities are merged.  True Polarization, F_score, CL_score,
    MAD, and polar/nonpolar space-group fields are not used.  This is designed
    for e_ij_max, where high values are often associated with polar distortions
    and large ionic response.
    """
    target = target.copy()
    if ferro_pred is None or len(ferro_pred) == 0:
        return target
    fp = ferro_pred.copy()
    val_cols = [c for c in fp.columns if c.startswith("predicted_ferro_")]
    if not val_cols:
        return target

    if id_col in target.columns and "Identifier" in fp.columns:
        target = target.merge(fp[["Identifier"] + val_cols].drop_duplicates("Identifier"), left_on=id_col, right_on="Identifier", how="left", suffixes=("", "_ferro"))
        target = target.drop(columns=["Identifier_ferro"], errors="ignore")
    if formula_col in target.columns and "Formula" in fp.columns:
        avg = fp.groupby("Formula")[val_cols].mean().reset_index().rename(columns={"Formula": formula_col})
        target = target.merge(avg, on=formula_col, how="left", suffixes=("", "_formula"))
        for c in val_cols:
            fc = f"{c}_formula"
            if fc in target.columns:
                if c not in target.columns:
                    target[c] = np.nan
                target[c] = target[c].fillna(target[fc])
                target = target.drop(columns=[fc], errors="ignore")
    for c in val_cols:
        if c in target.columns:
            target[c] = pd.to_numeric(target[c], errors="coerce").fillna(float(np.nanmedian(pd.to_numeric(fp[c], errors="coerce"))))

    if "predicted_ferro_polarization_uC_cm2" in target.columns:
        ppol = pd.to_numeric(target["predicted_ferro_polarization_uC_cm2"], errors="coerce").fillna(0.0).clip(lower=0.0)
        target["piezo_prior_log_predicted_polarization"] = np.log10(ppol + FERRO_POLARIZATION_OFFSET)
        target["piezo_prior_sqrt_predicted_polarization"] = np.sqrt(ppol)
        target["piezo_prior_predicted_polarized_flag"] = (ppol > 1.0).astype(float)
        for c in ["pg_prior_piezoelectric_allowed", "functional_prob_piezoelectric_allowed", "piezo_corr_high_piezo_pg_prob", "point_group_confidence"]:
            if c in target.columns:
                cc = pd.to_numeric(target[c], errors="coerce").fillna(0.0)
                target[f"piezo_prior_polarization_x_{c}"] = ppol * cc
                target[f"piezo_prior_logpolarization_x_{c}"] = np.log10(ppol + FERRO_POLARIZATION_OFFSET) * cc
        for c in ["predicted_eps_ionic_avg", "predicted_eps_electronic_avg"]:
            if c in target.columns:
                eps = pd.to_numeric(target[c], errors="coerce").fillna(0.0).clip(lower=0.0)
                target[f"piezo_prior_polarization_x_{c}"] = ppol * np.log10(eps + DIELECTRIC_LOG_OFFSET)
    return target.replace([np.inf, -np.inf], np.nan)


# DIELECTRIC

def train_dielectric_regressor(shared: pd.DataFrame, paths: Dict[str, Path], args: argparse.Namespace, dirs: Dict[str, Path]) -> Tuple[Dict[str, Any], Optional[pd.DataFrame], Dict[str, Any]]:
    status("STAGE II: dielectric regression")
    df = safe_read_csv(paths["dielectric"], required=False)
    if df is None or df.empty:
        return {}, None, {}

    # Physically correct ionic component. The database may contain eps_ionic_avg,
    # but the safest definition for this workflow is the residual:
    # eps_ionic_avg = eps_total_avg - eps_electronic_avg.
    if "eps_total_avg" in df.columns and "eps_electronic_avg" in df.columns:
        total_raw = pd.to_numeric(df["eps_total_avg"], errors="coerce")
        elec_raw = pd.to_numeric(df["eps_electronic_avg"], errors="coerce")
        df["eps_ionic_avg"] = (total_raw - elec_raw).clip(lower=0.0)
        if "eps_ionic_avg" in df.columns:
            diff = np.abs(df["eps_ionic_avg"].values - (total_raw.values - elec_raw.values).clip(min=0))
            print(f"  dielectric ionic diagnostic: residual eps_total_avg - eps_electronic_avg; median|diff|={np.nanmedian(diff):.3e}", flush=True)

    comp = featurize_composition_dataframe(df, "formula", dirs["features"] / "dielectric_formula_features_best_of_both.csv", args.rebuild_features)
    comp = add_predicted_symmetry_to_df(comp, shared, id_col="material_id", formula_col="formula")
    comp = add_formula_family_features(comp, formula_col="formula", prefix="dielectric")
    comp = add_safe_physics_prior_interactions(comp, prefix="dielectric")
    comp = add_correlation_guided_target_priors(comp, mode="dielectric_ionic")
    cs_prior_cols = [c for c in comp.columns if c.startswith("crystal_sys_prob_")]
    pg_prior_cols = [c for c in comp.columns if c.startswith("pg_prob_")]
    print(
        f"  dielectric regression receives predicted symmetry priors: "
        f"{len(cs_prior_cols)} crystal-system probabilities + {len(pg_prior_cols)} point-group probabilities",
        flush=True,
    )

    target_like = {
        "eps_total_xx", "eps_total_yy", "eps_total_zz", "eps_total_avg",
        "eps_electronic_xx", "eps_electronic_yy", "eps_electronic_zz", "eps_electronic_avg",
        "eps_ionic_xx", "eps_ionic_yy", "eps_ionic_zz", "eps_ionic_avg",
        "eps_total_max", "eps_total_min", "eps_electronic_max", "eps_electronic_min",
        "eps_ionic_max", "eps_ionic_min", "refractive_index_n",
        "has_total_tensor", "has_electronic_tensor", "has_ionic_tensor",
        "symmetry",
    }

    metrics: Dict[str, Any] = {}
    suites: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1) Electronic dielectric: formula + predicted CS/PG/functional priors.
    # ------------------------------------------------------------------
    electronic_cols = get_numeric_feature_columns(comp, exclude=target_like, exclude_true_symmetry=True)
    if "eps_electronic_avg" in comp.columns:
        m_elec, s_elec = train_regression_suite(
            comp, "eps_electronic_avg", electronic_cols, "formula",
            prefix="dielectric_electronic",
            regime="dielectric", args=args, dirs=dirs, seed=args.random_state + 100,
        )
        metrics["eps_electronic_avg"] = m_elec
        suites["eps_electronic_avg"] = s_elec
        comp["predicted_eps_electronic_avg"] = predict_suite_on_dataframe(s_elec, comp, "eps_electronic_avg")
        comp["predicted_eps_electronic_avg"] = comp["predicted_eps_electronic_avg"].clip(lower=1e-9)
        comp["log10_predicted_eps_electronic_avg"] = np.log10(comp["predicted_eps_electronic_avg"])
    else:
        print("  eps_electronic_avg missing. Downstream dielectric/piezo/ferro will not receive electronic dielectric prior.")

    # Add electronic-prior interactions before total/ionic training.
    comp = add_dielectric_component_features(comp)

    # ------------------------------------------------------------------
    # 2a) Preliminary total dielectric: trained before ionic so ionic can use
    #     a leakage-safe predicted total-residual prior.
    # ------------------------------------------------------------------
    if getattr(args, "pretrain_total_for_ionic", True) and "eps_total_avg" in comp.columns and "predicted_eps_electronic_avg" in comp.columns:
        total_pre_cols = get_numeric_feature_columns(comp, exclude=target_like, exclude_true_symmetry=True)
        try:
            m_total_pre, s_total_pre = train_regression_suite(
                comp, "eps_total_avg", total_pre_cols, "formula",
                prefix="dielectric_total_pre_for_ionic",
                regime="dielectric", args=args, dirs=dirs, seed=args.random_state + 105,
            )
            metrics["eps_total_avg_pre_for_ionic"] = m_total_pre
            suites["eps_total_avg_pre_for_ionic"] = s_total_pre
            comp["predicted_eps_total_avg_pre_for_ionic"] = predict_suite_on_dataframe(s_total_pre, comp, "eps_total_avg").clip(min=1e-9)
            comp["predicted_eps_ionic_residual_pre_for_ionic"] = (
                comp["predicted_eps_total_avg_pre_for_ionic"].astype(float) - comp["predicted_eps_electronic_avg"].astype(float)
            ).clip(lower=0.0)
            comp["log10_predicted_eps_ionic_residual_pre_for_ionic"] = np.log10(comp["predicted_eps_ionic_residual_pre_for_ionic"] + DIELECTRIC_LOG_OFFSET)
            print("  preliminary total dielectric prior added before ionic training", flush=True)
        except Exception as e:
            print(f"  Warning: preliminary total-for-ionic training failed: {e}", flush=True)
        comp = add_dielectric_component_features(comp)

    # ------------------------------------------------------------------
    # 2) Ionic dielectric: formula + predicted CS/PG + predicted electronic/total-residual priors.
    # ------------------------------------------------------------------
    ionic_cols = get_numeric_feature_columns(comp, exclude=target_like, exclude_true_symmetry=True)
    if args.dielectric_component_training and "eps_ionic_avg" in comp.columns:
        m_ionic, s_ionic = train_regression_suite(
            comp, "eps_ionic_avg", ionic_cols, "formula",
            prefix="dielectric_ionic",
            regime="dielectric", args=args, dirs=dirs, seed=args.random_state + 110,
        )
        metrics["eps_ionic_avg"] = m_ionic
        suites["eps_ionic_avg"] = s_ionic
        comp["predicted_eps_ionic_avg"] = predict_suite_on_dataframe(s_ionic, comp, "eps_ionic_avg")
        comp["predicted_eps_ionic_avg"] = comp["predicted_eps_ionic_avg"].clip(lower=0.0)
        comp["log10_predicted_eps_ionic_avg"] = np.log10(comp["predicted_eps_ionic_avg"] + DIELECTRIC_LOG_OFFSET)

    # Add ionic-prior interactions before total training.
    comp = add_dielectric_component_features(comp)
    if "predicted_eps_electronic_avg" in comp.columns and "predicted_eps_ionic_avg" in comp.columns:
        comp["predicted_eps_total_avg_component_sum"] = comp["predicted_eps_electronic_avg"] + comp["predicted_eps_ionic_avg"]
        comp["log10_predicted_eps_total_avg_component_sum"] = np.log10(np.clip(comp["predicted_eps_total_avg_component_sum"], 1e-9, None))

    # ------------------------------------------------------------------
    # 3) Total dielectric direct: formula + predicted CS/PG + predicted electronic/ionic priors.
    #    The exported total prediction blends direct total and component sum.
    # ------------------------------------------------------------------
    total_cols = get_numeric_feature_columns(comp, exclude=target_like, exclude_true_symmetry=True)
    if "eps_total_avg" in comp.columns:
        m_total, s_total = train_regression_suite(
            comp, "eps_total_avg", total_cols, "formula",
            prefix="dielectric_total_direct",
            regime="dielectric", args=args, dirs=dirs, seed=args.random_state + 130,
        )
        metrics["eps_total_avg_direct"] = m_total
        suites["eps_total_avg"] = s_total
        comp["predicted_eps_total_avg_direct"] = predict_suite_on_dataframe(s_total, comp, "eps_total_avg")
        comp["predicted_eps_total_avg_direct"] = comp["predicted_eps_total_avg_direct"].clip(lower=1e-9)

    # Component-consistency correction for exported ionic dielectric priors.
    # This does not hide the direct ionic metric, but it prevents downstream stages
    # from relying on a systematically low high-tail ionic prior when the direct
    # total model implies a larger ionic residual.
    ionic_consistency_info: Dict[str, Any] = {"used": False}
    if getattr(args, "ionic_component_consistency_correction", True):
        comp, ionic_consistency_info = apply_ionic_component_consistency_correction(comp, args)
        metrics["eps_ionic_component_consistency_export"] = ionic_consistency_info

    # Export all dielectric predictions for downstream piezoelectric and ferroelectric regression.
    pred = comp[["material_id", "formula"]].copy()
    for c in [
        "predicted_eps_electronic_avg",
        "predicted_eps_ionic_avg",
        "predicted_eps_total_avg_component_sum",
        "predicted_eps_total_avg_direct",
    ]:
        if c in comp.columns:
            pred[c] = comp[c].values

    if "predicted_eps_electronic_avg" in pred.columns and "predicted_eps_ionic_avg" in pred.columns:
        pred["predicted_eps_total_avg_component_sum"] = pred["predicted_eps_electronic_avg"] + pred["predicted_eps_ionic_avg"]
        if "predicted_eps_total_avg_direct" in pred.columns:
            # Direct total is useful, but component sum preserves the electronic/ionic physics.
            # Component sum is more physically constrained; direct total is kept as a
            # stabilizer only.
            pred["predicted_eps_total_avg"] = 0.78 * pred["predicted_eps_total_avg_component_sum"] + 0.22 * pred["predicted_eps_total_avg_direct"]
        else:
            pred["predicted_eps_total_avg"] = pred["predicted_eps_total_avg_component_sum"]
    elif "predicted_eps_total_avg_direct" in pred.columns:
        pred["predicted_eps_total_avg"] = pred["predicted_eps_total_avg_direct"]

    # Always keep these columns for a stable downstream schema.
    for c in ["predicted_eps_electronic_avg", "predicted_eps_ionic_avg", "predicted_eps_total_avg"]:
        if c not in pred.columns:
            pred[c] = np.nan

    pred = add_dielectric_component_features(pred)
    pred.to_csv(dirs["features"] / "dielectric_predicted_features_best_of_both.csv", index=False)

    out = {"metrics": metrics}
    save_json(out, dirs["metrics"] / "dielectric_summary_metrics.json")
    return out, pred, suites




def add_safe_physics_prior_interactions(df: pd.DataFrame, prefix: str = "target") -> pd.DataFrame:
    """Create leakage-safe physics-prior interactions for ferro regression -> piezo regressions.

    Inputs are only predictions from previous stages and formula descriptors.  No
    true point group, true crystal system, ferroelectric path scores, or target
    columns are used.  These interactions help small property datasets learn the
    symmetry/electronic baseline without adding target leakage.
    """
    df = df.copy()

    cs_cols = [c for c in df.columns if c.startswith("crystal_sys_prob_")]
    pg_cols = [c for c in df.columns if c.startswith("pg_prob_")]
    fc_cols = [c for c in df.columns if c.startswith("functional_cluster_prob_")]
    func_cols = [c for c in df.columns if c.startswith("pg_prior_") or c.startswith("functional_prob_")]

    def _entropy(cols: List[str], name: str) -> None:
        if cols:
            P = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(float)
            P = np.clip(P, 1e-12, 1.0)
            P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
            df[f"{prefix}_{name}_entropy"] = -np.sum(P * np.log(P), axis=1)
            top = np.sort(P, axis=1)
            df[f"{prefix}_{name}_top1_prob"] = top[:, -1]
            df[f"{prefix}_{name}_top2_prob"] = top[:, -2] if P.shape[1] > 1 else 0.0
            df[f"{prefix}_{name}_margin"] = df[f"{prefix}_{name}_top1_prob"] - df[f"{prefix}_{name}_top2_prob"]

    _entropy(cs_cols, "cs")
    _entropy(pg_cols, "pg")
    _entropy(fc_cols, "functional_cluster")

    # Electronic dielectric is the only downstream dielectric prior allowed for
    # piezoelectric and ferroelectric stages.
    if "predicted_eps_electronic_avg" in df.columns:
        eps = pd.to_numeric(df["predicted_eps_electronic_avg"], errors="coerce").fillna(0.0).clip(lower=1e-9)
        df[f"{prefix}_eps_electronic_log10"] = np.log10(eps)
        df[f"{prefix}_eps_electronic_sqrt"] = np.sqrt(eps)
        for c in ["point_group_confidence", "crystal_system_confidence", "functional_cluster_confidence_hybrid"]:
            if c in df.columns:
                df[f"{prefix}_eps_electronic_x_{c}"] = eps * pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        # Interact only with compact, physically meaningful permission priors.
        for c in func_cols:
            if any(k in c for k in ["piezoelectric_allowed", "pyroelectric_allowed", "pockels_allowed", "shg_allowed", "optical_activity_allowed"]):
                df[f"{prefix}_eps_electronic_x_{c}"] = eps * pd.to_numeric(df[c], errors="coerce").fillna(0.0)
                df[f"{prefix}_logeps_electronic_x_{c}"] = np.log10(eps) * pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Symmetry probability aggregates that are more stable than individual rare PGs.
    polar_pg = ["1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"]
    piezo_pg = ["1", "2", "m", "222", "mm2", "4", "-4", "422", "4mm", "-42m", "3", "32", "3m", "6", "-6", "622", "6mm", "-6m2", "23", "-43m"]
    centro_pg = ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"]
    def _sum_pg(names: List[str], out_col: str):
        cols = [f"pg_prob_{g}" for g in names if f"pg_prob_{g}" in df.columns]
        if cols:
            df[f"{prefix}_{out_col}"] = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).clip(0, 1)
    _sum_pg(polar_pg, "polar_pg_probability_sum")
    _sum_pg(piezo_pg, "piezo_pg_probability_sum")
    _sum_pg(centro_pg, "centrosymmetric_pg_probability_sum")

    # A compact set of high-value piezo/ferro PG interactions. This avoids adding
    # all 32 PG × feature combinations, which can overfit the small ferro set.
    important_pgs = ["1", "m", "mm2", "4mm", "3m", "6mm", "-43m", "-42m", "-6m2", "432", "m-3m"]
    if "predicted_eps_electronic_avg" in df.columns:
        epslog = np.log10(pd.to_numeric(df["predicted_eps_electronic_avg"], errors="coerce").fillna(0.0).clip(lower=1e-9))
        for pg in important_pgs:
            c = f"pg_prob_{pg}"
            if c in df.columns:
                df[f"{prefix}_logeps_x_{c}"] = epslog * pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    return df.replace([np.inf, -np.inf], np.nan)



def add_correlation_guided_target_priors(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Add target-correlation-guided prior features without using true targets.

    The correlation reanalysis shows three practical rules:
    1. predicted eps_ionic is the strongest available downstream dielectric prior
       for e_ij_max;
    2. predicted eps_electronic is the most useful dielectric prior for polar
       band gap;
    3. point-group probabilities are more informative than crystal-system labels
       for e_ij_max and polarization.

    This function only uses stage-I predicted symmetry probabilities and stage-II
    predicted dielectric values. It does not use true target values, tensor
    components, polar/nonpolar path scores, F_score, CL_score, or MAD features.
    """
    df = df.copy()

    def _num(col: str, default: float = 0.0) -> pd.Series:
        if col not in df.columns:
            return pd.Series(default, index=df.index, dtype=float)
        return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default).astype(float)

    # Compact symmetry aggregates from predicted point-group probabilities.
    polar_pg = ["1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"]
    piezo_pg = ["1", "2", "m", "222", "mm2", "4", "-4", "422", "4mm", "-42m", "3", "32", "3m", "6", "-6", "622", "6mm", "-6m2", "23", "-43m"]
    high_piezo_pg = ["4mm", "1", "3", "m", "mm2", "3m", "2", "6mm", "-42m"]
    centrosym_pg = ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"]
    cubic_nonpiezo_pg = ["432", "m-3m", "m-3"]

    def _pg_sum(names: List[str], out: str) -> None:
        cols = [f"pg_prob_{g}" for g in names if f"pg_prob_{g}" in df.columns]
        if cols:
            arr = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
            df[out] = arr.sum(axis=1).clip(0.0, 1.0)

    _pg_sum(polar_pg, f"{mode}_corr_polar_pg_prob")
    _pg_sum(piezo_pg, f"{mode}_corr_piezo_pg_prob")
    _pg_sum(high_piezo_pg, f"{mode}_corr_high_piezo_pg_prob")
    _pg_sum(centrosym_pg, f"{mode}_corr_centrosym_pg_prob")
    _pg_sum(cubic_nonpiezo_pg, f"{mode}_corr_cubic_nonpiezo_pg_prob")

    # leakage-free because they are formula-only driver scores and predicted
    # symmetry probabilities.
    driver_cols = [
        "driver_high_eps_ionic_score", "driver_high_eij_score",
        "driver_high_polarization_score", "driver_high_polar_bandgap_score",
        "driver_ionic_softness_score", "driver_polar_softness_score",
        "oxide_d0_interaction", "nitride_d0_interaction",
        "oxide_lone_pair_interaction", "d0_cation_fraction",
        "lone_pair_cation_fraction", "heavy_polarizable_fraction",
        "light_wide_gap_fraction", "fluoride_fraction", "halide_fraction",
    ]
    active_driver_cols = [c for c in driver_cols if c in df.columns]
    for dc in active_driver_cols:
        dv = _num(dc, 0.0)
        df[f"{mode}_corr_{dc}"] = dv
        for pc in [f"{mode}_corr_polar_pg_prob", f"{mode}_corr_high_piezo_pg_prob", f"{mode}_corr_centrosym_pg_prob"]:
            if pc in df.columns:
                df[f"{mode}_corr_{dc}_x_{pc}"] = dv * _num(pc, 0.0)

    # Probability-shape features. These are compact and more stable than a hard PG label.
    pg_cols = [c for c in df.columns if c.startswith("pg_prob_")]
    if pg_cols:
        P = df[pg_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(float)
        P = np.clip(P, 1e-12, 1.0)
        P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
        top = np.sort(P, axis=1)
        df[f"{mode}_corr_pg_entropy"] = -np.sum(P * np.log(P), axis=1)
        df[f"{mode}_corr_pg_top1"] = top[:, -1]
        df[f"{mode}_corr_pg_top2"] = top[:, -2] if P.shape[1] > 1 else 0.0
        df[f"{mode}_corr_pg_margin"] = df[f"{mode}_corr_pg_top1"] - df[f"{mode}_corr_pg_top2"]

    # Electronic dielectric priors. These are especially useful for polar band gap.
    if "predicted_eps_electronic_avg" in df.columns:
        ee = _num("predicted_eps_electronic_avg", default=float(np.nanmedian(pd.to_numeric(df["predicted_eps_electronic_avg"], errors="coerce"))))
        ee = ee.clip(lower=1e-9)
        logee = np.log10(ee)
        df[f"{mode}_corr_log_eps_electronic"] = logee
        df[f"{mode}_corr_log_eps_electronic_sq"] = logee ** 2
        df[f"{mode}_corr_inv_eps_electronic"] = 1.0 / ee
        df[f"{mode}_corr_inv_sqrt_eps_electronic"] = 1.0 / np.sqrt(ee)
        df[f"{mode}_corr_sqrt_eps_electronic"] = np.sqrt(ee)
        for c in [f"{mode}_corr_polar_pg_prob", f"{mode}_corr_high_piezo_pg_prob", f"{mode}_corr_centrosym_pg_prob", "point_group_confidence"]:
            if c in df.columns:
                cc = _num(c, 0.0)
                df[f"{mode}_corr_logeps_elec_x_{c}"] = logee * cc
                df[f"{mode}_corr_inveps_elec_x_{c}"] = (1.0 / ee) * cc

    # Ionic dielectric priors. The analysis shows this is the strongest available
    # dielectric prior for e_ij_max, so it is enabled for piezoelectric regression.
    if mode.startswith("piezo") and "predicted_eps_ionic_avg" in df.columns:
        ei = _num("predicted_eps_ionic_avg", default=float(np.nanmedian(pd.to_numeric(df["predicted_eps_ionic_avg"], errors="coerce"))))
        ei = ei.clip(lower=0.0)
        logei = np.log10(ei + DIELECTRIC_LOG_OFFSET)
        df[f"{mode}_corr_log_eps_ionic"] = logei
        df[f"{mode}_corr_log_eps_ionic_sq"] = logei ** 2
        df[f"{mode}_corr_sqrt_eps_ionic"] = np.sqrt(ei)
        df[f"{mode}_corr_eps_ionic_clip50"] = ei.clip(upper=50.0)
        if "predicted_eps_electronic_avg" in df.columns:
            ee = _num("predicted_eps_electronic_avg", default=1.0).clip(lower=1e-9)
            df[f"{mode}_corr_ionic_to_electronic"] = ei / ee
            df[f"{mode}_corr_log_ionic_to_electronic"] = np.log10((ei + DIELECTRIC_LOG_OFFSET) / ee)
        for c in [f"{mode}_corr_piezo_pg_prob", f"{mode}_corr_high_piezo_pg_prob", f"{mode}_corr_centrosym_pg_prob", "pg_prior_piezoelectric_allowed", "functional_prob_piezoelectric_allowed", "point_group_confidence"]:
            if c in df.columns:
                cc = _num(c, 0.0)
                df[f"{mode}_corr_logeps_ionic_x_{c}"] = logei * cc
                df[f"{mode}_corr_sqrteps_ionic_x_{c}"] = np.sqrt(ei) * cc

    # Ferroelectric-specific compact interactions. Polarization correlates more
    # with symmetry than with dielectric values; bandgap benefits from electronic
    # dielectric inverse/log features.
    if mode.startswith("ferro"):
        for c in [f"{mode}_corr_polar_pg_prob", f"{mode}_corr_centrosym_pg_prob", "point_group_confidence", "crystal_system_confidence"]:
            if c in df.columns and "predicted_eps_electronic_avg" in df.columns:
                ee = _num("predicted_eps_electronic_avg", default=1.0).clip(lower=1e-9)
                cc = _num(c, 0.0)
                df[f"{mode}_corr_bandgap_inverse_moss_x_{c}"] = (1.0 / np.sqrt(ee)) * cc

    return df.replace([np.inf, -np.inf], np.nan)



def _parse_formula_counts_for_features(formula: Any) -> Dict[str, float]:
    """Small dependency-light formula parser used only for compact physics proxies.

    It intentionally avoids structure-derived information.  If pymatgen is
    available, reduced compositions are parsed more reliably; otherwise a simple
    regex fallback is used.  The returned values are atomic fractions.
    """
    counts: Dict[str, float] = {}
    if formula is None or (isinstance(formula, float) and np.isnan(formula)):
        return counts
    s = str(formula)
    if PYMATGEN_AVAILABLE:
        try:
            comp = Composition(s)
            total = float(comp.num_atoms)
            if total <= 0:
                return counts
            return {str(el): float(amt) / total for el, amt in comp.get_el_amt_dict().items()}
        except Exception:
            pass
    for el, amt in re.findall(r"([A-Z][a-z]?)([0-9]*(?:\.[0-9]*)?)", s):
        val = float(amt) if amt not in ["", None] else 1.0
        counts[el] = counts.get(el, 0.0) + val
    tot = sum(counts.values())
    if tot > 0:
        counts = {k: v / tot for k, v in counts.items()}
    return counts


def add_formula_family_features(df: pd.DataFrame, formula_col: str = "formula", prefix: str = "chem") -> pd.DataFrame:
    """Add compact chemistry features that are helpful for dielectric/piezo tails.

    These descriptors are deliberately low-dimensional and formula-only.  They
    capture chemistry known to matter for lattice softness, polar distortion,
    and large ionic/electromechanical response: oxygen/chalcogen/halogen content,
    d0 transition-metal content, heavy/lone-pair cations, size/charge contrast
    proxies, and composition entropy.  They do not use any target labels.
    """
    if formula_col not in df.columns:
        return df
    out = df.copy()
    alkali = set("Li Na K Rb Cs Fr".split())
    alkaline = set("Be Mg Ca Sr Ba Ra".split())
    d0 = set("Ti Zr Hf V Nb Ta Mo W".split())
    tm = set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au".split())
    lone = set("Pb Bi Sn Sb Te Se Tl In".split())
    hal = set("F Cl Br I".split())
    chalc = set("O S Se Te".split())
    pnict = set("N P As Sb Bi".split())
    rare = set("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split())
    high_pol = set("I Br Te Se Bi Pb Tl Sn Sb".split())
    oxide_formers = set("Ti Zr Hf Nb Ta W Mo V Al Si P B".split())
    rows = []
    for f in out[formula_col].astype(str).values:
        x = _parse_formula_counts_for_features(f)
        vals = np.array(list(x.values()), dtype=float) if x else np.array([0.0])
        entropy = float(-(vals[vals > 0] * np.log(vals[vals > 0])).sum()) if vals.size else 0.0
        max_frac = float(vals.max()) if vals.size else 0.0
        n_el = int(len(x))
        frac = lambda s: float(sum(v for k, v in x.items() if k in s))
        o = float(x.get("O", 0.0))
        f_hal = frac(hal)
        f_ch = frac(chalc)
        f_tm = frac(tm)
        f_d0 = frac(d0)
        f_lone = frac(lone)
        f_alk = frac(alkali)
        f_alkaline = frac(alkaline)
        f_pnict = frac(pnict)
        f_rare = frac(rare)
        f_highpol = frac(high_pol)
        f_oxide_formers = frac(oxide_formers)
        rows.append({
            f"{prefix}_n_elements": n_el,
            f"{prefix}_max_atomic_fraction": max_frac,
            f"{prefix}_composition_entropy": entropy,
            f"{prefix}_oxygen_fraction": o,
            f"{prefix}_chalcogen_fraction": f_ch,
            f"{prefix}_halogen_fraction": f_hal,
            f"{prefix}_pnictogen_fraction": f_pnict,
            f"{prefix}_transition_metal_fraction": f_tm,
            f"{prefix}_d0_metal_fraction": f_d0,
            f"{prefix}_lone_pair_fraction": f_lone,
            f"{prefix}_rare_earth_fraction": f_rare,
            f"{prefix}_alkali_fraction": f_alk,
            f"{prefix}_alkaline_fraction": f_alkaline,
            f"{prefix}_high_polarizability_fraction": f_highpol,
            f"{prefix}_oxide_former_fraction": f_oxide_formers,
            f"{prefix}_oxide_tm_interaction": o * f_tm,
            f"{prefix}_oxide_d0_interaction": o * f_d0,
            f"{prefix}_oxide_lone_pair_interaction": o * f_lone,
            f"{prefix}_halide_heavy_interaction": f_hal * f_highpol,
            f"{prefix}_polar_softness_proxy": (f_lone + f_d0 + f_highpol) * (o + 0.5 * f_ch + 0.5 * f_hal),
            f"{prefix}_ionic_softness_proxy": (f_alk + f_alkaline + f_rare) * (o + f_ch + f_hal),
            f"{prefix}_complexity_x_softness": entropy * (f_lone + f_d0 + f_tm + f_highpol),
        })
    fam = pd.DataFrame(rows, index=out.index)
    out = pd.concat([out, fam], axis=1)
    return out.replace([np.inf, -np.inf], np.nan)


def filter_piezo_feature_columns(cols: Sequence[str]) -> List[str]:
    """Keep compact, leakage-safe descriptors for e_ij_max.

    The filter removes columns that are usually noisy for formula-level piezo
    regression while keeping predicted symmetry/dielectric/ferroelectric priors
    and the strongest composition families.
    """
    keep_exact = {
        "predicted_eps_electronic_avg", "predicted_eps_ionic_avg", "predicted_eps_total_avg",
        "log10_predicted_eps_electronic_avg", "log10_predicted_eps_ionic_avg", "log10_predicted_eps_total_avg",
        "predicted_ferro_polarization_uC_cm2", "predicted_ferro_polar_bandgap_eV",
        "log10_predicted_ferro_polarization_uC_cm2", "point_group_confidence", "crystal_system_confidence",
        "driver_high_eij_score", "driver_high_eps_ionic_score", "driver_polar_softness_score",
        "driver_ionic_softness_score", "oxide_d0_interaction", "nitride_d0_interaction",
        "oxide_lone_pair_interaction", "d0_cation_fraction", "lone_pair_cation_fraction",
        "pg_prior_piezoelectric_allowed", "functional_prob_piezoelectric_allowed",
    }
    keep_prefix = (
        "piezo_", "pg_prob_", "crystal_sys_prob_", "true_pg_prob_", "true_crystal_sys_prob_", "functional_prob_",
        "driver_", "oxide_", "nitride_", "d0_", "lone_pair_", "heavy_", "light_", "halide_", "fluoride_",
        "MagpieData ", "PymatgenData ", "ElementFraction ", "frac ",
        "mean_", "std_", "range_", "max_", "min_", "mode_", "avg_dev_",
    )
    drop_tokens = (
        "e_ij", "d33", "strain_for_max", "max_direction", "tensor", "elastic_data",
        "spacegroup", "space_group", "symmetry", "point_group_", "crystal_system_",
        "has_total", "has_ionic", "has_electronic",
    )
    # Raw one-hot elemental fractions for every element can dominate MI on this
    # small dataset.  Keep them only after target-aware scoring if they come from
    # matminer names, but drop hundreds of sparse dummy-like columns.
    sparse_dummy_prefixes = ("element_", "Element_", "composition_", "formula_")
    out = []
    for c in cols:
        s = str(c)
        if s in keep_exact:
            out.append(c); continue
        if any(tok in s for tok in drop_tokens):
            # keep predicted probability columns even though they contain pg/cs text
            if s.startswith(("pg_prob_", "crystal_sys_prob_", "true_pg_prob_", "true_crystal_sys_prob_", "functional_prob_")):
                out.append(c)
            continue
        if s.startswith(sparse_dummy_prefixes):
            continue
        if s.startswith(keep_prefix) or ("MagpieData" in s) or ("Valence" in s) or ("IonProperty" in s) or ("Stoichiometry" in s):
            out.append(c)
    return list(dict.fromkeys(out))


def remove_leakage_feature_names(cols: Sequence[str], mode: str) -> List[str]:
    """Remove columns that would leak target/path information.

    mode='piezo' removes tensor availability flags and target-direction data.
    mode='ferro' removes ferroelectric path labels, scores, target columns, and
    any dummy/derived columns created from those fields.
    """
    if mode == "piezo":
        blocked_tokens = [
            "e_ij", "d33", "strain_for_max", "max_direction", "has_total_tensor",
            "has_ionic_tensor", "has_electronic_tensor", "has_elastic_data",
            "ionic_tensor", "electronic_tensor", "total_tensor",
        ]
        blocked_prefixes = []
    elif mode == "ferro":
        blocked_tokens = [
            "Polarization", "polarization", "Polar_bandgap", "polar_bandgap",
            "Nonpolar_bandgap", "nonpolar_bandgap", "Energy_diff", "energy_diff",
            "F_score", "f_score", "CL_score", "cl_score", "MAD_pseudo",
            "mad_pseudo", "MAD_relax", "mad_relax", "Theoretical",
            "Polar_SG", "Nonpolar_SG", "Nonpolar_SG_pseudo", "polar_to_nonpolar_pair",
        ]
        blocked_prefixes = ["Polar_SG_", "Nonpolar_SG_", "Nonpolar_SG_pseudo_", "polar_to_nonpolar_pair_"]
    else:
        blocked_tokens = []
        blocked_prefixes = []
    out = []
    for c in cols:
        if any(c.startswith(p) for p in blocked_prefixes):
            continue
        if any(tok in c for tok in blocked_tokens):
            continue
        out.append(c)
    return list(dict.fromkeys(out))

# PIEZOELECTRIC

def train_piezoelectric_regressors(
    shared: pd.DataFrame,
    diel_pred: Optional[pd.DataFrame],
    ferro_pred: Optional[pd.DataFrame],
    paths: Dict[str, Path],
    args: argparse.Namespace,
    dirs: Dict[str, Path],
) -> Dict[str, Any]:
    status("STAGE IV: piezoelectric regression")
    df = safe_read_csv(paths["piezoelectric"], required=False)
    if df is None or df.empty or "e_ij_max" not in df.columns:
        print("Piezoelectric CSV missing or e_ij_max missing. Skipping.")
        return {}

    if "formula" not in df.columns:
        raise KeyError("Piezoelectric CSV must contain 'formula'. You confirmed the current CSV has this column.")

    comp = featurize_composition_dataframe(df, "formula", dirs["features"] / "piezoelectric_formula_features_best_of_both.csv", args.rebuild_features)
    comp = add_predicted_symmetry_to_df(comp, shared, id_col="material_id", formula_col="formula")
    if getattr(args, "use_true_target_symmetry_priors", False):
        comp = add_true_target_symmetry_priors(comp, symmetry_col="symmetry")
        print("  Optional true target symmetry priors enabled for piezoelectric target table.", flush=True)
    # Correlation reanalysis: eps_ionic is the strongest dielectric prior for e_ij_max.
    # Therefore piezo receives predicted electronic + ionic dielectric priors; the
    # raw true dielectric tensor columns remain excluded by get_numeric_feature_columns.
    comp = merge_dielectric_predictions(comp, diel_pred, id_col="material_id", formula_col="formula", electronic_only=not args.piezo_use_ionic_prior)
    # Optional but recommended: predicted ferroelectric polarization supplies a
    # leakage-safe polar-distortion prior for e_ij_max. It is generated by the
    # ferroelectric model and then merged by formula, not by using true
    # polarization labels from the piezoelectric table.
    if getattr(args, "piezo_use_ferro_prior", True):
        comp = merge_ferroelectric_predictions(comp, ferro_pred, id_col="material_id", formula_col="formula")
    comp = add_formula_family_features(comp, formula_col="formula", prefix="piezo")
    comp = add_safe_physics_prior_interactions(comp, prefix="piezo")
    comp = add_correlation_guided_target_priors(comp, mode="piezo")
    # piezoelectric families seen in MP/COD analyses: mm2/3m, orthorhombic/
    # trigonal/tetragonal, Bi-Ti-O, perovskite-like and Aurivillius-like
    # chemistries.  These features are leakage-safe and target-specific.
    if getattr(args, "piezo_structural_family_features", True):
        before_struct = comp.shape[1]
        comp = add_piezo_high_response_structural_family_features(comp, formula_col="formula")
        print(f"  piezo structural-family features added: {before_struct} -> {comp.shape[1]} columns", flush=True)

    # Treat numerical noise below the physical threshold as zero before the
    # target transform. The target transform remains log10(e_ij_max + 1e-3).
    comp["e_ij_max"] = pd.to_numeric(comp["e_ij_max"], errors="coerce")
    comp.loc[comp["e_ij_max"] < PIEZO_ZERO_THRESHOLD, "e_ij_max"] = 0.0

    exclude = {
        "material_id", "formula", "symmetry", "max_direction", "strain_for_max",
        "d33_computed", "has_total_tensor", "has_ionic_tensor", "has_electronic_tensor", "has_elastic_data",
        "total", "ionic", "electronic", "e_ij_max",
    }
    feat_cols = get_numeric_feature_columns(comp, exclude=exclude, exclude_true_symmetry=True)
    feat_cols = remove_leakage_feature_names(feat_cols, mode="piezo")
    before_filter = len(feat_cols)
    feat_cols = filter_piezo_feature_columns(feat_cols)
    print(f"  piezo feature filter: {before_filter} -> {len(feat_cols)} leakage-safe compact features before target-aware selection", flush=True)

    pd.DataFrame({"feature": feat_cols}).to_csv(dirs["metrics"] / "piezoelectric_e_ij_max_final_feature_columns.csv", index=False)
    print(f"  piezoelectric:e_ij_max receives {len([c for c in feat_cols if c.startswith('pg_prob_')])} PG priors, "
          f"{len([c for c in feat_cols if c.startswith('crystal_sys_prob_')])} CS priors, "
          f"{'electronic + ionic dielectric priors' if args.piezo_use_ionic_prior else 'electronic dielectric features only'}, "
          f"and {'predicted ferroelectric-polarization priors' if args.piezo_use_ferro_prior else 'no ferroelectric priors'}.", flush=True)

    metrics, suite = train_regression_suite(
        comp, "e_ij_max", feat_cols, "formula",
        prefix="piezoelectric", regime="medium", args=args, dirs=dirs, seed=args.random_state + 300,
    )
    return {"e_ij_max": {"metrics": metrics, "suite": suite}}


# FERROELECTRIC

def add_ferro_numeric_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    mapping = {
        "Polarization": "polarization_uC_cm2",
        "Polar_bandgap": "polar_bandgap_eV",
        "Nonpolar_bandgap": "nonpolar_bandgap_eV",
        "Energy_diff": "energy_diff_eV_atom",
        "F_score": "f_score",
        "CL_score": "cl_score",
        "MAD_pseudo": "mad_pseudo_A",
        "MAD_relax": "mad_relax_A",
    }
    for old, new in mapping.items():
        if old in df.columns:
            df[new] = df[old].apply(clean_numeric_value)
    return df


def add_ferro_symmetry_pair_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["Polar_SG", "Nonpolar_SG", "Nonpolar_SG_pseudo"]:
        if c in df.columns:
            df[c] = df[c].fillna("unknown").astype(str)
    if "Polar_SG" in df.columns and "Nonpolar_SG" in df.columns:
        df["polar_nonpolar_same_sg"] = (df["Polar_SG"] == df["Nonpolar_SG"]).astype(int)
        df["polar_to_nonpolar_pair"] = df["Polar_SG"] + "__to__" + df["Nonpolar_SG"]
    cats = [c for c in ["Polar_SG", "Nonpolar_SG", "Nonpolar_SG_pseudo", "polar_to_nonpolar_pair"] if c in df.columns]
    if cats:
        df = pd.get_dummies(df, columns=cats, dummy_na=False)
    return df


def train_ferroelectric_regressors(
    shared: pd.DataFrame,
    diel_pred: Optional[pd.DataFrame],
    paths: Dict[str, Path],
    args: argparse.Namespace,
    dirs: Dict[str, Path],
) -> Tuple[Dict[str, Any], Optional[pd.DataFrame]]:
    status("STAGE V: ferroelectric regression")
    df = safe_read_csv(paths["ferroelectric"], required=False)
    if df is None or df.empty:
        print("Ferroelectric CSV missing. Skipping.")
        return {}, None
    if "Formula" not in df.columns:
        raise KeyError("Ferroelectric CSV must contain 'Formula'.")

    # Build numeric targets, but do NOT pass those target/path columns into
    # the composition featurizer. The featurizer preserves all incoming columns
    # in its cached CSV; passing Polarization, bandgap, F_score, CL_score,
    # MAD, or polar/nonpolar SG labels into it can silently leak target/path
    # information into the regression inputs.
    df = add_ferro_numeric_targets(df)

    ferro_identity = df[[c for c in ["Identifier", "Formula"] if c in df.columns]].copy()
    comp = featurize_composition_dataframe(
        ferro_identity,
        "Formula",
        dirs["features"] / "ferroelectric_formula_features_leakage_safe_best_of_both.csv",
        args.rebuild_features,
    )

    target_keep = [
        "Identifier", "Formula",
        "polarization_uC_cm2", "polar_bandgap_eV", "nonpolar_bandgap_eV",
        "energy_diff_eV_atom",
    ]
    target_keep = [c for c in target_keep if c in df.columns]
    if "Identifier" in comp.columns and "Identifier" in df.columns:
        comp = comp.merge(df[target_keep].drop_duplicates("Identifier"), on="Identifier", how="left", suffixes=("", "_target"))

    # Only predicted symmetry priors from Stage I are allowed. True polar/nonpolar
    # space groups, path scores, and MAD/relaxation descriptors are intentionally
    # excluded because they are ferroelectric-dataset labels rather than formula
    # descriptors available at screening time.
    comp = add_predicted_symmetry_to_df(comp, shared, id_col="Identifier", formula_col="Formula")
    comp = merge_dielectric_predictions(comp, diel_pred, id_col="Identifier", formula_col="Formula", electronic_only=True)
    comp = add_formula_family_features(comp, formula_col="Formula", prefix="ferro")
    comp = add_safe_physics_prior_interactions(comp, prefix="ferro")
    comp = add_correlation_guided_target_priors(comp, mode="ferro")

    exclude = {
        "Identifier", "Formula", "Theoretical",
        "Energy_diff", "Polarization", "F_score", "CL_score", "MAD_pseudo", "MAD_relax", "Polar_bandgap", "Nonpolar_bandgap",
        "polarization_uC_cm2", "polar_bandgap_eV", "nonpolar_bandgap_eV", "energy_diff_eV_atom",
        "f_score", "cl_score", "mad_pseudo_A", "mad_relax_A",
    }

    results = {}
    if "polarization_uC_cm2" in comp.columns and comp["polarization_uC_cm2"].notna().sum() >= 40:
        feat_cols = get_numeric_feature_columns(comp, exclude=exclude, exclude_true_symmetry=True)
        feat_cols = remove_leakage_feature_names(feat_cols, mode="ferro")
        pd.DataFrame({"feature": feat_cols}).to_csv(dirs["metrics"] / "ferroelectric_polarization_final_feature_columns.csv", index=False)
        print(f"  ferroelectric:polarization receives leakage-safe formula descriptors + predicted CS/PG + predicted electronic dielectric only ({len(feat_cols)} features).", flush=True)
        metrics, suite = train_regression_suite(
            comp, "polarization_uC_cm2", feat_cols, "Formula",
            prefix="ferroelectric_polarization", regime="small", args=args, dirs=dirs, seed=args.random_state + 410,
        )
        results["polarization_uC_cm2"] = {"metrics": metrics, "suite": suite}
        # Predict polarization for every ferroelectric-formula row. This creates
        # a leakage-safe polar-distortion prior that can later be merged into
        # piezoelectric e_ij_max by formula.
        try:
            comp["predicted_ferro_polarization_uC_cm2"] = predict_suite_on_dataframe(suite, comp, "polarization_uC_cm2")
            comp["predicted_ferro_polarization_uC_cm2"] = comp["predicted_ferro_polarization_uC_cm2"].clip(lower=0.0)
            comp["predicted_ferro_log10_polarization_plus1"] = np.log10(comp["predicted_ferro_polarization_uC_cm2"] + FERRO_POLARIZATION_OFFSET)
        except Exception as e:
            print(f"  Warning: could not export predicted ferro polarization prior: {e}", flush=True)

    if "polar_bandgap_eV" in comp.columns and comp["polar_bandgap_eV"].notna().sum() >= 40:
        feat_cols = get_numeric_feature_columns(comp, exclude=exclude, exclude_true_symmetry=True)
        feat_cols = remove_leakage_feature_names(feat_cols, mode="ferro")
        pd.DataFrame({"feature": feat_cols}).to_csv(dirs["metrics"] / "ferroelectric_polar_bandgap_final_feature_columns.csv", index=False)
        print(f"  ferroelectric:polar_bandgap receives leakage-safe formula descriptors + predicted CS/PG + predicted electronic dielectric only ({len(feat_cols)} features).", flush=True)
        metrics, suite = train_regression_suite(
            comp, "polar_bandgap_eV", feat_cols, "Formula",
            prefix="ferroelectric_polar_bandgap", regime="small", args=args, dirs=dirs, seed=args.random_state + 420,
        )
        results["polar_bandgap_eV"] = {"metrics": metrics, "suite": suite}
        try:
            comp["predicted_ferro_polar_bandgap_eV"] = predict_suite_on_dataframe(suite, comp, "polar_bandgap_eV")
            comp["predicted_ferro_polar_bandgap_eV"] = comp["predicted_ferro_polar_bandgap_eV"].clip(lower=0.0)
        except Exception as e:
            print(f"  Warning: could not export predicted ferro bandgap prior: {e}", flush=True)

    if args.include_ferro_energy and "energy_diff_eV_atom" in comp.columns and comp["energy_diff_eV_atom"].notna().sum() >= 40:
        feat_cols = get_numeric_feature_columns(comp, exclude=exclude, exclude_true_symmetry=True)
        feat_cols = remove_leakage_feature_names(feat_cols, mode="ferro")
        pd.DataFrame({"feature": feat_cols}).to_csv(dirs["metrics"] / "ferroelectric_energy_diff_final_feature_columns.csv", index=False)
        print(f"  ferroelectric:energy_diff receives leakage-safe formula descriptors + predicted CS/PG + predicted electronic dielectric only ({len(feat_cols)} features).", flush=True)
        metrics, suite = train_regression_suite(
            comp, "energy_diff_eV_atom", feat_cols, "Formula",
            prefix="ferroelectric_energy_diff", regime="small", args=args, dirs=dirs, seed=args.random_state + 430,
        )
        results["energy_diff_eV_atom"] = {"metrics": metrics, "suite": suite}
    else:
        print("Skipping energy_diff_eV_atom by default. Use --include-ferro-energy to enable this optional noisy target.")

    ferro_pred_cols = [c for c in comp.columns if c.startswith("predicted_ferro_")]
    ferro_pred = None
    if ferro_pred_cols:
        keep = [c for c in ["Identifier", "Formula"] if c in comp.columns] + ferro_pred_cols
        ferro_pred = comp[keep].copy()
        ferro_pred.to_csv(dirs["features"] / "ferroelectric_predicted_priors_for_piezo_best_of_both.csv", index=False)
        print(f"  exported {len(ferro_pred_cols)} predicted ferroelectric prior columns for piezoelectric e_ij_max.", flush=True)

    return results, ferro_pred


# MAIN

def build_shared_features(paths: Dict[str, Path], dirs: Dict[str, Path], args: argparse.Namespace) -> pd.DataFrame:
    status("Reading main point-group CSV")
    df = safe_read_csv(paths["point_groups"], required=True)
    if "formula" not in df.columns:
        raise KeyError("mp_alloys_point_groups.csv must contain 'formula'.")
    if "point_group" not in df.columns:
        raise KeyError("mp_alloys_point_groups.csv must contain 'point_group'.")
    return featurize_composition_dataframe(df, "formula", dirs["features"] / "shared_formula_features_best_of_both.csv", args.rebuild_features)




def apply_streamlined_high_accuracy_defaults(args: argparse.Namespace, overrides: Optional[Dict[str, Any]] = None) -> argparse.Namespace:
    """Set stable defaults that remove redundant fallback branches.

    The recent logs show that the best behavior comes from tree-dominant models,
    feature-family original descriptors, selected user/correlation priors,
    ordinal-regime experts for hard targets, and conservative component physics.
    The unstable/redundant validation-only branches are disabled by default here.
    """
    overrides = overrides or {}
    # Do not override an explicit user setting passed through run_pipeline(...).
    def _set(name: str, value: Any) -> None:
        if name not in overrides:
            setattr(args, name, value)

    _set("feature_family_selection", True)
    _set("two_branch_physics_compression", False)
    _set("run_compression_analysis", False)
    _set("compression_analysis_only", False)
    _set("three_stage_tail_moe", False)  # ordinal-regime MoE is retained; the older 3-stage MoE is redundant.
    _set("tail_gate_calibration", True)
    _set("residual_correction", False)   # validation residual correction often overfit the held-out tail.
    _set("tail_bias_strength", 0.14)
    _set("tail_bias_strength_ionic", 0.18)
    _set("tail_bias_strength_piezo", 0.12)
    _set("tail_bias_quantile_ionic", 0.85)
    _set("tail_bias_quantile_piezo", 0.85)
    _set("model_pruning_min_keep", 3)

    # Leaner model lists: remove repeated weak fallbacks while keeping diversity.
    _set("dielectric_classical_models", "lgbm_l2,lgbm_huber,lgbm_q80,lgbm_q90,lgbm_q95,extra_trees,extra_trees_deep,hist_gbr,xgb_tail,catboost")
    _set("reg_classical_models", "lgbm_l2,lgbm_huber,lgbm_q80,lgbm_q90,lgbm_q95,extra_trees,extra_trees_deep,hist_gbr,xgb_tail,catboost")

    # Feature budgets based on the best logs: do not compress main tree inputs.
    _set("max_features_dielectric", 520)
    _set("max_features_piezo", 300)
    _set("max_features_small", 170)
    _set("max_features_polar_bandgap", 190)
    _set("max_mandatory_family_features", 105)
    _set("max_external_selected_features", 80)
    _set("selected_feature_cap_eps_electronic", 40)
    _set("selected_feature_cap_eps_ionic", 60)
    _set("selected_feature_cap_eij", 70)
    _set("selected_feature_cap_polarization", 2)
    _set("selected_feature_cap_polar_bandgap", 80)
    _set("selected_feature_core_only", False)

    # More stable target treatment.
    _set("dielectric_outlier_quantile", 0.993)
    _set("dielectric_cap", 500.0)
    _set("dielectric_cap_mode", "remove")
    _set("piezo_remove_near_zero", True)
    _set("piezo_zero_floor", 1e-6)
    _set("piezo_cap_quantile", 0.99)
    _set("piezo_cap_mode", "clip")
    _set("ferro_polarization_cap_quantile", 0.99)
    _set("ferro_cap_mode", "clip")
    _set("ferro_outlier_quantile", 0.995)

    # Tail weights: strong enough to prevent shrinkage, but not so high that
    # validation specialists dominate the stacker.
    _set("tail_alpha_dielectric", 10.5)
    _set("tail_alpha_piezo", 18.0)
    _set("tail_alpha_ferro", 5.5)
    _set("underprediction_penalty", 0.34)
    _set("ionic_export_tail_uplift", True)
    _set("ionic_export_tail_uplift_strength", 0.16)

    # Keep the useful hard-target architecture.
    _set("ordinal_regime_moe", True)
    _set("symmetry_target_priors", True)
    _set("tail_gate_accept_tol", 1.010)
    _set("tail_gate_tail_mae_tol", 0.985)
    _set("tail_gate_tail_bias_tol", 0.970)
    _set("tail_gate_global_orig_tol", 1.030)
    _set("tail_gate_accept_quantile", 0.90)
    _set("piezo_hurdle_meta", True)
    _set("piezo_tail_experts", True)
    _set("interpretation_bias", True)
    _set("interpretation_bias_weighting", True)
    _set("ionic_original_scale_aux", True)
    _set("ionic_component_consistency_correction", True)
    _set("pretrain_total_for_ionic", True)
    return args

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("formula-screened functional-material ML training pipeline")

    p.add_argument("--base-dir", type=str, default="./mp_output")
    p.add_argument("--rebuild-features", action="store_true")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--val-size", type=float, default=0.15)

    p.add_argument("--max-features-cls", type=int, default=280)
    p.add_argument("--max-features-cs-head", type=int, default=220)
    p.add_argument("--max-features-pg-head", type=int, default=280)
    p.add_argument("--calibrate-classification", action="store_true")
    p.add_argument("--pg-hierarchy-mask", type=str, default="topk", choices=["none", "topk"])
    p.add_argument("--pg-hierarchy-topk", type=int, default=2)
    p.add_argument("--functional-direct-weight", type=float, default=0.35)

    # Regression feature selection/reduction.
    p.add_argument("--reg-reduction-method", type=str, default="none", choices=["none", "pca", "pls"])
    p.add_argument("--dielectric-reduction-method", type=str, default="none", choices=["none", "pca", "pls"])
    p.add_argument("--piezo-reduction-method", type=str, default="none", choices=["none", "pca", "pls"])
    p.add_argument("--small-reg-reduction-method", type=str, default="none", choices=["none", "pca", "pls"])
    p.add_argument("--reg-reduced-dim", type=int, default=96)
    p.add_argument("--dielectric-reduced-dim", type=int, default=128)
    p.add_argument("--small-reg-dim", type=int, default=80)
    p.add_argument("--max-features-reg", type=int, default=460)
    p.add_argument("--max-features-piezo", type=int, default=320)
    p.add_argument("--max-features-dielectric", type=int, default=520)
    p.add_argument("--max-features-small", type=int, default=160)
    p.add_argument("--max-features-polar-bandgap", type=int, default=180,
                   help="Feature budget for polar_bandgap_eV. Restores the stronger 180-feature setting while keeping polarization compact.")
    p.add_argument("--feature-family-selection", action=argparse.BooleanOptionalAction, default=True,
                   help="Use target-specific feature-family selection: mandatory physics/priors are protected and remaining descriptors are selected within chemistry/electronic/symmetry families. No global PCA is used.")
    p.add_argument("--max-mandatory-family-features", type=int, default=140,
                   help="Maximum number of protected mandatory physics/high-response prior columns kept before family selection fills the remaining budget.")
    p.add_argument("--use-selected-feature-csvs", action=argparse.BooleanOptionalAction, default=True,
                   help="Use user-provided target-correlation CSV files as leakage-safe priority features in the family selector.")
    p.add_argument("--selected-feature-csv-dir", type=str, default="",
                   help="Directory containing eij_max_selected_top_features.csv, epsilon_i_selected_top_features.csv, etc. If empty, current directory, base dir, ml_results folders, and /mnt/data are searched.")
    p.add_argument("--selected-feature-core-only", action="store_true", default=False,
                   help="Use only rows marked selected_core in the uploaded selected-feature CSV files.")
    p.add_argument("--max-external-selected-features", type=int, default=80,
                   help="Maximum safe uploaded selected features to prioritize per target.")
    p.add_argument("--selected-feature-caps", type=str, default="",
                   help="Optional per-target selected feature caps, e.g. eps_ionic_avg:35,e_ij_max:70,polarization_uC_cm2:35,polar_bandgap_eV:80")
    p.add_argument("--selected-feature-cap-eps-electronic", type=int, default=40)
    p.add_argument("--selected-feature-cap-eps-ionic", type=int, default=60)
    p.add_argument("--selected-feature-cap-eij", type=int, default=70)
    p.add_argument("--selected-feature-cap-polarization", type=int, default=35)
    p.add_argument("--selected-feature-cap-polar-bandgap", type=int, default=80)

    p.add_argument("--original-scale-ensemble-selection", action="store_true", default=True,
                   help="Select eps_i/eps_total/e_ij_max ensembles by original-scale validation tail score.")
    p.add_argument("--no-original-scale-ensemble-selection", dest="original_scale_ensemble_selection", action="store_false")
    p.add_argument("--allow-original-scale-selector-for-piezo", action="store_true")
    p.add_argument("--allow-original-scale-selector-for-ionic", action="store_true", default=False,
                   help="Experimental. Disabled by default because it can reduce held-out eps_i performance.")
    p.add_argument("--original-scale-selector-accept-tol", type=float, default=0.985)

    p.add_argument("--tail-ratio-calibration", action="store_true", default=True,
                   help="Enable validation-fitted original-scale tail-ratio calibration for eps_i and e_ij_max.")
    p.add_argument("--no-tail-ratio-calibration", dest="tail_ratio_calibration", action="store_false")
    p.add_argument("--tail-ratio-strength-ionic", type=float, default=0.45)
    p.add_argument("--tail-ratio-strength-piezo", type=float, default=0.35)
    p.add_argument("--monotone-original-calibration", action=argparse.BooleanOptionalAction, default=True,
                   help="Apply guarded isotonic original-scale calibration for eps_i and e_ij_max.")
    p.add_argument("--monotone-tail-weight-alpha", type=float, default=3.0)
    p.add_argument("--monotone-blend-grid", type=str, default="0.20,0.35,0.50,0.65")
    p.add_argument("--monotone-accept-tol", type=float, default=0.995)
    p.add_argument("--monotone-transformed-tol", type=float, default=1.025)
    p.add_argument("--monotone-tail-mae-tol", type=float, default=0.985)
    p.add_argument("--monotone-bias-tol", type=float, default=0.98)
    p.add_argument("--monotone-clip-percentile", type=float, default=99.2)
    p.add_argument("--ionic-residual-base-weight", type=float, default=0.72,
                   help="Base weight of total-minus-electronic residual in exported ionic prior.")
    p.add_argument("--ionic-residual-tail-extra", type=float, default=0.23,
                   help="Additional residual weight for high predicted ionic tail.")
    p.add_argument("--eij-selected-features-csv", type=str, default="")
    p.add_argument("--epsilon-e-selected-features-csv", type=str, default="")
    p.add_argument("--epsilon-i-selected-features-csv", type=str, default="")
    p.add_argument("--polarization-selected-features-csv", type=str, default="")
    p.add_argument("--polar-bandgap-selected-features-csv", type=str, default="")
    p.add_argument("--chem-features-electronic", type=int, default=100)
    p.add_argument("--chem-features-ionic", type=int, default=220)
    p.add_argument("--chem-features-total", type=int, default=180)
    p.add_argument("--chem-features-piezo", type=int, default=220)
    p.add_argument("--chem-features-polarization", type=int, default=120)
    p.add_argument("--chem-features-polar-bandgap", type=int, default=160)
    p.add_argument("--chem-features-default", type=int, default=160)
    p.add_argument("--chem-pca-electronic", type=int, default=48)
    p.add_argument("--chem-pca-ionic", type=int, default=72)
    p.add_argument("--chem-pca-total", type=int, default=64)
    p.add_argument("--chem-pca-piezo", type=int, default=56)
    p.add_argument("--chem-pca-polarization", type=int, default=36)
    p.add_argument("--chem-pca-polar-bandgap", type=int, default=48)
    p.add_argument("--chem-pca-default", type=int, default=48)

    p.add_argument("--dielectric-component-training", action="store_true", default=True)
    p.add_argument("--dielectric-cap", type=float, default=500.0)
    p.add_argument("--dielectric-cap-mode", type=str, default="remove", choices=["none", "remove", "clip"])
    p.add_argument("--dielectric-outlier-quantile", type=float, default=0.993)
    p.add_argument("--piezo-outlier-quantile", type=float, default=None,
                   help="Optional extra quantile removal before e_ij_max training. Default None because piezo already uses controlled q99 clipping.")
    p.add_argument("--piezo-structural-family-features", action=argparse.BooleanOptionalAction, default=True,
                   help="Add compact high-response structural-family features for e_ij_max: mm2/3m/4mm/6mm, orthorhombic/trigonal/tetragonal, Bi-Ti-O, perovskite-like and Aurivillius-like chemistry blocks.")
    p.add_argument("--ferro-outlier-quantile", type=float, default=None,
                   help="Optional quantile removal for ferroelectric targets. Default None to avoid removing scarce ferro samples.")

    p.add_argument("--dielectric-classical-models", type=str, default="lgbm_l2,lgbm_huber,lgbm_q80,lgbm_q90,lgbm_q95,extra_trees,extra_trees_deep,hist_gbr,xgb_tail,catboost")
    p.add_argument("--reg-classical-models", type=str, default="lgbm_a,lgbm_b,lgbm_huber,lgbm_q80,lgbm_q90,lgbm_q95,extra_trees,extra_trees_deep,hist_gbr,xgb,xgb_tail,catboost")
    p.add_argument("--include-ferro-energy", action="store_true")
    p.add_argument("--allow-property-features", action="store_true")
    p.add_argument("--use-true-target-symmetry-priors", action="store_true", default=True,
                   help="Use true point-group/crystal-system parsed from target-table symmetry strings when available. This is structure-known benchmarking, not pure formula-only screening.")
    p.add_argument("--strict-formula-screening", dest="use_true_target_symmetry_priors", action="store_false",
                   help="Disable true target-table symmetry priors and use only predicted CS/PG probabilities.")
    p.add_argument("--symmetry-target-priors", action="store_true", default=False,
                   help="Experimental: append train-split target-statistic priors from CS/PG probabilities. Disabled by default because exported cascade predictions need identical feature transforms.")
    p.add_argument("--disable-symmetry-target-priors", dest="symmetry_target_priors", action="store_false")
    p.add_argument("--driver-analysis-json", type=str, default=None,
                   help="Path to five_target_driver_analysis_summary.json used to build interpretation-bias priors.")
    p.add_argument("--generate-driver-analysis", action=argparse.BooleanOptionalAction, default=True,
                   help="Before training, run create_target_influence_driver_jsons.py when needed to create driver JSONs and selected-feature CSVs.")
    p.add_argument("--force-generate-driver-analysis", action="store_true", default=False,
                   help="Regenerate target_influence_analysis_summary.json, five_target_driver_analysis_summary.json, and selected-feature CSVs even if they already exist.")
    p.add_argument("--driver-analysis-script", type=str, default="",
                   help="Path to create_target_influence_driver_jsons.py. If empty, the pipeline searches next to the pipeline file, cwd, base_dir, and /mnt/data.")
    p.add_argument("--driver-analysis-output-dir", type=str, default="",
                   help="Output directory for generated JSON/CSV analysis files. Default: base_dir/ml_results/metrics.")
    p.add_argument("--driver-analysis-top-n-features", type=int, default=80,
                   help="Number of top target-correlated features stored per target by the driver-analysis generator.")
    p.add_argument("--interpretation-bias", action="store_true", default=True,
                   help="Append expert-prior features from robust target-driver analysis after feature selection.")
    p.add_argument("--disable-interpretation-bias", dest="interpretation_bias", action="store_false",
                   help="Disable analysis-derived element/chemical/symmetry enrichment priors.")
    p.add_argument("--interpretation-bias-weighting", action="store_true", default=True,
                   help="Increase sample weights for high-prior samples in difficult upper-tail targets.")
    p.add_argument("--disable-interpretation-bias-weighting", dest="interpretation_bias_weighting", action="store_false")
    p.add_argument("--interpretation-bias-weight-strength", type=float, default=0.75)
    p.add_argument("--interpretation-bias-clip", type=float, default=5.0)
    p.add_argument("--piezo-use-ionic-prior", action="store_true", default=True,
                   help="Use predicted eps_ionic_avg as an e_ij_max prior, as indicated by target-correlation analysis.")
    p.add_argument("--piezo-electronic-only", dest="piezo_use_ionic_prior", action="store_false",
                   help="Disable ionic/total dielectric priors for piezo and use predicted electronic dielectric only.")
    p.add_argument("--piezo-use-ferro-prior", action="store_true", default=True,
                   help="Use predicted ferroelectric polarization/bandgap priors for e_ij_max.")
    p.add_argument("--disable-piezo-ferro-prior", dest="piezo_use_ferro_prior", action="store_false",
                   help="Disable predicted ferroelectric priors for e_ij_max.")
    p.add_argument("--piezo-hurdle-meta", action="store_true", default=True,
                   help="Append leakage-safe OOF high-response classifier probabilities to e_ij_max regressors.")
    p.add_argument("--disable-piezo-hurdle-meta", dest="piezo_hurdle_meta", action="store_false",
                   help="Disable leakage-safe e_ij_max hurdle meta-features.")
    p.add_argument("--piezo-tail-experts", action="store_true", default=True,
                   help="Add tail-focused LightGBM/ExtraTrees experts for e_ij_max.")
    p.add_argument("--disable-piezo-tail-experts", dest="piezo_tail_experts", action="store_false",
                   help="Disable e_ij_max tail-focused expert regressors.")
    p.add_argument("--piezo-remove-near-zero", action="store_true", default=True,
                   help="Remove near-zero e_ij_max samples before log regression instead of keeping them as zeros.")
    p.add_argument("--keep-piezo-near-zero", dest="piezo_remove_near_zero", action="store_false",
                   help="Keep near-zero e_ij_max samples and map them to zero before log transform.")
    p.add_argument("--piezo-zero-floor", type=float, default=1e-6)
    p.add_argument("--piezo-cap-quantile", type=float, default=0.99)
    p.add_argument("--piezo-cap-mode", type=str, default="clip", choices=["clip", "remove", "none"])
    p.add_argument("--ferro-polarization-cap-quantile", type=float, default=0.990)
    p.add_argument("--ferro-cap-mode", type=str, default="clip", choices=["clip", "remove", "none"])
    p.add_argument("--tail-bias-strength", type=float, default=0.25)
    p.add_argument("--tail-gate-calibration", action="store_true", default=False,
                   help="Optional tail-gate calibration. Disabled by default because validation-gate acceptance can worsen held-out original-scale metrics.")
    p.add_argument("--ordinal-regime-moe", action=argparse.BooleanOptionalAction, default=True,
                   help="Add q75/q90/q95 ordinal gates, regime-specific regressors, and isotonic original-scale calibration for eps_i, P, and e_ij_max.")
    p.add_argument("--disable-tail-gate-calibration", dest="tail_gate_calibration", action="store_false")
    p.add_argument("--tail-bias-strength-ionic", type=float, default=0.24)
    p.add_argument("--tail-bias-strength-piezo", type=float, default=0.18)
    p.add_argument("--tail-bias-quantile-ionic", type=float, default=0.85)
    p.add_argument("--tail-bias-quantile-piezo", type=float, default=0.85)
    p.add_argument("--tail-gate-min-pos", type=int, default=18)
    p.add_argument("--tail-gate-accept-tol", type=float, default=1.010)
    p.add_argument("--tail-gate-tail-mae-tol", type=float, default=0.985)
    p.add_argument("--tail-gate-tail-bias-tol", type=float, default=0.970)
    p.add_argument("--tail-gate-global-orig-tol", type=float, default=1.030)
    p.add_argument("--tail-gate-accept-quantile", type=float, default=0.90)
    p.add_argument("--stacking-fallback-tol", type=float, default=1.015,
                   help="Use top-model weighted fallback if validation stacker MAE is worse than best single model times this factor.")
    p.add_argument("--stacking-fallback-topk", type=int, default=4,
                   help="Number of strongest validation models used by stacker fallback.")


    args, _ = p.parse_known_args()
    return args


def run_pipeline(
    base_dir: str = "./mp_output",
    rebuild_features: bool = False,
    random_state: int = RANDOM_STATE,
    use_matminer: bool = True,
    **overrides: Any,
) -> Dict[str, Any]:
    """Notebook-friendly entry point.

    This keeps the same output folder and file names as the previous pipeline
    (ml_results).  It is safe to call from a Jupyter cell without parsing the
    notebook kernel arguments.
    """
    args = parse_args()
    args.base_dir = base_dir
    args.rebuild_features = rebuild_features
    args.random_state = random_state

    # Recent runs show that PCA/physics-branch compression worsened eps_i and P,
    # while e_ij_max only improved when the extreme upper tail was controlled.
    if "two_branch_physics_compression" not in overrides:
        args.two_branch_physics_compression = False
    if "reg_reduction_method" not in overrides:
        args.reg_reduction_method = "none"
    if "dielectric_reduction_method" not in overrides:
        args.dielectric_reduction_method = "none"
    if "piezo_reduction_method" not in overrides:
        args.piezo_reduction_method = "none"
    if "small_reg_reduction_method" not in overrides:
        args.small_reg_reduction_method = "none"
    if "piezo_cap_quantile" not in overrides:
        args.piezo_cap_quantile = 0.99
    if "piezo_cap_mode" not in overrides:
        args.piezo_cap_mode = "clip"

    # main() passes parsed CLI defaults as overrides with None/empty-string values.
    if ("driver_analysis_json" not in overrides) or (overrides.get("driver_analysis_json") in [None, "", "None"]):
        for _p in [
            Path("/mnt/data/target_influence_analysis_summary.json"),
            Path("/mnt/data/five_target_driver_analysis_summary.json"),
            Path(args.base_dir) / "target_influence_analysis_summary.json",
            Path(args.base_dir) / "five_target_driver_analysis_summary.json",
            Path(args.base_dir) / "ml_results" / "metrics" / "target_influence_analysis_summary.json",
            Path(args.base_dir) / "ml_results" / "metrics" / "five_target_driver_analysis_summary.json",
        ]:
            if _p.exists():
                args.driver_analysis_json = str(_p)
                overrides.pop("driver_analysis_json", None)
                break
    if ("selected_feature_csv_dir" not in overrides) or (overrides.get("selected_feature_csv_dir") in [None, "", "None"]):
        if any((Path("/mnt/data") / name).exists() for name in [
            "eij_max_selected_top_features.csv",
            "epsilon_i_selected_top_features.csv",
            "epsilon_e_selected_top_features.csv",
            "polarization_selected_top_features.csv",
            "polar_bandgap_selected_top_features.csv",
        ]):
            args.selected_feature_csv_dir = "/mnt/data"
            overrides.pop("selected_feature_csv_dir", None)

    args.max_mandatory_eps_electronic = getattr(args, "max_mandatory_eps_electronic", 90)
    args.max_mandatory_eps_ionic = getattr(args, "max_mandatory_eps_ionic", 115)
    args.max_mandatory_eps_total = getattr(args, "max_mandatory_eps_total", 110)
    args.max_mandatory_polarization = getattr(args, "max_mandatory_polarization", 70)
    args.max_mandatory_polar_bandgap = getattr(args, "max_mandatory_polar_bandgap", 70)
    args.max_mandatory_eij = getattr(args, "max_mandatory_eij", 125)
    args.approximate_selected_feature_matching = getattr(args, "approximate_selected_feature_matching", True)
    args.max_approx_matches_per_selected_feature = getattr(args, "max_approx_matches_per_selected_feature", 2)
    args.pretrain_total_for_ionic = getattr(args, "pretrain_total_for_ionic", True)

    for k, v in overrides.items():
        if hasattr(args, k):
            setattr(args, k, v)
        else:
            setattr(args, k, v)
    if getattr(args, "streamlined_high_accuracy", True):
        args = apply_streamlined_high_accuracy_defaults(args, overrides)
    global MATMINER_AVAILABLE
    if not use_matminer:
        MATMINER_AVAILABLE = False

    set_seed(args.random_state)
    set_plot_style()

    base = Path(args.base_dir)
    dirs = setup_dirs(base)
    paths = setup_paths(base)

    # selected-feature CSVs before training when the generator script is present.
    generated_driver_files = maybe_generate_driver_analysis_files(base, dirs, args)

    # Clear cached driver-analysis after generation/path update so the loader
    # reads the fresh JSON file.
    global _DRIVER_ANALYSIS_CACHE
    _DRIVER_ANALYSIS_CACHE = {"loaded": False, "data": None, "path": None}

    # These features are used only as leakage-safe priority features; self-target
    # cached predictions are filtered out automatically.
    load_user_selected_feature_lists(args, base)

    status("Starting formula-screened functional-material ML pipeline")
    print(f"Input:  {base.resolve()}")
    print(f"Output: {dirs['results'].resolve()}")
    print(f"Device: {DEVICE}")
    print(f"LightGBM available: {LIGHTGBM_AVAILABLE}")
    print(f"Matminer available: {MATMINER_AVAILABLE}")
    print("Architecture: formula descriptors -> binary CS/PG relevance -> dielectric component regression -> ferro regression -> piezo regression")
    print(f"Regression reduction: dielectric={args.dielectric_reduction_method}, piezo={args.piezo_reduction_method}, small={args.small_reg_reduction_method}")
    print(f"Two-branch physics compression: {getattr(args, 'two_branch_physics_compression', True)} | chemistry reducer={getattr(args, 'two_branch_chem_reduction', 'pca')}")
    print(f"Dielectric: component_training={args.dielectric_component_training}, cap={args.dielectric_cap} ({args.dielectric_cap_mode})")
    print("Regression priors: predicted CS/PG probabilities are supplied to all regressions; piezo uses predicted ionic dielectric + predicted ferroelectric polarization by default; ferro uses predicted electronic dielectric only.")
    print(f"Learning curves saved to: {dirs['figures']}")
    print("Guardrails: target-isolated recovery plus guarded monotone original-scale calibration for eps_i and e_ij_max; stable dielectric/ferro branches are preserved.")
    print("Feature cache: cached matminer CSVs are reused; fast driver/domain features plus interpretation-bias priors are refreshed before training.")

    shared_base = build_shared_features(paths, dirs, args)
    cls_bundle, shared = train_point_group_classifier(shared_base, dirs, args)
    func_bundle, shared = add_functional_predictions_from_pg(shared, dirs["metrics"])

    diel_bundle, diel_pred, diel_suites = train_dielectric_regressor(shared, paths, args, dirs)
    if diel_pred is not None:
        shared = merge_dielectric_predictions(shared, diel_pred, id_col="material_id", formula_col="formula")
        shared.to_csv(dirs["features"] / "shared_labeled_with_symmetry_and_dielectric_priors_best_of_both.csv", index=False)

    ferro_results, ferro_pred = train_ferroelectric_regressors(shared, diel_pred, paths, args, dirs)
    piezo_results = train_piezoelectric_regressors(shared, diel_pred, ferro_pred, paths, args, dirs)

    summary = {
        "classification": cls_bundle.get("metrics", {}),
        "functional": func_bundle.get("metrics", {}),
        "dielectric": metrics_only_results(diel_bundle),
        "piezoelectric": metrics_only_results(piezo_results),
        "ferroelectric": metrics_only_results(ferro_results),
        "generated_driver_analysis_files": make_json_safe(generated_driver_files),
        "driver_analysis_json_used": getattr(args, "driver_analysis_json", None),
        "selected_feature_csv_dir_used": getattr(args, "selected_feature_csv_dir", None),
        "notes": [
            "The pipeline can generate driver-analysis JSONs and selected-feature CSVs before training when those files are missing or --force-generate-driver-analysis is used.",
            "Cached matminer CSVs are reused and refreshed with updated fast driver/domain features before training.",
            "Interpretation-bias priors from target-driver analysis are appended after feature selection.",
            "Enhanced regression uses correlation-guided prior engineering, blended F/MI/ExtraTrees nonlinear feature selection, tree-dominant ensembles, conservative tail experts, validation stacking, and guarded residual correction.",
            "Dielectric is trained as electronic and ionic residual components, with optional total-direct ensemble.",
            "Piezoelectric e_ij_max uses log10(e_ij_max + 1e-3), predicted point-group probabilities, predicted eps_ionic_avg, predicted ferroelectric polarization priors, compact PG filtering, non-negative stacking, tail experts, validation model pruning, and leakage-safe hurdle meta-features; noisy tail-gate calibration is disabled by default.",
            "Target-specific feature-family selection protects mandatory crystallographic, high-response, and dielectric priors while selecting chemistry descriptors within physical families.",
            "Learning curves, parity plots, residual plots, prediction distributions, and range-wise MAE plots are written as PNG files to the figures directory.",
        ],
    }
    save_json(summary, dirs["metrics"] / "pipeline_summary_formula_screened_high_accuracy.json")

    status("FORMULA-SCREENED PIPELINE COMPLETE")
    print(f"Features: {dirs['features']}")
    print(f"Models:   {dirs['models']}")
    print(f"Metrics:  {dirs['metrics']}")
    print(f"Figures:  {dirs['figures']}")
    print(f"Reports:  {dirs['reports']}")
    return summary

# Preserve the baseline definitions before applying coupled dielectric-piezo
# refinements used by both notebook imports and direct script execution.

_coupled_base_apply_streamlined_high_accuracy_defaults = apply_streamlined_high_accuracy_defaults
_coupled_base_merge_dielectric_predictions = merge_dielectric_predictions
_coupled_base_add_dielectric_component_features = add_dielectric_component_features
_coupled_base_apply_validation_tail_ratio_calibration = apply_validation_tail_ratio_calibration


def apply_streamlined_high_accuracy_defaults(args: argparse.Namespace, overrides: Optional[Dict[str, Any]] = None) -> argparse.Namespace:
    args = _coupled_base_apply_streamlined_high_accuracy_defaults(args, overrides)
    overrides = overrides or {}
    def _set(name: str, value: Any) -> None:
        if name not in overrides:
            setattr(args, name, value)

    # Keep the stable architecture, but make the coupled dielectric-piezo prior
    # explicit instead of hiding it inside one blended eps_i column.
    _set("selected_feature_cap_eps_ionic", 70)
    _set("selected_feature_cap_eij", 70)
    _set("tail_alpha_dielectric", 12.5)
    _set("tail_alpha_piezo", 20.0)
    _set("tail_ratio_strength_ionic", 0.58)
    _set("tail_ratio_strength_piezo", 0.46)
    _set("ionic_residual_base_weight", 0.76)
    _set("ionic_residual_tail_extra", 0.18)
    _set("ionic_export_tail_uplift_strength", 0.12)
    _set("underprediction_penalty", 0.42)
    # Let the tail calibrator apply to a wider predicted-tail region.  The gate
    # remains validation accepted, so it is not blindly forced.
    _set("tail_ratio_quantile_ionic", 0.82)
    _set("tail_ratio_quantile_piezo", 0.80)
    _set("tail_ratio_global_tol_ionic", 1.055)
    _set("tail_ratio_global_tol_piezo", 1.045)
    _set("tail_ratio_max_factor_ionic", 2.80)
    _set("tail_ratio_max_factor_piezo", 2.10)
    return args


def add_dielectric_component_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep direct/residual/blended ionic priors as separate coupled signals."""
    df = _coupled_base_add_dielectric_component_features(df)

    # Keep separated ionic estimates visible to piezo because direct eps_i is
    # often better ranked, residual eps_i is often better scaled, and blended
    # eps_i is the exported compromise.
    ionic_sources = [
        "predicted_eps_ionic_avg",
        "predicted_eps_ionic_avg_direct",
        "predicted_eps_ionic_avg_from_total_residual",
    ]
    elec = None
    if "predicted_eps_electronic_avg" in df.columns:
        elec = pd.to_numeric(df["predicted_eps_electronic_avg"], errors="coerce").fillna(0.0).clip(lower=0.0).values.astype(float)

    available = []
    for c in ionic_sources:
        if c not in df.columns:
            continue
        x = pd.to_numeric(df[c], errors="coerce").fillna(0.0).clip(lower=0.0).values.astype(float)
        available.append(c)
        safe = c.replace("predicted_eps_", "eps_").replace("_avg", "").replace("_from_total_residual", "_residual")
        df[f"log10_{c}"] = np.log10(x + DIELECTRIC_LOG_OFFSET)
        df[f"sqrt_{c}"] = np.sqrt(x)
        df[f"tail_gate_{c}"] = 1.0 / (1.0 + np.exp(-5.0 * (np.log10(x + DIELECTRIC_LOG_OFFSET) - np.nanmedian(np.log10(x + DIELECTRIC_LOG_OFFSET)))))
        if elec is not None:
            df[f"{c}_to_elec"] = x / (elec + 1e-9)
        # piezo-specific aliases make these features survive the leakage-safe
        # compact filter and family selector.
        df[f"piezo_coupled_log_{safe}"] = np.log10(x + DIELECTRIC_LOG_OFFSET)
        df[f"piezo_coupled_tail_{safe}"] = df[f"tail_gate_{c}"]

    if "predicted_eps_ionic_avg_direct" in df.columns and "predicted_eps_ionic_avg_from_total_residual" in df.columns:
        direct = pd.to_numeric(df["predicted_eps_ionic_avg_direct"], errors="coerce").fillna(0.0).clip(lower=0.0).values.astype(float)
        residual = pd.to_numeric(df["predicted_eps_ionic_avg_from_total_residual"], errors="coerce").fillna(0.0).clip(lower=0.0).values.astype(float)
        df["piezo_coupled_residual_minus_direct_eps_i"] = residual - direct
        df["piezo_coupled_residual_to_direct_eps_i"] = residual / (direct + 1e-9)
        df["piezo_coupled_log_residual_to_direct_eps_i"] = np.log10((residual + DIELECTRIC_LOG_OFFSET) / (direct + DIELECTRIC_LOG_OFFSET))
        disagreement_gate = 1.0 / (1.0 + np.exp(-3.0 * df["piezo_coupled_log_residual_to_direct_eps_i"].values))
        df["piezo_coupled_eps_i_disagreement_gate"] = disagreement_gate

    # Interaction terms with the most stable high-response gates.
    gate_cols = [
        "driver_high_eij_score", "driver_high_eps_ionic_score", "driver_ionic_softness_score",
        "driver_polar_softness_score", "pg_prior_piezoelectric_allowed",
        "functional_prob_piezoelectric_allowed", "point_group_confidence",
        "d0_cation_fraction", "lone_pair_cation_fraction", "oxide_d0_interaction",
        "nitride_d0_interaction", "oxide_lone_pair_interaction", "high_response_bias_score",
    ]
    for src in available:
        log_col = f"log10_{src}"
        tail_col = f"tail_gate_{src}"
        if log_col not in df.columns or tail_col not in df.columns:
            continue
        for gate_col in gate_cols:
            if gate_col not in df.columns:
                continue
            g = pd.to_numeric(df[gate_col], errors="coerce").fillna(0.0).values.astype(float)
            safe_src = src.replace("predicted_eps_", "eps_").replace("_avg", "")
            safe_gate = gate_col.replace(" ", "_").replace("/", "_")
            df[f"piezo_coupled_{safe_src}_log_x_{safe_gate}"] = df[log_col].values * g
            df[f"piezo_coupled_{safe_src}_tail_x_{safe_gate}"] = df[tail_col].values * g

    return df.replace([np.inf, -np.inf], np.nan)


def merge_dielectric_predictions(
    target: pd.DataFrame,
    diel_pred: Optional[pd.DataFrame],
    id_col: str,
    formula_col: str,
    electronic_only: bool = False,
) -> pd.DataFrame:
    """Pass separated ionic priors to downstream piezo models.

    Direct eps_i is good for ranking, residual eps_i is better for magnitude, and
    their disagreement is an important uncertainty/tail signal.
    """
    target = target.copy()
    if diel_pred is None or len(diel_pred) == 0:
        return target

    if electronic_only:
        keep_value_cols = ["predicted_eps_electronic_avg"]
    else:
        keep_value_cols = [
            "predicted_eps_total_avg",
            "predicted_eps_total_avg_direct",
            "predicted_eps_total_avg_pre_for_ionic",
            "predicted_eps_electronic_avg",
            "predicted_eps_ionic_avg",
            "predicted_eps_ionic_avg_direct",
            "predicted_eps_ionic_avg_from_total_residual",
            "log10_predicted_eps_ionic_avg",
        ]
    pred_cols = ["material_id", "formula"] + keep_value_cols
    pred_cols = [c for c in pred_cols if c in diel_pred.columns]

    if id_col in target.columns and "material_id" in diel_pred.columns:
        target = target.merge(diel_pred[pred_cols].drop_duplicates("material_id"), left_on=id_col, right_on="material_id", how="left", suffixes=("", "_diel"))
        target = target.drop(columns=["material_id_diel", "formula_diel"], errors="ignore")

    val_cols = [c for c in pred_cols if c not in ["material_id", "formula"]]
    if formula_col in target.columns and "formula" in diel_pred.columns and val_cols:
        avg = diel_pred.groupby("formula")[val_cols].mean().reset_index().rename(columns={"formula": formula_col})
        target = target.merge(avg, on=formula_col, how="left", suffixes=("", "_formula"))
        for c in val_cols:
            fc = f"{c}_formula"
            if fc in target.columns:
                if c not in target.columns:
                    target[c] = np.nan
                target[c] = target[c].fillna(target[fc])
                target = target.drop(columns=[fc], errors="ignore")

    for c in val_cols:
        if c in target.columns:
            target[c] = target[c].fillna(diel_pred[c].median())

    target = add_dielectric_component_features(target)

    if electronic_only:
        drop_cols = [c for c in target.columns if (
            c.startswith("predicted_eps_ionic")
            or c.startswith("predicted_eps_total")
            or c.startswith("log10_predicted_eps_ionic")
            or c.startswith("log10_predicted_eps_total")
            or c.startswith("sqrt_predicted_eps_ionic")
            or c.startswith("tail_gate_predicted_eps_ionic")
            or c.startswith("predicted_dielectric_ionic")
            or c.startswith("predicted_dielectric_elec_frac")
            or c.startswith("confidence_weighted_dielectric")
            or c.startswith("dielectric_total_x_pg_prior_")
            or c.startswith("piezo_coupled_")
        )]
        target = target.drop(columns=drop_cols, errors="ignore")

    return target


def apply_validation_tail_ratio_calibration(
    pred_val_t: np.ndarray,
    pred_test_t: np.ndarray,
    y_val_original: np.ndarray,
    target: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Two-threshold original-scale tail calibration.

    Uses the validation true upper tail to estimate magnitude compression, then
    applies a smooth multiplier to the predicted upper tail. The gate starts
    earlier and has a high-tail boost so q90/q95 shrinkage is corrected more
    effectively, while an explicit validation global-MAE guard prevents
    uncontrolled inflation.
    """
    info: Dict[str, Any] = {"used": False}
    if target not in ["eps_ionic_avg", "e_ij_max"] or not getattr(args, "tail_ratio_calibration", True):
        return pred_val_t, pred_test_t, info
    try:
        pv_orig = inverse_transform_target(pred_val_t, target)
        pt_orig = inverse_transform_target(pred_test_t, target)
        yv = np.asarray(y_val_original, dtype=float)
        if len(yv) < 30:
            return pred_val_t, pred_test_t, info
        q = float(getattr(args, "tail_ratio_quantile_ionic", 0.82)) if target == "eps_ionic_avg" else float(getattr(args, "tail_ratio_quantile_piezo", 0.80))
        strength = float(getattr(args, "tail_ratio_strength_ionic", 0.58)) if target == "eps_ionic_avg" else float(getattr(args, "tail_ratio_strength_piezo", 0.46))
        global_tol = float(getattr(args, "tail_ratio_global_tol_ionic", 1.055)) if target == "eps_ionic_avg" else float(getattr(args, "tail_ratio_global_tol_piezo", 1.045))
        max_factor = float(getattr(args, "tail_ratio_max_factor_ionic", 2.80)) if target == "eps_ionic_avg" else float(getattr(args, "tail_ratio_max_factor_piezo", 2.10))
        if strength <= 0:
            return pred_val_t, pred_test_t, info

        true_tail = yv >= np.quantile(yv, q)
        fit_mask = true_tail & np.isfinite(pv_orig) & (pv_orig > 1e-12)
        if int(fit_mask.sum()) < 8:
            return pred_val_t, pred_test_t, info
        ratios = np.clip(yv[fit_mask] / np.maximum(pv_orig[fit_mask], 1e-9), 0.25, 10.0)
        raw_ratio = float(np.nanmedian(ratios))
        factor = float(np.clip(raw_ratio ** strength, 0.82, max_factor))
        if not np.isfinite(factor) or factor <= 0:
            return pred_val_t, pred_test_t, info

        # Two gates: an early smooth q gate and an extra q90 boost.  This avoids
        # a discontinuity and directly targets the negative q90 bias seen in logs.
        q90 = max(q, 0.90)
        val_thr = float(np.quantile(pv_orig, q))
        test_thr = float(np.quantile(pt_orig, q))
        val_thr90 = float(np.quantile(pv_orig, q90))
        test_thr90 = float(np.quantile(pt_orig, q90))
        val_gate = 1.0 / (1.0 + np.exp(-6.0 * (np.log1p(pv_orig) - np.log1p(val_thr))))
        test_gate = 1.0 / (1.0 + np.exp(-6.0 * (np.log1p(pt_orig) - np.log1p(test_thr))))
        val_gate90 = 1.0 / (1.0 + np.exp(-7.5 * (np.log1p(pv_orig) - np.log1p(val_thr90))))
        test_gate90 = 1.0 / (1.0 + np.exp(-7.5 * (np.log1p(pt_orig) - np.log1p(test_thr90))))
        # The top boost is capped; it only increases the same learned ratio.
        top_boost = 0.28 if target == "eps_ionic_avg" else 0.22
        val_mult = 1.0 + (factor - 1.0) * np.clip(val_gate + top_boost * val_gate90, 0.0, 1.25)
        test_mult = 1.0 + (factor - 1.0) * np.clip(test_gate + top_boost * test_gate90, 0.0, 1.25)
        cand_val_orig = pv_orig * val_mult
        cand_test_orig = pt_orig * test_mult

        base_global = float(mean_absolute_error(yv, pv_orig))
        cand_global = float(mean_absolute_error(yv, cand_val_orig))
        base_tail = float(mean_absolute_error(yv[true_tail], pv_orig[true_tail]))
        cand_tail = float(mean_absolute_error(yv[true_tail], cand_val_orig[true_tail]))
        base_bias = float(np.mean(pv_orig[true_tail] - yv[true_tail]))
        cand_bias = float(np.mean(cand_val_orig[true_tail] - yv[true_tail]))
        accept = (cand_tail <= base_tail * 0.985 or abs(cand_bias) <= abs(base_bias) * 0.88) and cand_global <= base_global * global_tol
        info = {
            "used": bool(accept), "attempted": True, "quantile": q,
            "raw_ratio": raw_ratio, "factor": factor,
            "base_global_mae": base_global, "candidate_global_mae": cand_global,
            "base_tail_mae": base_tail, "candidate_tail_mae": cand_tail,
            "base_tail_bias": base_bias, "candidate_tail_bias": cand_bias,
            "global_tol": global_tol,
        }
        if accept:
            return transform_target(cand_val_orig, target), transform_target(cand_test_orig, target), info
        return pred_val_t, pred_test_t, info
    except Exception as e:
        info["error"] = str(e)
        return pred_val_t, pred_test_t, info
# Preserve the coupled definitions before narrowing the piezo feature filter.

_compact_base_apply_streamlined_high_accuracy_defaults = apply_streamlined_high_accuracy_defaults
_compact_base_apply_validation_tail_ratio_calibration = apply_validation_tail_ratio_calibration
_compact_base_filter_piezo_feature_columns = filter_piezo_feature_columns


def apply_streamlined_high_accuracy_defaults(args: argparse.Namespace, overrides: Optional[Dict[str, Any]] = None) -> argparse.Namespace:
    args = _compact_base_apply_streamlined_high_accuracy_defaults(args, overrides)
    overrides = overrides or {}
    def _set(name: str, value: Any) -> None:
        if name not in overrides:
            setattr(args, name, value)

    # Keep ionic feature capacity moderate so dielectric priors remain stable.
    _set("selected_feature_cap_eps_ionic", 60)
    _set("tail_alpha_dielectric", 10.5)
    _set("tail_ratio_strength_ionic", 0.55)
    _set("tail_ratio_quantile_ionic", 0.82)
    _set("tail_ratio_global_tol_ionic", 1.065)
    _set("original_scale_ensemble_selection", True)
    _set("allow_original_scale_selector_for_piezo", False)
    _set("original_scale_selector_accept_tol", 0.990)
    _set("ionic_residual_base_weight", 0.72)
    _set("ionic_residual_tail_extra", 0.23)
    _set("ionic_export_tail_uplift_strength", 0.16)

    # Compact coupled features plus validation-accepted tail-ratio calibration
    # keep e_ij_max focused on physically meaningful priors.
    _set("selected_feature_cap_eij", 70)
    _set("max_features_piezo", 340)
    _set("stacking_fallback_topk", 5)
    _set("stacking_fallback_tol", 1.008)
    _set("tail_alpha_piezo", 18.0)
    _set("tail_ratio_strength_piezo", 0.42)
    _set("tail_ratio_quantile_piezo", 0.80)
    _set("tail_ratio_global_tol_piezo", 1.090)
    _set("tail_ratio_max_factor_piezo", 2.05)
    _set("underprediction_penalty", 0.34)
    return args


def filter_piezo_feature_columns(cols: Sequence[str]) -> List[str]:
    """Compact piezo filter.

    Keep the physically meaningful ionic-piezo coupling, but remove the broad
    expansion where every separated ionic estimate was multiplied by every
    gate. This filter keeps:
      - blended/direct/residual ionic priors as scalar columns;
      - residual-vs-direct disagreement columns;
      - compact eps_i x physics-gate features.
    """
    base = _compact_base_filter_piezo_feature_columns(cols)
    keep = []
    for c in base:
        s = str(c)
        if s.startswith("piezo_coupled_"):
            if s in {
                "piezo_coupled_log_eps_i", "piezo_coupled_log_eps_i_sq",
                "piezo_coupled_sqrt_eps_i", "piezo_coupled_eps_i_tail_gate",
                "piezo_coupled_residual_minus_direct_eps_i",
                "piezo_coupled_residual_to_direct_eps_i",
                "piezo_coupled_log_residual_to_direct_eps_i",
                "piezo_coupled_eps_i_disagreement_gate",
            }:
                keep.append(c); continue
            if s.startswith("piezo_coupled_log_eps_i_x_") or s.startswith("piezo_coupled_tail_eps_i_x_"):
                keep.append(c); continue
            # Keep direct/residual scalar aliases, but not all cross-products.
            if s in {
                "piezo_coupled_log_eps_ionic", "piezo_coupled_tail_eps_ionic",
                "piezo_coupled_log_eps_ionic_direct", "piezo_coupled_tail_eps_ionic_direct",
                "piezo_coupled_log_eps_ionic_residual", "piezo_coupled_tail_eps_ionic_residual",
            }:
                keep.append(c); continue
            continue
        keep.append(c)
    return list(dict.fromkeys(keep))


def apply_validation_tail_ratio_calibration(
    pred_val_t: np.ndarray,
    pred_test_t: np.ndarray,
    y_val_original: np.ndarray,
    target: str,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Tail-ratio calibration.

    For e_ij_max, accept a correction when high-tail MAE and bias improve under
    a global error guard.
    """
    if target != "e_ij_max":
        return _compact_base_apply_validation_tail_ratio_calibration(pred_val_t, pred_test_t, y_val_original, target, args)

    info: Dict[str, Any] = {"used": False}
    if not getattr(args, "tail_ratio_calibration", True):
        return pred_val_t, pred_test_t, info
    try:
        pv_orig = inverse_transform_target(pred_val_t, target)
        pt_orig = inverse_transform_target(pred_test_t, target)
        yv = np.asarray(y_val_original, dtype=float)
        if len(yv) < 30:
            return pred_val_t, pred_test_t, info
        q = float(getattr(args, "tail_ratio_quantile_piezo", 0.80))
        strength = float(getattr(args, "tail_ratio_strength_piezo", 0.40))
        global_tol = float(getattr(args, "tail_ratio_global_tol_piezo", 1.090))
        max_factor = float(getattr(args, "tail_ratio_max_factor_piezo", 1.85))
        true_tail = yv >= np.quantile(yv, q)
        fit_mask = true_tail & np.isfinite(pv_orig) & (pv_orig > 1e-12)
        if int(fit_mask.sum()) < 8 or strength <= 0:
            return pred_val_t, pred_test_t, info
        ratios = np.clip(yv[fit_mask] / np.maximum(pv_orig[fit_mask], 1e-9), 0.35, 8.0)
        raw_ratio = float(np.nanmedian(ratios))
        factor = float(np.clip(raw_ratio ** strength, 0.90, max_factor))
        if not np.isfinite(factor) or factor <= 0:
            return pred_val_t, pred_test_t, info

        q90 = 0.90
        val_thr = float(np.quantile(pv_orig, q)); test_thr = float(np.quantile(pt_orig, q))
        val_thr90 = float(np.quantile(pv_orig, q90)); test_thr90 = float(np.quantile(pt_orig, q90))
        val_gate = 1.0 / (1.0 + np.exp(-5.5 * (np.log1p(pv_orig) - np.log1p(val_thr))))
        test_gate = 1.0 / (1.0 + np.exp(-5.5 * (np.log1p(pt_orig) - np.log1p(test_thr))))
        val_gate90 = 1.0 / (1.0 + np.exp(-7.0 * (np.log1p(pv_orig) - np.log1p(val_thr90))))
        test_gate90 = 1.0 / (1.0 + np.exp(-7.0 * (np.log1p(pt_orig) - np.log1p(test_thr90))))
        val_mult = 1.0 + (factor - 1.0) * np.clip(val_gate + 0.18 * val_gate90, 0.0, 1.15)
        test_mult = 1.0 + (factor - 1.0) * np.clip(test_gate + 0.18 * test_gate90, 0.0, 1.15)
        cand_val_orig = pv_orig * val_mult
        cand_test_orig = pt_orig * test_mult

        base_global = float(mean_absolute_error(yv, pv_orig))
        cand_global = float(mean_absolute_error(yv, cand_val_orig))
        base_tail = float(mean_absolute_error(yv[true_tail], pv_orig[true_tail]))
        cand_tail = float(mean_absolute_error(yv[true_tail], cand_val_orig[true_tail]))
        base_bias = float(np.mean(pv_orig[true_tail] - yv[true_tail]))
        cand_bias = float(np.mean(cand_val_orig[true_tail] - yv[true_tail]))
        tail_gain = cand_tail <= base_tail * 0.970
        bias_gain = abs(cand_bias) <= abs(base_bias) * 0.900
        global_ok = cand_global <= base_global * global_tol
        accept = global_ok and (tail_gain or bias_gain)
        info = {
            "used": bool(accept), "attempted": True, "quantile": q,
            "raw_ratio": raw_ratio, "factor": factor,
            "base_global_mae": base_global, "candidate_global_mae": cand_global,
            "base_tail_mae": base_tail, "candidate_tail_mae": cand_tail,
            "base_tail_bias": base_bias, "candidate_tail_bias": cand_bias,
            "global_tol": global_tol, "accept_rule": "tail_or_bias_with_global_guard",
        }
        if accept:
            return transform_target(cand_val_orig, target), transform_target(cand_test_orig, target), info
        return pred_val_t, pred_test_t, info
    except Exception as e:
        info["error"] = str(e)
        return pred_val_t, pred_test_t, info


def main() -> None:
    args = parse_args()
    if getattr(args, "streamlined_high_accuracy", True):
        args = apply_streamlined_high_accuracy_defaults(args, {})
    # Preserve automatic data-location detection unless the user explicitly sets it.
    override_dict = {}
    for k, v in vars(args).items():
        if k in {"base_dir", "rebuild_features", "random_state"}:
            continue
        if k in {"driver_analysis_json", "selected_feature_csv_dir", "eij_selected_features_csv",
                 "epsilon_e_selected_features_csv", "epsilon_i_selected_features_csv",
                 "polarization_selected_features_csv", "polar_bandgap_selected_features_csv"} and v in [None, "", "None"]:
            continue
        override_dict[k] = v
    run_pipeline(
        base_dir=args.base_dir,
        rebuild_features=args.rebuild_features,
        random_state=args.random_state,
        **override_dict,
    )

# Formula-only runtime bindings keep training artifacts compatible with
# formula-only prediction by sharing the same feature screen and cache refresh.

import shutil

try:
    from scripts import featurize as _shared_featurize_module
    from scripts import training_plots as _shared_training_plots_module
except ImportError:
    import featurize as _shared_featurize_module
    import training_plots as _shared_training_plots_module

_shared_is_formula_predictable_feature = _shared_featurize_module.is_formula_predictable_feature
_shared_split_formula_predictable_features = _shared_featurize_module.split_formula_predictable_features
_shared_featurize_composition_dataframe = _shared_featurize_module.featurize_composition_dataframe
MATMINER_AVAILABLE = bool(getattr(_shared_featurize_module, "MATMINER_AVAILABLE", MATMINER_AVAILABLE))

# Runtime plotting is centralized in scripts/training_plots.py so the standalone
# presentation figures and training-time diagnostics share one publication style.
set_plot_style = _shared_training_plots_module.set_plot_style
plot_learning_curve = _shared_training_plots_module.plot_learning_curve
plot_parity = _shared_training_plots_module.plot_parity
plot_residual_vs_true = _shared_training_plots_module.plot_residual_vs_true
plot_prediction_distribution = _shared_training_plots_module.plot_prediction_distribution
plot_range_mae = _shared_training_plots_module.plot_range_mae
target_symbol = _shared_training_plots_module.target_symbol
title_symbol = _shared_training_plots_module.title_symbol

# Runtime formula/prior feature builders are centralized in scripts/featurize.py
# so the training and formula-only prediction paths cannot drift.
add_formula_family_features = _shared_featurize_module.add_formula_family_features
add_safe_physics_prior_interactions = _shared_featurize_module.add_safe_physics_prior_interactions
add_correlation_guided_target_priors = _shared_featurize_module.add_correlation_guided_target_priors
add_piezo_high_response_structural_family_features = _shared_featurize_module.add_piezo_high_response_structural_family_features
add_dielectric_component_features = _shared_featurize_module.add_dielectric_component_features

FORMULA_ONLY_RESULTS_NAME = os.environ.get("FUNCGPT_FORMULA_RESULTS_NAME", "ml_results_formula_only")
FORMULA_ONLY_SOURCE_FEATURES_DIR = Path(os.environ.get("FUNCGPT_SOURCE_FEATURES_DIR", "mp_output/ml_results/features"))

_FORMULA_ONLY_DROP_EXACT = set(_shared_featurize_module.FORMULA_ONLY_DROP_EXACT)
_FORMULA_ONLY_DROP_PREFIXES = tuple(_shared_featurize_module.FORMULA_ONLY_DROP_PREFIXES)
_FORMULA_ONLY_AUDIT: Dict[str, Any] = {
    "results_name": FORMULA_ONLY_RESULTS_NAME,
    "source_features_dir": str(FORMULA_ONLY_SOURCE_FEATURES_DIR),
    "drop_exact": sorted(_FORMULA_ONLY_DROP_EXACT),
    "drop_prefixes": list(_FORMULA_ONLY_DROP_PREFIXES),
    "events": [],
}


def is_formula_predictable_feature(col: Any) -> bool:
    return bool(_shared_is_formula_predictable_feature(col))


def filter_formula_predictable_features(cols: Sequence[str], context: str = "") -> List[str]:
    before = list(dict.fromkeys(list(cols)))
    kept, dropped = _shared_split_formula_predictable_features(before)
    if dropped:
        _FORMULA_ONLY_AUDIT["events"].append({
            "context": context,
            "n_before": len(before),
            "n_after": len(kept),
            "dropped": dropped,
        })
        preview = ", ".join(dropped[:12])
        if len(dropped) > 12:
            preview += f", ... (+{len(dropped) - 12})"
        print(f"  formula-only feature screen [{context}]: {len(before)} -> {len(kept)}; dropped {preview}", flush=True)
    return kept


def _write_formula_only_audit(base_dir: Path) -> None:
    try:
        out = base_dir / FORMULA_ONLY_RESULTS_NAME / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        save_json(_FORMULA_ONLY_AUDIT, out / "formula_only_feature_screen_report.json")
        rows = []
        for event in _FORMULA_ONLY_AUDIT.get("events", []):
            for feature in event.get("dropped", []):
                rows.append({
                    "context": event.get("context", ""),
                    "feature": feature,
                    "n_before": event.get("n_before"),
                    "n_after": event.get("n_after"),
                })
        pd.DataFrame(rows).to_csv(out / "formula_only_dropped_features.csv", index=False)
    except Exception as exc:
        print(f"  Warning: could not write formula-only feature audit: {exc}", flush=True)


_original_setup_dirs = setup_dirs

def setup_dirs(base_dir: Path) -> Dict[str, Path]:
    out = base_dir / FORMULA_ONLY_RESULTS_NAME
    dirs = {
        "base": base_dir,
        "results": out,
        "features": out / "features",
        "models": out / "models",
        "figures": out / "figures",
        "metrics": out / "metrics",
        "splits": out / "splits",
        "reports": out / "reports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


_original_featurize_composition_dataframe = _shared_featurize_composition_dataframe

def featurize_composition_dataframe(
    df: pd.DataFrame,
    formula_col: str,
    output_csv: Path,
    force_rebuild: bool = False,
    update_cached_fast_features: bool = True,
) -> pd.DataFrame:
    output_csv = Path(output_csv)
    if not force_rebuild and not output_csv.exists():
        source_csv = FORMULA_ONLY_SOURCE_FEATURES_DIR / output_csv.name
        if source_csv.exists():
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_csv, output_csv)
            print(f"  copied cached feature file for formula-only retrain: {source_csv} -> {output_csv}", flush=True)
    _shared_featurize_module.MATMINER_AVAILABLE = bool(MATMINER_AVAILABLE)
    return _original_featurize_composition_dataframe(
        df,
        formula_col,
        output_csv,
        force_rebuild=force_rebuild,
        update_cached_fast_features=update_cached_fast_features,
        status_fn=status,
    )


_original_get_numeric_feature_columns = get_numeric_feature_columns

def get_numeric_feature_columns(
    df: pd.DataFrame,
    exclude: Optional[Iterable[str]] = None,
    exclude_true_symmetry: bool = True,
) -> List[str]:
    cols = _original_get_numeric_feature_columns(df, exclude=exclude, exclude_true_symmetry=exclude_true_symmetry)
    return filter_formula_predictable_features(cols, context="get_numeric_feature_columns")


_original_remove_leakage_feature_names = remove_leakage_feature_names

def remove_leakage_feature_names(cols: Sequence[str], mode: str) -> List[str]:
    cols2 = _original_remove_leakage_feature_names(cols, mode)
    return filter_formula_predictable_features(cols2, context=f"remove_leakage:{mode}")


_original_filter_piezo_feature_columns = filter_piezo_feature_columns

def filter_piezo_feature_columns(cols: Sequence[str]) -> List[str]:
    cols2 = _original_filter_piezo_feature_columns(cols)
    return filter_formula_predictable_features(cols2, context="piezo_compact_filter")


_original_train_regression_suite = train_regression_suite

def train_regression_suite(
    df_feat: pd.DataFrame,
    target: str,
    feature_cols: Sequence[str],
    formula_col: str,
    prefix: str,
    regime: str,
    args: argparse.Namespace,
    dirs: Dict[str, Path],
    seed: int,
    final_fit: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    screened = filter_formula_predictable_features(feature_cols, context=f"train_regression_suite:{prefix}:{target}")
    return _original_train_regression_suite(
        df_feat,
        target,
        screened,
        formula_col,
        prefix,
        regime,
        args,
        dirs,
        seed,
        final_fit=final_fit,
    )


_original_apply_streamlined_high_accuracy_defaults = apply_streamlined_high_accuracy_defaults

def apply_streamlined_high_accuracy_defaults(args: argparse.Namespace, overrides: Optional[Dict[str, Any]] = None) -> argparse.Namespace:
    args = _original_apply_streamlined_high_accuracy_defaults(args, overrides)
    args.use_true_target_symmetry_priors = False
    args.symmetry_target_priors = False
    return args


_original_run_pipeline = run_pipeline

def run_pipeline(
    base_dir: str = "./mp_output",
    rebuild_features: bool = False,
    random_state: int = RANDOM_STATE,
    use_matminer: bool = True,
    **overrides: Any,
) -> Dict[str, Any]:
    overrides["use_true_target_symmetry_priors"] = False
    overrides["symmetry_target_priors"] = False
    summary = _original_run_pipeline(
        base_dir=base_dir,
        rebuild_features=rebuild_features,
        random_state=random_state,
        use_matminer=use_matminer,
        **overrides,
    )
    _write_formula_only_audit(Path(base_dir))
    return summary

if __name__ == "__main__":
    main()
