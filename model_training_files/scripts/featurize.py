"""Shared formula-only featurization and feature screening."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .constants import FUNCTIONAL_CLUSTER_MAP, FUNCTIONAL_TARGETS
from .transforms import DIELECTRIC_LOG_OFFSET, FERRO_POLARIZATION_OFFSET

try:
    from pymatgen.core import Composition, Element

    PYMATGEN_AVAILABLE = True
except Exception:
    Composition = None
    Element = None
    PYMATGEN_AVAILABLE = False

try:
    from matminer.featurizers.conversions import StrToComposition
    from matminer.featurizers.composition import (
        AtomicOrbitals,
        BandCenter,
        CohesiveEnergy,
        ElementFraction,
        ElementProperty,
        IonProperty,
        Stoichiometry,
        TMetalFraction,
        ValenceOrbital,
    )

    MATMINER_AVAILABLE = True
except Exception:
    MATMINER_AVAILABLE = False


# These constants are shared by training and prediction. Exact
# structure-derived columns such as density, volume, and nsites are excluded,
# while element-table descriptors with names like "MagpieData ... GSvolume_pa"
# are kept because they are generated from the formula by matminer.

FORMULA_ONLY_DROP_EXACT = {
    "material_id", "Identifier", "formula", "Formula", "composition", "elements",
    "nsites", "volume", "density", "symmetry", "spacegroup_number", "spacegroup_symbol",
    "point_group", "crystal_system", "functional_cluster", "true_point_group", "true_crystal_system",
    "dielectric_allowed", "polar_allowed", "chiral_allowed",
    "piezoelectric_allowed", "pyroelectric_allowed", "shg_allowed", "pockels_allowed", "optical_activity_allowed",
    "eps_total_avg", "eps_total_xx", "eps_total_yy", "eps_total_zz", "eps_total_max", "eps_total_min",
    "eps_electronic_avg", "eps_electronic_xx", "eps_electronic_yy", "eps_electronic_zz", "eps_electronic_max", "eps_electronic_min",
    "eps_ionic_avg", "eps_ionic_xx", "eps_ionic_yy", "eps_ionic_zz", "eps_ionic_max", "eps_ionic_min",
    "refractive_index_n", "e_ij_max", "d33_computed", "max_direction", "strain_for_max",
    "has_total_tensor", "has_ionic_tensor", "has_electronic_tensor", "has_elastic_data",
    "total", "ionic", "electronic",
    "Polarization", "Polar_bandgap", "Nonpolar_bandgap", "Energy_diff", "Theoretical",
    "F_score", "CL_score", "MAD_pseudo", "MAD_relax", "Polar_SG", "Nonpolar_SG", "Nonpolar_SG_pseudo",
    "polarization_uC_cm2", "polar_bandgap_eV", "nonpolar_bandgap_eV", "energy_diff_eV_atom",
    "f_score", "cl_score", "mad_pseudo_A", "mad_relax_A",
}
FORMULA_ONLY_DROP_EXACT_LOWER = {c.lower() for c in FORMULA_ONLY_DROP_EXACT}
FORMULA_ONLY_DROP_PREFIXES = (
    "true_pg_prob_", "true_crystal_sys_prob_",
    "Polar_SG_", "Nonpolar_SG_", "Nonpolar_SG_pseudo_", "polar_to_nonpolar_pair_",
)
FORMULA_ONLY_DROP_TOKENS = (
    "has_total_tensor", "has_ionic_tensor", "has_electronic_tensor", "has_elastic_data",
    "ionic_tensor", "electronic_tensor", "total_tensor", "strain_for_max", "max_direction",
    "_true_prob_", "true_prob_",
)


def is_formula_predictable_feature(col: Any) -> bool:
    """Return True when a feature can be generated from formula-only inputs."""
    s = str(col)
    sl = s.lower()
    if s in FORMULA_ONLY_DROP_EXACT or sl in FORMULA_ONLY_DROP_EXACT_LOWER:
        return False
    if sl.startswith("true_"):
        return False
    if any(s.startswith(p) or sl.startswith(p.lower()) for p in FORMULA_ONLY_DROP_PREFIXES):
        return False
    if any(tok in sl for tok in FORMULA_ONLY_DROP_TOKENS):
        return False
    return True


def split_formula_predictable_features(cols: Sequence[Any]) -> Tuple[List[Any], List[Any]]:
    """Split feature names into formula-reproducible and screened-out columns."""
    before = list(dict.fromkeys(list(cols)))
    kept: List[Any] = []
    dropped: List[Any] = []
    for c in before:
        if is_formula_predictable_feature(c):
            kept.append(c)
        else:
            dropped.append(c)
    return kept, dropped


def filter_formula_predictable_features(cols: Sequence[Any]) -> List[Any]:
    """Keep only feature names reproducible by the shared formula-only pipeline."""
    kept, _ = split_formula_predictable_features(cols)
    return kept


EN_FALLBACK = {
    "H": 2.20, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04, "O": 3.44, "F": 3.98,
    "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90, "P": 2.19, "S": 2.58, "Cl": 3.16,
    "K": 0.82, "Ca": 1.00, "Sc": 1.36, "Ti": 1.54, "V": 1.63, "Cr": 1.66, "Mn": 1.55,
    "Fe": 1.83, "Co": 1.88, "Ni": 1.91, "Cu": 1.90, "Zn": 1.65, "Ga": 1.81, "Ge": 2.01,
    "As": 2.18, "Se": 2.55, "Br": 2.96, "Rb": 0.82, "Sr": 0.95, "Y": 1.22, "Zr": 1.33,
    "Nb": 1.60, "Mo": 2.16, "Ru": 2.20, "Rh": 2.28, "Pd": 2.20, "Ag": 1.93, "Cd": 1.69,
    "In": 1.78, "Sn": 1.96, "Sb": 2.05, "Te": 2.10, "I": 2.66, "Cs": 0.79, "Ba": 0.89,
    "La": 1.10, "Ce": 1.12, "Pr": 1.13, "Nd": 1.14, "Sm": 1.17, "Eu": 1.20, "Gd": 1.20,
    "Tb": 1.20, "Dy": 1.22, "Ho": 1.23, "Er": 1.24, "Tm": 1.25, "Yb": 1.10, "Lu": 1.27,
    "Hf": 1.30, "Ta": 1.50, "W": 2.36, "Re": 1.90, "Os": 2.20, "Ir": 2.20, "Pt": 2.28,
    "Au": 2.54, "Hg": 2.00, "Pb": 2.33, "Bi": 2.02,
}

IONIC_RADII_FALLBACK = {
    "Li": 0.76, "Na": 1.02, "K": 1.38, "Rb": 1.52, "Cs": 1.67, "Be": 0.45, "Mg": 0.72,
    "Ca": 1.00, "Sr": 1.18, "Ba": 1.35, "Al": 0.535, "Ga": 0.62, "In": 0.80, "Sc": 0.745,
    "Ti": 0.605, "V": 0.54, "Cr": 0.615, "Mn": 0.83, "Fe": 0.78, "Co": 0.745, "Ni": 0.69,
    "Cu": 0.73, "Zn": 0.74, "Y": 0.90, "Zr": 0.72, "Nb": 0.64, "Mo": 0.65, "La": 1.03,
    "Ce": 1.01, "Pr": 0.99, "Nd": 0.983, "Hf": 0.71, "Ta": 0.64, "W": 0.60, "Si": 0.40,
    "Ge": 0.53, "Sn": 0.69, "Pb": 0.775, "P": 0.38, "As": 0.46, "Sb": 0.76, "Bi": 1.03,
    "O": 1.40, "S": 1.84, "Se": 1.98, "Te": 2.21, "F": 1.33, "Cl": 1.81, "Br": 1.96, "I": 2.20,
    "C": 0.15, "N": 1.46,
}


def deduplicate_columns(df: pd.DataFrame, tag: str = "") -> pd.DataFrame:
    if df.columns.duplicated().any():
        if tag:
            n = int(df.columns.duplicated().sum())
            print(f"  Removed {n} duplicated columns from {tag} input", flush=True)
        return df.loc[:, ~df.columns.duplicated()].copy()
    return df


def parse_formula_amounts(formula: Any) -> Dict[str, float]:
    if formula is None or (isinstance(formula, float) and np.isnan(formula)):
        return {}
    text = str(formula)
    if PYMATGEN_AVAILABLE:
        try:
            return {str(k): float(v) for k, v in Composition(text).get_el_amt_dict().items()}
        except Exception:
            pass
    counts: Dict[str, float] = {}
    for el, num in re.findall(r"([A-Z][a-z]?)([0-9]*(?:\.[0-9]*)?)", text):
        counts[el] = counts.get(el, 0.0) + (float(num) if num else 1.0)
    return counts


def parse_formula_fractions(formula: Any) -> Dict[str, float]:
    counts = parse_formula_amounts(formula)
    total = float(sum(counts.values()))
    if total <= 0:
        return {}
    return {k: v / total for k, v in counts.items()}


def _stoichiometry_matches(counts: Dict[str, float], pattern: Sequence[float]) -> int:
    if len(counts) != len(pattern):
        return 0
    vals = np.sort(np.asarray(list(counts.values()), dtype=float))
    pat = np.sort(np.asarray(pattern, dtype=float))
    if vals.size == 0 or vals[0] <= 0 or pat[0] <= 0:
        return 0
    return int(np.allclose(vals / vals[0], pat / pat[0], rtol=1e-3, atol=1e-3))


def reduced_formula_safe(formula: Any) -> str:
    if PYMATGEN_AVAILABLE:
        try:
            return Composition(str(formula)).reduced_formula
        except Exception:
            pass
    return str(formula)


@lru_cache(maxsize=None)
def _element_prop(el: str) -> Dict[str, float]:
    out = {
        "Z": np.nan,
        "group": np.nan,
        "period": np.nan,
        "atomic_weight": np.nan,
        "electronegativity": EN_FALLBACK.get(el, np.nan),
        "covalent_radius_pm": np.nan,
        "atomic_radius_pm": IONIC_RADII_FALLBACK.get(el, np.nan) * 100.0 if el in IONIC_RADII_FALLBACK else np.nan,
        "first_ionization": np.nan,
        "electron_affinity": np.nan,
        "abs_oxidation": np.nan,
    }
    if PYMATGEN_AVAILABLE:
        try:
            e = Element(el)
            out["Z"] = float(e.Z)
            out["group"] = float(getattr(e, "group", np.nan) or np.nan)
            out["period"] = float(getattr(e, "row", np.nan) or np.nan)
            out["atomic_weight"] = float(e.atomic_mass)
            out["electronegativity"] = float(e.X) if e.X is not None else out["electronegativity"]
            cr = getattr(e, "atomic_radius_calculated", None) or getattr(e, "atomic_radius", None)
            if cr is not None:
                out["atomic_radius_pm"] = float(cr) * 100.0
            cov = getattr(e, "atomic_radius", None)
            if cov is not None:
                out["covalent_radius_pm"] = float(cov) * 100.0
            ion = getattr(e, "ionization_energies", None)
            if ion:
                out["first_ionization"] = float(ion[min(ion.keys())])
            ea = getattr(e, "electron_affinity", None)
            if ea is not None:
                out["electron_affinity"] = float(ea)
            ox = list(getattr(e, "common_oxidation_states", []) or [])
            if ox:
                out["abs_oxidation"] = float(np.mean(np.abs(ox)))
        except Exception:
            pass
    radius = out["atomic_radius_pm"]
    out["atomic_volume_proxy"] = float(radius**3) if np.isfinite(radius) else np.nan
    out["valence_proxy"] = float(min(max(out["group"] if np.isfinite(out["group"]) else 0.0, 0.0), 8.0))
    out["polarizability_proxy"] = float((radius / 100.0) ** 3 / (out["electronegativity"] + 1e-6)) if np.isfinite(radius) and np.isfinite(out["electronegativity"]) else np.nan
    return out


def _weighted_stats(values: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan, "range": np.nan}
    v = values[mask]
    w = weights[mask]
    w = w / max(w.sum(), 1e-12)
    mean = float(np.sum(w * v))
    std = float(np.sqrt(np.sum(w * (v - mean) ** 2)))
    return {"mean": mean, "std": std, "min": float(v.min()), "max": float(v.max()), "range": float(v.max() - v.min())}


def _featurizer_list():
    return [
        Stoichiometry(),
        ElementProperty.from_preset("magpie"),
        ValenceOrbital(),
        IonProperty(fast=True),
        AtomicOrbitals(),
        ElementFraction(),
        TMetalFraction(),
        BandCenter(),
        CohesiveEnergy(),
    ]


def featurizer_list():
    """Public matminer featurizer list used by training cache rebuilds."""
    return _featurizer_list()


def _apply_matminer(df: pd.DataFrame, formula_col: str, strict: bool = False) -> pd.DataFrame:
    if not MATMINER_AVAILABLE:
        if strict:
            raise ImportError("matminer is required for full-fidelity FuncGPT featurization.")
        return df
    out = df.copy()
    try:
        out = out.drop(columns=["composition"], errors="ignore")
        out = StrToComposition(target_col_id="composition").featurize_dataframe(out, formula_col, ignore_errors=True, pbar=False)
        out = out[out["composition"].notna()].reset_index(drop=True)
        for feat in _featurizer_list():
            out = feat.featurize_dataframe(out, "composition", ignore_errors=True, pbar=False)
        return out.drop(columns=["composition"], errors="ignore")
    except Exception:
        if strict:
            raise
        return out.drop(columns=["composition"], errors="ignore")


def _drop_stale_fast_driver_features(df: pd.DataFrame) -> pd.DataFrame:
    """Remove cheap formula-driver columns before recomputing them.

    Cached matminer columns are slow and should be preserved. Fast driver/domain
    features are regenerated whenever a training cache is loaded, so edits to
    this shared file automatically apply to both training and prediction.
    """
    protected = {
        "material_id", "Identifier", "formula", "Formula", "formula_reduced", "composition",
        "symmetry", "point_group", "spacegroup_number", "spacegroup_symbol",
        "crystal_system", "functional_cluster",
        "eps_total_avg", "eps_electronic_avg", "eps_ionic_avg",
        "e_ij_max", "d33_computed", "max_direction", "strain_for_max",
        "polarization_uC_cm2", "polar_bandgap_eV", "nonpolar_bandgap_eV", "energy_diff_eV_atom",
        "Polarization", "Polar_bandgap", "Nonpolar_bandgap", "Energy_diff",
        "Theoretical", "Polar_SG", "Nonpolar_SG", "Nonpolar_SG_pseudo", "F_score",
        "CL_score", "MAD_pseudo", "MAD_relax",
    }
    prefixes = (
        "has_", "frac_", "fraction_", "oxide_", "nitride_", "fluoride_", "sulfide_",
        "selenide_", "telluride_", "halide_", "chalcogen_", "pnictogen_", "alkali_",
        "alkaline_", "transition_", "lanthanide_", "group14_", "d0_", "lone_pair_",
        "heavy_", "light_", "wide_gap_", "polar_", "piezo_", "ferro_", "ionic_softness",
        "polarizability", "mean_en", "std_en", "range_en", "max_en", "min_en",
        "weighted_mean_en", "mean_ionic_radius", "std_ionic_radius", "range_ionic_radius",
        "weighted_mean_ionic_radius", "cv_ionic_radius", "radius_ratio", "n_unique_elements",
        "total_atoms", "total_atoms_formula", "max_atomic_fraction", "min_atomic_fraction",
        "max_frac", "min_frac", "atomic_fraction_entropy", "stoich_l2_norm",
        "is_binary", "is_ternary", "is_quaternary_or_more", "is_oxide",
        "is_chalcogenide", "is_halide", "is_pnictide", "is_abx3_like", "is_a2bx4_like",
        "perovskite_like", "mean_abs_oxidation_state", "max_abs_oxidation_state",
        "range_abs_oxidation_state", "std_abs_oxidation_state", "ionic_character_proxy",
        "nonoxide_", "perov_", "driver_", "d0_cation_", "lone_pair_cation_",
        "oxide_lone_pair_", "nitride_lone_pair_", "nitride_d0_", "halide_heavy_",
        "fluoride_light_", "formula_", "proxy_", "magpieex_",
    )
    drop = [c for c in df.columns if c not in protected and any(str(c).startswith(p) for p in prefixes)]
    if drop:
        df = df.drop(columns=drop, errors="ignore")
        print(f"  Refreshed fast driver/domain features: removed {len(drop)} stale columns", flush=True)
    return df


def _merge_missing_raw_columns(cached: pd.DataFrame, raw: pd.DataFrame, formula_col: str) -> pd.DataFrame:
    """Merge missing ID/target/symmetry columns into an existing feature cache."""
    cached = deduplicate_columns(cached, "cached_features")
    raw = deduplicate_columns(raw, "raw_features")
    if formula_col not in raw.columns:
        raise KeyError(f"Formula column '{formula_col}' not found. Available columns: {list(raw.columns)}")
    raw = raw[raw[formula_col].notna()].copy()
    raw[formula_col] = raw[formula_col].astype(str)

    if formula_col not in cached.columns:
        if "material_id" in cached.columns and "material_id" in raw.columns:
            cached = cached.merge(raw[["material_id", formula_col]].drop_duplicates("material_id"), on="material_id", how="left")
        elif "Identifier" in cached.columns and "Identifier" in raw.columns:
            cached = cached.merge(raw[["Identifier", formula_col]].drop_duplicates("Identifier"), on="Identifier", how="left")
        else:
            raise KeyError(
                f"Cached feature file does not contain '{formula_col}' and no reliable ID key was found. "
                "Run once with rebuild_features=True."
            )
    cached[formula_col] = cached[formula_col].astype(str)

    if "material_id" in cached.columns and "material_id" in raw.columns:
        key = "material_id"
    elif "Identifier" in cached.columns and "Identifier" in raw.columns:
        key = "Identifier"
    else:
        key = formula_col

    missing = [c for c in raw.columns if c not in cached.columns]
    if missing:
        add_cols = list(dict.fromkeys([key] + missing))
        add_cols = [c for c in add_cols if c in raw.columns]
        cached = cached.merge(raw[add_cols].drop_duplicates(subset=[key]), on=key, how="left")
        print(f"  Added {len(missing)} missing raw columns into cached feature CSV", flush=True)
    return deduplicate_columns(cached, "cached_plus_raw")


def featurize_composition_dataframe(
    df: pd.DataFrame,
    formula_col: str,
    output_csv: Path,
    force_rebuild: bool = False,
    update_cached_fast_features: bool = True,
    status_fn: Optional[Callable[[str], None]] = None,
    pbar: bool = True,
) -> pd.DataFrame:
    """Cache-aware matminer + shared formula-driver feature builder."""
    def emit(msg: str) -> None:
        if status_fn is not None:
            status_fn(msg)
        else:
            print(msg, flush=True)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    raw = df.copy()
    if formula_col not in raw.columns:
        raise KeyError(f"Formula column '{formula_col}' not found. Available columns: {list(raw.columns)}")
    raw = raw[raw[formula_col].notna()].reset_index(drop=True)
    raw[formula_col] = raw[formula_col].astype(str)
    raw = add_training_schema_formula_proxies(raw, formula_col)

    if output_csv.exists() and not force_rebuild:
        emit(f"Loading cached matminer features and refreshing fast driver features: {output_csv.name}")
        out = pd.read_csv(output_csv)
        out = _merge_missing_raw_columns(out, raw, formula_col)
        if update_cached_fast_features:
            out = _drop_stale_fast_driver_features(out)
            out = add_training_schema_formula_proxies(out, formula_col)
            out = add_domain_composition_features(out, formula_col)
            out = add_proxy_and_magpieex_features(out, formula_col)
        out = deduplicate_columns(out, output_csv.stem)
        out.to_csv(output_csv, index=False)
        print(f"  Updated cached feature file: {output_csv.name} ({out.shape[0]} rows, {out.shape[1]} columns)", flush=True)
        return out

    emit(f"Building formula features: {output_csv.name}")
    out = raw.copy()
    if MATMINER_AVAILABLE:
        try:
            out = out.drop(columns=["composition"], errors="ignore")
            out = StrToComposition(target_col_id="composition").featurize_dataframe(out, formula_col, ignore_errors=True, pbar=pbar)
            out = out[out["composition"].notna()].reset_index(drop=True)
            feats = featurizer_list()
            for i, feat in enumerate(feats, 1):
                emit(f"Applying {feat.__class__.__name__} ({i}/{len(feats)})")
                out = feat.featurize_dataframe(out, "composition", ignore_errors=True, pbar=pbar)
            out = out.drop(columns=["composition"], errors="ignore")
        except Exception as exc:
            print(f"matminer featurization failed; continuing with domain/proxy features only: {exc}", flush=True)
            out = out.drop(columns=["composition"], errors="ignore")

    out = add_training_schema_formula_proxies(out, formula_col)
    out = add_domain_composition_features(out, formula_col)
    out = add_proxy_and_magpieex_features(out, formula_col)
    out = deduplicate_columns(out, output_csv.stem)
    out.to_csv(output_csv, index=False)
    print(f"  Saved rebuilt feature file: {output_csv.name} ({out.shape[0]} rows, {out.shape[1]} columns)", flush=True)
    return out


def add_domain_composition_features(df: pd.DataFrame, formula_col: str) -> pd.DataFrame:
    out = df.copy()
    alkali = {"Li", "Na", "K", "Rb", "Cs", "Fr"}
    alkaline = {"Be", "Mg", "Ca", "Sr", "Ba", "Ra"}
    transition = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg"}
    lanthanides = {"La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"}
    chalcogens = {"O", "S", "Se", "Te", "Po"}
    halogens = {"F", "Cl", "Br", "I", "At"}
    pnictogens = {"N", "P", "As", "Sb", "Bi"}
    group14 = {"C", "Si", "Ge", "Sn", "Pb"}
    perov_a = alkali | alkaline | {"La", "Y", "Bi", "Pb", "Sr", "Ba", "Ca"}
    perov_b = transition | {"Al", "Ga", "In", "Sn", "Sb", "Bi"}
    rows = []
    for formula in out[formula_col].astype(str):
        counts = parse_formula_amounts(formula)
        total = float(sum(counts.values()))
        r: Dict[str, float] = {}
        if total <= 0:
            rows.append(r)
            continue
        els = set(counts)
        fracs = {e: a / total for e, a in counts.items()}
        fv = np.asarray(list(fracs.values()), dtype=float)
        r["n_unique_elements"] = len(els)
        r["total_atoms_formula"] = total
        r["total_atoms"] = total
        r["max_atomic_fraction"] = float(fv.max())
        r["min_atomic_fraction"] = float(fv.min())
        r["max_frac"] = r["max_atomic_fraction"]
        r["min_frac"] = r["min_atomic_fraction"]
        r["atomic_fraction_entropy"] = float(-np.sum(fv * np.log(fv + 1e-12)))
        r["stoich_l2_norm"] = float(np.sqrt(np.sum(fv**2)))
        r["is_binary"] = int(len(els) == 2)
        r["is_ternary"] = int(len(els) == 3)
        r["is_quaternary_or_more"] = int(len(els) >= 4)
        r["is_oxide"] = int("O" in els)
        r["is_chalcogenide"] = int(bool(els & chalcogens))
        r["is_halide"] = int(bool(els & halogens))
        r["is_pnictide"] = int(bool(els & pnictogens))
        r["is_abx3_like"] = _stoichiometry_matches(counts, [1, 1, 3])
        r["is_a2bx4_like"] = _stoichiometry_matches(counts, [2, 1, 4])
        for e, label in [("O", "oxide"), ("N", "nitride"), ("F", "fluoride"), ("S", "sulfide"), ("Se", "selenide"), ("Te", "telluride")]:
            r[f"has_{label}"] = int(e in els)
            r[f"{label}_fraction"] = fracs.get(e, 0.0)
        groups = {"alkali": alkali, "alkaline": alkaline, "transition": transition, "lanthanide": lanthanides, "chalcogen": chalcogens, "halogen": halogens, "pnictogen": pnictogens, "group14": group14}
        for name, group in groups.items():
            r[f"{name}_frac"] = sum(fracs.get(e, 0.0) for e in group)
            r[f"has_{name}"] = int(bool(els & group))
        r["oxide_tm_interaction"] = r["oxide_fraction"] * r["transition_frac"]
        r["nitride_tm_interaction"] = r["nitride_fraction"] * r["transition_frac"]
        r["halide_alkali_interaction"] = r["halogen_frac"] * r["alkali_frac"]
        r["chalcogen_tm_interaction"] = r["chalcogen_frac"] * r["transition_frac"]
        r["perovskite_like"] = int("O" in els and bool(els & perov_a) and bool(els & perov_b) and len(els) >= 3)
        ens = np.asarray([EN_FALLBACK[e] for e in els if e in EN_FALLBACK], dtype=float)
        if ens.size:
            vals = np.asarray([EN_FALLBACK.get(e, np.nan) for e in counts], dtype=float)
            w = np.asarray([fracs[e] for e in counts], dtype=float)
            ok = np.isfinite(vals)
            if ok.any():
                r["weighted_mean_en"] = float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))
            r["mean_en"] = float(np.mean(ens))
            r["std_en"] = float(np.std(ens))
            r["range_en"] = float(np.max(ens) - np.min(ens))
            r["max_en"] = float(np.max(ens))
            r["min_en"] = float(np.min(ens))
            r["ionic_character_proxy"] = float(1.0 - np.exp(-0.25 * r["range_en"] ** 2))
        radii = np.asarray([IONIC_RADII_FALLBACK[e] for e in els if e in IONIC_RADII_FALLBACK], dtype=float)
        if radii.size:
            vals = np.asarray([IONIC_RADII_FALLBACK.get(e, np.nan) for e in counts], dtype=float)
            w = np.asarray([fracs[e] for e in counts], dtype=float)
            ok = np.isfinite(vals)
            if ok.any():
                r["weighted_mean_ionic_radius"] = float(np.sum(vals[ok] * w[ok]) / np.sum(w[ok]))
            r["mean_ionic_radius"] = float(np.mean(radii))
            r["std_ionic_radius"] = float(np.std(radii))
            r["range_ionic_radius"] = float(np.max(radii) - np.min(radii))
            r["cv_ionic_radius"] = float(np.std(radii) / (np.mean(radii) + 1e-12))
            r["radius_ratio_min_max"] = float(np.min(radii) / (np.max(radii) + 1e-12))
        ox_vals = []
        if PYMATGEN_AVAILABLE:
            for e in els:
                try:
                    ox = list(Element(e).common_oxidation_states)
                    ox_vals.extend([abs(float(x)) for x in ox])
                except Exception:
                    pass
        if not ox_vals:
            ox_vals = [_element_prop(e).get("abs_oxidation", np.nan) for e in els]
        oxv = np.asarray([x for x in ox_vals if np.isfinite(x)], dtype=float)
        if oxv.size:
            r["mean_abs_oxidation_state"] = float(np.mean(oxv))
            r["max_abs_oxidation_state"] = float(np.max(oxv))
            r["range_abs_oxidation_state"] = float(np.max(oxv) - np.min(oxv))
            r["std_abs_oxidation_state"] = float(np.std(oxv))
        d0 = {"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W"}
        lone = {"Bi", "Pb", "Sn", "Sb", "Te", "Tl", "Se"}
        heavy = {"I", "Br", "Te", "Se", "Sb", "Bi", "Pb", "Sn", "Tl", "Ba", "Cs", "Hg", "Au", "Pt"}
        light = {"Li", "Be", "B", "C", "N", "O", "F", "Mg", "Al", "Si", "P"}
        r["d0_cation_fraction"] = sum(fracs.get(e, 0.0) for e in d0)
        r["has_d0_cation"] = int(bool(els & d0))
        r["lone_pair_cation_fraction"] = sum(fracs.get(e, 0.0) for e in lone)
        r["has_lone_pair_cation"] = int(bool(els & lone))
        r["heavy_polarizable_fraction"] = sum(fracs.get(e, 0.0) for e in heavy)
        r["has_heavy_polarizable"] = int(bool(els & heavy))
        r["light_wide_gap_fraction"] = sum(fracs.get(e, 0.0) for e in light)
        r["has_light_wide_gap_chemistry"] = int(bool(els & light) and bool(els & {"O", "N", "F"}))
        r["halide_fraction"] = sum(fracs.get(e, 0.0) for e in {"F", "Cl", "Br", "I"})
        r["oxide_d0_interaction"] = r.get("oxide_fraction", 0.0) * r["d0_cation_fraction"]
        r["nitride_d0_interaction"] = r.get("nitride_fraction", 0.0) * r["d0_cation_fraction"]
        r["oxide_lone_pair_interaction"] = r.get("oxide_fraction", 0.0) * r["lone_pair_cation_fraction"]
        r["nitride_lone_pair_interaction"] = r.get("nitride_fraction", 0.0) * r["lone_pair_cation_fraction"]
        r["d0_lone_pair_interaction"] = r["d0_cation_fraction"] * r["lone_pair_cation_fraction"]
        r["halide_heavy_interaction"] = r["halide_fraction"] * r["heavy_polarizable_fraction"]
        r["fluoride_light_widegap_interaction"] = r.get("fluoride_fraction", 0.0) * r["light_wide_gap_fraction"]
        r["driver_ionic_softness_score"] = r.get("ionic_character_proxy", 0.0) * (1.0 + r.get("range_ionic_radius", 0.0))
        r["driver_polar_softness_score"] = (r["d0_cation_fraction"] + r["lone_pair_cation_fraction"] + 0.5 * r["heavy_polarizable_fraction"]) * (1.0 + r.get("range_en", 0.0))
        r["driver_high_eps_ionic_score"] = 3.23 * r["oxide_d0_interaction"] + 2.85 * r["nitride_d0_interaction"] + 2.54 * r["d0_cation_fraction"] + 2.30 * r["lone_pair_cation_fraction"] + 2.28 * r["oxide_lone_pair_interaction"]
        r["driver_high_eij_score"] = 3.29 * r["oxide_d0_interaction"] + 2.99 * r["nitride_d0_interaction"] + 2.68 * r["d0_cation_fraction"] + 2.35 * r["oxide_lone_pair_interaction"] + 1.49 * r["lone_pair_cation_fraction"]
        r["driver_high_polarization_score"] = 6.85 * r["nitride_d0_interaction"] + 6.02 * r.get("nitride_fraction", 0.0) + 2.40 * r["light_wide_gap_fraction"] + 2.02 * r.get("pnictogen_frac", 0.0) + 1.17 * r["d0_cation_fraction"]
        r["driver_high_polar_bandgap_score"] = 6.47 * r["light_wide_gap_fraction"] + 4.14 * r.get("fluoride_fraction", 0.0) + 1.60 * r["halide_fraction"] + 1.41 * r["halide_heavy_interaction"] + 1.29 * r.get("oxide_fraction", 0.0)
        rows.append(r)
    return pd.concat([out, pd.DataFrame(rows, index=out.index)], axis=1).replace([np.inf, -np.inf], np.nan)


def add_proxy_and_magpieex_features(df: pd.DataFrame, formula_col: str) -> pd.DataFrame:
    out = df.copy()
    rows = []
    for formula in out[formula_col].astype(str):
        fracs = parse_formula_fractions(formula)
        els = list(fracs.keys())
        weights = np.asarray([fracs[e] for e in els], dtype=float) if els else np.asarray([1.0])
        props = {e: _element_prop(e) for e in els}
        r: Dict[str, float] = {}
        vals = weights if els else np.asarray([0.0])
        r["proxy_n_elements"] = len(els)
        r["proxy_total_atoms_formula"] = float(sum(parse_formula_amounts(formula).values()))
        r["proxy_max_fraction"] = float(vals.max())
        r["proxy_min_fraction"] = float(vals.min())
        r["proxy_frac_entropy"] = float(-np.sum(vals * np.log(vals + 1e-12)))
        r["proxy_frac_l2"] = float(np.sqrt(np.sum(vals**2)))
        r["proxy_frac_l3"] = float(np.sum(vals**3) ** (1.0 / 3.0))
        for key, name in [
            ("Z", "Z"),
            ("group", "group"),
            ("period", "period"),
            ("atomic_weight", "atomic_weight"),
            ("electronegativity", "electronegativity"),
            ("covalent_radius_pm", "covalent_radius_pm"),
            ("atomic_radius_pm", "atomic_radius_pm"),
            ("atomic_volume_proxy", "atomic_volume_proxy"),
        ]:
            arr = np.asarray([props[e][key] for e in els], dtype=float) if els else np.asarray([np.nan])
            st = _weighted_stats(arr, weights)
            for stat, value in st.items():
                r[f"proxy_{name}_{stat}"] = value
        r["proxy_radius_mismatch"] = r.get("proxy_atomic_radius_pm_range", np.nan)
        r["proxy_radius_cv"] = r.get("proxy_atomic_radius_pm_std", np.nan) / (r.get("proxy_atomic_radius_pm_mean", np.nan) + 1e-12)
        r["proxy_en_mismatch"] = r.get("proxy_electronegativity_range", np.nan)
        r["proxy_mass_radius_ratio_mean"] = r.get("proxy_atomic_weight_mean", np.nan) / (r.get("proxy_atomic_radius_pm_mean", np.nan) + 1e-12)
        r["proxy_mass_volume_ratio"] = r.get("proxy_atomic_weight_mean", np.nan) / (r.get("proxy_atomic_volume_proxy_mean", np.nan) + 1e-12)
        r["proxy_packing_radius_cube_mean"] = r.get("proxy_atomic_radius_pm_mean", np.nan) ** 3
        r["proxy_avg_Z_over_radius"] = r.get("proxy_Z_mean", np.nan) / (r.get("proxy_atomic_radius_pm_mean", np.nan) + 1e-12)
        r["proxy_avg_en_over_radius"] = r.get("proxy_electronegativity_mean", np.nan) / (r.get("proxy_atomic_radius_pm_mean", np.nan) + 1e-12)
        r["proxy_charge_transfer_tendency"] = r.get("proxy_electronegativity_range", 0.0) * r.get("proxy_frac_entropy", 0.0)
        groups = {
            "proxy_alkali_alkaline_fraction": {"Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba"},
            "proxy_transition_metal_fraction": {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Y", "Zr", "Nb", "Mo", "Ru", "Rh", "Pd", "Ag", "Cd", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au"},
            "proxy_p_block_fraction": {"B", "C", "N", "O", "F", "Al", "Si", "P", "S", "Cl", "Ga", "Ge", "As", "Se", "Br", "In", "Sn", "Sb", "Te", "I", "Tl", "Pb", "Bi"},
        }
        for cname, group in groups.items():
            r[cname] = sum(fracs.get(e, 0.0) for e in group)
        r["proxy_oxygen_fraction"] = fracs.get("O", 0.0)
        r["proxy_nitrogen_fraction"] = fracs.get("N", 0.0)
        r["proxy_hf_zr_ti_fraction"] = sum(fracs.get(e, 0.0) for e in {"Hf", "Zr", "Ti"})
        r["proxy_nb_ta_fraction"] = sum(fracs.get(e, 0.0) for e in {"Nb", "Ta"})
        r["proxy_al_fraction"] = fracs.get("Al", 0.0)
        r.update(_magpieex_from_props(fracs, props))
        rows.append(r)
    return pd.concat([out, pd.DataFrame(rows, index=out.index)], axis=1).replace([np.inf, -np.inf], np.nan)


def _magpieex_from_props(fracs: Dict[str, float], props: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    if not fracs:
        return {}
    anion_set = {"O", "N", "F", "S", "Se", "Te", "Cl", "Br", "I"}
    en_vals = np.asarray([props[e]["electronegativity"] for e in fracs], dtype=float)
    en_mean = float(np.nanmean(en_vals)) if np.isfinite(en_vals).any() else 2.0
    anions = [e for e in fracs if e in anion_set or props[e]["electronegativity"] >= en_mean]
    cations = [e for e in fracs if e not in anions]
    if not cations:
        cations = [min(fracs, key=lambda e: props[e].get("electronegativity", np.inf))]
    if not anions:
        anions = [max(fracs, key=lambda e: props[e].get("electronegativity", -np.inf))]
    out: Dict[str, float] = {
        "magpieex_n_cation_elements": len(set(cations)),
        "magpieex_n_anion_elements": len(set(anions)),
        "magpieex_cation_fraction": sum(fracs[e] for e in cations),
        "magpieex_anion_fraction": sum(fracs[e] for e in anions),
    }
    out["magpieex_cation_anion_balance"] = out["magpieex_cation_fraction"] - out["magpieex_anion_fraction"]
    prop_map = {
        "en": "electronegativity",
        "ionic_radius": "atomic_radius_pm",
        "atomic_number": "Z",
        "atomic_mass": "atomic_weight",
        "period": "period",
        "group": "group",
        "valence_proxy": "valence_proxy",
        "first_ionization": "first_ionization",
        "electron_affinity": "electron_affinity",
        "polarizability_proxy": "polarizability_proxy",
    }
    for label, key in prop_map.items():
        cat = _subset_weighted_mean(cations, fracs, props, key)
        an = _subset_weighted_mean(anions, fracs, props, key)
        out[f"magpieex_cation_mean_{label}"] = cat
        out[f"magpieex_anion_mean_{label}"] = an
        out[f"magpieex_cation_anion_delta_{label}"] = cat - an
        out[f"magpieex_abs_cation_anion_delta_{label}"] = abs(cat - an)
        out[f"magpieex_cation_anion_ratio_{label}"] = cat / (an + 1e-12)
    out["magpieex_bond_ionicity_pauling"] = 1.0 - np.exp(-0.25 * out.get("magpieex_abs_cation_anion_delta_en", 0.0) ** 2)
    out["magpieex_charge_transfer_asymmetry"] = out.get("magpieex_cation_anion_delta_en", 0.0) * out["magpieex_cation_anion_balance"]
    out["magpieex_delta_ionization_minus_electron_affinity"] = out.get("magpieex_cation_mean_first_ionization", 0.0) - out.get("magpieex_anion_mean_electron_affinity", 0.0)
    out["magpieex_cation_mean_abs_oxidation"] = _subset_weighted_mean(cations, fracs, props, "abs_oxidation")
    out["magpieex_anion_mean_abs_oxidation"] = _subset_weighted_mean(anions, fracs, props, "abs_oxidation")
    out["magpieex_oxidation_asymmetry"] = out["magpieex_cation_mean_abs_oxidation"] - out["magpieex_anion_mean_abs_oxidation"]
    out["magpieex_charge_neutrality_residual"] = abs(out["magpieex_cation_fraction"] - out["magpieex_anion_fraction"])
    out["magpieex_d0_cation_fraction"] = sum(fracs.get(e, 0.0) for e in {"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W"})
    out["magpieex_lone_pair_cation_fraction"] = sum(fracs.get(e, 0.0) for e in {"Bi", "Pb", "Sn", "Sb", "Te", "Tl", "Se"})
    out["magpieex_oxide_d0_cation_bond_polarity"] = fracs.get("O", 0.0) * out["magpieex_d0_cation_fraction"] * out["magpieex_bond_ionicity_pauling"]
    out["magpieex_oxide_lone_pair_bond_polarity"] = fracs.get("O", 0.0) * out["magpieex_lone_pair_cation_fraction"] * out["magpieex_bond_ionicity_pauling"]
    out["magpieex_polar_soft_lattice_score"] = (out["magpieex_d0_cation_fraction"] + out["magpieex_lone_pair_cation_fraction"]) * (1.0 + out.get("magpieex_abs_cation_anion_delta_ionic_radius", 0.0))
    return out


def _subset_weighted_mean(elements: Sequence[str], fracs: Dict[str, float], props: Dict[str, Dict[str, float]], key: str) -> float:
    vals = np.asarray([props[e].get(key, np.nan) for e in elements], dtype=float)
    w = np.asarray([fracs[e] for e in elements], dtype=float)
    mask = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    if not mask.any():
        return 0.0
    return float(np.sum(vals[mask] * w[mask]) / np.sum(w[mask]))


def add_training_schema_formula_proxies(df: pd.DataFrame, formula_col: str = "formula") -> pd.DataFrame:
    out = df.copy()
    rows = []
    for formula in out[formula_col].astype(str):
        counts = parse_formula_amounts(formula)
        total_atoms = float(sum(counts.values()))
        n_elements = float(len(counts))
        mass_amu = 0.0
        sphere_volume_a3 = 0.0
        for el, amount in counts.items():
            props = _element_prop(el)
            mass = props.get("atomic_weight", np.nan)
            radius_pm = props.get("atomic_radius_pm", np.nan)
            if np.isfinite(mass):
                mass_amu += float(amount) * float(mass)
            if np.isfinite(radius_pm) and radius_pm > 0:
                radius_a = float(radius_pm) / 100.0
                sphere_volume_a3 += float(amount) * (4.0 * np.pi * radius_a**3 / 3.0)
        volume_a3 = sphere_volume_a3 / 0.64 if sphere_volume_a3 > 0 else np.nan
        density_g_cm3 = (mass_amu * 1.66053906660 / volume_a3) if np.isfinite(volume_a3) and volume_a3 > 0 else np.nan
        rows.append(
            {
                "nelements": n_elements,
                "formula_total_atoms": total_atoms,
                "formula_mass_amu": mass_amu,
                "formula_volume_proxy_A3": volume_a3,
                "formula_density_proxy_g_cm3": density_g_cm3,
            }
        )
    meta = pd.DataFrame(rows, index=out.index)
    for col in meta.columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(meta[col])
        else:
            out[col] = meta[col]
    return out


def build_formula_features(
    formulas: Sequence[str],
    strict_matminer: bool = False,
    cache_csv: Optional[Path] = None,
) -> pd.DataFrame:
    df = pd.DataFrame({"formula": list(formulas)})
    df["material_id"] = [f"input_{i:05d}" for i in range(len(df))]
    df["Identifier"] = df["material_id"]
    df["Formula"] = df["formula"]
    df["formula_reduced"] = df["formula"].map(reduced_formula_safe)
    df = add_training_schema_formula_proxies(df, "formula")
    df = _apply_matminer(df, "formula", strict=strict_matminer)
    df = add_domain_composition_features(df, "formula")
    df = add_proxy_and_magpieex_features(df, "formula")
    df = deduplicate_columns(df)
    if cache_csv is not None:
        cache_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_csv, index=False)
    return df


def align_feature_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    missing = [c for c in columns if c not in out.columns]
    if missing:
        out = pd.concat([out, pd.DataFrame(np.nan, index=out.index, columns=missing)], axis=1)
    return out[list(columns)]


def normalize_rows(P: np.ndarray) -> np.ndarray:
    P = np.clip(np.asarray(P, dtype=float), 1e-12, None)
    return P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)


def add_formula_family_features(df: pd.DataFrame, formula_col: str = "formula", prefix: str = "chem") -> pd.DataFrame:
    if formula_col not in df.columns:
        return df
    out = df.copy()
    rows = []
    sets = {
        "alkali": set("Li Na K Rb Cs Fr".split()),
        "alkaline": set("Be Mg Ca Sr Ba Ra".split()),
        "d0": set("Ti Zr Hf V Nb Ta Mo W".split()),
        "tm": set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au".split()),
        "lone": set("Pb Bi Sn Sb Te Se Tl In".split()),
        "hal": set("F Cl Br I".split()),
        "chalc": set("O S Se Te".split()),
        "pnict": set("N P As Sb Bi".split()),
        "rare": set("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()),
        "high_pol": set("I Br Te Se Bi Pb Tl Sn Sb".split()),
        "oxide_formers": set("Ti Zr Hf Nb Ta W Mo V Al Si P B".split()),
    }
    for f in out[formula_col].astype(str):
        x = parse_formula_fractions(f)
        vals = np.asarray(list(x.values()), dtype=float) if x else np.asarray([0.0])
        frac = lambda s: float(sum(v for k, v in x.items() if k in s))
        o = float(x.get("O", 0.0))
        row = {
            f"{prefix}_n_elements": int(len(x)),
            f"{prefix}_max_atomic_fraction": float(vals.max()),
            f"{prefix}_composition_entropy": float(-(vals[vals > 0] * np.log(vals[vals > 0])).sum()) if vals.size else 0.0,
            f"{prefix}_oxygen_fraction": o,
            f"{prefix}_chalcogen_fraction": frac(sets["chalc"]),
            f"{prefix}_halogen_fraction": frac(sets["hal"]),
            f"{prefix}_pnictogen_fraction": frac(sets["pnict"]),
            f"{prefix}_transition_metal_fraction": frac(sets["tm"]),
            f"{prefix}_d0_metal_fraction": frac(sets["d0"]),
            f"{prefix}_lone_pair_fraction": frac(sets["lone"]),
            f"{prefix}_rare_earth_fraction": frac(sets["rare"]),
            f"{prefix}_alkali_fraction": frac(sets["alkali"]),
            f"{prefix}_alkaline_fraction": frac(sets["alkaline"]),
            f"{prefix}_high_polarizability_fraction": frac(sets["high_pol"]),
            f"{prefix}_oxide_former_fraction": frac(sets["oxide_formers"]),
        }
        row[f"{prefix}_oxide_tm_interaction"] = row[f"{prefix}_oxygen_fraction"] * row[f"{prefix}_transition_metal_fraction"]
        row[f"{prefix}_oxide_d0_interaction"] = row[f"{prefix}_oxygen_fraction"] * row[f"{prefix}_d0_metal_fraction"]
        row[f"{prefix}_oxide_lone_pair_interaction"] = row[f"{prefix}_oxygen_fraction"] * row[f"{prefix}_lone_pair_fraction"]
        row[f"{prefix}_halide_heavy_interaction"] = row[f"{prefix}_halogen_fraction"] * row[f"{prefix}_high_polarizability_fraction"]
        row[f"{prefix}_polar_softness_proxy"] = (row[f"{prefix}_lone_pair_fraction"] + row[f"{prefix}_d0_metal_fraction"] + row[f"{prefix}_high_polarizability_fraction"]) * (o + 0.5 * row[f"{prefix}_chalcogen_fraction"] + 0.5 * row[f"{prefix}_halogen_fraction"])
        row[f"{prefix}_ionic_softness_proxy"] = (row[f"{prefix}_alkali_fraction"] + row[f"{prefix}_alkaline_fraction"] + row[f"{prefix}_rare_earth_fraction"]) * (o + row[f"{prefix}_chalcogen_fraction"] + row[f"{prefix}_halogen_fraction"])
        row[f"{prefix}_complexity_x_softness"] = row[f"{prefix}_composition_entropy"] * (row[f"{prefix}_lone_pair_fraction"] + row[f"{prefix}_d0_metal_fraction"] + row[f"{prefix}_transition_metal_fraction"] + row[f"{prefix}_high_polarizability_fraction"])
        rows.append(row)
    return pd.concat([out, pd.DataFrame(rows, index=out.index)], axis=1).replace([np.inf, -np.inf], np.nan)


def _num(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(default).astype(float)


def add_dielectric_component_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dielectric_prediction_cols = [
        "predicted_eps_electronic_avg",
        "predicted_eps_ionic_avg",
        "predicted_eps_ionic_avg_direct",
        "predicted_eps_ionic_avg_from_total_residual",
        "predicted_eps_total_avg",
        "predicted_eps_total_avg_direct",
        "predicted_eps_total_avg_pre_for_ionic",
        "predicted_eps_total_avg_component_sum",
    ]
    for c in dielectric_prediction_cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    if "predicted_eps_total_avg" not in out.columns and {"predicted_eps_electronic_avg", "predicted_eps_ionic_avg"} <= set(out.columns):
        out["predicted_eps_total_avg"] = out["predicted_eps_electronic_avg"].fillna(0).clip(lower=0) + out["predicted_eps_ionic_avg"].fillna(0).clip(lower=0)
    for c in dielectric_prediction_cols:
        if c in out.columns:
            out[f"log10_{c}"] = np.log10(np.clip(out[c].astype(float).values, 1e-9, None))
    for c in ["predicted_eps_total_avg_direct", "predicted_eps_total_avg_pre_for_ionic"]:
        if c in out.columns and "predicted_eps_electronic_avg" in out.columns:
            res = np.clip(out[c].astype(float).values - out["predicted_eps_electronic_avg"].astype(float).fillna(0.0).values, 0.0, None)
            cname = c.replace("predicted_eps_total_avg", "predicted_eps_ionic_residual")
            out[cname] = res
            out[f"log10_{cname}"] = np.log10(res + DIELECTRIC_LOG_OFFSET)
            out[f"{cname}_to_elec"] = res / (out["predicted_eps_electronic_avg"].astype(float).values + 1e-9)
    if {"predicted_eps_electronic_avg", "predicted_eps_ionic_avg"} <= set(out.columns):
        denom = out.get("predicted_eps_total_avg", out["predicted_eps_electronic_avg"] + out["predicted_eps_ionic_avg"]).astype(float).values + 1e-9
        out["predicted_dielectric_elec_frac"] = out["predicted_eps_electronic_avg"].astype(float).values / denom
        out["predicted_dielectric_ionic_frac"] = out["predicted_eps_ionic_avg"].astype(float).values / denom
        out["predicted_dielectric_ionic_to_elec"] = out["predicted_eps_ionic_avg"].astype(float).values / (out["predicted_eps_electronic_avg"].astype(float).values + 1e-9)
        out["predicted_eps_ionic_avg_to_elec"] = out["predicted_dielectric_ionic_to_elec"]
    if "predicted_eps_total_avg" in out.columns:
        eps_t = _num(out, "predicted_eps_total_avg", 1.0).clip(lower=1e-9)
        if "point_group_confidence" in out.columns:
            out["confidence_weighted_dielectric"] = eps_t * _num(out, "point_group_confidence")
        for c in [c for c in out.columns if c.startswith("pg_prior_")]:
            out[f"dielectric_total_x_{c}"] = eps_t * _num(out, c)
    if "predicted_eps_electronic_avg" in out.columns:
        eps_e = _num(out, "predicted_eps_electronic_avg", 1.0).clip(lower=1e-9)
        log_eps_e = np.log10(eps_e)
        if "point_group_confidence" in out.columns:
            out["confidence_weighted_eps_electronic"] = eps_e * _num(out, "point_group_confidence")
        for c in [c for c in out.columns if c.startswith("pg_prior_")]:
            out[f"dielectric_electronic_x_{c}"] = eps_e * _num(out, c)
            out[f"log_eps_electronic_x_{c}"] = log_eps_e * _num(out, c)
    if "predicted_eps_ionic_avg" in out.columns:
        ei = _num(out, "predicted_eps_ionic_avg").clip(lower=0.0).values
        log_ei = np.log10(ei + DIELECTRIC_LOG_OFFSET)
        out["sqrt_predicted_eps_ionic_avg"] = np.sqrt(ei)
        out["tail_gate_predicted_eps_ionic_avg"] = 1.0 / (1.0 + np.exp(-5.0 * (log_ei - np.nanmedian(log_ei))))
        out["piezo_coupled_log_eps_i"] = log_ei
        out["piezo_coupled_log_eps_i_sq"] = log_ei**2
        out["piezo_coupled_sqrt_eps_i"] = np.sqrt(ei)
        out["piezo_coupled_eps_i_tail_gate"] = 1.0 / (1.0 + np.exp(-5.0 * (log_ei - np.nanmedian(log_ei))))
        for gate_col in ["driver_high_eij_score", "driver_high_eps_ionic_score", "driver_ionic_softness_score", "driver_polar_softness_score", "pg_prior_piezoelectric_allowed", "functional_prob_piezoelectric_allowed", "point_group_confidence", "d0_cation_fraction", "lone_pair_cation_fraction", "oxide_d0_interaction", "nitride_d0_interaction", "oxide_lone_pair_interaction"]:
            if gate_col in out.columns:
                safe = gate_col.replace(" ", "_").replace("/", "_")
                g = _num(out, gate_col).values
                out[f"piezo_coupled_log_eps_i_x_{safe}"] = log_ei * g
                out[f"piezo_coupled_tail_eps_i_x_{safe}"] = out["piezo_coupled_eps_i_tail_gate"].values * g
                out[f"piezo_coupled_eps_ionic_log_x_{safe}"] = log_ei * g
                out[f"piezo_coupled_eps_ionic_tail_x_{safe}"] = out["piezo_coupled_eps_i_tail_gate"].values * g
        out["piezo_coupled_log_eps_ionic"] = log_ei
        out["piezo_coupled_tail_eps_ionic"] = out["piezo_coupled_eps_i_tail_gate"]
    ionic_sources = [
        "predicted_eps_ionic_avg",
        "predicted_eps_ionic_avg_direct",
        "predicted_eps_ionic_avg_from_total_residual",
    ]
    elec = None
    if "predicted_eps_electronic_avg" in out.columns:
        elec = _num(out, "predicted_eps_electronic_avg").clip(lower=0.0).values
    available = []
    for c in ionic_sources:
        if c not in out.columns:
            continue
        x = _num(out, c).clip(lower=0.0).values
        available.append(c)
        safe = c.replace("predicted_eps_", "eps_").replace("_avg", "").replace("_from_total_residual", "_residual")
        log_x = np.log10(x + DIELECTRIC_LOG_OFFSET)
        tail_x = 1.0 / (1.0 + np.exp(-5.0 * (log_x - np.nanmedian(log_x))))
        out[f"log10_{c}"] = log_x
        out[f"sqrt_{c}"] = np.sqrt(x)
        out[f"tail_gate_{c}"] = tail_x
        if elec is not None:
            out[f"{c}_to_elec"] = x / (elec + 1e-9)
        out[f"piezo_coupled_log_{safe}"] = log_x
        out[f"piezo_coupled_tail_{safe}"] = tail_x

    if {"predicted_eps_ionic_avg_direct", "predicted_eps_ionic_avg_from_total_residual"} <= set(out.columns):
        direct = _num(out, "predicted_eps_ionic_avg_direct").clip(lower=0.0).values
        residual = _num(out, "predicted_eps_ionic_avg_from_total_residual").clip(lower=0.0).values
        out["piezo_coupled_residual_minus_direct_eps_i"] = residual - direct
        out["piezo_coupled_residual_to_direct_eps_i"] = residual / (direct + 1e-9)
        out["piezo_coupled_log_residual_to_direct_eps_i"] = np.log10((residual + DIELECTRIC_LOG_OFFSET) / (direct + DIELECTRIC_LOG_OFFSET))
        out["piezo_coupled_eps_i_disagreement_gate"] = 1.0 / (1.0 + np.exp(-3.0 * out["piezo_coupled_log_residual_to_direct_eps_i"].values))

    gate_cols = [
        "driver_high_eij_score",
        "driver_high_eps_ionic_score",
        "driver_ionic_softness_score",
        "driver_polar_softness_score",
        "pg_prior_piezoelectric_allowed",
        "functional_prob_piezoelectric_allowed",
        "point_group_confidence",
        "d0_cation_fraction",
        "lone_pair_cation_fraction",
        "oxide_d0_interaction",
        "nitride_d0_interaction",
        "oxide_lone_pair_interaction",
        "high_response_bias_score",
    ]
    for src in available:
        log_col = f"log10_{src}"
        tail_col = f"tail_gate_{src}"
        if log_col not in out.columns or tail_col not in out.columns:
            continue
        for gate_col in gate_cols:
            if gate_col not in out.columns:
                continue
            safe_src = src.replace("predicted_eps_", "eps_").replace("_avg", "")
            safe_gate = gate_col.replace(" ", "_").replace("/", "_")
            g = _num(out, gate_col).values
            out[f"piezo_coupled_{safe_src}_log_x_{safe_gate}"] = out[log_col].values * g
            out[f"piezo_coupled_{safe_src}_tail_x_{safe_gate}"] = out[tail_col].values * g
    return out.replace([np.inf, -np.inf], np.nan)


def apply_ionic_component_consistency_features(
    df: pd.DataFrame,
    base_weight: float = 0.76,
    tail_extra: float = 0.18,
    tail_uplift_strength: float = 0.12,
) -> pd.DataFrame:
    """Create the same direct/residual/blended ionic prior used downstream."""
    out = df.copy()
    required = {"predicted_eps_ionic_avg", "predicted_eps_electronic_avg", "predicted_eps_total_avg_direct"}
    if not required.issubset(out.columns):
        return out

    direct = _num(out, "predicted_eps_ionic_avg").clip(lower=0.0).values
    elec = _num(out, "predicted_eps_electronic_avg").clip(lower=0.0).values
    total = _num(out, "predicted_eps_total_avg_direct").clip(lower=0.0).values
    residual = np.clip(total - elec, 0.0, None)
    log_res = np.log10(residual + DIELECTRIC_LOG_OFFSET)
    log_dir = np.log10(direct + DIELECTRIC_LOG_OFFSET)
    rank_res = pd.Series(log_res).rank(pct=True).values.astype(float)
    rank_dir = pd.Series(log_dir).rank(pct=True).values.astype(float)
    tail_rank = np.maximum(rank_res, rank_dir)
    w_res = float(base_weight) + float(tail_extra) / (1.0 + np.exp(-16.0 * (tail_rank - 0.74)))
    w_res = np.clip(w_res, 0.0, 0.96)
    w_res = np.where(residual < direct, np.minimum(w_res, 0.30), w_res)
    blend = np.clip((1.0 - w_res) * direct + w_res * residual, 0.0, None)

    if tail_uplift_strength and tail_uplift_strength > 0:
        score_cols = [
            c for c in [
                "driver_high_eps_ionic_score",
                "driver_ionic_softness_score",
                "has_d0_cation",
                "oxide_d0_interaction",
                "nitride_d0_interaction",
                "has_lone_pair_cation",
                "has_heavy_polarizable",
            ] if c in out.columns
        ]
        if score_cols:
            S = out[score_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).values
            lo = np.nanpercentile(S, 5, axis=0)
            hi = np.nanpercentile(S, 95, axis=0)
            Sn = np.clip((S - lo) / (hi - lo + 1e-9), 0.0, 1.0)
            driver_gate = np.nanmean(Sn, axis=1)
        else:
            driver_gate = np.zeros(len(out), dtype=float)
        residual_gate = 1.0 / (1.0 + np.exp(-18.0 * (tail_rank - 0.84)))
        positive_residual_gate = (residual >= direct).astype(float)
        uplift = 1.0 + float(tail_uplift_strength) * residual_gate * (0.35 + 0.65 * driver_gate) * positive_residual_gate
        blend = np.clip(blend * uplift, 0.0, None)

    out["predicted_eps_ionic_avg_direct"] = direct
    out["predicted_eps_ionic_avg_from_total_residual"] = residual
    out["predicted_eps_ionic_avg"] = blend
    out["log10_predicted_eps_ionic_avg"] = np.log10(blend + DIELECTRIC_LOG_OFFSET)
    return out.replace([np.inf, -np.inf], np.nan)


def add_safe_physics_prior_interactions(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = df.copy()
    for cols, name in [
        ([c for c in out.columns if c.startswith("crystal_sys_prob_")], "cs"),
        ([c for c in out.columns if c.startswith("pg_prob_")], "pg"),
        ([c for c in out.columns if c.startswith("functional_cluster_prob_")], "functional_cluster"),
    ]:
        if cols:
            P = out[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(float)
            P = normalize_rows(P)
            top = np.sort(P, axis=1)
            out[f"{prefix}_{name}_entropy"] = -np.sum(P * np.log(np.clip(P, 1e-12, None)), axis=1)
            out[f"{prefix}_{name}_top1_prob"] = top[:, -1]
            out[f"{prefix}_{name}_top2_prob"] = top[:, -2] if P.shape[1] > 1 else 0.0
            out[f"{prefix}_{name}_margin"] = out[f"{prefix}_{name}_top1_prob"] - out[f"{prefix}_{name}_top2_prob"]
    if "predicted_eps_electronic_avg" in out.columns:
        eps = _num(out, "predicted_eps_electronic_avg").clip(lower=1e-9)
        log_eps = np.log10(eps)
        out[f"{prefix}_eps_electronic_log10"] = np.log10(eps)
        out[f"{prefix}_eps_electronic_sqrt"] = np.sqrt(eps)
        for c in ["point_group_confidence", "crystal_system_confidence", "functional_cluster_confidence_hybrid"]:
            if c in out.columns:
                out[f"{prefix}_eps_electronic_x_{c}"] = eps * _num(out, c)
        for c in [c for c in out.columns if c.startswith("pg_prob_")]:
            out[f"{prefix}_logeps_x_{c}"] = log_eps * _num(out, c)
        for c in [c for c in out.columns if c.startswith("pg_prior_") or c.startswith("functional_prob_")]:
            if any(k in c for k in FUNCTIONAL_TARGETS):
                out[f"{prefix}_eps_electronic_x_{c}"] = eps * _num(out, c)
                out[f"{prefix}_logeps_electronic_x_{c}"] = log_eps * _num(out, c)
    groups = {
        "polar_pg_probability_sum": ["1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"],
        "piezo_pg_probability_sum": ["1", "2", "m", "222", "mm2", "4", "-4", "422", "4mm", "-42m", "3", "32", "3m", "6", "-6", "622", "6mm", "-6m2", "23", "-43m"],
        "centrosymmetric_pg_probability_sum": ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"],
    }
    for name, pgs in groups.items():
        cols = [f"pg_prob_{g}" for g in pgs if f"pg_prob_{g}" in out.columns]
        if cols:
            out[f"{prefix}_{name}"] = out[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).clip(0, 1)
    return out.replace([np.inf, -np.inf], np.nan)


def add_correlation_guided_target_priors(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    out = df.copy()
    polar_pg = ["1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"]
    piezo_pg = ["1", "2", "m", "222", "mm2", "4", "-4", "422", "4mm", "-42m", "3", "32", "3m", "6", "-6", "622", "6mm", "-6m2", "23", "-43m"]
    high_pg = ["4mm", "1", "3", "m", "mm2", "3m", "2", "6mm", "-42m"]
    centrosym = ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"]
    for names, suffix in [(polar_pg, "polar_pg_prob"), (piezo_pg, "piezo_pg_prob"), (high_pg, "high_piezo_pg_prob"), (centrosym, "centrosym_pg_prob")]:
        cols = [f"pg_prob_{g}" for g in names if f"pg_prob_{g}" in out.columns]
        if cols:
            out[f"{mode}_corr_{suffix}"] = out[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).clip(0, 1)
    cubic_nonpiezo = [c for c in ["pg_prob_m-3", "pg_prob_432", "pg_prob_m-3m"] if c in out.columns]
    if cubic_nonpiezo:
        out[f"{mode}_corr_cubic_nonpiezo_pg_prob"] = out[cubic_nonpiezo].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).clip(0, 1)
    driver_cols = ["driver_high_eps_ionic_score", "driver_high_eij_score", "driver_high_polarization_score", "driver_high_polar_bandgap_score", "driver_ionic_softness_score", "driver_polar_softness_score", "oxide_d0_interaction", "nitride_d0_interaction", "oxide_lone_pair_interaction", "d0_cation_fraction", "lone_pair_cation_fraction", "heavy_polarizable_fraction", "light_wide_gap_fraction", "fluoride_fraction", "halide_fraction"]
    for dc in [c for c in driver_cols if c in out.columns]:
        out[f"{mode}_corr_{dc}"] = _num(out, dc)
        for pc in [f"{mode}_corr_polar_pg_prob", f"{mode}_corr_high_piezo_pg_prob", f"{mode}_corr_centrosym_pg_prob"]:
            if pc in out.columns:
                out[f"{mode}_corr_{dc}_x_{pc}"] = _num(out, dc) * _num(out, pc)
    pg_cols = [c for c in out.columns if c.startswith("pg_prob_")]
    if pg_cols:
        P = normalize_rows(out[pg_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values)
        top = np.sort(P, axis=1)
        out[f"{mode}_corr_pg_entropy"] = -np.sum(P * np.log(np.clip(P, 1e-12, None)), axis=1)
        out[f"{mode}_corr_pg_top1"] = top[:, -1]
        out[f"{mode}_corr_pg_top2"] = top[:, -2] if P.shape[1] > 1 else 0.0
        out[f"{mode}_corr_pg_margin"] = out[f"{mode}_corr_pg_top1"] - out[f"{mode}_corr_pg_top2"]
    if "predicted_eps_electronic_avg" in out.columns:
        ee = _num(out, "predicted_eps_electronic_avg", 1.0).clip(lower=1e-9)
        logee = np.log10(ee)
        out[f"{mode}_corr_log_eps_electronic"] = logee
        out[f"{mode}_corr_log_eps_electronic_sq"] = logee**2
        out[f"{mode}_corr_inv_eps_electronic"] = 1.0 / ee
        out[f"{mode}_corr_inv_sqrt_eps_electronic"] = 1.0 / np.sqrt(ee)
        out[f"{mode}_corr_sqrt_eps_electronic"] = np.sqrt(ee)
        for c in [
            f"{mode}_corr_polar_pg_prob",
            f"{mode}_corr_high_piezo_pg_prob",
            f"{mode}_corr_centrosym_pg_prob",
            "point_group_confidence",
        ]:
            if c in out.columns:
                out[f"{mode}_corr_logeps_elec_x_{c}"] = logee * _num(out, c)
                out[f"{mode}_corr_inveps_elec_x_{c}"] = (1.0 / ee) * _num(out, c)
    if mode.startswith("piezo") and "predicted_eps_ionic_avg" in out.columns:
        ei = _num(out, "predicted_eps_ionic_avg").clip(lower=0.0)
        logei = np.log10(ei + DIELECTRIC_LOG_OFFSET)
        out[f"{mode}_corr_log_eps_ionic"] = logei
        out[f"{mode}_corr_log_eps_ionic_sq"] = logei**2
        out[f"{mode}_corr_sqrt_eps_ionic"] = np.sqrt(ei)
        out[f"{mode}_corr_eps_ionic_clip50"] = ei.clip(upper=50.0)
        if "predicted_eps_electronic_avg" in out.columns:
            ee = _num(out, "predicted_eps_electronic_avg", 1.0).clip(lower=1e-9)
            out[f"{mode}_corr_ionic_to_electronic"] = ei / ee
            out[f"{mode}_corr_log_ionic_to_electronic"] = np.log10((ei + DIELECTRIC_LOG_OFFSET) / ee)
        for c in [f"{mode}_corr_piezo_pg_prob", f"{mode}_corr_high_piezo_pg_prob", f"{mode}_corr_centrosym_pg_prob", "pg_prior_piezoelectric_allowed", "functional_prob_piezoelectric_allowed", "point_group_confidence"]:
            if c in out.columns:
                out[f"{mode}_corr_logeps_ionic_x_{c}"] = logei * _num(out, c)
                out[f"{mode}_corr_sqrteps_ionic_x_{c}"] = np.sqrt(ei) * _num(out, c)
    if mode.startswith("ferro") and "predicted_eps_electronic_avg" in out.columns:
        ee = _num(out, "predicted_eps_electronic_avg", 1.0).clip(lower=1e-9)
        for c in [f"{mode}_corr_polar_pg_prob", f"{mode}_corr_centrosym_pg_prob", "point_group_confidence", "crystal_system_confidence"]:
            if c in out.columns:
                out[f"{mode}_corr_bandgap_inverse_moss_x_{c}"] = (1.0 / np.sqrt(ee)) * _num(out, c)
    return out.replace([np.inf, -np.inf], np.nan)


def _sum_probability_columns(df: pd.DataFrame, prefix: str, names: Sequence[str]) -> pd.Series:
    cols = [f"{prefix}{n}" for n in names if f"{prefix}{n}" in df.columns]
    if not cols:
        return pd.Series(0.0, index=df.index)
    return df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).clip(0.0, 1.0)


def add_piezo_high_response_structural_family_features(df: pd.DataFrame, formula_col: str = "formula") -> pd.DataFrame:
    if formula_col not in df.columns:
        return df
    out = df.copy()
    high_pg = ["mm2", "3m", "4mm", "6mm", "m", "1", "2", "3", "4", "6"]
    mm2_3m = ["mm2", "3m"]
    out["piezo_struct_prob_high_response_pg"] = _sum_probability_columns(out, "pg_prob_", high_pg)
    out["piezo_struct_prob_mm2_3m"] = _sum_probability_columns(out, "pg_prob_", mm2_3m)
    out["piezo_struct_prob_piezo_allowed_pg"] = _sum_probability_columns(out, "pg_prob_", ["1", "2", "m", "222", "mm2", "4", "-4", "422", "4mm", "-42m", "3", "32", "3m", "6", "-6", "622", "6mm", "-6m2", "23", "-43m"])
    out["piezo_struct_prob_polar_pg"] = _sum_probability_columns(out, "pg_prob_", ["1", "2", "m", "mm2", "4", "4mm", "3", "3m", "6", "6mm"])
    out["piezo_struct_prob_centrosym_pg"] = _sum_probability_columns(out, "pg_prob_", ["-1", "2/m", "mmm", "4/m", "4/mmm", "-3", "-3m", "6/m", "6/mmm", "m-3", "m-3m"])
    out["piezo_struct_prob_orthorhombic"] = _num(out, "crystal_sys_prob_orthorhombic")
    out["piezo_struct_prob_trigonal"] = _num(out, "crystal_sys_prob_trigonal")
    out["piezo_struct_prob_tetragonal"] = _num(out, "crystal_sys_prob_tetragonal")
    out["piezo_struct_prob_high_response_cs"] = (out["piezo_struct_prob_orthorhombic"] + out["piezo_struct_prob_trigonal"] + out["piezo_struct_prob_tetragonal"]).clip(0, 1)
    records = []
    for f in out[formula_col].astype(str):
        x = parse_formula_fractions(f)
        frac = lambda s: float(sum(v for k, v in x.items() if k in s))
        bi = x.get("Bi", 0.0); ti = x.get("Ti", 0.0); o = x.get("O", 0.0)
        d0 = frac({"Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W"})
        lone = frac({"Bi", "Pb", "Sn", "Sb", "Te", "Tl", "Se"})
        a_site = frac({"Ba", "Sr", "Ca", "Pb", "Bi", "Na", "K", "La"})
        b_site = frac({"Ti", "Zr", "Hf", "Nb", "Ta", "W", "Mo", "V", "Fe", "Mn"})
        records.append({
            "piezo_struct_frac_Bi": bi,
            "piezo_struct_frac_Pb": x.get("Pb", 0.0),
            "piezo_struct_frac_Ti": ti,
            "piezo_struct_frac_O": o,
            "piezo_struct_frac_d0": d0,
            "piezo_struct_frac_lone_pair": lone,
            "piezo_struct_frac_large_A_site": a_site,
            "piezo_struct_frac_NaK": frac({"Na", "K"}),
            "piezo_struct_BiTiO_score": bi * ti * o,
            "piezo_struct_BiTiO_lone_d0_score": bi * ti * o * (1.0 + lone + d0),
            "piezo_struct_perovskite_soft_score": o * a_site * b_site * (1.0 + d0),
            "piezo_struct_aurivillius_soft_score": o * ti * bi * (1.0 + lone),
            "piezo_struct_A_B_O_balance": min(a_site, b_site, o) if x else 0.0,
        })
    out = pd.concat([out, pd.DataFrame(records, index=out.index)], axis=1)
    if "predicted_ferro_polar_bandgap_eV" in out.columns:
        egp = _num(out, "predicted_ferro_polar_bandgap_eV")
        out["piezo_struct_Egp_x_BiTiO"] = egp * out["piezo_struct_BiTiO_score"]
        out["piezo_struct_Egp_x_high_pg"] = egp * out["piezo_struct_prob_high_response_pg"]
    for c in [
        "magpieex_bond_ionicity_pauling",
        "magpieex_delta_ionization_minus_electron_affinity",
        "magpieex_abs_cation_anion_delta_en",
        "magpieex_abs_cation_anion_delta_ionic_radius",
        "magpieex_polar_soft_lattice_score",
        "magpieex_oxide_d0_cation_bond_polarity",
        "magpieex_oxide_lone_pair_bond_polarity",
    ]:
        if c in out.columns:
            v = _num(out, c)
            out[f"piezo_struct_{c}_x_high_pg"] = v * out["piezo_struct_prob_high_response_pg"]
            out[f"piezo_struct_{c}_x_mm2_3m"] = v * out["piezo_struct_prob_mm2_3m"]
            out[f"piezo_struct_{c}_x_BiTiO"] = v * out["piezo_struct_BiTiO_score"]
    if "predicted_eps_ionic_avg" in out.columns:
        logei = np.log10(_num(out, "predicted_eps_ionic_avg").clip(lower=0.0) + DIELECTRIC_LOG_OFFSET)
        out["piezo_struct_log_eps_ionic_avg"] = logei
        out["piezo_struct_log_eps_ionic_avg_x_high_pg"] = logei * out["piezo_struct_prob_high_response_pg"]
        out["piezo_struct_log_eps_ionic_avg_x_mm2_3m"] = logei * out["piezo_struct_prob_mm2_3m"]
        out["piezo_struct_log_eps_ionic_avg_x_BiTiO"] = logei * out["piezo_struct_BiTiO_score"]
        out["piezo_struct_log_eps_ionic_avg_x_perovskite"] = logei * out["piezo_struct_perovskite_soft_score"]
        out["piezo_struct_log_eps_ionic_avg_x_aurivillius"] = logei * out["piezo_struct_aurivillius_soft_score"]
    if "predicted_ferro_polarization_uC_cm2" in out.columns:
        pol = np.log10(_num(out, "predicted_ferro_polarization_uC_cm2").clip(lower=0.0) + 1.0)
        out["piezo_struct_logP_x_high_pg"] = pol * out["piezo_struct_prob_high_response_pg"]
        out["piezo_struct_logP_x_mm2_3m"] = pol * out["piezo_struct_prob_mm2_3m"]
        out["piezo_struct_logP_x_BiTiO"] = pol * out["piezo_struct_BiTiO_score"]
    out["piezo_struct_high_minus_centrosym"] = out["piezo_struct_prob_high_response_pg"] - out["piezo_struct_prob_centrosym_pg"]
    out["piezo_struct_chem_x_high_minus_centrosym"] = out["piezo_struct_BiTiO_lone_d0_score"] * out["piezo_struct_high_minus_centrosym"]
    out["piezo_struct_screening_score"] = 1.6 * out["piezo_struct_prob_mm2_3m"] + 1.1 * out["piezo_struct_prob_high_response_cs"] + 2.2 * out["piezo_struct_BiTiO_score"] + 1.4 * out["piezo_struct_aurivillius_soft_score"] + 1.1 * out["piezo_struct_perovskite_soft_score"] - 0.9 * out["piezo_struct_prob_centrosym_pg"]
    return out.replace([np.inf, -np.inf], np.nan)
