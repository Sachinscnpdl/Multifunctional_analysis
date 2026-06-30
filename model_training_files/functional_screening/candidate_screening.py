"""Alloy-inspired candidate screening pipeline with symmetry gating and multi-objective ranking."""

from __future__ import annotations

import argparse
import os
import sys
import math
from pathlib import Path
from fractions import Fraction
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

# Add the parent directory of the script to sys.path so we can import scripts.pipeline etc.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.pipeline import (
    FuncGPTPredictor,
    _expected_n_features,
    _match_feature_count,
    _append_prediction_time_interpretation_bias,
    apply_piezo_hurdle_meta_features,
)
from scripts.featurize import align_feature_frame, apply_ionic_component_consistency_features, build_formula_features
from scripts.transforms import inverse_transform_target


# CATION VALENCE MAP
CATION_VALENCES = {
    "Al": 3,
    "Hf": 4,
    "Zr": 4,
    "Ti": 4,
    "Nb": 5,
    "Ta": 5,
    "V": 5,
}

# PAULING ELECTRONEGATIVITY MAP
PAULING_EN = {
    "Al": 1.61,
    "Hf": 1.30,
    "Zr": 1.33,
    "Ti": 1.54,
    "Nb": 1.60,
    "Ta": 1.50,
    "V": 1.63,
    "O": 3.44,
    "N": 3.04,
}


def generate_composition_grid(elements: List[str], delta_x: float) -> List[Dict[str, float]]:
    """Generate all points on a cation composition grid sum(x_i) == 1."""
    n = len(elements)
    steps = int(round(1.0 / delta_x))
    
    def get_partitions(k: int, remaining_steps: int) -> list[tuple[int, ...]]:
        if k == n - 1:
            return [(remaining_steps,)]
        parts = []
        for i in range(remaining_steps + 1):
            for p in get_partitions(k + 1, remaining_steps - i):
                parts.append((i,) + p)
        return parts
        
    compositions = []
    for p in get_partitions(0, steps):
        fractions = [round(val * delta_x, 4) for val in p]
        d = dict(zip(elements, fractions))
        # Filter out cases where all cation fractions are zero
        if sum(d.values()) > 0:
            compositions.append(d)
    return compositions


def generate_charge_balanced_formula(cation_fractions: Dict[str, float], anion: str) -> str:
    """Generate a simplified charge-balanced formula using exact fractions."""
    active_cations = {c: f for c, f in cation_fractions.items() if f > 0.0}
    if not active_cations:
        return ""

    # Calculate average charge using Fraction for exact arithmetic
    avg_charge = sum(Fraction(Fraction(str(f)) * CATION_VALENCES[c]) for c, f in active_cations.items())
    anion_charge = 2 if anion == "O" else 3
    anion_fraction = avg_charge / anion_charge

    # Represent composition as exact Fractions
    fracs = {c: Fraction(str(f)) for c, f in active_cations.items()}
    fracs[anion] = anion_fraction

    # Find Least Common Multiple (LCM) of all denominators
    denominators = [f.denominator for f in fracs.values()]
    lcm = denominators[0]
    for d in denominators[1:]:
        lcm = (lcm * d) // math.gcd(lcm, d)

    # Scale to integer coefficients
    scaled = {k: int(f * lcm) for k, f in fracs.items()}

    # Simplify by dividing by Greatest Common Divisor (GCD)
    vals = list(scaled.values())
    g = vals[0]
    for v in vals[1:]:
        g = math.gcd(g, v)

    simplified = {k: v // g for k, v in scaled.items()}

    # Build formula string with sorted cations first, then anion
    cations = sorted([k for k in simplified if k != anion])
    parts = []
    for c in cations:
        cnt = simplified[c]
        parts.append(f"{c}{cnt}" if cnt > 1 else c)
    acnt = simplified[anion]
    parts.append(f"{anion}{acnt}" if acnt > 1 else anion)

    return "".join(parts)


def compute_chemical_plausibility(cation_fractions: Dict[str, float], anion: str) -> float:
    """Compute chemical plausibility score C_chem based on electronegativity difference."""
    active_cations = {c: f for c, f in cation_fractions.items() if f > 0.0}
    if not active_cations:
        return 0.0
    
    total_cations = sum(active_cations.values())
    mean_en_cations = sum(f * PAULING_EN[c] for c, f in active_cations.items()) / total_cations
    en_diff = PAULING_EN[anion] - mean_en_cations
    
    # Smooth sigmoid mapping [1.0 to 2.2 typical difference scaled to [0, 1]]
    c_chem = 1.0 / (1.0 + np.exp(-4.5 * (en_diff - 1.55)))
    return float(c_chem)


def predict_suite_with_uncertainty(suite: Dict[str, Any], df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Predict suite target along with the ensemble standard deviation (uncertainty)."""
    target = suite["target"]
    Xdf = align_feature_frame(df, suite["feature_cols"])
    pre = suite["preprocessor"]
    X_base = pre.transform(Xdf)
    X_full = _append_prediction_time_interpretation_bias(X_base, suite)
    
    if target == "e_ij_max" and suite.get("hurdle_info") is not None:
        X_full = apply_piezo_hurdle_meta_features(X_full, suite.get("hurdle_info"))

    X_tree = None
    X_tree_full = None
    if suite.get("tree_preprocessor") is not None:
        try:
            X_tree = suite["tree_preprocessor"].transform(Xdf)
            X_tree_full = _append_prediction_time_interpretation_bias(X_tree, suite)
        except Exception:
            pass

    pred_map: Dict[str, np.ndarray] = {}
    preds: List[np.ndarray] = []
    names = list(suite.get("ensemble_model_names", []))
    models = suite.get("classical_models", {})
    
    for name in names:
        if name not in models:
            continue
        model = models[name]
        expected = _expected_n_features(model)
        candidates = [c for c in [X_tree, X_tree_full, X_full, X_base] if c is not None and c.shape[1] > 0]
        Xt = None
        for cand in candidates:
            if expected is None or cand.shape[1] == expected:
                Xt = cand
                break
        if Xt is None:
            Xt = _match_feature_count(X_full, expected)
            
        pred = np.asarray(model.predict(Xt), dtype=float).reshape(-1)
        pred_map[name] = pred
        preds.append(pred)
        
    if not preds:
        raise RuntimeError(f"No valid prediction members are available for target {target}.")

    # Stacking or average ensemble
    stacker = suite.get("stacker")
    if stacker is not None and all(n in pred_map for n in getattr(stacker, "names", [])):
        pred_t = stacker.predict(pred_map)
    else:
        weights = suite.get("ensemble_weights")
        if isinstance(weights, dict):
            available = [n for n in names if n in pred_map]
            w = np.asarray([weights.get(n, 0.0) for n in available], dtype=float)
            if np.sum(np.abs(w)) <= 1e-12:
                w = np.ones(len(available), dtype=float) / max(len(available), 1)
            pred_t = np.average(np.vstack([pred_map[n] for n in available]), axis=0, weights=w)
        else:
            w = np.asarray(weights, dtype=float) if weights is not None else None
            if w is not None and len(w) != len(preds):
                w = None
            pred_t = np.average(np.vstack(preds), axis=0, weights=w)

    # Calibration
    tgc = suite.get("tail_gate_calibrator")
    if tgc is not None and getattr(tgc, "fitted_", False):
        try:
            pred_t = tgc.predict(_match_feature_count(X_full, _expected_n_features(tgc)), pred_t)
        except Exception:
            try:
                pred_t = tgc.predict(X_full, pred_t)
            except Exception:
                pass
    rc = suite.get("residual_calibrator")
    if rc is not None and getattr(rc, "fitted_", False):
        try:
            pred_t = rc.predict(X_full, pred_t)
        except Exception:
            pass

    final_pred = inverse_transform_target(pred_t, target)
    
    # Calculate uncertainty as standard deviation in physical units
    physical_preds = [inverse_transform_target(p, target) for p in preds]
    uncertainty = np.std(np.vstack(physical_preds), axis=0)
    
    return final_pred, uncertainty


def min_max_scale(val: pd.Series) -> pd.Series:
    """Scale a series to [0, 1]."""
    mn = val.min()
    mx = val.max()
    if mx - mn < 1e-12:
        return pd.Series(0.0, index=val.index)
    return (val - mn) / (mx - mn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    parser.add_argument("--results-dir", type=Path, default=project_dir / "mp_output/ml_results_formula_only")
    parser.add_argument("--output-dir", type=Path, default=script_dir / "results")
    parser.add_argument("--delta-x", type=float, default=0.1, help="Composition resolution step (default: 0.1)")
    parser.add_argument("--strict-matminer", action="store_true", help="Guarantee exact matminer featurization")
    
    # Piezo weights (alpha)
    parser.add_argument("--alpha-e", type=float, default=0.40, help="Weight for piezoelectric response (alpha_1)")
    parser.add_argument("--alpha-eps", type=float, default=0.20, help="Weight for ionic dielectric response (alpha_2)")
    parser.add_argument("--alpha-c-sym", type=float, default=0.20, help="Weight for symmetry confidence (alpha_3)")
    parser.add_argument("--alpha-c-chem", type=float, default=0.10, help="Weight for chemical plausibility (alpha_4)")
    parser.add_argument("--alpha-u", type=float, default=0.10, help="Weight for ensemble uncertainty penalty (alpha_5)")

    # Polar weights (beta)
    parser.add_argument("--beta-p", type=float, default=0.30, help="Weight for polarization (beta_1)")
    parser.add_argument("--beta-bg", type=float, default=0.15, help="Weight for band gap (beta_2)")
    parser.add_argument("--beta-c-sym", type=float, default=0.20, help="Weight for polar symmetry confidence (beta_3)")
    parser.add_argument("--beta-eps", type=float, default=0.15, help="Weight for ionic dielectric response (beta_4)")
    parser.add_argument("--beta-c-chem", type=float, default=0.10, help="Weight for chemical plausibility (beta_5)")
    parser.add_argument("--beta-u", type=float, default=0.10, help="Weight for spontaneous polarization uncertainty (beta_6)")
    
    args = parser.parse_args()

    results_dir = args.results_dir.expanduser().resolve()

    if not results_dir.exists():
        print(f"Error: Results directory {results_dir} does not exist.")
        sys.exit(1)

    print(f"Initializing Candidate Screening in separate folder (delta_x = {args.delta_x})...")

    # 1. GENERATE CHEMICAL COMPOSITIONS AND CHARGE-BALANCED FORMULAS
    spaces = [
        # ZrHfNb-derived oxides
        {"cations": ["Hf", "Zr", "Nb"], "anion": "O", "name": "ZrHfNb-derived oxides"},
        # VNbTa-derived oxides
        {"cations": ["V", "Nb", "Ta", "Ti"], "anion": "O", "name": "VNbTa-derived oxides"},
        # Al-Nb-Ti-V-Zr-derived nitrides & oxides
        {"cations": ["Al", "Hf"], "anion": "N", "name": "Al-Hf nitrides"},
        {"cations": ["Al", "Zr"], "anion": "N", "name": "Al-Zr nitrides"},
        {"cations": ["Al", "Ti"], "anion": "N", "name": "Al-Ti nitrides"},
        {"cations": ["Al", "Nb"], "anion": "N", "name": "Al-Nb nitrides"},
        {"cations": ["Al", "Nb", "Ti", "V", "Zr"], "anion": "N", "name": "Al-Nb-Ti-V-Zr nitrides"},
        {"cations": ["Al", "Nb", "Ti", "V", "Zr"], "anion": "O", "name": "Al-Nb-Ti-V-Zr oxides"},
    ]

    candidate_rows = []
    seen_formulas = set()
    
    for s in spaces:
        print(f"Generating compositions for parent alloy motif: {s['name']}...")
        compositions = generate_composition_grid(s["cations"], args.delta_x)
        for comp in compositions:
            formula = generate_charge_balanced_formula(comp, s["anion"])
            if not formula or formula in seen_formulas:
                continue
            seen_formulas.add(formula)
            c_chem = compute_chemical_plausibility(comp, s["anion"])
            
            # Map fractions to flat element columns for easy RadViz plotting later
            flat_row = {f"{c}_frac": 0.0 for c in CATION_VALENCES}
            flat_row[f"{s['anion']}_frac"] = 0.0  # to record the anion too if needed
            for c, f in comp.items():
                flat_row[f"{c}_frac"] = f

            candidate_rows.append({
                "formula": formula,
                "motif_space": s["name"],
                "anion": s["anion"],
                "c_chem": c_chem,
                "cation_fractions": comp,
                **flat_row
            })

    print(f"\nGenerated {len(candidate_rows)} unique charge-balanced candidates.")

    # 2. RUN FEATURIZATION
    formulas = [r["formula"] for r in candidate_rows]
    print("\nStarting candidate featurization (running build_formula_features)...")
    base_features = build_formula_features(formulas, strict_matminer=args.strict_matminer)

    # 3. INITIALIZE PREDICTOR AND EVALUATE SYMMETRY GATES
    predictor = FuncGPTPredictor(results_dir=results_dir, strict_matminer=args.strict_matminer)
    
    print("\nRunning Stage 1 symmetry classification...")
    symmetry_df = predictor._predict_symmetry(base_features)

    # Calculate symmetry confidence scores
    c_piezo = symmetry_df["functional_prob_piezoelectric_allowed"]
    c_polar = symmetry_df["functional_prob_pyroelectric_allowed"]

    # 4. RUN PROPERTY PREDICTIONS WITH GATING
    print("\nRunning dielectric, ferroelectric, and piezoelectric predictions with symmetry gates...")
    
    # Initialize output columns
    n_samples = len(candidate_rows)
    pred_eps_electronic = np.zeros(n_samples)
    unc_eps_electronic = np.zeros(n_samples)
    pred_eps_ionic = np.zeros(n_samples)
    unc_eps_ionic = np.zeros(n_samples)
    pred_eps_total = np.zeros(n_samples)
    
    pred_e_ij = np.zeros(n_samples)
    unc_e_ij = np.zeros(n_samples)
    
    pred_polarization = np.zeros(n_samples)
    unc_polarization = np.zeros(n_samples)
    pred_bandgap = np.zeros(n_samples)
    unc_bandgap = np.zeros(n_samples)

    # Dielectric evaluates for all
    diel_frame = predictor._dielectric_frame(symmetry_df)
    
    if "eps_electronic_avg" in predictor.suites:
        pe, ue = predict_suite_with_uncertainty(predictor.suites["eps_electronic_avg"], diel_frame)
        pred_eps_electronic = pe
        unc_eps_electronic = ue
        diel_frame["predicted_eps_electronic_avg"] = pe
        diel_frame = predictor._dielectric_frame(diel_frame)
        
    if "eps_total_avg_pre_for_ionic" in predictor.suites:
        p_pre, _ = predict_suite_with_uncertainty(predictor.suites["eps_total_avg_pre_for_ionic"], diel_frame)
        diel_frame["predicted_eps_total_avg_pre_for_ionic"] = p_pre
        diel_frame = predictor._dielectric_frame(diel_frame)
        
    if "eps_ionic_avg" in predictor.suites:
        pi, ui = predict_suite_with_uncertainty(predictor.suites["eps_ionic_avg"], diel_frame)
        pred_eps_ionic = pi
        unc_eps_ionic = ui
        diel_frame["predicted_eps_ionic_avg"] = pi
        diel_frame = predictor._dielectric_frame(diel_frame)

    if "eps_total_avg_direct" in predictor.suites:
        p_dir, _ = predict_suite_with_uncertainty(predictor.suites["eps_total_avg_direct"], diel_frame)
        diel_frame["predicted_eps_total_avg_direct"] = p_dir

    # Supply predicted dielectric averages to symmetry frame to be consumed by other regressions.
    symmetry_df["predicted_eps_electronic_avg"] = pred_eps_electronic
    symmetry_df["predicted_eps_ionic_avg"] = pred_eps_ionic
    if "predicted_eps_total_avg_direct" in diel_frame.columns:
        symmetry_df["predicted_eps_total_avg_direct"] = pd.to_numeric(diel_frame["predicted_eps_total_avg_direct"], errors="coerce").fillna(0.0).values
    symmetry_df = apply_ionic_component_consistency_features(symmetry_df)

    pred_eps_ionic = pd.to_numeric(symmetry_df["predicted_eps_ionic_avg"], errors="coerce").fillna(0.0).values
    pred_eps_total = pred_eps_electronic + pred_eps_ionic
    if "predicted_eps_total_avg_direct" in symmetry_df.columns:
        pred_eps_total = 0.78 * pred_eps_total + 0.22 * pd.to_numeric(symmetry_df["predicted_eps_total_avg_direct"], errors="coerce").fillna(0.0).values
    symmetry_df["predicted_eps_total_avg"] = pred_eps_total
    
    # Ferroelectric (Spontaneous polarization & Polar bandgap)
    # Check polar gate: C_polar >= 0.5
    polar_gate_mask = c_polar >= 0.5
    if polar_gate_mask.any():
        polar_indices = np.where(polar_gate_mask)[0]
        polar_sub_df = symmetry_df.iloc[polar_indices].copy()
        ferro_frame = predictor._ferro_frame(polar_sub_df)
        
        if "polarization_uC_cm2" in predictor.suites:
            pp, up = predict_suite_with_uncertainty(predictor.suites["polarization_uC_cm2"], ferro_frame)
            pred_polarization[polar_indices] = pp
            unc_polarization[polar_indices] = up
            
        if "polar_bandgap_eV" in predictor.suites:
            pbg, ubg = predict_suite_with_uncertainty(predictor.suites["polar_bandgap_eV"], ferro_frame)
            pred_bandgap[polar_indices] = pbg
            unc_bandgap[polar_indices] = ubg

    # Piezoelectric (e_ij_max)
    # Check piezo gate: C_piezo >= 0.5
    piezo_gate_mask = c_piezo >= 0.5
    if piezo_gate_mask.any():
        piezo_indices = np.where(piezo_gate_mask)[0]
        # Ingest predicted ferroelectric polarization into the frame
        symmetry_df["predicted_ferro_polarization_uC_cm2"] = pred_polarization
        piezo_sub_df = symmetry_df.iloc[piezo_indices].copy()
        piezo_frame = predictor._piezo_frame(piezo_sub_df)
        
        if "e_ij_max" in predictor.suites:
            peij, ueij = predict_suite_with_uncertainty(predictor.suites["e_ij_max"], piezo_frame)
            pred_e_ij[piezo_indices] = peij
            unc_e_ij[piezo_indices] = ueij

    # 5. ASSEMBLE CANDIDATE DATAFRAME
    df_out_data = {
        "formula": formulas,
        "motif_space": [r["motif_space"] for r in candidate_rows],
        "anion": [r["anion"] for r in candidate_rows],
        "crystal_system_pred": symmetry_df["crystal_system_pred"],
        "point_group_pred": symmetry_df["point_group_pred"],
        "c_chem": [r["c_chem"] for r in candidate_rows],
        "c_piezo": c_piezo,
        "c_polar": c_polar,
        "predicted_eps_electronic_avg": pred_eps_electronic,
        "uncertainty_eps_electronic": unc_eps_electronic,
        "predicted_eps_ionic_avg": pred_eps_ionic,
        "uncertainty_eps_ionic": unc_eps_ionic,
        "predicted_eps_total_avg": pred_eps_total,
        "predicted_e_ij_max": pred_e_ij,
        "uncertainty_e_ij_max": unc_e_ij,
        "predicted_ferro_polarization_uC_cm2": pred_polarization,
        "uncertainty_polarization": unc_polarization,
        "predicted_ferro_polar_bandgap_eV": pred_bandgap,
        "uncertainty_bandgap": unc_bandgap,
    }
    
    # Add flat cation fractions for plotting
    for c in CATION_VALENCES:
        df_out_data[f"{c}_frac"] = [r[f"{c}_frac"] for r in candidate_rows]

    df_out = pd.DataFrame(df_out_data)

    # 6. COMPUTE MULTI-OBJECTIVE RANKING SCORES
    print("\nComputing multi-objective ranking scores...")
    
    # Scaled components
    tilde_e_ij = min_max_scale(df_out["predicted_e_ij_max"])
    tilde_eps_i = min_max_scale(df_out["predicted_eps_ionic_avg"])
    tilde_u_e = min_max_scale(df_out["uncertainty_e_ij_max"])

    tilde_p = min_max_scale(df_out["predicted_ferro_polarization_uC_cm2"])
    tilde_bg = min_max_scale(df_out["predicted_ferro_polar_bandgap_eV"])
    tilde_u_p = min_max_scale(df_out["uncertainty_polarization"])

    # Score calculation (equations 3 and 4)
    # 6a. Piezoelectric Score
    df_out["score_piezo"] = (
        args.alpha_e * tilde_e_ij +
        args.alpha_eps * tilde_eps_i +
        args.alpha_c_sym * df_out["c_piezo"] +
        args.alpha_c_chem * df_out["c_chem"] -
        args.alpha_u * tilde_u_e
    )
    # Set scores to 0 if failed the piezo gate
    df_out.loc[~piezo_gate_mask, "score_piezo"] = 0.0

    # 6b. Polar Score
    df_out["score_polar"] = (
        args.beta_p * tilde_p +
        args.beta_bg * tilde_bg +
        args.beta_c_sym * df_out["c_polar"] +
        args.beta_eps * tilde_eps_i +
        args.beta_c_chem * df_out["c_chem"] -
        args.beta_u * tilde_u_p
    )
    # Set scores to 0 if failed the polar gate
    df_out.loc[~polar_gate_mask, "score_polar"] = 0.0

    # 7. EXPORT DATA AND SHOW TOP CANDIDATES
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save all raw results
    all_path = out_dir / f"all_candidates_raw_dx{args.delta_x}.csv"
    df_out.to_csv(all_path, index=False)
    print(f"Saved raw screening results to: {all_path}")

    # Save active piezoelectric candidates
    piezo_df = df_out[piezo_gate_mask].sort_values(by="score_piezo", ascending=False).reset_index(drop=True)
    piezo_path = out_dir / f"piezoelectric_candidates_dx{args.delta_x}.csv"
    piezo_df.to_csv(piezo_path, index=False)
    print(f"Saved ranked piezoelectric candidates to: {piezo_path} (n={len(piezo_df)})")

    # Save active polar candidates
    polar_df = df_out[polar_gate_mask].sort_values(by="score_polar", ascending=False).reset_index(drop=True)
    polar_path = out_dir / f"polar_candidates_dx{args.delta_x}.csv"
    polar_df.to_csv(polar_path, index=False)
    print(f"Saved ranked polar candidates to: {polar_path} (n={len(polar_df)})")

    # PRINT TOP 10 RESULTS
    print("\n" + "="*80)
    print(" TOP 10 RANKED PIEZOELECTRIC CANDIDATES ".center(80, "#"))
    print("="*80)
    if not piezo_df.empty:
        compact_piezo = [
            "formula", "motif_space", "point_group_pred", "c_chem", "c_piezo",
            "predicted_eps_ionic_avg", "predicted_e_ij_max", "uncertainty_e_ij_max", "score_piezo"
        ]
        print(piezo_df[compact_piezo].head(10).round(4).to_string(index=False))
    else:
        print("No candidates satisfied the piezoelectric symmetry gate.")

    print("\n" + "="*80)
    print(" TOP 10 RANKED POLAR / FERROELECTRIC CANDIDATES ".center(80, "#"))
    print("="*80)
    if not polar_df.empty:
        compact_polar = [
            "formula", "motif_space", "point_group_pred", "c_chem", "c_polar",
            "predicted_eps_ionic_avg", "predicted_ferro_polarization_uC_cm2",
            "predicted_ferro_polar_bandgap_eV", "score_polar"
        ]
        print(polar_df[compact_polar].head(10).round(4).to_string(index=False))
    else:
        print("No candidates satisfied the polar symmetry gate.")
    print("="*80)


if __name__ == "__main__":
    main()
