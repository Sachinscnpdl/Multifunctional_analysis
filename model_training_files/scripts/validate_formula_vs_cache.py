"""Validate formula-only from-scratch featurization vs. cached features."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

from .pipeline import FuncGPTPredictor


def load_cached_features_for_formulas(csv_path: Path, formulas: list[str]) -> pd.DataFrame:
    formula_set = set(formulas)
    chunks = []
    # Read in chunks to avoid high memory pressure
    print(f"Reading {csv_path.name} in chunks to load cached features...")
    for chunk in pd.read_csv(csv_path, chunksize=20000):
        matched = chunk[chunk["formula"].astype(str).isin(formula_set)]
        if not matched.empty:
            chunks.append(matched)
    if not chunks:
        raise ValueError(f"No formulas matched in the cached features CSV: {csv_path}")
    df = pd.concat(chunks, ignore_index=True)
    df = df.drop_duplicates(subset=["formula"])
    # Reindex to match the exact order of input formulas
    df = df.set_index("formula").reindex(formulas).reset_index()
    return df


def predict_from_features(predictor: FuncGPTPredictor, base: pd.DataFrame) -> pd.DataFrame:
    # Bypasses build_formula_features and runs the downstream stages
    shared = predictor._predict_symmetry(base)
    shared = predictor._predict_dielectric(shared)
    shared = predictor._predict_ferroelectric(shared)
    shared = predictor._predict_piezoelectric(shared)
    return predictor._final_columns(shared)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("mp_output/ml_results_formula_only"))
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    results_dir = args.results_dir
    feature_dir = results_dir / "features"
    shared_csv = feature_dir / "shared_formula_features_best_of_both.csv"

    if not shared_csv.exists():
        print(f"Error: Cached feature file not found at {shared_csv}")
        print("Please run retraining to build features and models first.")
        sys.exit(1)

    print(f"Loading formula column from {shared_csv.name}...")
    formulas_df = pd.read_csv(shared_csv, usecols=["formula"])
    formulas_list = formulas_df["formula"].dropna().astype(str).unique().tolist()
    
    if len(formulas_list) < args.n:
        raise ValueError(f"Available formulas count ({len(formulas_list)}) is less than requested n={args.n}")

    # Randomly select n formulas
    rng = np.random.default_rng(args.seed)
    selected_formulas = rng.choice(formulas_list, size=args.n, replace=False).tolist()
    print(f"Selected {args.n} random formulas: {selected_formulas[:10]} ...")

    # Load predictor (strict_matminer=True to guarantee we get exact matminer results)
    predictor = FuncGPTPredictor(results_dir=results_dir, strict_matminer=True)

    # 1. From-scratch featurization & prediction
    print("\n--- Running From-Scratch Featurization and Prediction ---")
    scratch_preds = predictor.predict(selected_formulas)

    # 2. Prediction using cached features
    print("\n--- Running Prediction Using Cached Features ---")
    cached_base = load_cached_features_for_formulas(shared_csv, selected_formulas)
    # Ensure material_id and other columns match
    cached_base["material_id"] = [f"input_{i:05d}" for i in range(len(cached_base))]
    cached_base["Identifier"] = cached_base["material_id"]
    cached_base["Formula"] = cached_base["formula"]
    cached_base["formula_reduced"] = cached_base["formula"] # will be aligned/mapped anyway
    
    cached_preds = predict_from_features(predictor, cached_base)

    # 3. Compare results
    print("\n--- Comparing Scratch vs. Cached Predictions ---")
    
    # Check shape
    if scratch_preds.shape != cached_preds.shape:
        print(f"Shape mismatch: Scratch {scratch_preds.shape} vs. Cached {cached_preds.shape}")
        sys.exit(1)

    mismatches = 0
    tolerance = 1e-5
    
    comparison_results = []
    
    for col in scratch_preds.columns:
        if col in ["formula", "formula_reduced", "crystal_system_pred", "point_group_pred", "functional_cluster_pred_hybrid"]:
            # String comparison
            s_val = scratch_preds[col].astype(str)
            c_val = cached_preds[col].astype(str)
            match = (s_val == c_val).all()
            if not match:
                diff_indices = np.where(s_val != c_val)[0]
                print(f"Mismatch in string column '{col}' at indices {diff_indices}")
                mismatches += len(diff_indices)
            comparison_results.append({"column": col, "type": "string", "match": match, "max_diff": 0.0})
        else:
            # Numeric comparison
            s_val = pd.to_numeric(scratch_preds[col], errors="coerce").fillna(0.0).values
            c_val = pd.to_numeric(cached_preds[col], errors="coerce").fillna(0.0).values
            diff = np.abs(s_val - c_val)
            max_diff = np.max(diff)
            match = (diff <= tolerance).all()
            if not match:
                diff_indices = np.where(diff > tolerance)[0]
                print(f"Mismatch in numeric column '{col}' (max diff: {max_diff}) at indices {diff_indices}")
                mismatches += len(diff_indices)
            comparison_results.append({"column": col, "type": "numeric", "match": match, "max_diff": max_diff})

    comp_df = pd.DataFrame(comparison_results)
    print("\nAlignment Summary:")
    print(comp_df.to_string(index=False))

    if mismatches == 0:
        print("\nSUCCESS: All 50 predictions are perfectly aligned between scratch featurization and cached features!")
        sys.exit(0)
    else:
        print(f"\nFAILURE: Found {mismatches} mismatching values between scratch featurization and cached features.")
        sys.exit(1)


if __name__ == "__main__":
    main()
