"""Helper script to generate Stage-1 Crystal System and Point Group confusion matrices.

Loads trained classifiers, runs prediction on the deterministic test split,
and outputs the counts/normalized confusion matrix CSV files to metrics directory.
Optimized to load only the required features for test set formulas in chunks.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.append(str(Path(__file__).resolve().parent.parent))

try:
    from scripts.training_formula_screened import (
        group_split_indices,
        normalize_rows,
        apply_topk_crystal_system_mask,
        reduced_formula_safe
    )
    from scripts.constants import FUNCTIONAL_CLUSTER_MAP
except Exception as e:
    print(f"Import Error: {e}")
    traceback.print_exc()
    sys.exit(1)


def aggregate_formula_level_labels_only(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["formula_reduced"] = work["formula"].map(reduced_formula_safe)
    first_cols = ["formula"]
    first = work.groupby("formula_reduced", sort=False)[first_cols].first().reset_index()
    pgl = work.groupby("formula_reduced", sort=False)["point_group"].agg(lambda x: sorted(set(map(str, x)))).reset_index(name="point_group_list")
    csl = work.groupby("formula_reduced", sort=False)["crystal_system"].agg(lambda x: sorted(set(map(str, x)))).reset_index(name="crystal_system_list")
    pgp = work.groupby("formula_reduced", sort=False)["point_group"].agg(lambda x: x.mode().iloc[0]).reset_index(name="point_group_primary")
    csp = work.groupby("formula_reduced", sort=False)["crystal_system"].agg(lambda x: x.mode().iloc[0]).reset_index(name="crystal_system_primary")
    clp = work.groupby("formula_reduced", sort=False)["functional_cluster"].agg(lambda x: x.mode().iloc[0]).reset_index(name="functional_cluster_primary")
    return first.merge(pgl, on="formula_reduced").merge(csl, on="formula_reduced").merge(pgp, on="formula_reduced").merge(csp, on="formula_reduced").merge(clp, on="formula_reduced")


def main():
    try:
        base_dir = Path("mp_output")
        results_dir = base_dir / "ml_results_formula_only"
        metrics_dir = results_dir / "metrics"
        models_dir = results_dir / "models"
        
        bundle_path = models_dir / "stage1_symmetry_classifier.joblib"
        if not bundle_path.exists():
            print(f"Error: stage1 bundle not found at {bundle_path}")
            sys.exit(1)
            
        print(f"Loading stage 1 symmetry classifier from {bundle_path}...")
        bundle = joblib.load(bundle_path)
        
        # Extract bundle elements
        cs_model = bundle["cs_model"]
        cs_pre = bundle["cs_preprocessor"]
        pg_model = bundle["pg_model"]
        pg_pre = bundle["pg_preprocessor"]
        
        cs_classes = bundle["cs_classes"]
        pg_classes = bundle["pg_classes"]
        feat_cols = bundle["feature_cols"]
        
        cs_to_i = {c: i for i, c in enumerate(cs_classes)}
        pg_to_i = {c: i for i, c in enumerate(pg_classes)}
        
        # Load point group database
        csv_path = base_dir / "mp_alloys_point_groups.csv"
        print(f"Loading point group database from {csv_path}...")
        df = pd.read_csv(csv_path)
        
        df["functional_cluster"] = df["point_group"].map(FUNCTIONAL_CLUSTER_MAP)
        
        # Group unique formulas based on labels ONLY first to do split
        print("Aggregating labels to formula level for split...")
        grouped_labels = aggregate_formula_level_labels_only(df)
        print(f"Grouped labels shape: {grouped_labels.shape}")
        
        # Split (reproducible seed=42)
        ypg_primary = np.array([pg_to_i[p] for p in grouped_labels["point_group_primary"].astype(str)])
        ycs_primary = np.array([cs_to_i[c] for c in grouped_labels["crystal_system_primary"].astype(str)])
        
        print("Splitting dataset...")
        tv, te = group_split_indices(grouped_labels, ypg_primary, "formula_reduced", test_size=0.15, seed=42, stratify=ypg_primary)
        print(f"Test split size: {len(te)}")
        
        # Get list of test formulas
        test_formulas = grouped_labels.iloc[te]["formula"].tolist()
        test_formulas_set = set(test_formulas)
        
        # Load shared features to merge with df - load ONLY the required columns and ONLY for test formulas!
        features_csv = results_dir / "features" / "shared_formula_features_best_of_both.csv"
        print(f"Loading only required columns and filtering for test formulas from {features_csv}...")
        
        # Get column headers first
        headers = pd.read_csv(features_csv, nrows=0).columns.tolist()
        use_cols = ["formula"] + [c for c in feat_cols if c in headers]
        
        chunks = []
        for chunk in pd.read_csv(features_csv, usecols=use_cols, chunksize=20000):
            filtered = chunk[chunk["formula"].isin(test_formulas_set)]
            chunks.append(filtered)
        features_df = pd.concat(chunks, ignore_index=True)
        print(f"Features loaded successfully. Shape: {features_df.shape}")
        
        # Align features with test labels (keep formula order of test set)
        test_labels_df = grouped_labels.iloc[te].copy()
        test_data_df = test_labels_df.merge(features_df, on="formula")
        print(f"Merged test data shape: {test_data_df.shape}")
        
        # Extract features and targets
        Xte = test_data_df[feat_cols]
        ycs_true = np.array([cs_to_i[c] for c in test_data_df["crystal_system_primary"].astype(str)])
        ypg_true = np.array([pg_to_i[p] for p in test_data_df["point_group_primary"].astype(str)])
        
        # 1. Predict CS probabilities for test set
        print("Predicting Crystal System classes...")
        Xte_cs_mc = cs_pre.transform(Xte)
        cs_prob_te = normalize_rows(cs_model.predict_proba(Xte_cs_mc))
        
        # 2. Prepare Point Group features with cs priors
        print("Predicting Point Group classes...")
        Xte_pg = Xte.copy()
        for j, cs in enumerate(cs_classes):
            Xte_pg[f"cs_prior_{cs}"] = cs_prob_te[:, j]
            
        Xte_pg_mc = pg_pre.transform(Xte_pg)
        pg_prob_te = normalize_rows(pg_model.predict_proba(Xte_pg_mc))
        
        # Apply hierarchy mask
        pg_prob_te = apply_topk_crystal_system_mask(pg_prob_te, cs_prob_te, pg_classes, cs_classes, top_k=2)
        
        # Argmax predictions
        cs_pred = cs_prob_te.argmax(axis=1)
        pg_pred = pg_prob_te.argmax(axis=1)
        
        # Calculate confusion matrices
        print("Generating confusion matrix CSVs...")
        cm_cs_norm = confusion_matrix(ycs_true, cs_pred, normalize="true")
        cm_pg_count = confusion_matrix(ypg_true, pg_pred)
        cm_pg_norm = confusion_matrix(ypg_true, pg_pred, normalize="true")
        
        # Save them
        pd.DataFrame(cm_cs_norm, index=cs_classes, columns=cs_classes).to_csv(
            metrics_dir / "stage1_crystal_system_confusion_matrix_normalized.csv"
        )
        pd.DataFrame(cm_pg_count, index=pg_classes, columns=pg_classes).to_csv(
            metrics_dir / "stage1_point_group_confusion_matrix_counts.csv"
        )
        pd.DataFrame(cm_pg_norm, index=pg_classes, columns=pg_classes).to_csv(
            metrics_dir / "stage1_point_group_confusion_matrix_normalized.csv"
        )
        
        print(f"CS primary test accuracy: {np.mean(cs_pred == ycs_true):.4f}")
        print(f"PG primary test accuracy: {np.mean(pg_pred == ypg_true):.4f}")
        print("Confusion matrices written successfully.")
    except Exception as ex:
        print(f"Execution Error: {ex}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
