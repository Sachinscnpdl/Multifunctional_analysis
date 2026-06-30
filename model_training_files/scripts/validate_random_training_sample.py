"""Validate FuncGPT predictions on a random sample from cached training tables."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .pipeline import FuncGPTPredictor


TARGET_MAP = {
    "eps_electronic_avg": "predicted_eps_electronic_avg",
    "eps_ionic_avg": "predicted_eps_ionic_avg",
    "eps_total_avg": "predicted_eps_total_avg",
    "e_ij_max": "predicted_e_ij_max",
}


def _median_by_formula(path: Path, columns: List[str], formula_col: str = "formula") -> pd.DataFrame:
    df = pd.read_csv(path, usecols=[formula_col] + columns)
    df = df.rename(columns={formula_col: "formula"})
    df["formula"] = df["formula"].astype(str)
    return df.groupby("formula", as_index=False).median(numeric_only=True)


def load_training_candidates(results_dir: Path) -> pd.DataFrame:
    feature_dir = results_dir / "features"
    shared = pd.read_csv(
        feature_dir / "shared_formula_features_best_of_both.csv",
        usecols=["material_id", "formula", "point_group", "crystal_system"],
    )
    shared["formula"] = shared["formula"].astype(str)
    shared = shared.dropna(subset=["formula"]).drop_duplicates("formula")

    dielectric = _median_by_formula(
        feature_dir / "dielectric_formula_features_best_of_both.csv",
        ["eps_electronic_avg", "eps_ionic_avg", "eps_total_avg"],
    )
    piezo = _median_by_formula(
        feature_dir / "piezoelectric_formula_features_best_of_both.csv",
        ["e_ij_max"],
    )
    out = shared.merge(dielectric, on="formula", how="left").merge(piezo, on="formula", how="left")
    out["available_regression_targets"] = out[list(TARGET_MAP)].notna().sum(axis=1)
    return out


def summarize(validation: pd.DataFrame) -> Dict[str, object]:
    summary: Dict[str, object] = {
        "n": int(len(validation)),
        "crystal_system_accuracy": float((validation["crystal_system"] == validation["crystal_system_pred"]).mean()),
        "point_group_accuracy": float((validation["point_group"] == validation["point_group_pred"]).mean()),
        "min_crystal_probability_sum": float(validation.filter(like="crystal_sys_prob_").sum(axis=1).min()),
        "max_crystal_probability_sum": float(validation.filter(like="crystal_sys_prob_").sum(axis=1).max()),
        "min_point_group_probability_sum": float(validation.filter(like="pg_prob_").sum(axis=1).min()),
        "max_point_group_probability_sum": float(validation.filter(like="pg_prob_").sum(axis=1).max()),
        "all_primary_predictions_finite": bool(
            np.isfinite(
                validation[
                    [
                        "crystal_system_confidence",
                        "point_group_confidence",
                        "predicted_eps_electronic_avg",
                        "predicted_eps_ionic_avg",
                        "predicted_eps_total_avg",
                        "predicted_ferro_polarization_uC_cm2",
                        "predicted_ferro_polar_bandgap_eV",
                        "predicted_e_ij_max",
                    ]
                ].to_numpy(dtype=float)
            ).all()
        ),
        "regression": {},
    }
    regression = {}
    for target, pred_col in TARGET_MAP.items():
        mask = validation[target].notna() & validation[pred_col].notna()
        if not mask.any():
            continue
        err = validation.loc[mask, pred_col].to_numpy(float) - validation.loc[mask, target].to_numpy(float)
        regression[target] = {
            "n": int(mask.sum()),
            "mae": float(np.mean(np.abs(err))),
            "median_abs_error": float(np.median(np.abs(err))),
            "bias": float(np.mean(err)),
            "true_median": float(validation.loc[mask, target].median()),
            "pred_median": float(validation.loc[mask, pred_col].median()),
        }
    summary["regression"] = regression
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("mp_output/ml_results"))
    parser.add_argument("--training-results-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("mp_output/ml_results/funcgpt_random20_validation.csv"))
    parser.add_argument("--summary", type=Path, default=Path("mp_output/ml_results/funcgpt_random20_validation_summary.json"))
    parser.add_argument("--allow-no-regression-targets", action="store_true")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    training_results_dir = args.training_results_dir or args.results_dir
    candidates = load_training_candidates(training_results_dir)
    pool = candidates if args.allow_no_regression_targets else candidates[candidates["available_regression_targets"] > 0]
    if len(pool) < args.n:
        raise ValueError(f"Only {len(pool)} candidate formulas are available for n={args.n}.")

    sample = pool.sample(args.n, random_state=args.seed).reset_index(drop=True)
    predictor = FuncGPTPredictor(results_dir=args.results_dir, strict_matminer=False)
    predictions = predictor.predict(sample["formula"].tolist()).reset_index(drop=True)
    validation = pd.concat([sample.add_prefix("true_"), predictions], axis=1)
    validation = validation.rename(
        columns={
            "true_formula": "formula",
            "true_point_group": "point_group",
            "true_crystal_system": "crystal_system",
            "true_eps_electronic_avg": "eps_electronic_avg",
            "true_eps_ionic_avg": "eps_ionic_avg",
            "true_eps_total_avg": "eps_total_avg",
            "true_e_ij_max": "e_ij_max",
        }
    )
    validation = validation.loc[:, ~validation.columns.duplicated()]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    validation.to_csv(args.output, index=False)
    summary = summarize(validation)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    compact_cols = [
        "formula",
        "crystal_system",
        "crystal_system_pred",
        "crystal_system_confidence",
        "point_group",
        "point_group_pred",
        "point_group_confidence",
        "eps_total_avg",
        "predicted_eps_total_avg",
        "e_ij_max",
        "predicted_e_ij_max",
    ]
    print(validation[compact_cols].round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))
    print(f"Wrote validation rows to {args.output}")
    print(f"Wrote summary to {args.summary}")


if __name__ == "__main__":
    main()
