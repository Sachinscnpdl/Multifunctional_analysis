"""Command-line formula-only prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

try:
    from .pipeline import FuncGPTDependencyError, FuncGPTPredictor
except ImportError:  # Allows: python scripts/predict.py ...
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.pipeline import FuncGPTDependencyError, FuncGPTPredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formulas", nargs="*", help="Formula strings, e.g. BaTiO3 AlN K0.5Na0.5NbO3")
    parser.add_argument("--input", type=Path, help="Optional CSV file containing formulas.")
    parser.add_argument("--formula-col", default="formula", help="Formula column name when --input is used.")
    parser.add_argument("--output", type=Path, default=Path("funcgpt_predictions.csv"), help="Output CSV path.")
    parser.add_argument("--results-dir", type=Path, default=Path("mp_output/ml_results_formula_only"), help="Directory containing trained models and metrics.")
    parser.add_argument("--cache-features", type=Path, help="Optional path to write generated formula features.")
    parser.add_argument("--strict-matminer", action="store_true", help="Fail if pymatgen/matminer full featurization is unavailable.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    formulas = list(args.formulas)
    if args.input:
        data = pd.read_csv(args.input)
        if args.formula_col not in data.columns:
            raise KeyError(f"Input CSV is missing formula column '{args.formula_col}'.")
        formulas.extend(data[args.formula_col].dropna().astype(str).tolist())
    if not formulas:
        raise SystemExit("Provide formulas as arguments or use --input with --formula-col.")

    try:
        predictor = FuncGPTPredictor(results_dir=args.results_dir, strict_matminer=args.strict_matminer)
        pred = predictor.predict(formulas, cache_features=args.cache_features)
    except FuncGPTDependencyError as exc:
        raise SystemExit(str(exc)) from exc

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(args.output, index=False)
    print(f"Wrote {len(pred)} predictions to {args.output}")


if __name__ == "__main__":
    main()
