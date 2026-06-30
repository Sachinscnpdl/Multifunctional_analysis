# Formula-Only Training And Inference Scripts

This folder contains the reusable Python implementation for the formula-only
pipeline. The top-level entry points are:

- `training.py`: run the formula-screened training pipeline.
- `prediction.py`: load trained models and predict from formula-only inputs.
- `scripts/featurize.py`: shared formula featurization and formula-only feature
  screening used by both training and prediction.
- `scripts/training_plots.py`: publication-quality plots from saved training
  metrics and prediction artifacts.

The formula-only training path writes models to
`mp_output/ml_results_formula_only/models` by default. The prediction path
loads that same result directory unless `--results-dir` is supplied, and runs
the same stage order used by training:

1. Formula featurization with matminer plus formula/proxy descriptors.
2. Stage-I crystal-system, point-group, and functional-eligibility probabilities.
3. Dielectric regressions: electronic, preliminary total, ionic, total-direct.
4. Ferroelectric regressions: polarization and polar band gap.
5. Piezoelectric regression: `e_ij_max` using predicted symmetry, dielectric,
   and ferroelectric priors.

## Install

Use the same environment family as training. The joblib files require the
notebook custom class names plus external model libraries:

```bash
pip install -r scripts/requirements.txt
```

The saved sklearn objects were pickled from sklearn `1.8.0`; using another
version may work but can emit model-persistence warnings.

## Run

From the project root:

```bash
/home/sachin/anaconda3/envs/mlenv/bin/python training.py --base-dir ./mp_output
```

```bash
python prediction.py BaTiO3 AlN ZnO --output funcgpt_predictions.csv
```

Or from a CSV:

```bash
python prediction.py --input formulas.csv --formula-col formula --output funcgpt_predictions.csv
```

For strict, full-fidelity featurization:

```bash
python prediction.py BaTiO3 --strict-matminer
```

`--strict-matminer` makes inference fail if `pymatgen`/`matminer` are not
available. Without it, prediction still aligns every trained feature schema and lets
the fitted imputers fill unavailable descriptors with training medians. That mode
is useful for debugging, but publication-grade screening should use full
matminer featurization.

## Python API

```python
from scripts import FuncGPTPredictor

predictor = FuncGPTPredictor(results_dir="mp_output/ml_results_formula_only", strict_matminer=True)
df = predictor.predict(["BaTiO3", "AlN", "ZnO"])
print(df)
```

## Feature Selection Notes

`scripts/featurize.py` defines the shared formula-only screen. It removes
structure-derived or target-table-only columns such as `density`, `volume`,
`nsites`, `spacegroup_*`, `symmetry`, and `true_*` priors before model feature
selection. Formula-derived proxy descriptors remain under explicit names such as
`formula_volume_proxy_A3` and `formula_density_proxy_g_cm3`.

Each loaded model bundle carries its own `feature_cols` and fitted compressor.
At inference time, the package:

- regenerates formula descriptors;
- appends the predicted priors required by downstream models;
- aligns the dataframe to each model's exact training `feature_cols`;
- lets the fitted compressor select the same learned columns/indexes;
- checks estimator feature counts and pads/truncates only as a last-resort guard.

This keeps the selected-feature path model-specific instead of using one global
screening feature table for all regressions.
