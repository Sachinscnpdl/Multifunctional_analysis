# Multifunctional Screening from Alloy and Tensor Models

This folder contains the training files, result-analysis tables, and plotted
figures for a formula-only multifunctional-screening workflow.

The workflow extends the alloy search space from AlloyManufacturingNet [P-I] by
recasting refractory and transition-metal cation pools as charge-balanced oxide
and nitride chemistries. It then applies crystallographic functional rules from
PiezoTensorNet [P-II] to screen for dielectric, piezoelectric, and
ferroelectric-compatible responses.

This is a transfer of the cation search space, not a claim that the metallic
alloys and their oxide or nitride analogues are the same materials.

## Method Summary

- Screening space: about 23,000 oxide and nitride formulas from Zr-Hf-Nb,
  V-Nb-Ta-Ti, and Al-Nb-Ti-V-Zr cation pools.
- Symmetry filter: dielectric response is generally allowed; piezoelectricity
  requires a non-centrosymmetric point group other than 432; polar response
  requires one of the ten polar point groups.
- Model targets: maximum piezoelectric stress response `e_ij_max`, dielectric
  properties, polarization, and polar band gap.
- Main trend: Nb-Ti-Zr and Nb-Ta-Ti oxides emerge as leading co-functional
  candidates within the formula-only predicted domain.

These outputs are screened candidates and validation targets, not confirmed
material discoveries. Phase stability, structure, and measured properties still
require structure prediction, DFT verification, and synthesis.

## Key Figures

**Chemical-family enrichment across functional targets**

![Chemical-family enrichment across functional targets](plotted_graphs_figures/chemistry_visuals/fig02_flower_petal_conditional_gradient.png)

**Integrated multifunctional candidate map**

![Integrated functionality polygon](plotted_graphs_figures/functional_screening_figures/integrated_functionality_polygon.png)

**Polar-property screening landscape**

![Polar property constellation](plotted_graphs_figures/functional_screening_figures/polar_property_constellation.png)

**Piezoelectric-property screening landscape**

![Piezo property landscape](plotted_graphs_figures/functional_screening_figures/piezo_property_landscape.png)

## Folder Layout

- `model_training_files/` - training, prediction, feature-engineering, plotting,
  candidate-screening code, notebooks, and raw CSV inputs.
- `result_analysis_files/` - metrics, prediction tables, feature-relation
  summaries, chemistry-driver tables, and screening CSVs.
- `plotted_graphs_figures/` - training plots, presentation figures,
  target-relation figures, chemistry visuals, screening figures, and
  `poster/poster.pdf`.
- `MODEL_ARTIFACTS_NOT_INCLUDED.md` - notes on large model binaries and cached
  feature matrices that were not copied for normal GitHub upload.

## Poster

The poster summary is available at:

```text
plotted_graphs_figures/poster/poster.pdf
```

## Reproduce

```bash
cd model_training_files
pip install -r scripts/requirements.txt
python training.py --base-dir ./mp_output
```

To regenerate presentation figures after training:

```bash
python -m scripts.training_plots --results-dir mp_output/ml_results_formula_only
```
