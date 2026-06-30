# Five-target influence analysis

Output directory: `mp_output/ml_results_formula_only/metrics`

## Target coverage and distribution

| target              |    n |    median |      q90 |       q95 |       q99 |        max |   n_iqr_outliers |   n_extreme_outliers |
|:--------------------|-----:|----------:|---------:|----------:|----------:|-----------:|-----------------:|---------------------:|
| eps_electronic_avg  | 7332 |  4.25558  | 10.7503  |  18.0668  |  45.0167  |  46857.9   |              643 |                  388 |
| eps_ionic_avg       | 7332 |  6.4678   | 23.0127  |  38.721   | 132.129   | 126567     |              759 |                  453 |
| e_ij_max            | 3322 |  0.394053 |  1.78756 |   3.09937 |   8.94363 |    119.036 |              286 |                  163 |
| polarization_uC_cm2 |  386 | 22.7      | 98.45    | 124.375   | 143.435   |    202.5   |                7 |                    0 |
| polar_bandgap_eV    |  517 |  2.5      |  4.9     |   5.4     |   6.368   |      7.5   |                4 |                    0 |

## Strongest target-pair correlations

| target_a            | target_b            |    n |    pearson |   spearman |
|:--------------------|:--------------------|-----:|-----------:|-----------:|
| eps_electronic_avg  | polar_bandgap_eV    |  321 | -0.721155  | -0.784715  |
| eps_ionic_avg       | e_ij_max            | 2817 |  0.496769  |  0.50763   |
| eps_electronic_avg  | eps_ionic_avg       | 6391 |  0.192006  |  0.3301    |
| e_ij_max            | polarization_uC_cm2 |  249 |  0.359614  |  0.316509  |
| eps_ionic_avg       | polar_bandgap_eV    |  321 | -0.126889  | -0.152708  |
| polarization_uC_cm2 | polar_bandgap_eV    |  386 |  0.129566  |  0.141285  |
| eps_electronic_avg  | e_ij_max            | 2817 |  0.0696178 |  0.13501   |
| eps_ionic_avg       | polarization_uC_cm2 |  250 | -0.0282064 | -0.125481  |
| eps_electronic_avg  | polarization_uC_cm2 |  250 |  0.0729961 |  0.0942543 |
| e_ij_max            | polar_bandgap_eV    |  319 | -0.113438  | -0.0738135 |

## Output files

- `target_distribution_summary.csv`
- `feature_influence_<target>.csv`
- `*_selected_top_features.csv`
- `high_value_element_enrichment.csv`
- `high_value_chemical_family_enrichment.csv`
- `high_value_symmetry_enrichment.csv`
- `eij_max_top_outliers.csv`
- `target_influence_analysis_summary.json`
- `five_target_driver_analysis_summary.json`
