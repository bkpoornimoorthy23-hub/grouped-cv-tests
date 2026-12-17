# Calibrating model-comparison tests for grouped crop-yield data

Analysis code for the manuscript *"Random Folds Mislead and the Corrected t-Test Is Too Cautious: Calibrating Model-Comparison Tests for Grouped Crop-Yield Data"*.

The code measures how often five fold-level tests (paired t, Wilcoxon, sign, corrected resampled t and 5×2cv F) give false alarms and detect real gains when two models are compared under random, region-blocked and country-blocked cross-validation, and compares them with a region-level paired sign-flip test.

## Contents

| Script | Manuscript section |
|---|---|
| `scripts/00_clean_kaggle_data.py` | 3.1: cleaned simulated farm records (ungrouped reference data) |
| `scripts/00_build_cybench_season_features.py` | 3.1: season-level CY-Bench feature table (run once; needs the 6.2 GB Zenodo download) |
| `scripts/01_sim_test_calibration.py` | 3.4, 4.1–4.2: false alarms and power of the five fold-level tests (Table 1, Figure 2) |
| `scripts/02_sim_region_test.py` | 3.3, 3.5, 4.4–4.6: region-level paired tests compared with fold-level tests (Table 3); hard null of graded strength (Figure 4); redundant-proxy null (`proxy` cell); with `VARIANT=reg100`, `reg1000`, `k10`, `rf`, `wheat` or `country`, the same comparison in each sensitivity setting (Table 4; under country-blocked folds also a country-level sign-flip test); with `reg2000`, `dense1000`, `dense2000`, `dense4000`, `k10r10`, `r10` or `dense4000r10`, the number of regions and CV repeats, and the repeat-augmented test with ten repeats (Table 5) |
| `scripts/03_sim_calibration_sensitivity.py` | 3.5, 4.4: sensitivity with 100 or 1,000 regions, 10-fold CV, Random Forest, wheat and country-blocked folds, plus the hard null and the region-level effect (Table 2, Figure 3) |
| `scripts/04_size_adjusted_power_and_variance.py` | 3.2, 4.3: size-adjusted power, the variance check and the implied correlation of fold differences (Supplementary Tables S2–S3) |
| `scripts/05_real_example.py` | 3.6, 4.7: real-data example on CY-Bench maize, with the fold-level, region-level and country-level tests (Table 6) |
| `scripts/07_real_example_repeats.py` | 3.6, 4.7: real-data example with five-fold CV repeated ten times and the repeat-augmented test (Table 6, last column) |
| `scripts/06_summaries_and_figures.py` | Summary tables (Tables 1–5, Supplementary Tables S1 and S3–S6) and Figures 1–4, including `gsim_summary.csv` (region-test experiments by setting), `region_test_alpha.csv` (region-level and repeat-augmented tests at α = 0.05, 0.04, 0.03 and 0.025), `hardnull_gradient.csv` (false alarms and implied correlation by hard-null strength) and `gsim_variance.csv` (implied correlation with bootstrap intervals) |
| `scripts/08_graphical_abstract.py` | Graphical abstract |
| `scripts/run_all.sh` | All runs in order, with the replicate counts used |
| `scripts/config.py`, `scripts/figstyle.py` | Shared paths and figure style |

## Data (not redistributed here)

1. **CY-Bench:** Kallenberg et al. (2026), *Earth System Science Data* 18, 3997–4018, https://doi.org/10.5194/essd-18-3997-2026; data v1.10, https://doi.org/10.5281/zenodo.17279151 (EUPL-1.2). Unzip `cybench-data.zip` into `work/.cache/cybench/` and run `python scripts/00_build_cybench_season_features.py` once. It writes `work/.cache/cybench/cybench_season_features.csv`.
2. **Simulated farm records:** Abdul Malik (2026), *AI Powered Agriculture: The Future Crop Production*, Kaggle, https://doi.org/10.34740/KAGGLE/DSV/16752925 (CC BY-NC-SA 4.0). Save the download as `data/modern_agriculture_ai_crop_production_2020_2050.csv` and run `python scripts/00_clean_kaggle_data.py`. Needed only for the farm-record cells of script 01.

`DATA_DIR` and `WORK_DIR` override the `data/` and `work/` folders.

## Running

```bash
pip install -r requirements.txt
bash scripts/run_all.sh
```

Each simulation script appends one row per replicate to a CSV under `outputs/` and skips replicates already saved, so an interrupted run resumes. Script 06 writes the summary tables and figures to `outputs/summary/`.

All models are XGBoost with 100 trees, maximum depth 4 and learning rate 0.1 (Random Forest in one sensitivity setting). Seeds are derived deterministically from the setting and replicate (CRC32), so the scripts reproduce every reported number exactly.

Tested versions: Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, SciPy 1.18.1, statsmodels 0.15.0, pandas 3.0.5.

## Licence

Code: MIT (see `LICENSE`). Data remain under their own licences listed above.
