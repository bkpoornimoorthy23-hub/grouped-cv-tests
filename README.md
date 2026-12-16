# Calibrating model-comparison tests for grouped crop-yield data

Analysis code for the manuscript *"Random Folds Mislead and the Corrected t-Test Is Too Cautious: Calibrating Model-Comparison Tests for Grouped Crop-Yield Data"*.

The code measures how often five fold-level tests (paired t, Wilcoxon, sign, corrected resampled t and 5×2cv F) give false alarms and detect real gains when two models are compared under random, region-blocked and country-blocked cross-validation, and compares them with a region-level paired sign-flip test.

## Contents

| Script | Manuscript section |
|---|---|
| `scripts/00_clean_kaggle_data.py` | 3.1: cleaned simulated farm records (ungrouped reference data) |
| `scripts/00_build_cybench_season_features.py` | 3.1: season-level CY-Bench feature table (run once; needs the 6.2 GB Zenodo download) |
| `scripts/01_sim_test_calibration.py` | 3.4, 4.1–4.2: false alarms and power of the five fold-level tests (Table 1, Figure 2) |
| `scripts/02_sim_region_test.py` | 3.3, 4.5: region-level paired tests compared with fold-level tests (Table 3) |
| `scripts/03_sim_calibration_sensitivity.py` | 3.5, 4.4: sensitivity with 100 or 1,000 regions, 10-fold CV, Random Forest, wheat and country-blocked folds (Table 2, Figure 3) |
| `scripts/04_size_adjusted_power_and_variance.py` | 3.5, 4.3: size-adjusted power and the variance check (Supplementary Tables S2–S3) |
| `scripts/05_real_example.py` | 3.6, 4.6: real-data example on CY-Bench maize (Table 4) |
| `scripts/06_summaries_and_figures.py` | Summary tables (Tables 1–3, Supplementary Tables S1 and S4) and Figures 1–3 |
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

All models are XGBoost with 100 trees, maximum depth 4 and learning rate 0.1 (Random Forest in one sensitivity setting). Seeds are derived deterministically from the setting and replicate (CRC32). The replicates reported in Tables 1 and 3 were seeded with Python's per-process randomised string hash, so rerunning scripts 01 and 02 gives statistically equivalent but not identical numbers; scripts 03–05 reproduce the reported numbers.

Tested versions: Python 3.13, scikit-learn 1.9.1, XGBoost 3.4.1, SciPy 1.18.1, statsmodels 0.15.0, pandas 3.0.5.

## Licence

Code: MIT (see `LICENSE`). Data remain under their own licences listed above.
