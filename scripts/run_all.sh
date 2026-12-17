#!/usr/bin/env bash
# All runs of the paper, in order, with the replicate counts used. Run from the repository root after the
# CY-Bench feature table (scripts/00_build_cybench_season_features.py) and, for the farm-record cells,
# the cleaned farm records (scripts/00_clean_kaggle_data.py) exist.
# Every script appends per-replicate rows and skips replicates already saved, so an interrupted run resumes.
# Results go to outputs/. The full set takes many hours on a laptop.
set -e

# Table 1, Figure 2: five fold-level tests (2,700 replicates)
python scripts/01_sim_test_calibration.py K_null 400
for b in 0.01 0.02 0.03; do python scripts/01_sim_test_calibration.py K_power 250 $b; done
python scripts/01_sim_test_calibration.py C_null_r 250
python scripts/01_sim_test_calibration.py C_null_b 400
for b in 0.10 0.13 0.16; do python scripts/01_sim_test_calibration.py C_power_b 250 $b; done
python scripts/01_sim_test_calibration.py C_label 150

# Table 3: region-level paired test
python scripts/02_sim_region_test.py null 600
for b in 0.10 0.13; do python scripts/02_sim_region_test.py power 100 $b; done
python scripts/02_sim_region_test.py label 100
python scripts/02_sim_region_test.py hardnull 600 0.13
python scripts/02_sim_region_test.py spatial 150 0.13
# Hard null of increasing strength (Figure 4)
for b in 0.05 0.25; do python scripts/02_sim_region_test.py hardnull 300 $b; done
# Region-level test in the sensitivity settings (Table 3)
for v in reg100 reg1000 k10 wheat country; do
  VARIANT=$v python scripts/02_sim_region_test.py null 300
  VARIANT=$v python scripts/02_sim_region_test.py power 150 0.13
done
VARIANT=rf python scripts/02_sim_region_test.py null 200        # Random Forest is slow: fewer replicates
VARIANT=rf python scripts/02_sim_region_test.py power 100 0.13
python scripts/02_sim_region_test.py proxy 300                   # redundant-proxy null
# Table 5: number of regions and CV repeats; repeat-augmented test
VARIANT=reg2000 python scripts/02_sim_region_test.py null 300
for v in dense1000 dense2000 dense4000; do VARIANT=$v python scripts/02_sim_region_test.py null 300; done
VARIANT=dense2000 python scripts/02_sim_region_test.py power 150 0.13
VARIANT=k10r10 python scripts/02_sim_region_test.py null 300     # ten-fold CV repeated ten times
VARIANT=k10r10 python scripts/02_sim_region_test.py power 100 0.13
VARIANT=r10 python scripts/02_sim_region_test.py null 300        # five-fold CV repeated ten times
VARIANT=r10 python scripts/02_sim_region_test.py hardnull 150 0.13
VARIANT=r10 python scripts/02_sim_region_test.py power 100 0.13
VARIANT=dense4000r10 python scripts/02_sim_region_test.py null 100

# Table 2, Figure 3: sensitivity in six further settings
for v in reg100 reg1000 k10 rf wheat country; do
  python scripts/03_sim_calibration_sensitivity.py $v null 200
  python scripts/03_sim_calibration_sensitivity.py $v power 150
done
python scripts/03_sim_calibration_sensitivity.py country label 150
# Hard null and region-level effect at the baseline
python scripts/03_sim_calibration_sensitivity.py base hardnull 200
python scripts/03_sim_calibration_sensitivity.py base spatial 150

# Supplementary Tables S2-S3: size-adjusted power and variance check
python scripts/04_size_adjusted_power_and_variance.py

# Table 6: real-data example (two repeats; then ten repeats for the repeat-augmented test)
python scripts/05_real_example.py
python scripts/07_real_example_repeats.py

# Summary tables, Figures 1-4 and the graphical abstract
python scripts/06_summaries_and_figures.py
python scripts/08_graphical_abstract.py
