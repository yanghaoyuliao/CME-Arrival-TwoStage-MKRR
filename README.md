# CME-Arrival-TwoStage-MKRR

Two-stage machine learning framework (**S1-Phys + S2-Arr**) for coronal mass ejection (CME) arrival-time prediction using physical parameters derived from multi-source solar imagery.

## Repository Contents

- `results/` — Processed out-of-fold (10-fold CV, `N = 298`) and chronological (2020–2024, `N = 67`) model predictions, summaries, and zero-leakage fold-audit outputs:
  - `summary.json`: Main S1-Phys + S2-Arr evaluation summary (`exp11_29`).
  - `chronological/predictions.csv`: Forward-in-time (2020–2024) test predictions.
  - `results_transfer/predictions.csv`: Cross-stage transfer/ablation predictions.
  - `s2_transformer/`: Second-stage self-attention baseline (`S2-TransGroup`, `S2-TransFrame`) 10-fold and chronological predictions and summaries.
  - `audit_folds/audit.json`: Fold-by-fold blind leakage verification.
- `tables_and_verification/` — Table generation and numerical verification scripts along with processed summary CSV/JSON files:
  - `generate_v2_tables.py`: Script generating Tables 1–4 from processed results.
  - `verify_figures.py`: Script verifying all reported metrics and paired bootstrap 95% intervals (`random.Random(394)`, 10,000 resamples).
  - `results_plot_data_oof298_v2.csv`, `results_summary_metrics_v2.json`, and `table1–4*.csv`.
- `src/` — Placeholder for the core model training and feature-extraction scripts (originally executed on the compute server).

## Public Data Sources

Raw solar imagery and catalog records are not redistributed due to archive size and are publicly available from their official providers:
- **Richardson–Cane Near-Earth ICME Catalog**: <https://doi.org/10.7910/DVN/C2MHTH>
- **CDAW SOHO/LASCO CME Catalog**: <https://cdaw.gsfc.nasa.gov/CME_list/>
- **SOHO/LASCO & SOHO/EIT / SDO/AIA Imagery**: NASA Solar Data Analysis Center (SDAC) / JSOC
- **NASA OMNI Hourly Solar Wind & Geomagnetic Data**: <https://omniweb.gsfc.nasa.gov/>
