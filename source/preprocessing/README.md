# Data Preprocessing Pipeline (`source/preprocessing/`)

These scripts convert raw `.d` XAS measurements and `file_inventory_anon.csv` into the model-ready `data/processed/DeepKAN_mat_file.mat` dataset. All paths resolve relative to the repository root.

## Files

1. `preprocess_measurements.py` (**Step 1**)
   - Reads `data/raw/file_inventory_anon.csv` and filters rows where `included == True`.
   - Loads each `.d` file from `data/raw/measurements/`, extracts `E0`, spline knots, and the `EV`/`K`/`XAFS` table (skipping spectra with max `K < 12`).
   - Writes `data/interim/combined_data_<version>.pkl` (default `version = 'v15'`).
   - Saves per-sample XAFS plots to `outputs/preprocessing/preprocess_measurements/`.

2. `combine_measurements.py` (**Step 2**)
   - Loads `data/interim/combined_data_<combined_data_version>.pkl` (default `'v15'`).
   - Matches each entry's `E0` against reference K-edges in `data/raw/edge.hld`, filters to `Mn`–`Zn` (`6539.0 <= closest_E0 <= 9660.7`) and `K <= 0.5` at `E0`, and re-indexes keys `0..N-1`.
   - Writes `data/interim/<processing_data>.pkl` (default `processing_data = 'processed_data_v13'`).
   - Saves diagnostic plots to `outputs/preprocessing/combine_measurements/`.

3. `prepare_TrainingData.py` (**Library module**)
   - Defines `DataProcessor`, which runs `shift_norm()`, `normalize_post_shift()`, `XAFS()`, and `data_summary()`.
   - Saves per-entry normalization/k-space diagnostic plots to `outputs/preprocessing/prepare_TrainingData/`.

4. `run_pipeline.py` (**Step 3**)
   - Imports `DataProcessor` from `prepare_TrainingData.py`.
   - Loads `data/interim/<data_to_matfile>.pkl` (default `data_to_matfile = 'processed_data_v13'`).
   - Writes `data/processed/DeepKAN_mat_file.mat` and verifies it by reloading with `scipy.io.loadmat(..., simplify_cells=True)`.
   - Saves summary plots to `outputs/preprocessing/run_pipeline/`.

## Running

From inside `source/preprocessing/` (or from the repo root as `python source/preprocessing/<script>.py`):

```bash
cd source/preprocessing
python preprocess_measurements.py
python combine_measurements.py
python run_pipeline.py
```

## Version Variables

No environment variables are used by preprocessing; version names are set directly near the top of each script:

- `preprocess_measurements.py`: `version = 'v15'`
- `combine_measurements.py`: `combined_data_version = 'v15'`, `processing_data = 'processed_data_v13'`
- `run_pipeline.py`: `data_to_matfile = 'processed_data_v13'`
