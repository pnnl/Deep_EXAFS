# DeepONet Training & Evaluation (`source/`)

This directory contains the DeepONet model definition, dataset splitting/evaluation helpers, and the main training/inference entrypoint.

## Files

- `DeepONet_kspace_GPU.py` — Main training, checkpointing, evaluation, and `.mat`/PDF export script.
- `deeponet_GPU.py` — `DataGenerator` (`torch.utils.data.Dataset`), `ModifiedDeepONet` (`flax.nnx.Module`), and `DeepONet` training/loss engine (`mse` and `fft_mse`).
- `plotting_eval.py` — Evaluation + PDF plotting (`evaluate_and_plot`) and train/test/inference split helpers (`train_test_element`, `train_test_single_element`, `train_val_test_element`).

## Running

From inside `source/` (or from the repo root as `python source/DeepONet_kspace_GPU.py`):

```bash
python DeepONet_kspace_GPU.py
```

Example with environment variables:

```bash
TRAIN_ON=XAFS TRAIN_ITER=kspace_Train_10_25 JAX_SEED=0 python DeepONet_kspace_GPU.py
```

## Environment Variables

All environment variables are optional and read by `DeepONet_kspace_GPU.py`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TRAIN_ON` | `'XAFS'` | Branch input type: `'XAFS'` (uses `Full_XAFS_interp_u` with train-only min-max scaling) or `'MUE'` (uses `Full_Xanes_u` shifted by `-1`). |
| `TRAIN_ITER` | `'kspace_Train_10_25'` | Selects `x_lim_max` (branch input length) and output subfolder name. For `TRAIN_ON=XAFS`: `kspace_Train_12` (`400`), `kspace_Train_10_25` (`338`), `kspace_Train_8_87` (`290`), `kspace_Train_7_25` (`234`), `kspace_Train_5_12` (`160`). For `TRAIN_ON=MUE`: `kspace_Train_550` (`400`), `kspace_Train_400` (`300`), `kspace_Train_300` (`233`), `kspace_Train_200` (`167`), `kspace_Train_100` (`100`). |
| `X_LIM_MIN` | `0` | Start index of the branch input slice `U_source[:, X_LIM_MIN:x_lim_max]`. |
| `INFER_ELE` | `'None'` | Element symbol (e.g. `'Mn'`, `'Zn'`, `'Cu'`) to hold out for inference, or `'None'` for a standard train/test split. |
| `NUM_ELE` | `'None'` | Integer count of `INFER_ELE` samples to keep in training for ablation (moves remaining `INFER_ELE` training samples to `Infer_range`), or `'None'` to hold out all `INFER_ELE` samples. |
| `NUM_ZN_IN_TRAIN` | `0` | If `> 0`, ignores the canonical 4-sample Zn test set (`['XAS_0337', 'XAS_0902', 'XAS_0904', 'XAS_0905']`) and randomly keeps that many Zn samples in training (moving the rest to test). |
| `TRAIN_ELE` | `'None'` | Element symbol (e.g. `'Fe'`, `'Zn'`) to train/test exclusively on that single element via `train_test_single_element()`, or `'None'` for multi-element training. |
| `OUTPUT_BASE` | `<repo_root>/outputs` | Base directory for run outputs. Override this on HPC clusters. |
| `INFERENCE_DIR` | `'inference_11'` | First subfolder under `OUTPUT_BASE`. |
| `NETWORK_SIZE` | `'network_sizes_0'` | Second subfolder under `OUTPUT_BASE / INFERENCE_DIR`. |
| `JAX_SEED` | `0` | Integer PRNG seed (`random.PRNGKey(JAX_SEED)`) and final subfolder name `run_key_<JAX_SEED>`. |
| `EPOCHS` | `150001` | Number of training iterations (`nIter`). |

## Hardcoded Script Settings

These settings are currently defined directly in `DeepONet_kspace_GPU.py` (not read from environment variables):

- `loss_t = 'fft_mse'` (`'fft_mse'` or `'mse'`)
- `patience_window = 50_001`
- `stop_early = False`
- `act = selu`
- `Nnetwork = 200` (width of the 5-layer branch and trunk MLPs)

## Outputs

Results are written to:

```text
<OUTPUT_BASE>/<INFERENCE_DIR>/<NETWORK_SIZE>/<TRAIN_ITER>/run_key_<JAX_SEED>/
├── input.txt                                  # X_lim_min and X_lim_max
├── chi_min_max.txt                            # Train-fit min/max (when TRAIN_ON=XAFS)
├── test_set.json                              # Saved test sample IDs
├── train_element_list.txt / test_element_list.txt / (infer_element_list.txt)
├── train_ranges.txt / test_ranges.txt / (infer_ranges.txt)
├── examples_xafs_unnormalized.png             # Preview plot of first 5 XAFS samples
├── checkpoint/best/ & checkpoint/last/        # Orbax checkpoints
├── DeepONet_kspace_EXAFS_training_log.mat     # Train/test loss arrays
├── <TRAIN_ITER>_DeepONet_kspace_EXAFS_Loss.pdf
├── last_<TRAIN_ITER>_test_kspace_predictions.pdf
├── best_<TRAIN_ITER>_test_kspace_predictions.pdf
├── (best_<TRAIN_ITER>_all_inference.pdf)
└── <TRAIN_ITER>_kspace_predictions.mat
```
