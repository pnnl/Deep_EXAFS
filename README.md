# Deep_EXAFS

This repository contains code and data to train a deep operator network for the prediction of EXAFS spectra of biological samples. The accompanying publication is [arXiv:2612.05008](https://doi.org/10.48550/arXiv.2612.05008).

## CONTENTS

All scripts resolve paths relative to the repository root (`Deep_EXAFS/`).

```text
Deep_EXAFS/
├── README.md
├── requirements.txt                           # Python packages
├── LICENSE
├── source/
│   ├── README.md                              # training/eval guide & full env-var reference
│   ├── DeepONet_kspace_GPU.py                 # main training/inference script (run this)
│   ├── plotting_eval.py                       # plotting + train/test split helpers
│   ├── deeponet_GPU.py                        # DeepONet model + DataGenerator
│   └── preprocessing/
│       ├── README.md                          # 3-step preprocessing pipeline guide
│       ├── preprocess_measurements.py         # Step 1: read file_inventory_anon.csv + .d files -> combined pickle
│       ├── combine_measurements.py            # Step 2: match E0 via edge.hld & filter -> processed pickle
│       ├── prepare_TrainingData.py            # DataProcessor class
│       └── run_pipeline.py                    # Step 3: processed pickle -> DeepKAN_mat_file.mat
└── data/
    ├── raw/
    │   ├── measurements/                      # raw/deglitched .d spectra
    │   ├── file_inventory_anon.csv            # inventory of .d files + 'included' flag
    │   └── edge.hld                           # reference element E0 edges
    ├── interim/                               # intermediate .pkl files created during preprocessing
    └── processed/
        └── DeepKAN_mat_file.mat               # model-ready training dataset
```

## ENVIRONMENT SETUP

Python 3.11  (developed/tested on 3.11.5, macOS arm64)

Create a virtual environment and install the pinned packages below. These are
the exact versions this code was developed and tested with:

```bash
python3.11 -m venv jax_env
source jax_env/bin/activate            # (Windows: jax_env\Scripts\activate)
python -m pip install -r requirements.txt
```

> [!NOTE]
> torch is only used for its DataLoader (torch.utils.data); a CPU-only build is sufficient.

## RUNNING

### 1. Data Preprocessing (optional — `data/processed/DeepKAN_mat_file.mat` is already included)

See [source/preprocessing/README.md](source/preprocessing/README.md) for details on each step and its outputs.

```bash
cd source/preprocessing
python preprocess_measurements.py
python combine_measurements.py
python run_pipeline.py
```

### 2. Model Training & Evaluation

From inside `source/` (or from the repo root as `python source/DeepONet_kspace_GPU.py`):

```bash
cd source
python DeepONet_kspace_GPU.py
```

By default, outputs (checkpoints, PDFs, and prediction `.mat` files) are written to:
`outputs/<INFERENCE_DIR>/<NETWORK_SIZE>/<TRAIN_ITER>/run_key_<JAX_SEED>/`

Behaviour is controlled by optional environment variables (such as `TRAIN_ON`, `TRAIN_ITER`, `JAX_SEED`, `INFER_ELE`, and `OUTPUT_BASE`). See [source/README.md](source/README.md) for the full list of all 11 environment variables, their defaults, and hardcoded settings.

### Example

```bash
TRAIN_ON=XAFS TRAIN_ITER=kspace_Train_10_25 JAX_SEED=0 python DeepONet_kspace_GPU.py
```

## CITATION

### Paper

```bibtex
@misc{haney2026operator,
  title         = {Operator Learning Method for Predicting Extended X-Ray Absorption Fine Structure from Truncated X-Ray Absorption Spectra},
  author        = {Haney, Vicky G. and Ohmer, Christopher and Miralles, Giselle and Tetef, Samantha and Kas, Joshua and Sarangi, Ritimukta and Howard, Amanda A. and Everling, Kate and Strube, Jan and Stinis, Panos},
  year          = {2026},
  eprint        = {2612.05008},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  doi           = {10.48550/arXiv.2612.05008},
  url           = {https://arxiv.org/abs/2612.05008}
}
```

### Software

```bibtex
@software{haney2026software,
  author  = {Haney, Vicky G. and Miralles, Giselle and Howard, Amanda A. and Everling, Kate and Strube, Jan},
  title   = {Deep_EXAFS},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/pnnl/Deep_EXAFS},
  doi     = {10.5281/zenodo.25434951}
}
```
