# Research Pipeline

The repository provides five sequential entry points for EEG
preprocessing, model training, evaluation and result generation.

## Quick Verification

Run from the repository root with Python 3.10 and the required
scientific dependencies installed.

```bash
python -B -m unittest discover -s tests -v
python scripts/verify_results.py
```

These commands verify selected scientific properties, source-code
integrity and publication artifact checksums without training.

## Source-Domain Workflow

The following commands require the original research environment,
dataset access and a compatible CUDA GPU.

```bash
python scripts/01_environment.py --require-gpu
python scripts/02_preprocessing.py --download
python scripts/03_training.py --run --gpu 0 --models proposed
python scripts/04_evaluation.py --mode source --gpu 0
python scripts/05_results.py --mode source
```

| Stage | Function |
|---|---|
| 01 | Environment verification |
| 02 | EEG preprocessing and participant-grouped partitioning |
| 03 | Model training and source alignment calibration |
| 04 | Source-domain evaluation |
| 05 | Statistical analysis and result generation |

Fresh runs are isolated under `runs/rebuild/`.
Use `--rebuild` instead of `--download` when the required raw
data are already available in the designated workspace.

## External Evaluation

Original external evaluation and statistical implementations are
provided under `src/implementation/scripts/`.

The evaluation protocol uses six external cohorts, five training
seeds and participant-excluded target covariance estimation.

Historical external scripts require additional local datasets,
checkpoints and experimental evidence.

## Publication Results

The `results/` directory provides selected aggregate tables,
figure source data and publication figures.

```bash
python scripts/verify_results.py
```

The historical publication-generation command is:

```bash
python scripts/05_results.py --publication
```

This command requires the original experimental evidence, which
is not included in the review repository.

## Reproducibility Scope

- Automated tests and publication integrity verification are supported
  independently of raw EEG access.
- Full experimental reproduction requires additional research artifacts.
- Raw EEG and participant-level predictions are not distributed.
- Independent raw-to-publication execution remains unverified.

See [Environment](ENVIRONMENT.md) and
[Scientific Findings](SCIENTIFIC_FINDINGS.md) for further details.
