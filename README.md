# Cross-Dataset EEG Sleep Staging

Research code accompanying **Cross-Dataset EEG Sleep Staging Using Lightweight Residual Temporal Modeling and Source-Calibrated Partial Covariance Alignment**.

**Hafiz Muhammad Usman Amjad, Muhammad Irfan, Soomin Jeon (Corresponding Author)**

## Method

The framework combines a frozen CNN, gap-aware residual BiGRU and source-calibrated partial covariance alignment for offline five-class sleep staging. It processes six-channel EEG at 128 Hz in 30-second epochs and has 170,986 parameters. Target covariance estimation uses unlabeled recordings from other participants in the same cohort, excluding all recordings of the evaluated participant. Only raw inference is strictly zero-shot.

![Proposed framework](results/figures/main/proposed_architecture.png)

[Proposed architecture (PDF)](results/figures/main/proposed_architecture.pdf) · [Study methodology (PDF)](results/figures/main/study_methodology.pdf)

## Installation and quick verification

Python 3.10 is recommended. From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell.

For lightweight scientific tests, install NumPy and a platform-compatible PyTorch build. See the [PyTorch installation guide](https://pytorch.org/get-started/locally/) for CPU and accelerator options.

```bash
python -m pip install numpy==1.26.4 torch
python -B -m unittest discover -s tests -v
python scripts/verify_results.py
```

The 18 tests cover source integrity, workspace isolation, model dimensions, parameter counts, residual behavior and selected covariance transformation properties. They passed on the original Linux workstation with CUDA disabled. All 18 tests passed locally on Linux. GitHub Actions successfully verified the automated tests and publication checksums on Linux, Windows and macOS. The portable test environment is not a validated replacement for the original training environment.

## Original experimental environment

Ubuntu, Python 3.10.8, PyTorch 2.0.1+cu117 and CUDA 11.7; four RTX 2080 Ti GPUs were available for the historical experiments.

```bash
python -m pip install torch==2.0.1+cu117 --index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements-lock.txt
python scripts/01_environment.py
```

`requirements-lock.txt` preserves the historical package-version snapshot. A clean installation has not yet been verified. See [environment details](docs/ENVIRONMENT.md).

## Data and execution

See [Dataset Ethics and Privacy Audit](docs/DATASET_ETHICS.md) for dataset permissions, ethics approval, informed consent and privacy verification findings.

BOAS is the source dataset. The six external cohorts are ANPHY-Sleep, EESM17, EESM23, ISRUC-III, RichSleep and Surrey. Obtain datasets from their original providers under applicable access and usage terms. Raw EEG, participant-level predictions and model checkpoints are not included.

The following commands define the fresh BOAS workflow in the original GPU environment. They require dataset access, storage and substantial computation; end-to-end execution from a clean checkout remains unverified.

```bash
python -B scripts/01_environment.py --require-gpu
python -B -u scripts/02_preprocessing.py --download
python -B -u scripts/03_training.py --run --gpu 0 --models proposed
python -B -u scripts/04_evaluation.py --mode source --gpu 0
python -B scripts/05_results.py --mode source
```

Fresh runs use `runs/rebuild/`. The proposed-model workflow includes CNN, BiGRU, MLP and source alignment calibration. Historical external evaluation and supplementary analysis code is retained under `src/implementation/scripts/`. Some scripts require fixed historical artifacts and four GPUs; a complete independent external workflow is not yet available. Default saved-result modes and `--publication` require excluded historical evidence and cannot run from the release alone.

## Principal results

Strict-QC external population: six cohorts, 108 recordings, 101 cohort-specific participants and 110,060 epochs. Macro-F1 is participant-balanced within cohorts, equally weighted across cohorts and averaged over five seeds.

| Proposed model | Macro-F1 (%) |
|---|---:|
| Raw | 61.36 |
| Full alignment | 61.07 |
| Partial alignment | 64.10 |

### Benchmark comparison

All models evaluated under partial covariance alignment.

| Model | Parameters | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| **Proposed CNN–BiGRU** | **170,986** | 72.55 | **64.10** |
| Adapted DeepSleepNet | 22,182,661 | 72.93 | 63.52 |
| Adapted SleepDG | 3,428,869 | 69.03 | 59.66 |
| CNN | 87,909 | 70.51 | 59.56 |
| Adapted TinySleepNet | 1,493,509 | 68.12 | 58.12 |

These are exploratory external results, not evidence of statistically established superiority over the selected frozen DeepSleepNet benchmark. The internal BOAS test partition was accessed during preliminary development before final architectural screening; potential development-stage selection bias cannot be excluded.

The `results/` directory contains 32 CSV tables, 47 selected aggregate source-data CSVs and 12 PDF figures accompanying the manuscript. The checksum manifest verifies file integrity, not independent experimental reproduction. Participant-level prediction files and restricted participant-level artifacts are not included in this public release.

## Repository structure

| Directory | Contents |
|---|---|
| `configs/` | Experiment settings and artifact registries |
| `src/` | Research implementations and publication analysis |
| `scripts/` | Execution entry points and result verification |
| `tests/` | Scientific and integrity tests |
| `results/` | Selected manuscript artifacts |
| `docs/` | Technical documentation |
| `licenses/` | Upstream license texts |

## Licensing and citation

See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for adapted benchmark attribution and upstream licenses. Citation information is provided in [CITATION.cff](CITATION.cff). Original BOAS EEG software is released under the [Apache License 2.0](LICENSE). Third-party components retain their applicable upstream licenses. The software license does not extend to external datasets or restricted research artifacts.
