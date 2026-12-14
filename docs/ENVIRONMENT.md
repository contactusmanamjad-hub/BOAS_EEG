# Experimental environment

Original hardware and software:

- Ubuntu Linux; Python 3.10.8.
- Four NVIDIA GeForce RTX 2080 Ti GPUs, 11,264 MiB per GPU.
- NVIDIA driver 515.105.01; CUDA 11.7 reported by NVIDIA-SMI.
- PyTorch 2.0.1+cu117; NumPy 1.26.4; pandas 2.3.3; SciPy 1.15.3; scikit-learn 1.7.2; MNE 1.12.1; h5py 3.15.1; Matplotlib 3.10.9; openpyxl 3.1.5.

`requirements-lock.txt` records the exact package versions captured before refactoring. The current environment was compared against that capture and checked with `pip check` before these documents were written. The lock is a package-version snapshot, not a hash-locked distribution archive. A fresh installation is not yet verified.

## Upstream repositories

| Repository | URL | Commit |
|---|---|---|
| DeepSleepNet | https://github.com/akaraspt/deepsleepnet | eb72f9b27af54e6caa1f1bd89a285c58ebfe7779 |
| TinySleepNet | https://github.com/akaraspt/tinysleepnet | 70f45cff92ac0bf0a718e522bc27cca2c63ceff7 |
| SleepDG | https://github.com/wjq-learning/SleepDG | 01d209d4fda874933a277a88bccdca6e3835e884 |

The upstream working trees were clean at E16.3. Original scripts and experiment artifacts retain their historical identities.
