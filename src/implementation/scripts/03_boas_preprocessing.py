#!/usr/bin/env python3
"""BOAS EEG reproducible source-data pipeline (standalone, no custom src imports).


    python scripts/03_boas_preprocessing.py prepare --mode build
    python scripts/03_boas_preprocessing.py prepare --mode verify
    
"""
from __future__ import annotations
import argparse
from fractions import Fraction
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
import numpy as np
import pandas as pd

DATASET = 'on005555'
VERSION = 'v1.0.0'
BASE_URL = f'https://data.nemar.org/{DATASET}/{VERSION}/'
TIMEOUT = 120
MAX_RETRIES = 5
CHUNK = 4 * 1024 * 1024
SEED = 42
EXPECTED_PIDS = {'train': 70, 'validation': 15, 'test': 15}
EXPECTED_RECORDINGS = {'train': 92, 'validation': 19, 'test': 17}
EXPECTED_EPOCHS = {'train': 85527, 'validation': 17187, 'test': 17045}
REQUIRED = ('participant_id', 'pid')
CANONICAL_COLUMNS = ('participant_id', 'pid', 'split')
CHANNELS = ('PSG_F3', 'PSG_F4', 'PSG_C3', 'PSG_C4', 'PSG_O1', 'PSG_O2')
SFREQ, EPOCH_SAMPLES = 128, 3840


def project_root() -> Path:
    here = Path(__file__).resolve().parent
    if here.name.lower() == 'scripts':
        return here.parent
    return here


def request(url: str, headers: dict[str, str] | None = None):
    h = {"User-Agent": "BOAS-EEG-reproducibility/1.0", "Accept": "*/*"}
    h.update(headers or {})
    return urlopen(Request(url, headers=h), timeout=TIMEOUT)

def fetch_manifest() -> list[dict]:
    url = BASE_URL + "manifest.json"
    for attempt in range(MAX_RETRIES):
        try:
            with request(url) as r:
                result = json.load(r)
            if isinstance(result, list) and all(isinstance(i, dict) for i in result):
                return result
            raise ValueError(f"Unrecognized manifest structure from {url}")
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(f"Could not read BOAS manifest: {url}: {exc}") from exc
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")

def relative_path(entry: dict) -> str:
    """Prefer a BIDS path; otherwise extract it from the published stable URL."""
    raw = entry.get("path") or entry.get("relative_path") or entry.get("filename")
    if not isinstance(raw, str) or not raw.strip():
        raw = entry.get("url") or entry.get("bytes_url")
        if not isinstance(raw, str):
            raise ValueError(f"Manifest entry missing path and URL: {entry!r}")
        uri = unquote(urlsplit(raw).path)
        prefix = f"/{DATASET}/{VERSION}/"
        if prefix not in uri:
            raise ValueError(f"Unexpected manifest URL: {raw}")
        raw = uri.split(prefix, 1)[1]
    path = raw.replace("\\", "/").lstrip("/")
    if not path or any(x in ("", ".", "..") for x in path.split("/")):
        raise ValueError(f"Unsafe manifest path: {path!r}")
    return path

def eligible(rel: str) -> bool:
    """Keep all relevant metadata and original PSG signals, not headband signals."""
    lower = rel.lower()
    if lower.endswith((".edf", ".bdf", ".set", ".fif", ".vhdr", ".eeg", ".vmrk")):
        return lower.endswith("_acq-psg_eeg.edf")
    if lower.startswith(("derivatives/", "stimuli/", ".git/")):
        return False
    return lower.endswith((".tsv", ".json", ".md", ".txt", ".bidsignore", ".cff", ".jsonld"))

def expected_bytes(entry: dict) -> int | None:
    for key in ("size", "bytes", "size_bytes", "content_length"):
        value = entry.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None

def expected_sha(entry: dict) -> str | None:
    for key in ("sha256", "sha256sum", "checksum_sha256"):
        value = entry.get(key)
        if isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value.strip()):
            return value.lower().strip()
    checksum = entry.get("checksum")
    if isinstance(checksum, dict):
        v = checksum.get("sha256")
        if isinstance(v, str) and re.fullmatch(r"[a-fA-F0-9]{64}", v):
            return v.lower()
    return None

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as inp:
        for piece in iter(lambda: inp.read(CHUNK), b""):
            digest.update(piece)
    return digest.hexdigest()

def verified(path: Path, size: int | None, digest: str | None) -> bool:
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    if digest is not None and sha256_file(path) != digest:
        return False
    return True

def download_one(url: str, target: Path, size: int | None, digest: str | None) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if verified(target, size, digest):
        return "SKIP"
    if target.exists():
        target.unlink()  # corrupt or inconsistent final file; preserve .part independently
    part = target.with_name(target.name + ".part")
    for attempt in range(1, MAX_RETRIES + 1):
        offset = part.stat().st_size if part.exists() else 0
        if size is not None and offset > size:
            part.unlink()
            offset = 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with request(url, headers) as response:
                status = response.status
                if offset and status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise OSError(f"Unexpected Content-Range: {content_range}")
                    mode = "ab"
                elif offset and status == 200:
                    # Server does not support Range for this file: restart safely.
                    mode = "wb"
                else:
                    mode = "wb" if not offset else "ab"
                with part.open(mode) as out:
                    shutil.copyfileobj(response, out, length=CHUNK)
            actual = part.stat().st_size
            if size is not None and actual != size:
                raise OSError(f"Size mismatch: expected {size:,}; got {actual:,}")
            if digest is not None and sha256_file(part) != digest:
                part.unlink(missing_ok=True)
                raise OSError("SHA-256 mismatch; partial download discarded")
            os.replace(part, target)
            return "DOWNLOADED"
        except (HTTPError, URLError, OSError, TimeoutError) as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"Download failed after {MAX_RETRIES} attempts: {url} ({exc})") from exc
            print(f"    retry {attempt}/{MAX_RETRIES}: {exc}", flush=True)
            time.sleep(min(2 ** attempt, 20))
    raise AssertionError("unreachable")

def read_participants(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", dtype=str)
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"participants.tsv missing columns: {sorted(missing)}")
    if df[list(REQUIRED)].isna().any().any():
        raise ValueError("participants.tsv contains null participant_id or pid values")
    for key in REQUIRED:
        df[key] = df[key].str.strip()
        if df[key].eq("").any():
            raise ValueError(f"participants.tsv contains empty {key}")
    if df["participant_id"].duplicated().any():
        duplicates = df.loc[df["participant_id"].duplicated(), "participant_id"].tolist()
        raise ValueError(f"Duplicate participant_id values: {duplicates[:10]}")
    return df

def make_split(df: pd.DataFrame) -> pd.DataFrame:
    """Exact original partitioning rule; preserve participants.tsv row order."""
    pids = df["pid"].drop_duplicates().to_numpy().copy()
    np.random.default_rng(SEED).shuffle(pids)
    n_train = round(len(pids) * 0.70)
    n_val = round(len(pids) * 0.15)
    train = set(pids[:n_train])
    validation = set(pids[n_train : n_train + n_val])
    mapping = {pid: "train" for pid in train}
    mapping.update({pid: "validation" for pid in validation})
    split = df.loc[:, list(REQUIRED)].copy()
    split["split"] = split["pid"].map(mapping).fillna("test")
    return split.loc[:, list(CANONICAL_COLUMNS)]

def validate_counts(split: pd.DataFrame) -> tuple[dict[str, int], dict[str, int]]:
    # Validate *people* are disjoint; multiple recording folders for one PID
    # must always stay within the same partition.
    overlap = split.groupby("pid", sort=False)["split"].nunique()
    if (overlap != 1).any():
        raise ValueError("One or more PIDs appear in different partitions")

    pids = {
        name: int(split.loc[split["split"].eq(name), "pid"].nunique())
        for name in EXPECTED_PIDS
    }
    recordings = {
        name: int(split["split"].eq(name).sum())
        for name in EXPECTED_RECORDINGS
    }
    if pids != EXPECTED_PIDS or recordings != EXPECTED_RECORDINGS:
        raise ValueError(
            "The local BOAS files do not match the paper's canonical 100-PID/128-recording "
            "analysis subset. Stop rather than silently changing the split. "
            f"PIDs: {pids}; recordings: {recordings}."
        )
    return pids, recordings

def recording_manifest(boas_root: Path, split: pd.DataFrame) -> pd.DataFrame:
    """Require both raw EDF and events TSV; store relative, portable paths."""
    rows = []
    missing = []
    for rec in split.itertuples(index=False):
        eeg_dir = Path(rec.participant_id) / "eeg"
        stem = f"{rec.participant_id}_task-Sleep_acq-psg"
        edf_rel = eeg_dir / f"{stem}_eeg.edf"
        events_rel = eeg_dir / f"{stem}_events.tsv"
        if not (boas_root / edf_rel).is_file():
            missing.append(str(edf_rel))
        if not (boas_root / events_rel).is_file():
            missing.append(str(events_rel))
        rows.append({
            "participant_id": rec.participant_id,
            "pid": rec.pid,
            "split": rec.split,
            "edf_relpath": edf_rel.as_posix(),
            "events_relpath": events_rel.as_posix(),
        })
    if missing:
        samples = "\n".join(f" - {path}" for path in missing[:12])
        raise FileNotFoundError(
            f"Missing {len(missing)} expected BOAS EDF/events files under {boas_root}:\n"
            f"{samples}\nCheck --boas-root points to the extracted BIDS folder."
        )
    return pd.DataFrame(rows)

def check_existing_split(path: Path, new_split: pd.DataFrame) -> str:
    """Never overwrite an established partition with a different assignment."""
    if not path.exists():
        return "new"
    existing = pd.read_csv(path, dtype=str)
    missing = set(CANONICAL_COLUMNS) - set(existing.columns)
    if missing:
        raise ValueError(f"Existing split lacks required columns: {sorted(missing)}")
    for col in CANONICAL_COLUMNS:
        existing[col] = existing[col].str.strip()
    if existing.duplicated(["participant_id"]).any():
        raise ValueError("Existing split has duplicate participant IDs")
    a = existing.loc[:, list(CANONICAL_COLUMNS)].sort_values("participant_id").reset_index(drop=True)
    b = new_split.sort_values("participant_id").reset_index(drop=True)
    if not a.equals(b):
        raise ValueError(
            f"Existing split differs from the historical seed-{SEED} split: {path}. "
            "Do not overwrite it. Investigate participants.tsv ordering or project provenance."
        )
    return "validated-existing"

def preprocess(edf_file: Path, events_file: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Original notebook cell-2 preprocessing, without its download/train code."""
    import mne
    from scipy.signal import butter, sosfiltfilt, resample_poly

    raw = mne.io.read_raw_edf(str(edf_file), preload=True, verbose="ERROR")
    try:
        lookup = {name.upper(): name for name in raw.ch_names}
        missing = [name for name in CHANNELS if name.upper() not in lookup]
        if missing:
            raise ValueError(f"Missing BOAS channels: {missing}")
        names = [lookup[name.upper()] for name in CHANNELS]
        raw.pick(names)
        raw.reorder_channels(names)
        # MNE's EDF get_data() uses SI volts for EEG; notebook converted to uV.
        data = raw.get_data() * 1e6
        input_sfreq = float(raw.info["sfreq"])
    finally:
        raw.close()

    high_cut = min(45.0, input_sfreq * 0.45)
    if high_cut <= 0.5:
        raise ValueError(f"Sampling frequency too low: {input_sfreq}")
    filt = butter(4, [0.5, high_cut], btype="bandpass", fs=input_sfreq, output="sos")
    data = sosfiltfilt(filt, data, axis=1)
    if input_sfreq != SFREQ:
        ratio = Fraction(SFREQ / input_sfreq).limit_denominator(1000)
        data = resample_poly(data, ratio.numerator, ratio.denominator, axis=1)

    events = pd.read_csv(events_file, sep="\t")
    for name in ("stage_hum", "onset"):
        if name not in events.columns:
            raise ValueError(f"{events_file} missing '{name}' column")
    labels = pd.to_numeric(events["stage_hum"], errors="coerce").to_numpy()
    onsets = pd.to_numeric(events["onset"], errors="coerce").to_numpy()

    xx, yy, ii = [], [], []
    for i, (onset, label) in enumerate(zip(onsets, labels)):
        if not np.isfinite(onset) or not np.isfinite(label):
            continue
        stage = int(label)  # follows the original notebook
        if stage not in range(5):
            continue
        start = int(round(onset * SFREQ))
        stop = start + EPOCH_SAMPLES
        if start < 0 or stop > data.shape[1]:
            continue
        epoch = data[:, start:stop].astype(np.float32)
        if epoch.shape != (6, EPOCH_SAMPLES) or not np.isfinite(epoch).all():
            continue
        mean = epoch.mean(axis=1, keepdims=True)
        std = epoch.std(axis=1, keepdims=True)
        epoch = (epoch - mean) / np.maximum(std, 1e-6)
        xx.append(epoch)
        yy.append(stage)
        ii.append(i)

    if not xx:
        raise ValueError(f"No eligible 30-s stages in {events_file}")
    return np.stack(xx).astype(np.float32), np.asarray(yy, dtype=np.int64), np.asarray(ii, dtype=np.int32)

def save_new_npz(path: Path, x: np.ndarray, y: np.ndarray, indices: np.ndarray):
    """Never overwrite a checkpointed preprocessing artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Existing NPZ cannot be replaced: {path}")
    fd, name = tempfile.mkstemp(prefix=".boas-", suffix=".npz", dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        np.savez_compressed(tmp, X=x, y=y, original_indices=indices)
        if path.exists():
            raise FileExistsError(f"Existing NPZ cannot be replaced: {path}")
        tmp.rename(path)
    finally:
        tmp.unlink(missing_ok=True)


def download_boas(root: Path) -> None:
    destination = root / 'data' / 'raw' / 'BOAS'
    destination.mkdir(parents=True, exist_ok=True)
    print(f'BOAS {VERSION} -> {destination}', flush=True)
    manifest = fetch_manifest()
    # Save published manifest as source provenance.
    manifest_path = destination / f'_nemar_manifest_{VERSION}.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    selected = sorted(((relative_path(e), e) for e in manifest if eligible(relative_path(e))),
                      key=lambda pair: (pair[0].lower().endswith('.edf'), pair[0]))
    if not any(path.lower().endswith('_acq-psg_eeg.edf') for path, _ in selected):
        raise RuntimeError('No original PSG EDF in manifest. Check dataset version and file naming.')
    failures = []
    for i, (rel, item) in enumerate(selected, 1):
        url = item.get('url') or item.get('bytes_url') or BASE_URL + rel
        try:
            result = download_one(url, destination / rel, expected_bytes(item), expected_sha(item))
            print(f'[{i}/{len(selected)}] {result}: {rel}', flush=True)
        except Exception as exc:
            failures.append((rel, str(exc)))
            print(f'[{i}/{len(selected)}] FAILED: {rel}: {exc}', file=sys.stderr, flush=True)
    if failures:
        report = root / 'outputs' / 'data_audit' / 'download_failures.json'
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(failures, indent=2), encoding='utf8')
        raise RuntimeError(f'{len(failures)} download failures; rerun download to retry. See {report}')
    if not (destination / 'participants.tsv').is_file():
        raise FileNotFoundError(f'Expected participants.tsv not downloaded under {destination}')
    print(f'Download complete: {len(selected)} selected files. Ready for prepare.', flush=True)


def validate_npz(path: Path) -> tuple[int, list[int]]:
    with np.load(path, allow_pickle=False) as data:
        missing = {'X', 'y', 'original_indices'} - set(data.files)
        if missing:
            raise ValueError(f'{path.name} missing arrays: {sorted(missing)}')
        x, y, idx = data['X'], data['y'], data['original_indices']
    if x.ndim != 3 or x.shape[1:] != (len(CHANNELS), EPOCH_SAMPLES):
        raise ValueError(f'Incorrect EEG shape: {x.shape}')
    if x.dtype != np.float32:
        raise ValueError(f'X must be float32, got {x.dtype}')
    if y.ndim != 1 or idx.ndim != 1 or len(y) != len(x) or len(idx) != len(x):
        raise ValueError('EEG, labels, and original epoch indices must align')
    if not np.isfinite(x).all():
        raise ValueError('EEG contains non-finite values')
    if not np.isin(y, np.arange(5)).all():
        raise ValueError('Stage labels must be encoded as integers 0..4')
    if np.any(np.diff(idx.astype(np.int64)) <= 0):
        raise ValueError('Original event indices must be strictly increasing')
    if len(x) and np.max(np.abs(x[:3].mean(axis=-1))) > 0.1:
        raise ValueError('Epoch normalization failed centering sanity check')
    return len(y), np.bincount(y.astype(np.int64), minlength=5).tolist()


def prepare_boas(root: Path, mode: str, allow_count_mismatch: bool = False) -> None:
    source = root / 'data' / 'raw' / 'BOAS'
    participants_file = source / 'participants.tsv'
    if not participants_file.is_file():
        raise FileNotFoundError(f'Missing {participants_file}; finish the download first')
    people = read_participants(participants_file)
    split = make_split(people)
    n_pid = {name: int(split.loc[split.split == name, 'pid'].nunique()) for name in EXPECTED_PIDS}
    n_rec = {name: int((split.split == name).sum()) for name in EXPECTED_RECORDINGS}
    if n_pid != EXPECTED_PIDS or n_rec != EXPECTED_RECORDINGS:
        # This is a research integrity condition; do not proceed on a mismatching subset.
        report = root / 'outputs' / 'data_audit' / 'boas_population_mismatch.json'
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({'observed_pids': n_pid, 'observed_recordings': n_rec,
                                      'historical_pids': EXPECTED_PIDS,
                                      'historical_recordings': EXPECTED_RECORDINGS,
                                      'participants_sha256': sha256_file(participants_file)}, indent=2), encoding='utf8')
        raise ValueError('Downloaded BOAS does not match historical 100-PID/128-recording analysis population. '
                         f'Observed {n_pid} PIDs and {n_rec} recordings. '
                         f'Inspect {report}; do NOT silently resplit the dataset.')
    manifest = recording_manifest(source, split)
    out = root / 'outputs' / 'data_audit'
    out.mkdir(parents=True, exist_ok=True)
    split_path = root / 'data' / 'splits' / 'subject_split_pid_grouped.csv'
    split_path.parent.mkdir(parents=True, exist_ok=True)
    state = check_existing_split(split_path, split)
    if state == 'new':
        split.to_csv(split_path, index=False)
    manifest.to_csv(out / 'boas_recording_manifest.csv', index=False)
    (out / 'boas_dataset_audit.json').write_text(json.dumps({
        'source': f'{DATASET}/{VERSION}', 'split_seed': SEED,
        'method': 'unique pid in participants.tsv row order, default_rng(42).shuffle',
        'unique_pids': int(split.pid.nunique()), 'recordings': len(split),
        'pid_counts': n_pid, 'recording_counts': n_rec,
        'participants_tsv_sha256': sha256_file(participants_file),
        'split_sha256': sha256_file(split_path), 'split_state': state,
    }, indent=2), encoding='utf8')

    cache = root / 'data' / 'processed' / 'boas_epochs'
    cache.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(EXPECTED_EPOCHS, 0)
    audits, failures = [], []
    for i, rec in enumerate(manifest.itertuples(index=False), 1):
        path = cache / f'{rec.participant_id}.npz'
        try:
            if not path.exists():
                if mode == 'verify':
                    raise FileNotFoundError(f'No cache at {path}; run prepare --mode build')
                print(f'[{i}/{len(manifest)}] Preprocessing {rec.participant_id}', flush=True)
                x, y, idx = preprocess(source / rec.edf_relpath, source / rec.events_relpath)
                save_new_npz(path, x, y, idx)
                del x, y, idx
            n, hist = validate_npz(path)
            counts[rec.split] += n
            audits.append({'participant_id': rec.participant_id, 'pid': rec.pid,
                           'split': rec.split, 'valid_epochs': n,
                           'wake': hist[0], 'N1': hist[1], 'N2': hist[2],
                           'N3': hist[3], 'REM': hist[4],
                           'npz_relpath': path.relative_to(root).as_posix()})
            print(f'[{i}/{len(manifest)}] OK {rec.participant_id}: {n} epochs', flush=True)
        except Exception as exc:
            failures.append({'participant_id': rec.participant_id, 'split': rec.split,
                             'error': str(exc)})
            print(f'[{i}/{len(manifest)}] FAILED {rec.participant_id}: {exc}', flush=True)
    pd.DataFrame(audits).to_csv(out / 'boas_preprocessing_manifest.csv', index=False)
    pd.DataFrame(failures, columns=['participant_id', 'split', 'error']).to_csv(
        out / 'boas_preprocessing_failures.csv', index=False)
    report = {'mode': mode, 'recordings_ok': len(audits), 'recordings_failed': len(failures),
              'epoch_counts': counts, 'historical_epoch_counts': EXPECTED_EPOCHS,
              'matches_historical_epochs': counts == EXPECTED_EPOCHS,
              'cache_overwritten': False, 'test_used_for_model_selection': False}
    (out / 'boas_preprocessing_audit.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print('Preparation summary:', json.dumps(report, indent=2), flush=True)
    if failures or (counts != EXPECTED_EPOCHS and not allow_count_mismatch):
        raise RuntimeError('Preparation did not match historical BOAS values. '
                           'Inspect outputs/data_audit/boas_preprocessing_failures.csv and audit JSON.')
    print('Preparation passed.')


def status(root: Path) -> None:
    raw = root / 'data' / 'raw' / 'BOAS'
    cache = root / 'data' / 'processed' / 'boas_epochs'
    split = root / 'data' / 'splits' / 'subject_split_pid_grouped.csv'
    print(json.dumps({'project_root': str(root), 'participants_tsv_found': (raw / 'participants.tsv').exists(),
                      'raw_psg_edfs': len(list(raw.rglob('*_acq-psg_eeg.edf'))),
                      'processed_recordings': len(list(cache.glob('*.npz'))) if cache.exists() else 0,
                      'pid_split_exists': split.is_file(),
                      'cnn_training_available': False,
                      'cnn_training_reason': 'Original src.boas_public.models.SupervisedEEGCNN was not provided.'},
                     indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['download', 'prepare', 'status'])
    ap.add_argument('--mode', choices=['build', 'verify'], default='build',
                    help='prepare: build missing epochs or verify already-prepared epochs')
    ap.add_argument('--project-root', type=Path, default=None)
    args = ap.parse_args()
    root = (args.project_root or project_root()).resolve()
    if args.command == 'download':
        download_boas(root)
    elif args.command == 'prepare':
        prepare_boas(root, args.mode)
    else:
        status(root)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted: rerun the same command to resume.', file=sys.stderr)
        raise SystemExit(130)
