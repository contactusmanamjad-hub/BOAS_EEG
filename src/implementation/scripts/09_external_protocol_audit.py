#!/usr/bin/env python3
"""BOAS EEG Paper 2, Step 09: candidate manifest builder and protocol audit.

Candidate building pairs locally available signals with annotations using
dataset-specific paths. It does not certify channel references, stage mappings,
or annotation timing; Step 10 verifies signal headers and keeps results
provisional. The audit mode reviews already-preprocessed evidence and is
read-only: it does not re-download, extract, rewrite NPZ, fit CORAL, or open
model checkpoints.

Paper 2 external scope (EESM19 EXCLUDED):
    EESM17, Surrey, EESM23, ISRUC_III, ANPHY, RichSleep

Paper 1 core protocol retained: 6 channels F3/F4/C3/C4/O1/O2, 30 seconds,
128 Hz, 0.5--45 Hz filter, per-channel/epoch normalization, matched raw /
diagonal / full LOSO-CORAL evaluations with BOAS-validation source covariance.

Usage (Windows PowerShell, from D:\\BOAS_EEG):
    python scripts\\09_external_protocol_audit.py --preflight
    python scripts\\09_external_protocol_audit.py --build-candidates
    python scripts\\09_external_protocol_audit.py --audit

Candidate builder output:
    outputs/external_validation/unified_eligibility/preprocessing_candidates.csv
    outputs/external_validation/unified_eligibility/candidate_manifest_summary.json

Audit outputs:
    outputs/second_paper/external_protocol_audit/recording_audit.csv
    outputs/second_paper/external_protocol_audit/dataset_audit.csv
    outputs/second_paper/external_protocol_audit/protocol_audit.json
    outputs/second_paper/external_protocol_audit/action_items.txt

The script uses only standard library + NumPy. It reads NPZ metadata *without*
decompressing EEG X arrays, and uses existing Step 10/11/12 source/QC reports.
Its findings are NOT a substitute for independently verifying original montage,
reference transforms, stage codebook, scoring clock and signal QC against sources.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np

DATASETS = ("EESM17", "Surrey", "EESM23", "ISRUC_III", "ANPHY", "RichSleep")
TARGET_CHANNELS = ("F3", "F4", "C3", "C4", "O1", "O2")
SURREY_EXPECTED = ("A2", "A1", "A2", "A1", "A2", "A1")
EESM23_EXPECTED_SCORING_ORIGIN = "BIDS_RECORDING_START"

# These are diagnostic counts from the prior full-dataset, *provisional* run.
# They are NOT minimum sample-size targets; exclusions are legitimate if justified.
PREVIOUS_PROVISIONAL = {
    "EESM17": (9, 9), "Surrey": (19, 19), "EESM23": (18, 10),
    "ISRUC_III": (10, 10), "ANPHY": (29, 29), "RichSleep": (24, 24),
}

SCIENTIFIC_BLOCKERS = {
    "EESM17": [
        "Source-verify Cz-to-mastoid reconstruction; selecting F3-Cz is NOT equivalent to F3-A2",
        "Verify numeric scorer codebook and absolute annotation-to-EEG clock",
    ],
    "Surrey": [
        "Confirm true cross-mastoid derivations F3/C3/O1-A2 and F4/C4/O2-A1",
        "Verify numeric stage codes, clock alignment and 19/20 participant coverage",
    ],
    "EESM23": [
        "Use same-session canonical BIDS PSG and BIDS scores; do not match sourcedata and BIDS IDs numerically",
        "BIDS scoring onset is recording-relative: apply ZERO onset shift; record 2 source/quality exclusions",
        "Audit sub-010/ses-002 1.6-second end overrun and fallback reference cases",
    ],
    "ISRUC_III": [
        "Confirm all recordings are subgroup III with source-verified mastoid referencing",
        "Verify 30-second expert-score grid and reference pairing",
    ],
    "ANPHY": [
        "Reconstruct/verify TP9/TP10 mastoid-equivalent derivations; channel-name selection alone is insufficient",
        "Resolve MAT artndxn mask channel/row offsets before artifact exclusion; exclude unverified L/N-A labels",
        "Review EPCTL08 1-based annotation indexing and actual signal-to-score clock",
    ],
    "RichSleep": [
        "SOURCE-VERIFY the numeric 0..4 stage map; current mapping is an assumption",
        "Verify XLSX label start offset against each EDF; do not assume t=0 without evidence",
        "Review xn001 separate W/N1/N2/N3/R encoding, archive TXT sidecars, and trailing blanks",
    ],
}

RECORDING_FIELDS = (
    "dataset", "subject", "recording", "npz", "npz_bytes", "npz_epochs",
    "qc_report_epochs", "qc_status", "channel_names", "channel_reference_assessment",
    "onset_shift_sec", "scoring_time_origin", "bids_identity_method", "source_recording",
    "annotation", "stage_labels_valid", "annotation_onset_grid", "status", "issues",
)
DATASET_FIELDS = (
    "dataset", "source_available", "qc_npz", "distinct_subjects", "qc_epochs",
    "prior_provisional_npz", "prior_provisional_subjects", "recording_hard_errors",
    "recording_reference_flags", "recording_source_flags", "scientific_status", "open_protocol_items",
)
CANDIDATE_FIELDS = (
    "dataset", "subject", "recording", "annotation", "status",
    "six_positions_detected", "issues", "source_archive", "channel_source",
)


def root_default() -> Path:
    here = Path(__file__).resolve().parent
    return here.parent if here.name.lower() == "scripts" else here


def csv_rows(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def safe_json(p: Path):
    if not p.is_file():
        return None
    with p.open("r", encoding="utf-8-sig") as fp:
        return json.load(fp)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fp:
        for block in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_write(path: Path, rows: list[dict], names: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normpath(path: str) -> str:
    return str(path or "").strip().replace("\\", "/").casefold()


def normsubject(subject: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(subject).casefold())


def maybe_scalar(z, key: str, default=""):
    if key not in z.files:
        return default
    v = np.asarray(z[key])
    if v.size != 1:
        raise ValueError(f"{key} is not scalar: {v.shape}")
    return v.item()


def npy_array_header(zf: zipfile.ZipFile, name: str):
    """Inspect X.npy shape/dtype without allocating/decompressing full EEG X."""
    with zf.open(name + ".npy", "r") as stream:
        major, minor = np.lib.format.read_magic(stream)
        if major == 1:
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif major == 2:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        elif major == 3:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY format: {major}.{minor}")
    return tuple(shape), dtype, fortran


def pos(name: str) -> str:
    value = re.sub(r"(?i)^EEG\s*[-_]?\s*", "", str(name).strip())
    for ch in TARGET_CHANNELS:
        if re.match(r"(?i)^" + ch + r"(?=$|[\s._:-])", value):
            return ch
    return ""


def reference(name: str, ch: str):
    """Read explicit A1/A2/M1/M2 reference suffix; None means unproven."""
    value = re.sub(r"(?i)^EEG\s*[-_]?\s*", "", str(name).strip())
    m = re.fullmatch(r"(?i)" + ch + r"\s*[-:_]\s*([AM][12])", value)
    return m.group(1).upper().replace("M", "A") if m else None


def assess_reference(ds: str, names: list[str]) -> tuple[str, str]:
    if len(names) != 6 or tuple(pos(x) for x in names) != TARGET_CHANNELS:
        return "ERROR", "Six EEG positions/order mismatch"
    refs = [reference(name, ch) for ch, name in zip(TARGET_CHANNELS, names)]
    if ds == "Surrey":
        if tuple(refs) == SURREY_EXPECTED:
            return "SOURCE_CHECK", "Cross-mastoid naming matches; underlying EDF/source still requires confirmation"
        return "REVIEW", "Surrey chosen channels do not explicitly show expected cross-mastoid derivations"
    if ds == "EESM17":
        if any("CZ" in name.upper() for name in names):
            return "REVIEW", "Cz-referenced channel retained; manuscript reconstructs mastoid derivations"
        return "SOURCE_CHECK", "Reconstruction not proven by names; verify native channels and A1/A2"
    if ds == "ANPHY":
        return "REVIEW", "TP9/TP10 subtraction not established by saved selected-channel names"
    if ds == "EESM23" and any(r is None for r in refs):
        return "REVIEW", "One or more EESM23 selected channels lack explicit mastoid-reference suffix"
    if ds == "ISRUC_III" and any(r is None for r in refs):
        return "REVIEW", "ISRUC reference cannot be confirmed from saved names"
    return "SOURCE_CHECK", "Native acquisition reference must be verified against source sidecars/header"


def audit_npz(path: Path, ds: str, q: dict, pr: dict, run_meta: bool) -> dict:
    out = dict(dataset=ds, subject=q.get("subject", "") or pr.get("subject", ""),
               recording=pr.get("recording", q.get("recording", "")), npz=str(path),
               npz_bytes=path.stat().st_size if path.is_file() else 0,
               npz_epochs="", qc_report_epochs=q.get("epochs", ""),
               qc_status=q.get("status", ""), channel_names=q.get("channels", ""),
               channel_reference_assessment="", onset_shift_sec=q.get("applied_shift_sec", ""),
               scoring_time_origin="", bids_identity_method="", source_recording="",
               annotation="", stage_labels_valid="NOT_CHECKED", annotation_onset_grid="NOT_CHECKED",
               status="", issues="")
    hard, review = [], []
    if not path.is_file():
        hard.append("EXPECTED_NPZ_MISSING")
    if q.get("status") != "QC_PASS_PROVISIONAL":
        hard.append("TECHNICAL_QC_NOT_PASS")
    if not pr:
        review.append("STEP10_PROVENANCE_REPORT_NOT_MATCHED")
    if path.is_file() and run_meta:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                shape, dtype, fortran = npy_array_header(zf, "X")
                if len(shape) != 3 or tuple(shape[1:]) != (6, 3840):
                    hard.append(f"BAD_X_SHAPE:{shape}")
                if dtype.kind != "f" or fortran:
                    hard.append(f"BAD_X_FORMAT:{dtype},fortran={fortran}")
            with np.load(path, allow_pickle=False) as z:
                if "dataset" in z.files and str(maybe_scalar(z, "dataset")) != ds:
                    hard.append("DATASET_ID_MISMATCH")
                n = shape[0] if shape else 0
                out["npz_epochs"] = n
                if str(q.get("epochs", "")).strip().isdigit() and n != int(q["epochs"]):
                    hard.append("QC_AND_NPZ_EPOCH_COUNT_DIFFER")
                names = [str(x) for x in np.asarray(z["channel_names"]).reshape(-1).tolist()]
                out["channel_names"] = " | ".join(names)
                status, remark = assess_reference(ds, names)
                out["channel_reference_assessment"] = status
                if status == "ERROR":
                    hard.append(remark)
                else:
                    review.append(remark)
                rate = float(maybe_scalar(z, "sfreq", float("nan")))
                if abs(rate - 128.) > 1e-4:
                    hard.append(f"BAD_SAMPLING_RATE:{rate}")
                shift = float(maybe_scalar(z, "applied_onset_shift_seconds", float("nan")))
                out["onset_shift_sec"] = shift
                if not np.isfinite(shift):
                    hard.append("ONSET_SHIFT_METADATA_INVALID")
                if ds == "EESM23" and abs(shift) > 1e-6:
                    hard.append("EESM23_OLD_NONZERO_ONSET_SHIFT")
                y = np.asarray(z["y"])
                idx = np.asarray(z["original_indices"])
                onset = np.asarray(z["onset_seconds"], dtype=np.float64)
                if len(y) != n or len(idx) != n or len(onset) != n:
                    hard.append("NPZ_ARRAY_LENGTH_MISMATCH")
                if y.ndim != 1 or not np.isin(y, np.arange(5)).all():
                    hard.append("INVALID_STAGE_LABEL_VALUES")
                    out["stage_labels_valid"] = "NO"
                else:
                    out["stage_labels_valid"] = "YES_PROVISIONAL_MAPPING"
                if (not np.isfinite(onset).all() or np.any(np.diff(onset) < 29.95)
                        or np.any(np.diff(idx) <= 0)):
                    hard.append("DUPLICATE_OR_OVERLAPPING_STAGE_TIMESTAMPS")
                    out["annotation_onset_grid"] = "INVALID"
                else:
                    out["annotation_onset_grid"] = "NONOVERLAP_PROVISIONAL"
                if ds == "EESM23":
                    out["scoring_time_origin"] = str(maybe_scalar(z, "scoring_time_origin", ""))
                    out["bids_identity_method"] = str(maybe_scalar(z, "identity_match_method", ""))
                    out["source_recording"] = str(maybe_scalar(z, "source_recording_relative", ""))
                    out["annotation"] = str(maybe_scalar(z, "annotation_relative", ""))
                    if out["scoring_time_origin"] != EESM23_EXPECTED_SCORING_ORIGIN:
                        hard.append("EESM23_BIDS_SCORING_ORIGIN_NOT_PRESENT")
                    if out["bids_identity_method"] != "CANONICAL_BIDS_EXACT_SESSION_PSG":
                        hard.append("EESM23_BIDS_IDENTITY_NOT_PROVEN")
                    if not out["source_recording"] or not out["annotation"]:
                        hard.append("EESM23_EXACT_SOURCE_ANNOTATION_NOT_RECORDED")
                if ds == "RichSleep":
                    review.append("SOURCE_NUMERIC_STAGE_MAP_AND_ABSOLUTE_START_UNVERIFIED")
                if ds == "ANPHY":
                    review.append("ARTNDXN_MASK_NOT_APPLIED_OR_SOURCE_ALIGNED")
        except (ValueError, OSError, KeyError, EOFError, zipfile.BadZipFile) as exc:
            hard.append(f"NPZ_METADATA_READ_FAILED:{type(exc).__name__}:{str(exc)[:100]}")
    elif path.is_file():
        out["channel_reference_assessment"] = "NOT_CHECKED"
        review.append("NPZ_METADATA_INSPECTION_DISABLED")
    out["status"] = "HARD_ERROR" if hard else "PROVISIONAL_SOURCE_REVIEW"
    out["issues"] = "; ".join(dict.fromkeys(hard + review))
    return out


def source_inventory(root: Path, dataset: str) -> tuple[bool, str]:
    if dataset == "RichSleep":
        path = root / "data/external/RichSleep/RichSleep_download.bin"
        if not path.is_file():
            return False, "RichSleep archive absent"
        try:
            with zipfile.ZipFile(path) as z:
                names = [x.filename.casefold() for x in z.infolist()]
                edfs = {re.search(r"xn\d{3}", x).group(0) for x in names
                        if re.search(r"(?:^|/)xn\d{3}\.edf$", x)}
                workbooks = {re.search(r"xn\d{3}", x).group(0) for x in names
                             if re.search(r"(?:^|/)xn\d{3}-ann\.xlsx$", x)}
                missing = edfs - workbooks
                return bool(edfs) and not missing, (f"RichSleep ZIP: {len(edfs)} EDF / "
                        f"{len(workbooks)} paired XLSX; missing pairs={sorted(missing)}")
        except (OSError, zipfile.BadZipFile) as exc:
            return False, f"RichSleep ZIP unreadable: {exc}"
    if dataset == "ANPHY":
        archive_dir = root / "data/raw/external/ANPHY"
        archives = sorted(archive_dir.glob("EPCTL*.zip")) if archive_dir.is_dir() else []
        if archives:
            return True, f"ANPHY source ZIP archives: {len(archives)}; EDFs are staged per recording"
        directory = root / "data/extracted/external/ANPHY"
        if not directory.is_dir():
            return False, "ANPHY source archives and extracted EDF folder absent"
        paths = list(directory.rglob("*.edf"))
        return bool(paths), f"ANPHY extracted EDF: {len(paths)}"
    directory = root / "data/raw/external" / dataset
    if not directory.is_dir():
        return False, "Raw dataset folder absent"
    count = sum(1 for p in directory.rglob("*") if p.suffix.casefold() in (".edf", ".set", ".bdf") and p.is_file())
    return count > 0, f"Source EDF/SET/BDF count: {count}"


def _safe_zip_member(name: str) -> bool:
    path = Path(name.replace("\\", "/"))
    return not path.is_absolute() and not re.match(r"^[A-Za-z]:", name) and \
        all(part not in ("", ".", "..") for part in name.replace("\\", "/").split("/"))


def _channel_sidecar_evidence(path: Path | None, dataset: str) -> tuple[bool, str]:
    if path is None or not path.is_file():
        return False, "channel sidecar absent; Step 10 must verify the signal header"
    try:
        if dataset == "Surrey":
            names = [line.strip().split(":", 1)[0] for line in
                     path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        else:
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                if not reader.fieldnames or "name" not in reader.fieldnames:
                    return False, "channel sidecar has no name column; Step 10 must verify the signal header"
                names = [str(row.get("name", "")).strip() for row in reader]
    except (OSError, UnicodeError, csv.Error) as exc:
        return False, f"channel sidecar unreadable ({type(exc).__name__}); Step 10 must verify the signal header"
    counts = Counter(pos(name) for name in names if pos(name))
    complete = all(counts[channel] == 1 for channel in TARGET_CHANNELS)
    if complete:
        return True, "sidecar lists each target position once; references and signal header remain unverified"
    return False, "sidecar positions incomplete or ambiguous; Step 10 must verify the signal header"


def _annotation_schema(path: Path, dataset: str) -> tuple[bool, str]:
    label_column = "staging" if dataset in ("EESM17", "Surrey") else "trial_type"
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            fields = next(csv.reader(stream, delimiter="\t"), [])
    except (OSError, UnicodeError, csv.Error) as exc:
        return False, f"annotation unreadable ({type(exc).__name__})"
    missing = {"onset", label_column} - set(fields)
    if missing:
        return False, f"annotation lacks required columns: {', '.join(sorted(missing))}"
    return True, ""


def build_candidate_manifest(root: Path, force: bool = False) -> int:
    """Pair local signal/annotation sources; never certify scientific eligibility."""
    manifest_path = root / "outputs/external_validation/unified_eligibility/preprocessing_candidates.csv"
    summary_path = manifest_path.with_name("candidate_manifest_summary.json")
    if manifest_path.exists() and not force:
        print(f"ERROR: refusing to overwrite existing candidate manifest: {manifest_path}", file=sys.stderr)
        print("Review it first; pass --force only if replacing prior eligibility decisions is intended.",
              file=sys.stderr)
        return 2

    rows = []
    skipped = Counter()

    def add(dataset: str, subject: str, recording: str, annotation: str,
            channel_file: Path | None, base: Path, source_archive: str = "") -> None:
        annotation_path = base / annotation
        valid, reason = _annotation_schema(annotation_path, dataset)
        if not valid:
            skipped[f"{dataset}: {reason}"] += 1
            return
        six, channel_note = _channel_sidecar_evidence(channel_file, dataset)
        status = "CANDIDATE" if six else "CANDIDATE_HEADER_CHECK_REQUIRED"
        rows.append({
            "dataset": dataset,
            "subject": subject,
            "recording": recording,
            "annotation": annotation,
            "status": status,
            "six_positions_detected": str(six).lower(),
            "issues": "Local signal/annotation pair; " + channel_note +
                      "; timing, reference, and stage mapping are not certified.",
            "source_archive": source_archive,
            "channel_source": (
                channel_file.relative_to(base).as_posix()
                if channel_file is not None and channel_file.is_relative_to(base) else ""
            ),
        })

    raw_root = root / "data/raw/external"

    eesm17 = raw_root / "EESM17"
    for signal in sorted(eesm17.rglob("*")) if eesm17.is_dir() else []:
        if not signal.is_file() or not re.search(r"_task-sleep_eeg\.(?:set|edf)$", signal.name, re.I):
            continue
        prefix = re.sub(r"_eeg\.(?:set|edf)$", "", signal.name, flags=re.I)
        annotation = signal.with_name(prefix + "_acq-scoring_events.tsv")
        channels = signal.with_name(prefix + "_channels.tsv")
        subject = next((part for part in signal.parts if re.fullmatch(r"sub-[^/]+", part, re.I)), "")
        if annotation.is_file():
            add("EESM17", subject, signal.relative_to(eesm17).as_posix(),
                annotation.relative_to(eesm17).as_posix(), channels, eesm17)
        else:
            skipped["EESM17: scoring annotation missing"] += 1

    surrey = raw_root / "Surrey"
    source_root = surrey / "sourcedata"
    for signal in sorted(source_root.rglob("*.edf")) if source_root.is_dir() else []:
        if not signal.name.casefold().endswith("_psg.edf"):
            continue
        parts = signal.relative_to(source_root).parts
        if len(parts) < 3 or not re.fullmatch(r"sub-[^/]+", parts[0], re.I) \
                or not re.fullmatch(r"ses-[^/]+", parts[1], re.I):
            skipped["Surrey: PSG EDF identity is not in sourcedata/sub/ses"] += 1
            continue
        subject, session = parts[:2]
        annotation = surrey / subject / session / "eeg" / \
            f"{subject}_{session}_task-sleep_acq-PSGScoring_events.tsv"
        channels = signal.parent / "psg_channels.tsv"
        if annotation.is_file():
            add("Surrey", subject, signal.relative_to(surrey).as_posix(),
                annotation.relative_to(surrey).as_posix(), channels, surrey)
        else:
            skipped["Surrey: matching BIDS PSG scoring file missing"] += 1

    isruc = raw_root / "ISRUC_III"
    for signal in sorted(isruc.glob("sub-III*/eeg/*_eeg.edf")) if isruc.is_dir() else []:
        prefix = signal.name[:-len("_eeg.edf")]
        annotation = signal.with_name(prefix + "_events.tsv")
        channels = signal.with_name(prefix + "_channels.tsv")
        subject = signal.relative_to(isruc).parts[0]
        if annotation.is_file():
            add("ISRUC_III", subject, signal.relative_to(isruc).as_posix(),
                annotation.relative_to(isruc).as_posix(), channels, isruc)
        else:
            skipped["ISRUC_III: matching events file missing"] += 1

    anphy = raw_root / "ANPHY"
    for archive in sorted(anphy.glob("EPCTL*.zip")) if anphy.is_dir() else []:
        match = re.match(r"(EPCTL\d+)", archive.name, re.I)
        if not match:
            continue
        with zipfile.ZipFile(archive) as zf:
            members = [info for info in zf.infolist() if not info.is_dir()]
        edfs = [info for info in members if info.filename.casefold().endswith(".edf")]
        annotations = [info for info in members if info.filename.casefold().endswith(".txt")]
        if len(edfs) != 1 or len(annotations) != 1:
            skipped["ANPHY: archive does not contain exactly one EDF and one TXT"] += 1
            continue
        if not _safe_zip_member(edfs[0].filename) or not _safe_zip_member(annotations[0].filename):
            skipped["ANPHY: unsafe archive member path"] += 1
            continue
        rows.append({
            "dataset": "ANPHY",
            "subject": match.group(1).upper(),
            "recording": edfs[0].filename,
            "annotation": annotations[0].filename,
            "status": "CANDIDATE_HEADER_CHECK_REQUIRED",
            "six_positions_detected": "false",
            "issues": "Paired from one-EDF/one-TXT archive; Step 10 must verify the signal header. "
                      "Stage mapping, timing, and artifact-mask handling remain provisional.",
            "source_archive": archive.relative_to(root).as_posix(),
            "channel_source": "",
        })

    richsleep = root / "data/external/RichSleep/RichSleep_download.bin"
    if richsleep.is_file():
        with zipfile.ZipFile(richsleep) as zf:
            names = [info.filename for info in zf.infolist() if not info.is_dir()]
        edfs = {}
        workbooks = {}
        for name in names:
            match = re.fullmatch(r"xndata/(xn\d{3})\.edf", name, re.I)
            if match:
                edfs.setdefault(match.group(1).lower(), []).append(name)
            match = re.fullmatch(r"xndata/(xn\d{3})-ann\.xlsx", name, re.I)
            if match:
                workbooks.setdefault(match.group(1).lower(), []).append(name)
        for subject in sorted(edfs):
            if len(edfs[subject]) != 1 or len(workbooks.get(subject, [])) != 1:
                skipped["RichSleep: EDF/XLSX pair is missing or ambiguous"] += 1
                continue
            rows.append({
                "dataset": "RichSleep",
                "subject": subject,
                "recording": Path(edfs[subject][0]).name,
                "annotation": Path(workbooks[subject][0]).name,
                "status": "CANDIDATE_HEADER_CHECK_REQUIRED",
                "six_positions_detected": "false",
                "issues": "Paired from RichSleep ZIP; Step 10 must verify the signal header. "
                          "Stage mapping and annotation start time remain provisional.",
                "source_archive": richsleep.relative_to(root).as_posix(),
                "channel_source": "",
            })

    if not rows:
        print("ERROR: no local paired signal/annotation candidates found; no manifest written.",
              file=sys.stderr)
        return 2

    counts = Counter(row["dataset"] for row in rows)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    csv_write(manifest_path, rows, CANDIDATE_FIELDS)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "candidate_rows": len(rows),
        "candidate_rows_by_dataset": {dataset: counts.get(dataset, 0) for dataset in DATASETS},
        "step10_discovers_eesm23_from_canonical_bids_sources": True,
        "header_verified_from_sidecar": sum(row["six_positions_detected"] == "true" for row in rows),
        "header_check_required": sum(row["status"] == "CANDIDATE_HEADER_CHECK_REQUIRED" for row in rows),
        "skipped": dict(skipped),
        "scientific_eligibility_certified": False,
        "notes": [
            "Candidate pairing does not certify channel reference, label mapping, or annotation time origin.",
            "Step 10 validates actual signal headers and records failures without creating invalid NPZ files.",
            "EESM23 canonical BIDS PSG sources are discovered independently by Step 10.",
        ],
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved candidate manifest: {manifest_path}")
    print(f"Candidate rows: {len(rows)} | sidecar positions complete: {summary['header_verified_from_sidecar']} | "
          f"signal-header checks required: {summary['header_check_required']}")
    for dataset in DATASETS:
        print(f"  {dataset:11}: {counts.get(dataset, 0)}")
    if skipped:
        print("Skipped source pairs:")
        for reason, count in sorted(skipped.items()):
            print(f"  {count:3} {reason}")
    print("Scientific eligibility is NOT certified.")
    return 0


def path_from_report(root: Path, file: str) -> Path:
    p = Path(file)
    if p.is_file():
        return p
    # A Windows path printed from another machine is NOT valid inside sandbox;
    # on user's Windows machine it should already resolve.
    if not p.is_absolute():
        return root / p
    return p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project-root", type=Path, default=root_default())
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--preflight", action="store_true", help="Check report/source availability only; write nothing")
    modes.add_argument("--audit", action="store_true", help="Write read-only scientific protocol audit (default)")
    modes.add_argument("--build-candidates", "--all", dest="build_candidates", action="store_true",
                       help="Build Step 10 candidates from local paired sources (does not certify eligibility)")
    ap.add_argument("--skip-npz-metadata", action="store_true", help="Use only existing QC CSV, do not inspect NPZ metadata")
    ap.add_argument("--strict", action="store_true", help="Exit nonzero if hard technical errors or missing prerequisites")
    ap.add_argument("--force", action="store_true", help="Allow replacing an existing candidate manifest")
    args = ap.parse_args()
    root = args.project_root.resolve()
    if args.force and not args.build_candidates:
        ap.error("--force is only valid with --build-candidates")
    base = root / "outputs/external_validation"
    paths = {
        "step9": base / "unified_eligibility/preprocessing_candidates.csv",
        "step10": base / "preprocessing/preprocessing_report.csv",
        "qc": base / "preprocessing_qc/npz_qc_manifest.csv",
        "scientific": base / "scientific_review/recording_review.csv",
        "eesm23_clock": base / "preprocessing/eesm23_scoring_clock_audit.csv",
        "anphy_mask": base / "scientific_review/anphy_mask_review.csv",
        "richsleep_evidence": base / "scientific_review/richsleep_text_evidence.csv",
        "inventory": root / "outputs/external_inventory/external_file_inventory.csv",
    }
    mode_name = ("Candidate manifest build" if args.build_candidates else
                 "Preflight (read-only)" if args.preflight else "Protocol audit (read-only)")
    print(f"BOAS PAPER 2 - STEP 09 | {mode_name} | {root}")
    for name, p in paths.items():
        print(f"  {name:18}: {'PRESENT' if p.is_file() else 'MISSING'} | {p}")
    sources = {}
    for ds in DATASETS:
        ok, detail = source_inventory(root, ds)
        sources[ds] = (ok, detail)
        print(f"  {ds:11} source: {'PRESENT' if ok else 'REVIEW'} | {detail}")
    missing_critical = [str(paths[k]) for k in ("step10", "qc", "scientific") if not paths[k].is_file()]
    if args.preflight:
        print("PREFLIGHT FINISHED: report/source availability only; no EEG or labels inspected.")
        if missing_critical:
            print("MISSING prerequisite reports:", *missing_critical, sep="\n  ")
        return 2 if args.strict and missing_critical else 0
    if args.build_candidates:
        return build_candidate_manifest(root, force=args.force)

    qc = csv_rows(paths["qc"])
    pre = csv_rows(paths["step10"])
    previous_review = csv_rows(paths["scientific"])
    clock = csv_rows(paths["eesm23_clock"])
    inventory = csv_rows(paths["inventory"])
    masks = csv_rows(paths["anphy_mask"])
    if not qc:
        print("ERROR: No Step 11 QC rows available. Run existing Step 10 --qc-only before this audit.", file=sys.stderr)
        return 2

    by_path = {normpath(r.get("output")): r for r in pre if r.get("output")}
    by_name = defaultdict(list)
    for r in pre:
        if r.get("output"):
            by_name[Path(r["output"].replace("\\", "/")).name.casefold()].append(r)
    processed = []
    unexpected = []
    for q in qc:
        ds = q.get("dataset", "")
        if ds not in DATASETS:
            unexpected.append(ds)
            continue
        filepath = q.get("file", "")
        if not filepath:
            continue
        p = path_from_report(root, filepath)
        pr = by_path.get(normpath(filepath))
        if pr is None:
            matches = by_name.get(Path(filepath.replace("\\", "/")).name.casefold(), [])
            pr = matches[0] if len(matches) == 1 else {}
        processed.append(audit_npz(p, ds, q, pr, not args.skip_npz_metadata))
    if unexpected:
        print("WARNING: unexpected datasets in QC:", sorted(set(unexpected)))

    # Source-specific evidence: report all session statuses, don't make them pass by inference.
    clock_issues = []
    if not clock:
        clock_issues.append("EESM23 recording-relative clock audit CSV not present")
    else:
        for c in clock:
            if c.get("status") != "SOURCE_ONSET_SUPPORTED":
                clock_issues.append(f"{c.get('subject')}/{c.get('session')}: {c.get('status')}")
            try:
                if float(c.get("raw_source_end_delta_sec", "")) < -0.05:
                    clock_issues.append(f"{c.get('subject')}/{c.get('session')}: annotation end past EEG end")
            except (ValueError, TypeError):
                pass
    inventory_scope = {r.get("dataset", "") for r in inventory}
    inventory_note = ("Original Step 07 inventory is legacy: includes EESM19 or lacks RichSleep; "
                      "Step 08 may still have downloaded correct Paper 2 sources; no redownload needed"
                      if "EESM19" in inventory_scope or "RichSleep" not in inventory_scope
                      else "Step 07 inventory has correct six-dataset scope")
    # Never claim a complete dataset simply because all existing NPZ pass.
    rows = []
    actions = []
    for ds in DATASETS:
        subset = [r for r in processed if r["dataset"] == ds]
        subjects = {normsubject(r["subject"]) for r in subset if r["subject"].strip()}
        errors = sum(r["status"] == "HARD_ERROR" for r in subset)
        refs = sum(r["channel_reference_assessment"] in ("REVIEW", "ERROR") for r in subset)
        source_errors = sum("STEP10_PROVENANCE_REPORT_NOT_MATCHED" in r["issues"] for r in subset)
        n_epochs = sum(int(r["qc_report_epochs"]) for r in subset if str(r["qc_report_epochs"]).isdigit())
        expected_records, expected_subjects = PREVIOUS_PROVISIONAL[ds]
        warnings = list(SCIENTIFIC_BLOCKERS[ds])
        if not sources[ds][0]:
            warnings.insert(0, "Source files not found in expected folder")
        if len(subset) != expected_records:
            warnings.append(f"QC NPZ count is {len(subset)}, previously {expected_records}; explain scope difference")
        if subjects and len(subjects) != expected_subjects:
            warnings.append(f"QC participant count {len(subjects)}, previously {expected_subjects}; explain scope difference")
        if ds == "EESM23":
            warnings.extend(clock_issues)
        if ds == "ANPHY" and not masks:
            warnings.append("ANPHY artifact-mask scientific evidence report missing")
        scientific_state = "TECHNICAL_ERROR" if errors else "PROVISIONAL_REQUIRES_SOURCE_VALIDATION"
        if not subset:
            scientific_state = "NO_QC_NPZ"
        rows.append(dict(dataset=ds, source_available=sources[ds][0], qc_npz=len(subset),
                         distinct_subjects=len(subjects), qc_epochs=n_epochs,
                         prior_provisional_npz=expected_records,
                         prior_provisional_subjects=expected_subjects,
                         recording_hard_errors=errors, recording_reference_flags=refs,
                         recording_source_flags=source_errors, scientific_status=scientific_state,
                         open_protocol_items=" | ".join(warnings)))
        actions.append(f"{ds}: {scientific_state}; NPZ={len(subset)}, subjects={len(subjects)}, epochs={n_epochs}")
        actions.extend(f"  - {x}" for x in warnings)

    # Read-only comparison to existing scientific review. No full X arrays are loaded.
    old_scientific = Counter(r.get("scientific_decision", "") for r in previous_review)
    output = root / "outputs/second_paper/external_protocol_audit"
    output.mkdir(parents=True, exist_ok=True)
    csv_write(output / "recording_audit.csv", processed, RECORDING_FIELDS)
    csv_write(output / "dataset_audit.csv", rows, DATASET_FIELDS)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "paper": "Paper 2 full eligible external cohorts; Paper 1 harmonization protocol",
        "read_only_source": True,
        "data_modified": False,
        "external_datasets": list(DATASETS),
        "excluded_dataset": "EESM19",
        "model_policy": "Frozen BOAS CNN2025 + paired BiGRU2025, selected without external labels",
        "preprocessing_policy": "F3/F4/C3/C4/O1/O2; 0.5-45Hz; 128Hz; 30s; per epoch-channel z-score",
        "alignment_policy": "Raw, diagonal, full CORAL; BOAS validation source covariance; external LOSO unlabeled donors",
        "covariance_warning": ("Paper 1 used ALL signal-QC target epochs (including unscored) for LOSO covariance; "
                               "current Step 10 NPZ are stage-eligible filtered; this distinction MUST be resolved "
                               "before final evaluation"),
        "npz_metadata_only": not args.skip_npz_metadata,
        "npz_X_decompressed": False,
        "recordings_reviewed": len(processed),
        "distinct_subjects_total": sum(r["distinct_subjects"] for r in rows),
        "epochs_from_qc_reports": sum(r["qc_epochs"] for r in rows),
        "hard_error_recordings": sum(r["recording_hard_errors"] for r in rows),
        "previous_scientific_decisions": dict(old_scientific),
        "scientifically_certified_recordings": 0,
        "dataset_summary": rows,
        "source_availability": {ds: {"present": sources[ds][0], "details": sources[ds][1]} for ds in DATASETS},
        "step07_inventory_note": inventory_note,
        "inputs": {key: {"path": str(path), "present": path.is_file(),
                         "sha256": sha256(path) if path.is_file() and path.stat().st_size < 128 * 1024 * 1024 else None}
                   for key, path in paths.items()},
        "limitations": [
            "This audit does NOT verify original PSG references against each source recording/sidecar",
            "This audit does NOT validate ground-truth class mappings or sleep-stage onset against native signals",
            "This audit does NOT apply ANPHY masks or authorize old EESM23 timing shifts",
            "This audit does NOT replace the existing full Step 10/11 signal-level QC",
            "Raw/diagonal/CORAL classification should be treated as exploratory until unresolved checks are resolved",
        ],
    }
    (output / "protocol_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "action_items.txt").write_text(
        "BOAS EEG PAPER 2 - STEP 09 SOURCE REVIEW ITEMS\n"
        "================================================\n\n"
        "Scope: EESM17, Surrey, EESM23, ISRUC_III, ANPHY, RichSleep (not EESM19)\n"
        "DO NOT re-download or overwrite source data/NPZ based on this report.\n\n"
        + "\n".join(actions) + "\n\n" + "CROSS-DATASET BLOCKER:\n  - "
        + summary["covariance_warning"] + "\n\nSTEP 07 INVENTORY:\n  - " + inventory_note + "\n",
        encoding="utf-8",
    )
    print("\n=== STEP 09 FULL-COHORT PROTOCOL AUDIT ===")
    for r in rows:
        print(f"{r['dataset']:11} NPZ={r['qc_npz']:2} participants={r['distinct_subjects']:2} "
              f"epochs={r['qc_epochs']:6} technical_errors={r['recording_hard_errors']} "
              f"status={r['scientific_status']}")
    print("Total records:", summary["recordings_reviewed"], "| epochs in QC reports:", summary["epochs_from_qc_reports"])
    print("Scientific certifications: ZERO; source-level reference/codebook/timing decisions still needed")
    print("Important: " + inventory_note)
    print("Saved:", output)
    return 2 if args.strict and (missing_critical or summary["hard_error_recordings"]) else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2)
