#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 11 v2 - evidence-first scientific review, no fabricated certification.

This SINGLE standalone script replaces running the old scientific-gate and
scientific-resolution scripts separately. It reads Step 10's saved NPZ, QC
manifest, source annotations, and provider mask metadata. It never opens the
full EEG X tensor, modifies an NPZ or changes clinical labels. It replaces its own
combined_step11 report files each time it runs; earlier raw evidence is untouched.

From D:\\BOAS_EEG:
  python scripts\\11_external_scientific_review.py --preflight
  python scripts\\11_external_scientific_review.py --all
  python scripts\\11_external_scientific_review.py --datasets ANPHY RichSleep

ANPHY stage issue: Runs EDF/TXT stage checks EVEN IF artndxn.mat is missing.
Uses the original TXT stage+onset/duration with its ORIGINAL
source row indices, applies the explicitly provisional EPCTL08 epoch-index
interpretation only to that named file, and validates every retained NPZ stage
and onset. Excludes L/N/A/unknown stages from five-class scoring; NEVER maps
L to N1/N2 without source verification. Canonical ID matching recognizes
EPCTL01 and EPCTL01-2025 as the same subject for provenance ONLY.

ANPHY artifact-matrix issue: All 29 masks are inspected in this same script,
including masks with nonstandard names discovered by their internal artndxn
variable. Source channel picks are resolved by unique EDF channel names, not
converted to integer strings. Mask/annotation row differences remain evidence
warnings rather than guessed temporal offsets.
The published artndxn bit=0 can mean EITHER an
artifact OR outside a stage of interest; bit=1 means artifact-free AND inside
the stage of interest. This script checks file identity, shape, axes, values,
row-count differences, EDF channel-name matches, and creates evidence reports. It
DOES NOT apply artifact exclusions to NPZ, which would be scientifically
unjustified without a source-verified row/channel mapping and mask policy.

RichSleep: Unknown tokens such as '3 2' remain unscored; the script compares
all saved original indices/stages/onsets against the Excel source, preserving
non-empty row ordinals. Excel agreement does NOT certify numeric stage mapping
or EEG/scoring onset origin.

Source reference: Wei et al., Scientific Data (2024) 11:896,
https://doi.org/10.1038/s41597-024-03722-1 ; artndxn Figure 4 / Data Records.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile

import numpy as np

COHORTS = ('EESM17', 'Surrey', 'EESM23', 'ISRUC_III', 'ANPHY', 'RichSleep')
POSITIONS = ('F3','F4','C3','C4','O1','O2')
STAGES = {'W': 0, 'WAKE': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'R': 4, 'REM': 4}
NON_FIVE_CLASS = {'L', 'N', 'A'}
ANPHY_PAPER = 'https://doi.org/10.1038/s41597-024-03722-1'


def csv_read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open('r', newline='', encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


def csv_write(path: Path, rows: list[dict], keys: list[str]):
    with path.open('w', newline='', encoding='utf-8-sig') as fh:
        writer = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def canon_anphy(value: str) -> str:
    """Match an optional acquisition-year suffix without merging unknown IDs."""
    match = re.fullmatch(r'(?i)EPCTL\s*0*(\d+)(?:[-_ ]20\d{2})?', str(value).strip())
    if match:
        return 'EPCTL' + f'{int(match.group(1)):02d}'
    return str(value).strip().upper()


def npz_subject(ds: str, path: Path, prep: dict | None = None) -> str:
    if ds == 'ANPHY':
        record = (prep or {}).get('subject', '') or path.stem
        m = re.search(r'(?i)EPCTL\s*0*\d+(?:[-_ ]20\d{2})?', record)
        return canon_anphy(m.group(0)) if m else 'UNKNOWN'
    if ds == 'RichSleep':
        m = re.search(r'(?i)xn\d{3}', (prep or {}).get('subject', '') or path.name)
        return m.group(0).lower() if m else 'UNKNOWN'
    return (prep or {}).get('subject', '').strip() or (re.search(r'sub-[a-zA-Z0-9]+',path.stem,re.I).group(0)
        if re.search(r'sub-[a-zA-Z0-9]+',path.stem,re.I) else 'UNKNOWN')


def npz_x_header(path: Path):
    """Only read the NPY header inside a compressed NPZ; never inflate EEG X."""
    with zipfile.ZipFile(path) as zf:
        if 'X.npy' not in zf.namelist():
            raise ValueError('X.npy missing')
        with zf.open('X.npy') as inp:
            version = np.lib.format.read_magic(inp)
            if version == (1,0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(inp)
            elif version == (2,0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(inp)
            else:
                raise ValueError('Unsupported X.npy version: ' + str(version))
    return tuple(shape), np.dtype(dtype)


def scalar(z, name, fallback=''):
    if name not in z.files:
        return fallback
    a = np.asarray(z[name]); return str(a.item()) if a.size == 1 else fallback


def validate_npz(path: Path, ds: str):
    errors = []; notes = []
    shape, dtype = npz_x_header(path)
    with np.load(path, allow_pickle=False) as z:
        needed = ('dataset','sfreq','y','original_indices','onset_seconds','channel_names',
                  'source_channel_picks','channel_derivation_matrix','channel_reference_mode',
                  'signal_qc_epoch_count','signal_qc_sample_count','signal_qc_scatter',
                  'signal_qc_policy','signal_qc_grid_offset_seconds')
        absent = [name for name in needed if name not in z.files]
        if absent:
            raise ValueError('Missing NPZ metadata: ' + ','.join(absent))
        if len(shape)!=3 or shape[1:]!=(6,3840) or dtype!=np.dtype('float32'):
            errors.append(f'X_SHAPE_OR_TYPE_INVALID:{shape}:{dtype}')
        if scalar(z,'dataset') != ds: errors.append('DATASET_ID_MISMATCH')
        hz = float(scalar(z,'sfreq','nan'))
        if not np.isfinite(hz) or abs(hz-128)>1e-6: errors.append('SAMPLING_NOT_128HZ')
        y=np.asarray(z['y'],dtype=np.int64)
        idx=np.asarray(z['original_indices'],dtype=np.int64)
        onsets=np.asarray(z['onset_seconds'],dtype=np.float64)
        if any(a.ndim!=1 or len(a)!=shape[0] for a in (y,idx,onsets)):
            errors.append('EPOCH_METADATA_LENGTHS_MISMATCH')
        if len(y)==0 or np.any((y<0)|(y>4)): errors.append('INVALID_STAGE_LABEL_VALUES')
        if len(idx)!=len(set(idx.tolist())) or np.any(idx<0): errors.append('DUPLICATE_OR_NEGATIVE_SOURCE_INDICES')
        if not np.isfinite(onsets).all() or np.any(np.diff(onsets)<29.95):
            errors.append('BAD_OR_NONMONOTONIC_ONSETS')
        picks=np.asarray(z['source_channel_picks']).tolist()
        channels=[str(v) for v in np.asarray(z['channel_names']).tolist()]
        mat=np.asarray(z['channel_derivation_matrix'],dtype=float)
        if len(channels)!=6 or any(not re.search(r'(?i)(?:^|\b)'+c+r'\b',n) for c,n in zip(POSITIONS,channels)):
            errors.append('INVALID_SIX_CHANNEL_ORDER')
        if mat.shape!=(6,len(picks)) or not np.isfinite(mat).all():
            errors.append('INVALID_DERIVATION_MATRIX')
        else:
            for i,row in enumerate(mat):
                v=row[np.abs(row)>1e-9]
                if not ((len(v)==1 and np.allclose(v,1)) or
                        (len(v)==2 and np.allclose(sorted(v),[-1,1]))):
                    errors.append('DERIVATION_WEIGHTS_INVALID:'+POSITIONS[i])
        count=int(scalar(z,'signal_qc_epoch_count','0'))
        samples=int(scalar(z,'signal_qc_sample_count','0'))
        scatter=np.asarray(z['signal_qc_scatter'],dtype=float)
        if count<1 or samples!=count*3840: errors.append('QC_COVARIANCE_SAMPLE_COUNT_INVALID')
        if scatter.shape!=(6,6) or not np.isfinite(scatter).all():
            errors.append('QC_COVARIANCE_INVALID')
        elif samples>0:
            cov=scatter/samples
            if not np.allclose(cov,cov.T,atol=1e-5): errors.append('QC_COVARIANCE_NOT_SYMMETRIC')
            if np.linalg.eigvalsh((cov+cov.T)/2).min() < -1e-4: errors.append('QC_COVARIANCE_NOT_PSD')
            if np.max(np.abs(np.diag(cov)-1))>.025: errors.append('QC_COVARIANCE_DIAGONAL_NOT_1')
        if scalar(z,'signal_qc_policy')!='INDEPENDENT_LABEL_FREE_30S_GRID_START_0':
            errors.append('NONLABELFREE_SIGNAL_QC_GRID')
        offset = float(scalar(z,'signal_qc_grid_offset_seconds','nan'))
        if not np.isfinite(offset) or abs(offset)>1e-6:
            errors.append('QC_SIGNAL_GRID_OFFSET_NONZERO')
        if ds=='EESM23':
            if scalar(z,'scoring_time_origin')!='BIDS_RECORDING_START':errors.append('EESM23_SCORING_ORIGIN_UNKNOWN')
            shift = float(scalar(z,'applied_onset_shift_seconds','nan'))
            if not np.isfinite(shift) or abs(shift)>1e-6:errors.append('EESM23_UNEXPECTED_SHIFT')
            if not scalar(z,'annotation_sha256'):errors.append('EESM23_SCORING_HASH_ABSENT')
        return {'y':y,'idx':idx,'onsets':onsets,'source_picks':picks,
                'channel_names':channels,'channel_derivation_matrix':mat,
                'reference_mode':scalar(z,'channel_reference_mode'),
                'source_signal_qc_epochs':count,'epochs':len(y),
                'first_onset':float(onsets[0]) if len(onsets) else '',
                'last_onset':float(onsets[-1]) if len(onsets) else '',
                'error_list':errors,'notes':notes}


def parse_stage_txt(path: Path, *, epctl08: bool = False):
    """Match Step 10's ANPHY timeline interpretation using original line indices.

    Parsed 30-s rows retain their text line index. Stage code unknown => None;
    no guessed reassignment. A special EPCTL08 file can encode 1-based epoch
    ordinal in its onset column; only a strict consecutively indexed file is
    converted to seconds, exactly as Step 10 does.
    """
    stages=[]
    with path.open('r',encoding='utf-8-sig',errors='replace') as fh:
        for i,line in enumerate(fh):
            parts=line.split()
            if len(parts)<3:continue
            try: onset=float(parts[1]); duration=float(parts[2])
            except ValueError:continue
            token=parts[0].upper().strip()
            stages.append({'row':i,'onset':onset,'duration':duration,
                           'token':token,'stage':STAGES.get(token)})
    if not stages: raise ValueError('No readable ANPHY TXT stage/time rows: '+str(path))
    if epctl08:
        if len(stages)<100 or any(abs(r['onset']-(k+1))>1e-6 or abs(r['duration']-30)>1e-6
                                  for k,r in enumerate(stages)):
            raise ValueError('EPCTL08 update not a complete 1-based 30-sec ordinal annotation sequence')
        for row in stages:row['onset']=(row['onset']-1.)*30.
    return stages


def quarantined_overlap_rows(stages):
    """Return all source TXT line indices that Step10 excludes for any overlaps."""
    ordered=sorted(stages,key=lambda r:(r['onset'],r['row']))
    invalid=set()
    for first,second in zip(ordered,ordered[1:]):
        if second['onset'] < first['onset']+first['duration']-.05:
            invalid.update((first['row'], second['row']))
    return invalid


def edf_channel_names(edf: Path):
    with edf.open('rb') as fh:
        header=fh.read(256)
        if len(header)!=256:raise ValueError('Incomplete EDF header')
        n=int(header[252:256].decode('ascii').strip())
        if not 1<=n<=4096:raise ValueError('Invalid EDF number of channels')
        names=fh.read(16*n)
        if len(names)!=16*n:raise ValueError('Incomplete EDF labels')
    return [names[16*i:16*(i+1)].decode('latin-1').strip() for i in range(n)]


def anphy_file_index(root:Path):
    base=root/'data/extracted/external/ANPHY'
    grouped=defaultdict(lambda: {'edf':[],'txt':[],'mat':[]})
    if not base.is_dir():return grouped
    for path in base.rglob('*'):
        if not path.is_file():continue
        pid=re.search(r'(?i)EPCTL\s*0*\d+',path.as_posix())
        if not pid:continue
        key=canon_anphy(pid.group(0))
        ext=path.suffix.lower()
        if ext=='.mat' and 'artndxn' in path.name.lower():grouped[key]['mat'].append(path)
        elif ext=='.edf':grouped[key]['edf'].append(path)
        elif ext=='.txt':grouped[key]['txt'].append(path)
    return grouped


def compare_anphy(saved:dict, group:dict, subject:str):
    """Verify scored labels and timing from source TXT, independently of artifact masks."""
    errors=[]; notes=[]
    report={'subject':subject,'source_txt':'','source_rows':0,'source_five_class_rows':0,
            'excluded_non_five_class':0,'non_five_tokens':'','overlap_rows':0,
            'scored_epochs':saved['epochs'],'exact_stage_onset_matches':0,
            'source_missing':0,'wrong_stage':0,'wrong_onset':0,'unscored_in_cache':0,
            'overlap_in_cache':0,'epctl08_index_provisional':'NO','status':''}
    if not group or len(group['edf'])!=1 or len(group['txt'])!=1:
        files={k:len(group[k]) if group else 0 for k in ('edf','txt')}
        err='ANPHY_SOURCE_EDF_TXT_PAIR_NOT_UNIQUE:'+str(files)
        errors.append(err);report['status']=err
        return report,errors,notes
    txt=group['txt'][0]
    report['source_txt']=str(txt)
    try:
        special=txt.name.strip().lower()=='epctl08 - update.txt'
        stages=parse_stage_txt(txt,epctl08=special)
        report['epctl08_index_provisional']='YES' if special else 'NO'
        report['source_rows']=len(stages)
        report['source_five_class_rows']=sum(s['stage'] is not None for s in stages)
        unknown=[s for s in stages if s['stage'] is None]
        report['excluded_non_five_class']=len(unknown)
        report['non_five_tokens']=json.dumps(dict(Counter(s['token'] for s in unknown)))
        overlaps=quarantined_overlap_rows(stages)
        report['overlap_rows']=len(overlaps)
        byidx={r['row']:r for r in stages}
        for i,stage,onset in zip(saved['idx'],saved['y'],saved['onsets']):
            row=byidx.get(int(i))
            if row is None:
                report['source_missing']+=1
            else:
                if row['stage'] is None:report['unscored_in_cache']+=1
                if row['row'] in overlaps:report['overlap_in_cache']+=1
                if row['stage'] is not None and int(stage)!=row['stage']:
                    report['wrong_stage']+=1
                if abs(float(onset)-row['onset'])>1e-3:report['wrong_onset']+=1
                if (row['stage'] is not None and row['row'] not in overlaps and
                    int(stage)==row['stage'] and abs(float(onset)-row['onset'])<=1e-3):
                    report['exact_stage_onset_matches']+=1
        for key in ('source_missing','wrong_stage','wrong_onset','unscored_in_cache','overlap_in_cache'):
            if report[key]:errors.append('ANPHY_'+key.upper()+':'+str(report[key]))
        report['status']='SOURCE_GRID_AND_SAVED_STAGES_MATCH' if not errors else 'SOURCE_STAGE_CHECK_ERROR'
        if unknown:notes.append('ANPHY_NONFIVE_CLASSES_LEFT_UNSCORED:'+report['non_five_tokens'])
        if special:notes.append('ANPHY_EPCTL08_EPOCH_INDEX_TO_SECONDS_PROVISIONAL')
    except Exception as exc:
        errors.append('ANPHY_STAGE_SOURCE_ERROR:'+type(exc).__name__+':'+str(exc)[:140])
        report['status']='STAGE_SOURCE_UNREADABLE'
    return report,errors,notes



SIX = POSITIONS

def canonical_id(value: str) -> str | None:
    m = re.search(r'(?i)EPCTL\s*0*(\d+)(?=$|[^\d])', str(value))
    return f'EPCTL{int(m.group(1)):02d}' if m else None


def edf_labels(path: Path) -> list[str]:
    """Read source EDF channel-name headers only. No samples are loaded."""
    with path.open('rb') as f:
        header = f.read(256)
        if len(header) < 256:
            raise ValueError('Incomplete EDF header')
        n = int(header[252:256].decode('ascii').strip())
        if not 1 <= n <= 4096:
            raise ValueError(f'Unexpected EDF number of channels: {n}')
        body = f.read(16*n)
        if len(body) != 16*n:
            raise ValueError('Incomplete EDF signal labels')
    return [body[16*i:16*(i+1)].decode('latin-1').strip() for i in range(n)]


def read_mat_matrix(path: Path):
    """Read only the artifact matrix; never treat axes/order as certified.

    HDF5 files may display MATLAB dimensions in the opposite order. The only
    permitted orientation inference is the uniquely sized 83-channel axis.
    """
    errors = []
    source = ''
    data = None
    variable = ''
    try:
        import h5py
        with h5py.File(path, 'r') as f:
            names = list(f.keys())
            if 'artndxn' in f:
                variable = 'artndxn'
            elif 'artndx' in f:
                variable = 'artndx'
                errors.append('MAT_VARIABLE_NAMED_ARTNDX_NOT_ARTNDXN')
            else:
                raise ValueError('Neither artndxn nor artndx variable found; keys: '+str(names[:12]))
            data = np.asarray(f[variable][()])
            source = 'MAT_HDF5'
    except OSError:
        # scipy.io supports non-HDF5 MATLAB v5/7; no execution of MAT contents.
        try:
            from scipy.io import loadmat
        except ImportError as exc:
            raise RuntimeError('Non-HDF5 MAT requires scipy') from exc
        raw = loadmat(path, variable_names=['artndxn', 'artndx'])
        variable = 'artndxn' if 'artndxn' in raw else ('artndx' if 'artndx' in raw else '')
        if not variable:
            raise ValueError('Non-HDF5 MAT has neither artndxn nor artndx')
        if variable == 'artndx':
            errors.append('MAT_VARIABLE_NAMED_ARTNDX_NOT_ARTNDXN')
        data = np.asarray(raw[variable]); source = 'MAT_SCIPY'
    if data.ndim != 2:
        raise ValueError(f'Mask must be 2-D, got shape {data.shape}')
    shape = tuple(int(x) for x in data.shape)
    a, b = shape
    if (a == 83) == (b == 83):
        raise ValueError(f'No unique 83-channel axis: {shape}')
    matrix = data.T if a == 83 else data
    if not np.isfinite(matrix).all():
        errors.append('MASK_NONFINITE_VALUES')
    uniques, counts = np.unique(matrix, return_counts=True)
    unique_counts = {str(int(x) if np.isfinite(x) and int(x)==x else x): int(n) for x,n in zip(uniques,counts)}
    if not np.isin(matrix, (0,1)).all():
        errors.append('MASK_VALUES_OUTSIDE_ZERO_ONE')
    return {'matrix':matrix, 'format':source, 'variable':variable,
            'original_shape':shape,'transpose':a==83,
            'counts':unique_counts,'errors':errors}


def inspect_mat_variables(path: Path) -> dict:
    """Inspect variable names/shapes only; do not load arrays or execute MAT data.

    An alternate filename is a plausible artifact mask ONLY if a uniquely
    named artndxn variable is present with exactly one 83-sized axis.
    """
    result = {'path': str(path), 'format': '', 'variables': [],
              'mask_variable': '', 'candidate': False, 'problem': ''}
    try:
        import h5py
        with h5py.File(path, 'r') as handle:
            result['format'] = 'HDF5'
            for name, obj in handle.items():
                if hasattr(obj, 'shape'):
                    shape = tuple(int(i) for i in obj.shape)
                    result['variables'].append(f'{name}:{shape}')
                    if name == 'artndxn' and len(shape) == 2 and (shape[0] == 83) != (shape[1] == 83):
                        result['mask_variable'] = name
                        result['candidate'] = True
            if not result['candidate'] and 'artndxn' in handle:
                result['problem'] = 'ARTNDXN_VARIABLE_HAS_NO_UNIQUE_83_CHANNEL_AXIS'
            return result
    except OSError:
        pass
    try:
        from scipy.io import whosmat
        items = whosmat(path)
        result['format'] = 'MAT_V5_METADATA'
        for name, shape, kind in items:
            shape = tuple(int(i) for i in shape)
            result['variables'].append(f'{name}:{shape}:{kind}')
            if name == 'artndxn' and len(shape) == 2 and (shape[0] == 83) != (shape[1] == 83):
                result['mask_variable'] = name
                result['candidate'] = True
        if not result['candidate'] and any(k.startswith('artndxn:') for k in result['variables']):
            result['problem'] = 'ARTNDXN_VARIABLE_HAS_NO_UNIQUE_83_CHANNEL_AXIS'
    except Exception as exc:
        result['problem'] = f'MAT_METADATA_UNREADABLE:{type(exc).__name__}:{str(exc)[:120]}'
    return result


def edf_duration_metadata(path: Path) -> dict:
    """Read total EDF duration from header, if number of records is known."""
    with path.open('rb') as stream:
        h = stream.read(256)
    if len(h) < 256:
        raise ValueError('Short EDF header')
    try:
        nr = int(h[236:244].decode('ascii').strip())
        dr = float(h[244:252].decode('ascii').strip())
    except ValueError:
        return {'duration_seconds': '', 'complete_30s_epochs': ''}
    if nr < 0 or dr <= 0:
        return {'duration_seconds': '', 'complete_30s_epochs': ''}
    sec = nr * dr
    return {'duration_seconds': round(sec, 4), 'complete_30s_epochs': int(sec // 30.)}


def files_by_subject(source: Path):
    out = defaultdict(lambda: {'edf':[], 'txt':[], 'mask':[], 'other_mat':[]})
    if not source.is_dir():
        return out
    for p in source.rglob('*'):
        if not p.is_file():
            continue
        key = canonical_id(p.as_posix())
        if not key:
            continue
        s = p.suffix.casefold()
        if s == '.edf': out[key]['edf'].append(p)
        elif s == '.txt': out[key]['txt'].append(p)
        elif s == '.mat':
            # Exact provider suffix usually _artndx.mat; earlier scripts used
            # _artndxn.mat. Discover both without assuming they are distinct data.
            (out[key]['mask'] if re.search(r'artndxn?(?:\.[^.]+)?$', p.stem, re.I) else
             out[key]['other_mat']).append(p)
    return out


def anphy_file_index(root: Path):
    """Index extracted ANPHY files and archive members without unpacking EDF data."""
    extracted = root/'data/extracted/external/ANPHY'
    grouped = files_by_subject(extracted)
    raw = root/'data/raw/external/ANPHY'

    for archive in sorted(raw.glob('*.zip')) if raw.is_dir() else []:
        key = canonical_id(archive.stem)
        if not key:
            continue
        group = grouped[key]
        archive_kinds = {kind: not bool(group[kind])
                         for kind in ('edf', 'txt', 'mask', 'other_mat')}
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                suffix = Path(info.filename).suffix.casefold()
                if suffix not in ('.edf', '.txt', '.mat'):
                    continue
                kind = {'.edf':'edf', '.txt':'txt'}.get(suffix)
                if suffix == '.mat':
                    kind = ('mask' if re.search(
                        r'artndxn?(?:\.[^.]+)?$', Path(info.filename).stem, re.I)
                        else 'other_mat')
                if archive_kinds[kind]:
                    group[kind].append((archive, info.filename))

    artifact_archive = raw/'Artifact matrix.zip'
    if artifact_archive.is_file():
        archive_kinds = {}
        with zipfile.ZipFile(artifact_archive) as zf:
            for info in zf.infolist():
                if info.is_dir() or Path(info.filename).suffix.casefold() != '.mat':
                    continue
                key = canonical_id(info.filename)
                if not key:
                    continue
                group = grouped[key]
                kind = ('mask' if re.search(
                    r'artndxn?(?:\.[^.]+)?$', Path(info.filename).stem, re.I)
                    else 'other_mat')
                key_kind = (key, kind)
                if key_kind not in archive_kinds:
                    archive_kinds[key_kind] = not bool(group[kind])
                if archive_kinds[key_kind]:
                    group[kind].append((artifact_archive, info.filename))
    return grouped


def _stage_anphy_source(source, destination: Path, kind: str, index: int) -> Path:
    if isinstance(source, Path):
        return source
    archive, member = source
    target_dir = destination/f'{kind}-{index}'
    target_dir.mkdir()
    target = target_dir/Path(member).name
    with zipfile.ZipFile(archive) as zf:
        info = zf.getinfo(member)
        with zf.open(info) as stream:
            if kind == 'edf':
                header = stream.read(256)
                if len(header) != 256:
                    raise ValueError(f'Incomplete EDF header in {archive}:{member}')
                try:
                    channels = int(header[252:256].decode('ascii').strip())
                except ValueError as exc:
                    raise ValueError(f'Invalid EDF channel count in {archive}:{member}') from exc
                if not 1 <= channels <= 4096:
                    raise ValueError(f'Invalid EDF channel count in {archive}:{member}')
                labels = stream.read(16*channels)
                if len(labels) != 16*channels:
                    raise ValueError(f'Incomplete EDF channel labels in {archive}:{member}')
                target.write_bytes(header+labels)
            else:
                if info.file_size > 64*1024*1024:
                    raise ValueError(f'Unexpectedly large ANPHY {kind} member: {member}')
                target.write_bytes(stream.read())
    return target


@contextmanager
def staged_anphy_group(group: dict, subject: str):
    """Stage small source files and EDF headers only for read-only review."""
    with tempfile.TemporaryDirectory(prefix=f'anphy-{subject}-') as temp:
        destination = Path(temp)
        staged = {}
        for kind in ('edf', 'txt', 'mask', 'other_mat'):
            staged[kind] = [
                _stage_anphy_source(source, destination, kind, index)
                for index, source in enumerate(group.get(kind, []))
            ]
        yield staged


def resolve_picks(saved_picks: np.ndarray, labels: list[str]):
    """Resolve Step 10's channel-name picks to EDF zero-based indices.

    Step 10 stores names (e.g. 'F3', 'F3-Ref', 'TP10') in
    ``source_channel_picks``. Older synthetic caches may contain integer
    indices; support those as a legacy case. Never infer an EDF position from
    channel-name semantics, list order, or a guessed mastoid convention.
    """
    flat = np.asarray(saved_picks).reshape(-1)
    indices = []
    notes = []
    seen = set()
    for value in flat:
        obj = value.item() if isinstance(value, np.generic) else value
        if isinstance(obj, (int, np.integer)) and not isinstance(obj, (bool, np.bool_)):
            ix = int(obj)
            if ix < 0 or ix >= len(labels):
                raise ValueError(f'SAVED_EDF_CHANNEL_INDEX_OUT_OF_RANGE:{ix}')
            notes.append('LEGACY_NUMERIC_SOURCE_PICK')
        elif isinstance(obj, (str, bytes, np.str_, np.bytes_)):
            name = obj.decode('utf-8', errors='replace') if isinstance(obj, bytes) else str(obj)
            exact = [i for i, lab in enumerate(labels) if lab == name]
            if len(exact) == 1:
                ix = exact[0]
            elif len(exact) > 1:
                raise ValueError(f'NONUNIQUE_EXACT_EDF_CHANNEL_NAME:{name!r}')
            else:
                # Permit *only* unique case/whitespace differences. No
                # approximate electrode-name or reference equivalence.
                matching = [i for i, lab in enumerate(labels)
                            if lab.strip().casefold() == name.strip().casefold()]
                if len(matching) != 1:
                    raise ValueError(f'EDF_CHANNEL_NAME_NOT_UNIQUELY_MATCHED:{name!r};matches={len(matching)}')
                ix = matching[0]
                notes.append('EDF_PICK_MATCH_CASE_OR_WHITESPACE_ONLY')
        else:
            raise ValueError(f'UNSUPPORTED_SOURCE_PICK_TYPE:{type(obj).__name__}')
        if ix in seen:
            raise ValueError(f'DUPLICATED_EDF_SOURCE_PICK_INDEX:{ix}')
        seen.add(ix)
        indices.append(ix)
    return indices, sorted(set(notes))


def saved_metadata(proc: Path, key: str, labels: list[str]) -> dict:
    """Read only small NPZ metadata; never open or modify the X EEG array."""
    matches = [p for p in proc.glob('*.npz') if canonical_id(p.name)==key]
    empty_idx = np.array([],dtype=np.int64)
    if len(matches) != 1:
        return {'npz_count':len(matches),'saved_file':'','derivations':[],
                'saved_stage_rows':0,'saved_original_indices':empty_idx,
                'pick_notes':[], 'error':f'EXPECTED_ONE_NPZ_FOUND_{len(matches)}'}
    path = matches[0]
    try:
        with np.load(path,allow_pickle=False) as z:
            needed = ('original_indices','y','source_channel_picks','channel_derivation_matrix')
            missing = [k for k in needed if k not in z.files]
            if missing:
                raise ValueError('NPZ_METADATA_MISSING:'+','.join(missing))
            idx = np.asarray(z['original_indices'],dtype=np.int64).reshape(-1)
            y = np.asarray(z['y']).reshape(-1)
            if len(idx) != len(y):
                raise ValueError('NPZ_Y_AND_ORIGINAL_INDICES_LENGTH_MISMATCH')
            picks = np.asarray(z['source_channel_picks']).reshape(-1)
            mat = np.asarray(z['channel_derivation_matrix'],dtype=np.float64)
            if mat.shape != (6, len(picks)) or not np.isfinite(mat).all():
                raise ValueError('INVALID_SAVED_DERIVATION_MATRIX')
            index_picks,notes=resolve_picks(picks,labels)
            derivations = []
            for i, channel in enumerate(SIX):
                terms = [{'edf_zero_based_index':int(index_picks[j]),
                          'saved_pick_name':str(picks[j]),
                          'coefficient':float(mat[i,j])}
                         for j in range(len(picks)) if abs(mat[i,j])>1e-9]
                if not terms:
                    raise ValueError('DERIVATION_HAS_NO_SOURCE_CHANNEL:'+channel)
                derivations.append({'target':channel, 'terms':terms})
    except Exception as exc:
        return {'npz_count':1,'saved_file':str(path),'derivations':[],
                'saved_stage_rows':0,'saved_original_indices':empty_idx,
                'pick_notes':[], 'error':f'{type(exc).__name__}:{str(exc)[:220]}'}
    return {'npz_count':1,'saved_file':str(path),'derivations':derivations,
            'saved_stage_rows':len(idx),'saved_original_indices':idx,
            'pick_notes':notes,'error':''}


def review_anphy_mask(root:Path, subject:str, stage_row:dict, group:dict):
    """One-pass read-only evidence review; no mask=0 exclusions or time-offset guesses."""
    edfs=group['edf'];txts=group['txt']; mats=list(group['mask'])
    others=group['other_mat']
    probed=[inspect_mat_variables(p) for p in others]
    promoted=[Path(r['path']) for r in probed if r['candidate']]
    discovery='NO'
    if not mats and len(promoted)==1:
        mats=promoted; discovery='YES_UNIQUE_INTERNAL_ARTNDXN'
    elif not mats and len(promoted)>1:
        discovery='AMBIGUOUS_MULTIPLE_INTERNAL_ARTNDXN'
    r={'subject':subject,'edf_files':len(edfs),'annotation_txt_files':len(txts),
       'mask_candidates':len(mats),'mask_path':'','mask_filename_pattern':'',
       'mask_discovered_by_variable':discovery,
       'alternate_mat_probes':json.dumps(probed,ensure_ascii=False),
       'edf_total_duration_seconds':'','edf_complete_30s_epochs':'',
       'mask_minus_edf_complete_epochs':'','mask_format':'','mask_variable':'',
       'mask_original_shape':'','mask_channel_axis':'','mask_epoch_rows':'',
       'mask_binary_counts':'','source_annotation_rows':stage_row.get('source_rows',''),
       'saved_stage_status':stage_row.get('status',''),
       'saved_epoch_count':'','edf_channel_count':'',
       'derivation_source_channels':'','mask_row_delta_vs_annotation':'',
       'saved_rows_outside_mask_range':'','mask_mapping_status':'',
       'source_evidence_errors':'','other_mat_candidates':'',
       'source_pick_match_notes':'','mask_applied':'NO','scientific_certified':'NO'}
    errors=[]; warnings=[]
    r['other_mat_candidates']=' | '.join(str(p) for p in others[:10])
    if not group['mask'] and len(promoted)>1:warnings.append('AMBIGUOUS_ALTERNATE_ARTIFACT_MASKS')
    if len(edfs)!=1:errors.append('EDF_PAIRING_COUNT_'+str(len(edfs)))
    if len(txts)!=1:errors.append('TXT_PAIRING_COUNT_'+str(len(txts)))
    # Missing or ambiguous OPTIONAL artifact evidence is a source-coverage issue,
    # not proof that the EDF/TXT labels or cached EEG are corrupt.
    if len(mats)!=1:
        warnings.append('OPTIONAL_ARTIFACT_MASK_COUNT_'+str(len(mats)))
    if not mats and others:warnings.append('OTHER_MAT_FILES_PRESENT')
    if len(mats)==1:
        m=mats[0]
        r['mask_path']=str(m)
        r['mask_filename_pattern']='ARTNDXN' if 'artndxn' in m.name.lower() else 'ARTNDX'
        try:
            md=read_mat_matrix(m)
            r['mask_format']=md['format'];r['mask_variable']=md['variable']
            r['mask_original_shape']='x'.join(map(str,md['original_shape']))
            r['mask_channel_axis']='MAT_FIRST_AXIS' if md['transpose'] else 'MAT_SECOND_AXIS'
            r['mask_epoch_rows']=int(md['matrix'].shape[0])
            r['mask_binary_counts']=json.dumps(md['counts'])
            errors.extend(md['errors'])
            if r['source_annotation_rows'] not in ('',None):
                delta=int(r['source_annotation_rows'])-r['mask_epoch_rows']
                r['mask_row_delta_vs_annotation']=delta
                if delta:warnings.append('MASK_ANNOTATION_ROW_DIFFERENCE_'+str(delta))
            else:warnings.append('SOURCE_ANNOTATION_ROW_COUNT_NOT_VERIFIED')
        except Exception as exc:
            errors.append('MASK_READ_ERROR:'+type(exc).__name__+':'+str(exc)[:180])
    if len(edfs)==1:
        try:
            labels=edf_labels(edfs[0]);duration=edf_duration_metadata(edfs[0])
            r['edf_total_duration_seconds']=duration['duration_seconds']
            r['edf_complete_30s_epochs']=duration['complete_30s_epochs']
            if r['mask_epoch_rows']!='' and duration['complete_30s_epochs']!='':
                r['mask_minus_edf_complete_epochs']=r['mask_epoch_rows']-int(duration['complete_30s_epochs'])
            r['edf_channel_count']=len(labels)
            saved=saved_metadata(root/'data/processed/external_paper2_reprocessed/ANPHY',subject,labels)
            r['source_pick_match_notes']=';'.join(saved['pick_notes'])
            warnings.extend(saved['pick_notes'])
            r['saved_epoch_count']=saved['saved_stage_rows']
            if saved['error']:errors.append(saved['error'])
            derived=[]
            for deriv in saved['derivations']:
                terms=[]
                for t in deriv['terms']:
                    ix=t['edf_zero_based_index'];name=labels[ix]
                    terms.append(f"{t['coefficient']:+g}*{name}[{ix}]")
                    if ix>=83:warnings.append('DERIVATION_USES_CHANNEL_OUTSIDE_FIRST83')
                derived.append(deriv['target']+'='+','.join(terms))
            r['derivation_source_channels']=' | '.join(derived)
            if r['mask_epoch_rows']!='':
                r['saved_rows_outside_mask_range']='NOT_COMPARABLE_SOURCE_LINE_INDICES'
                if r['mask_row_delta_vs_annotation'] not in ('',0):
                    warnings.append('MASK_ROW_OFFSET_UNKNOWN_DO_NOT_INFER_TIME_SHIFT')
        except Exception as exc:
            errors.append('EDF_OR_NPZ_READ_ERROR:'+type(exc).__name__+':'+str(exc)[:180])
    r['mask_mapping_status']=('SOURCE_EVIDENCE_ERROR' if errors else
            'OPTIONAL_MASK_NOT_AVAILABLE' if not mats else
            'MASK_AMBIGUOUS_NOT_APPLIED' if len(mats)>1 else
            'EVIDENCE_PRESENT_REQUIRES_ROW_CHANNEL_VERIFICATION' if warnings else
            'EVIDENCE_PRESENT_MAPPING_NOT_YET_CERTIFIED')
    r['source_evidence_errors']=';'.join(dict.fromkeys(errors+warnings))
    mat_inventory=[{'subject':subject,**item} for item in probed]
    return r,mat_inventory,errors,warnings


def richsleep_workbook(zf:zipfile.ZipFile,subject:str):
    from openpyxl import load_workbook
    member=f'xndata/{subject}-ann.xlsx'
    matches=[name for name in zf.namelist() if name.casefold()==member.casefold()]
    if len(matches)!=1:raise ValueError('Expected one RichSleep annotation workbook: '+member)
    wb=load_workbook(BytesIO(zf.read(matches[0])),read_only=True,data_only=True)
    rows=[]
    try:
        for source_row,values in enumerate(wb.active.iter_rows(values_only=True)):
            col=1 if subject=='xn001' else 0
            val=values[col] if len(values)>col else None
            if val is None or not str(val).strip():continue
            token=str(val).strip().upper()
            if token.endswith('.0') and token[:-2].isdigit():token=token[:-2]
            if subject=='xn001' and token=='SLEEP' and not rows:continue
            mapping=({'W':0,'WAKE':0,'1':1,'N1':1,'2':2,'N2':2,'3':3,'N3':3,'R':4,'REM':4}
                    if subject=='xn001' else {str(i):i for i in range(5)})
            rows.append({'index':source_row,'ordinal':len(rows),'onset':len(rows)*30.0,
                         'stage':mapping.get(token),'token':token})
    finally:wb.close()
    return rows


def compare_richsleep(saved:dict,zf:zipfile.ZipFile,subject:str):
    source=richsleep_workbook(zf,subject)
    byidx={r['index']:r for r in source}
    errors=[]
    info={'source_rows':len(source),'cached_rows':saved['epochs'],
          'matched':0,'missing_source':0,'stage_difference':0,'onset_difference':0,
          'ambiguous_in_source':0,'ambiguous_excluded':0,'ambiguous_saved':0,'ambiguous_examples':''}
    cache_idx=set(int(i) for i in saved['idx'])
    ambiguous=[r for r in source if r['stage'] is None]
    info['ambiguous_in_source']=len(ambiguous)
    info['ambiguous_excluded']=sum(r['index'] not in cache_idx for r in ambiguous)
    info['ambiguous_saved']=sum(r['index'] in cache_idx for r in ambiguous)
    info['ambiguous_examples']=json.dumps([[r['index']+1,r['token']] for r in ambiguous[:8]])
    for i,y,onset in zip(saved['idx'],saved['y'],saved['onsets']):
        r=byidx.get(int(i))
        if r is None:info['missing_source']+=1
        elif r['stage'] is None or int(y)!=r['stage']:info['stage_difference']+=1
        elif abs(float(onset)-r['onset'])>1e-3:info['onset_difference']+=1
        else:info['matched']+=1
    for key in ('missing_source','stage_difference','onset_difference','ambiguous_saved'):
        if info[key]:errors.append('RICHSLEEP_'+key.upper()+':'+str(info[key]))
    return info,errors


def index_qc(rows):
    by=defaultdict(list)
    for row in rows:
        if row.get('file'):
            by[Path(row['file']).name.casefold()].append(row)
    return by


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--all',action='store_true',help='Audit all six cohorts (default)')
    group.add_argument('--datasets',nargs='+',choices=COHORTS,help='Audit only selected cohorts')
    ap.add_argument('--preflight',action='store_true',help='List available files without writing anything')
    args=ap.parse_args();root=args.project_root.resolve()
    wanted=tuple(args.datasets or COHORTS)
    base=root/'outputs/second_paper/external_preprocessing'
    proc=root/'data/processed/external_paper2_reprocessed'
    qc=base/'preprocessing_qc/npz_qc_manifest.csv'
    qs=base/'preprocessing_qc/qc_summary.json'
    pre=base/'preprocessing/preprocessing_report.csv'
    raw_anphy=root/'data/raw/external/ANPHY'
    rich=root/'data/external/RichSleep/RichSleep_download.bin'
    anphy_sources=anphy_file_index(root)
    if args.preflight:
        for label,path in [('NPZ directory',proc),('QC manifest',qc),('QC summary',qs),
                           ('Preprocess report',pre),('RichSleep ZIP',rich)]:
            print(f'{label:<21}', 'FOUND' if path.exists() else 'MISSING',path)
        pairs=sum(len(group['edf'])==1 and len(group['txt'])==1
                  for group in anphy_sources.values())
        masks=sum(bool(group['mask'] or group['other_mat'])
                  for group in anphy_sources.values())
        status=(f'FOUND ({pairs} EDF/TXT pairs; {masks} mask files)'
                if pairs else 'MISSING')
        print(f'{"ANPHY source":<21}',status,raw_anphy)
        return 0
    required=[proc,qc,pre]
    absent=[str(path) for path in required if not path.exists()]
    if absent:
        print('ERROR: Missing Step 10 outputs:', '; '.join(absent),file=sys.stderr);return 2
    qcr=csv_read(qc); pr=csv_read(pre)
    qc_index=index_qc(qcr); prep_index=defaultdict(list)
    # Preprocessing report uses `output` not `file`.
    for row in pr:
        if row.get('output'):prep_index[Path(row['output']).name.casefold()].append(row)
    qc_full=None
    if qs.is_file():
        try:qc_full=json.loads(qs.read_text(encoding='utf-8')).get('full_scan')
        except (OSError,ValueError):pass
    source_anphy=anphy_sources if 'ANPHY' in wanted else {}
    archive=zipfile.ZipFile(rich) if 'RichSleep' in wanted and rich.is_file() else None
    results=[];anphy_stage=[];anphy_masks=[];anphy_alternate=[];rich_rows=[];issues=Counter();actions=set();ignored=[]
    try:
        for ds in wanted:
            if not (proc/ds).is_dir():
                actions.add('Missing processed cohort directory: '+ds)
                continue
            for file in sorted((proc/ds).glob('*.npz')):
                c=qc_index.get(file.name.casefold(),[])
                p=prep_index.get(file.name.casefold(),[])
                prep=p[0] if len(p)==1 else {}
                subject=npz_subject(ds,file,prep)
                errors=[];blockers=[];details=[]
                anphy_stage_status='';anphy_mask_status=''
                if len(c)!=1 or c[0].get('status')!='QC_PASS_PROVISIONAL':
                    errors.append('QC_PASS_REPORT_MISSING_OR_AMBIGUOUS')
                if len(p)!=1:
                    errors.append('PREPROCESSING_PROVENANCE_MISSING_OR_AMBIGUOUS')
                saved=None
                try:
                    saved=validate_npz(file,ds)
                    errors.extend(saved['error_list'])
                    if ds=='ANPHY':
                        group=source_anphy.get(subject,{'edf':[],'txt':[],'mask':[],'other_mat':[]})
                        with staged_anphy_group(group,subject) as local_group:
                            stage,diagnoses,notes=compare_anphy(saved,local_group,subject)
                            mask,alternates,mask_errors,mask_warnings=review_anphy_mask(
                                root,subject,stage,local_group)
                        anphy_stage_status=stage['status']
                        anphy_mask_status=mask['mask_mapping_status']
                        anphy_stage.append(stage)
                        anphy_masks.append(mask);anphy_alternate.extend(alternates)
                        errors.extend(diagnoses);details.extend(notes)
                        errors.extend('ANPHY_MASK_'+item for item in mask_errors)
                        details.extend('ANPHY_MASK_WARNING:'+item for item in mask_warnings)
                        blockers.extend(('ANPHY_ARTNDXN_CHANNEL_ORDER_AND_ROW_ALIGNMENT_UNVERIFIED',
                                         'ANPHY_0_BIT_CONFLATES_ARTIFACT_AND_OUTSIDE_STAGE',
                                         'ANPHY_L_N_A_NOT_RELABELED',
                                         'ANPHY_TP9_TP10_REFERENCE_REQUIRES_PROVIDER_CONFIRMATION'))
                    if ds=='RichSleep':
                        if archive is None:
                            errors.append('RICHSLEEP_SOURCE_ARCHIVE_NOT_FOUND')
                        else:
                            info,mistakes=compare_richsleep(saved,archive,subject)
                            rich_rows.append({'subject':subject,**info})
                            errors.extend(mistakes)
                        blockers.extend(('RICHSLEEP_NUMERIC_STAGE_MAPPING_SOURCE_PROOF_REQUIRED',
                                         'RICHSLEEP_ANNOTATION_START_VS_EDF_UNVERIFIED'))
                    if ds=='EESM23':blockers.append('EESM23_BIDS_PROVENANCE_AND_EXCLUDED_SOURCE_SESSIONS_MANUAL_REVIEW')
                    if ds=='EESM17':blockers.append('EESM17_CZ_TO_MASTOID_REFERENCE_PROOF_REQUIRED')
                    if ds=='Surrey':blockers.append('SURREY_STAGE_CODEBOOK_AND_SOURCE_MASTOID_REFERENCE_PROOF_REQUIRED')
                    if ds=='ISRUC_III':blockers.append('ISRUC_SOURCE_SCORE_ORIGIN_AND_REFERENCE_PROOF_REQUIRED')
                    if saved['reference_mode'] != 'DIRECT_CROSS_MASTOID':
                        blockers.append('REFERENCE_DERIVATION_PROVIDER_VERIFICATION_REQUIRED')
                    if qc_full is not True:
                        blockers.append('FULL_QC_SCAN_FLAG_NOT_TRUE_RERUN_STEP10_QC_ONLY')
                except Exception as exc:
                    errors.append('SOURCE_OR_NPZ_READ_ERROR:'+type(exc).__name__+':'+str(exc)[:155])
                results.append({'dataset':ds,'subject':subject,'file':str(file),
                                'scored_epochs':saved['epochs'] if saved else 0,
                                'signal_qc_epochs':saved['source_signal_qc_epochs'] if saved else 0,
                                'status':'SOURCE_OR_TECHNICAL_ERROR' if errors else 'PROVISIONAL_SOURCE_REVIEW',
                                'technical_or_source_errors':';'.join(dict.fromkeys(errors)),
                                'scientific_blockers':';'.join(dict.fromkeys(blockers)),
                                'notes':';'.join(dict.fromkeys(details)),
                                'reference_mode':saved['reference_mode'] if saved else '',
                                'anphy_stage_status':anphy_stage_status,
                                'anphy_mask_status':anphy_mask_status,
                                'richsleep_source_matches':rich_rows[-1]['matched'] if ds=='RichSleep' and rich_rows else ''})
                for item in errors:issues[item.split(':')[0]]+=1
                actions.update(blockers)
        ignored=[r for r in pr if r.get('dataset') in wanted and r.get('status') not in ('PROVISIONAL_CREATED','EXISTS_SKIPPED')]
    finally:
        if archive is not None:archive.close()
    out=base/'scientific_review/combined_step11'
    out.mkdir(parents=True,exist_ok=True)
    csv_write(out/'recording_scientific_review.csv',results,
              ['dataset','subject','file','scored_epochs','signal_qc_epochs','status',
               'technical_or_source_errors','scientific_blockers','reference_mode','notes',
               'anphy_stage_status','anphy_mask_status','richsleep_source_matches'])
    dataset_rows=[]
    for ds in wanted:
        rr=[r for r in results if r['dataset']==ds]
        dataset_rows.append({'dataset':ds,'npz':len(rr),'participants':len({r['subject'] for r in rr}),
                             'scored_epochs':sum(r['scored_epochs'] for r in rr),
                             'technical_or_source_errors':sum(bool(r['technical_or_source_errors']) for r in rr),
                             'excluded_sessions':sum(r['dataset']==ds for r in ignored)})
    csv_write(out/'dataset_scientific_review.csv',dataset_rows,
              ['dataset','npz','participants','scored_epochs','technical_or_source_errors','excluded_sessions'])
    csv_write(out/'anphy_stage_resolution.csv',anphy_stage,
              ['subject','source_txt','source_rows','source_five_class_rows','excluded_non_five_class',
               'non_five_tokens','overlap_rows','scored_epochs','exact_stage_onset_matches',
               'source_missing','wrong_stage','wrong_onset','unscored_in_cache','overlap_in_cache',
               'epctl08_index_provisional','status'])
    if 'ANPHY' in wanted:
        mask_cols=list(anphy_masks[0].keys()) if anphy_masks else ['subject','mask_mapping_status']
        csv_write(out/'anphy_mask_validation.csv',anphy_masks,mask_cols)
        # Preserve a compact, backward-compatible mask evidence report as well.
        compatibility=[]
        for row in anphy_masks:
            counts=json.loads(row['mask_binary_counts'] or '{}')
            compatibility.append({'subject':row['subject'],'edf':'','txt':'',
                'mat':row['mask_path'],'mask_shape':row['mask_original_shape'],
                'mask_orientation':row['mask_channel_axis'],'mask_rows':row['mask_epoch_rows'],
                'annotation_rows':row['source_annotation_rows'],
                'row_delta':row['mask_row_delta_vs_annotation'],
                'mask_zero_count':counts.get('0',''),'mask_one_count':counts.get('1',''),
                'mask_other_values':json.dumps({k:v for k,v in counts.items() if k not in ('0','1')}),
                'channels_edf_count':row['edf_channel_count'],
                'edf_first83_six_channel_positions':'SEE_ANPHY_MASK_VALIDATION',
                'selected_raw_edf_channels':row['derivation_source_channels'],
                'mask_source_semantics':'0=artifact OR outside stage; 1=clean AND within stage',
                'mask_applied':'NO','mask_status':row['mask_mapping_status']})
        csv_write(out/'anphy_mask_evidence.csv',compatibility,
                  ['subject','edf','txt','mat','mask_shape','mask_orientation','mask_rows',
                   'annotation_rows','row_delta','mask_zero_count','mask_one_count',
                   'mask_other_values','channels_edf_count','edf_first83_six_channel_positions',
                   'selected_raw_edf_channels','mask_source_semantics','mask_applied','mask_status'])
        csv_write(out/'alternate_mat_inventory.csv',
                  [{'subject':a['subject'],'path':a['path'],'format':a['format'],
                    'variables':' | '.join(a['variables']),'mask_variable':a['mask_variable'],
                    'candidate':a['candidate'],'problem':a['problem']} for a in anphy_alternate],
                  ['subject','path','format','variables','mask_variable','candidate','problem'])
    csv_write(out/'richsleep_source_comparison.csv',rich_rows,
              ['subject','source_rows','cached_rows','matched','missing_source','stage_difference',
               'onset_difference','ambiguous_in_source','ambiguous_excluded','ambiguous_saved',
               'ambiguous_examples'])
    csv_write(out/'unprocessed_recordings.csv',ignored,
              ['dataset','subject','recording','status','excluded','error','resolution_action'])
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),
             'step':11,'function':'COMBINED_GATE_SOURCE_AND_ANPHY_MASK_REVIEW',
             'dataset_summary':dataset_rows,'total_saved_npz':len(results),
             'total_saved_scored_epochs':sum(r['scored_epochs'] for r in results),
             'full_technical_qc_last_report':qc_full,
             'technical_or_source_error_recordings':sum(bool(r['technical_or_source_errors']) for r in results),
             'issue_counts':dict(issues),
             'anphy_id_normalization':'EPCTLxx-20YY maps to EPCTLxx only for source evidence matching',
             'anphy_mask_bit_definition':'0=artifact OR outside stage of interest; 1=artifact-free AND in stage of interest',
             'anphy_mask_applied':False,
             'anphy_mask_evidence_subjects':len(anphy_masks),
             'anphy_mask_status_counts':dict(Counter(r['mask_mapping_status'] for r in anphy_masks)),
             'anphy_mask_source_errors':sum(r['mask_mapping_status']=='SOURCE_EVIDENCE_ERROR' for r in anphy_masks),
             'anphy_mask_nonzero_annotation_row_delta':sum(r['mask_row_delta_vs_annotation'] not in ('',0) for r in anphy_masks),
             'sleep_stage_labels_rewritten':False,
             'scientific_certifications':0,
             'external_model_evaluation_authorized':False,
             'source_guide':ANPHY_PAPER,
             'raw_eeg_and_saved_npz_modified':False,
             'review_version':'evidence_first_v2',
             'hard_error_policy':'EDF/TXT stage mismatch, NPZ invalidity, bad signal/QC provenance or unreadable selected source',
             'optional_artifact_mask_policy':'missing mask is NOT a hard data error; mask not applied without row/channel/stage mapping',
             'provisional_evaluation_permitted':True,
             'primary_scientific_certification_requires_separate_source_evidence':True} 
    # A stable, machine-readable evidence register. Source quotations are NOT
    # inferred from metrics. These rows are known public documentation vs remaining
    # source-specific unresolved questions, not automatically signed certificates.
    dataset_references = {
      'ANPHY': ['https://doi.org/10.1038/s41597-024-03722-1',
                'https://pmc.ncbi.nlm.nih.gov/articles/PMC13550440/'],
      'RichSleep': ['https://doi.org/10.17632/35dp3db8yj.1'],
      'EESM17': ['https://openneuro.org/datasets/ds004348'],
      'Surrey': ['https://openneuro.org/datasets/ds005207'],
      'EESM23': ['https://openneuro.org/datasets/ds005178'],
      'ISRUC_III': ['https://www.nemar.org/dataset/nm000111']
    }
    evidence=[]
    for d in dataset_rows:
        ds=d['dataset']
        unresolved=sorted({x for r in results if r['dataset']==ds
                           for x in r['scientific_blockers'].split(';') if x})
        evidence.append({
           'dataset':ds,'recordings':d['npz'],
           'technical_errors':d['technical_or_source_errors'],
           'technical_status':('FAILED' if d['technical_or_source_errors'] else
                               'PASS_SAVED_NPZ_AND_SOURCE_CHECKS'),
           'scientific_status':'PROVISIONAL_SOURCE_DECISIONS_PENDING',
           'unresolved_decisions':'; '.join(unresolved),
           'publisher_or_documentation_urls':' | '.join(dataset_references.get(ds,[])),
           'note':'URL is a reading source, not evidence that the specific cached channel derivation or scoring alignment was independently verified'
        })
    csv_write(out/'source_evidence_register.csv',evidence,
         ['dataset','recordings','technical_errors','technical_status',
          'scientific_status','unresolved_decisions','publisher_or_documentation_urls','note'])
    # Tracked exclusions are not retroactively converted into positive certifications.
    csv_write(out/'scientific_decision_queue.csv',
         [{'dataset':r['dataset'],'subject':r['subject'],'recording_file':r['file'],
           'severity':'HARD_ERROR' if r['technical_or_source_errors'] else 'SOURCE_REVIEW',
           'technical_errors':r['technical_or_source_errors'],
           'unresolved_scientific_issues':r['scientific_blockers'],
           'recommended_action':('CORRECT_OR_EXCLUDE' if r['technical_or_source_errors'] else
                                 'OBTAIN_SOURCE_EVIDENCE_OR_LABEL_EXPLORATORY'),
           'scientific_certified':'NO'} for r in results],
         ['dataset','subject','recording_file','severity','technical_errors',
          'unresolved_scientific_issues','recommended_action','scientific_certified'])
    summary['source_evidence_register']='source_evidence_register.csv'
    summary['scientific_decision_queue']='scientific_decision_queue.csv'
    summary['technical_validation_recordings']=sum(not r['technical_or_source_errors'] for r in results)
    summary['research_decisions_outstanding']=sum(bool(r['scientific_blockers']) for r in results)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    with (out/'actions_required.txt').open('w',encoding='utf-8') as fh:
        fh.write('STEP 11 — COMBINED SCIENTIFIC REVIEW / ANPHY MASK EVIDENCE\n')
        fh.write(f"Recorded NPZ: {len(results)}; scored epochs: {summary['total_saved_scored_epochs']}; source/technical errors: {summary['technical_or_source_error_recordings']}\n")
        fh.write('Scientific certifications: ZERO; exploratory model evaluation only; no primary-result certification.\n')
        fh.write('Missing optional ANPHY artndx files are source-coverage warnings, not by themselves corrupt EEG/labels.\n\n')
        for r in results:
            if r['technical_or_source_errors']:
                fh.write(f"- CHECK {r['dataset']} {r['subject']}: {r['technical_or_source_errors']}\n")
        fh.write('\nSCIENTIFIC DECISIONS REQUIRED:\n')
        for line in sorted(actions):fh.write('- '+line+'\n')
        fh.write('\nANPHY mask evidence: 29 source matrices expected; status and channel picks in anphy_mask_validation.csv.\n')
        fh.write('ANPHY masks: Do not auto-discard 0 flags; the source says 0 can indicate either artifact or out-of-interest-stage. Confirm exact matrix channel order, stage of interest, and row-to-onset map before proposing any mask-derived exclusion.\n')
        fh.write('ANPHY unknown L, N, A labels remain unscored; codebook meanings not inferred. Verify EPCTL08 epoch-index convention.\n')
        fh.write('RichSleep: TXT or XLSX stage agreement alone cannot certify 0..4 codebook or EDF/scoring clock.\n')
        fh.write('LOSO CORAL must use all label-free signal-QC epochs from OTHER target participants.\n')
        fh.write('No source EEG, NPZ, annotations, or model checkpoints were modified.\n')
    print('\n======== STEP 11 COMBINED SCIENTIFIC REVIEW ========')
    for d in dataset_rows:
        print(f"{d['dataset']:<11} NPZ={d['npz']:>3} people={d['participants']:>2} "
              f"scored={d['scored_epochs']:>6} errors={d['technical_or_source_errors']} exclusions={d['excluded_sessions']}")
    print('Total:',len(results),'recordings,',summary['total_saved_scored_epochs'],'saved epochs')
    print('Full technical QC:',qc_full)
    print('ANPHY saved stage verification:',dict(Counter(r['status'] for r in anphy_stage)))
    print('ANPHY mask evidence:',dict(Counter(r['mask_mapping_status'] for r in anphy_masks)))
    print('ANPHY source mask files found:',sum(bool(r['mask_path']) for r in anphy_masks),'/',len(anphy_masks))
    print('ANPHY annotation/mask row differences:',sum(r['mask_row_delta_vs_annotation'] not in ('',0) for r in anphy_masks))
    print('ANPHY mask data applied: NO (unverified row/channel/stage-of-interest semantics)')
    print('Scientific certifications: ZERO (provisional results only)')
    print('Saved:',out)
    return 2 if summary['technical_or_source_error_recordings'] else 0


if __name__=='__main__':
    raise SystemExit(main())
