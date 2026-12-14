#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""BOAS EEG Paper 2 Step 10: full external source reprocessing + QC + review.

Self-contained replacement for earlier scripts 10_external_preprocessing.py,
11_validate_external_preprocessing.py, 12_scientific_eligibility.py.
Requires outputs/external_validation/unified_eligibility/preprocessing_candidates.csv.
Build it with scripts/09_external_protocol_audit.py --build-candidates before
running preprocessing. Step 9 pairs local sources but does not certify eligibility.

Typical usage (PowerShell, from D:/BOAS_EEG):
    python scripts\10_external_preprocess.py --plan
    python scripts\10_external_preprocess.py --all
    python scripts\10_external_preprocess.py --qc-only  # after preprocessing has created NPZ files
    python scripts\10_external_preprocess.py --all --quick-qc

By default this runs all three phases: (1) six-dataset preprocessing with
idempotent NPZ outputs, (2) full technical QC of saved NPZ, and (3) scientific
review evidence. Existing NPZ files are never overwritten. Original EDF,
ZIP, annotation, and artifact files are read-only.

There are known unresolved scientific issues: RichSleep numeric 0–4 mapping
and zero-onset assumption; EESM23 BIDS recording-relative scoring onsets; Surrey reference
and codebook; ANPHY L convention and *unapplied* MAT artifact mask; EEG reference
comparability with BOAS. Surrey PSG uses source-confirmed cross-mastoid references.
EEGLAB SET input is supported for EESM17 and EESM23; RichSleep XLSX annotations
require openpyxl, and ANPHY mask inspection requires h5py.
EESM23 uses ONLY canonical BIDS PSG sources and same-session BIDS scoring;
original sourcedata ID numbers are NOT treated as equivalent to BIDS IDs.
EESM23 checks all 10 subjects x 2 source-scored PSG nights regardless of Step 9;
metadata-only --eesm23-inventory reports absent local sources/annotations. NEMAR
lists sub-006/ses-002 PSG as unreadable, so check actual source quality before use.
Ear-only nights are excluded. The original BIDS EEGLAB SET PSG is preferred;
source EDFs under sourcedata/ are not used without a source-verified crosswalk. EESM23 SET PSG
may contain genuine missing sensor samples (NaN/Inf): retain only 30-second
epochs with finite six-channel EEG and finite 12-second filter context,
filtering those epochs separately so no IIR filter crosses a missing-data gap.
BIDS scoring onsets are recorded relative to recording start (confirmed by
original task-sleep_acq-scoring_events.json); NO first-onset subtraction.
Use --eesm23-timing-audit to inspect onsets, durations, and superseded NPZ.
Never zero-fill or silently interpolate missing samples. Sessions yielding
zero valid six-channel epochs are explicitly excluded as source-quality cases,
not counted as preprocessing-code failures; retain the exclusion counts.
Overlapping ANPHY TXT intervals are quarantined with original indices.
Exception: EPCTL08 - update.txt is recognized ONLY if its entire second column
is 1..N with 30-second durations; the apparent epoch indices are converted to
(n-1)*30 seconds and checked against EDF duration. This is PROVISIONAL, not
an officially verified EPCTL08 annotation convention.
In ANPHY, HDF5 artndxn often differs by one row
from scoring, and the channel-column order is unverified; mask flags MUST NOT
be applied until alignment is independently established. QC_PASS_PROVISIONAL
is NOT scientific clearance.
"""
from __future__ import annotations
import sys
from pathlib import Path
from contextlib import contextmanager



# === PART A: SIX-DATASET PREPROCESSING ===
import argparse


from collections import Counter, defaultdict


import csv


from contextlib import contextmanager


from io import BytesIO


import shutil


import zipfile


from fractions import Fraction


import json


import math


import os


from pathlib import Path, PurePosixPath


import re


import tempfile


from datetime import datetime, timezone


import numpy as np


DATASETS = ('EESM17','Surrey','EESM23','ISRUC_III','ANPHY','RichSleep')


CHANNELS = ('F3','F4','C3','C4','O1','O2')


STAGES = {'W':0,'WAKE':0,'N1':1,'N2':2,'N3':3,'R':4,'REM':4}


RICHSLEEP_NUMERIC = {'0':0,'1':1,'2':2,'3':3,'4':4}


SOURCE_NUMERIC = {'1':0,'2':4,'3':1,'4':2,'5':3}


SFREQ=128


N_SAMPLES=3840


EPOCH_SEC=30.


CHUNK_SECONDS=300.


PAD_SECONDS=12.
TEMP_EXTRACTION_RESERVE_BYTES=25*1024**3


def safe_rel(base:Path, rel:str)->Path:
    s=str(rel).replace('\\','/')
    parts=PurePosixPath(s).parts
    if not parts or s.startswith('/') or re.match(r'^[A-Za-z]:',s) or any(x in ('.','..') for x in parts):
        raise ValueError('Invalid relative path: '+s)
    return base.joinpath(*parts)


def read_manifest(path:Path):
    if not path.is_file():
        raise FileNotFoundError(
            'Missing Step 9 preprocessing candidate manifest: '+str(path)+
            '\nRun scripts/09_external_protocol_audit.py --build-candidates first.')
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def normpos(s):
    s=re.sub(r'(?i)^EEG\s*[-_]?\s*','',str(s).strip())
    for pos in CHANNELS:
        if re.match(r'(?i)^'+pos+r'(?=$|[\s._:-])',s):
            return pos
    return None


# Surrey's original PSG convention uses cross-mastoid derivations; A1/M1 and
# A2/M2 are alternate labels for the left/right mastoid references. This
# priority applies ONLY to Surrey PSG recordings (not cEEGrid derivatives).
# If multiple equally suitable signals remain, fail closed rather than choose
# an arbitrary channel. Preserve the actual EDF names in each output NPZ.
SURREY_CROSS_MASTOID = {'F3':'A2', 'C3':'A2', 'O1':'A2',
                         'F4':'A1', 'C4':'A1', 'O2':'A1'}


def channel_reference(name, position):
    token=re.sub(r'(?i)^EEG\s*[-_]?\s*','',str(name).strip())
    if not re.match(r'(?i)^'+re.escape(position)+r'(?=$|[\s._:-])',token):
        return None
    after=token[len(position):].strip()
    match=re.fullmatch(r'[:_\-]\s*([AM][12])\s*',after,re.I)
    return match.group(1).upper() if match else None


def match_channels(raw_names, dataset=None):
    found={p:[] for p in CHANNELS}
    for name in raw_names:
        pos=normpos(name)
        if pos:found[pos].append(name)
    missing=[p for p,v in found.items() if not v]
    if missing:
        raise ValueError('Channel matching missing='+str(missing)+
                         ' candidates='+str(found))
    chosen=[]
    ambiguity={}
    for position in CHANNELS:
        candidates=found[position]
        if len(candidates)==1:
            chosen.append(candidates[0]);continue
        if dataset=='Surrey':
            preferred=SURREY_CROSS_MASTOID[position]
            matches=[]
            for candidate in candidates:
                ref=channel_reference(candidate,position)
                # Normalize M1 to A1, M2 to A2, never A1 to A2.
                if ref and ref.replace('M','A')==preferred:
                    matches.append(candidate)
            if len(matches)==1:
                chosen.append(matches[0]);continue
            ambiguity[position]={'all':candidates,'cross_mastoid':matches}
        else:
            ambiguity[position]=candidates
    if ambiguity:
        raise ValueError('Unresolved reference/channel ambiguity: '+str(ambiguity))
    if len(set(chosen))!=6:
        raise ValueError('Six unique channels could not be selected')
    return chosen


def parse_tsv(path:Path, dataset:str):
    labels=[]
    with path.open(newline='',encoding='utf-8-sig',errors='replace') as f:
        rr=csv.DictReader((line for line in f if line.strip()), delimiter='\t')
        if rr.fieldnames is None or 'onset' not in rr.fieldnames:raise ValueError('Missing onset column')
        for i,r in enumerate(rr):
            try: onset=float(r['onset']);dur=float(r.get('duration','30') or 30)
            except (TypeError,ValueError):continue
            token=(r.get('staging') if dataset in ('EESM17','Surrey') else
                r.get('scoring') if dataset=='EESM23' else r.get('trial_type'))
            token=str(token or '').strip()
            if dataset in ('EESM17','Surrey'):
                code=SOURCE_NUMERIC.get(token)
                # Impulse events at exact 30-s spacing convey 30-s stage intervals.
                if abs(dur)<0.01:dur=30.
            else:
                token=re.sub(r'^Sleep stage\s*','',token,flags=re.I).upper()
                code=STAGES.get(token)
            labels.append((i,onset,dur,code,token))
    return labels


def is_epctl08_updated_annotation(path:Path)->bool:
    """A specific, observed nonstandard ANPHY file; never infer for other subjects."""
    return path.name.strip().casefold() == 'epctl08 - update.txt'


def parse_anphy(path:Path):
    """Read ANPHY stage/onset/duration, retaining each source row index.

    EPCTL08 - update.txt is nonstandard: its onset field is 1,2,...,N
    despite the third field being 30 s. Convert to elapsed seconds ONLY if
    the entire valid file is an exact, 1-based consecutive epoch sequence.
    The inference is dataset-specific and provisional, not source-certified.
    """
    labels=[]
    with path.open(encoding='utf-8-sig',errors='replace') as f:
        for i,line in enumerate(f):
            parts=line.split()
            if len(parts)<3:continue
            try: start=float(parts[1]);dur=float(parts[2])
            except ValueError:continue
            token=parts[0].upper().strip()
            labels.append((i,start,dur,STAGES.get(token),token))
    if is_epctl08_updated_annotation(path):
        if len(labels)<100 or any(
            abs(start-(n+1))>1e-6 or abs(dur-30.)>1e-6
            for n,(_,start,dur,_,_) in enumerate(labels)
        ):
            raise ValueError(
                'EPCTL08 update is not an exact 1-based 30-s epoch-index '
                'sequence; refusing automatic conversion'
            )
        # Original annotations are preserved on disk. Only the in-memory
        # interpretation changes. Index 1 means EDF onset 0 seconds.
        labels=[(i,(start-1.)*30.,dur,stage,token)
                for i,start,dur,stage,token in labels]
    return labels


def clean_anphy_timeline(labels):
    """Exclude *all* ambiguous overlaps without guessing which label is right.

    Sorting rows by their stated onset is safe: original annotation indices stay
    attached to labels. For any 30-second interval that overlaps another,
    BOTH intervals are quarantined. No timestamps or sleep labels are invented.
    Returns (nonoverlapping_labels, diagnostic_rows).
    """
    ordered=sorted(labels, key=lambda x:(x[1],x[0]))
    invalid=set()
    conflicts=[]
    for prior, current in zip(ordered,ordered[1:]):
        # Onsets on the annotation time axis, not EDF start times.
        if (current[1] < prior[1]+prior[2]-0.05):
            invalid.update((prior[0],current[0]))
            conflicts.append({'first_annotation_index':prior[0],
                              'second_annotation_index':current[0],
                              'first_onset':prior[1],
                              'second_onset':current[1],
                              'first_stage':prior[4],
                              'second_stage':current[4],
                              'action':'EXCLUDE_BOTH_AMBIGUOUS_INTERVALS'})
    clean=[r for r in ordered if r[0] not in invalid]
    if not clean:
        raise ValueError('All ANPHY labels are overlapping/ambiguous')
    return clean, conflicts


def exact_eesm23_annotation(root, row):
    """Find scoring only in the *same* participant/session, never another night."""
    base=root/'data/raw/external/EESM23'
    record=PurePosixPath(str(row['recording']).replace('\\','/'))
    subject=next((x for x in record.parts if re.fullmatch(r'sub-\d+',x)),None)
    session=next((x for x in record.parts if re.fullmatch(r'ses-\d+',x)),None)
    if not subject or not session:
        return None
    folder=base/subject/session/'eeg'
    files=list(folder.glob(f'{subject}_{session}_task-sleep_acq-scoring_events.tsv'))
    if len(files)>1:
        raise ValueError('Multiple EESM23 scoring files for '+subject+'/'+session)
    if not files:return None
    return files[0].relative_to(base).as_posix()


def edf_header_target_names(path):
    """Read EDF channel names without loading any signal samples."""
    with path.open('rb') as f:
        hdr=f.read(256)
        if len(hdr)!=256:raise ValueError('EDF header incomplete')
        n=int(hdr[252:256].decode('ascii').strip())
        if not 1<=n<=4096:raise ValueError('EDF channel count out of range')
        raw=f.read(n*16)
        if len(raw)!=n*16:raise ValueError('EDF channel labels incomplete')
    return [raw[i*16:(i+1)*16].decode('latin1').strip() for i in range(n)]


EESM23_EXPECTED_SUBJECTS = tuple(f'sub-{i:03d}' for i in range(1, 11))
EESM23_PSG_SESSIONS = ('ses-001', 'ses-002')


def eesm23_psg_source_candidates(base, subject, session):
    """Find ONLY official BIDS PSG signal files under the same BIDS ID/night.

    Do not look inside sourcedata/ here. Its original participant numbers may
    differ from those in BIDS. Never infer a crosswalk from matching integers.
    """
    folder = base / subject / session / 'eeg'
    if not folder.is_dir():
        return []
    result = []
    for f in folder.iterdir():
        if not f.is_file() or f.suffix.lower() not in ('.set', '.edf'):
            continue
        if re.fullmatch(
            re.escape(subject) + '_' + re.escape(session) +
            r'_task-sleep_acq-PSG(?:_run-\d+)?_eeg\.(?:set|edf)',
            f.name, flags=re.I):
            result.append(f)
    # Prefer official EEGLAB BIDS SET, not a converted/derivative EDF.
    return sorted(result, key=lambda p: (p.suffix.casefold() != '.set', p.name.casefold()))


def eesm23_check_source_channels(path, with_metadata=False):
    """Read BIDS PSG header, channels and duration; no sample payload read."""
    import mne
    if path.suffix.casefold()=='.edf':
        raw=mne.io.read_raw_edf(str(path),preload=False,verbose='ERROR')
    elif path.suffix.casefold()=='.set':
        raw=mne.io.read_raw_eeglab(str(path),preload=False,verbose='ERROR')
    else:
        raise ValueError('Unsupported BIDS PSG source format')
    try:
        names=match_channels(list(raw.ch_names),'EESM23')
        duration=float(raw.n_times)/float(raw.info['sfreq'])
        origin=raw.info.get('meas_date')
        info=dict(duration_sec=duration,sfreq=float(raw.info['sfreq']),
                  eeg_clock_datetime=str(origin) if origin else '',
                  channel_names=' | '.join(names))
        return info if with_metadata else names
    finally:
        raw.close()


def eesm23_scoring_geometry(path):
    """Check 30-s event grid geometry; clock origin remains UNVERIFIED."""
    import csv
    with path.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    events=[]
    for i,row in enumerate(rows):
        try:
            onset=float(row['onset']);duration=float(row['duration'])
        except (KeyError,ValueError,TypeError):
            raise ValueError(f'Invalid scoring time at row {i}')
        if not math.isfinite(onset) or not math.isfinite(duration):
            raise ValueError('Nonfinite scoring time')
        if abs(duration-30)>0.05:
            raise ValueError(f'Non-30-second scoring row {i}')
        events.append((onset,duration))
    if not events:
        raise ValueError('No scoring rows')
    if any(b[0]<a[0]+a[1]-0.05 for a,b in zip(events,events[1:])):
        raise ValueError('Scoring intervals overlap or unsorted')
    first=events[0][0]
    last=max(t+d for t,d in events)
    return dict(scoring_rows=len(rows),first_scoring_onset_sec=first,
                scoring_end_sec=last,scoring_span_sec=last-first)


def eesm23_scoring_time_source(root):
    """Require dataset-origin annotation timing definition before EESM23 writes."""
    sidecar=root/'data/raw/external/EESM23/task-sleep_acq-scoring_events.json'
    if not sidecar.is_file():
        return {'verified':False,'sidecar':str(sidecar),
                'reason':'MISSING_SOURCE_BIDS_SCORING_JSON'}
    try:
        definition=json.loads(sidecar.read_text(encoding='utf-8-sig'))
        desc=str(definition['onset']['Description']).strip().lower()
        units=str(definition['onset'].get('Units','')).strip().lower()
    except (ValueError,KeyError,TypeError,OSError) as exc:
        return {'verified':False,'sidecar':str(sidecar),
                'reason':'INVALID_SOURCE_SCORING_JSON:'+type(exc).__name__}
    valid=('since beginning of recording' in desc and units in ('seconds','second','s'))
    import hashlib
    return {'verified':valid,'sidecar':str(sidecar),'description':desc,
            'units':units,'sha256':hashlib.sha256(sidecar.read_bytes()).hexdigest(),
            'reason':'BIDS_RECORDING_RELATIVE' if valid else 'NONMATCHING_BIDS_ONSET_DEFINITION'}


def eesm23_timing_audit(root):
    """Metadata-only, read-only source-clock audit across 10x2 PSG nights."""
    base=root/'data/raw/external/EESM23'
    out=root/'outputs/second_paper/external_preprocessing/preprocessing'
    out.mkdir(parents=True,exist_ok=True)
    definition=eesm23_scoring_time_source(root)
    sessions=eesm23_session_inventory(root)
    rows=[]
    for rec in sessions:
        sub,ses=rec['subject'],rec['session']
        ann=base/rec['scoring_path']
        src=rec.get('selected_source','')
        duration=rec.get('duration_sec')
        scoring=[]; errors=[]
        if ann.is_file():
            try:scoring=parse_tsv(ann,'EESM23')
            except Exception as exc:errors.append('SCORING_READ:'+type(exc).__name__+':'+str(exc)[:120])
        if not src:errors.append('NO_UNAMBIGUOUS_BIDS_PSG_HEADER')
        if not definition['verified']:errors.append(definition['reason'])
        n_source_inbounds=n_shifted_inbounds=0
        if duration is not None and scoring:
            first_onset=scoring[0][1]
            n_source_inbounds=sum(stage is not None and onset>=-0.005 and onset+30<=duration+0.005
                                   for _,onset,_,stage,_ in scoring)
            n_shifted_inbounds=sum(stage is not None and onset-first_onset>=-0.005 and
                                    onset-first_onset+30<=duration+0.005
                                   for _,onset,_,stage,_ in scoring)
        first=scoring[0][1] if scoring else None
        end=max((onset+30 for _,onset,_,_,_ in scoring),default=None)
        source_delta=round(duration-end,3) if duration is not None and end is not None else None
        shifted_delta=round(duration-(end-first),3) if duration is not None and end is not None else None
        npzdir=root/'data/processed/external_paper2_reprocessed/EESM23'
        candidates=sorted(npzdir.glob(f'{sub}_{ses}_*.npz')) if npzdir.is_dir() else []
        saved_shifts=[];saved_origins=[]
        for f in candidates:
            try:
                with np.load(f,allow_pickle=False) as z:
                    saved_shifts.append(float(np.asarray(z['applied_onset_shift_seconds']).item()))
                    saved_origins.append(str(np.asarray(z['scoring_time_origin']).item())
                                         if 'scoring_time_origin' in z.files else 'LEGACY_UNSPECIFIED')
            except Exception as exc:errors.append('NPZ_READ:'+type(exc).__name__)
        data_ok=bool(definition['verified'] and src and scoring and duration and
                     first is not None and first >=0 and n_source_inbounds>0)
        status=('SOURCE_ONSET_SUPPORTED' if data_ok else 'TIMING_OR_SOURCE_REVIEW_REQUIRED')
        if saved_shifts and (any(abs(x)>1e-6 for x in saved_shifts) or
                              any(x!='BIDS_RECORDING_START' for x in saved_origins)):
            status='OLD_SHIFT_NPZ_REPROCESS_REQUIRED' if data_ok else 'SOURCE_AND_NPZ_REVIEW_REQUIRED'
        rows.append(dict(subject=sub,session=ses,status=status,source_file=src,
              source_duration_sec=duration,first_scoring_onset_sec=first,
              scoring_end_sec=end,raw_source_end_delta_sec=source_delta,
              artificial_shift_end_delta_sec=shifted_delta,
              source_inbounds_five_class_epochs=n_source_inbounds,
              first_onset_subtracted_inbounds_epochs=n_shifted_inbounds,
              npz_count=len(candidates),npz_shifts=' | '.join(map(str,saved_shifts)),
              npz_time_origins=' | '.join(saved_origins),
              source_sidecar_confirmed=definition['verified'],
              errors=';'.join(errors)))
    target=out/'eesm23_scoring_clock_audit.csv'
    with target.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=dict(source_definition=definition,checked_sessions=len(rows),
                 statuses=dict(Counter(r['status'] for r in rows)),
                 conclusion=('BIDS onset is relative to recording start; do not subtract first scoring onset'
                             if definition['verified'] else 'Source sidecar unverified; no automatic reprocessing'),
                 note='Only metadata inspected, no signal samples or NPZ were changed')
    (out/'eesm23_scoring_clock_audit_summary.json').write_text(
        json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('EESM23 source scoring onset:',definition['reason'])
    print('BIDS onset timebase: recording start (no subtraction)' if definition['verified']
          else 'SCORING TIMEBASE NOT VERIFIED: no reprocessing authorized')
    for r in rows:
        print(f"  {r['subject']}/{r['session']} {r['status']} first={r['first_scoring_onset_sec']} "
              f"end_delta={r['raw_source_end_delta_sec']} old_shift={r['npz_shifts']}")
    print('Saved:',target)
    return 0 if definition['verified'] else 3


def _npz_has_bids_origin(path):
    try:
        with np.load(path,allow_pickle=False) as z:
            return set(('source_recording_relative','annotation_relative','bids_subject',
                        'bids_session','annotation_sha256')).issubset(z.files) and \
                   str(np.asarray(z['identity_match_method']).item())=='CANONICAL_BIDS_EXACT_SESSION_PSG' and \
                   'scoring_time_origin' in z.files and \
                   str(np.asarray(z['scoring_time_origin']).item())=='BIDS_RECORDING_START' and \
                   abs(float(np.asarray(z['applied_onset_shift_seconds']).item()))<1e-6
    except Exception:
        return False


def _eesm23_npz_provenance(path, subject, session):
    """An old filename is not sufficient provenance for scientific pairing."""
    try:
        with np.load(path, allow_pickle=False) as z:
            if not {'source_recording_relative','annotation_relative',
                    'bids_subject','bids_session'}.issubset(set(z.files)):
                return 'LEGACY_NO_BIDS_PROVENANCE'
            source=str(np.asarray(z['source_recording_relative']).item()).replace('\\','/')
            ann=str(np.asarray(z['annotation_relative']).item()).replace('\\','/')
            sub=str(np.asarray(z['bids_subject']).item())
            ses=str(np.asarray(z['bids_session']).item())
            prefix=f'{subject}/{session}/eeg/'
            if not source.startswith(prefix) or not ann.startswith(prefix):
                return 'METADATA_SUBJECT_SESSION_MISMATCH'
            if not source.lower().endswith(('_eeg.set','_eeg.edf')):
                return 'METADATA_NON_BIDS_SIGNAL'
            if not ann.lower().endswith('_task-sleep_acq-scoring_events.tsv'):
                return 'METADATA_ANNOTATION_MISMATCH'
            if not (sub==subject and ses==session):
                return 'METADATA_SUBJECT_SESSION_MISMATCH'
            origin=(str(np.asarray(z['scoring_time_origin']).item())
                    if 'scoring_time_origin' in z.files else '')
            shift=float(np.asarray(z['applied_onset_shift_seconds']).item())
            if origin!='BIDS_RECORDING_START' or abs(shift)>1e-6:
                return 'BIDS_TIMING_REPROCESS_REQUIRED'
            return 'BIDS_SOURCE_METADATA_OK'
    except Exception as exc:
        return 'NPZ_METADATA_UNREADABLE_'+type(exc).__name__


def eesm23_session_inventory(root, output=None):
    """Twenty BIDS PSG nights: identity audit without reading full EEG signals.

    Old NPZ files are classified as legacy, never certified by filename alone.
    The presence of a valid BIDS file does not verify scoring clock origin.
    """
    base=root/'data/raw/external/EESM23'
    npzdir=root/'data/processed/external_paper2_reprocessed/EESM23'
    present_npz=list(npzdir.glob('*.npz')) if npzdir.is_dir() else []
    rows=[]
    for subject in EESM23_EXPECTED_SUBJECTS:
        for session in EESM23_PSG_SESSIONS:
            folder=base/subject/session/'eeg'
            scoring=folder/f'{subject}_{session}_task-sleep_acq-scoring_events.tsv'
            source_files=eesm23_psg_source_candidates(base,subject,session)
            preferred=[p for p in source_files if p.suffix.lower()=='.set']
            if not preferred:
                preferred=[p for p in source_files if p.suffix.lower()=='.edf']
            usable=[];errors=[];signal_infos={}
            for path in preferred:
                try:
                    info=eesm23_check_source_channels(path,with_metadata=True)
                    usable.append(path);signal_infos[path]=info
                except Exception as exc:
                    errors.append(f'{path.name}: {type(exc).__name__}: {str(exc)[:145]}')
            timing={};clock_problem=''
            if scoring.is_file():
                try:
                    timing=eesm23_scoring_geometry(scoring)
                except Exception as exc:
                    clock_problem=f'{type(exc).__name__}: {str(exc)[:155]}' 
            # Anchored match, not a loose substring match for source identifiers.
            saved=[f for f in present_npz
                   if f.name.startswith(f'{subject}_{session}_')]
            proof=[_eesm23_npz_provenance(f,subject,session) for f in saved]
            if len(saved)>1:
                status='MULTIPLE_NPZ_QUARANTINE_REQUIRED'
            elif len(saved)==1 and proof[0]=='BIDS_SOURCE_METADATA_OK':
                status='NPZ_WITH_BIDS_PROVENANCE_PROVISIONAL'
            elif len(saved)==1 and proof[0]=='BIDS_TIMING_REPROCESS_REQUIRED':
                status='NPZ_BIDS_TIMING_REPROCESS_REQUIRED'
            elif len(saved)==1:
                status='LEGACY_NPZ_QUARANTINE_REQUIRED'
            elif not scoring.is_file():
                status='MISSING_BIDS_SCORING_TSV'
            elif clock_problem:
                status='INVALID_BIDS_SCORING_GRID'
            elif len(preferred)>1:
                status='AMBIGUOUS_BIDS_PSG_SOURCES'
            elif len(usable)==1:
                status='READY_BIDS_PSG_SOURCE'
            elif source_files:
                status='BIDS_PSG_NO_SIX_CHANNEL_HEADER'
            else:
                status='MISSING_BIDS_PSG_SOURCE'
            selected=(usable[0].relative_to(base).as_posix()
                      if len(usable)==1 and len(preferred)==1 and scoring.is_file() and not clock_problem else '')
            chosen_info=signal_infos.get(usable[0],{}) if len(usable)==1 else {}
            duration=chosen_info.get('duration_sec')
            raw_delta=(round(duration-timing['scoring_end_sec'],3)
                       if duration is not None and timing else '')
            shifted_delta=(round(duration-timing['scoring_span_sec'],3)
                           if duration is not None and timing else '')
            rows.append(dict(subject=subject,session=session,status=status,
                scoring_present=scoring.is_file(),
                scoring_path=scoring.relative_to(base).as_posix(),
                bids_source_count=len(source_files),
                bids_sources=' | '.join(p.relative_to(base).as_posix() for p in source_files),
                usable_source_count=len(usable),selected_source=selected,
                source_errors=' | '.join(errors),scoring_error=clock_problem,
                **{**chosen_info,**timing},raw_end_delta_sec=raw_delta,
                shifted_span_delta_sec=shifted_delta,npz_count=len(saved),
                npz_files=' | '.join(p.name for p in saved),
                npz_provenance=' | '.join(proof),
                identity_decision='CANONICAL_BIDS_TREE_ONLY;ORIGINAL_SOURCE_ID_CROSSWALK_NOT_ASSUMED',
                clock_status='BIDS_ANNOTATION_ONSET_RELATIVE_RECORDING_START_SOURCE_DEFINED',
                note=('PSG source reported problematic in public exports; strict data QC required'
                      if subject=='sub-006' and session=='ses-002' else '')))
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
        dest=output/'eesm23_session_inventory.csv'
        with dest.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print('EESM23 BIDS identity inventory:',dest)
        for sub in EESM23_EXPECTED_SUBJECTS:
            r=[x for x in rows if x['subject']==sub]
            print(' ',sub,' '.join(x['session'][-3:]+':'+x['status'] for x in r))
        bids={x['subject'] for x in rows if x['selected_source']}
        verified={x['subject'] for x in rows if x['status']=='NPZ_WITH_BIDS_PROVENANCE_PROVISIONAL'}
        legacy=sum(x['npz_count'] for x in rows if x['status'] in
                   ('LEGACY_NPZ_QUARANTINE_REQUIRED','MULTIPLE_NPZ_QUARANTINE_REQUIRED'))
        print(f'BIDS PSG availability: {len(bids)}/10 subjects; '
              f'NPZ with BIDS provenance: {len(verified)}/10; '
              f'legacy/ambiguous NPZ requiring quarantine: {legacy}')
    return rows


def discover_scored_eesm23_sources(root, existing_rows, inventory_rows=None):
    """Exhaustive canonical BIDS PSG source selection, independent of Step 9."""
    inventory=(inventory_rows if inventory_rows is not None
               else eesm23_session_inventory(root))
    selected=[]
    for item in inventory:
        src=item['selected_source']
        if not src or not item['scoring_present']:
            continue
        if item['status'] in ('AMBIGUOUS_BIDS_PSG_SOURCES',
                              'MULTIPLE_NPZ_QUARANTINE_REQUIRED'):
            # Multiple NPZ will be quarantined, but signal ambiguity is independent.
            if item['usable_source_count']!=1:
                continue
        selected.append({'dataset':'EESM23','recording':src,
            'subject':item['subject'],'annotation':item['scoring_path'],
            'status':'BIDS_PSG_EXACT_IDENTITY_PAIR_PROVISIONAL',
            'six_positions_detected':'True'})
    return selected


def parse_richsleep_workbook(source, subject):
    """Read XLSX from bytes or path. Zero (numeric 0) is a valid stage code."""
    from openpyxl import load_workbook
    wb=load_workbook(BytesIO(source) if isinstance(source,bytes) else source,
                     read_only=True,data_only=True)
    try:
        labels=[]
        column=1 if subject=='xn001' else 0
        for i,row in enumerate(wb.active.iter_rows(values_only=True)):
            val=row[column] if len(row)>column else None
            if val is None or str(val).strip()=='':
                continue
            token=str(val).strip().upper()
            if token.endswith('.0') and token[:-2].isdigit():token=token[:-2]
            if subject=='xn001':
                # xn001 XLSX has a column heading "SLEEP" in the stage column.
                # This is metadata, never a 30-second scored epoch. Only a
                # LEADING heading may be skipped. Repeated or mid-file headings
                # are rejected to prevent a silent time-grid shift.
                if token=='SLEEP' and not labels:
                    continue
                stage=STAGES.get(token,{'1':1,'2':2,'3':3}.get(token))
                if stage is None:
                    raise ValueError(f'RichSleep xn001 XLSX unexpected stage at row {i+1}: {token!r}')
            else:
                stage=RICHSLEEP_NUMERIC.get(token)  # PROVISIONAL assumption
            labels.append((i,len(labels)*30.,30.,stage,token))
        return labels
    finally:
        wb.close()


def richsleep_zip_member(zf, name):
    matches=[i for i in zf.infolist() if i.filename.lower()==name.lower()]
    if len(matches)!=1:
        raise FileNotFoundError(f'Expected exactly one ZIP member {name}, found {len(matches)}')
    return matches[0]


def extract_zip_member(zf, name, destination):
    normalized=str(name).replace('\\','/')
    member_path=PurePosixPath(normalized)
    if member_path.is_absolute() or any(part in ('','.','..') for part in normalized.split('/')):
        raise ValueError(f'Unsafe archive member path: {name}')
    matches=[info for info in zf.infolist() if info.filename==normalized]
    if len(matches)!=1:
        raise FileNotFoundError(f'Expected exactly one archive member {name}, found {len(matches)}')
    info=matches[0]
    available=shutil.disk_usage(destination).free
    if info.file_size+TEMP_EXTRACTION_RESERVE_BYTES>available:
        raise OSError(
            f'Not enough free space to stage archive member {name} ({info.file_size} bytes) '
            'while preserving the 25 GiB disk reserve')
    target=destination/Path(member_path.name)
    with zf.open(info) as source, target.open('wb') as output:
        shutil.copyfileobj(source,output,length=8*1024*1024)
    if target.stat().st_size!=info.file_size:
        raise IOError(f'Extracted archive member size mismatch: {name}')
    return target


@contextmanager
def recording_sources(root:Path,row:dict,workdir:Path):
    """Yield (EDF path, parsed labels); extract ONLY temporary RichSleep EDF."""
    ds=row['dataset']
    if ds=='ANPHY' and row.get('source_archive'):
        archive=safe_rel(root,row['source_archive'])
        if not archive.is_file():raise FileNotFoundError(str(archive))
        with zipfile.ZipFile(archive,'r') as zf:
            with tempfile.TemporaryDirectory(
                    prefix=f'{row.get("subject","ANPHY")}-',dir=workdir) as tmp:
                staging=Path(tmp)
                edf=extract_zip_member(zf,row['recording'],staging)
                annotation=extract_zip_member(zf,row['annotation'],staging)
                yield edf,get_labels(ds,annotation)
        return
    if ds!='RichSleep':
        edf,ann=locate_sources(root,row,None)
        if not edf.is_file():raise FileNotFoundError(str(edf))
        if not ann.is_file():raise FileNotFoundError(str(ann))
        yield edf,get_labels(ds,ann)
        return
    subject=Path(row['recording']).stem
    if not re.fullmatch(r'xn\d{3}',subject,re.I):
        raise ValueError('Unexpected RichSleep recording stem: '+subject)
    zip_path=safe_rel(root,row.get('source_archive') or
                      'data/external/RichSleep/RichSleep_download.bin')
    if not zip_path.is_file():raise FileNotFoundError(str(zip_path))
    with zipfile.ZipFile(zip_path,'r') as zf:
        info=richsleep_zip_member(zf,f'xndata/{subject}.edf')
        ann=richsleep_zip_member(zf,f'xndata/{subject}-ann.xlsx')
        # The public RichSleep description documents W/1/2/3/R. Some TXT
        # files in the downloaded ZIP instead contain numeric 0/1/2/3/4.
        # For those numeric-only TXT files, require exact agreement with the
        # source's paired XLSX before applying the SAME PROVISIONAL numeric
        # interpretation already used by the XLSX-only recordings. This
        # agreement verifies transcription consistency, NOT the numeric
        # codebook or annotation-to-EDF time origin.
        txt=[i for i in zf.infolist() if i.filename.lower()==f'xndata/{subject}-ann.txt']
        if len(txt)>1:raise ValueError(f'Multiple source RichSleep TXT hypnograms for {subject}')
        if txt:
            raw_txt=zf.read(txt[0]).decode('utf-8-sig',errors='replace')
            txt_rows=[(line_no,re.split(r'[\s,;]+',line.strip())[0].upper())
                      for line_no,line in enumerate(raw_txt.splitlines(),start=1)
                      if line.strip()]
            # xn001 has a column label "SLEEP" in its annotations. Earlier
            # versions only skipped it if it was the first token, but the
            # actual exported TXT can include the label elsewhere. Treat
            # SLEEP as a *candidate metadata row*, NOT a sleep stage, and
            # discard it only after the entire remaining stage sequence
            # independently matches the paired source XLSX, checked below.
            # The line numbers remain available in diagnostics. Any other
            # unexpected token is an error; this rule is xn001-only.
            header_lines=[line_no for line_no,t in txt_rows if t=='SLEEP'] if subject=='xn001' else []
            tokens=[t for line_no,t in txt_rows
                    if not (subject=='xn001' and t=='SLEEP')]
            human_codebook={'W':0,'WAKE':0,'1':1,'N1':1,'2':2,'N2':2,
                            '3':3,'N3':3,'R':4,'REM':4}
            if not tokens:
                # The xn001 archive can contain a TXT file whose entire
                # content is the column heading SLEEP, with no actual stage
                # rows. This is NOT an independent hypnogram. Use the paired
                # XLSX as the sole stage source only for this precise case;
                # never invent stages or claim TXT/XLSX agreement.
                if subject != 'xn001' or not header_lines or len(header_lines) != len(txt_rows):
                    raise ValueError(f'RichSleep TXT hypnogram is empty: {subject}')
                with zf.open(ann) as f:
                    labels = parse_richsleep_workbook(f.read(), subject)
                if len(labels) < 2 or any(stage is None or stage not in range(5)
                                          for _, _, _, stage, _ in labels):
                    raise ValueError(
                        f'RichSleep xn001 XLSX-only fallback has insufficient or invalid '
                        f'scored stages (count={len(labels)})')
                print(
                    f'   RichSleep xn001: TXT contains only SLEEP header(s) at lines '
                    f'{header_lines}; using {len(labels)} scored 30-s stages from '
                    f'paired XLSX ONLY. No TXT agreement can be established. '
                    f'EDF onset still requires source validation.', flush=True)
            elif all(t in RICHSLEEP_NUMERIC for t in tokens):
                with zf.open(ann) as f:
                    xlsx_labels=parse_richsleep_workbook(f.read(),subject)
                xlsx_tokens=[item[4] for item in xlsx_labels]
                if len(tokens)!=len(xlsx_tokens) or tokens!=xlsx_tokens:
                    first=next((i for i,(a,b) in enumerate(zip(tokens,xlsx_tokens))
                                if a!=b), min(len(tokens),len(xlsx_tokens)))
                    raise ValueError(
                        f'RichSleep numeric TXT/XLSX annotation mismatch: {subject}; '
                        f'TXT rows={len(tokens)}, XLSX rows={len(xlsx_tokens)}, '
                        f'first_diff_index={first}. Refusing provisional labels.')
                labels=[(j,j*30.,30.,RICHSLEEP_NUMERIC[t],t)
                        for j,t in enumerate(tokens)]
            elif all(t in human_codebook for t in tokens):
                if subject=='xn001':
                    # Also check the human-readable sequence against its
                    # independent XLSX source: a skipped header must not
                    # accidentally move labels by one 30-second epoch.
                    with zf.open(ann) as f:
                        xlsx_labels=parse_richsleep_workbook(f.read(),subject)
                    txt_stages=[human_codebook[t] for t in tokens]
                    xlsx_stages=[item[3] for item in xlsx_labels]
                    if txt_stages!=xlsx_stages:
                        first=next((i for i,(a,b) in enumerate(zip(txt_stages,xlsx_stages))
                                    if a!=b), min(len(txt_stages),len(xlsx_stages)))
                        raise ValueError(
                            f'RichSleep xn001 TXT/XLSX annotation mismatch: '
                            f'TXT scored rows={len(txt_stages)}, XLSX scored rows={len(xlsx_stages)}, '
                            f'first_diff_index={first}. Refusing provisional labels.')
                labels=[(j,j*30.,30.,human_codebook[t],t)
                        for j,t in enumerate(tokens)]
            else:
                raise ValueError('RichSleep TXT stage token not recognized: '
                                 +str(sorted(set(tokens)))
                                 +f' (subject={subject}; sample_lines='
                                 +str(txt_rows[:5])+')')
            if subject=='xn001' and header_lines and tokens:
                # Print this only when the full TXT-vs-XLSX sequence agreement
                # check above succeeds. Header-only TXT uses XLSX alone.
                print(f'   RichSleep xn001: verified XLSX stage agreement after '
                      f'skipping TXT SLEEP metadata line(s) {header_lines}; '
                      f'{len(labels)} scored epochs.',flush=True)
        else:
            with zf.open(ann) as f:
                labels=parse_richsleep_workbook(f.read(),subject)
        with tempfile.TemporaryDirectory(prefix=f'{subject}-',dir=workdir) as tmp:
            edf=Path(tmp)/(subject+'.edf')
            with zf.open(info) as src,edf.open('wb') as dst:
                shutil.copyfileobj(src,dst,length=8*1024*1024)
            if edf.stat().st_size!=info.file_size:
                raise IOError('Extracted RichSleep EDF size mismatch')
            yield edf,labels


def validate_grid(labels, dataset):
    if not labels:raise ValueError('No annotation rows')
    if any(not math.isfinite(t) or not math.isfinite(d) or abs(d-30)>0.05 for _,t,d,_,_ in labels):
        raise ValueError('Annotation duration is not consistently 30 seconds')
    if any((b[1]-a[1])<29.95 for a,b in zip(labels,labels[1:])):
        raise ValueError('Annotation onsets overlap or are out of order')
    if dataset in ('EESM17','Surrey') and any(abs((b[1]-a[1])-30)>0.05 for a,b in zip(labels,labels[1:])):
        raise ValueError('Impulse annotation onsets are not exactly 30 s apart')
    return True


def locate_sources(root:Path,row:dict, richsleep_edf_dir:Path|None):
    ds=row['dataset'];rec=row['recording'];ann=row.get('annotation','')
    if ds=='ANPHY':base=root/'data/extracted/external/ANPHY'
    elif ds=='RichSleep':base=root/'data/extracted/external/RichSleep'
    else:base=root/'data/raw/external'/ds
    if ds=='RichSleep':
        if not richsleep_edf_dir:raise ValueError('RichSleep EDF inside ZIP; set --richsleep-edf-dir')
        edf=richsleep_edf_dir/(Path(rec).name)
        xlsx=None
        for candidate in (base/ann,richsleep_edf_dir/Path(ann).name):
            if candidate.is_file():xlsx=candidate;break
        if xlsx is None:raise ValueError('RichSleep XLSX not extracted')
        return edf,xlsx
    if not ann:raise ValueError('No paired annotation in Step 9')
    edf=safe_rel(base,rec)
    annot=safe_rel(base,ann)
    return edf,annot


def selected_rows(root, manifest, datasets, args):
    for r in manifest:
        ds=r.get('dataset','')
        if ds not in datasets:continue
        if r.get('status','').startswith('EXCLUDE_'):continue
        record=r.get('recording','').replace('\\','/')
        if ds=='EESM17' and ('_wake_' in record.lower() or 'wake_psg' in record.lower()):continue
        # Require original PSG (not BIDS derivative / cEEGrid) where feasible.
        if ds=='Surrey' and not (record.startswith('sourcedata/') and record.lower().endswith('_psg.edf')):continue
        if ds=='EESM23':
            continue  # Step9 source IDs are NOT a verified BIDS crosswalk.
            if not (record.startswith('sourcedata/') and record.lower().endswith(('.edf','.set'))):
                continue
            # Only the two scored PSG nights per participant (source protocol).
            if not any('/'+ses+'/' in '/'+record for ses in EESM23_PSG_SESSIONS):
                continue
            if 'psg' not in record.lower() or 'task-sleep' not in record.lower():
                continue
        if ds=='ISRUC_III' and not re.search(r'(^|/)sub-III\d+(/|$)',record,re.I):continue
        if (str(r.get('six_positions_detected','')).lower()!='true'
                and r.get('status')!='CANDIDATE_HEADER_CHECK_REQUIRED'):continue
        if not r.get('annotation',''):continue
        yield r


def get_labels(dataset,annot):
    if dataset=='ANPHY':return parse_anphy(annot)
    if dataset=='RichSleep':raise ValueError('RichSleep reads source ZIP through recording_sources')
    return parse_tsv(annot,dataset)


def make_output_key(row):
    subj=row.get('subject','') or Path(row['recording']).stem
    ses=''
    if row.get('dataset') in ('EESM17','Surrey','EESM23'):
        ses=next((p for p in PurePosixPath(row['recording']).parts if p.startswith('ses-')),'')
    s=re.sub('[^A-Za-z0-9_.-]+','_',subj)
    ss=re.sub('[^A-Za-z0-9_.-]+','_',ses)
    stem=Path(row['recording']).stem
    # filename also encodes recording identity to prevent collisions
    fingerprint=__import__('hashlib').sha256(row['recording'].encode()).hexdigest()[:9]
    return '_'.join(filter(None,(s,ss,stem,fingerprint)))


def filter_finite_epoch_near_missing_samples(data, raw_left, start, sf,
                                             filt, ratio, bad_prefix):
    """Safely filter a 30s epoch only if it and 12s context have no NaN/Inf.

    Filtering a whole chunk containing NaNs propagates invalid values through
    the IIR filter. Instead, independently process the clean source interval
    (epoch plus up to 12s of source padding). The returned waveform contains
    no imputed samples. If a gap falls inside the epoch or its filter padding,
    discard that epoch rather than bridging the gap or shifting the label.

    ``raw_left`` is the absolute native-sample start index of ``data``.
    ``bad_prefix`` counts source-sample positions with >=1 nonfinite channel.
    """
    from scipy.signal import sosfiltfilt, resample_poly
    src_start=int(round(start*sf))-raw_left
    src_end=int(round((start+EPOCH_SEC)*sf))-raw_left
    if src_start<0 or src_end>data.shape[1] or src_end<=src_start:
        return None,'BAD_NATIVE_SAMPLE_BOUNDS'
    pad=int(round(PAD_SECONDS*sf))
    lo=max(0,src_start-pad)
    hi=min(data.shape[1],src_end+pad)
    if int(bad_prefix[hi]-bad_prefix[lo])>0:
        return None,'NONFINITE_EPOCH_OR_12S_CONTEXT'
    if hi-lo<max(128,int(sf*31)):
        return None,'FILTER_CONTEXT_TOO_SHORT'
    clean=data[:,lo:hi]
    filtered=sosfiltfilt(filt,clean,axis=1)
    filtered=resample_poly(filtered,ratio.numerator,ratio.denominator,axis=1)
    local=int(round((start-(raw_left+lo)/sf)*SFREQ))
    ep=filtered[:,local:local+N_SAMPLES]
    if ep.shape!=(6,N_SAMPLES) or not np.isfinite(ep).all():
        return None,'BAD_EPOCH_AFTER_FILTER'
    return ep,None




# ===========================================================================
# Paper 2 additions: explicit six-channel derivation and label-free signal QC.
# These are deterministic source operations and never use sleep-stage labels.
# ===========================================================================
PAPER2_SIDES = {'F3':'A2','C3':'A2','O1':'A2',
                'F4':'A1','C4':'A1','O2':'A1'}


def _electrode_position(raw_name):
    name=re.sub(r'(?i)^EEG\\s*[-_]?\\s*','',str(raw_name).strip()).upper()
    m=re.match(r'^([A-Z]+[0-9]+)(?=$|[\\s._:-])',name)
    return m.group(1) if m else None


def _electrode_ref(raw_name, target):
    # A scalp channel is *directly* cross-mastoid only if that reference
    # appears explicitly in its name. No guess from generic F3/F4 labels.
    found=channel_reference(raw_name,target)
    return (found or '').replace('M','A')


def paper2_channel_derivation(raw_names,dataset):
    '''Return (raw channel picks, six-by-picks matrix, derivation strings, mode).

    No implicit re-referencing: direct cross-mastoid derivations are selected
    first; otherwise subtract explicit mastoid electrodes within a common
    acquisition reference. The source reference provenance is still a manual
    scientific question, logged below.
    '''
    names=list(map(str,raw_names))
    target_rows=[]
    selection=[]
    modes=[]
    for position in CHANNELS:
        target_ref=PAPER2_SIDES[position]
        options=[n for n in names if normpos(n)==position]
        direct=[n for n in options if _electrode_ref(n,position)==target_ref]
        if len(direct)==1:
            target_rows.append({direct[0]:1.0})
            selection.append(f'{direct[0]} [already {position}-{target_ref}]')
            modes.append('DIRECT_CROSS_MASTOID')
            continue
        if len(direct)>1:
            raise ValueError(f'Ambiguous direct cross-mastoid {position}: {direct}')
        # For ANPHY use source TP9/TP10 electrodes as reference equivalents.
        ref_position=('TP10' if target_ref=='A2' else 'TP9') if dataset=='ANPHY' else target_ref
        ref_equivalents={ref_position}
        if dataset!='ANPHY':
            ref_equivalents.add('M2' if target_ref=='A2' else 'M1')
        electrodes=[n for n in names if _electrode_position(n) in ref_equivalents]
        # Avoid using already re-referenced scalp channels, and do not assume
        # a mastoid electrode is on the same native reference without logging.
        raw_sc=[n for n in options if not _electrode_ref(n,position)]
        if len(raw_sc)==1 and len(electrodes)==1:
            target_rows.append({raw_sc[0]:1.0,electrodes[0]:-1.0})
            selection.append(f'{raw_sc[0]} - {electrodes[0]} [reconstructed]')
            modes.append('RECONSTRUCTED_COMMON_NATIVE_REFERENCE_ASSUMED')
            continue
        # A non-cross-mastoid native F3 channel is not scientifically
        # equivalent to F3-A2. Fail rather than silently accept a montage.
        raise ValueError(
            f'REFERENCE_REVIEW_REQUIRED dataset={dataset} {position}-{target_ref}; '
            f'scalp options={options} mastoid options={electrodes}'
        )
    picks=list(dict.fromkeys(k for row in target_rows for k in row))
    mat=np.zeros((6,len(picks)),dtype=np.float64)
    for i,row in enumerate(target_rows):
        for name,weight in row.items():mat[i,picks.index(name)]=weight
    mode='DIRECT_CROSS_MASTOID' if set(modes)=={'DIRECT_CROSS_MASTOID'} else (
        'RECONSTRUCTED_MASTOID' if set(modes)=={'RECONSTRUCTED_COMMON_NATIVE_REFERENCE_ASSUMED'}
        else 'MIXED_DIRECT_RECONSTRUCTED')
    return picks,mat,selection,mode


def paper2_signal_qc_covariance(raw, sf, picks, mat, filt, ratio, start_offset=0.0):
    '''Compute all signal-valid 30-s epochs' cross-products, without labels.

    Starts are a recording-relative 30-s grid (default t=0), independent of
    annotation presence. The filtered waveform is normalized as in the paper;
    only a (6,6) aggregate, not duplicate EEG arrays, is stored.
    '''
    from scipy.signal import sosfiltfilt,resample_poly
    duration=raw.n_times/sf
    if start_offset<0 or start_offset>=30:raise ValueError('QC grid start invalid')
    if duration < start_offset + 30.:
        return np.zeros((6,6),dtype=np.float64),0,0,{'NO_COMPLETE_30S_WINDOWS':1}
    starts=np.arange(start_offset,max(0,duration-30)+1e-7,30.,dtype=np.float64)
    covsum=np.zeros((6,6),dtype=np.float64)
    good=0; excluded=Counter()
    if not len(starts):return covsum,0,0,{'NO_COMPLETE_30S_WINDOWS':1}
    by_chunk=defaultdict(list)
    for start in starts:by_chunk[int(start//CHUNK_SECONDS)].append(float(start))
    for group in by_chunk.values():
        lo=min(group); hi=max(group)+30.
        left=max(0,int(math.floor((lo-PAD_SECONDS)*sf)))
        right=min(raw.n_times,int(math.ceil((hi+PAD_SECONDS)*sf)))
        data=(mat @ raw.get_data(picks=picks,start=left,stop=right))*1e6
        finite=np.isfinite(data).all(axis=0)
        if not finite.all():
            badprefix=np.r_[0,np.cumsum(~finite,dtype=np.int64)]
        else:
            filtered=sosfiltfilt(filt,data,axis=1)
            filtered=resample_poly(filtered,ratio.numerator,ratio.denominator,axis=1)
        for st in group:
            if finite.all():
                j=int(round((st-left/sf)*SFREQ))
                ep=filtered[:,j:j+N_SAMPLES]
                reason=None if ep.shape==(6,N_SAMPLES) else 'BAD_RESAMPLED_SHAPE'
            else:
                ep,reason=filter_finite_epoch_near_missing_samples(
                    data,left,st,sf,filt,ratio,badprefix)
            if reason is not None:
                excluded[reason]+=1;continue
            if not np.isfinite(ep).all():excluded['NONFINITE_AFTER_FILTER']+=1;continue
            ep=ep.astype(np.float32)
            avg=ep.mean(axis=1,keepdims=True)
            sd=ep.std(axis=1,keepdims=True)
            if not np.isfinite(sd).all() or (sd<=1e-5).any():
                excluded['FLAT_CHANNEL']+=1;continue
            z=(ep-avg)/np.maximum(sd,1e-6)
            covsum+=z.astype(np.float64)@z.astype(np.float64).T
            good+=1
    return covsum,good,good*N_SAMPLES,dict(excluded)


def read_raw_source(edf, dataset, mne):
    suffix=edf.suffix.casefold()
    if suffix=='.edf':
        return mne.io.read_raw_edf(str(edf),preload=False,verbose='ERROR')
    if suffix=='.set' and dataset in ('EESM17','EESM23'):
        return mne.io.read_raw_eeglab(str(edf),preload=False,verbose='ERROR')
    raise ValueError('Unsupported EEG source extension: '+str(edf.suffix))


def process_recording(edf,labels,dataset,shift,outpath,args,
                      epctl08_epoch_indexed=False,provenance=None):
    from scipy.signal import butter,sosfiltfilt,resample_poly
    import mne
    if outpath.exists():
        return {'output':str(outpath),'status':'EXISTS_SKIPPED','retained_epochs':'','stage_histogram':''}
    if not edf.is_file():raise FileNotFoundError(str(edf))
    raw=read_raw_source(edf,dataset,mne)
    try:
        picks,derivation_matrix,derivations,reference_mode=paper2_channel_derivation(
            raw.ch_names,dataset)
        names=derivations
        sf=float(raw.info['sfreq'])
        if sf<=100:raise ValueError(f'Insufficient source sfreq {sf} for 45Hz lowpass')
        ratio=Fraction(SFREQ/sf).limit_denominator(10000)
        if abs(float(ratio)*sf-SFREQ)>0.001:raise ValueError('Resampling rational approximation inadequate')
        selected=[];excluded=Counter()
        edf_duration=raw.n_times/sf
        if epctl08_epoch_indexed:
            # Check that the inferred 1-based epoch sequence covers one
            # complete, contiguous, 30-s grid compatible with this EDF.
            # A small non-scored EDF tail (<=60 s) is permissible. A larger
            # timing difference is NOT silently repaired with an offset.
            if not labels or abs(labels[0][1])>1e-6:
                raise ValueError('EPCTL08 converted grid must begin at t=0')
            expected_end=max(t+d for _,t,d,_,_ in labels)
            tail=edf_duration-expected_end
            if tail < -0.05 or tail > 60.0:
                raise ValueError(
                    f'EPCTL08 epoch-index grid ends at {expected_end:.3f}s '
                    f'but EDF duration is {edf_duration:.3f}s '
                    f'(tail {tail:.3f}s); manual sync review required'
                )
        for idx,onset,dur,stage,code in labels:
            start=onset-shift
            if stage is None:excluded['NON_FIVE_CLASS_'+code]+=1;continue
            if start < -0.005 or start+EPOCH_SEC>edf_duration+0.005:
                excluded['OUTSIDE_EDF']+=1;continue
            if abs(dur-EPOCH_SEC)>0.05:excluded['NON_30S']+=1;continue
            selected.append((idx,max(0.,start),stage,onset))
        if not selected:raise ValueError('No in-bounds valid 30s epochs')
        groups=defaultdict(list)
        for record in selected:
            groups[int(record[1]//CHUNK_SECONDS)].append(record)
        filt=butter(4,[0.5,45.],btype='bandpass',fs=sf,output='sos')
        X=[];Y=[];indices=[];onsets=[]
        nonfinite_chunks=0
        nonfinite_source_samples=0
        for chunk_id,group in sorted(groups.items()):
            lo=min(t[1] for t in group);hi=max(t[1]+EPOCH_SEC for t in group)
            left=max(0,int(math.floor((lo-PAD_SECONDS)*sf)))
            right=min(raw.n_times,int(math.ceil((hi+PAD_SECONDS)*sf)))
            data=(derivation_matrix @ raw.get_data(
                picks=picks,start=left,stop=right))*1e6
            if data.shape[1]<max(128,int(sf*31)):raise ValueError('Too short for filter')
            finite_by_sample=np.isfinite(data).all(axis=0)
            has_nonfinite=not finite_by_sample.all()
            if has_nonfinite and dataset!='EESM23':
                raise ValueError('Nonfinite selected EEG signal in '+dataset+
                                 ' (source '+edf.suffix+')')
            if has_nonfinite:
                nonfinite_chunks+=1
                nonfinite_source_samples+=int(np.count_nonzero(~finite_by_sample))
                # Count *time samples* where any of six channels is invalid.
                # Never filter across the invalid portion: doing so would
                # spread NaNs/Infs to neighboring otherwise-valid epochs.
                bad_prefix=np.empty(len(finite_by_sample)+1,dtype=np.int64)
                bad_prefix[0]=0
                np.cumsum(~finite_by_sample,dtype=np.int64,out=bad_prefix[1:])
            else:
                data=sosfiltfilt(filt,data,axis=1)
                data=resample_poly(data,ratio.numerator,ratio.denominator,axis=1)
            for original_idx,start,stage,original_onset in group:
                if has_nonfinite:
                    ep,drop_reason=filter_finite_epoch_near_missing_samples(
                        data,left,start,sf,filt,ratio,bad_prefix)
                    if drop_reason is not None:
                        excluded[drop_reason]+=1
                        continue
                else:
                    local=int(round((start-left/sf)*SFREQ))
                    ep=data[:,local:local+N_SAMPLES]
                if ep.shape!=(6,N_SAMPLES) or not np.isfinite(ep).all():
                    excluded['BAD_EPOCH']+=1;continue
                ep=ep.astype(np.float32)
                mean=ep.mean(axis=1,keepdims=True)
                std=ep.std(axis=1,keepdims=True)
                if (std<1e-6).any():excluded['FLAT_EPOCH']+=1;continue
                ep=(ep-mean)/np.maximum(std,1e-6)
                X.append(ep);Y.append(stage);indices.append(original_idx);onsets.append(original_onset)
        if not X:
            raise ValueError('Zero QC-valid epochs; epoch exclusion counts: '+
                             str(dict(excluded))+'; nonfinite source chunks: '+
                             str(nonfinite_chunks))
        order=np.argsort(onsets,kind='stable')
        x=np.stack(X).astype(np.float32)[order]
        y=np.asarray(Y,dtype=np.int64)[order]
        idx=np.asarray(indices,dtype=np.int32)[order]
        starts=np.asarray(onsets,dtype=np.float64)[order]
        # Covariance donor pool includes signal-QC epochs even when they lack
        # usable stage annotations. It is NEVER fitted using sleep labels.
        qc_sum,qc_n,qc_samples,qc_exclusions=paper2_signal_qc_covariance(
            raw,sf,picks,derivation_matrix,filt,ratio,start_offset=0.)
        if qc_n<=0:
            raise ValueError('No valid signal-only epochs for LOSO covariance')
        outpath.parent.mkdir(parents=True,exist_ok=True)
        fd,name=tempfile.mkstemp(prefix='.external-',suffix='.npz',dir=outpath.parent)
        os.close(fd);tmp=Path(name)
        try:
            np.savez_compressed(tmp,X=x,y=y,original_indices=idx,onset_seconds=starts,
                channel_names=np.asarray(names),dataset=np.asarray(dataset),
                channel_reference_mode=np.asarray(reference_mode),
                source_channel_picks=np.asarray(picks),
                channel_derivation_matrix=derivation_matrix.astype(np.float64),
                signal_qc_scatter=qc_sum,
                signal_qc_epoch_count=np.asarray(qc_n,dtype=np.int64),
                signal_qc_sample_count=np.asarray(qc_samples,dtype=np.int64),
                signal_qc_exclusion_counts=np.asarray(json.dumps(qc_exclusions)),
                signal_qc_grid_offset_seconds=np.asarray(0.,dtype=np.float64),
                signal_qc_policy=np.asarray('INDEPENDENT_LABEL_FREE_30S_GRID_START_0'),
                applied_onset_shift_seconds=np.asarray(shift),sfreq=np.asarray(SFREQ),
                eeg_nonfinite_policy=np.asarray('REJECT_EPOCH_AND_12S_CONTEXT_NO_IMPUTATION'
                    if dataset=='EESM23' else 'ORIGINAL_ALL_FINITE_REQUIRED'),
                source_nonfinite_chunk_count=np.asarray(nonfinite_chunks,dtype=np.int32),
                                 source_nonfinite_sample_positions=np.asarray(nonfinite_source_samples,dtype=np.int64),
                 **({
                   'source_recording_relative':np.asarray(provenance['recording']),
                   'annotation_relative':np.asarray(provenance['annotation']),
                   'bids_subject':np.asarray(provenance['subject']),
                   'bids_session':np.asarray(provenance['session']),
                   'source_file_bytes':np.asarray(edf.stat().st_size,dtype=np.int64),
                   'source_format':np.asarray(edf.suffix.lower()),
                   'annotation_sha256':np.asarray(provenance['annotation_sha256']),
                   'identity_match_method':np.asarray('CANONICAL_BIDS_EXACT_SESSION_PSG'),
                   'scoring_time_origin':np.asarray('BIDS_RECORDING_START'),
                   'scoring_onset_definition_sha256':np.asarray(provenance['scoring_definition_sha256'])
                 } if provenance is not None else {}))
            if outpath.exists():raise FileExistsError(str(outpath))
            tmp.rename(outpath)
        finally:tmp.unlink(missing_ok=True)
        return {'output':str(outpath),'status':'PROVISIONAL_CREATED',
            'retained_epochs':len(y),'stage_histogram':json.dumps(dict(zip(['W','N1','N2','N3','REM'],np.bincount(y,minlength=5).tolist()))),
            'excluded':json.dumps(dict(excluded)),'channel_names':' | '.join(names),
            'sfreq_original':sf,'edf_duration_sec':edf_duration,
            'nonfinite_source_chunks':nonfinite_chunks,
            'nonfinite_source_sample_positions':nonfinite_source_samples,
            'signal_qc_epoch_count':qc_n,
            'reference_mode':reference_mode}
    finally:raw.close()


def selection_reason(r, requested):
    """Mirror selected_rows(): return '' if selected, else the filter that dropped the row."""
    ds=r.get('dataset','')
    if ds not in requested:return 'DATASET_NOT_REQUESTED'
    status=r.get('status','')
    if status.startswith('EXCLUDE_'):return 'STEP9_'+status
    record=r.get('recording','').replace('\\','/')
    if ds=='EESM17' and ('_wake_' in record.lower() or 'wake_psg' in record.lower()):
        return 'EESM17_WAKE_PROTOCOL'
    if ds=='Surrey' and not (record.startswith('sourcedata/') and record.lower().endswith('_psg.edf')):
        return 'SURREY_NOT_SOURCEDATA_PSG_EDF'
    if ds=='EESM23':
        if not (record.startswith('sourcedata/') and record.lower().endswith(('.edf','.set'))):
            return 'EESM23_NOT_SOURCEDATA_EDF_OR_SET'
        if not any('/'+ses+'/' in '/'+record for ses in EESM23_PSG_SESSIONS):
            return 'EESM23_NOT_PSG_SESSION_001_002'
        if 'psg' not in record.lower() or 'task-sleep' not in record.lower():
            return 'EESM23_NAME_LACKS_PSG_OR_TASK_SLEEP'
    if ds=='ISRUC_III' and not re.search(r'(^|/)sub-III\d+(/|$)',record,re.I):
        return 'ISRUC_NOT_GROUP_III'
    if str(r.get('six_positions_detected','')).lower()!='true':
        return 'SIX_POSITIONS_NOT_DETECTED'
    if not r.get('annotation',''):return 'NO_PAIRED_ANNOTATION'
    return ''


def diagnose_coverage(root, requested):
    """Explain, per Step 9 manifest row, why it does or does not have an NPZ."""
    base=root/'outputs/external_validation'
    manifest=read_manifest(base/'unified_eligibility/preprocessing_candidates.csv')
    data_root=root/'data/processed/external_paper2_reprocessed'
    report_path=base/'preprocessing/preprocessing_report.csv'
    report={}
    if report_path.is_file():
        with report_path.open(newline='',encoding='utf-8-sig') as f:
            for x in csv.DictReader(f):
                report[(x['dataset'],x['recording'])]=x
    rows=[];claimed=set()
    for r in manifest:
        ds=r.get('dataset','')
        if ds not in requested:continue
        why=selection_reason(r,requested)
        key=data_root/ds/(make_output_key(r)+'.npz')
        rep=report.get((ds,r.get('recording','')),{})
        if key.is_file():
            disposition='NPZ_PRESENT';claimed.add(key.name)
        elif why:
            disposition='NOT_SELECTED_BY_STEP10'
        elif rep:
            disposition=rep.get('status','') or 'IN_REPORT_NO_STATUS'
        else:
            disposition='SELECTED_BUT_NOT_IN_REPORT'
        rows.append({'dataset':ds,'recording':r.get('recording',''),'subject':r.get('subject',''),
                     'step9_status':r.get('status',''),'disposition':disposition,
                     'not_selected_reason':why,'report_status':rep.get('status',''),
                     'report_error':rep.get('error','')[:200],
                     'resolution_action':rep.get('resolution_action',''),
                     'excluded_counts':rep.get('excluded','')[:200],
                     'annotation':r.get('annotation',''),'step9_issues':r.get('issues','')[:200]})
    # NPZ on disk that no Step 9 row accounts for (e.g. recovered EESM23 sessions)
    for ds in requested:
        folder=data_root/ds
        if not folder.is_dir():continue
        for f in sorted(folder.glob('*.npz')):
            if f.name not in claimed:
                rep=next((v for v in report.values() if Path(v.get('output','')).name==f.name),{})
                rows.append({'dataset':ds,'recording':rep.get('recording',''),'subject':rep.get('subject',''),
                             'step9_status':'','disposition':'NPZ_NOT_IN_STEP9_MANIFEST_KEY',
                             'not_selected_reason':'','report_status':rep.get('status',''),
                             'report_error':'','resolution_action':rep.get('resolution_action',''),
                             'excluded_counts':'','annotation':'','step9_issues':f.name})
    out=base/'preprocessing/coverage_diagnostic.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    fields=list(rows[0]) if rows else ['dataset']
    with out.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print('\n=== COVERAGE DIAGNOSTIC ===')
    for ds in requested:
        c=Counter(x['disposition'] for x in rows if x['dataset']==ds)
        print(f'{ds:<11} {dict(c)}')
        reasons=Counter(x['not_selected_reason'] for x in rows
                        if x['dataset']==ds and x['disposition']=='NOT_SELECTED_BY_STEP10')
        if reasons:print('   not selected because:',dict(reasons))
    print('\nRows WITHOUT an NPZ that were selected (these are the real gaps):')
    gap=[x for x in rows if x['disposition'] not in ('NPZ_PRESENT','NOT_SELECTED_BY_STEP10','NPZ_NOT_IN_STEP9_MANIFEST_KEY')]
    for x in gap:
        print(f"  {x['dataset']} | {x['recording']} | {x['disposition']} | {x['resolution_action']} | {x['report_error'] or x['excluded_counts']}")
    if not gap:print('  none')
    if 'EESM23' in requested:
        print('\nEESM23 10x2 PSG-night ledger:')
        for it in eesm23_session_inventory(root):
            print(f"  {it['subject']}/{it['session']}: {it['status']}  {it['note']}  {it['source_errors'][:120]}")
    print('\nSaved:',out)
    return 0


def existing_eesm23_session_npz(data_root, record):
    """NPZ already saved for this exact EESM23 subject/session (any source key)."""
    rec=PurePosixPath(str(record).replace('\\','/'))
    sub=next((x for x in rec.parts if re.fullmatch(r'sub-\d+',x)),None)
    ses=next((x for x in rec.parts if re.fullmatch(r'ses-\d+',x)),None)
    folder=data_root/'EESM23'
    if not (sub and ses and folder.is_dir()):
        return []
    return sorted(folder.glob(f'{sub}_{ses}_*.npz'))


def run_stage_10():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    p.add_argument('--plan',action='store_true',help='List all six cohort candidates without processing')
    p.add_argument('--all',action='store_true',help='Process all six cohorts (default)')
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--max-recordings',type=int,default=0,help='Process first N selected recordings as a smoke test')
    p.add_argument('--reprocess',action='store_true',
                   help='Quarantine existing NPZ for the selected recordings into _superseded_<UTC>/ and regenerate them')
    p.add_argument('--reason',default='',help='Required with --reprocess: why the earlier NPZ are superseded')
    args=p.parse_args()
    root=args.project_root.resolve()
    manifest=read_manifest(root/'outputs/external_validation/unified_eligibility/preprocessing_candidates.csv')
    requested=tuple(DATASETS if args.all else args.datasets)
    rows=list(selected_rows(root,manifest,requested,args))
    if 'EESM23' in requested:
        all_sessions=eesm23_session_inventory(
            root,root/'outputs/second_paper/external_preprocessing/preprocessing')
        canonical=discover_scored_eesm23_sources(root,[],all_sessions)
        print(f'Canonical BIDS PSG scored pairs discovered: {len(canonical)} of 20')
        rows.extend(canonical)
        current_dir=root/'data/processed/external_paper2_reprocessed/EESM23'
        legacy=[p for p in sorted(current_dir.glob('*.npz'))
                if not _npz_has_bids_origin(p)] if current_dir.is_dir() else []
        if legacy and not args.reprocess:
            print('IDENTITY/TIMING SAFETY STOP: '+str(len(legacy))+' old-shift or legacy EESM23 NPZ files have '
                  'no verified canonical BIDS origin. Reprocess EESM23 explicitly with '
                  '--datasets EESM23 --reprocess --reason "BIDS PSG identity correction". '
                  'No NPZ was modified.',file=sys.stderr)
            return 3
        if args.reprocess and len({r['subject'] for r in canonical})<10:
            print('IDENTITY SAFETY STOP: BIDS PSG+scoring pairs do not cover all 10 BIDS subjects; '
                  'refusing to quarantine existing data.',file=sys.stderr)
            return 3
    if 'EESM23' in requested:
        time_source=eesm23_scoring_time_source(root)
        if not time_source['verified']:
            print('EESM23 TIMING SAFETY STOP: canonical BIDS scoring JSON not confirmed: '
                  +time_source['reason']+'; no NPZ has been changed.',file=sys.stderr)
            return 3
    # Apply a consistent selection order, preserving Step 9 identities.
    if args.reprocess and args.max_recordings:
        print('ERROR: --reprocess cannot be used with --max-recordings; '
              'avoid quarantining more NPZ than will be regenerated.',file=sys.stderr)
        return 3
    if args.max_recordings>0:rows=rows[:args.max_recordings]
    output=root/'outputs/second_paper/external_preprocessing/preprocessing'
    data_root=root/'data/processed/external_paper2_reprocessed'
    print('\n=== STEP 10 ALL-EXTERNAL PREPROCESSING ===')
    print('Cohorts requested:',', '.join(requested))
    print('Planned recording candidates:',len(rows))
    for ds in requested:
        print(f'  {ds:<11}: {sum(r["dataset"]==ds for r in rows)}')
    print('IMPORTANT: source montage & stage timing decisions remain provisional; NOT evaluation-certified')
    if args.plan:return 0
    output.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    old_report=output/'preprocessing_report.csv'
    preserve_other=[]
    if old_report.is_file():
        with old_report.open(encoding='utf-8-sig',newline='') as f:
            preserve_other=[r for r in csv.DictReader(f)
                            if r.get('dataset') not in requested]
        # The report is rewritten every run; keep the previous one so the
        # PROVISIONAL_CREATED provenance (epochs, histograms) is not lost.
        shutil.copy2(old_report,output/f'preprocessing_report.{stamp}.bak.csv')
    if args.reprocess:
        if not args.reason.strip():
            print('ERROR: --reprocess requires --reason "..."',file=sys.stderr);return 1
        quarantine=data_root/f'_superseded_{stamp}'
        ledger=[]
        if 'EESM23' in requested:
            edir=data_root/'EESM23'
            for victim in sorted(edir.glob('*.npz')) if edir.is_dir() else []:
                target=quarantine/'EESM23'/victim.name
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():raise FileExistsError(str(target))
                shutil.move(str(victim),str(target))
                ledger.append({'dataset':'EESM23','file':victim.name,
                               'moved_to':str(target),
                               'recording':'LEGACY_OR_PRIOR_BIDS_EESM23_NPZ'})
        for r in rows:
            ds=r['dataset']
            victims={data_root/ds/(make_output_key(r)+'.npz')}
            if ds=='EESM23':
                rec=PurePosixPath(r['recording'].replace('\\','/'))
                sub=next((x for x in rec.parts if re.fullmatch(r'sub-\d+',x)),None)
                ses=next((x for x in rec.parts if re.fullmatch(r'ses-\d+',x)),None)
                if sub and ses and (data_root/ds).is_dir():
                    victims.update((data_root/ds).glob(f'{sub}_{ses}_*.npz'))
            for v in sorted(victims):
                if v.is_file():
                    target=quarantine/ds/v.name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.move(str(v),str(target))
                    ledger.append({'dataset':ds,'file':v.name,'moved_to':str(target),
                                   'recording':r['recording']})
        quarantine.mkdir(parents=True,exist_ok=True)
        (quarantine/'ledger.json').write_text(json.dumps(
            {'created_utc':stamp,'reason':args.reason,'moved':ledger},indent=2,ensure_ascii=False),
            encoding='utf-8')
        print(f'REPROCESS: quarantined {len(ledger)} NPZ to {quarantine}')
    report=[]
    conflict_log=[]
    fields=['dataset','recording','subject','annotation','source_status','source_archive','scientific_status',
        'assumptions','status','retained_epochs','stage_histogram','excluded','error',
        'output','channel_names','sfreq_original','edf_duration_sec','applied_onset_shift_seconds',
        'conflicting_annotation_intervals','resolution_action',
        'nonfinite_source_chunks','nonfinite_source_sample_positions',
        'signal_qc_epoch_count','reference_mode']
    provisional={
        'Surrey':['SURREY_NUMERIC_STAGE_CODEBOOK_PROVISIONAL'],
        'EESM23':['EESM23_SOURCE_BIDS_RECORDING_RELATIVE_ONSET_NO_SHIFT',
                  'NONFINITE_EEG_EPOCH_AND_12S_CONTEXT_EXCLUSION'],
        'ANPHY':['ANPHY_L_AND_NA_EXCLUDED','ANPHY_ARTIFACT_MATRIX_NOT_APPLIED'],
        'RichSleep':['RICHSLEEP_ZERO_ONSET_ASSUMED_PROVISIONAL',
                    'RICHSLEEP_NUMERIC_0W_1N1_2N2_3N3_4REM_PROVISIONAL']}
    for n,row in enumerate(rows,1):
        ds=row['dataset'];record=row['recording']
        entry={'dataset':ds,'recording':record,'subject':row.get('subject',''),
               'annotation':row.get('annotation',''),'source_status':row.get('status',''),
               'source_archive':row.get('source_archive',''),
               'scientific_status':'PROVISIONAL_NOT_CERTIFIED',
               'assumptions':';'.join(['CHANNEL_REFERENCE_EQUIVALENCE_UNVERIFIED',
                        'ABSOLUTE_EPOCH_ALIGNMENT_UNVERIFIED']+provisional.get(ds,[])),
               'status':'','retained_epochs':'','stage_histogram':'','excluded':'',
               'error':'','output':'','channel_names':'','sfreq_original':'',
               'edf_duration_sec':'','applied_onset_shift_seconds':'',
               'conflicting_annotation_intervals':'','resolution_action':'',
               'nonfinite_source_chunks':'','nonfinite_source_sample_positions':'',
               'signal_qc_epoch_count':'','reference_mode':''}
        print(f'[{n}/{len(rows)}] {ds}: {record}',flush=True)
        dest=data_root/ds/(make_output_key(row)+'.npz')
        try:
            if (ds=='EESM23' and 'sub-006/ses-002/' in '/'+record.lower()
                    and not dest.exists()):
                # NEMAR ON005178 and independent PSG export report that this
                # public source session cannot be read. Do not count a header
                # match as validation or attempt to synthesize labels/signals.
                entry['status']='EXCLUDED_PUBLIC_SOURCE_UNREADABLE'
                entry['resolution_action']='NEMAR_SOURCE_SUB006_SES002_REPORTED_CORRUPT'
                print('   EXCLUDED_PUBLIC_SOURCE_UNREADABLE',flush=True)
            elif dest.exists() or (ds=='EESM23' and existing_eesm23_session_npz(data_root,record)):
                existing=dest if dest.exists() else existing_eesm23_session_npz(data_root,record)[0]
                if ds=='EESM23' and _eesm23_npz_provenance(
                    existing, row['subject'],
                    next((p for p in PurePosixPath(record).parts if p.startswith('ses-')),'')) != 'BIDS_SOURCE_METADATA_OK':
                    raise ValueError('Existing EESM23 NPZ lacks consistent canonical BIDS provenance; '
                                     'quarantine/reprocess required')
                entry['status']='EXISTS_SKIPPED'
                entry['output']=str(existing)
                try:
                    with np.load(existing,allow_pickle=False) as z:
                        yy=z['y'].astype(np.int64)
                        entry['retained_epochs']=int(len(yy))
                        entry['stage_histogram']=json.dumps(dict(zip(
                            ['W','N1','N2','N3','REM'],np.bincount(yy,minlength=5).tolist())))
                        entry['applied_onset_shift_seconds']=float(np.asarray(z['applied_onset_shift_seconds']).item())
                except Exception as exc:
                    entry['error']=f'NPZ_SUMMARY_FAILED:{type(exc).__name__}'
                print('   EXISTS_SKIPPED (use --reprocess --reason ... to regenerate)',flush=True)
            else:
                effective_row=row.copy()
                if ds=='EESM23':
                    # Step 9 can hallucinate a scoring TSV path for ear-only nights.
                    # Recover a scoring file only for this exact subject/session.
                    source_dir=root/'data/raw/external/EESM23'
                    stated=effective_row.get('annotation','')
                    claimed=(safe_rel(source_dir,stated) if stated else None)
                    if not claimed or not claimed.is_file():
                        exact=exact_eesm23_annotation(root,row)
                        if exact:
                            effective_row['annotation']=exact
                            entry['annotation']=exact
                            entry['resolution_action']='FOUND_EXACT_SESSION_SCORING_TSV'
                        else:
                            entry['status']='EXCLUDED_UNSCORED_SESSION'
                            entry['resolution_action']='NO_SAME_SESSION_SCORING_TSV_DO_NOT_INVENT_LABELS'
                            print('   EXCLUDED_UNSCORED_SESSION (no same-session scoring)',flush=True)
                            report.append(entry)
                            with (output/'preprocessing_report.csv').open('w',newline='',encoding='utf-8-sig') as f:
                                w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
                                w.writeheader();w.writerows(report)
                            continue
                with recording_sources(root,effective_row,output) as (edf,labels):
                    epctl08_epoch_indexed=(ds=='ANPHY' and
                        is_epctl08_updated_annotation(Path(effective_row['annotation'])))
                    if ds=='ANPHY':
                        labels,conflicts=clean_anphy_timeline(labels)
                        entry['conflicting_annotation_intervals']=str(len(conflicts))
                        if epctl08_epoch_indexed:
                            entry['assumptions']+=';EPCTL08_1_BASED_EPOCH_INDICES_PROVISIONAL'
                            entry['resolution_action']='EPCTL08_1_BASED_EPOCH_TO_SECONDS_PROVISIONAL' 
                        if conflicts:
                            entry['resolution_action']='DROPPED_ALL_OVERLAPPING_INTERVALS_WITH_ORIGINAL_INDICES'
                            conflict_log.append({'dataset':ds,'recording':record,
                                                'subject':row.get('subject',''),
                                                'conflicts':conflicts})
                    validate_grid(labels,ds)
                    shift=0.  # BIDS scoring onset is already seconds since recording start
                    entry['applied_onset_shift_seconds']=shift
                    provenance=None
                    if ds=='EESM23':
                        rel=PurePosixPath(record.replace('\\','/'))
                        sub=next((x for x in rel.parts if re.fullmatch(r'sub-\d+',x)),None)
                        ses=next((x for x in rel.parts if re.fullmatch(r'ses-\d+',x)),None)
                        assert sub and ses, 'BIDS identity is missing'
                        srcbase=root/'data/raw/external/EESM23'
                        expected_source=srcbase/sub/ses/'eeg'/Path(record).name
                        if edf.resolve()!=expected_source.resolve():
                            raise ValueError('EESM23 signal not at canonical BIDS PSG path')
                        if not re.fullmatch(re.escape(sub)+'_'+re.escape(ses)+
                                            r'_task-sleep_acq-PSG(?:_run-\d+)?_eeg\.(set|edf)',
                                            edf.name,re.I):
                            raise ValueError('EESM23 source filename identity mismatch')
                        annotation=safe_rel(srcbase,effective_row['annotation'])
                        expected_annot=srcbase/sub/ses/'eeg'/f'{sub}_{ses}_task-sleep_acq-scoring_events.tsv'
                        if annotation.resolve()!=expected_annot.resolve():
                            raise ValueError('EESM23 scoring BIDS identity mismatch')
                        import hashlib
                        provenance={'recording':record,'annotation':effective_row['annotation'],
                                    'subject':sub,'session':ses,
                                    'annotation_sha256':hashlib.sha256(annotation.read_bytes()).hexdigest(),
                                    'scoring_definition_sha256':time_source['sha256']}
                        entry['subject']=sub
                        entry['resolution_action']='CANONICAL_BIDS_PSG_EXACT_IDENTITY_PAIR;ORIGINAL_SOURCE_CROSSWALK_NOT_ASSUMED'
                    result=process_recording(
                        edf,labels,ds,shift,dest,args,
                        epctl08_epoch_indexed=epctl08_epoch_indexed,
                        provenance=provenance)
                    entry.update(result)
                    # preserve permanent source path, not ephemeral RichSleep staging path
                    if ds=='RichSleep' and not entry['source_archive']:
                        entry['source_archive']='data/external/RichSleep/RichSleep_download.bin'
                print(f'   {entry["status"]}: {entry["retained_epochs"]} epochs',flush=True)
        except ValueError as e:
            # A fully readable EESM23 PSG may contain no complete, finite
            # six-channel EEG epochs after strict gap-aware filtering. This is
            # a defensible *source-quality exclusion*, not a Python failure.
            # Do not impute missing signal or manufacture a successful NPZ.
            message=str(e)
            if (ds=='EESM23' and
                    message.startswith('Zero QC-valid epochs; epoch exclusion counts: ') and
                    'NONFINITE_EPOCH_OR_12S_CONTEXT' in message):
                entry['status']='EXCLUDED_ZERO_QC_VALID_EPOCHS'
                entry['scientific_status']='EXCLUDED_SOURCE_SIGNAL_QUALITY'
                entry['resolution_action']=(
                    'NO_FINITE_SIX_CHANNEL_30S_EPOCH_WITH_12S_FILTER_CONTEXT;'
                    'NO_SIGNAL_IMPUTATION;ORIGINAL_SOURCE_UNCHANGED')
                # Store the full counts in the report; leave the original
                # stage-scored but unusable recording unprocessed.
                entry['excluded']=message.split('epoch exclusion counts: ',1)[1].split('; nonfinite source chunks:',1)[0]
                entry['error']=f'ValueError: {message}'[:500]
                print('   EXCLUDED_ZERO_QC_VALID_EPOCHS:',entry['excluded'],flush=True)
            else:
                entry['status']='FAILED_REVIEW_REQUIRED'
                entry['error']=f'{type(e).__name__}: {e}'[:500]
                print('   ERROR:',entry['error'],flush=True)
        except Exception as e:
            entry['status']='FAILED_REVIEW_REQUIRED'
            entry['error']=f'{type(e).__name__}: {e}'[:500]
            print('   ERROR:',entry['error'],flush=True)
        # Every run saves state incrementally for recovery.
        report.append(entry)
        with (output/'preprocessing_report.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            w.writeheader();w.writerows(report)
    # Preserve prior reporting for datasets not requested in this run.
    # This prevents scientific review from losing provenance for the other five.
    if preserve_other:
        report.extend(preserve_other)
        with (output/'preprocessing_report.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            w.writeheader();w.writerows(report)
    # EESM23-only reruns must not wipe historical ANPHY conflict evidence.
    if 'ANPHY' in requested:
        (output/'anphy_annotation_conflicts.json').write_text(
            json.dumps(conflict_log,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    counts={ds:dict(Counter(r['status'] for r in report if r['dataset']==ds)) for ds in requested}
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),
             'records_attempted':len(report),'status_counts':counts,
             'created_epochs_this_run':sum(int(r['retained_epochs']) for r in report
                                           if r['dataset'] in requested and r['status']=='PROVISIONAL_CREATED'
                                           and str(r['retained_epochs']).isdigit()),
             'existing_epochs_skipped':sum(int(r['retained_epochs']) for r in report
                                           if r['dataset'] in requested and r['status']=='EXISTS_SKIPPED'
                                           and str(r['retained_epochs']).isdigit()),
             'certified_for_external_evaluation':False,
             'method':'Six channels F3 F4 C3 C4 O1 O2; 0.5-45Hz 4th-order zero-phase Butterworth; 128Hz polyphase resampling; 30s epochs; per-epoch per-channel z-scoring',
             'warnings':['RichSleep numeric XLSX stage mapping and EDF onset remain provisional even when human-readable TXT labels exist',
                         'EESM23 uses source BIDS recording-relative scoring onsets with no shift; missing-sensor EEG samples trigger epoch+12s-context exclusion without imputation',
                         'ANPHY L/N-A excluded and artifact matrices not applied; EPCTL08 - update.txt has provisional 1-based epoch-index conversion checked against EDF duration; other overlapping TXT intervals quarantined',
                         'Original EEG reference comparability to BOAS unverified',
                         'Outputs must not be used for final held-out metrics without scientific verification']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\n======== STEP 10 ALL-SIX PREPROCESSING SUMMARY ========')
    for ds in requested:print(f'{ds:<11} {counts[ds]}')
    print('New provisional epochs this run:',summary['created_epochs_this_run'],
          '| epochs in pre-existing NPZ:',summary['existing_epochs_skipped'])
    print('Saved:',output/'preprocessing_report.csv')
    print('NOT certified for final model evaluation.')
    return 0 if all(r['status']!='FAILED_REVIEW_REQUIRED' for r in report) else 2


# === PART B: NPZ TECHNICAL QC ===
import argparse


from collections import Counter, defaultdict


import csv


from datetime import datetime, timezone


import json


import math


from pathlib import Path


import re


import sys


import zipfile


import numpy as np


DATASETS = ('EESM17','Surrey','EESM23','ISRUC_III','ANPHY','RichSleep')


CHANNELS = ('F3','F4','C3','C4','O1','O2')


REQUIRED = ('X','y','original_indices','onset_seconds','channel_names',
            'dataset','applied_onset_shift_seconds','sfreq')


EPOCH_LENGTH = 3840


SAMPLE_RATE = 128.0


def pos(name: str):
    name = re.sub(r'(?i)^EEG\s*[-_]?\s*','',str(name).strip())
    for p in CHANNELS:
        if re.match(r'(?i)^'+p+r'(?=$|[\s._:-])',name):
            return p
    return None


def as_scalar(v):
    if np.asarray(v).size != 1:
        raise ValueError('expected scalar metadata, got shape='+str(np.asarray(v).shape))
    return np.asarray(v).item()


def read_step10_report(root:Path):
    p=root/'outputs/second_paper/external_preprocessing/preprocessing/preprocessing_report.csv'
    if not p.is_file():
        return p, []
    with p.open('r',newline='',encoding='utf-8-sig') as f:
        return p,list(csv.DictReader(f))


def inspect_npz(path:Path, expected_dataset:str, reference:dict|None, quick:bool):
    errors=[]; warnings=[]
    fields={'file_bytes':path.stat().st_size,'epochs':0,'shape':'', 'label_counts':'',
            'channels':'','sampling_hz':'','applied_shift_sec':'','mean_abs_max':'',
            'std_deviation_max':'','onset_min':'','onset_max':'',
            'unique_annotation_indices':'','scanned_epochs':0}
    try:
        with np.load(path, allow_pickle=False) as z:
            missing=sorted(set(REQUIRED)-set(z.files))
            if missing:
                return fields, ['MISSING_NPZ_KEYS:'+','.join(missing)], warnings
            x=z['X']; y=z['y']; idx=z['original_indices']; onset=z['onset_seconds']
            names=[str(s) for s in np.asarray(z['channel_names']).tolist()]
            ds=str(as_scalar(z['dataset']))
            sf=float(as_scalar(z['sfreq']))
            shift=float(as_scalar(z['applied_onset_shift_seconds']))
            fields.update(epochs=int(x.shape[0]) if x.ndim else 0,
                          shape=str(tuple(x.shape)), channels=' | '.join(names),
                          sampling_hz=sf,applied_shift_sec=shift)
            if x.ndim!=3 or tuple(x.shape[1:])!=(6,EPOCH_LENGTH):
                errors.append('BAD_X_SHAPE:'+str(x.shape))
            n=x.shape[0] if x.ndim else 0
            if n==0:errors.append('ZERO_EPOCHS')
            if x.dtype!=np.float32:errors.append('BAD_X_DTYPE:'+str(x.dtype))
            for key,arr in [('y',y),('original_indices',idx),('onset_seconds',onset)]:
                if arr.ndim!=1 or len(arr)!=n:
                    errors.append('BAD_'+key.upper()+'_LENGTH_OR_SHAPE:'+str(arr.shape))
            if y.dtype.kind not in 'iu':errors.append('LABEL_DTYPE_NOT_INTEGER')
            if y.ndim==1 and len(y)==n and n:
                count=np.bincount(y.astype(np.int64),minlength=5) if np.all((y>=0)&(y<=4)) else None
                if count is None:errors.append('LABEL_OUTSIDE_0_TO_4')
                else:fields['label_counts']=json.dumps(dict(zip(('W','N1','N2','N3','REM'),[int(q) for q in count])))
            if len(names)!=6 or [pos(s) for s in names]!=list(CHANNELS):
                errors.append('CHANNEL_ORDER_OR_NAME_MISMATCH')
            if ds!=expected_dataset:errors.append('DATASET_METADATA_MISMATCH:'+ds)
            if not math.isfinite(sf) or abs(sf-SAMPLE_RATE)>1e-7:errors.append('BAD_SFREQ')
            if not math.isfinite(shift):errors.append('BAD_APPLIED_SHIFT')
            if ds=='EESM23':
                if abs(shift)>1e-6:errors.append('EESM23_OBSOLETE_FIRST_ONSET_SHIFT_REPROCESS_REQUIRED')
                origin=(str(as_scalar(z['scoring_time_origin']))
                        if 'scoring_time_origin' in z.files else '')
                if origin!='BIDS_RECORDING_START':
                    errors.append('EESM23_BIDS_RECORDING_RELATIVE_ORIGIN_MISSING')
            if idx.ndim==1 and len(idx)==n:
                fields['unique_annotation_indices']=len(np.unique(idx))
                if len(np.unique(idx))!=n:errors.append('DUPLICATE_ANNOTATION_INDICES')
                if np.any(idx<0):errors.append('NEGATIVE_ANNOTATION_INDEX')
                if np.any(np.diff(idx)<=0):
                    # ANPHY source TXT rows can be out of chronological order.
                    # Their original row IDs remain unchanged for provenance;
                    # signal epochs are ordered by their physical onset instead.
                    if ds=='ANPHY':
                        warnings.append('ANPHY_SOURCE_ROW_INDICES_NONMONOTONIC_CHRONOLOGICAL_ONSETS_USED')
                    else:
                        errors.append('ANNOTATION_INDICES_NOT_INCREASING')
            if onset.ndim==1 and len(onset)==n:
                if not np.all(np.isfinite(onset)):
                    errors.append('NONFINITE_ONSETS')
                else:
                    fields['onset_min']=float(onset.min()) if n else ''
                    fields['onset_max']=float(onset.max()) if n else ''
                    if np.any(np.diff(onset)<29.95):errors.append('OVERLAPPING_OR_UNSORTED_ONSETS')
                    # Recorded EESM23 original absolute annotation onsets, not shifted EDF starts.
                    if np.any(onset-shift<-0.01):errors.append('NEGATIVE_SHIFTED_EPOCH_ONSET')
            if reference:
                recorded_path=str(reference.get('output','')).strip()
                if recorded_path and Path(recorded_path).name!=path.name:
                    warnings.append('STEP10_REPORT_OUTPUT_BASENAME_DIFFERS')
                expected_count=str(reference.get('retained_epochs','')).strip()
                if expected_count.isdigit() and int(expected_count)!=n:
                    errors.append('STEP10_RETAINED_EPOCH_COUNT_MISMATCH')
                hist=str(reference.get('stage_histogram','')).strip()
                if hist and fields['label_counts']:
                    try:
                        if json.loads(hist)!=json.loads(fields['label_counts']):
                            errors.append('STEP10_STAGE_COUNTS_MISMATCH')
                    except (ValueError,TypeError):warnings.append('STEP10_STAGE_HISTOGRAM_UNREADABLE')
                original_shift=str(reference.get('applied_onset_shift_seconds','')).strip()
                if original_shift:
                    try:
                        if abs(float(original_shift)-shift)>1e-3:
                            errors.append('STEP10_SHIFT_METADATA_MISMATCH')
                    except ValueError:warnings.append('STEP10_SHIFT_UNPARSEABLE')
            # np.load has already decompressed X to memory. Scan all by default, optionally a subset.
            if x.ndim==3 and x.shape[1:]==(6,EPOCH_LENGTH) and n:
                take=np.arange(n) if not quick else np.unique(np.linspace(0,n-1,min(n,16),dtype=int))
                chunk=16
                maximum_mean=0.0; maximum_std_diff=0.0; nonfinite=False; flat=False
                for off in range(0,len(take),chunk):
                    sub=x[take[off:off+chunk]]
                    if not np.isfinite(sub).all():nonfinite=True;continue
                    mu=sub.mean(axis=2,dtype=np.float64)
                    sd=sub.std(axis=2,dtype=np.float64)
                    maximum_mean=max(maximum_mean,float(np.max(np.abs(mu))))
                    maximum_std_diff=max(maximum_std_diff,float(np.max(np.abs(sd-1))))
                    if np.any(sd<0.01):flat=True
                fields['scanned_epochs']=len(take)
                fields['mean_abs_max']=maximum_mean
                fields['std_deviation_max']=maximum_std_diff
                if nonfinite:errors.append('NONFINITE_EEG_VALUES')
                if flat:errors.append('NEAR_FLAT_EEG_EPOCH')
                if maximum_mean>0.02:errors.append('Z_SCORE_MEAN_OUTSIDE_TOLERANCE')
                if maximum_std_diff>0.02:errors.append('Z_SCORE_STD_OUTSIDE_TOLERANCE')
                if quick:warnings.append('QUICK_MODE_SUBSAMPLED_EEG_VALUES')
            warnings.append('SCIENTIFIC_LABEL_REFERENCE_ALIGNMENT_NOT_CERTIFIED')
            assumptions=str((reference or {}).get('assumptions',''))
            if assumptions:warnings.append('STEP10_ASSUMPTIONS:'+assumptions)
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile) as exc:
        errors.append('NPZ_READ_FAILED:'+type(exc).__name__+':'+str(exc)[:150])
    except Exception as exc:
        errors.append('UNEXPECTED_NPZ_ERROR:'+type(exc).__name__+':'+str(exc)[:150])
    return fields,errors,warnings


def run_stage_11():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--all',action='store_true',help='Validate all six datasets (default)')
    ap.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    ap.add_argument('--quick',action='store_true',help='Subsample 16 epochs/NPZ for EEG-value checks')
    ap.add_argument('--max-files',type=int,default=0,help='Limit to first N NPZ files')
    args=ap.parse_args()
    root=args.project_root.resolve()
    base=root/'data/processed/external_paper2_reprocessed'
    if not base.is_dir():
        print('ERROR: processed directory not found:',base,file=sys.stderr);return 1
    report_path, step10=read_step10_report(root)
    if not step10:
        print('WARNING: Step 10 preprocessing report missing/empty:',report_path)
    reference_by_path={}
    expected_report=defaultdict(list)
    for r in step10:
        if r.get('dataset') not in args.datasets:continue
        output=str(r.get('output','')).strip()
        if output:
            reference_by_path[str(Path(output).resolve()).casefold()]=r
        expected_report[r.get('dataset')].append(r)
    paths=[]
    for dataset in args.datasets:
        paths.extend((dataset,p) for p in sorted((base/dataset).glob('*.npz')))
    if args.max_files>0:paths=paths[:args.max_files]
    print('\n=== STEP 11 EXTERNAL NPZ QUALITY CONTROL ===')
    print('NPZ files discovered:',len(paths),'| scan:', 'QUICK' if args.quick else 'FULL')
    print('Step 10 report rows:',len(step10))
    outdir=root/'outputs/second_paper/external_preprocessing/preprocessing_qc'
    outdir.mkdir(parents=True,exist_ok=True)
    rows=[];successes=Counter()
    for i,(ds,path) in enumerate(paths,1):
        ref=reference_by_path.get(str(path.resolve()).casefold())
        fields,errors,warnings=inspect_npz(path,ds,ref,args.quick)
        with np.load(path,allow_pickle=False) as _z:
            if 'signal_qc_scatter' not in _z.files:
                errors.append('MISSING_ALL_SIGNAL_QC_COVARIANCE')
                signal_n=''
            else:
                cov=np.asarray(_z['signal_qc_scatter'],dtype=np.float64)
                signal_n=int(np.asarray(_z['signal_qc_epoch_count']).item())
                if cov.shape!=(6,6) or not np.isfinite(cov).all() or signal_n<1:
                    errors.append('INVALID_ALL_SIGNAL_QC_COVARIANCE')
        state='QC_FAIL' if errors else 'QC_PASS_PROVISIONAL'
        successes[(ds,state)]+=1
        row={'dataset':ds,'recording':ref.get('recording','') if ref else '',
             'subject':ref.get('subject','') if ref else '',
             'file':str(path),'status':state,'signal_qc_epoch_count':signal_n,
             'step10_status':ref.get('status','') if ref else 'NOT_IN_REPORT',
             **fields,'errors':';'.join(errors),'warnings':';'.join(warnings),
             'scientific_eligibility':'NOT_CERTIFIED'}
        rows.append(row)
        print(f'[{i}/{len(paths)}] {ds} {path.name}: {state} epochs={fields["epochs"]}',flush=True)
    # Non-NPZ rows are explicitly tracked, not falsely classified as QC passes.
    missing_records=[]
    for r in step10:
        if r.get('dataset') not in args.datasets:continue
        src_status=str(r.get('status',''))
        if src_status=='FAILED_REVIEW_REQUIRED':
            missing_records.append({'dataset':r.get('dataset',''),'recording':r.get('recording',''),
                                    'subject':r.get('subject',''),'status':'STEP10_FAILED',
                                    'error':r.get('error','')})
        elif src_status in ('EXISTS_SKIPPED','PROVISIONAL_CREATED') and r.get('output'):
            if not Path(r['output']).is_file():
                missing_records.append({'dataset':r.get('dataset',''),'recording':r.get('recording',''),
                                        'subject':r.get('subject',''),'status':'MISSING_EXPECTED_NPZ',
                                        'error':r['output']})
    headers=['dataset','recording','subject','file','status','signal_qc_epoch_count','step10_status','epochs','shape',
             'label_counts','channels','sampling_hz','applied_shift_sec','file_bytes',
             'mean_abs_max','std_deviation_max','onset_min','onset_max',
             'unique_annotation_indices','scanned_epochs','errors','warnings','scientific_eligibility']
    with (outdir/'npz_qc_manifest.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=headers,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    with (outdir/'unresolved_step10_records.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['dataset','recording','subject','status','error']);writer.writeheader();writer.writerows(missing_records)
    counts={ds:{'qc_pass_provisional':successes[(ds,'QC_PASS_PROVISIONAL')],
                'qc_fail':successes[(ds,'QC_FAIL')],
                'step10_failures':sum(r['dataset']==ds and r['status']=='STEP10_FAILED' for r in missing_records),
                'scanned_npz':sum(d==ds for d,_ in paths)} for ds in args.datasets}
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),'root':str(root),
             'full_scan':not args.quick,'scanned_npz':len(paths),
             'qc_pass_provisional':sum(r['status']=='QC_PASS_PROVISIONAL' for r in rows),
             'qc_fail':sum(r['status']=='QC_FAIL' for r in rows),
             'total_saved_epochs':sum(int(r['epochs']) for r in rows if r['status']=='QC_PASS_PROVISIONAL'),
             'unresolved_step10_records':len(missing_records),
             'by_dataset':counts,'scientifically_certified_recordings':0,
             'caveat':'QC_PASS_PROVISIONAL only checks saved NPZ integrity. Stage mapping, referencing, time origins and artifact-mask application remain unverified.'}
    (outdir/'qc_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\n======== STEP 11 PREPROCESSING QC SUMMARY ========')
    for ds in args.datasets:print(f'{ds:<11} {counts[ds]}')
    print('Total QC-pass provisional NPZ:',summary['qc_pass_provisional'])
    print('Total QC-fail NPZ:',summary['qc_fail'])
    print('Technical QC-pass saved epochs:',summary['total_saved_epochs'])
    print('Outstanding Step 10 failures:',len(missing_records))
    print('Saved:',outdir/'npz_qc_manifest.csv')
    print('Scientific evaluation eligibility: NOT CERTIFIED')
    return 2 if summary['qc_fail'] else 0


# === PART C: SCIENTIFIC EVIDENCE REVIEW ===
import argparse


import csv


from collections import Counter, defaultdict


import json


from pathlib import Path


import re


import zipfile


from datetime import datetime, timezone


DATASETS=('EESM17','Surrey','EESM23','ISRUC_III','ANPHY','RichSleep')


FIVE={'W','N1','N2','N3','R'}


def loadcsv(path):
    if not path.is_file():
        raise FileNotFoundError('Required previous-step output missing: '+str(path))
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def savecsv(path, rows, fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def normpath(s):
    return str(s or '').replace('\\','/').casefold()


def num(v,default=None):
    try:return float(v)
    except (ValueError,TypeError):return default


def anphy_evidence(root):
    base=root/'data/extracted/external/ANPHY'
    out=[]
    for txt in sorted(base.rglob('*.txt')):
        counts=Counter();issues=[];prev=None;overlap=0;non30=0;bad=0;first=None;last=None
        with txt.open(encoding='utf-8-sig',errors='replace') as f:
            for line in f:
                p=line.split()
                if not p:continue
                counts[p[0].upper()]+=1
                if len(p)<3:bad+=1;continue
                start=num(p[1]);dur=num(p[2])
                if start is None or dur is None:bad+=1;continue
                if first is None:first=start
                last=start
                if abs(dur-30)>0.05:non30+=1
                if prev is not None and start < prev+29.95:overlap+=1
                prev=start
        edfs=sorted(txt.parent.glob('*.edf'))
        if len(edfs)!=1:issues.append('EDF_COUNT_'+str(len(edfs)))
        if overlap:issues.append('OVERLAPPING_OR_UNSORTED_'+str(overlap))
        if non30:issues.append('NON_30S_ROWS_'+str(non30))
        if bad:issues.append('BAD_ROWS_'+str(bad))
        if counts['L']:issues.append('L_UNRESOLVED_'+str(counts['L']))
        if counts['N/A']:issues.append('NA_UNSCORED_'+str(counts['N/A']))
        unknown=set(counts)-FIVE-{'L','N/A'}
        if unknown:issues.append('OTHER_CODES_'+','.join(sorted(unknown)))
        # .mat files are ARTIFACT evidence, not stage definitions; do not infer mask orientation.
        mat_files=list(base.rglob(txt.parent.name.replace('EPCTL','EPCTL')+'_artndxn.mat'))
        out.append({'txt':str(txt),'edf':str(edfs[0]) if len(edfs)==1 else '',
                    'recording_folder':str(txt.parent),'total_rows':sum(counts.values()),
                    'five_class_rows':sum(counts[s] for s in FIVE),
                    'L_rows':counts['L'],'NA_rows':counts['N/A'],
                    'codes':json.dumps(dict(sorted(counts.items()))),
                    'first_onset':first,'last_onset':last,
                    'overlap_or_unsorted':overlap,'non_30s_duration':non30,
                    'artifact_mat_unverified':'YES', 'issues':';'.join(issues)})
    return out



def anphy_mask_review(root):
    """Read-only provenance of ANPHY HDF5 masks, NOT artifact exclusions.

    Matching by canonical EPCTL number tolerates EPCTl03 capitalization and
    EPCTL01-2025 archive naming. Mask row/column alignment is not assumed.
    """
    base=root/'data/extracted/external/ANPHY'
    try:
        import h5py
    except ImportError:
        return [], 'H5PY_UNAVAILABLE: install h5py to inspect ANPHY mask shapes'
    def participant(p):
        match=re.search(r'EPCTL\s*0*(\d+)',p.as_posix(),re.I)
        return f'EPCTL{int(match.group(1)):02d}' if match else ''
    grouped=defaultdict(lambda:{'edf':[],'txt':[],'mat':[]})
    for path in base.rglob('*'):
        if not path.is_file():continue
        ext=path.suffix.lower()
        if ext not in ('.edf','.txt','.mat'):continue
        pid=participant(path)
        if not pid:continue
        if ext=='.mat' and 'artndxn' not in path.name.lower():continue
        grouped[pid][{'.edf':'edf','.txt':'txt','.mat':'mat'}[ext]].append(path)
    rows=[]
    for sid,group in sorted(grouped.items()):
        masks=group['mat']
        entry={'subject':sid,'edf_count':len(group['edf']),
               'txt_count':len(group['txt']),'mat_count':len(masks),
               'mask_shape':'','txt_rows':'','row_delta':'',
               'mask_ones':'','mask_zeros':'','decision':'',
               'note':'MASK_NOT_APPLIED; channel-column mapping and row indexing not certified'}
        if len(group['txt'])==1:
            with group['txt'][0].open(encoding='utf-8-sig',errors='replace') as handle:
                entry['txt_rows']=sum(bool(line.strip()) for line in handle)
        if not (len(group['edf'])==len(group['txt'])==len(masks)==1):
            entry['decision']='PAIRING_REVIEW'
        else:
            try:
                with h5py.File(masks[0],'r') as h:
                    if 'artndxn' not in h:raise ValueError('NO_ARTNDXN')
                    ds=h['artndxn']
                    shape=tuple(ds.shape)
                    entry['mask_shape']='x'.join(str(v) for v in shape)
                    if len(shape)!=2 or 83 not in shape:
                        entry['decision']='MASK_AXIS_REVIEW'
                    else:
                        nrows=shape[0] if shape[1]==83 else shape[1]
                        entry['row_delta']=int(entry['txt_rows'])-nrows
                        # 1 means acceptable by source convention, but precise indexing is unknown.
                        # Count aggregate values only; do not infer six-channel clean epochs.
                        counts=np.bincount(np.asarray(ds[:],dtype=np.uint8).reshape(-1),minlength=2)
                        entry['mask_zeros']=int(counts[0]);entry['mask_ones']=int(counts[1])
                        entry['decision']='ROW_COUNT_MATCH_UNVERIFIED' if entry['row_delta']==0 else 'ROW_OFFSET_UNVERIFIED'
            except Exception as exc:
                entry['decision']='MAT_READ_ERROR:'+type(exc).__name__
                entry['note']+=';'+str(exc)[:140]
        rows.append(entry)
    return rows, ''


def richsleep_text_evidence(root):
    zpath=root/'data/external/RichSleep/RichSleep_download.bin'
    if not zpath.is_file():return []
    result=[]
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if not re.search(r'(?i)(?:^|/)xn\d{3}-ann\.txt$',info.filename):continue
            lines=z.read(info).decode('utf-8-sig',errors='replace').splitlines()
            stripped=[line.strip() for line in lines if line.strip()]
            counts=Counter()
            for line in stripped:
                token=re.split(r'[\s,;]+',line)[0]
                counts[token]+=1
            result.append({'file':info.filename,'lines_nonempty':len(stripped),
                'tokens':json.dumps(dict(counts.most_common(15))),
                'first_3_lines': ' | '.join(stripped[:3])[:280],
                'note':'Source format must be reviewed before mapping XLSX numeric values'})
    return result


def run_stage_12():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument('--all',action='store_true',help='Review all six (default)')
    args=ap.parse_args();root=args.project_root.resolve()
    qc=loadcsv(root/'outputs/second_paper/external_preprocessing/preprocessing_qc/npz_qc_manifest.csv')
    prep=loadcsv(root/'outputs/second_paper/external_preprocessing/preprocessing/preprocessing_report.csv')
    failures=loadcsv(root/'outputs/second_paper/external_preprocessing/preprocessing_qc/unresolved_step10_records.csv')
    outdir=root/'outputs/second_paper/external_preprocessing/scientific_review';outdir.mkdir(parents=True,exist_ok=True)
    anphy=anphy_evidence(root)
    masks,mask_warning=anphy_mask_review(root)
    savecsv(outdir/'anphy_mask_review.csv', masks,
        ['subject','edf_count','txt_count','mat_count','mask_shape','txt_rows',
         'row_delta','mask_ones','mask_zeros','decision','note'])
    rich=richsleep_text_evidence(root)
    savecsv(outdir/'anphy_annotations.csv',anphy,['txt','edf','recording_folder','total_rows','five_class_rows','L_rows','NA_rows','codes','first_onset','last_onset','overlap_or_unsorted','non_30s_duration','artifact_mat_unverified','issues'])
    savecsv(outdir/'richsleep_text_evidence.csv',rich,['file','lines_nonempty','tokens','first_3_lines','note'])
    by_file={normpath(r.get('output')):r for r in prep if r.get('output')}
    by_basename=defaultdict(list)
    for p in prep:
        if p.get('output'):by_basename[Path(p['output']).name.casefold()].append(p)
    reviews=[];status=Counter()
    for q in qc:
        ds=q.get('dataset','');key=normpath(q.get('file'))
        pr=by_file.get(key)
        if pr is None:
            matches=by_basename.get(Path(q.get('file','')).name.casefold(),[])
            pr=matches[0] if len(matches)==1 else {}
        flags=[]
        if q.get('status')!='QC_PASS_PROVISIONAL':flags.append('TECHNICAL_QC_FAIL')
        if not pr:flags.append('STEP10_PROVENANCE_NOT_MATCHED')
        # Specific unresolved scientific conditions, grounded in Step10 implementation.
        if ds=='EESM17':flags+=['EEG_REFERENCE_EQUIVALENCE_UNVERIFIED','ABSOLUTE_LABEL_ALIGNMENT_UNVERIFIED']
        elif ds=='Surrey':flags+=['NUMERIC_CODEBOOK_APPLICABILITY_REVIEW','REFERENCED_CHANNELS_NOT_BOAS_EQUIVALENCE_VERIFIED','EDF_END_OVERRUN_POSSIBLE']
        elif ds=='EESM23':flags+=['BIDS_RECORDING_RELATIVE_SCORING_ONSET_SOURCE_DEFINED','SIGNAL_TO_ANNOTATION_CLOCK_REQUIRES_QC','M1_M2_REFERENCE_NOT_BOAS_EQUIVALENCE_VERIFIED']
        elif ds=='ISRUC_III':flags+=['A1_A2_REFERENCE_NOT_BOAS_EQUIVALENCE_VERIFIED','ABSOLUTE_LABEL_ALIGNMENT_UNVERIFIED']
        elif ds=='ANPHY':flags+=['ARTIFACT_MAT_NOT_APPLIED','L_STAGE_EXCLUDED_DEFINITION_UNVERIFIED','REFERENCE_EQUIVALENCE_UNVERIFIED']
        elif ds=='RichSleep':flags+=['NUMERIC_0_4_CODEBOOK_NOT_SOURCE_VERIFIED','XLSX_LABEL_START_AT_ZERO_ASSUMED','EDF_LABEL_DURATION_MISMATCH_POSSIBLE','REFERENCE_EQUIVALENCE_UNVERIFIED']
        else:flags.append('UNKNOWN_DATASET')
        shift=num(q.get('applied_shift_sec'),0)
        if shift and ds!='EESM23':flags.append('UNEXPECTED_NONZERO_SHIFT')
        # IMPORTANT: review flags are not reasons to erase technically valid data.
        decision='QC_FAIL' if q.get('status')!='QC_PASS_PROVISIONAL' else 'PROVISIONAL_NOT_ELIGIBLE'
        status[(ds,decision)]+=1
        reviews.append({'dataset':ds,'recording':pr.get('recording',q.get('recording','')),
          'subject':pr.get('subject',q.get('subject','')),'npz':q.get('file',''),
          'qc_status':q.get('status',''),'epochs':q.get('epochs',''),
          'stage_counts':q.get('label_counts',''),'applied_shift_sec':q.get('applied_shift_sec',''),
          'scientific_decision':decision,'flags':';'.join(dict.fromkeys(flags)),
          'source_assumptions':pr.get('assumptions',''),'review_note':'Do not calculate final evaluation metrics until flagged assumptions are resolved'})
    savecsv(outdir/'recording_review.csv',reviews,['dataset','recording','subject','npz','qc_status','epochs','stage_counts','applied_shift_sec','scientific_decision','flags','source_assumptions','review_note'])
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),
       'qc_recordings':len(reviews),'qc_pass_provisional':sum(r['qc_status']=='QC_PASS_PROVISIONAL' for r in reviews),
       'provisional_epochs':sum(int(r['epochs']) for r in reviews if str(r['epochs']).isdigit()),
       'step10_failures':len(failures),'anphy_txt_files':len(anphy),'anphy_mask_review_subjects':len(masks),'anphy_mask_warning':mask_warning,'richsleep_annotation_txt_files':len(rich),
       'by_dataset':{ds:{'qc_pass_provisional':status[(ds,'PROVISIONAL_NOT_ELIGIBLE')],
                             'qc_fail':status[(ds,'QC_FAIL')]} for ds in DATASETS},
       'scientifically_certified':0,
       'next_actions':{'ANPHY':'MAT flags are NOT APPLIED: row and channel alignment remain unverified; L excluded; EPCTL08 timeline needs review',
          'RichSleep':'Source-verify numeric stage mapping and label start times',
          'EESM23':'BIDS recording-relative onset definition source-verified; validate per-session clocks and discarded epochs',
          'Surrey':'Verify PSG scoring codebook and channel-reference selection',
          'EESM17':'Check sleep EDF vs derivative annotation provenance and references',
          'ISRUC_III':'Verify reference compatibility with BOAS'},
       'note':'This is a scientific evidence manifest, not a certification; files are not modified.'}
    (outdir/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('\n======== STEP 12 SCIENTIFIC REVIEW SUMMARY ========')
    for ds in DATASETS:print(f'{ds:<11} {summary["by_dataset"][ds]}')
    print('QC provisional recordings:',summary['qc_pass_provisional'])
    print('Saved provisional epochs:',summary['provisional_epochs'])
    print('ANPHY annotation TXT:',len(anphy),'ANPHY mask review:',len(masks),'RichSleep TXT:',len(rich))
    if mask_warning:print('ANPHY mask warning:',mask_warning)
    print('Still unresolved from Step10:',len(failures))
    print('SCIENTIFIC CERTIFICATION: 0 (requires source-based decisions)')
    print('Saved:',outdir)
    return 0


@contextmanager
def _argv_for_stage(arguments):
    original = sys.argv[:]
    sys.argv = [str(Path(__file__).name)] + arguments
    try:
        yield
    finally:
        sys.argv = original


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--all', action='store_true', help='Process and validate all six datasets (default)')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS), help='Select dataset(s) for preprocessing and QC')
    parser.add_argument('--plan', action='store_true', help='Show preprocessing plan only; do not write outputs')
    parser.add_argument('--max-recordings', type=int, default=0, help='Smoke test first N candidate recordings')
    parser.add_argument('--qc-only', action='store_true', help='Skip preprocessing; rerun technical QC and scientific review on existing NPZ')
    parser.add_argument('--reprocess', action='store_true',
                        help='Quarantine existing NPZ (to _superseded_<UTC>/) for the selected datasets and regenerate them; needs --datasets and --reason')
    parser.add_argument('--reason', default='', help='Why earlier NPZ are superseded (required with --reprocess)')
    parser.add_argument('--eesm23-timing-audit', action='store_true',
                        help='Read-only 20-session BIDS scoring clock and NPZ shift audit')
    parser.add_argument('--eesm23-identity-audit', action='store_true',
                        help='Read-only identity/provenance audit for all 20 EESM23 PSG nights')
    parser.add_argument('--eesm23-inventory', action='store_true',
                        help='Inspect all 10 EESM23 subjects x 2 scored PSG sessions; no preprocessing')
    parser.add_argument('--quick-qc', action='store_true', help='Sample 16 epochs per NPZ instead of validating every signal epoch')
    parser.add_argument('--max-qc-files', type=int, default=0, help='Limit number of NPZ files QC-scanned (smoke testing only)')
    parser.add_argument('--diagnose', action='store_true',
                        help='Explain why each Step 9 candidate does/does not have an NPZ; no processing')
    args = parser.parse_args()
    if args.diagnose:
        return diagnose_coverage(args.project_root.resolve(),
                                 tuple(DATASETS if args.all else args.datasets))
    if args.eesm23_timing_audit:
        return eesm23_timing_audit(args.project_root.resolve())
    if args.eesm23_inventory or args.eesm23_identity_audit:
        eesm23_session_inventory(args.project_root.resolve(),
                                 args.project_root.resolve()/'outputs/second_paper/external_preprocessing/preprocessing')
        return 0
    target = str(args.project_root.resolve())
    pre_args = ['--project-root', target, '--datasets'] + list(DATASETS if args.all else args.datasets)
    if args.max_recordings: pre_args += ['--max-recordings', str(args.max_recordings)]
    if args.reprocess:
        if args.all or set(args.datasets)==set(DATASETS):
            print('ERROR: --reprocess must name specific datasets, e.g. --datasets Surrey. '
                  'Refusing to supersede all six cohorts at once.',file=sys.stderr)
            return 1
        if not args.reason.strip():
            print('ERROR: --reprocess requires --reason "..."',file=sys.stderr);return 1
        pre_args += ['--reprocess','--reason',args.reason]
    if args.plan:
        with _argv_for_stage(pre_args + ['--plan']):
            return run_stage_10()
    if args.qc_only:
        processed_root = args.project_root.resolve()/'data/processed/external_paper2_reprocessed'
        npz_files = list(processed_root.glob('*/*.npz')) if processed_root.is_dir() else []
        if not npz_files:
            print('ERROR: --qc-only requires existing preprocessed NPZ files under '
                  f'{processed_root}; run a successful preprocessing pass first.',
                  file=sys.stderr)
            return 2
    pre_code = 0
    if not args.qc_only:
        with _argv_for_stage(pre_args):
            pre_code = run_stage_10()
    if pre_code == 3:
        print('IDENTITY SAFETY STOP: no downstream QC/review reports rewritten.')
        return 3
    qc_args = ['--project-root', target, '--datasets'] + list(DATASETS)
    if args.quick_qc: qc_args.append('--quick')
    if args.max_qc_files: qc_args += ['--max-files', str(args.max_qc_files)]
    with _argv_for_stage(qc_args):
        qc_code = run_stage_11()
    if qc_code:
        print('ERROR: Step 11 QC failed; skipping Step 12 scientific review.',
              file=sys.stderr)
        return 2
    # Stage 12 evidence report expects all six QC reports, even if some NPZ remain provisional.
    if args.max_qc_files or args.max_recordings:
        print('WARNING: smoke-test partial-run scientific review may omit NPZ results.')
    with _argv_for_stage(['--project-root', target, '--all']):
        sci_code = run_stage_12()
    print('\n======== UNIFIED STEP 10 PREPROCESSING + QC + SCIENTIFIC REVIEW ========')
    print('Preprocessing return code:', pre_code, '| Technical QC return code:', qc_code,
          '| Scientific review return code:', sci_code)
    print('Paper 2 provisional data: data/processed/external_paper2_reprocessed/')
    print('QC: outputs/second_paper/external_preprocessing/preprocessing_qc/npz_qc_manifest.csv')
    print('Scientific review: outputs/second_paper/external_preprocessing/scientific_review/recording_review.csv')
    print('Scientific clearance: NOT AUTOMATICALLY CERTIFIED')
    # Preprocessing code 2 explicitly means some recordings need source review.
    # That's an expected audited outcome for this dataset, not a script crash.
    # Technical QC or scientific-review failures still propagate as nonzero exit.
    if pre_code == 2:
        print('REVIEW REQUIRED: some source recordings were not processed; see preprocessing_report.csv')
    if pre_code not in (0, 2) or qc_code or sci_code:
        return 2
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except FileNotFoundError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        raise SystemExit(2) from None
