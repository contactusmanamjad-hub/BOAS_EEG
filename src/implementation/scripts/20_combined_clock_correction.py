#!/usr/bin/env python3
"""Apply the frozen unified clock plan. Reuse 91 caches; regenerate 17 Surrey caches."""
import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/second_paper'
RAW = ROOT / 'data/raw/external/Surrey'
SCRIPT = ROOT / 'scripts/10_external_preprocess.py'
PROTOCOL = BASE / 'external_evaluation/six_cohort_five_seed_L1_partial_coral_v1/FROZEN_EXTERNAL_PROTOCOL.json'
REPORT = BASE / 'external_preprocessing/preprocessing/preprocessing_report.csv'
PLAN = BASE / 'external_clock_correction/unified_clock_QC_v1_duiwoup7/FROZEN_CLOCK_CORRECTION_PLAN.json'
PLAN_HASH = '5550b9d15edffd62b46bd679a31108f92bf6566c74a6cf5d161685d4e812784f'
OFFSETS = dict(zip(('sub-%03d' % i for i in [1,3,4,6,8,9,10,11,12,13,14,15,19,24,25,26,27,28,29]),
                   [-19,-1,-19,-11,-22,-19,-20,0,-12,-24,-25,0,-5,-10,-17,-1,-12,-19,-23]))
STAGE = {1:0,2:4,3:1,4:2,5:3}
TEXT = {1:'WAKE',2:'REM',3:'N1',4:'N2',5:'N3',6:'A',8:'ARTEFACT'}
QC = ['signal_qc_scatter','signal_qc_epoch_count','signal_qc_sample_count',
      'signal_qc_grid_offset_seconds','signal_qc_policy','signal_qc_exclusion_counts']
MONTAGE = ['channel_names','channel_reference_mode','source_channel_picks','channel_derivation_matrix']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.item() if isinstance(v,np.generic) else str(v)), encoding='utf-8')
    tmp.replace(path)


def profile_rows(path):
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    header = next(v.split(':',1)[1].strip() for v in lines if v.startswith('Start Time:'))
    first = datetime.strptime(header, '%d/%m/%Y %H:%M:%S')
    day = first.date()
    times, stages = [], []
    for line in lines:
        if ';' not in line:
            continue
        left, stage = map(str.strip, line.split(';',1))
        left = left.replace(',','.')
        if ' ' in left:
            fmt = '%d.%m.%Y %H:%M:%S' + ('.%f' if left.count('.') > 2 else '')
            t = datetime.strptime(left, fmt)
            day = t.date()
        else:
            clock = datetime.strptime(left, '%H:%M:%S' + ('.%f' if '.' in left else '')).time()
            t = datetime.combine(day, clock)
            if times and t < times[-1]:
                assert (times[-1]-t).total_seconds() > 12*3600, path
                day += timedelta(days=1)
                t = datetime.combine(day, clock)
        times.append(t)
        stages.append(stage.upper())
    assert times and times[0] == first, path
    assert all((b-a).total_seconds()==30 for a,b in zip(times,times[1:])), path
    return times, stages


def verify_origin(raw, path):
    # Recheck raw EDF+ first timekeeping TAL; must be zero as audited.
    with path.open('rb') as f:
        fixed = f.read(256)
        n = int(fixed[252:256]); size = int(fixed[184:192])
        h = f.read(size-256)
        names = [h[i*16:(i+1)*16].decode('latin1').strip() for i in range(n)]
        counts = [int(h[216*n+i*8:216*n+(i+1)*8]) for i in range(n)]
        rates = dict(zip(names, [c/float(fixed[244:252]) for c in counts]))
        f.seek(size)
        offsets = []
        for name,count in zip(names,counts):
            data = f.read(2*count)
            if 'annotation' in name.lower():
                match = re.match(rb'^([+-]\d+(?:\.\d+)?)\x14\x14', data)
                if match:
                    offsets.append(float(match.group(1)))
    assert offsets and all(t==0 for t in offsets), (path, offsets)
    assert raw.first_time==0 and raw.info['meas_date'] is not None, path
    return raw.info['meas_date'].replace(tzinfo=None), rates


def verify_identity(identity):
    path = Path(identity['path'])
    st = path.stat()
    assert st.st_size == identity['bytes'] and st.st_mtime_ns == identity['mtime_ns'], path
    assert sha(path) == identity['sha256'], path
    return path


def main():
    assert sha(PLAN) == PLAN_HASH, 'Frozen plan hash mismatch'
    plan = json.loads(PLAN.read_text())
    assert plan['status'] == 'CLOCK_DECISIONS_FROZEN_PENDING_REGENERATION'
    assert plan['recordings']==108 and plan['participants']==101 and plan['original_epochs']==110084
    assert plan['action_counts']=={'REUSE_ORIGINAL':82,'REGENERATE_CLOCK_CORRECTED':17,'REUSE_VERIFIED_CORRECTION':9}
    assert plan['model_predictions_used_for_offset_selection'] is False
    for key, path in [('original_protocol',PROTOCOL),('preprocessing_script',SCRIPT),('original_preprocessing_report',REPORT)]:
        assert verify_identity(plan[key]).resolve()==path.resolve(), key
    verify_identity(plan['eesm17_correction_manifest'])
    for identity in plan['scientific_qc_reports']:
        verify_identity(identity)
    plan_by_file = {Path(e['original_file']).resolve():e for e in plan['records']}
    assert len(plan_by_file)==108
    print('Verifying all frozen original and reused corrected NPZ inputs...',flush=True)
    for i,e in enumerate(plan['records'],1):
        print(f"[input {i}/108] {e['dataset']} {e['subject']} {e['action']}",flush=True)
        assert verify_identity(e['original_identity']).resolve()==Path(e['original_file']).resolve()
        if e['action']=='REUSE_VERIFIED_CORRECTION':
            assert verify_identity(e['selected_identity']).resolve()==Path(e['selected_file']).resolve()
        elif e['action']=='REUSE_ORIGINAL':
            assert e['selected_identity']==e['original_identity'] and e['selected_file']==e['original_file']
        else:
            assert e['dataset']=='Surrey' and e['selected_file'] is None
    mne.set_log_level('ERROR')
    spec = importlib.util.spec_from_file_location('surrey_original_preprocessing', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    src = inspect.getsource(mod.process_recording)
    assert 'start=onset-shift' in src.replace(' ','') and 'onsets.append(original_onset)' in src
    args = argparse.Namespace()
    with REPORT.open(encoding='utf-8-sig') as f:
        rows = sorted([r for r in csv.DictReader(f) if r['dataset']=='Surrey'],key=lambda r:r['subject'])
    assert len(rows)==19 and set(r['subject'] for r in rows)==set(OFFSETS)
    p = json.loads(PROTOCOL.read_text())
    frozen = {Path(r['file']).resolve():r for r in p['records']}
    assert len(frozen)==108 and set(frozen)==set(plan_by_file)
    for path, e in plan_by_file.items():
        assert frozen[path]['stamp']['bytes']==e['original_identity']['bytes'] and frozen[path]['stamp']['mtime_ns']==e['original_identity']['mtime_ns'], path
    codebook = json.loads((RAW/'task-sleep_acq-psgScoring_events.json').read_text())['staging']['Levels']
    assert all(codebook[str(k)].upper()==v for k,v in TEXT.items())
    parent = PLAN.parent
    out = Path(tempfile.mkdtemp(prefix='combined_preprocessing_v1_',dir=parent))
    (out/'Surrey').mkdir()
    print('Output directory:',out,flush=True)
    results = []
    for i,r in enumerate(rows,1):
        subject = r['subject']; delta = OFFSETS[subject]
        oldpath = Path(r['output']).resolve(); entry = frozen[oldpath]
        assert oldpath.stat().st_size==entry['stamp']['bytes'] and oldpath.stat().st_mtime_ns==entry['stamp']['mtime_ns'], subject
        decision = plan_by_file[oldpath]
        assert decision['dataset']=='Surrey' and decision['subject']==subject
        assert decision['clock_offset_seconds']==delta
        assert decision['action']==('REGENERATE_CLOCK_CORRECTED' if delta else 'REUSE_ORIGINAL')
        oldhash = decision['original_identity']['sha256']
        edf = RAW/r['recording']; ann = RAW/r['annotation']
        evidence=decision['source_correction_evidence']
        assert edf.resolve()==Path(evidence['edf_path']).resolve()
        assert edf.stat().st_size==evidence['edf_bytes'] and edf.stat().st_mtime_ns==evidence['edf_mtime_ns']
        with edf.open('rb') as f: assert hashlib.sha256(f.read(256)).hexdigest()==evidence['edf_fixed_header_sha256']
        for k in ['sleep_profile','markers','scoring_tsv']: verify_identity(evidence[k])
        assert ann.resolve()==Path(evidence['scoring_tsv']['path']).resolve()
        assert 'psgscoring' in ann.name.lower() and edf.name.lower().endswith('_psg.edf')
        profiles = [f for f in edf.parent.glob('*.txt') if 'sleep profile_psg' in f.name.lower()]
        assert len(profiles)==1, subject
        profile = profiles[0]
        assert profile.resolve()==Path(evidence['sleep_profile']['path']).resolve()
        times, texts = profile_rows(profile)
        tsv = pd.read_csv(ann,sep='\t')
        assert len(tsv)==len(times)
        codes = tsv.staging.to_numpy(dtype=int)
        assert all(TEXT[int(k)]==v for k,v in zip(codes,texts)), subject
        onsets = tsv.onset.to_numpy(dtype=float)
        raw = mne.io.read_raw_edf(str(edf),preload=False,verbose='ERROR')
        try:
            start,rates = verify_origin(raw,edf)
            duration = raw.n_times/float(raw.info['sfreq'])
            corrected = np.array([(t-start).total_seconds() for t in times])
            assert np.allclose(corrected-onsets,delta,atol=1e-8,rtol=0), subject
            with np.load(oldpath,allow_pickle=False) as old:
                old_ix = old['original_indices']; old_y=old['y']; picks=old['source_channel_picks'].tolist()
                assert np.array_equal(old['channel_derivation_matrix'],np.eye(6))
                assert np.array_equal(old_y,[STAGE[int(k)] for k in codes[old_ix]])
                assert np.array_equal(old['onset_seconds'],onsets[old_ix])
                assert set(rates[k] for k in picks)==({128.} if i<=11 else {256.}), (subject,rates)
                old_qc = {k:old[k] for k in QC}
                old_montage = {k:old[k] for k in MONTAGE}
            # Audit corrected epochs touching the known flat sub-008 interval.
            flat_overlap = []
            if subject=='sub-008':
                for j,t in enumerate(corrected):
                    overlap = max(0.,min(t+30,6390.)-max(t,6360.))
                    if overlap>0 and int(codes[j]) in STAGE and t>=0 and t+30<=duration:
                        a=int(round(t*raw.info['sfreq'])); b=int(round((t+30)*raw.info['sfreq']))
                        sig=raw.get_data(picks=picks,start=a,stop=b)*1e6
                        flat_overlap.append({'index':j,'onset':float(t),'overlap_known_flat_seconds':float(overlap),
                                             'raw_min_std_uV':float(sig.std(axis=1).min())})
        finally:
            raw.close()
        eligible = np.isin(codes,list(STAGE)) & (corrected>=0) & (corrected+30<=duration+0.005)
        candidates=set(np.flatnonzero(eligible).tolist())
        print(f'[{i}/19] {subject} | delta={delta:+d}s | candidates={len(candidates)}',flush=True)
        if delta==0:
            dest=oldpath; status='REUSED_ZERO_OFFSET'; result=None
        else:
            dest=out/'Surrey'/oldpath.name
            with mod.recording_sources(ROOT,r,out) as (source,labels):
                assert Path(source).resolve()==edf.resolve(), subject
                labels=list(labels)
                assert len(labels)==len(tsv), subject
                for j,(idx,t,d,stage,code) in enumerate(labels):
                    assert idx==j and abs(t-onsets[j])<1e-8, (subject,j)
                    if int(codes[j]) in STAGE:
                        assert abs(d-30)<0.05, (subject,j,d)
                    assert stage==STAGE.get(int(codes[j])), (subject,j,stage,codes[j])
                corrected_labels=[(idx,float(corrected[idx]),d,stage,code) for idx,t,d,stage,code in labels]
                result=mod.process_recording(Path(source),corrected_labels,'Surrey',0.,dest,args)
                assert result['status']=='PROVISIONAL_CREATED',result
            status='REGENERATED'
        with zipfile.ZipFile(dest) as z:
            assert z.testzip() is None, subject
        with np.load(dest,allow_pickle=False) as new:
            ix=new['original_indices']; y=new['y']; x=new['X']; onset=new['onset_seconds']
            assert x.shape==(len(ix),6,3840) and x.dtype==np.float32 and np.isfinite(x).all(),subject
            assert len(ix)>0 and np.all(np.diff(ix)>0) and set(ix.tolist())<=candidates,subject
            assert np.array_equal(y,[STAGE[int(k)] for k in codes[ix]]),subject
            assert np.allclose(onset,corrected[ix],atol=1e-8,rtol=0),subject
            assert float(new['sfreq'])==128 and float(new['applied_onset_shift_seconds'])==0,subject
            assert np.max(np.abs(x.mean(axis=2)))<1e-4 and np.max(np.abs(x.std(axis=2)-1))<1e-4,subject
            assert all(np.array_equal(new[k],old_montage[k]) for k in MONTAGE),subject
            qc_equal=all(np.array_equal(new[k],old_qc[k]) for k in QC)
            scatter_diff=float(np.max(np.abs(new['signal_qc_scatter']-old_qc['signal_qc_scatter'])))
            for f in flat_overlap:
                f['retained_after_original_qc']=f['index'] in set(ix.tolist())
            old_set=set(old_ix.tolist()); new_set=set(ix.tolist())
            if delta==0:
                assert np.array_equal(ix,old_ix) and np.array_equal(y,old_y)
            item=dict(dataset='Surrey',subject=subject,original_file=str(oldpath),corrected_file=str(dest),
                      status=status,offset_seconds=delta,internal_shift_seconds=0.,actual_duration_seconds=duration,
                      original_epochs=len(old_ix),corrected_epochs=len(ix),candidate_epochs=len(candidates),
                      added_indices=sorted(new_set-old_set),removed_indices=sorted(old_set-new_set),
                      eligible_but_excluded_indices=sorted(candidates-new_set),
                      label_free_qc_unchanged=qc_equal,scatter_max_abs_difference=scatter_diff,
                      native_eeg_hz=rates[picks[0]],signal_qc_epochs=int(new['signal_qc_epoch_count']),
                      scoring_sha256=sha(ann),profile_sha256=sha(profile),original_npz_sha256=oldhash,
                      corrected_npz_sha256=sha(dest),original_replaced=False,preprocessing_result=result,
                      known_flat_overlap=flat_overlap)
        assert sha(oldpath)==oldhash,subject
        assert qc_equal and scatter_diff==0, (subject,'Label-free covariance or QC changed')
        results.append(item)
        print('  retained:',item['corrected_epochs'],'added:',item['added_indices'],'removed:',item['removed_indices'],
              'QC identical:',qc_equal,'scatter difference:',scatter_diff,flush=True)
        if flat_overlap: print('  Known flat interval overlap:',flat_overlap,flush=True)
        save(out/'reprocessing_progress.json',results)
    df=pd.DataFrame(results)
    assert len(df)==19 and df.original_epochs.sum()==26642 and df.candidate_epochs.sum()==26687
    total=int(df.corrected_epochs.sum()); qc_ok=bool(df.label_free_qc_unchanged.all())
    flat_review=any(f['retained_after_original_qc'] for r in results for f in r['known_flat_overlap'])
    df.to_csv(out/'Surrey_clock_correction_report.csv',index=False)
    manifest=dict(dataset='Surrey',version='absolute_profile_v1',original_protocol_sha256=sha(PROTOCOL),
                  preprocessing_script_sha256=sha(SCRIPT),correction_script_sha256=sha(Path(__file__)),
                  clock_correction='original_PSG_profile_timestamp_minus_EDF_start',
                  model_predictions_used_for_selection=False,recordings=19,regenerated=17,reused=2,
                  original_epochs=26642,corrected_epochs=total,candidate_epochs=26687,
                  label_free_qc_unchanged=qc_ok,known_flat_overlap_review_required=flat_review,
                  original_files_modified=False,model_checkpoints_modified=False,
                  scientific_status='SOURCE_SUPPORTED_CLOCK_CORRECTION_EXPLORATORY',records=results)
    save(out/'SURREY_CLOCK_CORRECTION_COMPLETED.json',manifest)
    surrey_results={r['original_file']:r for r in results}
    selected=[]
    for e in plan['records']:
        item=dict(e)
        if e['dataset']=='Surrey':
            r=surrey_results[e['original_file']]
            item['selected_file']=r['corrected_file']
            item['selected_epochs']=r['corrected_epochs']
            dest=Path(item['selected_file'])
            st=dest.stat()
            item['selected_identity']={'path':str(dest.resolve()),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':r['corrected_npz_sha256']}
            item['surrey_regeneration_evidence']=r
        selected.append(item)
    assert len(selected)==108 and len({e['selected_file'] for e in selected})==108
    assert all(e['selected_epochs']>0 for e in selected)
    selected_total=sum(e['selected_epochs'] for e in selected)
    assert selected_total==110083-26642+total
    cohort_summary=pd.DataFrame(selected).groupby('dataset').agg(recordings=('subject','size'),participants=('subject','nunique'),original_epochs=('original_epochs','sum'),selected_epochs=('selected_epochs','sum')).reset_index()
    cohort_summary.to_csv(out/'combined_population_summary.csv',index=False)
    pd.DataFrame(selected)[['dataset','subject','source_recording','original_file','selected_file','original_epochs','selected_epochs','clock_offset_seconds','action']].to_csv(out/'combined_selected_recordings.csv',index=False)
    save(out/'COMBINED_PREPROCESSING_COMPLETED.json',dict(protocol_version=plan['protocol_version'],frozen_plan_path=str(PLAN),frozen_plan_sha256=PLAN_HASH,correction_script_sha256=sha(Path(__file__)),original_protocol_sha256=sha(PROTOCOL),recordings=108,participants=101,original_epochs=110084,selected_epochs=selected_total,action_counts=plan['action_counts'],label_free_qc_unchanged=qc_ok,known_flat_overlap_review_required=flat_review,status='REVIEW_REQUIRED_BEFORE_INFERENCE' if flat_review else 'PREPROCESSING_COMPLETE_PENDING_REVIEW',original_files_modified=False,model_predictions_used=False,scientific_limitations=plan['scientific_limitations'],planned_sensitivity_analyses=plan['planned_sensitivity_analyses'],records=selected))
    print('\n=== COMBINED POPULATION SUMMARY ===')
    print(cohort_summary.to_string(index=False))
    print('\n=== SURREY CLOCK CORRECTION SUMMARY ===')
    print(df[['subject','offset_seconds','status','original_epochs','candidate_epochs','corrected_epochs',
              'added_indices','removed_indices','label_free_qc_unchanged','scatter_max_abs_difference']].to_string(index=False))
    print('\n=== FINAL STATUS ===')
    print('Regenerated: 17; reused: 2; corrected Surrey epochs:',total)
    print('External total including EESM17 correction:',110083-26642+total)
    print('All label-free QC unchanged:',qc_ok)
    print('Known flat overlap review required:',flat_review)
    print('No original files overwritten; no model inference or training.')
    print('Combined manifest:',out/'COMBINED_PREPROCESSING_COMPLETED.json')
    print('Combined manifest SHA256:',sha(out/'COMBINED_PREPROCESSING_COMPLETED.json'))
    print('Results saved:',out)
    if not qc_ok or flat_review:
        print('REVIEW REQUIRED before corrected inference.')
    else:
        print('Clock correction ready for review before inference.')

if __name__=='__main__':
    main()
