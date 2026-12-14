"""Reproduce manuscript population tables from audited metadata, not raw EEG."""
from pathlib import Path
import json

EVIDENCE = Path('archive/publication_evidence/revision_02')
STAGES = ['wake', 'N1', 'N2', 'N3', 'REM']
PARTITIONS = ['train', 'validation', 'test']


def load_metadata(root, d, reg, record, inside):
    import pandas as pd
    import numpy as np
    from .visualization import need, sha, acquisition_table
    pins_path = root/'configs/publication_metadata_inputs.json'
    pins = json.loads(record(pins_path, '8a228ecd16d6fa5993a6a5f08233a36c86ce69e1a3a403cf9bd0fe1a70de281b').read_text())
    need(pins['schema']==1, 'Invalid metadata input schema')
    def pinned(rel):
        rel = str(rel)
        return record(root/rel, pins['files'][rel])
    def read(name):
        return pd.read_csv(pinned(EVIDENCE/name), dtype={'participant_id':str,'pid':str})
    def registered(entry):
        return record(inside(root,entry['path']),entry['sha256'])
    keys = ['participant_id','pid','split']
    def same(a,b,columns):
        pd.testing.assert_frame_equal(a[columns].sort_values(columns[:1]).reset_index(drop=True), b[columns].sort_values(columns[:1]).reset_index(drop=True),check_dtype=False)
    split = pd.read_csv(registered(reg['protocols']['source_split']),dtype=str)
    need(len(split)==128 and split.pid.nunique()==100 and split.participant_id.is_unique and not split[keys].isna().any().any() and split.groupby('pid').split.nunique().eq(1).all(), 'Invalid source split or participant leakage')
    need(set(split.split)==set(PARTITIONS),'Unexpected partitions')
    manifest = read('boas_recording_manifest.csv')
    prep = read('boas_preprocessing_manifest.csv')
    acquisition = read('boas_psg_acquisition.csv')
    for a in [manifest,prep,acquisition]:
        need(a.participant_id.is_unique,'Duplicate recording in metadata')
        same(a,split,keys)
    need(manifest.edf_relpath.str.endswith('_acq-psg_eeg.edf').all(),'Non-PSG source recording')
    paths = manifest.set_index('participant_id').edf_relpath.map(lambda s: str(Path('data/raw/BOAS')/Path(s).with_suffix('.json')))
    need(acquisition.set_index('participant_id').sidecar.eq(paths).all(),'PSG sidecar identity mismatch')
    need(acquisition.sidecar_sha256.str.fullmatch('[0-9a-f]{64}').all(),'Invalid sidecar digest')
    need(acquisition.native_hz.eq(256).all() and acquisition.eeg_reference.eq('M1 (left mastoid)').all(),'Unexpected BOAS acquisition metadata')
    # Geometry intentionally excludes the held-out partition.
    g=json.loads(registered(reg['protocols']['temporal_geometry']).read_text())
    need(g['split_sha256']==reg['protocols']['source_split']['sha256'] and g['boas_test_used'] is False,'Source geometry protocol mismatch')
    rows=[]
    def row(rec,pid,part,labels):
        y=np.asarray(labels)
        need(y.ndim==1 and len(y)>0 and np.isin(y,range(5)).all(),'Invalid source labels')
        hist=np.bincount(y.astype(int),minlength=5)
        return dict(participant_id=rec,pid=str(pid),split=part,valid_epochs=len(y),**dict(zip(STAGES,hist)))
    for r in g['records']:
        need(r['partition'] in ('train','validation') and r['epochs']==len(r['labels'])==len(r['original_indices'])==len(r['onsets']),'Source geometry epoch mismatch')
        rows.append(row(r['recording'],r['pid'],r['partition'],r['labels']))
    # The source replay already verifies every seed against this reference population.
    sp=root/'configs/publication_source_inputs.json'
    source_pins=json.loads(record(sp,'cb1727c24dea58a3efd0f5192c635f47a69b911d8366c79e4e8c33a85b52be08').read_text())
    rel='archive/frozen_experiments/boas_heldout/optimized_five_seed_L1_v1/seed_7/paired_epoch_predictions.csv'
    pred=pd.read_csv(record(root/rel,source_pins['files'][rel]),dtype={'recording':str,'pid':str})
    need(not pred.duplicated(['recording','original_index']).any() and not pred[['recording','pid','true_stage']].isna().any().any(),'Invalid test population')
    for (rec,pid),a in pred.groupby(['recording','pid']):
        rows.append(row(rec,pid,'test',a.true_stage))
    counts=pd.DataFrame(rows)
    need(counts.participant_id.is_unique,'Duplicate source geometry recording')
    same(counts,split,keys)
    same(counts,prep,keys+['valid_epochs',*STAGES])
    counts=counts.merge(acquisition[['participant_id','native_hz','eeg_reference']],on='participant_id',validate='one_to_one')
    parts=counts.groupby('split').agg(participants=('pid','nunique'),recordings=('participant_id','size'),epochs=('valid_epochs','sum')).loc[PARTITIONS].reset_index()
    need(parts[['participants','recordings','epochs']].values.tolist()==[[70,92,85527],[15,19,17187],[15,17,17045]],'Historical partition mismatch')
    parts=pd.concat([parts,pd.DataFrame([dict(split='total',participants=counts.pid.nunique(),recordings=len(counts),epochs=counts.valid_epochs.sum())])],ignore_index=True)
    # Check the registered strict-QC recording inventory, including actual processed rate and derivation type.
    m=registered(reg['experiments']['E15.2a']['manifest']); mm=json.loads(m.read_text())
    signal=pd.read_csv(record(m.parent/'recording_signal_metadata.csv',mm['files']['recording_signal_metadata.csv']))
    need(not signal.duplicated(['dataset','recording']).any() and signal.processed_sfreq_hz.eq(128).all(),'External signal inventory mismatch')
    ext=signal.groupby('dataset').agg(recordings=('recording','size'),participants=('subject','nunique'),epochs=('strict_epochs','sum')).reset_index()
    cc=d['cohort_characteristics.csv']
    same(ext,cc,['dataset','recordings','participants','epochs'])
    acq=acquisition_table(cc)
    expected_modes={k:('RECONSTRUCTED_MASTOID' if k in ('ANPHY','EESM17','EESM23') else 'DIRECT_CROSS_MASTOID') for k in ext.dataset}
    need(signal.reference_mode.eq(signal.dataset.map(expected_modes)).all(),'External montage mode mismatch')
    # Native rates are absent from this registered signal inventory. Preserve the existing curated values explicitly.
    acq['native_rate_evidence']='Curated earlier acquisition audits; not independently recoverable from registered signal metadata'
    inv=pd.read_csv(pinned(EVIDENCE/'eesm23_session_inventory.csv'))
    selected=inv[inv.status=='NPZ_WITH_BIDS_PROVENANCE_PROVISIONAL']
    need(len(selected)==17 and selected.subject.nunique()==10 and selected.sfreq.eq(250).all(),'EESM23 inventory mismatch')
    acq.loc[acq.dataset=='EESM23','native_rate_evidence']='Archived session inventory: 17 selected sessions at 250 Hz'
    fields=['dataset','participants','recordings','epochs','native_hz','processed_hz','source_reference','selected_montage','native_rate_evidence']
    source=dict(dataset='BOAS',participants=counts.pid.nunique(),recordings=len(counts),epochs=counts.valid_epochs.sum(),native_hz=str(int(acquisition.native_hz.iloc[0])),processed_hz=128,source_reference=acquisition.eeg_reference.iloc[0],selected_montage='Six PSG EEG channels, as recorded',native_rate_evidence='128 audited PSG sidecars; EEGReference is the reported acquisition metadata')
    inventory=pd.concat([pd.DataFrame([source]),acq[fields]],ignore_index=True)[fields]
    d['publication_dataset_inventory']=inventory
    d['publication_partition_inventory']=parts
    d['publication_external_acquisition']=acq
    print('Metadata replay: 128 BOAS recordings, 100 PIDs, 119759 epochs; 108 external recordings, 101 cohort-specific PIDs, 110060 strict-QC epochs verified',flush=True)


def metadata_tables(d, table, src):
    inv=d['publication_dataset_inventory']; parts=d['publication_partition_inventory']
    src(inv,'dataset_inventory_with_acquisition_evidence')
    src(parts,'boas_partition_counts')
    t=inv[['dataset','participants','recordings','epochs','native_hz','selected_montage']].rename(columns={'dataset':'Dataset','participants':'Participants','recordings':'Rec.','epochs':'Epochs','native_hz':'Native Hz','selected_montage':'EEG derivation'})
    t['Dataset']=t.Dataset.replace({'ISRUC_III':'ISRUC III'})
    t.loc[t.Dataset=='BOAS','EEG derivation']='Six PSG EEG (M1 reported)'
    table(t,'dataset_inventory')
    t=parts.rename(columns={'split':'Partition','participants':'Participants','recordings':'Recordings','epochs':'Epochs'}).copy()
    t['Partition']=t.Partition.map({'train':'Training','validation':'Validation','test':'Test','total':'Total'})
    table(t,'boas_partition_inventory')
