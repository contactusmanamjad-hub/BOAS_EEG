#!/usr/bin/env python3
"""E15.2b: descriptive spectral diagnostics on existing standardized EEG inputs."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
import numpy as np
import pandas as pd
from scipy.signal import welch

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/second_paper'
E13=BASE/'external_clock_correction/E13_combined_external_evaluation/20261130T070118207768Z'
E152=E13/'E15_2a_covariance_heterogeneity/20261201T011011804147Z'
QC=BASE/'external_clock_correction/unified_clock_QC_v1_duiwoup7/combined_preprocessing_v1_5ikp4pqb/strict_surrey_signal_QC_v1_mfcnzhdn/FROZEN_SIGNAL_QC_PLAN.json'
GEOM=BASE/'boas_temporal_features_L1_v1/temporal_geometry.json'
TRAIN=BASE/'published_benchmarks/full_data_L1_v1/deep/seed_7/TRAINING_COMPLETED.json'
REPORT=BASE/'external_preprocessing/preprocessing/preprocessing_report.csv'
STAGES=['Wake','N1','N2','N3','REM']
KEY=['dataset','subject','recording','original_index']
SEEDS=[7,42,99,123,2025]
BANDS={'slow':(.5,2),'delta':(.5,4),'theta':(4,8),'alpha':(8,12),'sigma':(12,16),'beta':(16,30)}
REGIONS={'frontal':(0,1),'central':(2,3),'occipital':(4,5),'all':tuple(range(6))}
FEATURES=[f'{b}_{r}' for b in BANDS for r in REGIONS]
CHANNELS=['F3-A2','F4-A1','C3-A2','C4-A1','O1-A2','O2-A1']
MIN_STD=1e-12  # standardized inputs, exploratory numerical-flat rule
DIAG=E13/'E15_2b_signal_diagnostic/20261201T011741296287Z/invalid_epoch_channels.csv'
EXPECTED={'ANPHY':24193,'EESM17':7409,'EESM23':13598,'ISRUC_III':8889,'RichSleep':29352,'Surrey':26619,'BOAS_train':85527}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def verify(folder,name):
    m=read(folder/name)
    for k,h in m['files'].items():assert sha(folder/k)==h,(folder,k)
    return m

def spectral(x):
    assert x.ndim==3 and x.shape[1:]==(6,3840) and np.isfinite(x).all()
    x=x.astype(np.float64,copy=False)
    std=x.std(axis=-1)
    f,p=welch(x,fs=128.,window='hann',nperseg=512,noverlap=256,detrend='constant',scaling='density',axis=-1)
    total=p[..., (f>=.5)&(f<30)].sum(-1,dtype=np.float64)
    valid=(std>MIN_STD)&np.isfinite(total)&(total>0)
    values={}
    for b,(lo,hi) in BANDS.items():
        numerator=p[...,(f>=lo)&(f<hi)].sum(-1,dtype=np.float64)
        rel=np.divide(numerator,total,out=np.full_like(total,np.nan),where=valid)
        assert np.isfinite(rel[valid]).all() and ((rel[valid]>=0)&(rel[valid]<=1+1e-8)).all()
        # Complete regional channel support; no reweighting to a different montage.
        for r,ch in REGIONS.items():values[f'{b}_{r}']=rel[:,ch].mean(axis=1)
    for c,name in enumerate(CHANNELS):
        values[f'std_{name}']=std[:,c]
        values[f'valid_{name}']=valid[:,c]
        values[f'inband_power_{name}']=total[:,c]
    return pd.DataFrame(values)

def features(x,meta):
    assert len(x)==len(meta)
    v=pd.concat([spectral(x[i:i+32]) for i in range(0,len(x),32)],ignore_index=True)
    return pd.concat([meta.reset_index(drop=True),v],axis=1)

def selftest():
    t=np.arange(3840)/128
    x=np.stack([np.sin(2*np.pi*t),np.sin(2*np.pi*13*t)])[:,None,:].repeat(6,axis=1).astype('float32')
    d=spectral(x)
    assert d.delta_all.iloc[0]>.99 and d.sigma_all.iloc[1]>.99 and d.delta_all.iloc[1]<1e-5
    x[0,1]=0; x[0,4]*=1e-30
    d=spectral(x)
    assert not d['valid_F4-A1'].iloc[0] and not d['valid_O1-A2'].iloc[0]
    assert np.isnan(d.delta_frontal.iloc[0]) and np.isnan(d.delta_occipital.iloc[0]) and np.isnan(d.delta_all.iloc[0])
    assert d.delta_central.iloc[0]>.99 and np.isfinite(d.delta_all.iloc[1])

def main():
    selftest()
    print('=== VERIFY INPUTS ===',flush=True)
    m=verify(E13,'PIPELINE_COMPLETED.json');a=verify(E152,'COVARIANCE_DIAGNOSTICS_COMPLETED.json')
    assert a['source_e13_sha256']==sha(E13/'PIPELINE_COMPLETED.json') and sha(QC)==m['qc_sha256']==a['qc_sha256']
    assert sha(REPORT)==a['report_sha256']
    assert sha(GEOM)==read(TRAIN)['fingerprint']['geometry_sha256']
    q=read(QC);g=pd.read_csv(E13/'strict_qc_geometry.csv',dtype={'subject':str})
    assert len(g)==110060 and not g.duplicated(KEY).any()
    print('\n=== RECORDING METADATA DIAGNOSTIC ===')
    rmeta=pd.read_csv(E152/'recording_signal_metadata.csv',dtype={'subject':str})
    assert len(rmeta)==108
    print(rmeta.groupby(['dataset','reference_mode','reported_original_sfreq_hz'],dropna=False).size().rename('recordings').to_string())
    print('Missing original sampling rate entries:',int(rmeta.reported_original_sfreq_hz.isna().sum()))
    rep=pd.read_csv(REPORT)
    print('Report sampling-related fields:',[c for c in rep if any(s in c.lower() for s in ['sfreq','sampling','rate'])])
    print('Missing metadata will not be imputed; original acquisition rates require a source audit.')
    chunks=[]; identities=[]
    print('\n=== EXTERNAL SPECTRAL FEATURES ===',flush=True)
    for i,r in enumerate(q['records'],1):
        path=Path(r['selected_file']);ident=r['selected_identity'];st=path.stat()
        assert path.resolve()==Path(ident['path']).resolve() and st.st_size==ident['bytes'] and st.st_mtime_ns==ident['mtime_ns'] and sha(path)==ident['sha256']
        ds=r['dataset'];name=Path(r['original_file']).name
        meta=g[(g.dataset==ds)&(g.recording==name)].sort_values('original_index').reset_index(drop=True)
        assert len(meta)==r['strict_qc_epochs'] and meta.subject.nunique()==1 and meta.subject.iloc[0].casefold()==r['subject'].casefold()
        with np.load(path,allow_pickle=False) as z:
            x,y,ix,t=z['X'],z['y'],z['original_indices'],z['onset_seconds']
            assert float(z['sfreq'])==128 and len(x)==len(y)==len(ix)==len(t)
            keep=~np.isin(ix,[v['original_index'] for v in r['additional_exclusions']])
            assert np.array_equal(ix[keep],meta.original_index) and np.array_equal(y[keep],meta.true_stage) and np.allclose(t[keep],meta.onset_seconds,atol=1e-8,rtol=0)
            chunks.append(features(x[keep],meta))
        identities.append(dict(dataset=ds,recording=name,path=str(path),sha256=ident['sha256'],historical_sha_verified=True))
        if i%10==0 or i==108:print(f'External recordings: {i}/108',flush=True)
    print('\n=== BOAS TRAIN REFERENCE SPECTRAL FEATURES ===',flush=True)
    train=[r for r in read(GEOM)['records'] if r['partition']=='train'];assert len(train)==92
    for i,r in enumerate(train,1):
        name=r['recording'];path=ROOT/'data/processed/boas_epochs'/f'{name}.npz';st=path.stat()
        assert st.st_size==r['source_bytes'] and st.st_mtime_ns==r['source_mtime_ns']
        assert sha(ROOT/r['events_path'])==r['events_sha256']
        with np.load(path,allow_pickle=False) as z:
            x,y,ix=z['X'],z['y'],z['original_indices']
            assert np.array_equal(y,r['labels']) and np.array_equal(ix,r['original_indices'])
            meta=pd.DataFrame(dict(dataset='BOAS_train',subject=str(r['pid']),recording=name,original_index=ix,onset_seconds=r['onsets'],true_stage=y))
            chunks.append(features(x,meta))
        identities.append(dict(dataset='BOAS_train',recording=name,path=str(path),sha256=sha(path),historical_sha_verified=False))
        if i%10==0 or i==92:print(f'BOAS train recordings: {i}/92',flush=True)
    d=pd.concat(chunks,ignore_index=True);assert d.groupby('dataset').size().to_dict()==EXPECTED and not d.duplicated(KEY).any()
    assert d[d.dataset=='BOAS_train'].subject.nunique()==70 and d[d.dataset!='BOAS_train'].groupby(['dataset','subject']).ngroups==101
    assert d[d.dataset=='BOAS_train'].true_stage.value_counts().sort_index().tolist()==[13836,3289,51322,3521,13559]
    d['stage']=d.true_stage.map(dict(enumerate(STAGES)))
    # Audit every undefined channel and quantify threshold sensitivity across all cohorts.
    invalid=[];thresholds=[]
    for ds,part in d.groupby('dataset'):
        for ch in CHANNELS:
            z=part.loc[~part[f'valid_{ch}'],KEY+['onset_seconds','stage',f'std_{ch}',f'inband_power_{ch}']].copy()
            z=z.rename(columns={f'std_{ch}':'signal_std',f'inband_power_{ch}':'inband_power'});z['channel']=ch
            invalid.append(z)
        std=part[[f'std_{ch}' for ch in CHANNELS]].to_numpy()
        for cutoff in [1e-12,1e-8,1e-6]:
            mask=std<=cutoff
            thresholds.append(dict(dataset=ds,std_cutoff=cutoff,affected_epochs=int(mask.any(axis=1).sum()),affected_epoch_channels=int(mask.sum())))
    invalid=pd.concat(invalid,ignore_index=True)
    known=pd.read_csv(DIAG,dtype={'subject':str});assert len(known)==6
    check=['subject','recording','original_index','channel']
    assert set(map(tuple,known[check].to_numpy()))<=set(map(tuple,invalid[invalid.dataset=='BOAS_train'][check].to_numpy()))
    threshold_table=pd.DataFrame(thresholds)
    print('\n=== SPECTRAL SIGNAL VALIDITY ===')
    print(threshold_table.to_string(index=False))
    print('Undefined epoch-channel combinations:',len(invalid))
    print('Known BOAS diagnostic failures accounted for: 6/6')
    if len(invalid):print(invalid.groupby(['dataset','stage','channel']).size().rename('undefined').to_string())
    group=['dataset','subject','stage']
    support=d.groupby(group)[FEATURES].count().reset_index()
    support['total_epochs']=d.groupby(group).size().to_numpy()
    print('\n=== VALID SPECTRAL EPOCH SUPPORT ===')
    print(d.groupby('dataset')[['delta_frontal','delta_central','delta_occipital','delta_all']].count().to_string())
    people=d.groupby(['dataset','subject','stage'])[FEATURES].median().reset_index();people['epochs']=d.groupby(['dataset','subject','stage']).size().to_numpy()
    cohort=people.groupby(['dataset','stage'])[FEATURES].median().reset_index();cohort['participants']=people.groupby(['dataset','stage']).size().to_numpy()
    cohort_support=people.groupby(['dataset','stage'])[FEATURES].count().reset_index()
    cohort_support['participants_with_stage']=people.groupby(['dataset','stage']).size().to_numpy()
    # Within-participant contrasts only where both N2 and N3 are present.
    wide=people.pivot(index=['dataset','subject'],columns='stage',values=FEATURES)
    contrasts=(wide.xs('N3',axis=1,level='stage')-wide.xs('N2',axis=1,level='stage')).dropna().reset_index()
    c=contrasts.groupby('dataset')[FEATURES].median();c['participants']=contrasts.groupby('dataset').size()
    focus=['slow_frontal','delta_frontal','delta_central','sigma_central','delta_all']
    print('\n=== N2/N3 SPECTRAL PARTICIPANT SUPPORT ===')
    print(cohort_support[cohort_support.stage.isin(['N2','N3'])][['dataset','stage','participants_with_stage']+focus].to_string(index=False))
    print('\n=== N2/N3 SPECTRAL CHARACTERISTICS (RELATIVE POWER %) ===')
    show=cohort[cohort.stage.isin(['N2','N3'])].copy();show[focus]*=100
    print(show[['dataset','stage','participants']+focus].round(3).to_string(index=False))
    print('\n=== WITHIN-PARTICIPANT N3 MINUS N2 (PP) ===')
    show=c.copy();show[focus]*=100;print(show[['participants']+focus].round(3).to_string())
    # Match ISRUC N3 features to the fixed five-seed predictions, not new inference.
    n3=d[(d.dataset=='ISRUC_III')&(d.stage=='N3')].sort_values(KEY).reset_index(drop=True)
    votes={k:[] for k in ['raw','partial']}
    for seed in SEEDS:
        folder=E13/f'seed_{seed}';verify(folder,'EVALUATION_COMPLETED.json')
        p=pd.read_csv(folder/'strict_qc_paired_epoch_predictions.csv',dtype={'subject':str});p=p[(p.dataset=='ISRUC_III')&(p.true_stage==3)].sort_values(KEY).reset_index(drop=True)
        assert n3[KEY].equals(p[KEY]) and np.allclose(n3.onset_seconds,p.onset_seconds,atol=1e-8,rtol=0)
        for k in votes:votes[k].append(p[f'bigru_{k}'].to_numpy())
    groups=[];paired=[]
    for k,arr in votes.items():
        v=np.stack(arr);n2=(v==2).sum(0);n3votes=(v==3).sum(0)
        tmp=n3.copy();tmp['prediction_group']=np.select([n2>=3,n3votes>=3],['majority_N2','majority_N3'],default='other_or_no_majority')
        pp=tmp.groupby(['subject','prediction_group'])[FEATURES].median().reset_index();pp['epochs']=tmp.groupby(['subject','prediction_group']).size().to_numpy();pp['condition']=k;groups.append(pp)
        z=pp.pivot(index='subject',columns='prediction_group',values=FEATURES)
        if {'majority_N2','majority_N3'}<=set(z.columns.get_level_values('prediction_group')):
            contrast=(z.xs('majority_N3',axis=1,level='prediction_group')-z.xs('majority_N2',axis=1,level='prediction_group')).dropna().reset_index();contrast['condition']=k;paired.append(contrast)
    groups=pd.concat(groups,ignore_index=True);paired=pd.concat(paired,ignore_index=True) if paired else pd.DataFrame(columns=['subject','condition']+FEATURES)
    z=groups.groupby(['condition','prediction_group'])[FEATURES].median();z['participants']=groups.groupby(['condition','prediction_group']).size();z['epochs']=groups.groupby(['condition','prediction_group']).epochs.sum()
    print('\n=== ISRUC N3 SPECTRA BY FIVE-SEED MAJORITY PREDICTION ===')
    show=z.copy();show[focus]*=100;print(show[['participants','epochs']+focus].round(3).to_string())
    print('\n=== ISRUC PAIRED MAJORITY-N3 MINUS MAJORITY-N2 (PP) ===')
    show=paired.groupby('condition')[FEATURES].median();show['participants']=paired.groupby('condition').size();show[focus]*=100;print(show[['participants']+focus].round(3).to_string())
    out=E13/'E15_2b_spectral_heterogeneity'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
    tables={'epoch_relative_power.csv.gz':d,'participant_stage_spectra.csv':people,'cohort_stage_spectra.csv':cohort,'participant_n3_n2_contrast.csv':contrasts,'cohort_n3_n2_contrast.csv':c.reset_index(),'isruc_n3_prediction_group_spectra.csv':groups,'isruc_n3_paired_spectral_contrast.csv':paired,'input_identities.csv':pd.DataFrame(identities),'undefined_epoch_channels.csv':invalid,'near_flat_threshold_counts.csv':threshold_table,'participant_stage_valid_support.csv':support,'cohort_stage_valid_participant_support.csv':cohort_support}
    for k,v in tables.items():v.to_csv(out/k,index=False)
    done=dict(status='EXPLORATORY_SPECTRAL_DIAGNOSTICS_COMPLETE',source_e13_sha256=sha(E13/'PIPELINE_COMPLETED.json'),source_covariance_diagnostics_sha256=sha(E152/'COVARIANCE_DIAGNOSTICS_COMPLETED.json'),source_geometry_sha256=sha(GEOM),qc_sha256=sha(QC),script_sha256=sha(__file__),population_epochs=EXPECTED,bands_hz=BANDS,normalization_band_hz=[.5,30],welch={'fs':128,'window':'hann','nperseg':512,'noverlap':256,'detrend':'constant'},aggregation='mean of channel-relative powers per region, median across epochs per participant and stage, median across participants with support',interpretation='standardized preprocessed EEG only; not native microvolt amplitude or AASM slow-wave scoring',welch_input_dtype='float64',minimum_channel_std=MIN_STD,invalid_channel_policy='std <= cutoff or invalid in-band power; undefined region if any member channel invalid; no imputation; paired contrasts require complete feature support',diagnostic_sha256=sha(DIAG),undefined_epoch_channels=len(invalid),inference=False,training=False,files={k:sha(out/k) for k in tables})
    (out/'SPECTRAL_DIAGNOSTICS_COMPLETED.json').write_text(json.dumps(done,indent=2))
    print('\n=== FINAL STATUS ===\nBOAS training and six external cohorts verified. No model inference, training or changes to inputs.\nOutput:',out,'\nE15_2B_COMPLETED')

if __name__=='__main__':main()
