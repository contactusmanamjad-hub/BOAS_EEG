#!/usr/bin/env python3
"""E15.2a: frozen label-free covariance and stage-error diagnostics; no inference."""
from pathlib import Path
import hashlib, json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/second_paper'
E13=BASE/'external_clock_correction/E13_combined_external_evaluation/20261130T070118207768Z'
E151=E13/'E15_1_cross_dataset_heterogeneity/20261201T010607497297Z'
QC=BASE/'external_clock_correction/unified_clock_QC_v1_duiwoup7/combined_preprocessing_v1_5ikp4pqb/strict_surrey_signal_QC_v1_mfcnzhdn/FROZEN_SIGNAL_QC_PLAN.json'
PROTOCOL=BASE/'external_evaluation/six_cohort_five_seed_L1_partial_coral_v1/FROZEN_EXTERNAL_PROTOCOL.json'
CAL=BASE/'boas_source_coral_calibration_v1/calibration_matrices.json'
REPORT=BASE/'external_preprocessing/preprocessing/preprocessing_report.csv'
STAGES=['Wake','N1','N2','N3','REM']
MODELS=['cnn','bigru','tiny','deep_frozen','sleepdg']
CONDS=['raw','partial','full']

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())
def verify(folder,name):
    m=read(folder/name)
    for n,h in m['files'].items():assert sha(folder/n)==h,(folder,n)
    return m

def cov(a):
    a=np.asarray(a,dtype=float)
    assert a.shape==(6,6) and np.isfinite(a).all() and np.allclose(a,a.T,atol=1e-8,rtol=1e-7)
    assert np.linalg.eigvalsh(a).min()>=-1e-7 and np.all(a.diagonal()>0)
    return (a+a.T)/2

def corr(a):return a/np.sqrt(np.outer(a.diagonal(),a.diagonal()))
def distance(a,b):return float(np.linalg.norm(a-b,'fro')/np.linalg.norm(b,'fro'))

def selftest():
    a=np.eye(6);b=a.copy();b[0,1]=b[1,0]=.5
    assert distance(a,a)==0 and distance(b,a)>0
    assert np.allclose(corr(2*b),b)

def main():
    selftest()
    print('=== VERIFY INPUTS ===',flush=True)
    m=verify(E13,'PIPELINE_COMPLETED.json'); h=verify(E151,'HETEROGENEITY_COMPLETED.json')
    assert h['source_e13_sha256']==sha(E13/'PIPELINE_COMPLETED.json') and h['epochs']==110060
    assert sha(PROTOCOL)==m['protocol_sha256'] and sha(QC)==m['qc_sha256']
    p=read(PROTOCOL);q=read(QC);c=read(CAL)
    assert sha(CAL)==p['calibration_sha256'] and p['selected_alpha']==.5 and p['source_covariance_partition']=='train' and p['source_epochs']==85527
    # Use the saved source-training covariance, not a new estimate from scored external epochs.
    source=cov(c['source_covariance'] if 'source_covariance' in c else p['source_covariance'])
    if 'source_covariance' in p:assert np.allclose(source,cov(p['source_covariance']),atol=1e-10,rtol=1e-8)
    g=pd.read_csv(E13/'strict_qc_geometry.csv',dtype={'subject':str})
    ids=g[['dataset','subject','recording']].drop_duplicates();assert len(ids)==108
    report=pd.read_csv(REPORT)
    # Match by frozen original NPZ identity rather than case-sensitive subject aliases.
    report=report[report.output.notna()].copy();report['resolved_output']=report.output.map(lambda x:str((ROOT/Path(x)).resolve()))
    records=[]; stats={}; matrows=[]
    for i,r in enumerate(q['records'],1):
        path=Path(r['selected_file']);orig=Path(r['original_file']);ident=r['selected_identity']
        assert path.resolve()==Path(ident['path']).resolve() and path.stat().st_size==ident['bytes'] and path.stat().st_mtime_ns==ident['mtime_ns']
        assert sha(path)==ident['sha256'],path
        ds=r['dataset'];rec=orig.name
        zids=ids[(ids.dataset==ds)&(ids.recording==rec)];assert len(zids)==1
        sub=zids.subject.iloc[0];key=(ds,sub)
        assert r['subject'].casefold()==sub.casefold()
        with np.load(path,allow_pickle=False) as z:
            assert str(z['dataset'].item())==ds and float(z['sfreq'])==128
            assert str(z['signal_qc_policy'].item())=='INDEPENDENT_LABEL_FREE_30S_GRID_START_0'
            n=int(z['signal_qc_sample_count']);ne=int(z['signal_qc_epoch_count']);s=cov(z['signal_qc_scatter'])
            assert n==ne*3840 and n>0
            mode=str(z['channel_reference_mode'].item());names=' | '.join(map(str,z['channel_names'].tolist()))
            exc=json.loads(str(z['signal_qc_exclusion_counts'].item()))
        if key in stats:stats[key][0]+=s;stats[key][1]+=n
        else:stats[key]=[s.copy(),n]
        rr=report[report.resolved_output==str(orig.resolve())]
        assert len(rr)==1,(orig,len(rr))
        rr=rr.iloc[0]
        records.append(dict(dataset=ds,subject=sub,recording=rec,reference_mode=mode,channel_names=names,reported_original_sfreq_hz=float(rr.sfreq_original),processed_sfreq_hz=128,signal_qc_epochs=ne,signal_qc_excluded_grid_epochs=sum(exc.values()),signal_qc_exclusion_counts=json.dumps(exc,sort_keys=True),strict_epochs=r['strict_qc_epochs'],clock_offset_seconds=r['clock_offset_seconds'],strict_additional_exclusions=len(r['additional_exclusions'])))
        if i%10==0 or i==108:print(f'Verified covariance metadata: {i}/108',flush=True)
    assert len(stats)==101
    rows=[]
    for (ds,sub),(s,n) in sorted(stats.items()):
        mats=p['matrices'][ds][sub];donors=set(mats['donor_participants'])
        expected={k[1] for k in stats if k[0]==ds and k[1]!=sub};assert donors==expected
        own=cov(s/n);donor=cov(sum(stats[(ds,k)][0] for k in sorted(donors))/sum(stats[(ds,k)][1] for k in donors))
        frozen=cov(mats['target_covariance'])
        A=np.asarray(mats['full_transform'],float);Ap=np.asarray(mats['partial_transform'],float)
        assert A.shape==Ap.shape==(6,6) and np.isfinite(A).all() and np.allclose(Ap,.5*(np.eye(6)+A),atol=1e-12,rtol=0)
        # Matrix-only diagnostic. No claim about actual post-transform epoch-normalized covariance.
        rows.append(dict(dataset=ds,subject=sub,donor_count=len(donors),own_signal_qc_epochs=n//3840,own_source_cov_distance=distance(own,source),own_source_corr_distance=distance(corr(own),corr(source)),donor_source_cov_distance=distance(frozen,source),donor_source_corr_distance=distance(corr(frozen),corr(source)),own_donor_cov_distance=distance(own,donor),donor_reconstruction_max_abs=float(np.max(np.abs(donor-frozen))),full_transform_departure=float(np.linalg.norm(A-np.eye(6),'fro')),partial_transform_departure=float(np.linalg.norm(Ap-np.eye(6),'fro'))))
        for name,mat in [('source',source),('own',own),('donor_reconstructed',donor),('donor_frozen',frozen),('full_transform',A),('partial_transform',Ap)]:
            for i in range(6):
                for j in range(6):matrows.append(dict(dataset=ds,subject=sub,matrix=name,row=i,column=j,value=mat[i,j]))
    df=pd.DataFrame(rows);rec=pd.DataFrame(records)
    perf=pd.read_csv(E151/'participant_metrics.csv',dtype={'subject':str});perf=perf[perf.model=='bigru'].groupby(['dataset','subject','condition']).macro_f1.mean().unstack().reset_index()
    perf['partial_gain_pp']=100*(perf.partial-perf.raw);perf['partial_full_gain_pp']=100*(perf.partial-perf.full)
    joined=df.merge(perf,on=['dataset','subject'],validate='one_to_one');assert len(joined)==101
    features=['own_source_cov_distance','own_source_corr_distance','donor_source_cov_distance','own_donor_cov_distance','full_transform_departure']
    cohort=joined.groupby('dataset')[features+['raw','partial','full','partial_gain_pp','partial_full_gain_pp']].mean().reset_index()
    cohort['proposed_f1_pct']=100*cohort.partial
    associations=[]
    for name,d in [('all_participants_descriptive',joined),('six_cohort_means_descriptive',cohort),*((ds,z) for ds,z in joined.groupby('dataset'))]:
        for f in features:
            for outcome in ['raw','partial','partial_gain_pp']:
                a=d[f];b=d[outcome]
                rho=a.rank().corr(b.rank()) if a.nunique()>1 and b.nunique()>1 else np.nan
                associations.append(dict(scope=name,n=len(d),feature=f,outcome=outcome,spearman_rho=rho))
    associations=pd.DataFrame(associations)
    conf=pd.read_csv(E151/'cohort_confusion_matrices.csv');conf=conf[conf.model.isin(MODELS)].copy()
    keys=['dataset','seed','model','condition','true_stage'];conf['support']=conf.groupby(keys)['count'].transform('sum');assert (conf.support>0).all()
    conf['row_pct']=100*conf['count']/conf.support
    conf=conf.groupby(['dataset','model','condition','true_stage','predicted_stage'],as_index=False).agg(row_pct=('row_pct','mean'),support=('support','first'))
    n3=conf[(conf.true_stage=='N3')&(conf.dataset=='ISRUC_III')].pivot(index=['model','condition'],columns='predicted_stage',values='row_pct')[STAGES]
    rich=conf[(conf.dataset=='RichSleep')&(conf.model=='bigru')&(conf.condition=='partial')].pivot(index='true_stage',columns='predicted_stage',values='row_pct').reindex(index=STAGES,columns=STAGES)
    print('\n=== RECORDING CHARACTERISTICS ===');print(rec.groupby(['dataset','reference_mode','reported_original_sfreq_hz']).size().rename('recordings').to_string())
    print('\n=== COHORT COVARIANCE AND PERFORMANCE ===');print(cohort[['dataset']+features+['proposed_f1_pct','partial_gain_pp']].round(4).to_string(index=False))
    print('Maximum absolute difference, reconstructed vs frozen donor covariance:',df.donor_reconstruction_max_abs.max())
    print('\n=== SIX-COHORT DESCRIPTIVE ASSOCIATIONS ===');print(associations[associations.scope=='six_cohort_means_descriptive'].round(4).to_string(index=False))
    print('\n=== ISRUC III N3 CONFUSION (ROW PERCENT) ===');print(n3.round(3).to_string())
    print('\n=== RICHSLEEP PROPOSED CONFUSION (ROW PERCENT) ===');print(rich.round(3).to_string())
    out=E13/'E15_2a_covariance_heterogeneity'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
    tables={'recording_signal_metadata.csv':rec,'participant_covariance_performance.csv':joined,'cohort_covariance_performance.csv':cohort,'descriptive_associations.csv':associations,'matrix_entries.csv':pd.DataFrame(matrows),'pooled_row_confusion.csv':conf,'isruc_n3_confusion.csv':n3.reset_index(),'richsleep_proposed_confusion.csv':rich.reset_index()}
    for k,v in tables.items():v.to_csv(out/k,index=False)
    done=dict(status='EXPLORATORY_COVARIANCE_DIAGNOSTICS_COMPLETE',source_e13_sha256=sha(E13/'PIPELINE_COMPLETED.json'),source_e151_sha256=sha(E151/'HETEROGENEITY_COMPLETED.json'),qc_sha256=sha(QC),protocol_sha256=sha(PROTOCOL),calibration_sha256=sha(CAL),report_sha256=sha(REPORT),script_sha256=sha(__file__),participants=101,recordings=108,distance='relative Frobenius norm; reference in denominator',population='frozen signal-only QC grid for covariance, strict-QC scored population for performance',association='descriptive Spearman rank correlation; no p-values or causal inference',training=False,inference=False,files={k:sha(out/k) for k in tables})
    (out/'COVARIANCE_DIAGNOSTICS_COMPLETED.json').write_text(json.dumps(done,indent=2))
    print('\n=== FINAL STATUS ===\nNo EEG X loaded; no inference, training or covariance refitting. Frozen transforms unchanged.\nOutput:',out,'\nE15_2A_COMPLETED')

if __name__=='__main__':main()
