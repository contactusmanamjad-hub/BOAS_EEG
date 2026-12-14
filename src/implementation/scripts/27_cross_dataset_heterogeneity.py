#!/usr/bin/env python3
"""E15.1: descriptive heterogeneity from frozen E13/E14.6 predictions only."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/second_paper'
E13 = BASE / 'external_clock_correction/E13_combined_external_evaluation/20261130T070118207768Z'
E146 = BASE / 'published_benchmarks/E14_5_deep_validation_sensitivity_v1/selected_evaluation/20261201T004025673388Z'
SEEDS = [7,42,99,123,2025]
MODELS = ['cnn','bigru','tiny','deep_frozen','sleepdg','deep']
CONDS = ['raw','partial','full']
STAGES = ['Wake','N1','N2','N3','REM']
REGIONS = ['boundary','near','stable','incomplete']
KEY = ['dataset','subject','recording','original_index']
META = KEY + ['onset_seconds','true_stage']
EXPECTED = {'ANPHY':24193,'EESM17':7409,'EESM23':13598,'ISRUC_III':8889,'RichSleep':29352,'Surrey':26619}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def verify(folder,name):
    m=json.loads((folder/name).read_text())
    for n,h in m['files'].items(): assert sha(folder/n)==h,(folder,n)
    return m

def ordered(path):
    d=pd.read_csv(path,dtype={'subject':str}).sort_values(KEY).reset_index(drop=True)
    assert not d.duplicated(KEY).any() and np.isin(d.true_stage,range(5)).all()
    return d

def paired(a,b):
    assert a[KEY+['true_stage']].equals(b[KEY+['true_stage']])
    assert np.allclose(a.onset_seconds,b.onset_seconds,rtol=0,atol=1e-8)

def geometry(ix,t,y):
    assert len(ix)>0 and np.all(np.diff(ix)>0) and np.all(np.diff(t)>0) and np.isfinite(t).all()
    valid=(np.diff(ix)==1)&(np.abs(np.diff(t)-30)<=.25)
    change=valid&(np.diff(y)!=0)
    left=np.r_[False,valid];right=np.r_[valid,False]
    boundary=np.r_[False,change]|np.r_[change,False]
    adjacent=(np.r_[False,boundary[:-1]]&left)|(np.r_[boundary[1:],False]&right)
    near=~boundary&left&right&adjacent;stable=~boundary&left&right&~adjacent
    regions=np.select([boundary,near,stable],[0,1,2],default=3)
    lengths=np.diff(np.r_[0,np.flatnonzero(~valid)+1,len(ix)])
    return regions,valid,change,lengths

def confusion(y,p):
    return np.bincount(5*y+p,minlength=25).reshape(5,5)

def metrics(c):
    support=c.sum(1);pred=c.sum(0);tp=c.diagonal()
    f1=np.divide(2*tp,support+pred,out=np.zeros(5),where=(support+pred)>0)
    recall=np.divide(tp,support,out=np.full(5,np.nan),where=support>0)
    return f1,recall,float(tp.sum()/c.sum())

def selftest():
    r,v,ch,l=geometry(np.arange(12),30*np.arange(12),np.array([0]*4+[1]*8))
    assert r.tolist()==[3,2,1,0,0,1,2,2,2,2,2,3] and ch.sum()==1 and l.tolist()==[12]
    c=np.diag([2,3,4,0,1]);f,re,a=metrics(c)
    assert np.allclose(f,[1,1,1,0,1]) and np.isnan(re[3]) and a==1

def main():
    selftest()
    print('=== VERIFY FROZEN PREDICTIONS ===',flush=True)
    a=verify(E13,'PIPELINE_COMPLETED.json');b=verify(E146,'SELECTED_DEEP_EVALUATION_COMPLETED.json')
    assert a['status']=='EXPLORATORY_COMBINED_EXTERNAL_EVALUATION_COMPLETE' and a['populations']['strict_qc']==110060
    assert b['status']=='EXPLORATORY_SELECTED_BASELINE_COMPLETE' and b['selected_configuration']=='frozen_encoder'
    assert b['source_sha256']==sha(E13/'PIPELINE_COMPLETED.json')
    g=ordered(E13/'strict_qc_geometry.csv')
    assert g.groupby('dataset').size().to_dict()==EXPECTED and g.groupby(KEY[:2]).ngroups==101 and g.groupby(KEY[:3]).ngroups==108
    g['region_id']=-1
    records=[]; segments=[]
    for (ds,sub,rec),idx in g.groupby(KEY[:3],sort=False).indices.items():
        z=g.iloc[idx];y=z.true_stage.to_numpy(dtype=int)
        r,v,ch,l=geometry(z.original_index.to_numpy(),z.onset_seconds.to_numpy(),y)
        g.loc[idx,'region_id']=r
        records.append(dict(dataset=ds,subject=sub,recording=rec,epochs=len(z),valid_edges=int(v.sum()),transition_edges=int(ch.sum()),sequence_breaks=int((~v).sum()),segments=len(l),**{f'{s}_epochs':int((y==j).sum()) for j,s in enumerate(STAGES)},**{f'{s}_epochs':int((r==j).sum()) for j,s in enumerate(REGIONS)}))
        segments.extend(dict(dataset=ds,subject=sub,recording=rec,segment=i,epochs=int(n)) for i,n in enumerate(l))
    rec=pd.DataFrame(records); seg=pd.DataFrame(segments)
    assert g.region_id.between(0,3).all()
    counts=[f'{s}_epochs' for s in STAGES]; region_counts=[f'{s}_epochs' for s in REGIONS]
    people=rec.drop(columns='recording').groupby(KEY[:2],as_index=False).sum()
    cohort=rec.drop(columns=['subject','recording']).groupby('dataset').sum()
    cohort['recordings']=rec.groupby('dataset').size();cohort['participants']=people.groupby('dataset').size()
    for s in STAGES+REGIONS: cohort[f'{s}_pct']=100*cohort[f'{s}_epochs']/cohort.epochs
    for s in STAGES:
        people[f'{s}_pct']=100*people[f'{s}_epochs']/people.epochs
        cohort[f'{s}_participant_mean_pct']=people.groupby('dataset')[f'{s}_pct'].mean()
        cohort[f'{s}_absent_participants']=people.groupby('dataset')[f'{s}_epochs'].apply(lambda x:int((x==0).sum()))
    cohort['transition_edges_pct']=100*cohort.transition_edges/cohort.valid_edges
    cohort['median_segment_epochs']=seg.groupby('dataset').epochs.median()
    cohort['median_recording_epochs']=rec.groupby('dataset').epochs.median()
    ref=cohort[counts].div(cohort.epochs,axis=0).mean().to_numpy()
    assert np.isclose(ref.sum(),1) and (ref>0).all()
    participant=[];stage=[];region=[];pooled=[];conf=[];strata=[]
    for seed in SEEDS:
        f=E13/f'seed_{seed}';m=verify(f,'EVALUATION_COMPLETED.json');assert m['seed']==seed and m['strict_exclusions_before_inference']
        d=ordered(f/'strict_qc_paired_epoch_predictions.csv');paired(d,g)
        f=E146/f'seed_{seed}';m=verify(f,'COMPLETED.json');assert m['seed']==seed and m['validation_reproduced']
        deep=ordered(f/'strict_qc_predictions.csv');paired(deep,g)
        for c in CONDS:d[f'deep_frozen_{c}']=deep[c].to_numpy()
        d['region_id']=g.region_id
        for (ds,sub),z in d.groupby(KEY[:2],sort=False):
            y=z.true_stage.to_numpy(dtype=int);r=z.region_id.to_numpy()
            for model in MODELS:
                for cond in CONDS:
                    p=z[f'{model}_{cond}'].to_numpy(dtype=int); assert np.isin(p,range(5)).all()
                    c=confusion(y,p);f,re,acc=metrics(c)
                    k=dict(seed=seed,dataset=ds,subject=sub,model=model,condition=cond)
                    participant.append(dict(**k,accuracy=acc,macro_f1=f.mean(),epochs=len(y)))
                    for j,s in enumerate(STAGES):stage.append(dict(**k,stage=s,support=int(c[j].sum()),f1=f[j],recall=re[j]))
                    for j,s in enumerate(REGIONS):
                        mask=r==j
                        if mask.any():region.append(dict(**k,region=s,epochs=int(mask.sum()),accuracy=float((y[mask]==p[mask]).mean())))
        for ds,z in d.groupby('dataset',sort=False):
            y=z.true_stage.to_numpy(dtype=int);r=z.region_id.to_numpy()
            for model in MODELS:
                for cond in CONDS:
                    p=z[f'{model}_{cond}'].to_numpy(dtype=int);c=confusion(y,p);f,re,acc=metrics(c)
                    assert np.isfinite(re).all()
                    k=dict(seed=seed,dataset=ds,model=model,condition=cond)
                    pooled.append(dict(**k,epochs=len(y),pooled_accuracy=acc,pooled_macro_f1=f.mean(),common_stage_mix_accuracy=float(ref@re),balanced_accuracy=float(re.mean())))
                    for i,s in enumerate(STAGES):
                        for j,t in enumerate(STAGES):conf.append(dict(**k,true_stage=s,predicted_stage=t,count=int(c[i,j])))
                        for j,t in enumerate(REGIONS):
                            mask=(y==i)&(r==j);n=int(mask.sum());correct=int((mask&(y==p)).sum())
                            strata.append(dict(**k,stage=s,region=t,epochs=n,correct=correct,accuracy=correct/n if n else np.nan))
        print(f'Seed {seed}: 110060 paired epochs verified for all architectures',flush=True)
    p=pd.DataFrame(participant);st=pd.DataFrame(stage);rg=pd.DataFrame(region);po=pd.DataFrame(pooled)
    assert len(p)==101*5*6*3
    old=pd.concat([pd.read_csv(E13/'external_participant_metrics.csv',dtype={'subject':str}),pd.read_csv(E146/'selected_external_participant_metrics.csv',dtype={'subject':str})],ignore_index=True)
    keys=['dataset','subject','seed','model','condition'];old=old[old.population=='strict_qc']
    ck=p.merge(old[keys+['accuracy','macro_f1']],on=keys,validate='one_to_one',suffixes=('_new','_old'))
    assert len(ck)==len(p)==len(old)
    for name in ['accuracy','macro_f1']:assert np.allclose(ck[name+'_new'],ck[name+'_old'],atol=1e-10,rtol=0),name
    groups=['dataset','model','condition']
    pc=p.groupby(groups+['seed'])[['accuracy','macro_f1']].mean().reset_index()
    cs=pc.groupby(groups)[['accuracy','macro_f1']].agg(['mean','std']);cs.columns=['_'.join(x) for x in cs.columns];cs=cs.reset_index()
    ss=st.groupby(groups+['stage','seed']).agg(f1=('f1','mean'),recall_present=('recall','mean'),participants_present=('recall','count')).reset_index().groupby(groups+['stage']).agg(f1_mean=('f1','mean'),f1_seed_sd=('f1','std'),recall_present_mean=('recall_present','mean'),participants_present=('participants_present','min')).reset_index()
    rs=rg.groupby(groups+['region','seed']).agg(accuracy=('accuracy','mean'),participants=('subject','size')).reset_index().groupby(groups+['region']).agg(accuracy_mean=('accuracy','mean'),accuracy_seed_sd=('accuracy','std'),participants=('participants','min')).reset_index()
    ps=po.groupby(groups)[['pooled_accuracy','pooled_macro_f1','common_stage_mix_accuracy','balanced_accuracy']].mean().reset_index()
    ps['common_mix_minus_observed_pp']=100*(ps.common_stage_mix_accuracy-ps.pooled_accuracy)
    wide=cs.pivot(index='dataset',columns=['model','condition'],values='macro_f1_mean')
    gains=pd.DataFrame({'proposed_f1_pct':100*wide['bigru','partial'],'partial_vs_raw_pp':100*(wide['bigru','partial']-wide['bigru','raw']),'partial_vs_full_pp':100*(wide['bigru','partial']-wide['bigru','full']),'proposed_vs_deep_frozen_partial_pp':100*(wide['bigru','partial']-wide['deep_frozen','partial'])})
    out=E13/'E15_1_cross_dataset_heterogeneity'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
    tables={'recording_characteristics.csv':rec,'participant_characteristics.csv':people,'segment_lengths.csv':seg,'cohort_characteristics.csv':cohort.reset_index(),'participant_metrics.csv':p,'participant_stage_metrics.csv':st,'participant_region_accuracy.csv':rg,'cohort_seed_metrics.csv':pc,'cohort_performance.csv':cs,'cohort_stage_metrics.csv':ss,'cohort_region_metrics.csv':rs,'pooled_seed_metrics.csv':po,'pooled_stage_mix_sensitivity.csv':ps,'cohort_confusion_matrices.csv':pd.DataFrame(conf),'pooled_stage_region_accuracy.csv':pd.DataFrame(strata),'cohort_gains.csv':gains.reset_index(),'common_stage_mix.csv':pd.DataFrame({'stage':STAGES,'weight':ref})}
    for n,d in tables.items():d.to_csv(out/n,index=False)
    print('\n=== COHORT CHARACTERISTICS ===');print(cohort[['recordings','participants','epochs']+[f'{s}_pct' for s in STAGES]+['transition_edges_pct','boundary_pct','near_pct','sequence_breaks','median_segment_epochs']].round(3).to_string())
    print('\n=== COHORT MACRO-F1 (PERCENT) ===');print((100*wide.drop(columns='deep',level=0)).round(3).to_string())
    print('\n=== PROPOSED COHORT GAINS (PP) ===');print(gains.round(3).to_string())
    print('\n=== PROPOSED STAGE F1 (PERCENT) ===');z=ss[(ss.model=='bigru')&(ss.condition=='partial')];print((100*z.pivot(index='dataset',columns='stage',values='f1_mean')[STAGES]).round(3).to_string())
    print('\n=== PROPOSED REGION ACCURACY (PERCENT) ===');z=rs[(rs.model=='bigru')&(rs.condition=='partial')];print((100*z.pivot(index='dataset',columns='region',values='accuracy_mean')[REGIONS]).round(3).to_string())
    print('\n=== POOLED ACCURACY UNDER COMMON STAGE MIX ===');z=ps[(ps.model=='bigru')&(ps.condition=='partial')].copy();print(z.assign(pooled_accuracy_pct=100*z.pooled_accuracy,common_stage_mix_accuracy_pct=100*z.common_stage_mix_accuracy)[['dataset','pooled_accuracy_pct','common_stage_mix_accuracy_pct','common_mix_minus_observed_pp']].round(3).to_string(index=False))
    print('Common mix (equal-cohort mean of pooled stage proportions):',dict(zip(STAGES,ref.round(6))))
    m=dict(status='EXPLORATORY_COHORT_HETEROGENEITY_COMPLETE',population='strict_qc',epochs=110060,participants=101,recordings=108,seeds=SEEDS,source_e13_sha256=sha(E13/'PIPELINE_COMPLETED.json'),source_e146_sha256=sha(E146/'SELECTED_DEEP_EVALUATION_COMPLETED.json'),script_sha256=sha(__file__),primary_models=[m for m in MODELS if m!='deep'],historical_baseline='deep',standardized_accuracy='pooled stage recall weighted by equal-cohort mean pooled true-stage distribution; descriptive, not participant-balanced macro-F1 or causal adjustment',stage_f1_absent_zero=True,region_policy='E14.2 valid edges, 0.25s tolerance',training=False,inference=False,files={n:sha(out/n) for n in tables})
    (out/'HETEROGENEITY_COMPLETED.json').write_text(json.dumps(m,indent=2))
    print('\n=== FINAL STATUS ===\nE13 and E14.6 participant metrics reproduced. No inference or training. Descriptive analysis only.\nOutput:',out,'\nE15_1_COMPLETED')

if __name__=='__main__':main()
