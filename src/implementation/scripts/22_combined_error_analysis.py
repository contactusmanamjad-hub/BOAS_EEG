#!/usr/bin/env python3
"""E14.2: descriptive stage and gap-aware region errors on frozen E13 predictions."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path('outputs/second_paper/external_clock_correction/E13_combined_external_evaluation/20261130T070118207768Z')
POPS = {'clock_only':110091, 'strict_qc':110060}
SEEDS = [7,42,99,123,2025]
MODELS = ['cnn','bigru','tiny','deep','sleepdg']
CONDS = ['raw','partial','full']
STAGES = ['Wake','N1','N2','N3','REM']
META = ['dataset','subject','recording','original_index','onset_seconds','true_stage']
REGIONS = ['boundary','near','stable','incomplete']
CONFIGS = [(m,c) for m in MODELS for c in CONDS]
CONTRASTS = [(f'{m}_{c}_vs_raw',f'{m}_{c}',f'{m}_raw') for m in MODELS for c in ['partial','full']]
CONTRASTS += [('bigru_raw_vs_cnn_raw','bigru_raw','cnn_raw'),('bigru_partial_vs_full','bigru_partial','bigru_full'),('proposed_vs_cnn_raw','bigru_partial','cnn_raw')]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def verify(folder,files):
    for n,h in files.items(): assert sha(folder/n)==h, n

def regions(ix,t,y):
    # A valid edge joins consecutive indices and 30-second onsets (tolerance .25s).
    valid=(np.diff(ix)==1)&(np.abs(np.diff(t)-30)<=.25)
    changed=valid&(np.diff(y)!=0)
    left=np.r_[False,valid]; right=np.r_[valid,False]
    boundary=np.r_[False,changed]|np.r_[changed,False]
    adjacent=(np.r_[False,boundary[:-1]]&left)|(np.r_[boundary[1:],False]&right)
    near=~boundary&left&right&adjacent
    stable=~boundary&left&right&~adjacent
    return np.select([boundary,near,stable],[0,1,2],default=3).astype(np.int8)

def cm(y,p): return np.bincount(5*y+p,minlength=25).reshape(5,5)

def scores(c):
    tp=np.diag(c); support=c.sum(axis=1); pred=c.sum(axis=0)
    div=lambda a,b:np.divide(a,b,out=np.zeros(5,dtype=float),where=b!=0)
    return div(tp,pred),div(tp,support),div(2*tp,support+pred)

def selftest():
    ix=np.arange(12); t=30.*ix; y=np.array([0,0,0,0,1,1,1,1,1,1,1,1]);
    assert regions(ix,t,y).tolist()==[3,2,1,0,0,1,2,2,2,2,2,3]
    ix[7:]+=1; t[7:]+=30
    assert regions(ix,t,y)[6:8].tolist()==[3,3]
    assert regions(np.array([0]),np.array([0.]),np.array([0])).tolist()==[3]
    assert np.array_equal(scores(np.eye(5,dtype=int))[2],np.ones(5))

def main():
    selftest()
    source=BASE/'PIPELINE_COMPLETED.json'; m=json.loads(source.read_text())
    assert m['status']=='EXPLORATORY_COMBINED_EXTERNAL_EVALUATION_COMPLETE'
    assert m['populations']==POPS and m['recordings']==108 and m['participants']==101
    assert set(m['seeds'])==set(SEEDS) and set(m['models'])==set(MODELS) and set(m['conditions'])==set(CONDS)
    verify(BASE,m['files'])
    old=pd.read_csv(BASE/'external_participant_metrics.csv',dtype={'subject':str})
    out=BASE/'E14_2_error_analysis'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out.mkdir(parents=True)
    stage=[]; region=[]; paired=[]; geometry=[]; conf=[]; pooled={}
    for pop,n in POPS.items():
        g=pd.read_csv(BASE/f'{pop}_geometry.csv',dtype={'subject':str})
        assert len(g)==n and not g.duplicated(META[:4]).any()
        g=g.sort_values(META[:4]).reset_index(drop=True); g['region_id']=-1
        for (ds,sub,rec),idx in g.groupby(META[:3],sort=False).indices.items():
            z=g.iloc[idx]; ix=z.original_index.to_numpy(); t=z.onset_seconds.to_numpy(); y=z.true_stage.to_numpy()
            assert np.all(np.diff(ix)>0) and np.all(np.diff(t)>0) and np.isfinite(t).all() and np.isin(y,range(5)).all()
            r=regions(ix,t,y); g.loc[idx,'region_id']=r
            geometry.append(dict(population=pop,dataset=ds,subject=sub,recording=rec,epochs=len(z),**{v:int((r==i).sum()) for i,v in enumerate(REGIONS)},sequence_breaks=int(((np.diff(ix)!=1)|(np.abs(np.diff(t)-30)>.25)).sum())))
        assert g.region_id.between(0,3).all()
        assert g.groupby(META[:2]).ngroups==101 and g.groupby(META[:3]).ngroups==108
        for seed in SEEDS:
            folder=BASE/f'seed_{seed}'; done=json.loads((folder/'EVALUATION_COMPLETED.json').read_text())
            assert done['seed']==seed and done['populations']==POPS and done['strict_exclusions_before_inference']
            verify(folder,done['files'])
            d=pd.read_csv(folder/f'{pop}_paired_epoch_predictions.csv',dtype={'subject':str}).sort_values(META[:4]).reset_index(drop=True)
            assert d[META[:4]+['true_stage']].equals(g[META[:4]+['true_stage']])
            assert np.allclose(d.onset_seconds,g.onset_seconds,atol=1e-8,rtol=0)
            d['region_id']=g.region_id
            for (ds,sub),z in d.groupby(META[:2],sort=False):
                y=z.true_stage.to_numpy(dtype=int); r=z.region_id.to_numpy(); predictions={f'{a}_{b}':z[f'{a}_{b}'].to_numpy(dtype=int) for a,b in CONFIGS}
                assert all(np.isin(v,range(5)).all() for v in predictions.values())
                common=dict(population=pop,seed=seed,dataset=ds,subject=sub)
                masks={'all':np.ones(len(y),dtype=bool),**{v:r==i for i,v in enumerate(REGIONS)}}
                for a,b in CONFIGS:
                    p=predictions[f'{a}_{b}']; c=cm(y,p); precision,recall,f1=scores(c)
                    for j,name in enumerate(STAGES):
                        stage.append(dict(**common,model=a,condition=b,stage=name,support=int(c[j].sum()),predicted=int(c[:,j].sum()),precision=precision[j],recall=recall[j],f1=f1[j]))
                    for name,mask in masks.items():
                        if not mask.any(): continue
                        cr=cm(y[mask],p[mask]); key=(pop,seed,ds,a,b,name)
                        pooled[key]=pooled.get(key,np.zeros((5,5),dtype=np.int64))+cr
                        region.append(dict(**common,model=a,condition=b,region=name,epochs=int(mask.sum()),correct=int(np.trace(cr)),accuracy=float(np.trace(cr)/cr.sum())))
                for contrast,a,b in CONTRASTS:
                    ca=predictions[a]==y; cb=predictions[b]==y
                    for name,mask in masks.items():
                        if not mask.any(): continue
                        fixed=int((ca&~cb&mask).sum()); harmed=int((~ca&cb&mask).sum()); count=int(mask.sum())
                        paired.append(dict(**common,contrast=contrast,region=name,epochs=count,corrected=fixed,new_errors=harmed,both_correct=int((ca&cb&mask).sum()),both_wrong=int((~ca&~cb&mask).sum()),accuracy_gain_pp=100*(fixed-harmed)/count))
            print(f'{pop} seed {seed}: {n} epochs verified and analyzed',flush=True)
    st=pd.DataFrame(stage); reg=pd.DataFrame(region); pair=pd.DataFrame(paired); geom=pd.DataFrame(geometry)
    assert len(st)==15150*5
    keys=['population','seed','dataset','subject','model','condition']
    chk=st.groupby(keys).f1.mean().rename('computed').reset_index().merge(old[keys+['macro_f1']],on=keys,validate='one_to_one')
    assert len(chk)==len(old)==15150 and np.allclose(chk.computed,chk.macro_f1,atol=1e-10,rtol=0)
    chk=reg[reg.region=='all'].merge(old[keys+['accuracy']],on=keys,validate='one_to_one',suffixes=('_new','_old'))
    assert len(chk)==15150 and np.allclose(chk.accuracy_new,chk.accuracy_old,atol=1e-10,rtol=0)
    assert (pair[['corrected','new_errors','both_correct','both_wrong']].sum(axis=1)==pair.epochs).all()
    for (pop,seed,ds,a,b,name),c in pooled.items():
        for i,t in enumerate(STAGES):
            for j,p in enumerate(STAGES):
                conf.append(dict(population=pop,seed=seed,dataset=ds,model=a,condition=b,region=name,true_stage=t,predicted_stage=p,count=int(c[i,j])))
    def balanced(d,groups,metric):
        # Mean participant metric within cohort; mean represented cohorts within seed; five-seed mean/SD.
        c=d.groupby(['population','seed','dataset']+groups)[metric].mean().reset_index()
        b=c.groupby(['population','seed']+groups).agg(value=(metric,'mean'),cohorts=('dataset','nunique')).reset_index()
        return b.groupby(['population']+groups).agg(mean=('value','mean'),sd=('value','std'),seeds=('seed','nunique'),minimum_cohorts=('cohorts','min')).reset_index()
    stage_summary=balanced(st,['model','condition','stage'],'f1')
    region_summary=balanced(reg,['model','condition','region'],'accuracy')
    paired_summary=balanced(pair,['contrast','region'],'accuracy_gain_pp')
    support=reg.groupby(['population','model','condition','region']).agg(participant_seed_rows=('subject','size'),epochs_across_seeds=('epochs','sum')).reset_index()
    region_summary=region_summary.merge(support,on=['population','model','condition','region'],validate='one_to_one')
    tables={'participant_stage_metrics.csv':st,'participant_region_accuracy.csv':reg,'participant_paired_error_counts.csv':pair,'temporal_geometry.csv':geom,'cohort_confusion_matrices_long.csv':pd.DataFrame(conf),'equal_cohort_stage_f1.csv':stage_summary,'equal_cohort_region_accuracy.csv':region_summary,'equal_cohort_region_paired_accuracy_gain.csv':paired_summary}
    for name,df in tables.items(): df.to_csv(out/name,index=False)
    print('\n=== STRICT QC REGION GEOMETRY ==='); print(geom[geom.population=='strict_qc'].groupby('dataset')[['epochs',*REGIONS,'sequence_breaks']].sum().to_string())
    print('\n=== STRICT QC STAGE F1 (PERCENT) ==='); v=stage_summary[stage_summary.population=='strict_qc'].pivot(index=['model','condition'],columns='stage',values='mean')[STAGES];print((100*v).round(3).to_string())
    print('\n=== STRICT QC REGION ACCURACY (PERCENT) ==='); v=region_summary[region_summary.population=='strict_qc'].pivot(index=['model','condition'],columns='region',values='mean')[['all',*REGIONS]];print((100*v).round(3).to_string())
    print('\n=== STRICT QC PAIRED REGION ACCURACY GAIN (PP) ==='); v=paired_summary[(paired_summary.population=='strict_qc')&paired_summary.contrast.isin(['bigru_raw_vs_cnn_raw','bigru_partial_vs_raw','bigru_partial_vs_full','proposed_vs_cnn_raw'])].pivot(index='contrast',columns='region',values='mean')[['all',*REGIONS]];print(v.round(3).to_string())
    print('\n=== STRICT QC REGION SUPPORT ==='); print(region_summary[(region_summary.population=='strict_qc')&(region_summary.model=='bigru')&(region_summary.condition=='partial')][['region','minimum_cohorts','seeds','participant_seed_rows','epochs_across_seeds']].to_string(index=False))
    completion=dict(status='EXPLORATORY_ERROR_ANALYSIS_COMPLETE',source_manifest=str(source.resolve()),source_sha256=sha(source),populations=POPS,seeds=SEEDS,region_policy='boundary: incident valid stage-change edge; near: nonboundary with two valid edges adjacent to boundary; stable: remaining with two valid edges; incomplete: remaining',edge_tolerance_seconds=.25,stage_f1_absent_class_zero=True,region_metric='participant accuracy, omit participants with no region support; equal weight represented cohorts',training_performed=False,inference_performed=False,files={name:sha(out/name) for name in tables})
    (out/'ERROR_ANALYSIS_COMPLETED.json').write_text(json.dumps(completion,indent=2))
    print('\n=== FINAL STATUS ===\nE13 participant accuracy and macro-F1 reproduced for both populations.\nNo inference or training.\nOutput:',out.resolve());print('E14_2_COMPLETED')

if __name__=='__main__': main()
