#!/usr/bin/env python3
"""Exploratory agreement analysis of original ISRUC III annotations, no inference."""
from pathlib import Path
from datetime import datetime, timezone
import json, runpy
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[1]
S=runpy.run_path(str(ROOT/'scripts/27_cross_dataset_heterogeneity.py'))
E13,E146,sha,verify,ordered,paired=[S[k] for k in ['E13','E146','sha','verify','ordered','paired']]
SEEDS=S['SEEDS']; MODELS=['cnn','bigru','tiny','deep_frozen','sleepdg']; CONDS=S['CONDS']; STAGES=S['STAGES']
ORIG=ROOT/'data/raw/external/ISRUC_III_original'; BIDS=ROOT/'data/raw/external/ISRUC_III'
CODE={0:0,1:1,2:2,3:3,5:4}; LABEL=dict(zip(['Sleep stage W','Sleep stage N1','Sleep stage N2','Sleep stage N3','Sleep stage R'],range(5)))

def read_labels(p):
    a=np.loadtxt(p,dtype=float)
    assert a.ndim==1 and np.isfinite(a).all() and set(a).issubset(CODE),p
    return a.astype(int)

def workbook_check(p, a):
    # Check for an exact full-length original-code column, allowing leading/trailing blanks or headers.
    # No inferred offset, remapping, or selection using model performance.
    wb=load_workbook(p,read_only=True,data_only=True)
    matches=[]; layouts=[]
    try:
        for sheet in wb:
            rows=list(sheet.values)
            layouts.append({'sheet':sheet.title,'rows':len(rows),'columns':sheet.max_column})
            for j,col in enumerate(zip(*rows),1):
                # Accept numeric cells and numeric strings; reject booleans and missing cells within sequence.
                vals=[]
                for v in col:
                    try: x=float(v) if not isinstance(v,bool) else np.nan
                    except (TypeError,ValueError): x=np.nan
                    vals.append(x if x in CODE else np.nan)
                vals=np.array(vals)
                for start in range(len(vals)-len(a)+1):
                    if np.array_equal(vals[start:start+len(a)],a):
                        matches.append({'sheet':sheet.title,'column':j,'start_row':start+1})
    finally: wb.close()
    return matches, layouts

def confusion(y,p): return np.bincount(5*y+p,minlength=25).reshape(5,5)
def scores(y,p):
    if not len(y): return dict(epochs=0,accuracy=np.nan,macro_f1=np.nan,kappa=np.nan)
    c=confusion(y,p); n=c.sum(); r=c.sum(1); s=c.sum(0); tp=c.diagonal(); acc=tp.sum()/n; exp=float(r@s)/n**2
    return dict(epochs=int(n),accuracy=float(acc),macro_f1=float(np.divide(2*tp,r+s,out=np.zeros(5),where=(r+s)>0).mean()),kappa=float((acc-exp)/(1-exp)) if exp<1 else np.nan)
def rate(a): return float(np.mean(a)) if len(a) else np.nan

def main():
    assert scores(np.arange(5),np.arange(5))['kappa']==1
    assert np.isclose(scores(np.array([0,0,1,1]),np.array([0,1,0,1]))['kappa'],0)
    a=verify(E13,'PIPELINE_COMPLETED.json'); b=verify(E146,'SELECTED_DEEP_EVALUATION_COMPLETED.json')
    assert a['populations']['strict_qc']==110060 and b['source_sha256']==sha(E13/'PIPELINE_COMPLETED.json')
    assert b['selected_configuration']=='frozen_encoder'
    allg=ordered(E13/'strict_qc_geometry.csv'); g=allg[allg.dataset=='ISRUC_III'].copy().reset_index(drop=True)
    assert len(g)==8889 and g.subject.nunique()==10
    g['scorer2']=-1
    sources=[]; identities={}; identical=[]
    print('=== ORIGINAL ANNOTATION INTEGRITY ===',flush=True)
    for i in range(1,11):
        sub=f'sub-III{i:03d}'; rec=ORIG/f'{i}.rec'; edf=BIDS/sub/'eeg'/f'{sub}_task-sleep_eeg.edf'; ev=edf.with_name(edf.name.replace('_eeg.edf','_events.tsv'))
        txt=[ORIG/f'{i}_{k}.txt' for k in [1,2]]; xlsx=[ORIG/f'{i}_{k}.xlsx' for k in [1,2]]
        for p in [rec,edf,ev,*txt,*xlsx]: identities[str(p.relative_to(ROOT))]=sha(p)
        assert identities[str(rec.relative_to(ROOT))]==identities[str(edf.relative_to(ROOT))],sub
        x,y=map(read_labels,txt); x1=np.array([CODE[v] for v in x]); y2=np.array([CODE[v] for v in y]); events=pd.read_csv(ev,sep='\t')
        idx=g.index[g.subject.str.casefold()==sub.casefold()]; z=g.loc[idx]; ix=z.original_index.to_numpy()
        assert len(x)==len(y)==len(events)==len(z) and np.array_equal(ix,np.arange(len(z)))
        assert np.array_equal(x1,z.true_stage) and np.array_equal(x1,events.trial_type.map(LABEL))
        assert np.allclose(z.onset_seconds,30*ix,rtol=0,atol=1e-6) and np.allclose(events.onset,30*ix,rtol=0,atol=1e-6)
        assert np.allclose(events.duration,30,rtol=0,atol=1e-6) and np.array_equal(events['sample'],ix*6000)
        g.loc[idx,'scorer2']=y2
        same=bool(np.array_equal(x,y)); name=z.subject.iloc[0]
        if same: identical.append(name)
        matches1,layout1=workbook_check(xlsx[0],x); matches2,layout2=workbook_check(xlsx[1],y)
        sources.append(dict(subject=name,epochs=len(z),identical_sequence=same,identical_txt_bytes=sha(txt[0])==sha(txt[1]),identical_xlsx_bytes=sha(xlsx[0])==sha(xlsx[1]),xlsx1_exact_numeric_column=bool(matches1),xlsx2_exact_numeric_column=bool(matches2),xlsx1_matches=json.dumps(matches1),xlsx2_matches=json.dumps(matches2),xlsx1_layout=json.dumps(layout1),xlsx2_layout=json.dumps(layout2)))
    assert g.scorer2.between(0,4).all(); src=pd.DataFrame(sources)
    print(src.iloc[:,:7].to_string(index=False)); print('Identical sequences:',identical)
    print('Workbook exact-code check is diagnostic; no exact match may reflect a different workbook format.')
    scopes={'all_10':g,'nonidentical_sequences_only':g[~g.subject.isin(identical)]}
    human=[]; humanconf=[]
    for name,z in [('participant:'+s,z) for s,z in g.groupby('subject')]+list(scopes.items()):
        if z.empty:continue
        y=z.true_stage.to_numpy(int); p=z.scorer2.to_numpy(int); c=confusion(y,p)
        human.append(dict(scope=name,participants=z.subject.nunique(),**scores(y,p),scorer1_n3=int(c[3].sum()),scorer1_n3_to_scorer2_n2=int(c[3,2]),n3_to_n2_pct=100*c[3,2]/c[3].sum() if c[3].sum() else np.nan))
        for i,s in enumerate(STAGES):
            for j,t in enumerate(STAGES):humanconf.append(dict(scope=name,scorer1=s,scorer2=t,count=int(c[i,j]),row_pct=100*c[i,j]/c[i].sum() if c[i].sum() else np.nan))
    h=pd.DataFrame(human); hc=pd.DataFrame(humanconf)
    print('\n=== HUMAN SCORER AGREEMENT ===');print(h.to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    print('\n=== HUMAN CONFUSION ROW PERCENT (ALL 10) ===');print(hc[hc.scope=='all_10'].pivot(index='scorer1',columns='scorer2',values='row_pct').reindex(index=STAGES,columns=STAGES).round(3).to_string())
    metrics=[]; subsets=[]; n3=[]
    for seed in SEEDS:
        f=E13/f'seed_{seed}';m=verify(f,'EVALUATION_COMPLETED.json');assert m['seed']==seed and m['strict_exclusions_before_inference']
        d=ordered(f/'strict_qc_paired_epoch_predictions.csv');paired(d,allg)
        f=E146/f'seed_{seed}';m=verify(f,'COMPLETED.json');assert m['seed']==seed and m['validation_reproduced']
        deep=ordered(f/'strict_qc_predictions.csv');paired(deep,allg)
        for c in CONDS:d[f'deep_frozen_{c}']=deep[c].to_numpy()
        d=d[d.dataset=='ISRUC_III'].reset_index(drop=True);paired(d,g)
        d['scorer2']=g.scorer2
        for scope,z in [('participant:'+s,z) for s,z in d.groupby('subject')]+[('all_10',d),('nonidentical_sequences_only',d[~d.subject.isin(identical)])]:
            if z.empty:continue
            y=z.true_stage.to_numpy(int); v=z.scorer2.to_numpy(int); agree=y==v
            for model in MODELS:
                for cond in CONDS:
                    p=z[f'{model}_{cond}'].to_numpy(int);assert np.isin(p,range(5)).all()
                    k=dict(seed=seed,scope=scope,model=model,condition=cond)
                    for ref,r in [('scorer1',y),('scorer2',v)]: metrics.append(dict(**k,reference=ref,**scores(r,p)))
                    for group,mask in [('agreed',agree),('disputed',~agree)]:
                        subsets.append(dict(**k,group=group,epochs=int(mask.sum()),accuracy_scorer1=rate(p[mask]==y[mask]),accuracy_scorer2=rate(p[mask]==v[mask]),matches_either=rate((p[mask]==y[mask])|(p[mask]==v[mask]))))
                    for group,mask in [('both_N3',(y==3)&(v==3)),('scorer1_N3_scorer2_N2',(y==3)&(v==2)),('scorer1_N3_scorer2_other',(y==3)&~np.isin(v,[2,3])),('all_scorer1_N3',y==3)]:
                        n3.append(dict(**k,group=group,epochs=int(mask.sum()),predicted_N2_pct=100*rate(p[mask]==2),predicted_N3_pct=100*rate(p[mask]==3)))
        print(f'Seed {seed}: frozen ISRUC predictions verified',flush=True)
    met=pd.DataFrame(metrics); su=pd.DataFrame(subsets); n=pd.DataFrame(n3)
    # Reproduce primary participant-weighted metrics for all five models against original scorer.
    old=pd.concat([pd.read_csv(E13/'external_participant_metrics.csv',dtype={'subject':str}),pd.read_csv(E146/'selected_external_participant_metrics.csv',dtype={'subject':str})]); old=old[(old.population=='strict_qc')&(old.dataset=='ISRUC_III')&old.model.isin(MODELS)]
    ck=met[(met.reference=='scorer1')&met.scope.str.startswith('participant:')].copy();ck['subject']=ck.scope.str.split(':',n=1).str[1];keys=['subject','seed','model','condition']; joined=ck.merge(old,on=keys,validate='one_to_one',suffixes=('_new','_old'));assert len(joined)==len(ck)==len(old)==750
    for key in ['accuracy','macro_f1']:assert np.allclose(joined[key+'_new'],joined[key+'_old'],rtol=0,atol=1e-10),key
    part=met[met.scope.str.startswith('participant:')].groupby(['seed','model','condition','reference'])[['accuracy','macro_f1','kappa']].mean().reset_index()
    avg=part.groupby(['model','condition','reference'])[['accuracy','macro_f1','kappa']].mean().reset_index()
    print('\n=== MODEL PERFORMANCE AGAINST BOTH SCORERS (PARTICIPANT BALANCED) ==='); print(avg.pivot(index=['model','condition'],columns='reference',values='macro_f1').mul(100).round(3).to_string())
    print('\n=== PROPOSED MODEL AGREED VS DISPUTED EPOCHS (POOLED, FIVE-SEED MEAN) ===');print(su[(su.model=='bigru')&(su.condition=='partial')&~su.scope.str.startswith('participant:')].groupby(['scope','group'])[['epochs','accuracy_scorer1','accuracy_scorer2','matches_either']].mean().to_string())
    print('\n=== PROPOSED N3 CONFUSION BY HUMAN AGREEMENT (POOLED, FIVE-SEED MEAN) ===');print(n[(n.model=='bigru')&(n.condition=='partial')&~n.scope.str.startswith('participant:')].groupby(['scope','group'])[['epochs','predicted_N2_pct','predicted_N3_pct']].mean().round(3).to_string())
    out=E13/'E15_3c_scorer_agreement'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True,exist_ok=False)
    tables={'source_verification.csv':src,'paired_annotations.csv':g,'human_agreement.csv':h,'human_confusion.csv':hc,'model_reference_metrics.csv':met,'participant_balanced_reference_summary.csv':avg,'model_agreement_subsets.csv':su,'model_n3_agreement_subsets.csv':n}
    for name,table in tables.items():table.to_csv(out/name,index=False)
    manifest=dict(status='EXPLORATORY_SCORER_AGREEMENT_COMPLETED',source_files=identities,e13_sha256=sha(E13/'PIPELINE_COMPLETED.json'),e146_sha256=sha(E146/'SELECTED_DEEP_EVALUATION_COMPLETED.json'),script_sha256=sha(Path(__file__)),helper_sha256=sha(ROOT/'scripts/27_cross_dataset_heterogeneity.py'),identical_sequences=identical,all_workbooks_exact_numeric_match=bool(src.xlsx1_exact_numeric_column.all() and src.xlsx2_exact_numeric_column.all()),files={name:sha(out/name) for name in tables})
    (out/'SCORER_AGREEMENT_COMPLETED.json').write_text(json.dumps(manifest,indent=2))
    print('\n=== FINAL STATUS ===');print('Original reference metrics reproduced; second reference exploratory. Identical sequences retained in all-10 and omitted in sensitivity. Workbook independence not established. No inference or training.');print('Output:',out);print('E15_3C_COMPLETED')

if __name__=='__main__':main()
