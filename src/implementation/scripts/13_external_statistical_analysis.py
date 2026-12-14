#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BOAS EEG Paper 2 | Step 13: read-only external statistical analysis.

Input: Step 12 v2 files (completion JSON, per_subject_metrics.csv,
pooled_metrics.csv); optionally paired_epoch_predictions.csv for pooled
subject-cluster bootstrap and per-stage pooled confidence intervals.

No EEG/NPZ, labels outside Step 12 predictions, or checkpoints are opened.
No training, CORAL refitting, or files in Step 12's run are changed.

PowerShell:
 python scripts\\13_external_statistical_analysis.py --preflight
 python scripts\\13_external_statistical_analysis.py --analyze --bootstrap 2000 --permutations 20000
 python scripts\\13_external_statistical_analysis.py --analyze --bootstrap 2000 --permutations 20000 --epoch-bootstrap

Statistics:
 * Each participant is one independent analysis cluster, not each epoch.
 * Within each dataset and condition, model effects are hybrid minus CNN.
 * Within each dataset and model, alignment effects are CORAL minus raw.
 * Difference-in-differences estimates whether CORAL benefits hybrid more than CNN.
 * Subject-mean paired changes: percentile participant bootstrap CI; paired
   sign-flip randomization Monte Carlo p-values, two-sided. No independence
   across epochs assumed. Holm within the 18 primary tests per contrast
   family (6 datasets x 3 metrics).
 * Epoch mode: subject-cluster bootstrap of pooled confusion-matrix metrics
   (subject sampled with replacement, retaining all its recorded epochs and
   paired predictions); these CIs estimate cohort-level pooled metrics.
 * Raw/diagonal equivalence is diagnostic, not an independent scientific gain.
 * All findings remain EXPLORATORY until source-level questions are certified.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

COHORTS = ('ANPHY','EESM17','EESM23','ISRUC_III','RichSleep','Surrey')
CONDS = ('raw','diagonal','coral')
MODELS = ('cnn','hybrid')
PRIMARY = ('accuracy','macro_f1','cohen_kappa')
STAGE_METRICS = ('f1_wake','f1_n1','f1_n2','f1_n3','f1_rem')
ALL_METRICS = PRIMARY + STAGE_METRICS
DEFAULT_RUN = 'outputs/second_paper/external_evaluation/six_cohort_cnn2025_bigru2025_v2'
DEFAULT_OUT = 'outputs/second_paper/external_statistics/step13_v1'


def root_default():
    p = Path(__file__).resolve().parent
    return p.parent if p.name.lower() == 'scripts' else p


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def assert_true(ok, message):
    if not ok: raise ValueError(message)


def validate_inputs(run):
    required = ('EVALUATION_COMPLETED.json','per_subject_metrics.csv','pooled_metrics.csv')
    for name in required:
        assert_true((run/name).is_file(),f'Missing Step 12 input: {run/name}')
    completion=json.loads((run/required[0]).read_text(encoding='utf-8-sig'))
    assert_true(completion.get('status')=='EXPLORATORY_COMPLETE_NOT_SCIENTIFICALLY_CERTIFIED',
                'Step 12 does not have the expected completed exploratory status')
    assert_true(completion.get('total_recordings')==108 and completion.get('total_scored_epochs')==110084,
                'Unexpected Step 12 recording/epoch totals')
    assert_true(completion.get('external_labels_during_covariance_fit') is False,
                'Step 12 may have read target labels during covariance fitting')
    subject=pd.read_csv(run/required[1]); pooled=pd.read_csv(run/required[2])
    need={'dataset','subject','condition','model','epochs',*ALL_METRICS}
    assert_true(need.issubset(subject.columns),'Missing per-subject fields: '+str(need-set(subject.columns)))
    assert_true({'dataset','condition','model','epochs',*ALL_METRICS}.issubset(pooled.columns),'Pooled metrics columns missing')
    assert_true(not subject[list(ALL_METRICS)].isna().any().any(),'Per-subject metric contains missing data')
    assert_true(not subject.duplicated(['dataset','subject','condition','model']).any(),'Duplicate subject-condition-model keys')
    assert_true(set(subject.dataset)==set(COHORTS) and set(subject.condition)==set(CONDS)
                and set(subject.model)==set(MODELS),'Wrong datasets/conditions/models in per-subject metrics')
    assert_true(len(subject)==606 and len(pooled)==36,'Unexpected Step 12 metric row counts')
    assert_true(not pooled.duplicated(['dataset','condition','model']).any(),'Duplicate pooled keys')
    unique=subject[['dataset','subject']].drop_duplicates()
    assert_true(len(unique)==101,'Expected 101 participants')
    assert_true(int(subject.query("condition=='raw' and model=='cnn'").epochs.sum())==110084,
                'Unexpected participant-epoch total')
    for ds,group in subject.groupby('dataset'):
        per=group.pivot(index='subject',columns=['condition','model'],values='epochs')
        assert_true(per.shape==(group.subject.nunique(),6) and not per.isna().any().any(),f'Incomplete pairs {ds}')
        assert_true((per.nunique(axis=1)==1).all(),f'Unequal epoch counts across conditions for {ds}')
        for condition in CONDS:
            for model in MODELS:
                p=pooled[(pooled.dataset==ds)&(pooled.condition==condition)&(pooled.model==model)]
                s=group[(group.condition==condition)&(group.model==model)]
                assert_true(len(p)==1 and int(p.iloc[0].epochs)==int(s.epochs.sum()),f'Pooled epoch mismatch {ds} {condition} {model}')
    return completion,subject,pooled


def contrasts(df):
    """Paired participant-level contrasts with common units and consistent signs."""
    out=[]
    for ds,g in df.groupby('dataset',sort=True):
        for metric in ALL_METRICS:
            pivot=g.pivot(index='subject',columns=['condition','model'],values=metric)
            for condition in CONDS:
                a=pivot[(condition,'hybrid')].to_numpy(dtype=float)
                b=pivot[(condition,'cnn')].to_numpy(dtype=float)
                out.append((ds,f'hybrid_minus_cnn__{condition}',metric,pivot.index.to_numpy(),a-b))
            for model in MODELS:
                a=pivot[('coral',model)].to_numpy(dtype=float)
                b=pivot[('raw',model)].to_numpy(dtype=float)
                out.append((ds,f'coral_minus_raw__{model}',metric,pivot.index.to_numpy(),a-b))
                a=pivot[('diagonal',model)].to_numpy(dtype=float)
                out.append((ds,f'diagonal_minus_raw__{model}',metric,pivot.index.to_numpy(),a-b))
            a=(pivot[('coral','hybrid')]-pivot[('raw','hybrid')]).to_numpy(float)
            b=(pivot[('coral','cnn')]-pivot[('raw','cnn')]).to_numpy(float)
            out.append((ds,'coral_interaction__hybrid_vs_cnn',metric,pivot.index.to_numpy(),a-b))
    return out


def subject_test(d, n_boot, n_perm, rng):
    d=np.asarray(d,dtype=float); n=len(d)
    assert_true(n>=2 and np.isfinite(d).all(),'Not enough valid participant differences')
    avg=float(d.mean())
    draws=rng.integers(0,n,size=(n_boot,n))
    vals=d[draws].mean(axis=1)
    low,high=np.percentile(vals,[2.5,97.5])
    if np.all(d==0): return avg,float(low),float(high),1.,int((d>0).sum()),int((d<0).sum()),int((d==0).sum())
    # Exact randomization for <= 16 independent nonzero changes; otherwise Monte Carlo.
    nonzero=d[d!=0]; k=len(nonzero)
    if k<=16:
        indices=np.arange(1<<k,dtype=np.uint32)
        signs=2*((indices[:,None] >> np.arange(k,dtype=np.uint32)) & 1).astype(float)-1
        null=np.abs((signs*nonzero).sum(axis=1)/n)
        p=float(np.mean(null>=abs(avg)-1e-12))
    else:
        extreme=0; processed=0
        while processed<n_perm:
            batch=min(2048,n_perm-processed)
            signs=rng.integers(0,2,size=(batch,k),dtype=np.int8)*2-1
            nul=np.abs((signs*nonzero).sum(axis=1)/n)
            extreme+=int(np.count_nonzero(nul>=abs(avg)-1e-12));processed+=batch
        p=float((extreme+1)/(n_perm+1))
    return avg,float(low),float(high),p,int((d>0).sum()),int((d<0).sum()),int((d==0).sum())


def holm_adjust(p):
    p=np.asarray(p,dtype=float); ids=np.argsort(p,kind='stable'); m=len(p)
    adj=np.maximum.accumulate(p[ids]*(m-np.arange(m)))
    out=np.empty_like(p);out[ids]=np.minimum(adj,1)
    return out


def run_subject_tests(df,n_boot,n_perm,seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for ds,contrast,metric,subjects,diff in contrasts(df):
        avg,low,high,p,pos,neg,ties=subject_test(diff,n_boot,n_perm,rng)
        rows.append({'dataset':ds,'contrast':contrast,'metric':metric,'participants':len(subjects),
                     'mean_paired_difference':avg,'ci95_low':low,'ci95_high':high,
                     'p_value_two_sided':p,'positive_subjects':pos,'negative_subjects':neg,
                     'zero_subjects':ties,'ci_method':'paired_subject_percentile_bootstrap',
                     'p_method':'paired_sign_flip_randomization'})
    out=pd.DataFrame(rows);out['holm_p_primary_family']=np.nan
    # For each scientific contrast, multiplicity adjustment over 6 cohorts x 3 primary metrics.
    for contrast in out.contrast.unique():
        take=(out.contrast==contrast)&(out.metric.isin(PRIMARY))
        out.loc[take,'holm_p_primary_family']=holm_adjust(out.loc[take,'p_value_two_sided'])
    return out


def confusion_metrics(cm):
    cm=np.asarray(cm,dtype=np.float64)
    tp=np.diag(cm); row=cm.sum(axis=-1); col=cm.sum(axis=-2)
    denom=(row+col)
    f1=np.divide(2*tp,denom,out=np.zeros_like(tp),where=denom>0)
    total=cm.sum(axis=(-2,-1))
    accuracy=np.divide(tp.sum(axis=-1),total,out=np.zeros_like(total),where=total>0)
    macro=f1.mean(axis=-1)
    chance=(row*col).sum(axis=-1)/np.maximum(total**2,1)
    kappa=np.divide(accuracy-chance,1-chance,out=np.full_like(accuracy,np.nan),where=np.abs(1-chance)>1e-12)
    return {'accuracy':accuracy,'macro_f1':macro,'cohen_kappa':kappa,
            **{f'f1_{s}':f1[...,i] for i,s in enumerate(('wake','n1','n2','n3','rem'))}}


def load_epoch_confusions(path, subject_df, pooled):
    """Stream long-format predictions to avoid loading ~660K CSV records into memory."""
    required={'dataset','subject','recording','original_index','onset_seconds','true_stage','condition','model','predicted_stage'}
    cm={}
    count={}
    # Each (dataset,subject,condition,model) has 5x5 confusion matrix.
    for chunk in pd.read_csv(path,chunksize=100_000,encoding='utf-8-sig',dtype={'dataset':str,'subject':str,'recording':str}):
        assert_true(required.issubset(chunk.columns),'Epoch prediction columns missing: '+str(required-set(chunk.columns)))
        assert_true(chunk.true_stage.between(0,4).all() and chunk.predicted_stage.between(0,4).all(),
                    'Invalid stage labels in paired predictions')
        assert_true(chunk.condition.isin(CONDS).all() and chunk.model.isin(MODELS).all(),
                    'Unexpected prediction condition or model')
        for key,g in chunk.groupby(['dataset','subject','condition','model'],sort=False):
            a=cm.setdefault(key,np.zeros((5,5),dtype=np.int64))
            a+=np.bincount(5*g.true_stage.to_numpy(dtype=int)+g.predicted_stage.to_numpy(dtype=int),minlength=25).reshape(5,5)
            count[key]=count.get(key,0)+len(g)
    assert_true(len(cm)==606,'Incomplete epoch prediction keys')
    for r in subject_df.itertuples(index=False):
        key=(r.dataset,r.subject,r.condition,r.model)
        assert_true(count.get(key)==int(r.epochs),f'Epoch prediction count mismatch: {key}')
        meas=confusion_metrics(cm[key]);
        for metric in PRIMARY+STAGE_METRICS:
            assert_true(np.isclose(float(meas[metric]),float(getattr(r,metric)),atol=5e-7,rtol=0),
                        f'Epoch predictions disagree with per-subject {metric}: {key}')
    for r in pooled.itertuples(index=False):
        matrices=[v for k,v in cm.items() if k[0]==r.dataset and k[2]==r.condition and k[3]==r.model]
        a=np.sum(matrices,axis=0)
        assert_true(int(a.sum())==int(r.epochs),f'Epoch predictions disagree with pooled count: {r.dataset}')
        val=confusion_metrics(a)
        for metric in PRIMARY+STAGE_METRICS:
            assert_true(np.isclose(float(val[metric]),float(getattr(r,metric)),atol=5e-7,rtol=0),
                        f'Epoch predictions disagree with pooled {metric}: {r.dataset} {r.condition} {r.model}')
    return cm


def pooled_cluster_bootstrap(confusions, n_boot, seed):
    rng=np.random.default_rng(seed+101)
    results=[]
    for ds in COHORTS:
        people=sorted({k[1] for k in confusions if k[0]==ds}); n=len(people)
        sampled=rng.integers(0,n,size=(n_boot,n))
        # Paired indices across all models/conditions.
        scores={}
        for condition in CONDS:
            for model in MODELS:
                stack=np.stack([confusions[(ds,sub,condition,model)] for sub in people])
                original=confusion_metrics(stack.sum(axis=0))
                # Each resampled subject retains every epoch across all its recordings.
                metric_bs={metric:np.empty(n_boot) for metric in ALL_METRICS}
                for j,idx in enumerate(sampled):
                    val=confusion_metrics(stack[idx].sum(axis=0))
                    for metric in ALL_METRICS: metric_bs[metric][j]=val[metric]
                for metric in ALL_METRICS:
                    v=metric_bs[metric]
                    assert_true(np.isfinite(v).all(),f'Nonfinite bootstrap {ds} {metric}')
                    lo,hi=np.percentile(v,[2.5,97.5])
                    results.append({'dataset':ds,'condition':condition,'model':model,'metric':metric,
                                    'participants':n,'pooled_point_estimate':float(original[metric]),
                                    'ci95_low':float(lo),'ci95_high':float(hi),
                                    'bootstrap_unit':'participant', 'bootstrap_replicates':n_boot})
                scores[(condition,model)]=metric_bs
        # Differences calculated within each identical bootstrap sample.
        for metric in ALL_METRICS:
            definitions={
                'hybrid_minus_cnn__raw':scores[('raw','hybrid')][metric]-scores[('raw','cnn')][metric],
                'hybrid_minus_cnn__diagonal':scores[('diagonal','hybrid')][metric]-scores[('diagonal','cnn')][metric],
                'hybrid_minus_cnn__coral':scores[('coral','hybrid')][metric]-scores[('coral','cnn')][metric],
                'coral_minus_raw__cnn':scores[('coral','cnn')][metric]-scores[('raw','cnn')][metric],
                'coral_minus_raw__hybrid':scores[('coral','hybrid')][metric]-scores[('raw','hybrid')][metric],
                'coral_interaction__hybrid_vs_cnn':(scores[('coral','hybrid')][metric]-scores[('raw','hybrid')][metric])-(scores[('coral','cnn')][metric]-scores[('raw','cnn')][metric])
            }
            for contrast,values in definitions.items():
                lo,hi=np.percentile(values,[2.5,97.5])
                results.append({'dataset':ds,'condition':'contrast:'+contrast,'model':'paired',
                                'metric':metric,'participants':n,'pooled_point_estimate':float('nan'),
                                'ci95_low':float(lo),'ci95_high':float(hi),
                                'bootstrap_unit':'participant', 'bootstrap_replicates':n_boot})
    return pd.DataFrame(results)


def make_plots(subject_tests,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for contrast,metric,title,filename in (
      ('hybrid_minus_cnn__coral','cohen_kappa','Hybrid minus CNN: paired participant kappa','hybrid_vs_cnn_kappa.png'),
      ('coral_minus_raw__hybrid','accuracy','Full CORAL minus raw: paired participant accuracy','coral_vs_raw_accuracy.png'),
      ('coral_minus_raw__hybrid','f1_n1','Full CORAL minus raw: paired participant N1 F1','coral_n1_f1.png')):
        data=subject_tests[(subject_tests.contrast==contrast)&(subject_tests.metric==metric)].set_index('dataset').loc[list(COHORTS)]
        y=np.arange(len(COHORTS))
        center=data.mean_paired_difference.to_numpy()
        lower=center-data.ci95_low.to_numpy(); upper=data.ci95_high.to_numpy()-center
        fig,ax=plt.subplots(figsize=(9,4.6))
        ax.errorbar(center,y,xerr=np.vstack([lower,upper]),fmt='o',capsize=3)
        ax.axvline(0,linestyle='--',linewidth=1)
        ax.set_yticks(y,COHORTS);ax.invert_yaxis()
        ax.set_xlabel('Mean within-participant difference (95% bootstrap CI)')
        ax.set_title(title+' — exploratory')
        fig.tight_layout();fig.savefig(out/filename,dpi=180);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project-root',type=Path,default=root_default())
    ap.add_argument('--run-dir',type=Path,default=Path(DEFAULT_RUN))
    ap.add_argument('--output-dir',type=Path,default=Path(DEFAULT_OUT))
    action=ap.add_mutually_exclusive_group(required=True)
    action.add_argument('--preflight',action='store_true')
    action.add_argument('--analyze',action='store_true')
    ap.add_argument('--epoch-bootstrap',action='store_true',help='Validate paired_epoch_predictions.csv and calculate pooled cluster-bootstrap CIs')
    ap.add_argument('--bootstrap',type=int,default=2000)
    ap.add_argument('--permutations',type=int,default=20000)
    ap.add_argument('--seed',type=int,default=2026)
    args=ap.parse_args()
    assert_true(args.bootstrap>=100 and args.permutations>=100,'Bootstrap and permutation counts must each be >=100')
    root=args.project_root.resolve()
    run=(root/args.run_dir).resolve() if not args.run_dir.is_absolute() else args.run_dir.resolve()
    output=(root/args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir.resolve()
    assert_true(not output.exists() if args.analyze else True,
                f'Output already exists: {output} (use --output-dir with new version)')
    assert_true(output!=run and run not in output.parents and output not in run.parents,
                'Output must not be inside Step12 input run (or vice versa)')
    completed,subject,pooled=validate_inputs(run)
    ep=run/'paired_epoch_predictions.csv'
    print(f'STEP 13 inputs OK: 101 participants, 108 recordings, 110084 scored epochs; source status={completed["status"]}')
    print(f'Epoch-prediction file: {"FOUND" if ep.is_file() else "MISSING"} ({ep})')
    if args.epoch_bootstrap:
        assert_true(ep.is_file(),'--epoch-bootstrap needs Step12 paired_epoch_predictions.csv')
    if args.preflight:
        print('PREFLIGHT ONLY: no statistical outputs written')
        return 0
    output.mkdir(parents=True,exist_ok=False)
    print('Computing participant-paired tests...',flush=True)
    subject_tests=run_subject_tests(subject,args.bootstrap,args.permutations,args.seed)
    subject_tests.to_csv(output/'subject_paired_effects.csv',index=False)
    # Important: this is a descriptive cohort-by-cohort table, not a cross-dataset pooled p-value.
    cor=subject_tests[(subject_tests.contrast=='hybrid_minus_cnn__coral')&
                      (subject_tests.metric.isin(PRIMARY))]
    cor.to_csv(output/'primary_hybrid_corals.csv',index=False)
    pooled.to_csv(output/'step12_pooled_metrics_copy.csv',index=False)
    make_plots(subject_tests,output)
    if args.epoch_bootstrap:
        print('Validating epoch-level predictions against every subject and pooled metric...',flush=True)
        cm=load_epoch_confusions(ep,subject,pooled)
        print('Epoch prediction checks passed; computing pooled cluster bootstrap...',flush=True)
        pooled_cluster_bootstrap(cm,args.bootstrap,args.seed).to_csv(output/'pooled_subject_cluster_bootstrap.csv',index=False)
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
              'status':'EXPLORATORY_STATISTICS_NOT_SCIENTIFICALLY_CERTIFIED',
              'input_dir':str(run),'output_dir':str(output),'participants':101,
              'recordings':108,'scored_epochs':110084,'bootstrap':args.bootstrap,
              'permutations':args.permutations,'seed':args.seed,
              'epoch_bootstrap':args.epoch_bootstrap,
              'interpretation':{'primary_unit':'independent participant within a dataset',
                'subject_effect':'unweighted mean of paired subject-level metric differences',
                'pooled_effect':'epoch-weighted nonlinear metrics; use paired subject-cluster bootstrap only',
                'multiplicity':'Holm across 6 datasets x 3 primary metrics separately per contrast',
                'p_values':'paired sign-flip randomization, exploratory',
                'source_certification':'not established; ANPHY masks unapplied; RichSleep codebook and scoring origin provisional',
                'cross_cohort_inference':'no independence assumption across all epochs; dataset-specific inference only',
                'diagonal':'mostly equivalent to raw after per-channel zscore'},
              'input_sha256':{p.name:digest(p) for p in [run/'EVALUATION_COMPLETED.json',run/'pooled_metrics.csv',run/'per_subject_metrics.csv']+([ep] if args.epoch_bootstrap else [])}}
    (output/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('\nPRIMARY: paired hybrid minus CNN under CORAL')
    print(cor[['dataset','metric','participants','mean_paired_difference','ci95_low','ci95_high','p_value_two_sided','holm_p_primary_family']].to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    print(f'\nSTEP 13 COMPLETE: {output}')
    print('Results exploratory: Step11 source conventions remain provisional.')
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,OSError,KeyError) as e:
        print(f'ERROR {type(e).__name__}: {e}',file=sys.stderr)
        sys.exit(2)
