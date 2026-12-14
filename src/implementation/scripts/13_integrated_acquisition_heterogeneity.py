#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BOAS EEG Paper 2 | Integrated Step 13A–13E: statistics, acquisition evidence, and heterogeneity.

Input: Step 12 v2 files (completion JSON, per_subject_metrics.csv,
pooled_metrics.csv); paired_epoch_predictions.csv for stage composition and optional pooled
subject-cluster bootstrap and per-stage pooled confidence intervals.

By default no EEG/NPZ or checkpoints are opened; --include-signals reads only processed, normalized NPZ EEG to summarize frequencies.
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
DEFAULT_OUT = 'outputs/second_paper/external_statistics/step13_integrated_v2'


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



# ====================== 13B–13E ADDITIONS ===========================
# Evidence is deliberately separated from measurement and hypothesis.
import csv as _csv
from collections import defaultdict as _defaultdict

# Only insert documented values. Year of public repository release is NOT
# interchangeable with year of signal acquisition or source publication.
PROTOCOL_EVIDENCE = [
 dict(dataset='BOAS', recording_year_start='', recording_year_end='', publication_year='', publication_year_type='UNVERIFIED', source_setting='simultaneous PSG and wearable headband', device='Micromed Brain Quick Plus Evolution (PSG); Bitbrain forehead headband', native_modality='PSG plus wearable', originally_recorded_channels='', scalp_reference='REQUIRES_SOURCE_VERIFICATION', annotation_standard='', source_url='https://nemar.org/dataset/on005555', evidence_status='DATASET_DESCRIPTION; DEVICE-SPECIFIC INPUT NEEDS VERIFICATION', notes='128 recording nights; do not confuse headband channel setup with 6 PSG channels selected for this study'),
 dict(dataset='EESM17', recording_year_start=2017, recording_year_end=2017, publication_year='', publication_year_type='UNVERIFIED', source_setting='home overnight', device='', native_modality='scalp PSG and ear EEG', originally_recorded_channels='', scalp_reference='REQUIRES_SOURCE_VERIFICATION', annotation_standard='', source_url='https://github.com/OpenNeuroDatasets/ds004348', evidence_status='DATASET README YEAR/SETTING', notes='Use scalp PSG input only; avoid attributing ear electrode characteristics to the selected 6 scalp channels'),
 dict(dataset='Surrey', recording_year_start=2017, recording_year_end=2017, publication_year=2018, publication_year_type='SOURCE STUDY', source_setting='Surrey clinical sleep laboratory', device='SOMNOmedics PSG plus cEEGrid; verify record-specific selection', native_modality='simultaneous PSG and around-ear cEEGrid', originally_recorded_channels='', scalp_reference='CROSS-MASTOID SOURCE PROOF REQUIRED', annotation_standard='', source_url='https://pmc.ncbi.nlm.nih.gov/articles/PMC6276915/', evidence_status='SOURCE STUDY+DATASET README', notes='2018 source paper may describe a study subset; analyzed 19 recordings require separate provenance'),
 dict(dataset='EESM23', recording_year_start=2020, recording_year_end=2022, publication_year='', publication_year_type='UNVERIFIED', source_setting='home overnight', device='TMSi Mobita PSG (VERIFY LOCAL SESSION)', native_modality='PSG for first two sessions plus ear EEG', originally_recorded_channels='', scalp_reference='REQUIRES_SOURCE_VERIFICATION', annotation_standard='BIDS events recording-relative', source_url='https://nemar.org/dataset/on005178', evidence_status='DATASET DESCRIPTION; VERIFY LOCAL SESSION HEADER', notes='17 of 20 potential PSG sessions retained; ear-only sessions excluded'),
 dict(dataset='ISRUC_III', recording_year_start='', recording_year_end='', publication_year=2016, publication_year_type='SOURCE PAPER', source_setting='clinical overnight PSG', device='SomnoStar Pro (reported dataset setup; verify subgroup III)', native_modality='PSG', originally_recorded_channels='', scalp_reference='REQUIRES_SOURCE_VERIFICATION', annotation_standard='manual sleep scoring', source_url='https://doi.org/10.1016/j.cmpb.2015.10.013', evidence_status='SOURCE PAPER', notes='Subgroup III is healthy participants; do not use 2016 as acquisition year'),
 dict(dataset='ANPHY', recording_year_start='', recording_year_end='', publication_year=2024, publication_year_type='SOURCE PAPER', source_setting='overnight monitored high-density EEG', device='', native_modality='83-channel high-density scalp EEG with PSG', originally_recorded_channels=83, scalp_reference='TP9/TP10 proxy unresolved against original mastoids', annotation_standard='AASM; artifact mask meaning composite', source_url='https://doi.org/10.1038/s41597-024-03722-1', evidence_status='PEER-REVIEWED DATA DESCRIPTOR', notes='All 29 mask files present; row/channel identity not established; masks not applied'),
 dict(dataset='RichSleep', recording_year_start='', recording_year_end='', publication_year=2023, publication_year_type='REPOSITORY VERSION', source_setting='sleep beds, overnight monitored PSG', device='', native_modality='multi-sensor PSG including 6 scalp EEG', originally_recorded_channels=6, scalp_reference='F3-A2,F4-A1,C3-A2,C4-A1,O1-A2,O2-A1 (provider listing)', annotation_standard='NUMERIC CODEBOOK AND TIME ORIGIN UNVERIFIED', source_url='https://data.mendeley.com/datasets/35dp3db8yj/1', evidence_status='PUBLISHER DATASET LISTING', notes='2023 is repository publication, not verified recording year; stage codebook remains provisional'),
]


def protocol_table(user_csv=None):
    p=pd.DataFrame(PROTOCOL_EVIDENCE)
    if user_csv is not None:
        q=pd.read_csv(user_csv,keep_default_na=False)
        assert_true('dataset' in q.columns and not q.dataset.duplicated().any(),'Protocol override must have unique dataset column')
        assert_true(set(q.dataset).issubset(set(p.dataset)),'Unknown dataset in protocol override')
        for row in q.to_dict('records'):
            ds=row['dataset']; idx=p.index[p.dataset==ds][0]
            for k,v in row.items():
                if k!='dataset' and k in p.columns and str(v).strip()!='':p.loc[idx,k]=v
    return p


def summarize_recording_year(p):
    out=p.copy()
    for col in ('recording_year_start','recording_year_end','publication_year'):
        out[col]=pd.to_numeric(out[col],errors='coerce')
    out['acquisition_midyear']=np.where(out.recording_year_start.notna()&out.recording_year_end.notna(),
         (out.recording_year_start+out.recording_year_end)/2,np.nan)
    out['publication_minus_acquisition_years']=out.publication_year-out.acquisition_midyear
    return out


def stage_distribution(path, n_expected):
    """Read only the raw CNN row once per scored epoch; never count six duplicates."""
    rows=[]
    totals=_defaultdict(lambda:np.zeros(5,dtype=np.int64))
    n=0
    for chunk in pd.read_csv(path,chunksize=150000,encoding='utf-8-sig'):
        chosen=chunk[(chunk.condition=='raw')&(chunk.model=='cnn')]
        for (ds,sub),g in chosen.groupby(['dataset','subject']):
            labels=g.true_stage.to_numpy(dtype=int)
            assert_true(np.isin(labels,np.arange(5)).all(),'Invalid stage')
            totals[(ds,sub)]+=np.bincount(labels,minlength=5)
            n+=len(labels)
    assert_true(n==n_expected,f'Unique scored epoch count {n} != {n_expected}')
    for (ds,sub),freq in sorted(totals.items()):
        r={'dataset':ds,'subject':sub,'epochs':int(freq.sum())}
        for j,stage in enumerate(('wake','n1','n2','n3','rem')):
            r[f'count_{stage}']=int(freq[j]);r[f'proportion_{stage}']=float(freq[j]/freq.sum())
        r['n1_low_support']=bool(freq[1]<10)
        rows.append(r)
    return pd.DataFrame(rows)


def leave_one_subject_out(subject):
    """Jackknife influence of individual subjects on unweighted mean paired effect."""
    rows=[]
    for ds,g in subject.groupby('dataset'):
        for metric in ('accuracy','macro_f1','cohen_kappa','f1_n1'):
            p=g.pivot(index='subject',columns=['condition','model'],values=metric)
            for contrast,values in (
              ('hybrid_minus_cnn__coral',p[('coral','hybrid')]-p[('coral','cnn')]),
              ('coral_minus_raw__hybrid',p[('coral','hybrid')]-p[('raw','hybrid')])):
                a=values.to_numpy(float);n=len(a);mu=float(a.mean())
                for i,pid in enumerate(p.index):
                    alt=float((a.sum()-a[i])/(n-1))
                    rows.append({'dataset':ds,'subject_omitted':pid,'metric':metric,'contrast':contrast,
                                 'participants':n,'original_mean':mu,'mean_without_subject':alt,
                                 'change_if_omitted':alt-mu,'sign_reversal':bool((mu>0 and alt<=0) or (mu<0 and alt>=0))})
    return pd.DataFrame(rows)


def leave_one_dataset_out(subject):
    """DESCRIPTIVE macro-across-cohort effect; no cross-dataset inferential p-values."""
    rows=[]
    for metric in ('accuracy','macro_f1','cohen_kappa','f1_n1'):
        points={}
        for ds,g in subject.groupby('dataset'):
            p=g.pivot(index='subject',columns=['condition','model'],values=metric)
            points[ds]={
                'hybrid_minus_cnn__coral':float((p[('coral','hybrid')]-p[('coral','cnn')]).mean()),
                'coral_minus_raw__hybrid':float((p[('coral','hybrid')]-p[('raw','hybrid')]).mean())}
        for contrast in ('hybrid_minus_cnn__coral','coral_minus_raw__hybrid'):
            vals=np.array([points[k][contrast] for k in sorted(points)])
            for omit in sorted(points):
                rest=[points[k][contrast] for k in points if k!=omit]
                rows.append({'metric':metric,'contrast':contrast,'excluded_cohort':omit,'all_six_unweighted_cohort_mean':float(vals.mean()),
                             'other_five_cohort_mean':float(np.mean(rest)),'other_five_min':float(np.min(rest)),
                             'other_five_max':float(np.max(rest)),'interpretation':'DESCRIPTIVE ONLY; n=6 cohorts'})
    return pd.DataFrame(rows)


def cohort_stage_and_effects(stage,subject,pooled,protocol):
    stages=stage.groupby('dataset').agg(**{f'proportion_{x}':(f'count_{x}',lambda a: float(a.sum())) for x in ['wake','n1','n2','n3','rem']})
    denom=stage.groupby('dataset').epochs.sum()
    for c in stages.columns:stages[c]/=denom
    stages=stages.reset_index()
    effects=[]
    for ds,g in subject.groupby('dataset'):
        p=g.pivot(index='subject',columns=['condition','model'],values=['accuracy','cohen_kappa','macro_f1','f1_n1'])
        eff={'dataset':ds,'participants':len(p)}
        for metric in ['accuracy','cohen_kappa','macro_f1','f1_n1']:
            eff[f'paired_hybrid_minus_cnn_coral_{metric}']=float((p[(metric,'coral','hybrid')]-p[(metric,'coral','cnn')]).mean())
            eff[f'paired_coral_minus_raw_hybrid_{metric}']=float((p[(metric,'coral','hybrid')]-p[(metric,'raw','hybrid')]).mean())
        effects.append(eff)
    r=protocol.merge(stages,on='dataset',how='left').merge(pd.DataFrame(effects),on='dataset',how='left')
    pooled_h=pooled[(pooled.condition=='coral')&(pooled.model=='hybrid')][['dataset','accuracy','macro_f1','cohen_kappa','f1_n1']]
    pooled_h=pooled_h.rename(columns={c:'hybrid_coral_pooled_'+c for c in ['accuracy','macro_f1','cohen_kappa','f1_n1']})
    return r.merge(pooled_h,on='dataset',how='left')


def descriptive_associations(cohort,participant,stage):
    from scipy.stats import spearmanr
    rows=[]
    candidates=['proportion_n1','proportion_n2','proportion_n3','proportion_rem','acquisition_midyear']
    outcomes=['hybrid_coral_pooled_accuracy','hybrid_coral_pooled_cohen_kappa','hybrid_coral_pooled_macro_f1',
              'paired_coral_minus_raw_hybrid_cohen_kappa','paired_hybrid_minus_cnn_coral_cohen_kappa']
    for x in candidates:
        for y in outcomes:
            b=cohort[[x,y]].apply(pd.to_numeric,errors='coerce').dropna()
            if len(b)<5 or b[x].nunique()<3 or b[y].nunique()<3:
                rho=np.nan;status='NOT_ESTIMABLE_SMALL_N_OR_MISSING_SOURCE_YEARS'
            else:
                rho=float(spearmanr(b[x],b[y]).statistic);status='DESCRIPTIVE_ECOLOGICAL_NO_P_VALUE'
            rows.append({'scope':'cohort','predictor':x,'outcome':y,'n_datasets':len(b),
                         'spearman_rho':rho,'status':status,
                         'note':'Association is not causal; acquisition year is not publication year'})
    # Additional within-cohort stage prevalence analyses, not independent EEG epochs.
    sub=participant[['dataset','subject','cohen_kappa','accuracy','f1_n1']].copy()
    sub=sub.merge(stage[['dataset','subject','proportion_n1','proportion_n3','proportion_rem']],on=['dataset','subject'])
    for ds,g in sub.groupby('dataset'):
        for x in ('proportion_n1','proportion_n3','proportion_rem'):
            for y in ('cohen_kappa','accuracy','f1_n1'):
                if g[x].nunique()<3 or g[y].nunique()<3:r=np.nan
                else:r=float(spearmanr(g[x],g[y]).statistic)
                rows.append({'scope':'within_dataset_participant','dataset':ds,'predictor':x,'outcome':y,
                             'n_datasets':len(g),'spearman_rho':r,'status':'EXPLORATORY_NO_P_VALUE',
                             'note':'Performance and stage prevalence share outcome labels; interpretation is descriptive'})
    return pd.DataFrame(rows)


def spectral_one(x, rate=128):
    """Features from standardized waveforms; absolute electrode voltage is LOST."""
    assert_true(x.ndim==3 and x.shape[1:]==(6,3840),'Unexpected NPZ EEG shape')
    n=min(len(x),40)
    if n==0:return None
    pick=np.linspace(0,len(x)-1,n,dtype=int)
    sig=np.asarray(x[pick],dtype=np.float64)
    assert_true(np.isfinite(sig).all(),'Nonfinite normalized EEG')
    from scipy.signal import welch
    freqs,power=welch(sig,fs=rate,axis=-1,nperseg=512,noverlap=256)
    band=(freqs>=.5)&(freqs<=45)
    total=np.trapz(power[...,band],freqs[band],axis=-1)
    total=np.maximum(total,1e-12)
    result={}
    for name,a,b in [('delta',.5,4),('theta',4,8),('alpha',8,12),('sigma',12,16),('beta',16,30),('high',30,45)]:
        keep=(freqs>=a)&(freqs<=b)
        frac=np.trapz(power[...,keep],freqs[keep],axis=-1)/total
        result[f'relative_power_{name}']=float(np.mean(frac))
    # Correlation of z-normalized signals is directly comparable across signals.
    corr=[]
    for record in sig:
        mat=np.corrcoef(record)
        corr.extend(np.abs(mat[np.triu_indices(6,1)]).tolist())
    result['mean_abs_interchannel_corr']=float(np.nanmean(corr))
    result['sampled_epochs']=int(n)
    return result


def signal_domain_features(root,protocol, max_files_per_dataset=None):
    """One recording at a time. Never writes to EEG input directory."""
    base=root/'data/processed/external_paper2_reprocessed'
    rows=[]
    for ds in COHORTS:
        folder=base/ds
        if not folder.is_dir():raise FileNotFoundError(f'Processed EEG directory missing: {folder}')
        files=sorted(folder.glob('*.npz'))
        assert_true(bool(files),f'No NPZ in {folder}')
        if max_files_per_dataset:files=files[:max_files_per_dataset]
        for j,path in enumerate(files,1):
            with np.load(path,allow_pickle=False) as z:
                xx=np.asarray(z['X'],dtype=np.float32)
                feat=spectral_one(xx)
                n=len(xx)
            del xx
            rows.append({'dataset':ds,'recording':path.name,'epochs_total':n,**feat,
                         'waveform_basis':'STANDARDIZED_SCORED_EEG_ONLY',
                         'limitations':'Not absolute voltage, line noise >45Hz removed; sampling at most 40 epochs per recording'})
            if j==1 or j%10==0 or j==len(files):print(f' SIGNAL {ds} {j}/{len(files)}',flush=True)
    return pd.DataFrame(rows)


def write_heterogeneity_figures(cohort,stage,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=cohort[cohort.dataset!='BOAS'].set_index('dataset').loc[list(COHORTS)]
    fig,ax=plt.subplots(figsize=(10,5))
    a=data.hybrid_coral_pooled_accuracy.to_numpy(float)
    bars=ax.bar(np.arange(6),100*a)
    ax.set_xticks(np.arange(6),list(COHORTS),rotation=25,ha='right')
    ax.set_ylabel('Hybrid full CORAL accuracy (%)')
    ax.set_ylim(0,100);ax.set_title('External validation — exploratory')
    for b,v in zip(bars,a):ax.text(b.get_x()+b.get_width()/2,100*v+1,f'{v*100:.1f}%',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(out/'external_accuracy_by_cohort.png',dpi=180);plt.close(fig)
    stages=['wake','n1','n2','n3','rem'];fig,ax=plt.subplots(figsize=(10,5));bottom=np.zeros(6)
    for st in stages:
        z=data[f'proportion_{st}'].to_numpy(float)
        ax.bar(np.arange(6),z,bottom=bottom,label=st.upper());bottom+=z
    ax.set_xticks(np.arange(6),list(COHORTS),rotation=25,ha='right');ax.set_ylabel('Fraction of scored epochs')
    ax.set_title('Stage mix differs across cohorts');ax.legend(ncol=5,fontsize=8)
    fig.tight_layout();fig.savefig(out/'stage_distribution_by_cohort.png',dpi=180);plt.close(fig)


def explanatory_report(cohort, loo, years, output):
    r=[]
    r.append('# BOAS Paper 2 — Step 13 integrated heterogeneity review')
    r.append('')
    r.append('**Status: EXPLORATORY, NOT SOURCE-CERTIFIED.** All metrics refer to frozen seed-2025 models.')
    r.append('')
    r.append('## Acquisition research design')
    r.append('Recording year, study publication year and repository release are separate variables. Missing entries are NOT imputed.')
    r.append('Selected F3/F4/C3/C4/O1/O2 scalp PSG channels must not be mistaken for the ear-EEG or wearable channel set also present in source studies.')
    r.append('Signal spectra are measured after 0.5–45 Hz preprocessing and per-channel normalization; they do not reveal native voltage amplitude or amplifier noise floor.')
    r.append('')
    r.append('## Comparative observations')
    for x in cohort[cohort.dataset!='BOAS'].itertuples(index=False):
        r.append(f'- **{x.dataset}**: hybrid full-CORAL accuracy {x.hybrid_coral_pooled_accuracy:.3f}, '
                 f'kappa {x.hybrid_coral_pooled_cohen_kappa:.3f}, N1 prevalence {x.proportion_n1:.3f}; '
                 f'paired hybrid–CNN kappa {x.paired_hybrid_minus_cnn_coral_cohen_kappa:+.3f}; '
                 f'paired CORAL–raw kappa {x.paired_coral_minus_raw_hybrid_cohen_kappa:+.3f}. '
                 f'Native modality: {x.native_modality}; setting: {x.source_setting}.')
    r.append('')
    r.append('## Interpretation boundaries')
    r.extend(['- Dataset/year effects are ecological (only six independent external cohorts); no causal technology trend is estimated.',
              '- The signal analysis measures selected preprocessed scalp channels, not the performance of ear-EEG devices.',
              '- Stage prevalence, labels, recording reference and annotation timebase are potential confounders.',
              '- Unresolved ANPHY artifact masks and RichSleep codebook/clock remain explicitly provisional.',
              '- Where recording years are missing, no year-versus-accuracy correlation or regression should be presented.',
              '- Missing dataset-specific hardware, native sampling frequency, original electrode contact type, filtering and scorers require source verification; do not infer from harmonized 128 Hz.',
              '- Leave-one-participant and leave-one-cohort sensitivity tables are descriptive robustness diagnostics, not validation of missing source provenance.',
              '- External comparisons use one validation-selected model pair; five training seeds do not imply five external independent replicates.'])
    r.append('')
    r.append('## Source links and verification status')
    for x in years.itertuples(index=False):
        r.append(f'- {x.dataset}: {x.source_url} | {x.evidence_status} | {x.notes}')
    (output/'scientific_interpretation.md').write_text('\n'.join(r)+'\n',encoding='utf-8')


def extend_step13(root,run,output,subject,pooled,epoch_path,protocol_override=None,include_signals=False):
    assert_true(epoch_path.is_file(),'Integrated Step 13 needs paired_epoch_predictions.csv')
    years=summarize_recording_year(protocol_table(protocol_override))
    years.to_csv(output/'recording_protocol_evidence.csv',index=False)
    print('Calculating participant influence and stage composition...',flush=True)
    stage=stage_distribution(epoch_path,110084)
    stage.to_csv(output/'participant_stage_composition.csv',index=False)
    jack=leave_one_subject_out(subject);jack.to_csv(output/'participant_influence_jackknife.csv',index=False)
    leave_one_dataset_out(subject).to_csv(output/'leave_one_dataset_out.csv',index=False)
    selected=subject[(subject.condition=='coral')&(subject.model=='hybrid')]
    cohort=cohort_stage_and_effects(stage,subject,pooled,years)
    cohort.to_csv(output/'cohort_heterogeneity_evidence.csv',index=False)
    descriptive_associations(cohort,selected,stage).to_csv(output/'heterogeneity_descriptive_associations.csv',index=False)
    if include_signals:
        print('Analyzing normalized EEG signals (one recording at a time)...',flush=True)
        signal=signal_domain_features(root,years)
        signal.to_csv(output/'recording_signal_features.csv',index=False)
        agg=signal.groupby('dataset').agg({k:'mean' for k in signal.columns if k.startswith('relative_power_') or k=='mean_abs_interchannel_corr'})
        agg.reset_index().to_csv(output/'cohort_signal_features.csv',index=False)
    write_heterogeneity_figures(cohort,stage,output)
    explanatory_report(cohort,jack,years,output)
    return {'recording_protocol_evidence':'literature-anchored but requires field-by-field original source certification',
            'stage_profiles':'from Step12 raw CNN truth labels, exactly one row per epoch',
            'signal_features':bool(include_signals),'missing_years_not_imputed':True,
            'cohort_year_causality':'NOT SUPPORTED BY N=6'}
# ======================== END ADDITIONS ==============================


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
    ap.add_argument('--include-signals',action='store_true',help='Analyze normalized saved EEG X; slower, read-only')
    ap.add_argument('--protocol-csv',type=Path,default=None,help='Optional dataset acquisition evidence corrections; no guessed values')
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
    assert_true(ep.is_file(),'Integrated 13B-E requires the Step12 epoch prediction file')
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
    override=(root/args.protocol_csv).resolve() if args.protocol_csv and not args.protocol_csv.is_absolute() else args.protocol_csv
    extended=extend_step13(root,run,output,subject,pooled,ep,protocol_override=override,include_signals=args.include_signals)
    manifest={'expanded_step13':extended,'created_utc':datetime.now(timezone.utc).isoformat(),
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
