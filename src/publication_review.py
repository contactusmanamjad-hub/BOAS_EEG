"""Additional scientific review outputs; no fitting or inference."""
from itertools import product
import numpy as np
import pandas as pd

CONTRASTS = {
    'Partial vs raw': (('bigru','partial'),('bigru','raw')),
    'Partial vs full': (('bigru','partial'),('bigru','full')),
    'BiGRU vs frozen DeepSleepNet (P)': (('bigru','partial'),('deep_frozen','partial')),
    'BiGRU (P) vs CNN (R)': (('bigru','partial'),('cnn','raw')),
}

def cohort_uncertainty(metrics):
    p=metrics.loc[metrics.population.eq('strict_qc')]
    keys=['dataset','subject','seed','model','condition']
    if len(p)!=7575 or p.duplicated(keys).any(): raise ValueError('Invalid strict-QC grid')
    w=p.pivot(index=['dataset','subject','seed'],columns=['model','condition'],values='macro_f1').sort_index()
    if w.shape!=(505,15) or not np.isfinite(w.to_numpy()).all(): raise ValueError('Incomplete paired grid')
    if set(w.index.get_level_values('seed'))!={7,42,99,123,2025} or not w.groupby(level=['dataset','subject']).size().eq(5).all(): raise ValueError('Seed grid mismatch')
    cohort=pd.DataFrame({label:100*(w[a]-w[b]).groupby(level=['dataset','subject']).mean().groupby(level='dataset').mean() for label,(a,b) in CONTRASTS.items()})
    if set(cohort.index)!={'ANPHY','EESM17','EESM23','ISRUC_III','RichSleep','Surrey'}: raise ValueError('Cohort mismatch')
    n=len(cohort); draws=np.array(list(product(range(n),repeat=n)),dtype=np.int8)
    rows=[]
    for label in cohort:
        v=cohort[label].to_numpy(); lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975]); loo=(v.sum()-v)/(n-1)
        rows.append(dict(contrast=label,gain_pp=v.mean(),cohort_ci_low_pp=lo,cohort_ci_high_pp=hi,positive_cohorts=int((v>0).sum()),cohorts=n,loo_min_pp=loo.min(),loo_max_pp=loo.max(),bootstrap_samples=len(draws),covariance_refitted=False))
    a=pd.DataFrame(rows)
    expected=np.array([[2.7391,1.3323,4.1856],[3.0257,2.3282,3.8088],[.5796,-1.3630,2.5223],[6.7729,5.7625,7.9691]])
    if not np.allclose(a[['gain_pp','cohort_ci_low_pp','cohort_ci_high_pp']],expected,atol=.000051,rtol=0): raise ValueError('Cohort bootstrap replay mismatch')
    return a,cohort.reset_index()

def timing_repeatability(t):
    if len(t)!=18 or t.duplicated(['model','repeat']).any() or not t.groupby('model').size().eq(3).all() or not t.prediction_mismatches.eq(0).all() or not np.isfinite(t.seconds).all() or not t.seconds.gt(0).all(): raise ValueError('Invalid timing evidence')
    w=t.pivot(index='repeat',columns='model',values='seconds')
    if set(w.index)!={1,2,3} or not np.isfinite(w.to_numpy()).all(): raise ValueError('Incomplete repeat grid')
    ratios=w.div(w.bigru,axis=0)
    a=t.groupby('model').seconds.agg(['mean','std']).rename(columns={'mean':'mean_seconds','std':'sd_seconds'})
    a['cv_pct']=100*a.sd_seconds/a.mean_seconds
    for col,fn in [('ratio_min','min'),('ratio_median','median'),('ratio_max','max'),('ratio_sd','std')]: a[col]=getattr(ratios,fn)()
    return a.reset_index(),ratios.reset_index()

# Transcription of checksum-pinned architecture definitions, not a new model.
# The actual source hashes are checked by the installer and publication loader.
def benchmark_settings():
    rows=[
    ('CNN','Conv filters / kernels / strides','32,64,128 / 15,9,7 / 1,1,1'),
    ('CNN','Pooling / activation','Max 2/2 after first two blocks; global average; BN, GELU'),
    ('CNN','Classifier / dropout','1x1 conv 128-64-5; 0.40'),
    ('CNN-BiGRU','Temporal / classifier','Frozen CNN; 1 bidirectional GRU, 64/direction; residual 128-64-5, GELU, dropout 0.15'),
    ('TinySleepNet','Conv filters / kernels / strides','128,128,128,128 / 64,8,8,8 / 8,1,1,1'),
    ('TinySleepNet','Pooling / BN / activation','SAME max 8/8 then 4/4; eps 0.001, momentum 0.01; ReLU'),
    ('TinySleepNet','Temporal / classifier','1 peephole LSTM, 128 units; linear 128-5; dropout 0.5'),
    ('DeepSleepNet','Small branch filters / kernels / strides','64,128,128,128 / 64,8,8,8 / 8,1,1,1'),
    ('DeepSleepNet','Large branch filters / kernels / strides','64,128,128,128 / 512,6,6,6 / 64,1,1,1'),
    ('DeepSleepNet','Pooling / BN / activation','SAME max small 8/8 then 4/4; large 4/4 then 2/2; eps 1e-5, momentum 0.001; ReLU'),
    ('DeepSleepNet','Temporal / classifier','2 peephole LSTM layers per direction, 512 units; residual projection 1024; linear 1024-5; dropout 0.5'),
    ('Tiny / Deep','Peephole initialization','Zero recurrent states and peephole weights; zero input bias; forget offset +1'),
    ('SleepDG','Conv filters / kernels / strides','64,128,256,512 / 63,9,9,9 / 8,1,1,1'),
    ('SleepDG','Pooling / activation','Max 9/2 padding 4 after each block; global average; BN, GELU'),
    ('SleepDG','Transformer','1 layer; 8 heads; embedding and MLP 512; learnable positions up to 20; pre-LN; eps 1e-6'),
    ('SleepDG','Projection / classifier','512-512-5; dropout and attention dropout 0.1; no reconstruction or domain loss'),
    ]
    return pd.DataFrame(rows,columns=['Model','Component','Configuration'])

def review_tables(d,table,src):
    a,c=cohort_uncertainty(d['participant_metrics.csv']); src(a,'cohort_bootstrap_full_precision'); src(c,'cohort_bootstrap_effects_by_dataset'); table(a,'cohort_bootstrap_sensitivity')
    config=benchmark_settings()
    from .publication_training import NAMES
    training=d['publication_training_per_seed'].drop_duplicates('model').set_index('model')
    rows=[]
    for m in ['cnn','bigru','tiny','deep_pretrain','deep_frozen','sleepdg']:
        x=training.loc[m]
        rows.append((NAMES[m], 'Training / scheduler', f"Batch {int(x.batch_size)} {x.batch_unit}; sequence {x.sequence_length}; ReduceLROnPlateau patience {int(x.scheduler_patience)}, factor {x.scheduler_factor:g}, min LR {x.minimum_lr:g}"))
    config=pd.concat([config,pd.DataFrame(rows,columns=config.columns)],ignore_index=True)
    table(config,'benchmark_architecture_details')


def extend_timing_table(frame, d, src):
    from .publication_training import NAMES
    a,r=timing_repeatability(d['publication_source_timing'])
    src(a,'boas_timing_repeatability_full_precision'); src(r,'boas_timing_ratios_by_repeat')
    a['model']=a.model.map(NAMES)
    return frame.merge(a,on='model',validate='one_to_one',how='left')
