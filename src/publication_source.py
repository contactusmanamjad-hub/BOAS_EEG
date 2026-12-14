"""Publication-only source-domain replay from the audited frozen evidence.

The supplemental input hash manifest is independent of the immutable experiment registry.
No models are loaded, trained or evaluated on raw EEG by this module.
"""
from pathlib import Path
import json

BASE = Path('archive/frozen_experiments')
HOLD = BASE / 'boas_heldout/optimized_five_seed_L1_v1'
BENCH = BASE / 'published_benchmarks'
OVERNIGHT = BENCH / 'overnight_comparison_v1'
DG = BENCH / 'sleepdg_backbone_v1'
CAL = BASE / 'boas_source_coral_calibration_v1'
SEEDS = [7, 42, 99, 123, 2025]
ORDER = ['cnn', 'bigru', 'tiny', 'deep_frozen', 'sleepdg']
LABELS = dict(zip(ORDER, ['CNN', 'CNN + BiGRU', 'TinySleepNet*', 'DeepSleepNet* (frozen)', 'SleepDG* backbone']))
LABELS.update(mlp='CNN–MLP', deep_original='DeepSleepNet* (fine-tuned)')
F1 = ['f1_wake', 'f1_n1', 'f1_n2', 'f1_n3', 'f1_rem']
METRICS = ['accuracy', 'macro_f1', 'weighted_f1', 'cohen_kappa', *F1]
KEYS = ['recording', 'pid', 'original_index', 'onset_seconds', 'true_stage']


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def load_source(root, d, reg, record, inside):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
    from .visualization import sha

    pins_path = root / 'configs/publication_source_inputs.json'
    pins = json.loads(record(pins_path, 'cb1727c24dea58a3efd0f5192c635f47a69b911d8366c79e4e8c33a85b52be08').read_text())
    need(pins['schema'] == 1, 'Invalid publication source input schema')
    files = pins['files']
    used = set()

    def pinned(rel):
        rel = str(rel)
        need(rel in files, f'Unpinned source input: {rel}')
        used.add(rel)
        return record(root / rel, files[rel])

    def read(rel):
        return pd.read_csv(pinned(rel))

    def manifest(rel):
        return json.loads(pinned(rel).read_text())

    def same(a, b, keys, metrics):
        cols = keys + metrics
        pd.testing.assert_frame_equal(a[cols].sort_values(keys).reset_index(drop=True), b[cols].sort_values(keys).reset_index(drop=True), check_dtype=False, check_names=False, check_exact=False, atol=1e-9, rtol=0)

    def grid(df, models):
        need(len(df) == len(models)*len(SEEDS) and not df.duplicated(['model','seed']).any(), 'Incomplete source model/seed grid')
        need(set(df.model)==set(models) and df.groupby('model').seed.apply(lambda s:set(s)==set(SEEDS)).all(), 'Wrong source model/seed identities')

    def summary(df, metrics):
        a = df.groupby('model')[metrics].agg(['mean','std'])
        a.columns = ['_'.join(k) for k in a.columns]
        return a.reset_index()

    entry = reg['experiments']['E14.6']['manifest']
    selected_path = record(inside(root, entry['path']), entry['sha256'])
    selected = json.loads(selected_path.read_text())
    selected_rel = selected_path.parent.relative_to(root)
    split_entry = reg['protocols']['source_split']
    split = pd.read_csv(record(inside(root,split_entry['path']),split_entry['sha256']))
    need(not split.participant_id.duplicated().any() and split.groupby('pid').split.nunique().eq(1).all(), 'Source split leakage or duplicate recording')
    test = split[split.split=='test']
    need(len(test)==17 and test.pid.nunique()==15, 'Unexpected source test split')
    reference = None
    rows = []
    for seed in SEEDS:
        paired = HOLD/f'seed_{seed}'
        sources = [(paired,'EVALUATION_COMPLETED.json','paired_epoch_predictions.csv', ['cnn','mlp','bigru']),
                   (OVERNIGHT/'tiny'/f'seed_{seed}','EVALUATION_COMPLETED.json','heldout_predictions.csv',['tiny']),
                   (OVERNIGHT/'deep'/f'seed_{seed}','EVALUATION_COMPLETED.json','heldout_predictions.csv',['deep_original']),
                   (DG/'sleepdg'/f'seed_{seed}','EVALUATION_COMPLETED.json','heldout_predictions.csv',['sleepdg']),
                   (selected_rel/f'seed_{seed}','COMPLETED.json','heldout_predictions.csv',['deep_frozen'])]
        for folder, meta_name, pred_name, models in sources:
            meta = manifest(folder/meta_name)
            if models == ['deep_frozen']:
                need(sha(root/folder/meta_name)==selected['files'][f'seed_{seed}/{meta_name}'], 'Selected evaluation manifest mismatch')
                need(meta['seed']==seed and meta['validation_reproduced'], 'Selected validation identity mismatch')
            elif len(models)==3:
                need(meta['fingerprint']['seed']==seed, 'Paired evaluation seed mismatch')
            else:
                need(meta['identity']['seed']==seed and meta['identity']['model']==('deep' if models==['deep_original'] else models[0]) and meta['validation_reproduced'], 'Benchmark identity mismatch')
            pred = pinned(folder/pred_name)
            need(sha(pred)==meta['files'][pred_name], f'Prediction checksum mismatch: {pred}')
            a = pd.read_csv(pred)
            need(len(a)==17045 and not a[KEYS].isna().any().any() and not a.duplicated(['recording','original_index']).any(), 'Source prediction population mismatch')
            ids=a[['recording','pid']].drop_duplicates().rename(columns={'recording':'participant_id'})
            same(ids,test,['participant_id'],['pid'])
            a=a.sort_values(KEYS).reset_index(drop=True)
            if reference is None: reference=a[KEYS].copy()
            pd.testing.assert_frame_equal(a[KEYS],reference)
            need(a.true_stage.isin(range(5)).all(),'Invalid reference class')
            for model in models:
                if model in reg['checkpoints']:
                    digest = meta['fingerprint'][model+'_sha256'] if len(models)==3 else (meta['checkpoint_sha256'] if model=='deep_frozen' else meta['identity']['checkpoint_sha256'])
                    need(digest==reg['checkpoints'][model][str(seed)]['sha256'],f'Registered checkpoint identity mismatch: {model}/{seed}')
                y=a.true_stage; p=a[model if len(models)==3 else 'raw']
                need(p.isin(range(5)).all(),'Invalid predicted class')
                f=f1_score(y,p,labels=list(range(5)),average=None,zero_division=0)
                rows.append(dict(seed=seed,model=model,accuracy=accuracy_score(y,p),macro_f1=f.mean(),weighted_f1=f1_score(y,p,labels=list(range(5)),average='weighted',zero_division=0),cohen_kappa=cohen_kappa_score(y,p,labels=list(range(5))),**dict(zip(F1,f))))
    h=pd.DataFrame(rows); grid(h,[*ORDER,'mlp','deep_original'])
    old = read(HOLD/'all_pooled_metrics.csv').rename(columns={'n1_f1':'f1_n1'})
    same(h[h.model.isin(old.model.unique())],old,['model','seed'],['accuracy','macro_f1','weighted_f1','cohen_kappa','f1_n1'])
    historical = read(DG/'pooled_metrics.csv').query("partition=='heldout' and condition=='raw'").replace({'model':{'deep':'deep_original'}})
    same(h[h.model.isin(historical.model.unique())],historical,['model','seed'],METRICS)
    same(h[h.model.isin(d['heldout_per_seed.csv'].model.unique())],d['heldout_per_seed.csv'],['model','seed'],METRICS)
    hs=summary(h,METRICS)
    old_selected=d['heldout_summary.csv']
    same(hs[hs.model.isin(old_selected.model.unique())],old_selected,['model'],[m+'_'+s for m in METRICS for s in ['mean','std']])
    stored=read(DG/'heldout_mean_sd.csv').replace({'model':{'deep':'deep_original'}})
    same(hs[hs.model.isin(stored.model.unique())],stored,['model'],[m+'_'+s for m in METRICS for s in ['mean','std']])
    d['source_heldout_all']=h
    d['source_heldout_summary']=hs

    # Historical validation summaries are pinned and compared with the archived benchmark summary.
    v=read(DG/'validation_individual.csv').replace({'model':{'deep':'deep_original'}})
    grid(v,['cnn','bigru','tiny','deep_original','sleepdg'])
    stored=read(DG/'validation_mean_sd.csv').replace({'model':{'deep':'deep_original'}})
    same(summary(v,['accuracy','macro_f1','weighted_f1','cohen_kappa','f1_n1']),stored,['model'],[m+'_'+s for m in ['accuracy','macro_f1','weighted_f1','cohen_kappa','f1_n1'] for s in ['mean','std']])
    vv=d['validation_per_seed.csv']
    same(v.query("model=='deep_original'"),vv.query("configuration=='original'").assign(model='deep_original'),['model','seed'],['macro_f1'])
    v=pd.concat([v[['model','seed','macro_f1']],vv.query("configuration=='frozen_encoder'")[['seed','macro_f1']].assign(model='deep_frozen')],ignore_index=True)
    grid(v,[*ORDER,'deep_original'])
    d['source_validation_macro_f1']=v

    # Reproduce the original source-only ranking; preserve the actual eligibility rule.
    e=reg['protocols']['source_alignment_selection']; selection=json.loads(record(inside(root,e['path']),e['sha256']).read_text())
    cov=reg['protocols']['source_covariance'];record(inside(root,cov['path']),cov['sha256'])
    need(selection['matrices_sha256']==cov['sha256'] and not selection['external_data_used'] and not selection['boas_test_used'] and selection['reference_covariance_partition']=='train' and set(selection['seeds'])==set(SEEDS),'Source calibration provenance mismatch')
    frames=[]
    for seed in SEEDS:
        folder=CAL/f'seed_{seed}'; meta=manifest(folder/'CALIBRATION_COMPLETED.json'); a=read(folder/'participant_metrics.csv')
        need(meta['seed']==seed and meta['participant_rows']==len(a)==600 and not meta['boas_test_used'] and not meta['external_data_used'] and meta['raw_validation_verified'] and meta['matrices_sha256']==cov['sha256'],'Calibration seed provenance mismatch')
        for model in ['cnn','bigru']:
            need(meta[model+'_sha256']==reg['checkpoints'][model][str(seed)]['sha256'],'Calibration checkpoint mismatch')
        need(set(a.seed)=={seed} and set(a.pid)==set(split[split.split=='validation'].pid),'Calibration participants or seed mismatch')
        frames.append(a)
    a=pd.concat(frames,ignore_index=True); ck=['seed','condition','alpha','model','pid']
    need(len(a)==3000 and not a.duplicated(ck).any() and set(a.model)=={'cnn','bigru'} and set(a.condition)=={'clean','moderate','strong','cross_region'} and set(a.alpha)=={0,.25,.5,.75,1},'Calibration grid incomplete')
    same(a,read(CAL/'all_participant_metrics.csv'),ck,['epochs','macro_f1','accuracy','weighted_f1','cohen_kappa','n1_f1'])
    shifts=['clean','moderate','strong','cross_region']
    q=a.query("model=='bigru'").groupby(['alpha','condition']).macro_f1.mean().unstack().loc[[0,.25,.5,.75,1],shifts]
    q['mean_macro_f1']=q.mean(axis=1);q['gain_over_raw']=q.mean_macro_f1-q.loc[0,'mean_macro_f1'];q['clean_change']=q.clean-q.loc[0,'clean']
    same(q.reset_index(),read(CAL/'alignment_ranking.csv'),['alpha'],list(q.columns))
    q['eligible']=(q.index>0)&(q.gain_over_raw>=.002)&(q.clean_change>=-.005)
    eligible=q[q.eligible]; q['within_tolerance']=q.eligible & (q.mean_macro_f1>=eligible.mean_macro_f1.max()-.002)
    alpha=float(q[q.within_tolerance].index.min()) if len(eligible) else 0.
    need(alpha==selection['alpha'],'Recomputed alpha differs from registered selection')
    q['selected']=q.index==alpha
    d['source_calibration_ranking']=q.reset_index()
    need(used==set(files),'Unused or missing supplemental input pins')
    print('Source publication replay: 25 prediction files, 35 model-seed evaluations, 3000 calibration rows verified',flush=True)


def source_panels(d, save, table, src, panel, supp):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    h=d['source_heldout_all']; hs=d['source_heldout_summary'].set_index('model');v=d['source_validation_macro_f1']
    vs=v.groupby('model').macro_f1.agg(['mean','std'])
    src(h[h.model.isin(ORDER)],'heldout_pooled_per_seed')
    src(hs.loc[ORDER].reset_index(),'heldout_pooled_summary')
    src(h,'heldout_all_configurations_per_seed');src(hs.reset_index(),'heldout_all_configurations_summary');src(v,'source_validation_macro_f1_per_seed')
    def fmt(a,b,scale=100,digits=2): return f'{scale*a:.{digits}f} ({scale*b:.{digits}f})'
    def formatted(order, metrics):
        t=pd.DataFrame({'Model':[LABELS[k] for k in order]})
        for m,label in metrics:
            scale=1 if m=='cohen_kappa' else 100;digits=3 if scale==1 else 2
            t[label]=[fmt(hs.loc[k,m+'_mean'],hs.loc[k,m+'_std'],scale,digits) for k in order]
        return t
    metrics=[('accuracy','Accuracy (%)'),('macro_f1','Macro-F1 (%)'),('cohen_kappa','Kappa'),('f1_n1','N1 F1 (%)')]
    t=formatted(ORDER,metrics); t.insert(1,'Validation macro-F1 (%)',[fmt(vs.loc[k,'mean'],vs.loc[k,'std']) for k in ORDER]);table(t,'boas_heldout_selected_comparison')
    table(formatted([*ORDER,'deep_original'],list(zip(F1,['W (%)','N1 (%)','N2 (%)','N3 (%)','REM (%)']))),'boas_heldout_stage_f1')
    table(formatted(['cnn','mlp','bigru'],metrics),'boas_temporal_control_ablation')
    table(formatted(['deep_original','deep_frozen'],metrics),'boas_deep_training_sensitivity_heldout')
    q=d['source_calibration_ranking'];src(q,'source_calibration_ranking_fractions')
    tab=q[['alpha','clean','mean_macro_f1','gain_over_raw','clean_change','eligible','within_tolerance','selected']].copy()
    tab[['clean','mean_macro_f1','gain_over_raw','clean_change']]*=100
    table(tab.rename(columns={'alpha':'Alpha','clean':'Clean F1 (%)','mean_macro_f1':'Objective (%)','gain_over_raw':'Gain (pp)','clean_change':'Clean change (pp)','eligible':'Eligible','within_tolerance':'Near best','selected':'Selected'}),'source_alignment_calibration')
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.0),layout='constrained')
    colors=['#777777','#0072B2','#E69F00','#009E73','#CC79A7']
    for j,(ax,(m,label)) in enumerate(zip(axs.flat,metrics)):
        scale=1 if m=='cohen_kappa' else 100
        for i,k in enumerate(ORDER):
            ax.errorbar(scale*hs.loc[k,m+'_mean'],i,xerr=scale*hs.loc[k,m+'_std'],fmt='o',color=colors[i],capsize=3,ms=5)
        ax.set_yticks(range(len(ORDER)),[LABELS[k] for k in ORDER] if j%2==0 else ['']*len(ORDER));ax.invert_yaxis();ax.set_xlabel(label);ax.grid(axis='x',alpha=.2);panel(ax,'ABCD'[j],label)
    save(fig,'boas_heldout_performance','Held-out BOAS pooled epoch metrics for five architectures (mean and sample SD across five seeds). Asterisks denote adapted benchmarks. These source metrics are not participant-balanced external metrics.',supp)
