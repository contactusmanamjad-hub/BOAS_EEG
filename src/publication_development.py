"""Replay historical BOAS validation screening; no training or inference."""
import json
from pathlib import Path
from statistics import mean, stdev
import math

BASE = Path('archive/frozen_experiments')
FIVE = (7,42,99,123,2025)
TWO = (7,2025)
GROUPS = {
    'L0': ('boas_cnn_full_data_loss_L0_v1', FIVE),
    'L1': ('boas_cnn_full_data_loss_L1_v1', FIVE),
    'L2': ('boas_cnn_full_data_loss_L2_v1', FIVE),
    'Multiscale CNN': ('boas_cnn_multiscale_L1_v1', FIVE),
    'MLP': ('boas_temporal_controls_L1_v1/mlp', FIVE),
    'Residual BiGRU': ('boas_temporal_controls_L1_v1/bigru', FIVE),
    'Gated BiGRU': ('boas_gated_bigru_L1_v1/gated', TWO),
    'Transition variant': ('boas_gated_bigru_L1_v1/transition', TWO),
}
EXPECTED_SPLIT = '65d78a5ba88161b4ec4073cf03242a38ca0e4fc4f8a5e867b298deb703889a6a'
EARLY = BASE/'boas_heldout/cnn2025_bigru2025_v1/experiment_provenance.json'
TEMPORAL = {'max_epochs':35,'patience':8,'min_delta':0.001,'learning_rate':0.0003,'weight_decay':0.0001,'gradient_clip':5.0,'dropout':0.15,'weight_exponent':0.5,'n1_multiplier':1.0,'sequence_policy':'index_and_onset_contiguous','selection_metric':'macro_f1','cnn_frozen':True}
PARAMS = {'MLP':83085,'Residual BiGRU':83077,'Gated BiGRU':83336,'Transition variant':83336}
PIN_SHA = '6ed0244867a5e1d46b9932d23c2e67cdf20b22b2642c5983a891d41b5e2382a2'

def need(ok, message):
    if not ok: raise RuntimeError(message)

def paths():
    return {str(BASE/folder/f'seed_{seed}/validation_summary.json') for folder,seeds in GROUPS.values() for seed in seeds} | {str(EARLY)}

def replay(root, read):
    import pandas as pd
    rows=[]
    weights={}
    for label,(folder,seeds) in GROUPS.items():
        for seed in seeds:
            rel=str(BASE/folder/f'seed_{seed}/validation_summary.json')
            o=read(rel)
            need(o.get('boas_test_used') is False and o.get('split_sha256')==EXPECTED_SPLIT and o.get('validation_epochs')==17187, f'Invalid screening population or test flag: {rel}')
            if 'seed' in o: need(int(o['seed'])==seed, f'Seed mismatch: {rel}')
            w=tuple(o['class_weights']); need(len(w)==5 and all(math.isfinite(x) and x>0 for x in w), f'Invalid class weights: {rel}')
            need(weights.setdefault(label,w)==w, f'Weights differ within group: {rel}')
            if label not in PARAMS:
                need(o.get('train_epochs')==85527, f'Training count mismatch: {rel}')
                arch='boas_multiscale_dilated_cnn_v1' if label=='Multiscale CNN' else 'second_paper_cnn_3conv_bn_gelu_pool2_dense64_dropout040_v1'
                need(o.get('architecture')==arch, f'Architecture mismatch: {rel}')
                need(o.get('loss_mode')==('L1' if label=='Multiscale CNN' else label), f'Loss mismatch: {rel}')
            else:
                need(all(o['configuration'].get(k)==v for k,v in TEMPORAL.items()), f'Temporal setting mismatch: {rel}')
                need(o.get('trainable_parameters')==PARAMS[label], f'Parameter mismatch: {rel}')
                if label in ('Gated BiGRU','Transition variant'):
                    need(o['configuration'].get('transition_aux_weights')=={'gated':0.0,'transition':0.1}, f'Auxiliary configuration mismatch: {rel}')
            m=o['validation']; a,f,k=(float(m[x]) for x in ('accuracy','macro_f1','cohen_kappa'))
            need(all(math.isfinite(x) for x in (a,f,k)) and 0<=a<=1 and 0<=f<=1 and -1<=k<=1, f'Invalid metrics: {rel}')
            rows.append(dict(configuration=label,seed=seed,accuracy=a,macro_f1=f,kappa=k,trainable_temporal_parameters=PARAMS.get(label),validation_epochs=17187,split_sha256=EXPECTED_SPLIT,boas_test_used=False,source=rel))
    need(weights['L0']==(1,)*5,'L0 weights mismatch')
    need(all(weights[k]==weights['L1'] for k in GROUPS if k not in ('L0','L2')), 'L1 weights mismatch')
    need(all(abs(a*a/b - weights['L1'][0]**2/weights['L2'][0])<1e-8 for a,b in zip(weights['L1'],weights['L2'])), 'L1/L2 exponent relation mismatch')
    early=read(str(EARLY)); need(early.get('finished_utc','').startswith('2026-11-25T02:31:37') and early.get('test_epochs')==17045,'Earlier test access evidence mismatch')
    return pd.DataFrame(rows)

def load_development(root,d,reg,record,inside):
    p=root/'configs/publication_development_inputs.json'
    pins=json.loads(record(p,PIN_SHA).read_text())
    need(pins['schema']==1 and set(pins['files'])==paths(),'Unexpected development input inventory')
    need(reg['protocols']['source_split']['sha256']==EXPECTED_SPLIT,'Registry split mismatch')
    def read(rel): return json.loads(record(inside(root,rel),pins['files'][rel]).read_text())
    d['publication_development_seed_metrics']=replay(root,read)

def development_tables(d,table,src):
    import pandas as pd
    a=d['publication_development_seed_metrics']; src(a,'architecture_development_seed_metrics')
    def select(label,seeds):
        q=a[(a.configuration==label)&a.seed.isin(seeds)].set_index('seed').sort_index()
        need(list(q.index)==sorted(seeds),f'Incomplete seeds: {label}')
        return q
    spec=[('A. Class weighting','Unweighted (L0)','L0',FIVE),('A. Class weighting','Sqrt. inverse freq. (L1)','L1',FIVE),('A. Class weighting','Inverse freq. (L2)','L2',FIVE),('B. CNN architecture','Standard CNN (L1)','L1',FIVE),('B. CNN architecture','Multiscale CNN (L1)','Multiscale CNN',FIVE),('C. Temporal screening','Residual BiGRU','Residual BiGRU',TWO),('C. Temporal screening','Gated BiGRU','Gated BiGRU',TWO),('C. Temporal screening','Transition-aware variant','Transition variant',TWO)]
    rows=[]
    for group,label,key,seeds in spec:
        q=select(key,seeds); r=dict(group=group,configuration=label,seeds=len(seeds))
        for metric,scale in [('accuracy',100),('macro_f1',100),('kappa',1)]:
            v=q[metric]*scale; r[metric+'_mean']=v.mean(); r[metric+'_sd']=v.std(ddof=1)
        rows.append(r)
    table(pd.DataFrame(rows),'architecture_development')
    effects=[]
    for x,y,seeds in [('L1','L0',FIVE),('L1','L2',FIVE),('L1','Multiscale CNN',FIVE),('Residual BiGRU','MLP',FIVE),('Gated BiGRU','Residual BiGRU',TWO),('Transition variant','Residual BiGRU',TWO)]:
        diff=100*(select(x,seeds).macro_f1-select(y,seeds).macro_f1)
        effects.append(dict(contrast=x+' minus '+y,seeds=len(seeds),mean_gain_pp=diff.mean(),sample_sd_pp=diff.std(ddof=1),improved=int((diff>0).sum())))
    src(pd.DataFrame(effects),'architecture_development_paired_effects')

def compact_development(df):
    import pandas as pd
    t=pd.DataFrame({'Group':df.group,'Configuration':df.configuration,'Seeds':df.seeds})
    t['Group']=t.Group.where(~t.Group.duplicated(),'')
    for metric,label,digits in [('accuracy','Accuracy (%)',2),('macro_f1','Macro-F1 (%)',2),('kappa','Kappa',4)]:
        t[label]=[f'{m:.{digits}f} ({s:.{digits}f})' for m,s in zip(df[metric+'_mean'],df[metric+'_sd'])]
    return t
