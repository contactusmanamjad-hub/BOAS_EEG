"""Replay publication training metadata and architecture parameter accounting (CPU only)."""
import ast
import json
from pathlib import Path

SEEDS = (7,42,99,123,2025)
BASE = Path('archive/frozen_experiments')
CODE = Path('archive/frozen_code/scripts')
REPORT = Path('archive/publication_evidence/revision_03/checkpoint_verification.json')
FOLDERS = {
    'cnn': BASE/'boas_cnn_full_data_loss_L1_v1',
    'bigru': BASE/'boas_temporal_controls_L1_v1/bigru',
    'mlp': BASE/'boas_temporal_controls_L1_v1/mlp',
    'tiny': BASE/'published_benchmarks/full_data_L1_v1/tiny',
    'deep_original': BASE/'published_benchmarks/full_data_L1_v1/deep',
    'deep_frozen': BASE/'published_benchmarks/E14_5_deep_validation_sensitivity_v1/frozen_encoder',
    'sleepdg': BASE/'published_benchmarks/sleepdg_backbone_v1/training',
}
NAMES = {'cnn':'CNN','bigru':'CNN--BiGRU','mlp':'CNN--MLP','tiny':'TinySleepNet','deep_original':'DeepSleepNet (fine-tuned)','deep_frozen':'DeepSleepNet (frozen)','sleepdg':'SleepDG backbone','deep_pretrain':'DeepSleepNet (pretraining)'}


def architecture_scope(pinned):
    """Load only checked architecture definitions for counting or explicit inference."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    from types import SimpleNamespace
    from .visualization import need
    def tree(name): return ast.parse(pinned(CODE/name).read_text())
    def defs(t, names, scope):
        nodes=[n for n in t.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
        need(set(n.name for n in nodes)==set(names),'Missing architecture definitions')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'<verified architecture>','exec'),scope)
    def constant(t,name):
        hits=[n.value for n in t.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id==name for x in n.targets)]
        need(len(hits)==1,f'Constant identity: {name}')
        return ast.literal_eval(hits[0])
    cnn=tree('04c_cnn_loss_ablation.py'); temporal=tree('05c_train_temporal_controls.py'); pilot=tree('14a_published_benchmark_pilot.py'); dg=tree('16_sleepdg_backbone_benchmark.py')
    scope=dict(torch=torch,nn=nn,F=F,POOL_KERNEL=constant(cnn,'POOL_KERNEL'),**{k:constant(pilot,k) for k in ('FS','CHANNELS','SAMPLES')})
    defs(cnn,['SupervisedEEGCNN'],scope); defs(temporal,['ResidualMLP','ResidualBiGRU'],scope)
    defs(pilot,['same_pad','SameConv','SamePool','CNNBranch','PeepholeLSTM','TinySleepNetAdapted','DeepSleepNetAdapted'],scope)
    # Execute only the checksum-verified upstream transformer definitions/imports.
    upstream={}
    p=pinned(Path('external_models/SleepDG/models/transformer.py'))
    exec(compile(p.read_text(),str(p),'exec'),upstream)
    enc_scope=dict(torch=torch,nn=nn,TransformerEncoder=upstream['TransformerEncoder'])
    p=pinned(Path('external_models/SleepDG/models/encoder.py'))
    defs(ast.parse(p.read_text()),['Encoder','EpochEncoder'],enc_scope)
    build=next(n for n in dg.body if isinstance(n,ast.FunctionDef) and n.name=='build_model')
    cls=next(n for n in build.body if isinstance(n,ast.ClassDef) and n.name=='SleepDGBackbone')
    scope.update(upstream=SimpleNamespace(Encoder=enc_scope['Encoder']),SimpleNamespace=SimpleNamespace)
    exec(compile(ast.Module(body=[cls],type_ignores=[]),'<verified SleepDG adaptation>','exec'),scope)
    return scope


def parameter_counts(pinned):
    import ast
    import torch
    from torch import nn
    from .visualization import need
    scope=architecture_scope(pinned)
    def tree(name): return ast.parse(pinned(CODE/name).read_text())
    def constant(t,name):
        hits=[n.value for n in t.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id==name for x in n.targets)]
        need(len(hits)==1,f"Constant identity: {name}"); return ast.literal_eval(hits[0])
    cnn=tree("04c_cnn_loss_ablation.py"); temporal=tree("05c_train_temporal_controls.py")
    def count(m): return sum(p.numel() for p in m.parameters())
    def drops(m): return sorted(set(float(x.p) for x in m.modules() if isinstance(x,nn.Dropout)))
    threads=torch.get_num_threads(); torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(0)
            c=scope['SupervisedEEGCNN'](); b=scope['ResidualBiGRU'](); mlp=scope['ResidualMLP'](); tiny=scope['TinySleepNetAdapted'](); deep=scope['DeepSleepNetAdapted'](); dg=scope['SleepDGBackbone']()
            cn=count(c); enc=count(deep.small)+count(deep.large); aux=count(deep.pretrain_head); full=count(deep); inference=full-aux
            rows=[]
            def add(k,phase,total,inf,opt,frozen,unused,drop):
                need(total==opt+frozen+unused,'Parameter accounting mismatch')
                rows.append(dict(model=k,phase=phase,instantiated_parameters=total,inference_parameters=inf,optimized_parameters=opt,frozen_parameters=frozen,inactive_parameters=unused,dropout_rates=','.join(str(x) for x in drop)))
            add('cnn','epoch',cn,cn,cn,0,0,drops(c))
            for k,m in [('bigru',b),('mlp',mlp)]: add(k,'temporal',cn+count(m),cn+count(m),count(m),cn,0,drops(m))
            add('tiny','joint',count(tiny),count(tiny),count(tiny),0,0,drops(tiny))
            add('deep_pretrain','pretrain',full,enc+aux,enc+aux,0,full-enc-aux,sorted(set(drops(deep.small)+[deep.feature_dropout.p])))
            add('deep_original','joint',full,inference,inference,0,aux,drops(deep))
            add('deep_frozen','joint',full,inference,inference-enc,enc,aux,drops(deep))
            add('sleepdg','joint',count(dg),count(dg),count(dg),0,0,drops(dg))
    finally: torch.set_num_threads(threads)
    # CNN settings are fixed in the archived L1 entry point, not stored in its summary.
    def node(t,name): return next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name)
    def assigned(func,key):
        found=[n.value for n in ast.walk(func) if isinstance(n,ast.Assign) and any(ast.unparse(x)==key for x in n.targets)]
        need(len(found)==1,f'Nonunique setting: {key}'); return ast.literal_eval(found[0])
    def kwargs(func,name):
        hits=[n for n in ast.walk(func) if isinstance(n,ast.Call) and ast.unparse(n.func)==name]
        need(len(hits)==1,f'Nonunique call: {name}')
        return {k.arg:ast.literal_eval(k.value) for k in hits[0].keywords if k.arg in ('lr','weight_decay','factor','patience','min_lr') and isinstance(k.value,ast.Constant)}
    cf=node(cnn,'train_seed'); tf=node(temporal,'train')
    ck=kwargs(cf,'torch.optim.AdamW'); cs=kwargs(cf,'torch.optim.lr_scheduler.ReduceLROnPlateau'); ts=kwargs(tf,'torch.optim.lr_scheduler.ReduceLROnPlateau')
    cnn_settings=dict(max_epochs=constant(cnn,'MAX_EPOCHS'),patience=constant(cnn,'PATIENCE'),min_delta=constant(cnn,'MIN_DELTA'),batch_size=assigned(node(cnn,'main'),'args.batch_size'),learning_rate=ck['lr'],weight_decay=ck['weight_decay'],scheduler_patience=cs['patience'],scheduler_factor=cs['factor'],minimum_lr=cs['min_lr'])
    temporal_settings=dict(scheduler_patience=ts['patience'],scheduler_factor=ts['factor'],minimum_lr=ts['min_lr'])
    return rows,cnn_settings,temporal_settings,constant(temporal,'CONFIG')


def load_training(root,d,reg,record,inside):
    import pandas as pd
    import numpy as np
    from .visualization import need,sha
    pins=json.loads(record(root/'configs/publication_training_inputs.json','b352684112750d515e3ed56eb2af3aeccbd55ee2fcfb4b372dbd8778adc39106').read_text())
    need(pins['schema']==1,'Training input schema mismatch')
    def pinned(rel): return record(root/rel,pins['files'][str(rel)])
    def read(rel): return json.loads(pinned(rel).read_text())
    for rel in pins['files']: pinned(Path(rel))
    config=json.loads(record(root/'configs/experiment.json',pins['files']['configs/experiment.json']).read_text())
    params,cnn_cfg,temporal_extra,temporal_cfg=parameter_counts(pinned)
    pars=pd.DataFrame(params).set_index('model')
    for k,c in config['models'].items(): need(int(pars.loc[k,'inference_parameters'])==c['parameters'],f'Architecture count mismatch: {k}')
    report=pd.DataFrame(read(REPORT)); report['seed']=report.seed.astype(int)
    need(len(report)==25 and not report.duplicated(['model','seed']).any() and set(report.model)==set(config['models']),'Checkpoint report coverage mismatch')
    audit=[]
    for k,entries in reg['checkpoints'].items():
        for seed,entry in entries.items():
            row=report[(report.model==k)&(report.seed==int(seed))]; need(len(row)==1,'Checkpoint report key mismatch'); r=row.iloc[0]
            path=inside(root,entry['path']); digest=entry['sha256']
            need(r.expected_sha256==r.actual_sha256==digest and r.status=='PASS','Historical binary verification mismatch')
            status='Historical local checksum report; binary absent in replay'
            if path.is_file():
                need(path.stat().st_size==entry['bytes'],'Checkpoint size mismatch'); record(path,digest); status='Binary checksum verified in this replay'
            audit.append(dict(model=k,seed=int(seed),sha256=digest,verification=status))
    cdf=pd.DataFrame(audit)
    rows=[]
    split=reg['protocols']['source_split']['sha256']; geom=reg['protocols']['temporal_geometry']['sha256']; cal=reg['protocols']['source_covariance']['sha256']
    def history(rel,best,n,score,col,lr,delta=0.0):
        h=pd.read_csv(pinned(rel)); need(h.epoch.tolist()==list(range(1,n+1)) and 1<=best<=n,'History epoch mismatch')
        selected=-1.; chosen=0
        for epoch,value in zip(h.epoch,h[col]):
            if value>selected+delta: selected=value; chosen=epoch
        need(chosen==best and abs(selected-score)<1e-9,f'Checkpoint selection mismatch: {rel}')
        rates=json.loads(h.learning_rates.iloc[0]) if 'learning_rates' in h else [float(h.learning_rate.iloc[0])]
        need(np.allclose(rates,lr,atol=1e-12,rtol=0),'Initial learning rate differs from history')
        return float(h[col].max())
    def add(k,seed,s,phase,settings,source,lr,epochs,best,score,history_max):
        a=pars.loc[k]; rows.append(dict(model=k,seed=seed,phase=phase,**settings,learning_rate=lr,epochs_run=epochs,best_epoch=best,validation_macro_f1=score,history_max_macro_f1=history_max,inference_parameters=int(a.inference_parameters),optimized_parameters=int(a.optimized_parameters),loss="class-weighted cross-entropy",configuration_evidence=source))
    for seed in SEEDS:
        for k,folder in FOLDERS.items():
            loc=folder/f'seed_{seed}'
            if k in ('cnn','bigru','mlp'):
                s=read(loc/'validation_summary.json'); need(s['seed']==seed and s['boas_test_used'] is False and s['split_sha256']==split,'Source training identity mismatch')
                need(s.get('train_epochs',s.get('training_epochs'))==85527 and s['validation_epochs']==17187,'Source training population mismatch')
                if k=='cnn':
                    need(s['loss_mode']=='L1' and s['weight_exponent']==.5 and s['n1_multiplier']==1 and s['train_scope']=='full-data','CNN training settings mismatch')
                    cfg={**cnn_cfg,'batch_unit':'epochs','sequence_length':'1','optimizer':'AdamW','class_weight_exponent':s['weight_exponent'],'gradient_clip':5.0,'encoder_lr':None,'checkpoint_metric':'macro_f1','checkpoint_rule':'gain > min_delta'}; source='Frozen L1 code + validation summary + training history (CNN summary has no script hash)'
                else:
                    need(s['model']==k and s['configuration']==temporal_cfg and s['script_sha256']==pins['files'][str(CODE/'05c_train_temporal_controls.py')],'Temporal training configuration mismatch')
                    need(s['cnn_sha256']==reg['checkpoints']['cnn'][str(seed)]['sha256'] and s['trainable_parameters']==pars.loc[k,'optimized_parameters'],'Temporal encoder or parameter identity mismatch')
                    cfg={**{x:temporal_cfg[x] for x in ('max_epochs','patience','min_delta','weight_decay','gradient_clip')},**temporal_extra,'batch_size':1,'batch_unit':'contiguous segments','sequence_length':'variable','optimizer':'AdamW','class_weight_exponent':temporal_cfg['weight_exponent'],'encoder_lr':0.,'checkpoint_metric':temporal_cfg['selection_metric'],'checkpoint_rule':'gain > min_delta'}; source='Script-hash-linked validation summary + frozen code + history'
                lr=cnn_cfg['learning_rate'] if k=='cnn' else temporal_cfg['learning_rate']; score=s['validation']['macro_f1']; n=s['epochs_run']; best=s['best_epoch']
                maximum=history(loc/'training_history.csv',best,n,score,'validation_macro_f1' if k=='cnn' else 'macro_f1',[lr],cfg['min_delta'])
                settings={x:y for x,y in cfg.items() if x!='learning_rate'}
                add(k,seed,s,pars.loc[k,'phase'],settings,source,lr,n,best,score,maximum)
            else:
                s=read(loc/'TRAINING_COMPLETED.json'); f=s['fingerprint']; phase=read(loc/'joint/PHASE_COMPLETED.json'); cf=f['configuration']; need(s['seed']==f['seed']==seed and s['boas_test_used'] is False and s['external_data_used'] is False and f==phase['fingerprint'],'Benchmark phase identity mismatch')
                need(f['geometry_sha256']==geom and f['calibration_sha256']==cal and s['training_epochs_per_pass']==85527 and s['validation_epochs']==17187,'Benchmark population mismatch')
                need(f['pilot_script_sha256']==pins['files'][str(CODE/'14a_published_benchmark_pilot.py')],'Pilot hash mismatch')
                engine=pins['files'][str(CODE/'14b_train_published_benchmarks.py')]
                if k=='sleepdg':
                    need(f['script_sha256']==pins['files'][str(CODE/'16_sleepdg_backbone_benchmark.py')] and f['training_engine_sha256']==engine,'SleepDG code mismatch')
                    for name,digest in f['upstream_files'].items(): need(pins['files']['external_models/SleepDG/'+name]==digest,'Upstream SleepDG source mismatch')
                else: need(f['script_sha256']==engine,'Benchmark training code mismatch')
                need(s['inference_parameters']==pars.loc[k,'inference_parameters'] and s['total_parameters']==pars.loc[k,'instantiated_parameters'],'Benchmark count mismatch')
                need(phase['files']['best_validation_model.pt']==s['checkpoint_sha256'] and sha(pinned(loc/'joint/training_history.csv'))==phase['files']['training_history.csv'],'Benchmark phase file mismatch')
                need(phase['best_epoch']==s['best_epoch'] and phase['epochs_run']==s['joint_epochs'] and phase['validation']==s['validation'],'Benchmark phase summary mismatch')
                lr=cf['learning_rate']; encoder_lr=cf['deep_finetune_cnn_lr'] if k.startswith('deep') else lr
                if k=='deep_frozen':
                    need(f['sensitivity_script_sha256']==pins['files'][str(CODE/'25_deep_validation_sensitivity.py')] and f['encoder_frozen'] and f['encoder_batchnorm_frozen'] and f['feature_dropout_training'] and s['frozen_encoder_verified'] and f['effective_encoder_lr']==encoder_lr==0,'Frozen encoder evidence mismatch')
                    pre=read(FOLDERS['deep_original']/f'seed_{seed}/pretrain/PHASE_COMPLETED.json');need(pre['files']['best_validation_model.pt']==f['pretrained_checkpoint_sha256'] and pre['epochs_run']==s['pretraining_epochs'],'Pretraining reuse mismatch')
                score=s['validation']['macro_f1']; n=s['joint_epochs']; best=s['best_epoch']; maximum=history(loc/'joint/training_history.csv',best,n,score,'validation_macro_f1',[encoder_lr,lr] if k=='deep_original' else [lr])
                def bench_cfg(cf,pre=False): return dict(max_epochs=cf['pretraining_max_epochs' if pre else 'joint_max_epochs'],patience=cf['pretraining_patience' if pre else 'joint_patience'],min_delta=cf['minimum_progress'],batch_size=cf['pretraining_batch_size' if pre else 'joint_batch_sequences'],batch_unit='epochs' if pre else 'sequences',sequence_length='1' if pre else str(cf['tiny_sequence_length' if k=='tiny' else 'deep_sequence_length']),optimizer=cf['optimizer'],weight_decay=cf['weight_decay'],gradient_clip=cf['gradient_clip'],scheduler_patience=cf['scheduler_patience'],scheduler_factor=cf['scheduler_factor'],minimum_lr=cf['minimum_lr'],class_weight_exponent=cf['class_weight_exponent'],encoder_lr=lr if pre else encoder_lr,checkpoint_metric=cf['checkpoint_metric'],checkpoint_rule='strict maximum; min_delta used for patience')
                source='Checkpoint-linked training/phase manifests + script hashes + history'
                add(k,seed,s,'joint',bench_cfg(cf),source,lr,n,best,score,maximum)
                if k=='deep_original':
                    pre=read(loc/'pretrain/PHASE_COMPLETED.json');pc=pre['fingerprint']['configuration']; need(pre['fingerprint']==f and pre['phase']=='pretrain' and pre['epochs_run']==s['pretraining_epochs'] and sha(pinned(loc/'pretrain/training_history.csv'))==pre['files']['training_history.csv'],'DeepSleepNet pretraining phase mismatch')
                    maximum=history(loc/'pretrain/training_history.csv',pre['best_epoch'],pre['epochs_run'],pre['validation']['macro_f1'],'validation_macro_f1',[pc['learning_rate']]); add('deep_pretrain',seed,pre,'pretrain',bench_cfg(pc,True),source,pc['learning_rate'],pre['epochs_run'],pre['best_epoch'],pre['validation']['macro_f1'],maximum)
            if k in reg['checkpoints']: need(s['checkpoint_sha256']==reg['checkpoints'][k][str(seed)]['sha256'],'Training manifest checkpoint differs from registry')
    per=pd.DataFrame(rows); need(len(per)==40 and not per.duplicated(['model','seed']).any(),'Training seed grid mismatch')
    fields=[c for c in per if c not in ('seed','epochs_run','best_epoch','validation_macro_f1','history_max_macro_f1')]
    need(per.groupby('model')[fields[1:]].nunique(dropna=False).eq(1).all().all(),'Training configuration varies across seeds')
    v=d['source_validation_macro_f1']; a=per[per.model.isin(v.model.unique())].merge(v,on=['model','seed'],suffixes=('','_source'),validate='one_to_one')
    need(len(a)==len(v) and np.allclose(a.validation_macro_f1,a.macro_f1,atol=1e-10,rtol=0),'Training validation differs from source replay')
    d['publication_training_parameters']=pars.reset_index(); d['publication_training_per_seed']=per; d['publication_checkpoint_audit']=cdf
    print(f'Training replay: {len(per)} model-phase-seed records, {len(pars)} architecture/phase counts, {sum(cdf.verification.str.startswith("Binary"))}/25 checkpoint binaries rehashed',flush=True)


def training_tables(d,table,src):
    import pandas as pd
    p=d['publication_training_parameters']; s=d['publication_training_per_seed']; c=d['publication_checkpoint_audit']
    src(p,'model_parameter_audit'); src(s,'training_configuration_per_seed'); src(c,'checkpoint_integrity_audit')
    order=['cnn','bigru','tiny','deep_pretrain','deep_frozen','sleepdg']
    a=s.drop_duplicates('model').set_index('model').loc[order].reset_index().merge(p[['model','dropout_rates']],on='model',validate='one_to_one')
    t=pd.DataFrame({'Model':a.model.map(NAMES),'Phase':a.phase,'Active parameters':a.inference_parameters,'Optimized parameters':a.optimized_parameters,'LR':[f'{x:.0e}' for x in a.learning_rate],'Batch':[f'{n} '+('ep.' if u=='epochs' else 'seg.' if u=='contiguous segments' else 'seq.') for n,u in zip(a.batch_size,a.batch_unit)],'Max epochs / patience':[f'{m} / {p}' for m,p in zip(a.max_epochs,a.patience)]})
    table(t,'model_training_configuration')
    src(a.drop(columns=['seed','epochs_run','best_epoch','validation_macro_f1','history_max_macro_f1']),'principal_training_configuration_detailed')
