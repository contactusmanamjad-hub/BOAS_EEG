#!/usr/bin/env python3
"""E14.6: evaluate validation-selected DeepSleepNet; never change E13."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, concurrent.futures as cf, importlib.util, os, queue, subprocess, sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def imp(path,name):
    sp=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
V=imp(ROOT/'scripts/21_combined_external_evaluation.py','selected_e13')
E,R=V.E,V.R
BASE=V.CLOCK/'E13_combined_external_evaluation/20261130T070118207768Z'
TRAIN=V.BASE/'published_benchmarks/E14_5_deep_validation_sensitivity_v1'
SELECTION=TRAIN/'VALIDATION_SENSITIVITY_COMPLETED.json'
SEEDS=V.SEEDS; CONDS=V.CONDS; META=V.META
METRICS=V.METRICS

def selected(seed):
    folder=TRAIN/'frozen_encoder'/f'seed_{seed}'
    s=R.read(folder/'TRAINING_COMPLETED.json'); fp=s['fingerprint']
    phase=R.read(folder/'joint/PHASE_COMPLETED.json')
    R.verify_files(folder/'joint',phase['files'])
    ck=folder/'joint/best_validation_model.pt'
    assert s['status']=='FULL_TRAINING_COMPLETED' and s['seed']==fp['seed']==seed
    assert s['model']==fp['model']=='deep' and s['sensitivity_mode']=='frozen_encoder'
    assert s['frozen_encoder_verified'] and fp['encoder_frozen'] and fp['encoder_batchnorm_frozen']
    assert not s['boas_test_used'] and not s['external_data_used']
    assert s['training_epochs_per_pass']==85527 and s['validation_epochs']==17187
    assert fp['script_sha256']==R.sha(R.TRAIN) and fp['pilot_script_sha256']==R.sha(R.PILOT)
    assert fp['geometry_sha256']==R.sha(V.BASE/'boas_temporal_features_L1_v1/temporal_geometry.json')
    assert fp['calibration_sha256']==R.sha(V.BASE/'boas_source_coral_calibration_v1/calibration_matrices.json')
    assert fp['sensitivity_script_sha256']==R.sha(ROOT/'scripts/25_deep_validation_sensitivity.py')
    assert phase['phase']=='joint' and phase['fingerprint']==fp and phase['validation']==s['validation']
    assert phase['best_epoch']==s['best_epoch'] and R.sha(ck)==s['checkpoint_sha256']==phase['files']['best_validation_model.pt']
    original=V.BASE/'published_benchmarks/full_data_L1_v1/deep'/f'seed_{seed}/pretrain/best_validation_model.pt'
    assert R.sha(original)==fp['pretrained_checkpoint_sha256']
    return s,ck

def verify():
    m=R.read(BASE/'PIPELINE_COMPLETED.json'); assert m['status']=='EXPLORATORY_COMBINED_EXTERNAL_EVALUATION_COMPLETE'
    assert m['populations']==V.POPS and m['runner_sha256']==R.sha(V.__file__)
    assert m['qc_sha256']==R.sha(V.QC)==V.QC_HASH and m['protocol_sha256']==R.sha(R.PROTOCOL)
    R.verify_files(BASE,m['files'])
    for path,digest in R.read(BASE/'RUN_IDENTITY.json')['inference_code_sha256'].items(): assert R.sha(path)==digest,path
    s=R.read(SELECTION); assert s['status']=='VALIDATION_SENSITIVITY_COMPLETE' and s['selected_configuration']=='frozen_encoder'
    assert not s['external_data_used'] and not s['boas_test_used'] and s['seed_count']==5 and s['additional_training_runs']==10
    assert s['script_sha256']==R.sha(ROOT/'scripts/25_deep_validation_sensitivity.py')
    R.verify_files(TRAIN,s['files'])
    table=pd.read_csv(TRAIN/'validation_per_seed.csv'); assert len(table)==15 and not table.duplicated(['configuration','seed']).any()
    assert table.groupby('configuration').macro_f1.mean().idxmax()=='frozen_encoder'
    for seed in SEEDS:
        a,ck=selected(seed)
        assert abs(a['validation']['macro_f1']-table[(table.configuration=='frozen_encoder')&(table.seed==seed)].macro_f1.iloc[0])<1e-10
    q=R.read(V.QC); assert len(q['records'])==108 and q['strict_qc_epochs']==110060
    for i,r in enumerate(q['records'],1):
        V.check_identity(r['selected_identity'],True)
        if i%20==0 or i==108: print(f'Selected input hashes: {i}/108',flush=True)
    return m

def held_pair(a,b):
    keys=['recording','pid','original_index']; cols=keys+['true_stage']
    a=a.sort_values(keys).reset_index(drop=True); b=b.sort_values(keys).reset_index(drop=True)
    assert not a.duplicated(keys).any() and not b.duplicated(keys).any()
    assert a[cols].astype(str).equals(b[cols].astype(str))
    assert np.allclose(a.onset_seconds,b.onset_seconds,rtol=0,atol=1e-8)

def worker(seed,out):
    import torch
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    device=torch.device('cuda:0')
    s,ck=selected(seed)
    p=R.read(R.PROTOCOL); q=R.read(V.QC)
    pilot=E.imp(R.PILOT,'selected_pilot'); old=E.imp(R.OLD,'selected_old'); cal=E.imp(R.CAL,'selected_cal')
    pilot.verify_repositories(); pilot.set_seed(seed)
    model=pilot.DeepSleepNetAdapted().to(device)
    state=torch.load(ck,map_location='cpu',weights_only=True)
    assert state['fingerprint']==s['fingerprint'] and state['phase']=='joint' and state['epoch']==s['best_epoch']
    model.load_state_dict(state['model_state_dict'],strict=True);del state
    model.eval().requires_grad_(False)
    assert sum(v.numel() for n,v in model.named_parameters() if not n.startswith('pretrain_head.'))==22182661
    @torch.inference_mode()
    def infer(x,ix,t,mat=None):
        assert x.shape==(len(ix),6,3840) and len(ix)==len(t)>0 and x.dtype==np.float32
        assert np.isfinite(x).all() and np.isfinite(t).all() and np.all(np.diff(ix)>0)
        edges=np.r_[0,np.flatnonzero((np.diff(ix)!=1)|(np.abs(np.diff(t)-30)>.25))+1,len(ix)]
        xx=torch.from_numpy(np.ascontiguousarray(x)).to(device)
        if mat is not None: xx=cal.transform(xx,mat)
        f=torch.cat([model.encode(xx[a:a+32]) for a in range(0,len(xx),32)])
        pred=np.full(len(ix),-1,dtype=np.int64)
        for a,b in zip(edges[:-1],edges[1:]):
            z=model.classify(f[a:b].unsqueeze(0)); assert z.shape==(1,b-a,5) and torch.isfinite(z).all()
            pred[a:b]=z.argmax(-1).squeeze(0).cpu().numpy()
        assert np.isin(pred,range(5)).all()
        return pred
    vy=[]; vp=[]
    for r in R.read(pilot.GEOMETRY)['records']:
        if r['partition']!='validation':continue
        path=ROOT/'data/processed/boas_epochs'/f"{r['recording']}.npz"
        assert path.stat().st_size==r['source_bytes'] and path.stat().st_mtime_ns==r['source_mtime_ns']
        assert R.sha(ROOT/r['events_path'])==r['events_sha256']
        with np.load(path,allow_pickle=False) as z: x,y,ix=z['X'],z['y'],z['original_indices']
        assert np.array_equal(y,r['labels']) and np.array_equal(ix,r['original_indices'])
        vy.append(y);vp.append(infer(x,ix,np.asarray(r['onsets'])))
    y,z=np.concatenate(vy),np.concatenate(vp); assert len(y)==17187
    vm=old.measure(y,z)
    for k in ('accuracy','macro_f1','weighted_f1','cohen_kappa'): assert abs(vm[k]-s['validation'][k])<=1e-4,(seed,k,vm[k],s['validation'][k])
    assert abs(vm['f1_n1']-s['validation']['stage_f1']['N1'])<=1e-4
    print(f'Seed {seed}: validation reproduced',flush=True)
    held=[]
    for r in R.read(R.GEOMETRY)['records']:
        path=ROOT/r['file']; assert path.stat().st_size==r['source_bytes'] and path.stat().st_mtime_ns==r['source_mtime_ns']
        assert R.sha(ROOT/r['event_file'])==r['event_sha256']
        with np.load(path,allow_pickle=False) as z: x,y,ix=z['X'],z['y'],z['original_indices']
        assert np.array_equal(y,r['labels']) and np.array_equal(ix,r['indices'])
        t=np.asarray(r['onsets']);held.append(pd.DataFrame(dict(recording=r['recording'],pid=str(r['pid']),original_index=ix,onset_seconds=t,true_stage=y,raw=infer(x,ix,t))))
    h=pd.concat(held,ignore_index=True);assert len(h)==17045 and h.pid.nunique()==15
    refdir=R.HELD/f'seed_{seed}'; hd=R.read(refdir/'EVALUATION_COMPLETED.json'); R.verify_files(refdir,hd['files']);assert hd['fingerprint']['geometry_sha256']==R.sha(R.GEOMETRY)
    held_pair(h,pd.read_csv(refdir/'paired_epoch_predictions.csv',dtype={'pid':str}))
    print(f'Seed {seed}: held-out complete',flush=True)
    frozen={str(Path(r['file']).resolve()):r for r in p['records']}
    folder=BASE/f'seed_{seed}'; done=R.read(folder/'EVALUATION_COMPLETED.json'); R.verify_files(folder,done['files'])
    assert done['seed']==seed and done['strict_exclusions_before_inference']
    refs={pop:E.ordered(pd.read_csv(folder/f'{pop}_paired_epoch_predictions.csv',dtype={'subject':str})) for pop in V.POPS}
    outputs={pop:[] for pop in V.POPS}
    for i,r0 in enumerate(q['records'],1):
        r=dict(r0); fr=frozen[str(Path(r['original_file']).resolve())]
        assert fr['dataset']==r['dataset'] and fr['name']==Path(r['selected_file']).name
        assert fr['subject']==r['subject'] or (r['dataset']=='ISRUC_III' and r['subject'].lower()==fr['subject'])
        r['subject']=fr['subject'];ds=r['dataset'];pid=r['subject']
        path=V.check_identity(r['selected_identity']);x,y,ix,t=old.read_scored(path)
        d=pd.DataFrame(dict(dataset=ds,subject=pid,recording=fr['name'],original_index=ix,onset_seconds=t,true_stage=y))
        keep=V.exclusions(r,d); assert len(d)==r['clock_only_epochs']
        mats=p['matrices'][ds][pid];assert pid not in mats['donor_participants']
        A=np.asarray(mats['full_transform'],dtype=np.float64);Ap=np.asarray(mats['partial_transform'],dtype=np.float64);assert np.allclose(Ap,.5*np.eye(6)+.5*A,rtol=0,atol=1e-12)
        b=d.loc[keep].copy().reset_index(drop=True)
        for cond,mat in [('raw',None),('partial',Ap),('full',A)]:
            d[cond]=infer(x,ix,t,mat)
            b[cond]=d[cond].to_numpy() if keep.all() else infer(x[keep],ix[keep],t[keep],mat)
        outputs['clock_only'].append(d);outputs['strict_qc'].append(b)
        if i%5==0 or i==108:print(f'Seed {seed}: external {i}/108',flush=True)
    dest=out/f'seed_{seed}';dest.mkdir(exist_ok=False)
    E.csv(dest/'heldout_predictions.csv',h)
    for pop,n in V.POPS.items():
        d=E.ordered(pd.concat(outputs[pop],ignore_index=True));assert len(d)==n;E.paired(d,refs[pop]);E.csv(dest/f'{pop}_predictions.csv',d)
    R.save(dest/'COMPLETED.json',dict(seed=seed,checkpoint_sha256=R.sha(ck),validation_reproduced=True,files={f.name:R.sha(f) for f in dest.glob('*.csv')}))

def summarize(out):
    from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score
    def measure(y,z):
        f=f1_score(y,z,labels=range(5),average=None,zero_division=0)
        return dict(accuracy=accuracy_score(y,z),macro_f1=f.mean(),weighted_f1=f1_score(y,z,labels=range(5),average='weighted',zero_division=0),cohen_kappa=cohen_kappa_score(y,z,labels=range(5)),**dict(zip(METRICS[4:],f)))
    people=[];pooled=[];held=[]
    for seed in SEEDS:
        f=out/f'seed_{seed}';done=R.read(f/'COMPLETED.json');R.verify_files(f,done['files']);assert done['seed']==seed and done['checkpoint_sha256']==R.sha(selected(seed)[1])
        h=pd.read_csv(f/'heldout_predictions.csv',dtype={'pid':str})
        held.append(dict(seed=seed,model='deep_frozen',**measure(h.true_stage,h.raw)))
        original=R.PRIOR_OUT/'deep'/f'seed_{seed}'
        R.verify_files(original,R.read(original/'EVALUATION_COMPLETED.json')['files'])
        o=pd.read_csv(original/'heldout_predictions.csv',dtype={'pid':str});held_pair(h,o)
        held.append(dict(seed=seed,model='deep_original',**measure(o.true_stage,o.raw)))
        core=R.HELD/f'seed_{seed}';o=pd.read_csv(core/'paired_epoch_predictions.csv',dtype={'pid':str});held_pair(h,o)
        held.append(dict(seed=seed,model='bigru',**measure(o.true_stage,o.bigru)))
        for pop,n in V.POPS.items():
            d=pd.read_csv(f/f'{pop}_predictions.csv',dtype={'subject':str});assert len(d)==n
            for cond in CONDS:
                for ds,g in list(d.groupby('dataset'))+[('ALL',d)]:pooled.append(dict(population=pop,seed=seed,dataset=ds,condition=cond,epochs=len(g),**measure(g.true_stage,g[cond])))
                for (ds,pid),g in d.groupby(['dataset','subject']):people.append(dict(population=pop,seed=seed,dataset=ds,subject=pid,model='deep_frozen',condition=cond,epochs=len(g),**measure(g.true_stage,g[cond])))
    u=pd.DataFrame(people);assert len(u)==3030
    old=pd.read_csv(BASE/'external_participant_metrics.csv',dtype={'subject':str});assert len(old)==15150
    keys=['population','dataset','subject','seed','condition']
    assert u.set_index(keys).sort_index().index.equals(old[old.model=='deep'].set_index(keys).sort_index().index)
    allp=pd.concat([old,u],ignore_index=True)
    cohort=allp.groupby(['population','seed','dataset','model','condition'])[METRICS].mean().reset_index()
    balanced=cohort.groupby(['population','seed','model','condition'])[METRICS].mean().reset_index()
    summary=balanced.groupby(['population','model','condition'])[METRICS].agg(['mean','std']);summary.columns=['_'.join(k) for k in summary.columns];summary=summary.reset_index()
    h=pd.DataFrame(held); hs=h.groupby('model')[METRICS].agg(['mean','std']);hs.columns=['_'.join(k) for k in hs.columns];hs=hs.reset_index()
    w=allp[allp.population=='strict_qc'].pivot(index=['dataset','subject','seed'],columns=['model','condition'],values='macro_f1')
    rng=np.random.default_rng(2025); draws={ds:rng.integers(0,g.index.get_level_values('subject').nunique(),size=(20000,g.index.get_level_values('subject').nunique())) for ds,g in w.groupby(level='dataset')}
    effects=[]
    for c in CONDS:
        for name,a,b in [('frozen_vs_original',('deep_frozen',c),('deep',c)),('bigru_partial_vs_frozen',('bigru','partial'),('deep_frozen',c)),('bigru_matched_vs_frozen',('bigru',c),('deep_frozen',c))]:
            delta=(w[a]-w[b]).groupby(level=['dataset','subject']).mean();cm=delta.groupby(level='dataset').mean();boot=np.zeros(20000)
            for ds,g in delta.groupby(level='dataset'):boot+=g.sort_index().to_numpy()[draws[ds]].mean(axis=1)/6
            lo,hi=np.quantile(boot,[.025,.975]);effects.append(dict(comparison=name,condition=c,gain_pp=100*cm.mean(),conditional_ci_low_pp=100*lo,conditional_ci_high_pp=100*hi,improved=int((delta>0).sum()),cohorts_improved=int((cm>0).sum())))
    effects=pd.DataFrame(effects)
    tables={'selected_external_participant_metrics.csv':u,'selected_external_pooled_metrics.csv':pd.DataFrame(pooled),'all_models_external_summary.csv':summary,'all_models_cohort_metrics.csv':cohort,'heldout_per_seed.csv':h,'heldout_summary.csv':hs,'paired_effects.csv':effects}
    for n,d in tables.items():E.csv(out/n,d)
    print('\n=== HELDOUT POOLED FIVE-SEED SUMMARY ===');print(hs[['model','accuracy_mean','macro_f1_mean','macro_f1_std']].to_string(index=False))
    print('\n=== STRICT QC UPDATED EXTERNAL COMPARISON ===');print(summary[summary.population=='strict_qc'][['model','condition','accuracy_mean','macro_f1_mean','macro_f1_std','f1_n1_mean']].sort_values('macro_f1_mean',ascending=False).to_string(index=False))
    print('\n=== PAIRED EXPLORATORY COMPARISONS ===');print(effects.to_string(index=False))
    R.save(out/'SELECTED_DEEP_EVALUATION_COMPLETED.json',dict(status='EXPLORATORY_SELECTED_BASELINE_COMPLETE',source_sha256=R.sha(BASE/'PIPELINE_COMPLETED.json'),selection_sha256=R.sha(SELECTION),script_sha256=R.sha(__file__),selected_configuration='frozen_encoder',training=False,original_results_modified=False,files={str(f.relative_to(out)):R.sha(f) for f in out.rglob('*') if f.is_file() and f.suffix in ('.csv','.json')}))
    print('\n=== FINAL STATUS ===\nFive selected checkpoints evaluated; validation reproduced; both external populations and BOAS held-out verified. No training or original result changes. Conditional intervals only, no new confirmatory claims. Output:',out,'\nE14_6_COMPLETED')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.worker is not None:worker(a.worker,a.out);return
    verify()
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True);assert not any(x.strip().isdigit() for x in apps.splitlines()),'GPU jobs active'
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index','--format=csv,noheader,nounits'],text=True).splitlines();assert len(gpus)==4
    out=TRAIN/'selected_evaluation'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True);print('Output:',out,flush=True)
    tasks=queue.Queue()
    for seed in SEEDS:tasks.put(seed)
    def run(gpu):
        while True:
            try:seed=tasks.get_nowait()
            except queue.Empty:return
            env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu.strip(),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            with (out/f'seed_{seed}.log').open('x') as log,subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(seed),'--out',str(out)],cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
                for line in proc.stdout:log.write(line);log.flush();print(f'[GPU {gpu} seed {seed}] {line.rstrip()}',flush=True)
                assert proc.wait()==0,(seed,'worker failed')
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for f in cf.as_completed([pool.submit(run,g) for g in gpus]):f.result()
    summarize(out)

if __name__=='__main__':main()
