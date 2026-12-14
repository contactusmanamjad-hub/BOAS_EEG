#!/usr/bin/env python3
"""E13: frozen five-model evaluation of two corrected external populations."""
import argparse
import concurrent.futures as cf
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import queue
import subprocess
import sys

import numpy as np
import pandas as pd
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/second_paper'
CLOCK = BASE / 'external_clock_correction'
QC = CLOCK / 'unified_clock_QC_v1_duiwoup7/combined_preprocessing_v1_5ikp4pqb/strict_surrey_signal_QC_v1_mfcnzhdn/FROZEN_SIGNAL_QC_PLAN.json'
QC_HASH = '00264929224124d95dfbb152057a3db66935f0d333f38c39b5f17c52cd7ee643'
PARENT_HASH = '0151a947163572c31b68f54d82d2b7decb23039c728ae5a22555896a1ec37beb'
PREVIOUS = ROOT / 'scripts/18_eesm17_corrected_evaluation.py'
spec = importlib.util.spec_from_file_location('e13_previous', PREVIOUS)
E = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = E
spec.loader.exec_module(E)
R = E.R
KEY, META, SEEDS, MODELS, CONDS, METRICS = E.KEY, E.META, E.SEEDS, E.MODELS, E.CONDS, E.METRICS
COLS = META + [f'{m}_{c}' for m in MODELS for c in CONDS]
POPS = {'clock_only': 110091, 'strict_qc': 110060}
EXPECTED = {'ANPHY':24193,'EESM17':7409,'EESM23':13598,'ISRUC_III':8889,'RichSleep':29352,'Surrey':26650}
QC_FIELDS = ('signal_qc_scatter','signal_qc_epoch_count','signal_qc_sample_count','signal_qc_grid_offset_seconds','signal_qc_policy','signal_qc_exclusion_counts','channel_names','source_channel_picks','channel_derivation_matrix','channel_reference_mode')


def check_identity(identity, full=False):
    path=Path(identity['path']); st=path.stat()
    assert st.st_size==identity['bytes'] and st.st_mtime_ns==identity['mtime_ns'], path
    if full: assert R.sha(path)==identity['sha256'],path
    return path.resolve()


def metadata(r, path):
    with np.load(path,allow_pickle=False) as z:
        ix=z['original_indices']; t=z['onset_seconds']; y=z['y']
        assert len(ix)==len(t)==len(y)>0
        assert np.all(np.diff(ix)>0) and np.all(np.diff(t)>0)
        assert np.isfinite(t).all() and np.isin(y,range(5)).all()
        return pd.DataFrame(dict(dataset=r['dataset'],subject=r['subject'],recording=Path(r['original_file']).name,original_index=ix,onset_seconds=t,true_stage=y))


def exclusions(r, df):
    ex=r['additional_exclusions']; removed=[a['original_index'] for a in ex]
    assert len(set(removed))==len(removed)==r['additional_exclusion_count']
    assert not removed or r['dataset']=='Surrey'
    for a in ex:
        q=df[df.original_index==a['original_index']]
        assert len(q)==1 and int(q.true_stage.iloc[0])==a['stage']
        assert abs(float(q.onset_seconds.iloc[0])-a['onset_seconds'])<1e-8
        assert 1<=a['all_six_flat_seconds']<=30
    keep=~df.original_index.isin(removed).to_numpy()
    assert keep.sum()==r['strict_qc_epochs']
    return keep


def previous_run():
    candidates=[]
    for f in sorted((CLOCK/'E11_corrected_external_evaluation').glob('*/PIPELINE_COMPLETED.json')):
        d=R.read(f)
        if d.get('status')=='EXPLORATORY_CORRECTED_EESM17_ONLY' and d.get('correction_sha256')==R.sha(E.CORRECTION) and d.get('original_protocol_sha256')==R.sha(R.PROTOCOL) and d.get('runner_sha256')==R.sha(PREVIOUS):
            candidates.append(f.parent)
    assert len(candidates)==1, ('Need exactly one matching completed EESM17 evaluation',candidates)
    return candidates[0]


def preflight():
    assert R.sha(QC)==QC_HASH
    q=R.read(QC); parent=Path(q['parent_manifest']); assert R.sha(parent)==q['parent_manifest_sha256']==PARENT_HASH
    cm=R.read(parent); assert cm['original_protocol_sha256']==R.sha(R.PROTOCOL)
    assert R.sha(cm['frozen_plan_path'])==cm['frozen_plan_sha256']
    assert cm['label_free_qc_unchanged'] and q['reuse_frozen_coral_matrices']
    assert q['status']=='QC_PROTOCOL_FROZEN_PENDING_EVALUATION' and q['additional_qc_is_post_hoc']
    assert q['model_predictions_used_for_qc'] is False and q['stage_labels_used_for_qc'] is False
    assert q['exclude_before_temporal_inference'] and q['continuity_tolerance_seconds']==.25
    assert q['recordings']==108 and q['participants']==101 and q['additional_exclusions']==31
    for f in q['native_qc_evidence']: assert R.sha(f['path'])==f['sha256']
    p=R.read(R.PROTOCOL)
    assert p['selected_alpha']==.5 and p['continuity_policy']=='index_and_onset' and p['continuity_tolerance_seconds']==.25
    assert p['external_stage_arrays_opened_during_fit'] is False
    assert p['source_covariance_partition']=='train' and p['source_epochs']==85527
    assert R.sha(BASE/'boas_source_coral_calibration_v1/calibration_matrices.json')==p['calibration_sha256']
    assert R.sha(BASE/'boas_source_coral_calibration_v1/SELECTED_ALIGNMENT.json')==p['alignment_selection_sha256']
    prior=previous_run(); R.verify_files(prior,R.read(prior/'PIPELINE_COMPLETED.json')['files'])
    old={str(Path(r['file']).resolve()):r for r in p['records']}
    parent_records={r['original_file']:r for r in cm['records']}
    ees={r['original_file']:r for r in R.read(E.CORRECTION)['records']}
    assert len(old)==len(parent_records)==len(q['records'])==108
    assert len({(r['dataset'],r['subject']) for r in q['records']})==101
    seen=set(); clock=[]; strict=[]; original=[]
    for i,r in enumerate(q['records'],1):
        a=check_identity(r['original_identity'],True); b=check_identity(r['selected_identity'],True) if r['selected_file']!=r['original_file'] else a
        assert str(a)==r['original_file'] and str(b)==r['selected_file'] and str(a) not in seen
        seen.add(str(a)); fr=old[str(a)]; pr=parent_records[str(a)]
        assert all(r[k]==v for k,v in pr.items()),('Parent record changed',a)
        assert fr['dataset']==r['dataset'] and a.name==b.name==fr['name']
        if fr['subject'] != r['subject']:
            assert r['dataset']=='ISRUC_III' and (r['subject'],fr['subject']) in {(f'sub-III{i:03d}',f'sub-iii{i:03d}') for i in range(1,11)}, (a,r['subject'],fr['subject'])
            print(f"Canonical participant: {r['subject']} -> {fr['subject']}",flush=True)
        r={**r,'subject':fr['subject']}
        assert a.stat().st_size==fr['stamp']['bytes'] and a.stat().st_mtime_ns==fr['stamp']['mtime_ns']
        if r['dataset']=='EESM17':
            er=ees[str(a)]; assert str(b)==er['corrected_file'] and r['selected_identity']['sha256']==er['corrected_npz_sha256']
        if a!=b:
            with np.load(a,allow_pickle=False) as za,np.load(b,allow_pickle=False) as zb:
                for k in QC_FIELDS: assert np.array_equal(za[k],zb[k]),(a,k)
        d0=metadata(r,a); d=metadata(r,b); keep=exclusions(r,d)
        assert len(d0)==r['original_epochs']==fr['scored_epochs'] and len(d)==r['selected_epochs']==r['clock_only_epochs']
        original.append(d0);clock.append(d);strict.append(d.loc[keep])
        if i%10==0 or i==108: print(f'Input integrity: {i}/108',flush=True)
    assert seen==set(old)
    frames={'original':E.ordered(pd.concat(original,ignore_index=True)), 'clock_only':E.ordered(pd.concat(clock,ignore_index=True)), 'strict_qc':E.ordered(pd.concat(strict,ignore_index=True))}
    assert len(frames['original'])==110084
    assert all(f.groupby(['dataset','subject']).ngroups==101 for f in frames.values())
    for pop,n in POPS.items():
        f=frames[pop]; assert len(f)==n and f.groupby(['dataset','subject','recording']).ngroups==108
        expected=EXPECTED.copy(); expected['Surrey']-=31 if pop=='strict_qc' else 0
        assert f.groupby('dataset').size().to_dict()==expected
    print('Verified original and selected files, all QC arrays, and both evaluation geometries.',flush=True)
    return p,q,prior,frames


def historical(seed,p,prior,expected):
    ref=E.refs(seed,p); E.paired(ref,expected['original'])
    folder=prior/f'seed_{seed}'; done=R.read(folder/'EVALUATION_COMPLETED.json')
    assert done['seed']==seed and done['protocol_sha256']==R.sha(R.PROTOCOL) and done['correction_sha256']==R.sha(E.CORRECTION) and done['runner_sha256']==R.sha(PREVIOUS)
    assert done['old_predictions_verified'] and done['unaffected_predictions_unchanged'] and done['epochs']==110083
    R.verify_files(folder,done['files'])
    d=E.ordered(pd.read_csv(folder/'paired_epoch_predictions.csv',dtype={'subject':str}))
    assert len(d)==110083 and set(COLS)<=set(d.columns)
    assert d[d.dataset!='EESM17'][COLS].reset_index(drop=True).equals(ref[ref.dataset!='EESM17'][COLS].reset_index(drop=True))
    E.paired(d[d.dataset=='EESM17'],expected['clock_only'][expected['clock_only'].dataset=='EESM17'])
    for col in COLS[len(META):]: assert d[col].isin(range(5)).all()
    return ref,d[COLS]


def worker(seed,out):
    import torch
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    device=torch.device('cuda:0')
    identity=R.read(out/'RUN_IDENTITY.json')
    assert R.sha(QC)==identity['qc_sha256'] and R.sha(R.PROTOCOL)==identity['protocol_sha256'] and R.sha(__file__)==identity['runner_sha256']
    for path,digest in identity['inference_code_sha256'].items(): assert R.sha(path)==digest,path
    q=R.read(QC); p=R.read(R.PROTOCOL); prior=Path(identity['prior_eesm17_run'])
    assert R.sha(prior/'PIPELINE_COMPLETED.json')==identity['prior_eesm17_completion_sha256']
    expected={v:pd.read_csv(out/f'{v}_geometry.csv',dtype={'subject':str}) for v in ('original',*POPS)}
    for v in expected: assert R.sha(out/f'{v}_geometry.csv')==identity['geometry_sha256'][v]
    ref,reuse=historical(seed,p,prior,expected)
    pilot=E.imp(R.PILOT,'e13_pilot'); old=E.imp(R.OLD,'e13_old'); cal=E.imp(R.CAL,'e13_cal')
    pilot.verify_repositories(); pilot.set_seed(seed)

    def make_version(x, df):
        x=np.ascontiguousarray(x); ix=df.original_index.to_numpy(); t=df.onset_seconds.to_numpy()
        assert x.shape==(len(df),6,3840) and x.dtype==np.float32 and np.isfinite(x).all()
        edges=np.r_[0,np.flatnonzero((np.diff(ix)!=1)|(np.abs(np.diff(t)-30)>.25))+1,len(df)]
        return dict(x=x,df=df.copy(),ranges=list(zip(edges[:-1],edges[1:])))

    def load_version(r, which):
        path=check_identity(r[which+'_identity']); x,y,ix,t=old.read_scored(path)
        df=pd.DataFrame(dict(dataset=r['dataset'],subject=r['subject'],recording=Path(r['original_file']).name,original_index=ix,onset_seconds=t,true_stage=y))
        return make_version(x,df)

    @torch.inference_mode()
    def infer(name,model,gru,r,mat):
        xx=torch.from_numpy(r['x']).to(device)
        if mat is not None: xx=cal.transform(xx,mat)
        if name=='joint':
            fs=[]; ls=[]
            for a in range(0,len(xx),32):
                f=model.features(xx[a:a+32]); l=model.classifier(f)
                fs.append(f.squeeze(-1)); ls.append(l.squeeze(-1))
            f=torch.cat(fs); l=torch.cat(ls)
            cp=l.argmax(-1).cpu().numpy(); gp=np.full(len(xx),-1,dtype=np.int64)
            for a,b in r['ranges']: gp[a:b]=gru(f[a:b],l[a:b]).argmax(-1).cpu().numpy()
            return {'cnn':cp,'bigru':gp}
        f=torch.cat([model.encode(xx[a:a+32]) for a in range(0,len(xx),32)])
        pred=np.full(len(xx),-1,dtype=np.int64)
        for a,b in r['ranges']:
            z=model.classify(f[a:b].unsqueeze(0)); assert z.shape==(1,b-a,5) and torch.isfinite(z).all()
            pred[a:b]=z.argmax(-1).squeeze(0).cpu().numpy()
        return {name:pred}

    # Load frozen models once per seed. Only Surrey is evaluated anew.
    loaded={}
    for name in ('joint',*R.MODELS):
        gru=None
        if name=='joint':
            model,gru,_,_,_=cal.load_models(seed,device)
            assert sum(t.numel() for t in model.parameters())==E.PARAMS['cnn']
            assert sum(t.numel() for t in model.parameters())+sum(t.numel() for t in gru.parameters())==E.PARAMS['bigru']
            gru.eval().requires_grad_(False)
        else:
            s,ck=R.training_info(name,seed)
            model=(pilot.TinySleepNetAdapted() if name=='tiny' else pilot.DeepSleepNetAdapted() if name=='deep' else R.build_model()).to(device)
            state=torch.load(ck,map_location='cpu',weights_only=True)
            assert state['fingerprint']==s['fingerprint'] and state['phase']=='joint' and state['epoch']==s['best_epoch']
            model.load_state_dict(state['model_state_dict'],strict=True); del state
            assert sum(t.numel() for n,t in model.named_parameters() if not n.startswith('pretrain_head.'))==E.PARAMS[name]
        model.eval().requires_grad_(False); loaded[name]=(model,gru)
    agreement=[]; new={pop:[] for pop in POPS}
    for r in q['records']:
        if r['dataset']!='Surrey': continue
        subject=r['subject']; name=Path(r['original_file']).name
        mats=p['matrices']['Surrey'][subject]; assert subject not in mats['donor_participants']
        A=np.asarray(mats['full_transform'],dtype=np.float64); Ap=np.asarray(mats['partial_transform'],dtype=np.float64)
        assert np.allclose(Ap,.5*np.eye(6)+.5*A,atol=1e-12,rtol=0)
        rr=ref[(ref.dataset=='Surrey')&(ref.subject==subject)&(ref.recording==name)].sort_values('original_index').reset_index(drop=True)
        a=load_version(r,'original'); E.paired(rr,a['df'])
        changed=r['selected_file']!=r['original_file']
        b=load_version(r,'selected') if changed else dict(x=a['x'],df=a['df'].copy(),ranges=a['ranges'])
        keep=exclusions(r,b['df']); c=make_version(b['x'][keep],b['df'].loc[keep].reset_index(drop=True)) if not keep.all() else None
        for model_name,(model,gru) in loaded.items():
            for cond,mat in {'raw':None,'partial':Ap,'full':A}.items():
                old_pred=infer(model_name,model,gru,a,mat)
                for nm,pr in old_pred.items():
                    col=f'{nm}_{cond}'; dif=int(np.count_nonzero(pr!=rr[col].to_numpy()))
                    assert dif==0,(seed,subject,col,'historical prediction mismatches',dif)
                    agreement.append(dict(seed=seed,subject=subject,model=nm,condition=cond,epochs=len(pr),mismatches=dif))
                for nm,pr in (infer(model_name,model,gru,b,mat) if changed else old_pred).items():
                    assert len(pr)==len(b['df']) and np.isin(pr,range(5)).all(); b['df'][f'{nm}_{cond}']=pr
                if c is not None:
                    for nm,pr in infer(model_name,model,gru,c,mat).items():
                        assert len(pr)==len(c['df']) and np.isin(pr,range(5)).all(); c['df'][f'{nm}_{cond}']=pr
        new['clock_only'].append(b['df'][COLS]); new['strict_qc'].append((c['df'] if c is not None else b['df'])[COLS])
        print(f'seed {seed} | {subject} | original verified | clock {len(b["df"])} | strict {int(keep.sum())}',flush=True)
        del a,b,c
    assert len(agreement)==19*15
    folder=out/f'seed_{seed}'; folder.mkdir(exist_ok=False)
    files={}
    for pop,n in POPS.items():
        surrey=E.ordered(pd.concat(new[pop],ignore_index=True))
        untouched=reuse[reuse.dataset!='Surrey'][COLS].reset_index(drop=True)
        merged=E.ordered(pd.concat([untouched,surrey],ignore_index=True)); assert len(merged)==n
        E.paired(merged,expected[pop]); assert merged[merged.dataset!='Surrey'].reset_index(drop=True).equals(untouched)
        for col in COLS[len(META):]: assert merged[col].isin(range(5)).all()
        for fn,df in [(f'{pop}_paired_epoch_predictions.csv',merged),(f'{pop}_surrey_predictions.csv',surrey)]:
            E.csv(folder/fn,df);files[fn]=R.sha(folder/fn)
    # Unaffected strict-QC recordings must be identical to clock-only output.
    c0=pd.read_csv(folder/'clock_only_paired_epoch_predictions.csv',dtype={'subject':str}); c1=pd.read_csv(folder/'strict_qc_paired_epoch_predictions.csv',dtype={'subject':str})
    affected={r['subject'] for r in q['records'] if r['additional_exclusion_count']}
    def untouched(d): return d[~((d.dataset=='Surrey')&d.subject.isin(affected))].reset_index(drop=True)
    assert untouched(c0).equals(untouched(c1))
    E.csv(folder/'historical_prediction_agreement.csv',pd.DataFrame(agreement));files['historical_prediction_agreement.csv']=R.sha(folder/'historical_prediction_agreement.csv')
    R.save(folder/'EVALUATION_COMPLETED.json',dict(seed=seed,qc_sha256=QC_HASH,protocol_sha256=R.sha(R.PROTOCOL),runner_sha256=R.sha(__file__),populations=POPS,old_surrey_predictions_verified=True,unaffected_predictions_unchanged=True,strict_exclusions_before_inference=True,files=files))


def summarize(out):
    from sklearn.metrics import accuracy_score,cohen_kappa_score,f1_score
    people=[]; pooled=[]; rec=[]
    def measures(y,pred):
        f=f1_score(y,pred,labels=range(5),average=None,zero_division=0)
        return dict(accuracy=accuracy_score(y,pred),macro_f1=f.mean(),weighted_f1=f1_score(y,pred,labels=range(5),average='weighted',zero_division=0),cohen_kappa=cohen_kappa_score(y,pred,labels=range(5)),**dict(zip(METRICS[4:],f)))
    for seed in SEEDS:
        folder=out/f'seed_{seed}'; done=R.read(folder/'EVALUATION_COMPLETED.json'); R.verify_files(folder,done['files'])
        assert done['seed']==seed and done['qc_sha256']==QC_HASH and done['runner_sha256']==R.sha(__file__) and done['protocol_sha256']==R.sha(R.PROTOCOL)
        for pop,n in POPS.items():
            d=E.ordered(pd.read_csv(folder/f'{pop}_paired_epoch_predictions.csv',dtype={'subject':str})); assert len(d)==n
            for name,cond in itertools.product(MODELS,CONDS):
                col=f'{name}_{cond}'; base=dict(population=pop,seed=seed,model=name,condition=cond)
                for ds,g in list(d.groupby('dataset'))+[('ALL',d)]: pooled.append(dict(**base,dataset=ds,epochs=len(g),**measures(g.true_stage,g[col])))
                for (ds,pid),g in d.groupby(['dataset','subject']): people.append(dict(**base,dataset=ds,subject=pid,epochs=len(g),**measures(g.true_stage,g[col])))
                for (ds,pid,r),g in d.groupby(['dataset','subject','recording']): rec.append(dict(**base,dataset=ds,subject=pid,recording=r,epochs=len(g),**measures(g.true_stage,g[col])))
        print(f'Aggregated seed {seed}',flush=True)
    u=pd.DataFrame(people); q=pd.DataFrame(pooled); rr=pd.DataFrame(rec)
    assert len(u)==15150 and len(q)==1050 and len(rr)==16200
    # Kappa can be undefined for a degenerate single-class recording; do not hide it.
    assert np.isfinite(u[METRICS].to_numpy()).all()
    cohort=u.groupby(['population','seed','dataset','model','condition'])[METRICS].mean().reset_index()
    balanced=cohort.groupby(['population','seed','model','condition'])[METRICS].mean().reset_index()
    ranking=balanced.groupby(['population','model','condition'])[METRICS].agg(['mean','std']);ranking.columns=['_'.join(c) for c in ranking.columns];ranking=ranking.reset_index()
    sensitivity=ranking.pivot(index=['model','condition'],columns='population',values='macro_f1_mean').reset_index();sensitivity['strict_minus_clock_pp']=100*(sensitivity.strict_qc-sensitivity.clock_only)
    tables={'external_participant_metrics.csv':u,'external_pooled_metrics.csv':q,'external_recording_metrics.csv':rr,'external_cohort_participant_metrics.csv':cohort,'external_seed_balanced_metrics.csv':balanced,'external_equal_cohort_mean_sd.csv':ranking,'strict_qc_sensitivity.csv':sensitivity}
    for n,d in tables.items(): E.csv(out/n,d)
    display=['model','condition','accuracy_mean','macro_f1_mean','macro_f1_std','cohen_kappa_mean','f1_n1_mean']
    report=''
    for pop in POPS:
        report+=f'\n=== {pop.upper()} EQUAL COHORT PARTICIPANT MEAN ===\n'+ranking[ranking.population==pop][display].to_string(index=False)+'\n'
    report+='\n=== STRICT QC SENSITIVITY ===\n'+sensitivity.to_string(index=False)+'\n'
    report+='\n=== FINAL STATUS ===\n108 recordings; 101 cohort-specific participants. Clock-only: 110091; strict Surrey QC: 110060. Five seeds, five architectures, three conditions. Original Surrey predictions reproduced; previous EESM17 correction verified and reused. Unaffected predictions unchanged. Strict exclusions applied before temporal inference. Original label-free covariance matrices preserved. No training. Exploratory, not independent confirmation. Additional flat QC is Surrey-specific and post hoc. SleepDG backbone and adapted benchmarks, not exact published reproductions. E14 paired statistics and further sensitivity analyses pending.\n'
    R.write(out/'FINAL_REPORT.txt',report)
    R.save(out/'PIPELINE_COMPLETED.json',dict(status='EXPLORATORY_COMBINED_EXTERNAL_EVALUATION_COMPLETE',qc_sha256=QC_HASH,protocol_sha256=R.sha(R.PROTOCOL),runner_sha256=R.sha(__file__),recordings=108,participants=101,populations=POPS,seeds=list(SEEDS),models=list(MODELS),conditions=list(CONDS),files={n:R.sha(out/n) for n in [*tables,'FINAL_REPORT.txt','RUN_IDENTITY.json',*[f'{v}_geometry.csv' for v in ('original',*POPS)],*[f'seed_{s}/EVALUATION_COMPLETED.json' for s in SEEDS]]}))
    print(report,flush=True);print('Output:',out,flush=True)


def main():
    a=argparse.ArgumentParser();a.add_argument('--worker',type=int);a.add_argument('--out',type=Path);args=a.parse_args()
    if args.worker is not None: worker(args.worker,args.out);return
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    assert not any(x.strip().isdigit() for x in apps.splitlines()),'GPU compute jobs active; retry when idle'
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index','--format=csv,noheader,nounits'],text=True).splitlines()
    assert len(gpus)==4 and set(x.strip() for x in gpus)=={'0','1','2','3'},gpus
    p,q,prior,frames=preflight()
    out=CLOCK/'E13_combined_external_evaluation'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True);(out/'logs').mkdir()
    for v,df in frames.items(): E.csv(out/f'{v}_geometry.csv',df)
    R.save(out/'RUN_IDENTITY.json',dict(qc_sha256=QC_HASH,protocol_sha256=R.sha(R.PROTOCOL),runner_sha256=R.sha(__file__),prior_eesm17_run=str(prior),prior_eesm17_completion_sha256=R.sha(prior/'PIPELINE_COMPLETED.json'),geometry_sha256={v:R.sha(out/f'{v}_geometry.csv') for v in frames},inference_code_sha256={str(s):R.sha(s) for s in [PREVIOUS,R.PILOT,R.CAL,R.OLD,R.PRIOR_RUNNER,Path(R.__file__)]}))
    print('Output:',out,flush=True);print('Reusing verified EESM17 evaluation:',prior,flush=True)
    tasks=queue.Queue()
    for seed in SEEDS:tasks.put(seed)
    def run(gpu):
        while True:
            try:seed=tasks.get_nowait()
            except queue.Empty:return
            env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            log=out/'logs'/f'seed_{seed}.log';print(f'GPU {gpu}: seed {seed}; {log}',flush=True)
            with log.open('x') as f:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(seed),'--out',str(out)],env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                try:
                    for line in proc.stdout:
                        f.write(line);f.flush();print(f'[GPU {gpu}] {line.rstrip()}',flush=True)
                    code=proc.wait();assert code==0,(seed,code,log)
                finally:
                    if proc.poll() is None:proc.terminate();proc.wait()
            print('Completed seed',seed,flush=True)
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(run,g) for g in range(4)]
        for f in cf.as_completed(jobs):f.result()
    summarize(out)


if __name__=='__main__':main()
