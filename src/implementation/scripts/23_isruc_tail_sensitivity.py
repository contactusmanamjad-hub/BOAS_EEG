#!/usr/bin/env python3
"""E14.3a: ISRUC tail sensitivity, with fresh inference before scoring."""
import os
import argparse
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone
import concurrent.futures as cf
import queue
import numpy as np
import pandas as pd
import importlib.util
ROOT=Path(__file__).resolve().parents[1]
sp=importlib.util.spec_from_file_location('e13_verified',ROOT/'scripts/21_combined_external_evaluation.py')
V=importlib.util.module_from_spec(sp);sys.modules[sp.name]=V;sp.loader.exec_module(V)
E,R=V.E,V.R
BASE=V.CLOCK/'E13_combined_external_evaluation/20261130T070118207768Z'
SEEDS,MODELS,CONDS,META,COLS=V.SEEDS,V.MODELS,V.CONDS,V.META,V.COLS

def verify_source():
    m=R.read(BASE/'PIPELINE_COMPLETED.json')
    assert m['status']=='EXPLORATORY_COMBINED_EXTERNAL_EVALUATION_COMPLETE'
    assert m['populations']==V.POPS and m['qc_sha256']==R.sha(V.QC)==V.QC_HASH
    assert m['runner_sha256']==R.sha(V.__file__) and m['protocol_sha256']==R.sha(R.PROTOCOL)
    R.verify_files(BASE,m['files'])
    ident=R.read(BASE/'RUN_IDENTITY.json')
    for path,digest in ident['inference_code_sha256'].items(): assert R.sha(path)==digest,path
    return m

def worker(seed,out):
    import torch
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    device=torch.device('cuda:0')
    p=R.read(R.PROTOCOL); q=R.read(V.QC)
    folder=BASE/f'seed_{seed}'; done=R.read(folder/'EVALUATION_COMPLETED.json')
    assert done['seed']==seed and done['strict_exclusions_before_inference']
    R.verify_files(folder,done['files'])
    baseline=E.ordered(pd.read_csv(folder/'strict_qc_paired_epoch_predictions.csv',dtype={'subject':str}))
    E.paired(baseline,pd.read_csv(BASE/'strict_qc_geometry.csv',dtype={'subject':str}))
    assert len(baseline)==110060
    pilot=E.imp(R.PILOT,'e143_pilot'); old=E.imp(R.OLD,'e143_old'); cal=E.imp(R.CAL,'e143_cal')
    pilot.verify_repositories(); pilot.set_seed(seed)
    for name in ('cnn','bigru'):
        sub='boas_cnn_full_data_loss_L1_v1' if name=='cnn' else 'boas_temporal_controls_L1_v1/bigru'
        assert R.sha(V.BASE/sub/f'seed_{seed}/best_validation_model.pt')==p['model_hashes'][str(seed)][name+'_sha256']
    def make_version(x, df):
        x=np.ascontiguousarray(x); ix=df.original_index.to_numpy(); t=df.onset_seconds.to_numpy()
        assert x.shape==(len(df),6,3840) and x.dtype==np.float32 and np.isfinite(x).all()
        edges=np.r_[0,np.flatnonzero((np.diff(ix)!=1)|(np.abs(np.diff(t)-30)>.25))+1,len(df)]
        return dict(x=x,df=df.copy(),ranges=list(zip(edges[:-1],edges[1:])))

    def load_version(r, which):
        path=V.check_identity(r[which+'_identity']); x,y,ix,t=old.read_scored(path)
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
    records=[r for r in q['records'] if r['dataset']=='ISRUC_III'];assert len(records)==10
    outputs=[];audit=[]
    for r0 in records:
        r={**r0,'subject':r0['subject'].lower()}; subject=r['subject']
        assert r['selected_file']==r['original_file'] and not r['additional_exclusions']
        V.check_identity(r['selected_identity'],True)
        a=load_version(r,'selected'); d=a['df']
        rr=baseline[(baseline.dataset=='ISRUC_III')&(baseline.subject==subject)].sort_values('original_index').reset_index(drop=True)
        E.paired(rr,d)
        ix=d.original_index.to_numpy();t=d.onset_seconds.to_numpy()
        assert len(ix)>30 and np.array_equal(ix,np.arange(len(ix))) and np.allclose(t,30.*ix,rtol=0,atol=1e-8)
        b=make_version(a['x'][:-30],d.iloc[:-30].reset_index(drop=True))
        mats=p['matrices']['ISRUC_III'][subject];assert subject not in mats['donor_participants']
        A=np.asarray(mats['full_transform'],dtype=np.float64); Ap=np.asarray(mats['partial_transform'],dtype=np.float64)
        assert np.allclose(Ap,.5*np.eye(6)+.5*A,atol=1e-12,rtol=0)
        for name,(model,gru) in loaded.items():
            for cond,mat in {'raw':None,'partial':Ap,'full':A}.items():
                original=infer(name,model,gru,a,mat)
                trimmed=infer(name,model,gru,b,mat)
                for nm,pr in original.items():
                    col=f'{nm}_{cond}';assert np.array_equal(pr,rr[col].to_numpy()),(seed,subject,col,'original mismatch')
                    z=trimmed[nm];assert len(z)==len(b['df']) and np.isin(z,range(5)).all()
                    b['df'][col]=z
                    audit.append(dict(seed=seed,subject=subject,model=nm,condition=cond,original_epochs=len(pr),trimmed_epochs=len(z),historical_mismatches=0,changed_remaining_predictions=int(np.count_nonzero(z!=pr[:-30]))))
        outputs.append(b['df'][COLS]);print(f'Seed {seed} {subject}: original verified; {len(d)} -> {len(b["df"])}',flush=True)
        del a,b
    z=E.ordered(pd.concat(outputs,ignore_index=True));assert len(z)==8589 and len(audit)==150
    merged=E.ordered(pd.concat([baseline[baseline.dataset!='ISRUC_III'][COLS],z],ignore_index=True)); assert len(merged)==109760
    target=baseline.groupby(META[:3],sort=False).cumcount();size=baseline.groupby(META[:3]).original_index.transform('size')
    mask=(baseline.dataset!='ISRUC_III')|(target<size-30)
    E.paired(merged,baseline[mask]); assert merged[merged.dataset!='ISRUC_III'].reset_index(drop=True).equals(baseline[baseline.dataset!='ISRUC_III'][COLS].reset_index(drop=True))
    dest=out/f'seed_{seed}';dest.mkdir()
    E.csv(dest/'trimmed_paired_epoch_predictions.csv',merged);E.csv(dest/'inference_agreement.csv',pd.DataFrame(audit))
    R.save(dest/'COMPLETED.json',dict(seed=seed,files={n:R.sha(dest/n) for n in ('trimmed_paired_epoch_predictions.csv','inference_agreement.csv')}))


def summarize(out):
    from sklearn.metrics import f1_score,accuracy_score
    rows=[]
    for seed in SEEDS:
        folder=BASE/f'seed_{seed}'; a=E.ordered(pd.read_csv(folder/'strict_qc_paired_epoch_predictions.csv',dtype={'subject':str}))
        folder=out/f'seed_{seed}';m=R.read(folder/'COMPLETED.json');assert m['seed']==seed;R.verify_files(folder,m['files'])
        b=E.ordered(pd.read_csv(folder/'trimmed_paired_epoch_predictions.csv',dtype={'subject':str}))
        cases={'strict_qc':a,'isruc_tail_trimmed':b,'exclude_richsleep':a[a.dataset!='RichSleep'],'exclude_epctl23':a[~((a.dataset=='ANPHY')&(a.subject.str.upper()=='EPCTL23'))]}
        for case,d in cases.items():
            assert len(d)=={'strict_qc':110060,'isruc_tail_trimmed':109760,'exclude_richsleep':80708,'exclude_epctl23':109232}[case]
            for (ds,pid),g in d.groupby(['dataset','subject']):
                y=g.true_stage
                for name in MODELS:
                    for cond in CONDS:
                        z=g[f'{name}_{cond}']
                        rows.append(dict(scenario=case,seed=seed,dataset=ds,subject=pid,model=name,condition=cond,epochs=len(y),macro_f1=f1_score(y,z,labels=range(5),average='macro',zero_division=0),accuracy=accuracy_score(y,z)))
    u=pd.DataFrame(rows); old=pd.read_csv(BASE/'external_participant_metrics.csv',dtype={'subject':str});keys=['seed','dataset','subject','model','condition']
    ref=old[old.population=='strict_qc'].set_index(keys).sort_index();cur=u[u.scenario=='strict_qc'].set_index(keys).sort_index()
    assert cur.index.equals(ref.index) and np.allclose(cur[['macro_f1','accuracy']],ref[['macro_f1','accuracy']],rtol=0,atol=1e-10)
    c=u.groupby(['scenario','seed','dataset','model','condition'])[['macro_f1','accuracy']].mean().reset_index(); balanced=c.groupby(['scenario','seed','model','condition'])[['macro_f1','accuracy']].mean().reset_index()
    summary=balanced.groupby(['scenario','model','condition'])[['macro_f1','accuracy']].agg(['mean','std']); summary.columns=['_'.join(x) for x in summary.columns];summary=summary.reset_index()
    wide=balanced.pivot(index=['scenario','seed'],columns=['model','condition'],values='macro_f1');gains=pd.DataFrame({'proposed_macro_f1_pct':100*wide['bigru','partial'],'partial_vs_raw_pp':100*(wide['bigru','partial']-wide['bigru','raw']),'partial_vs_full_pp':100*(wide['bigru','partial']-wide['bigru','full']),'proposed_vs_cnn_raw_pp':100*(wide['bigru','partial']-wide['cnn','raw'])}).groupby('scenario').mean()
    isr=c[c.dataset=='ISRUC_III'].groupby(['scenario','model','condition']).macro_f1.mean().unstack('scenario'); isr['trimmed_minus_strict_pp']=100*(isr.isruc_tail_trimmed-isr.strict_qc)
    E.csv(out/'participant_metrics.csv',u);E.csv(out/'cohort_metrics.csv',c);E.csv(out/'balanced_summary.csv',summary);E.csv(out/'main_contrasts.csv',gains.reset_index());E.csv(out/'isruc_tail_comparison.csv',isr.reset_index())
    print('\n=== ISRUC III TAIL SENSITIVITY ===');print(isr[['strict_qc','isruc_tail_trimmed','trimmed_minus_strict_pp']].to_string())
    print('\n=== GLOBAL SENSITIVITY SUMMARY ===');print(gains.to_string())
    R.save(out/'SENSITIVITY_COMPLETED.json',dict(status='EXPLORATORY_SENSITIVITY_COMPLETE',parent_sha256=R.sha(BASE/'PIPELINE_COMPLETED.json'),runner_sha256=R.sha(__file__),trimmed_epochs=300,trim_before_inference=True,covariance_refitted=False,training=False,files={str(f.relative_to(out)):R.sha(f) for f in out.rglob('*') if f.is_file() and f.suffix in ('.csv','.json')}))
    print('\n=== FINAL STATUS ===');print('All 10 ISRUC recordings, five seeds, five architectures and three conditions verified. 300 tail epochs removed before inference. Original files and models unchanged. EPCTL23 exclusion is not a clock correction. Output:',out);print('E14_3A_COMPLETED')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.worker is not None:worker(a.worker,a.out);return
    verify_source();print('E13 source and code hashes verified.',flush=True)
    out=BASE/'E14_3a_sensitivity'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index','--format=csv,noheader,nounits'],text=True).splitlines();assert len(gpus)==4
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True);assert not any(x.strip().isdigit() for x in apps.splitlines()),'GPU jobs active'
    tasks=queue.Queue()
    for seed in SEEDS:tasks.put(seed)
    def run(gpu):
        while True:
            try:seed=tasks.get_nowait()
            except queue.Empty:return
            env=os.environ.copy();env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=gpu.strip(),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            with (out/f'seed_{seed}.log').open('x') as f:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(seed),'--out',str(out)],env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                try:
                    for line in proc.stdout:f.write(line);f.flush();print(f'[GPU {gpu}] {line.rstrip()}',flush=True)
                    assert proc.wait()==0,(seed,'worker failed')
                finally:
                    if proc.poll() is None:proc.terminate();proc.wait()
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for f in cf.as_completed([pool.submit(run,g) for g in gpus]):f.result()
    summarize(out)

if __name__=='__main__':main()
