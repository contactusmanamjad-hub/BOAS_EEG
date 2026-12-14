#!/usr/bin/env python3
"""E14.3b: EPCTL23 alternative clock sensitivity, with fresh inference."""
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
ALT=BASE/'E14_3b_anphy_clock_sensitivity/EPCTL23_minus30_o7i_soic/EPCTL23_SENSITIVITY_READY.json'
ALT_HASH='0717dfa0d651417e9f42fd76e3d086d586234f5fe7142a8010c3d5a163c8c90c'

def alternative():
    assert R.sha(ALT)==ALT_HASH
    m=R.read(ALT)
    assert m['status']=='ALTERNATIVE_CLOCK_SENSITIVITY_READY'
    assert m['parent_qc_sha256']==R.sha(V.QC)==V.QC_HASH
    assert m['preprocessing_script_sha256']==R.sha(ROOT/'scripts/10_external_preprocess.py')
    assert m['clock_offset_seconds']==-30 and m['internal_preprocessing_shift_seconds']==0
    assert m['original_epochs']==m['corrected_epochs']==828 and not m['added_indices'] and not m['removed_indices']
    assert m['label_free_qc_unchanged'] and m['scatter_max_abs_difference']==0
    assert not m['main_population_modified'] and not m['model_predictions_used_for_offset_selection']
    a=V.check_identity(m['original_identity'],True); b=V.check_identity(m['corrected_identity'],True)
    assert a!=b and a.name==b.name and str(a)==m['original_file'] and str(b)==m['corrected_file']
    assert m['corrected_identity']['sha256']=='04257aa98ff83b0c9951300b3048e7abe9fc2647dd0a1b95c728fbc326209c78'
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        for k in (*V.QC_FIELDS,'original_indices','y','sfreq'):
            assert np.array_equal(x[k],y[k]),k
        assert len(x['y'])==828 and np.array_equal(x['onset_seconds']-30,y['onset_seconds'])
    return m


def verify_source():
    m=R.read(BASE/'PIPELINE_COMPLETED.json')
    assert m['status']=='EXPLORATORY_COMBINED_EXTERNAL_EVALUATION_COMPLETE'
    assert m['populations']==V.POPS and m['qc_sha256']==R.sha(V.QC)==V.QC_HASH
    assert m['runner_sha256']==R.sha(V.__file__) and m['protocol_sha256']==R.sha(R.PROTOCOL)
    R.verify_files(BASE,m['files'])
    ident=R.read(BASE/'RUN_IDENTITY.json')
    for path,digest in ident['inference_code_sha256'].items(): assert R.sha(path)==digest,path
    alternative()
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
    alt=alternative()
    records=[r for r in q['records'] if r['dataset']=='ANPHY' and r['subject'].upper()=='EPCTL23'];assert len(records)==1
    r=records[0]; assert r['selected_file']==r['original_file']==alt['original_file'] and not r['additional_exclusions']
    assert r['selected_identity']==alt['original_identity']
    fr=[f for f in p['records'] if Path(f['file']).resolve()==Path(r['original_file']).resolve()];assert len(fr)==1
    subject=fr[0]['subject']; assert subject.upper()=='EPCTL23' and fr[0]['dataset']=='ANPHY'
    r={**r,'subject':subject,'alternative_identity':alt['corrected_identity']}
    a=load_version(r,'selected'); b=load_version(r,'alternative'); d=a['df']
    mask=(baseline.dataset=='ANPHY')&(baseline.subject==subject)&(baseline.recording==Path(r['original_file']).name)
    rr=baseline[mask].sort_values('original_index').reset_index(drop=True)
    E.paired(rr,d); assert len(rr)==len(b['df'])==828
    expected=d.copy(); expected['onset_seconds']-=30; E.paired(expected,b['df'])
    assert a['ranges']==b['ranges']
    mats=p['matrices']['ANPHY'][subject];assert subject not in mats['donor_participants']
    A=np.asarray(mats['full_transform'],dtype=np.float64); Ap=np.asarray(mats['partial_transform'],dtype=np.float64)
    assert np.allclose(Ap,.5*np.eye(6)+.5*A,atol=1e-12,rtol=0)
    audit=[]
    for name,(model,gru) in loaded.items():
        for cond,mat in {'raw':None,'partial':Ap,'full':A}.items():
            original=infer(name,model,gru,a,mat)
            shifted=infer(name,model,gru,b,mat)
            for nm,pr in original.items():
                col=f'{nm}_{cond}';assert np.array_equal(pr,rr[col].to_numpy()),(seed,subject,col,'original mismatch')
                z=shifted[nm];assert len(z)==828 and np.isin(z,range(5)).all()
                b['df'][col]=z
                audit.append(dict(seed=seed,subject=subject,model=nm,condition=cond,epochs=828,historical_mismatches=0,changed_predictions=int(np.count_nonzero(z!=pr))))
    assert len(audit)==15
    merged=E.ordered(pd.concat([baseline[~mask][COLS],b['df'][COLS]],ignore_index=True)); assert len(merged)==110060
    expected=baseline.copy();expected.loc[mask,'onset_seconds']-=30; E.paired(merged,expected)
    assert merged[~mask][COLS].reset_index(drop=True).equals(baseline[~mask][COLS].reset_index(drop=True))
    dest=out/f'seed_{seed}';dest.mkdir()
    E.csv(dest/'alternative_paired_epoch_predictions.csv',merged);E.csv(dest/'inference_agreement.csv',pd.DataFrame(audit))
    R.save(dest/'COMPLETED.json',dict(seed=seed,alternative_sha256=R.sha(ALT),files={n:R.sha(dest/n) for n in ('alternative_paired_epoch_predictions.csv','inference_agreement.csv')}))
    print(f'Seed {seed}: original EPCTL23 reproduced; alternative 828 epochs evaluated, 15 model-condition pairs.',flush=True)


def summarize(out):
    from sklearn.metrics import f1_score,accuracy_score
    rows=[]
    for seed in SEEDS:
        folder=BASE/f'seed_{seed}'; a=E.ordered(pd.read_csv(folder/'strict_qc_paired_epoch_predictions.csv',dtype={'subject':str}))
        R.verify_files(folder,R.read(folder/'EVALUATION_COMPLETED.json')['files'])
        folder=out/f'seed_{seed}';m=R.read(folder/'COMPLETED.json');assert m['seed']==seed and m['alternative_sha256']==ALT_HASH;R.verify_files(folder,m['files'])
        b=E.ordered(pd.read_csv(folder/'alternative_paired_epoch_predictions.csv',dtype={'subject':str}))
        for case,d in {'strict_qc':a,'epctl23_minus30':b}.items():
            assert len(d)==110060 and d.groupby(['dataset','subject']).ngroups==101 and d.groupby(META[:3]).ngroups==108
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
    def comparison(d):
        t=d.groupby(['scenario','model','condition']).macro_f1.mean().unstack('scenario');t['alternative_minus_strict_pp']=100*(t.epctl23_minus30-t.strict_qc);return t[['strict_qc','epctl23_minus30','alternative_minus_strict_pp']]
    ep= comparison(u[(u.dataset=='ANPHY')&(u.subject.str.upper()=='EPCTL23')]); an= comparison(c[c.dataset=='ANPHY']); gl=comparison(balanced)
    E.csv(out/'participant_metrics.csv',u);E.csv(out/'cohort_metrics.csv',c);E.csv(out/'balanced_summary.csv',summary);E.csv(out/'main_contrasts.csv',gains.reset_index());E.csv(out/'epctl23_comparison.csv',ep.reset_index());E.csv(out/'anphy_comparison.csv',an.reset_index());E.csv(out/'global_comparison.csv',gl.reset_index())
    print('\n=== EPCTL23 CLOCK SENSITIVITY ===');print(ep.to_string())
    print('\n=== ANPHY COHORT SENSITIVITY ===');print(an.to_string())
    print('\n=== GLOBAL SENSITIVITY SUMMARY ===');print(gains.to_string())
    R.save(out/'SENSITIVITY_COMPLETED.json',dict(status='EXPLORATORY_ALTERNATIVE_CLOCK_SENSITIVITY_COMPLETE',parent_sha256=R.sha(BASE/'PIPELINE_COMPLETED.json'),alternative_sha256=R.sha(ALT),runner_sha256=R.sha(__file__),clock_offset_seconds=-30,epochs=110060,covariance_refitted=False,training=False,main_population_modified=False,files={str(f.relative_to(out)):R.sha(f) for f in out.rglob('*') if f.is_file() and f.suffix in ('.csv','.json')}))
    print('\n=== FINAL STATUS ===');print('EPCTL23: original predictions reproduced; alternative evaluated with five seeds, five architectures, three conditions. 828 epochs, unchanged stage labels. Unaffected predictions unchanged. Main population and model files unchanged. Output:',out);print('E14_3B_COMPLETED')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',type=int);ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.worker is not None:worker(a.worker,a.out);return
    verify_source();print('E13 source and code hashes verified.',flush=True)
    out=ALT.parent/'evaluation'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');out.mkdir(parents=True)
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
