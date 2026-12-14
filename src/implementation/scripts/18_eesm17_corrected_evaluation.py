"""E11.6: versioned EESM17-only correction; no training or old-output writes."""
import argparse, concurrent.futures as cf, itertools, json, os, queue, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/second_paper'
CORRECTION=BASE/'external_clock_correction/EESM17_lights_off_v3_opy1yz88/CLOCK_CORRECTION_COMPLETED.json'
RUNNER=ROOT/'scripts/16_sleepdg_backbone_benchmark.py'
import importlib.util

def imp(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m

R=imp(RUNNER,'e11_runner')
KEY=['dataset','subject','recording','original_index']
META=KEY+['onset_seconds','true_stage']
SEEDS=R.SEEDS
MODELS=R.ALL_MODELS
CONDS=R.CONDS
METRICS=R.METRICS
PARAMS=dict(cnn=87909,bigru=170986,tiny=1493509,deep=22182661,sleepdg=3428869)

def save(path,obj):
    R.save(path,obj)

def csv(path,df):
    R.write(path,df.to_csv(index=False))

def ordered(df):
    assert not df.duplicated(KEY).any()
    return df.sort_values(KEY).reset_index(drop=True)

def paired(a,b):
    a,b=ordered(a),ordered(b)
    assert a[KEY+['true_stage']].equals(b[KEY+['true_stage']]), 'epoch identity or truth mismatch'
    assert np.allclose(a.onset_seconds,b.onset_seconds,rtol=0,atol=1e-8), 'onset mismatch'

def preflight():
    p=R.read(R.PROTOCOL); m=R.read(CORRECTION)
    assert m['version']=='lights_off_v3' and m['label_free_qc_unchanged'] is True
    assert m['original_protocol_sha256']==R.sha(R.PROTOCOL)
    assert m['preprocessing_script_sha256']==R.sha(ROOT/'scripts/10_external_preprocess.py')
    assert m['model_predictions_used_for_selection'] is False
    assert p['selected_alpha']==.5 and p['continuity_policy']=='index_and_onset' and p['continuity_tolerance_seconds']==.25
    assert p['external_stage_arrays_opened_during_fit'] is False
    assert len(p['records'])==108 and sum(r['scored_epochs'] for r in p['records'])==110084
    for r in p['records']:
        st=Path(r['file']).stat(); assert st.st_size==r['stamp']['bytes'] and st.st_mtime_ns==r['stamp']['mtime_ns'],r['file']
    assert R.sha(BASE/'boas_source_coral_calibration_v1/calibration_matrices.json')==p['calibration_sha256']
    assert R.sha(BASE/'boas_source_coral_calibration_v1/SELECTED_ALIGNMENT.json')==p['alignment_selection_sha256']
    old={str(Path(r['file']).resolve()):r for r in p['records'] if r['dataset']=='EESM17'}
    assert len(old)==len(m['records'])==9
    seen=set(); count=0
    for r in m['records']:
        a=Path(r['original_file']); b=Path(r['corrected_file']); fr=old[str(a.resolve())]
        assert r['subject']==fr['subject'] and a.name==b.name==fr['name'] and r['subject'] not in seen
        seen.add(r['subject']); assert R.sha(a)==r['original_npz_sha256'] and R.sha(b)==r['corrected_npz_sha256']
        assert r['label_free_qc_unchanged'] is True and r['scatter_max_abs_difference']==0
        with np.load(a,allow_pickle=False) as aa,np.load(b,allow_pickle=False) as bb:
            for k in ('signal_qc_scatter','signal_qc_epoch_count','signal_qc_sample_count','signal_qc_grid_offset_seconds','signal_qc_policy','signal_qc_exclusion_counts','channel_names','source_channel_picks','channel_derivation_matrix','channel_reference_mode'):
                assert np.array_equal(aa[k],bb[k]),(r['subject'],k)
            ix=bb['original_indices']; mask=np.isin(aa['original_indices'],ix)
            assert np.array_equal(aa['original_indices'][mask],ix) and np.array_equal(aa['y'][mask],bb['y'])
            assert np.allclose(aa['onset_seconds'][mask]+r['lights_off_seconds'],bb['onset_seconds'],rtol=0,atol=1e-6)
            assert len(ix)==r['corrected_epochs']; count+=len(ix)
    assert count==7409
    return p,m

def refs(seed,p):
    folder=R.EXT/f'seed_{seed}'; done=R.read(folder/'EVALUATION_COMPLETED.json')
    assert done['seed']==seed and done['protocol_sha256']==R.sha(R.PROTOCOL)
    R.verify_files(folder,done['files'])
    for name in ('cnn','bigru'):
        sub='boas_cnn_full_data_loss_L1_v1' if name=='cnn' else 'boas_temporal_controls_L1_v1/bigru'
        ck=BASE/sub/f'seed_{seed}/best_validation_model.pt'
        assert R.sha(ck)==p['model_hashes'][str(seed)][name+'_sha256']
    wide=ordered(pd.read_csv(folder/'paired_epoch_predictions.csv',dtype={'subject':str}))
    assert len(wide)==110084
    for name in R.MODELS:
        s,ck=R.training_info(name,seed)
        folder=(R.OUT if name=='sleepdg' else R.PRIOR_OUT)/name/f'seed_{seed}'
        done=R.read(folder/'EVALUATION_COMPLETED.json'); assert done['identity']==R.identity(name,seed,ck)
        R.verify_files(folder,done['files'])
        d=ordered(pd.read_csv(folder/'external_predictions.csv',dtype={'subject':str}))
        paired(wide,d)
        for cond in CONDS: wide[f'{name}_{cond}']=d[cond].to_numpy()
    for name in MODELS:
        for cond in CONDS: assert wide[f'{name}_{cond}'].isin(range(5)).all()
    assert (wide.dataset=='EESM17').sum()==7410
    return wide

def worker(seed,out):
    import torch
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    device=torch.device('cuda:0')
    p=R.read(R.PROTOCOL); m=R.read(CORRECTION)
    ref=refs(seed,p)
    pilot=imp(R.PILOT,'correction_pilot'); old=imp(R.OLD,'correction_old'); cal=imp(R.CAL,'correction_cal')
    pilot.verify_repositories(); pilot.set_seed(seed)
    records=[]
    for r in m['records']:
        subject=r['subject']; name=Path(r['original_file']).name
        mats=p['matrices']['EESM17'][subject]; assert subject not in mats['donor_participants']
        A=np.asarray(mats['full_transform'],dtype=np.float64); Ap=np.asarray(mats['partial_transform'],dtype=np.float64)
        assert np.allclose(Ap,.5*np.eye(6)+.5*A,atol=1e-12,rtol=0)
        versions=[]
        for label,path,digest in [('old',r['original_file'],r['original_npz_sha256']),('new',r['corrected_file'],r['corrected_npz_sha256'])]:
            assert R.sha(path)==digest
            x,y,ix,onset=old.read_scored(path)
            assert x.shape==(len(y),6,3840) and x.dtype==np.float32 and np.isfinite(x).all()
            assert np.all(np.diff(ix)>0) and np.isfinite(onset).all()
            edges=np.r_[0,np.flatnonzero((np.diff(ix)!=1)|(np.abs(np.diff(onset)-30)>.25))+1,len(y)]
            d=pd.DataFrame(dict(dataset='EESM17',subject=subject,recording=name,original_index=ix,onset_seconds=onset,true_stage=y))
            versions.append(dict(x=np.ascontiguousarray(x),ranges=list(zip(edges[:-1],edges[1:])),df=d))
        rr=ref[(ref.dataset=='EESM17')&(ref.subject==subject)&(ref.recording==name)].sort_values('original_index').reset_index(drop=True)
        paired(rr,versions[0]['df'])
        records.append((subject,versions,rr,{'raw':None,'partial':Ap,'full':A}))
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
    agreement=[]
    for name in ('joint',*R.MODELS):
        gru=None
        if name=='joint':
            model,gru,_,_,_=cal.load_models(seed,device)
            assert sum(t.numel() for t in model.parameters())==PARAMS['cnn']
            assert sum(t.numel() for t in model.parameters())+sum(t.numel() for t in gru.parameters())==PARAMS['bigru']
            gru.eval().requires_grad_(False)
        else:
            s,ck=R.training_info(name,seed)
            model=(pilot.TinySleepNetAdapted() if name=='tiny' else pilot.DeepSleepNetAdapted() if name=='deep' else R.build_model()).to(device)
            state=torch.load(ck,map_location='cpu',weights_only=True)
            assert state['fingerprint']==s['fingerprint'] and state['phase']=='joint' and state['epoch']==s['best_epoch']
            model.load_state_dict(state['model_state_dict'],strict=True); del state
            assert sum(t.numel() for n,t in model.named_parameters() if not n.startswith('pretrain_head.'))==PARAMS[name]
        model.eval().requires_grad_(False)
        for subject,(a,b),rr,mats in records:
            for cond,mat in mats.items():
                old_pred=infer(name,model,gru,a,mat)
                for nm,pr in old_pred.items():
                    col=f'{nm}_{cond}'; dif=int(np.count_nonzero(pr!=rr[col].to_numpy()))
                    assert dif==0,(seed,subject,col,'historical prediction mismatches',dif)
                    agreement.append(dict(seed=seed,subject=subject,model=nm,condition=cond,epochs=len(pr),mismatches=dif))
                for nm,pr in infer(name,model,gru,b,mat).items():
                    assert len(pr)==len(b['df']) and np.isin(pr,range(5)).all()
                    b['df'][f'{nm}_{cond}']=pr
            print(f'seed {seed} {name}: {subject} verified and corrected',flush=True)
        del model,gru; torch.cuda.empty_cache()
    columns=META+[f'{name}_{cond}' for name in MODELS for cond in CONDS]
    corrected=ordered(pd.concat([r[1][1]['df'] for r in records],ignore_index=True)[columns]); assert len(corrected)==7409
    untouched=ref[ref.dataset!='EESM17'][columns].reset_index(drop=True)
    merged=ordered(pd.concat([untouched,corrected],ignore_index=True)); assert len(merged)==110083
    assert merged[merged.dataset!='EESM17'].reset_index(drop=True).equals(untouched)
    folder=out/f'seed_{seed}'; folder.mkdir(exist_ok=False)
    files={'corrected_eesm17_predictions.csv':corrected,'paired_epoch_predictions.csv':merged,'historical_prediction_agreement.csv':pd.DataFrame(agreement)}
    assert len(agreement)==135
    for n,d in files.items(): csv(folder/n,d)
    save(folder/'EVALUATION_COMPLETED.json',dict(seed=seed,protocol_sha256=R.sha(R.PROTOCOL),correction_sha256=R.sha(CORRECTION),runner_sha256=R.sha(__file__),epochs=110083,old_predictions_verified=True,unaffected_predictions_unchanged=True,files={n:R.sha(folder/n) for n in files}))

def summarize(out,p):
    from sklearn.metrics import accuracy_score,cohen_kappa_score,f1_score
    pooled=[]; people=[]; rec=[]; old_people=[]; stage=[]
    def measures(y,pred):
        f=f1_score(y,pred,labels=range(5),average=None,zero_division=0)
        return dict(accuracy=accuracy_score(y,pred),macro_f1=f.mean(),weighted_f1=f1_score(y,pred,labels=range(5),average='weighted',zero_division=0),cohen_kappa=cohen_kappa_score(y,pred,labels=range(5)),**dict(zip(METRICS[4:],f)))
    for seed in SEEDS:
        folder=out/f'seed_{seed}'; done=R.read(folder/'EVALUATION_COMPLETED.json'); R.verify_files(folder,done['files'])
        assert done['correction_sha256']==R.sha(CORRECTION) and done['protocol_sha256']==R.sha(R.PROTOCOL) and done['runner_sha256']==R.sha(__file__)
        d=ordered(pd.read_csv(folder/'paired_epoch_predictions.csv',dtype={'subject':str})); assert len(d)==110083
        orig=refs(seed,p); orig=orig[orig.dataset=='EESM17']
        for name,cond in itertools.product(MODELS,CONDS):
            col=f'{name}_{cond}'; base=dict(seed=seed,model=name,condition=cond)
            for ds,g in list(d.groupby('dataset'))+[('ALL',d)]: pooled.append(dict(**base,dataset=ds,epochs=len(g),**measures(g.true_stage,g[col])))
            for (ds,pid),g in d.groupby(['dataset','subject']): people.append(dict(**base,dataset=ds,subject=pid,epochs=len(g),**measures(g.true_stage,g[col])))
            for (ds,pid,r),g in d.groupby(['dataset','subject','recording']): rec.append(dict(**base,dataset=ds,subject=pid,recording=r,epochs=len(g),**measures(g.true_stage,g[col])))
            for pid,g in orig.groupby('subject'): old_people.append(dict(**base,subject=pid,**measures(g.true_stage,g[col])))
        print('Aggregated seed',seed,flush=True)
    u=pd.DataFrame(people); q=pd.DataFrame(pooled); rr=pd.DataFrame(rec)
    assert len(u)==7575 and len(q)==525 and len(rr)==8100
    assert np.isfinite(u[METRICS].to_numpy()).all()
    cohort=u.groupby(['seed','dataset','model','condition'])[METRICS].mean().reset_index()
    balanced=cohort.groupby(['seed','model','condition'])[METRICS].mean().reset_index()
    def mean_sd(df,keys):
        z=df.groupby(keys)[METRICS].agg(['mean','std']); z.columns=['_'.join(c) for c in z.columns]; return z.reset_index()
    ranking=mean_sd(balanced,['model','condition']); pooled_summary=mean_sd(q,['dataset','model','condition'])
    before=pd.DataFrame(old_people).groupby(['model','condition']).macro_f1.mean().rename('original_macro_f1')
    after=u[u.dataset=='EESM17'].groupby(['model','condition']).macro_f1.mean().rename('corrected_macro_f1')
    comparison=pd.concat([before,after],axis=1).reset_index(); comparison['gain_pp']=100*(comparison.corrected_macro_f1-comparison.original_macro_f1)
    w=u.pivot(index=['dataset','subject','seed'],columns=['model','condition'],values='macro_f1'); assert len(w)==505 and not w.isna().any().any()
    contrasts=[]
    for name in MODELS:
        for a,b in [('partial','raw'),('full','raw'),('partial','full')]: contrasts.append((f'{name}_{a}_vs_{b}',(name,a),(name,b)))
    for name in R.MODELS:
        for c in CONDS: contrasts.append((f'bigru_vs_{name}_{c}',('bigru',c),(name,c)))
        contrasts.append((f'proposed_vs_{name}_raw',('bigru','partial'),(name,'raw')))
    rng=np.random.default_rng(2025); B=20000; signs=np.asarray(list(itertools.product([-1,1],repeat=6)))
    stats=[]; effects=[]; by_cohort=[]; by_seed=[]; negative=[]
    for name,a,b in contrasts:
        delta=w[a]-w[b]; per=delta.groupby(level=['dataset','subject']).mean(); cm=per.groupby(level='dataset').mean(); obs=cm.mean(); boot=np.zeros(B)
        for _,g in per.groupby(level='dataset'):
            v=g.to_numpy(); boot+=v[rng.integers(0,len(v),size=(B,len(v)))].mean(axis=1)/6
        lo,hi=np.quantile(boot,[.025,.975]); null=(signs*cm.to_numpy()).mean(axis=1)
        stats.append(dict(contrast=name,equal_cohort_gain=obs,conditional_ci_low=lo,conditional_ci_high=hi,equal_participant_gain=per.mean(),improved=int((per>0).sum()),worsened=int((per<0).sum()),unchanged=int((per==0).sum()),cohorts_improved=int((cm>0).sum()),exploratory_signflip_p=np.mean(np.abs(null)>=abs(obs)-1e-12)))
        effects.extend(dict(contrast=name,dataset=ds,subject=pid,gain=g) for (ds,pid),g in per.items()); by_cohort.extend(dict(contrast=name,dataset=ds,gain=g) for ds,g in cm.items())
        sm=delta.groupby(level=['seed','dataset']).mean().groupby(level='seed').mean(); by_seed.extend(dict(contrast=name,seed=s,gain=g) for s,g in sm.items())
    for name in MODELS:
        pa=(w[name,'partial']-w[name,'raw']).groupby(level=['dataset','subject']).mean(); fu=(w[name,'full']-w[name,'raw']).groupby(level=['dataset','subject']).mean()
        for fh,ph in itertools.product((False,True),repeat=2): negative.append(dict(model=name,full_harmed=fh,partial_harmed=ph,participants=int(((fu<0)==fh).mul((pa<0)==ph).sum())))
    st=pd.DataFrame(stats); pv=st.exploratory_signflip_p.to_numpy(); order=np.argsort(pv); adj=np.empty(len(pv)); adj[order]=np.minimum(1,np.maximum.accumulate(pv[order]*(len(pv)-np.arange(len(pv))))); st['holm_adjusted_p']=adj
    tables={'external_participant_metrics.csv':u,'external_pooled_metrics.csv':q,'external_recording_metrics.csv':rr,'external_cohort_participant_metrics.csv':cohort,'external_seed_balanced_metrics.csv':balanced,'external_equal_cohort_mean_sd.csv':ranking,'external_pooled_mean_sd.csv':pooled_summary,'eesm17_before_after.csv':comparison,'external_paired_macro_f1_statistics.csv':st,'external_participant_effects.csv':pd.DataFrame(effects),'external_cohort_effects.csv':pd.DataFrame(by_cohort),'external_seed_effects.csv':pd.DataFrame(by_seed),'external_negative_transfer_paired_counts.csv':pd.DataFrame(negative)}
    for n,d in tables.items(): csv(out/n,d)
    display=['model','condition','accuracy_mean','macro_f1_mean','macro_f1_std','cohen_kappa_mean','f1_n1_mean']
    report='=== EESM17 BEFORE AND AFTER (participant mean) ===\n'+comparison.to_string(index=False)+'\n\n=== EXTERNAL EQUAL COHORT PARTICIPANT MEAN ===\n'+ranking[display].to_string(index=False)+'\n\n=== ALL POOLED EPOCHS ===\n'+pooled_summary[pooled_summary.dataset=='ALL'][display].to_string(index=False)+'\n\n=== PAIRED MACRO-F1 ===\n'+st.to_string(index=False)+'\n\n=== NEGATIVE TRANSFER ===\n'+pd.DataFrame(negative).to_string(index=False)+'\n\n=== FINAL STATUS ===\n108 recordings; 101 cohort-specific participants; 110083 epochs. All original EESM17 predictions reproduced before correction. Other cohorts retained unchanged. No retraining. Source-supported lights-off correction, exact grid not provider-confirmed. Exploratory only; other cohorts remain provisional. SleepDG backbone only. Conditional bootstrap, no covariance refitting. Separate error-region and timing refresh pending.\n'
    R.write(out/'FINAL_REPORT.txt',report)
    save(out/'PIPELINE_COMPLETED.json',dict(status='EXPLORATORY_CORRECTED_EESM17_ONLY',seeds=list(SEEDS),models=list(MODELS),recordings=108,participants=101,epochs=110083,original_protocol_sha256=R.sha(R.PROTOCOL),correction_sha256=R.sha(CORRECTION),runner_sha256=R.sha(__file__),files={n:R.sha(out/n) for n in [*tables,'FINAL_REPORT.txt']}))
    print(report,flush=True)

def main():
    a=argparse.ArgumentParser(); a.add_argument('--worker',type=int); a.add_argument('--out',type=Path); args=a.parse_args()
    if args.worker is not None: worker(args.worker,args.out); return
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    assert not any(x.strip().isdigit() for x in apps.splitlines()),'GPU compute jobs active; retry when idle'
    p,m=preflight(); print('Verified nine corrected archives and frozen covariance statistics.',flush=True)
    out=BASE/'external_clock_correction/E11_corrected_external_evaluation'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); out.mkdir(parents=True); (out/'logs').mkdir()
    print('Output:',out,flush=True)
    save(out/'RUN_IDENTITY.json',dict(original_protocol_sha256=R.sha(R.PROTOCOL),correction_sha256=R.sha(CORRECTION),runner_sha256=R.sha(__file__)))
    tasks=queue.Queue()
    for seed in SEEDS: tasks.put(seed)
    def run(gpu):
        while True:
            try: seed=tasks.get_nowait()
            except queue.Empty: return
            env=os.environ.copy(); env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            log=out/'logs'/f'seed_{seed}.log'; print(f'GPU {gpu}: seed {seed}; {log}',flush=True)
            with log.open('x') as f: subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(seed),'--out',str(out)],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
            print('Completed seed',seed,flush=True)
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(run,g) for g in range(4)]
        for f in cf.as_completed(jobs): f.result()
    summarize(out,p)

if __name__=='__main__': main()
