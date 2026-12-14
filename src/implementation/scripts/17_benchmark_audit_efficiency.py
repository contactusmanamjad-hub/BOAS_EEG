"""E10: audit frozen published-model training and measure matched inference cost.
Run from the BOAS project with exactly one visible, otherwise idle GPU.
No training or changes to existing experiments. Timing is seed 7 only.
"""
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/second_paper'
RUNNER = ROOT / 'scripts/16_sleepdg_backbone_benchmark.py'
SEED = 7
REPEATS = 3
BATCH = 32
MODELS = ('cnn', 'bigru', 'tiny', 'deep', 'sleepdg')
CONDS = ('raw', 'partial', 'full')
PARAMS = dict(cnn=87909, bigru=170986, tiny=1493509, deep=22182661, sleepdg=3428869)


def imp(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_json(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def audit(runner, out):
    rows = []
    for model in ('tiny', 'deep', 'sleepdg'):
        for seed in runner.SEEDS:
            summary, checkpoint = runner.training_info(model, seed)
            fp = summary['fingerprint']
            cfg = fp['configuration']
            folder = checkpoint.parent.parent
            for phase in (('pretrain', 'joint') if model == 'deep' else ('joint',)):
                phase_dir = folder / phase
                done = runner.read(phase_dir / 'PHASE_COMPLETED.json')
                runner.verify_files(phase_dir, done['files'])
                h = pd.read_csv(phase_dir / 'training_history.csv')
                n = len(h)
                assert n == done['epochs_run'] and n > 0
                assert h.epoch.tolist() == list(range(1, n+1))
                assert h.training_epochs_seen.eq(85527).all(), (model, seed, phase)
                for col in ('training_loss', 'training_accuracy', 'validation_macro_f1', 'validation_accuracy', 'epoch_seconds'):
                    assert np.isfinite(h[col]).all(), (model, seed, phase, col)
                best = int(done['best_epoch'])
                score = float(done['validation']['macro_f1'])
                assert 1 <= best <= n
                assert np.isclose(h.loc[h.epoch == best, 'validation_macro_f1'].iloc[0], score, atol=1e-10, rtol=0)
                assert np.isclose(h.validation_macro_f1.max(), score, atol=1e-10, rtol=0)
                limit = int(cfg['pretraining_max_epochs' if phase == 'pretrain' else 'joint_max_epochs'])
                patience = int(cfg['pretraining_patience' if phase == 'pretrain' else 'joint_patience'])
                stale = int(h.stale_epochs.iloc[-1])
                assert n <= limit
                stop = 'epoch_cap' if n == limit else 'early_stopping' if stale >= patience else 'unexpected_stop'
                assert stop != 'unexpected_stop', (model, seed, phase, n, stale)
                late = best >= max(1, n-4)
                # Screening flags, not formal convergence tests.
                flag = 'REVIEW_CAP_LATE_BEST' if stop == 'epoch_cap' and late else 'REVIEW_CAP' if stop == 'epoch_cap' else 'EARLY_STOPPED'
                rows.append(dict(model=model, seed=seed, phase=phase, epochs=n, max_epochs=limit,
                    best_epoch=best, first_val_f1=float(h.validation_macro_f1.iloc[0]), best_val_f1=score,
                    final_val_f1=float(h.validation_macro_f1.iloc[-1]), best_n1_f1=float(h.loc[h.epoch==best, 'validation_n1_f1'].iloc[0]),
                    first_train_loss=float(h.training_loss.iloc[0]), final_train_loss=float(h.training_loss.iloc[-1]),
                    last5_val_range=float(h.validation_macro_f1.tail(5).max()-h.validation_macro_f1.tail(5).min()),
                    last_stale=stale, stop_reason=stop, review_flag=flag,
                    optimizer_steps=int(h.optimizer_steps.sum()), training_epoch_exposures=int(h.training_epochs_seen.sum()),
                    phase_hours=float(done['training_seconds']/3600), final_learning_rates=str(h.learning_rates.iloc[-1]),
                    checkpoint_sha256=runner.sha(phase_dir/'best_validation_model.pt')))
                print(f'AUDIT {model} {seed} {phase}: best={score:.4f}, epoch={best}/{n}, {flag}', flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == 20
    df.to_csv(out/'training_convergence_audit.csv', index=False)
    joint = df[df.phase=='joint']
    print('\n=== TRAINING CONVERGENCE AUDIT (joint phases) ===', flush=True)
    print(joint[['model','seed','epochs','best_epoch','first_val_f1','best_val_f1','final_val_f1','review_flag','phase_hours']].to_string(index=False), flush=True)
    print('\n=== STOP REASON COUNTS ===', flush=True)
    print(df.groupby(['model','phase','stop_reason']).size().to_string(), flush=True)
    return df


def measure(runner, protocol, out):
    # Check for other CUDA compute users before starting CUDA.
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'], text=True)
    assert not any(line.strip().isdigit() for line in apps.splitlines()), 'Other GPU compute jobs are running; retry when idle.'
    import torch
    from torch import nn
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    device = torch.device('cuda:0')
    props = torch.cuda.get_device_properties(0)
    assert torch.cuda.mem_get_info(0)[0] >= 5*1024**3
    pilot = imp(runner.PILOT, 'e10_pilot')
    old = imp(runner.OLD, 'e10_old')
    cal = imp(runner.CAL, 'e10_cal')
    pilot.set_seed(SEED)

    # Fixed, outcome-independent sample: first recording by filename per cohort.
    records = []
    for ds in sorted({r['dataset'] for r in protocol['records']}):
        r = min((r for r in protocol['records'] if r['dataset']==ds), key=lambda r:r['name'])
        assert old.stamp(r['file']) == r['stamp']
        x,y,ix,onset = old.read_scored(r['file'])
        assert x.shape == (len(y),6,3840) and len(y)==r['scored_epochs']
        assert np.isfinite(x).all() and np.isfinite(onset).all() and np.all(np.diff(ix)>0)
        edges = np.r_[0,np.flatnonzero((np.diff(ix)!=1)|(np.abs(np.diff(onset)-30)>.25))+1,len(y)]
        ranges = list(zip(edges[:-1],edges[1:]))
        m = protocol['matrices'][ds][r['subject']]
        assert r['subject'] not in m['donor_participants']
        A = np.asarray(m['full_transform'], dtype=np.float64)
        Ap = np.asarray(m['partial_transform'], dtype=np.float64)
        assert np.allclose(Ap,.5*np.eye(6)+.5*A,rtol=0,atol=1e-12)
        records.append(dict(dataset=ds, subject=r['subject'], recording=r['name'], x=np.ascontiguousarray(x), y=y, ix=ix, onset=onset, ranges=ranges, matrices={'raw':None,'partial':Ap,'full':A}))
    assert len(records)==6
    n_epochs=sum(len(r['y']) for r in records)
    sample=pd.DataFrame([{k:r[k] for k in ('dataset','subject','recording')}|{'epochs':len(r['y']),'segments':len(r['ranges'])} for r in records])
    sample.to_csv(out/'timing_recordings.csv', index=False)
    print('\n=== FIXED TIMING RECORDINGS ===\n'+sample.to_string(index=False),flush=True)
    env=dict(gpu=props.name, gpu_total_mib=props.total_memory/1024**2, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), python=sys.version, seed=SEED, repeats=REPEATS, cnn_batch=BATCH, precision='FP32 neural inference; existing FP64 CORAL transform', selection='first recording by frozen filename per cohort', timing_scope='in-memory preprocessed EEG to host predictions; includes H2D, transform, CNN, temporal head, D2H; excludes file IO, preprocessing, donor covariance estimation, checkpoint load and warmup', memory_scope='peak PyTorch allocated/reserved bytes during timed pass, including resident inference model', synchronization='CUDA synchronize before/after each recording', warmup='one recording per condition per architecture', gpu_driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip().splitlines()[0])
    write_json(out/'timing_environment.json',env)

    @torch.inference_mode()
    def predict(name, model, gru, r, condition):
        xx=torch.from_numpy(r['x']).to(device)
        mat=r['matrices'][condition]
        if mat is not None:
            xx=cal.transform(xx,mat)
        if name in ('cnn','bigru'):
            features=[]; logits=[]
            for a in range(0,len(xx),BATCH):
                f=model.features(xx[a:a+BATCH]); l=model.classifier(f)
                if name=='bigru': features.append(f.squeeze(-1))
                logits.append(l.squeeze(-1))
            l=torch.cat(logits)
            if name=='cnn': return l.argmax(-1).cpu().numpy()
            f=torch.cat(features)
            pred=np.empty(len(xx),dtype=np.int64)
            for a,b in r['ranges']:
                pred[a:b]=gru(f[a:b],l[a:b]).argmax(-1).cpu().numpy()
            return pred
        f=torch.cat([model.encode(xx[a:a+BATCH]) for a in range(0,len(xx),BATCH)])
        pred=np.empty(len(xx),dtype=np.int64)
        for a,b in r['ranges']:
            z=model.classify(f[a:b].unsqueeze(0))
            pred[a:b]=z.argmax(-1).squeeze(0).cpu().numpy()
        return pred

    timings=[]; agreement=[]; record_times=[]
    for name in MODELS:
        gru=None
        if name in ('cnn','bigru'):
            model, gru, _, _, _=cal.load_models(SEED,device)
            if name=='cnn': del gru; gru=None
            ref_folder=runner.EXT/f'seed_{SEED}'
            ref= pd.read_csv(ref_folder/'paired_epoch_predictions.csv',dtype={'subject':str})
        else:
            s,ck=runner.training_info(name,SEED)
            model=(pilot.TinySleepNetAdapted() if name=='tiny' else pilot.DeepSleepNetAdapted() if name=='deep' else runner.build_model()).to(device)
            state=torch.load(ck,map_location='cpu',weights_only=True)
            assert state['fingerprint']==s['fingerprint'] and state['epoch']==s['best_epoch']
            model.load_state_dict(state['model_state_dict'],strict=True)
            del state
            if name=='deep': model.pretrain_head=nn.Identity()  # unused during inference
            ref_folder=(runner.OUT if name=='sleepdg' else runner.PRIOR_OUT)/name/f'seed_{SEED}'
            done=runner.read(ref_folder/'EVALUATION_COMPLETED.json')
            assert done['identity']==runner.identity(name,SEED,ck)
            runner.verify_files(ref_folder,done['files'])
            ref=pd.read_csv(ref_folder/'external_predictions.csv',dtype={'subject':str})
        model.eval().requires_grad_(False)
        if gru is not None: gru.eval().requires_grad_(False)
        params=sum(p.numel() for p in model.parameters())+(sum(p.numel() for p in gru.parameters()) if gru is not None else 0)
        assert params==PARAMS[name], (name,params)
        gc.collect(); torch.cuda.empty_cache()
        expected={}
        for r in records:
            g=ref[(ref.dataset==r['dataset'])&(ref.subject==r['subject'])&(ref.recording==r['recording'])].sort_values('original_index')
            assert np.array_equal(g.original_index.to_numpy(),r['ix']) and np.array_equal(g.true_stage.to_numpy(),r['y'])
            assert np.allclose(g.onset_seconds.to_numpy(),r['onset'],rtol=0,atol=1e-8)
            for cond in CONDS:
                col=f'{name}_{cond}' if name in ('cnn','bigru') else cond
                expected[(r['dataset'],cond)]=g[col].to_numpy()
        for cond in CONDS:
            p=predict(name,model,gru,records[0],cond)
            assert p.shape==(len(records[0]['y']),) and np.isin(p,range(5)).all()
        torch.cuda.synchronize()
        for rep in range(REPEATS):
            order=CONDS[rep%len(CONDS):]+CONDS[:rep%len(CONDS)]
            for cond in order:
                torch.cuda.reset_peak_memory_stats(0)
                start_mem=torch.cuda.memory_allocated(0)
                total=0.; mismatches=0
                for r in records:
                    torch.cuda.synchronize(); t=time.perf_counter()
                    p=predict(name,model,gru,r,cond)
                    torch.cuda.synchronize(); elapsed=time.perf_counter()-t
                    total+=elapsed
                    assert p.shape==(len(r['y']),) and np.isin(p,range(5)).all()
                    mismatch=int(np.count_nonzero(p!=expected[(r['dataset'],cond)]))
                    mismatches+=mismatch
                    record_times.append(dict(model=name,condition=cond,repeat=rep+1,dataset=r['dataset'],recording=r['recording'],epochs=len(p),seconds=elapsed))
                    agreement.append(dict(model=name,condition=cond,repeat=rep+1,dataset=r['dataset'],epochs=len(p),mismatches=mismatch))
                row=dict(model=name,condition=cond,repeat=rep+1,seed=SEED,parameters=params,epochs=n_epochs,seconds=total,epochs_per_second=n_epochs/total,ms_per_epoch=1000*total/n_epochs,baseline_allocated_mib=start_mem/1024**2,peak_allocated_mib=torch.cuda.max_memory_allocated(0)/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved(0)/1024**2,prediction_mismatches=mismatches)
                timings.append(row)
                print(f'TIMING {name} {cond} repeat={rep+1}: {total:.3f}s, {n_epochs/total:.1f} epochs/s, peak={row["peak_allocated_mib"]:.1f} MiB, prediction differences={mismatches}',flush=True)
        del model,gru,ref,expected
        gc.collect(); torch.cuda.empty_cache()
        pd.DataFrame(timings).to_csv(out/'timing_trials.csv',index=False)
        pd.DataFrame(record_times).to_csv(out/'timing_per_recording.csv',index=False)
        pd.DataFrame(agreement).to_csv(out/'timing_prediction_agreement.csv',index=False)
    t=pd.DataFrame(timings)
    assert len(t)==len(MODELS)*len(CONDS)*REPEATS
    summary=t.groupby(['model','condition'],as_index=False).agg(parameters=('parameters','first'),epochs=('epochs','first'),median_seconds=('seconds','median'),min_seconds=('seconds','min'),max_seconds=('seconds','max'),median_epochs_per_second=('epochs_per_second','median'),median_ms_per_epoch=('ms_per_epoch','median'),max_peak_allocated_mib=('peak_allocated_mib','max'),max_peak_reserved_mib=('peak_reserved_mib','max'),prediction_mismatches=('prediction_mismatches','sum'))
    summary.to_csv(out/'inference_efficiency_summary.csv',index=False)
    return summary, env


def main():
    out=BASE/'published_benchmarks/E10_audit_efficiency'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    print('E10 output:',out,flush=True)
    runner=imp(RUNNER,'e10_runner')
    done=runner.read(runner.OUT/'PIPELINE_COMPLETED.json')
    runner.verify_files(runner.OUT,done['files'])
    protocol,_=runner.check_references()
    a=audit(runner,out)
    s,env=measure(runner,protocol,out)
    report='=== TRAINING AUDIT ===\n'+a[['model','seed','phase','epochs','best_epoch','first_val_f1','best_val_f1','final_val_f1','review_flag','phase_hours']].to_string(index=False)
    report+='\n\n=== MATCHED INFERENCE EFFICIENCY ===\n'+s.to_string(index=False,float_format=lambda x:f'{x:.4f}')
    report+='\n\n=== LIMITATIONS ===\nEpoch-cap and early-stopping flags are descriptive, not proof of convergence or optimal tuning. Timing is seed 7, six fixed external recordings, three repeats, one GPU, offline context, no disk IO/preprocessing or covariance fitting. Different architectures have different temporal contexts. Nonzero prediction differences require review before interpreting timing as exact reproduction. Training durations are historical and not matched inference timings. No retraining or new performance evaluation. External data remain exploratory.\n'
    report+='\nGPU: '+env['gpu']+'\nOutput: '+str(out)+'\n'
    (out/'FINAL_REPORT.txt').write_text(report)
    write_json(out/'E10_COMPLETED.json',dict(status='COMPLETE',script_sha256=runner.sha(__file__),source_protocol_sha256=runner.sha(runner.PROTOCOL),training_phases=len(a),timing_trials=len(MODELS)*len(CONDS)*REPEATS,seed=SEED,files={p.name:runner.sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print('\n'+report,flush=True)
    print('E10 COMPLETE:',out/'FINAL_REPORT.txt',flush=True)


if __name__=='__main__':
    main()
