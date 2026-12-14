"""Optional retrospective BOAS inference; never modifies primary/frozen results.
One frozen checkpoint per seed for the gap comparison; matched seed-7 source timing.
The timing population differs from historical external timing. No training or selection.
"""
from pathlib import Path
import json, os, time, gc, hashlib

RUN = Path('outputs/publication_extensions/boas_gap_timing_v1')
HOLD = Path('archive/frozen_experiments/boas_heldout/optimized_five_seed_L1_v1')
GEOM = HOLD/'test_geometry.json'
SEEDS = (7,42,99,123,2025)
MODELS = ('cnn','bigru','tiny','deep_frozen','sleepdg','deep_original')
KEYS = ['recording','pid','original_index','onset_seconds','true_stage']


def need(ok,msg):
    if not ok: raise RuntimeError(msg)


def read(p): return json.loads(Path(p).read_text())


def measure(y,p):
    from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score
    return dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=range(5),average='macro',zero_division=0),n1_f1=f1_score(y,p,labels=range(5),average=None,zero_division=0)[1],kappa=cohen_kappa_score(y,p,labels=range(5)))


def edges(ix,onset):
    import numpy as np
    return np.r_[0,np.flatnonzero((np.diff(ix)!=1)|(np.abs(np.diff(onset)-30)>.25))+1,len(ix)]


def prediction(model, nets, x, cuts, compare_gap=False):
    import numpy as np
    import torch
    with torch.inference_mode():
        if model in ('cnn','bigru'):
            c=nets[0]; f=[];l=[]
            for a in range(0,len(x),32):
                z=c.features(x[a:a+32]); f.append(z.squeeze(-1)); l.append(c.classifier(z).squeeze(-1))
            f=torch.cat(f);l=torch.cat(l)
            if model=='cnn': return l.argmax(-1).cpu().numpy()
            g=nets[1]; p=np.concatenate([g(f[a:b],l[a:b]).argmax(-1).cpu().numpy() for a,b in zip(cuts[:-1],cuts[1:])])
            if compare_gap:
                other=g(f,l).argmax(-1).cpu().numpy() if len(cuts)>2 else p.copy()
                return p,other
            return p
        m=nets[0];f=torch.cat([m.encode(x[a:a+32]) for a in range(0,len(x),32)])
        return np.concatenate([m.classify(f[a:b].unsqueeze(0)).argmax(-1).squeeze(0).cpu().numpy() for a,b in zip(cuts[:-1],cuts[1:])])


def model_paths(root,reg,model,seed):
    import boas
    from .publication_training import FOLDERS
    from .visualization import sha
    if model=='deep_original':
        folder=root/FOLDERS[model]/f'seed_{seed}'
        info=read(folder/'TRAINING_COMPLETED.json'); entry={'sha256':info['checkpoint_sha256']}; p=folder/'joint/best_validation_model.pt'
        need(read(folder/'joint/PHASE_COMPLETED.json')['files'][p.name]==entry['sha256'],'Historical DeepSleepNet checkpoint mismatch')
    else:
        entry=reg['checkpoints'][model][str(seed)];p=boas.inside(root,entry['path'])
        need(p.is_file() and p.stat().st_size==entry['bytes'],f'Missing or wrong size checkpoint: {p}')
    need(p.is_file() and sha(p)==entry['sha256'],f'Checkpoint integrity failure: {p}')
    return p,entry['sha256']


def ref_path(root,reg,model,seed):
    import boas
    from .visualization import sha
    if model in ('cnn','bigru'):
        p=root/HOLD/f'seed_{seed}/paired_epoch_predictions.csv';col=model
    elif model=='deep_frozen':
        entry=reg['experiments']['E14.6']['manifest']; base=boas.inside(root,entry['path']).parent
        p=base/f'seed_{seed}/heldout_predictions.csv';col='raw'
    else:
        folder={'tiny':'overnight_comparison_v1/tiny','deep_original':'overnight_comparison_v1/deep','sleepdg':'sleepdg_backbone_v1/sleepdg'}[model]
        p=root/'archive/frozen_experiments/published_benchmarks'/folder/f'seed_{seed}/heldout_predictions.csv';col='raw'
    pins=read(root/'configs/publication_source_inputs.json')['files'];need(sha(p)==pins[str(p.relative_to(root))],'Frozen prediction integrity failure')
    return p,col


def reference(root,reg,model,seed):
    import pandas as pd
    p,col=ref_path(root,reg,model,seed)
    return pd.read_csv(p,dtype={'recording':str,'pid':str})[KEYS+[col]].rename(columns={col:'reference'})


def compare(a,b):
    import pandas as pd
    import numpy as np
    a=a.sort_values(KEYS[:3]).reset_index(drop=True);b=b.sort_values(KEYS[:3]).reset_index(drop=True)
    need(len(a)==len(b)==17045 and not a.duplicated(KEYS[:3]).any(),'Held-out support mismatch')
    pd.testing.assert_frame_equal(a[KEYS],b[KEYS],check_dtype=False,check_exact=False,atol=1e-8,rtol=0)
    need(np.array_equal(a.aware,b.reference),'Fresh gap-aware baseline differs from frozen reference; no supplemental result certified')
    return a


def geometry(root):
    from .visualization import sha
    p=root/GEOM; digest=sha(p)
    for seed in SEEDS:
        m=read(root/HOLD/f'seed_{seed}/EVALUATION_COMPLETED.json')
        need(m['fingerprint']['geometry_sha256']==digest,'Test geometry differs from frozen evaluation')
    g=read(p);r=g['records'];need(len(r)==17 and sum(z['epochs'] for z in r)==17045 and len({z['pid'] for z in r})==15,'Held-out geometry mismatch')
    return r


def arrays(root,r):
    import numpy as np
    from .visualization import sha
    p=root/r['file'];ev=root/r['event_file'];need(p.is_file() and ev.is_file(),'Processed BOAS cache or raw event file missing')
    need(p.stat().st_size==r['source_bytes'] and p.stat().st_mtime_ns==r['source_mtime_ns'],'Historical cache identity differs: '+str(p))
    need(sha(ev)==r['event_sha256'],'Historical event checksum mismatch')
    with np.load(p,allow_pickle=False) as z: x,y,ix=z['X'],z['y'],z['original_indices']
    need(x.shape==(len(y),6,3840) and x.dtype==np.float32 and np.isfinite(x).all(),'Bad BOAS signal array')
    need(np.array_equal(y,r['labels']) and np.array_equal(ix,r['indices']),'Cache label or epoch mismatch')
    onset=np.asarray(r['onsets']);cuts=edges(ix,onset)
    need(len(cuts)-1==r['segments'],'Segment geometry mismatch')
    return x,y,ix,onset,cuts


def run(root,gpu=0):
    import boas
    import numpy as np
    import pandas as pd
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from .visualization import sha,stamp
    from .publication_training import architecture_scope
    root=Path(root).resolve();out=root/RUN
    if (out/'COMPLETED.json').is_file():
        print('Additional source experiment already exists; verifying and reusing it.',flush=True)
        return
    need(not out.exists(),'Incomplete supplemental destination; preserve it and investigate before rerun')
    need(torch.cuda.is_available() and 0<=gpu<torch.cuda.device_count(),'CUDA GPU required for matched timing')
    device=torch.device(f'cuda:{gpu}'); torch.cuda.set_device(device);torch.set_num_threads(2)
    need(torch.cuda.mem_get_info(device)[0]>=3*1024**3,'Insufficient free GPU memory')
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    _,reg=boas.load(); records=geometry(root)
    pins=read(root/'configs/publication_training_inputs.json')['files']
    def pinned(rel):
        p=root/rel;need(sha(p)==pins[str(rel)],f'Architecture source changed: {rel}');return p
    scope=architecture_scope(pinned)
    classes={'cnn':'SupervisedEEGCNN','bigru':'ResidualBiGRU','tiny':'TinySleepNetAdapted','deep_frozen':'DeepSleepNetAdapted','deep_original':'DeepSleepNetAdapted','sleepdg':'SleepDGBackbone'}
    inputs={str(GEOM):sha(root/GEOM), 'src/publication_experiments.py':sha(Path(__file__)),'src/publication_training.py':sha(root/'src/publication_training.py')}
    def load(k,seed):
        p,digest=model_paths(root,reg,k,seed);inputs[str(p.relative_to(root))]=digest
        m=scope[classes[k]]();m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model_state_dict'],strict=True);return m.eval().requires_grad_(False).to(device)
    # Check all cache identities and capture byte hashes before running inference.
    for r in records:
        x,*_=arrays(root,r);del x
        for name in (r['file'],r['event_file']): inputs[name]=sha(root/name)
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.parent/(out.name+'.incomplete_'+stamp());tmp.mkdir(exist_ok=False)
    gap=[];timing=[];timing_predictions=[]
    print('=== ADDITIONAL BOAS GAP ABLATION (five seeds) ===',flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed);nets=[load('cnn',seed),load('bigru',seed)];frames=[]
        for r in records:
            x,y,ix,onset,cuts=arrays(root,r);xx=torch.from_numpy(np.ascontiguousarray(x)).to(device)
            a,b=prediction('bigru',nets,xx,cuts,compare_gap=True)
            frames.append(pd.DataFrame(dict(recording=r['recording'],pid=str(r['pid']),original_index=ix,onset_seconds=onset,true_stage=y,aware=a,unaware=b,has_gap=len(cuts)>2)))
            del x,xx
        z=compare(pd.concat(frames,ignore_index=True),reference(root,reg,'bigru',seed));z['seed']=seed;gap.append(z)
        print(f'Seed {seed}: exact baseline replay; changed labels {(z.aware!=z.unaware).sum()}',flush=True)
        del nets;gc.collect();torch.cuda.empty_cache()
    pd.concat(gap,ignore_index=True).to_csv(tmp/'gap_predictions.csv',index=False)
    print('=== MATCHED BOAS GPU EFFICIENCY (seed 7, three repeats) ===',flush=True)
    # All models use the same source recordings, 32-epoch encoding batches, native contiguous segments,
    # no alignment, one record at a time on GPU. Model and host->device transfer excluded from time.
    # GPU->host argmax predictions and synchronization are included consistently.
    for model in MODELS:
        torch.manual_seed(7);nets=[load('cnn',7),load('bigru',7)] if model=='bigru' else [load(model,7)]
        ref=reference(root,reg,model,7)
        r=records[0];x,y,ix,onset,cuts=arrays(root,r);xx=torch.from_numpy(np.ascontiguousarray(x)).to(device);prediction(model,nets,xx,cuts);torch.cuda.synchronize(device);del xx,x
        for repeat in range(1,4):
            secs=0.;peak=0;frames=[]
            for r in records:
                x,y,ix,onset,cuts=arrays(root,r);xx=torch.from_numpy(np.ascontiguousarray(x)).to(device)
                torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device);start=time.perf_counter()
                pred=prediction(model,nets,xx,cuts);torch.cuda.synchronize(device);secs+=time.perf_counter()-start
                peak=max(peak,torch.cuda.max_memory_allocated(device));del xx,x
                frames.append(pd.DataFrame(dict(recording=r['recording'],pid=str(r['pid']),original_index=ix,onset_seconds=onset,true_stage=y,aware=pred)))
            checked=compare(pd.concat(frames,ignore_index=True),ref);checked["model"]=model;checked["repeat"]=repeat;timing_predictions.append(checked)
            timing.append(dict(model=model,seed=7,repeat=repeat,epochs=17045,seconds=secs,peak_allocated_mib=peak/1024**2,prediction_mismatches=0))
            print(f'{model} repeat {repeat}: {secs:.2f} s, zero prediction mismatches',flush=True)
        del nets;gc.collect();torch.cuda.empty_cache()
    pd.DataFrame(timing).to_csv(tmp/'timing_per_repeat.csv',index=False)
    pd.concat(timing_predictions,ignore_index=True).to_csv(tmp/'timing_predictions.csv',index=False)
    m=dict(status='BOAS_SOURCE_EXTENSIONS_V1',population='BOAS held-out; raw',device=torch.cuda.get_device_name(device),torch=str(torch.__version__),cuda=torch.version.cuda,protocol='Full 17-recording source test, fixed checkpoint; 3 repeats, seed 7; record resident on GPU, prediction transfer included; one full recording warmup; no adaptation',training=False,inputs=inputs,files={p.name:sha(p) for p in tmp.iterdir() if p.is_file()})
    (tmp/'COMPLETED.json').write_text(json.dumps(m,indent=2)+'\n');need(not out.exists(),'Supplemental run destination already exists');tmp.rename(out)
    print('Additional experiments completed:',out,flush=True)


def load_extensions(root,d,reg,record):
    """Verify a completed local run and recompute its report from saved predictions."""
    import numpy as np
    import pandas as pd
    from .visualization import sha
    out=root/RUN;manifest=out/'COMPLETED.json'
    if not manifest.is_file(): return
    m=read(record(manifest,sha(manifest)))
    need(m['status']=='BOAS_SOURCE_EXTENSIONS_V1' and m['training'] is False,'Unexpected supplemental run')
    need(set(m['files'])=={'gap_predictions.csv','timing_per_repeat.csv','timing_predictions.csv'},'Unexpected supplemental output inventory')
    # Check available source input hashes; raw arrays and checkpoints need not be present to replay results.
    for rel,digest in m['inputs'].items():
        p=(root/rel).resolve();need(p.is_relative_to(root.resolve()),'Unsafe supplemental input')
        if p.is_file(): record(p,digest)
    for name,digest in m['files'].items(): record(out/name,digest)
    a=pd.read_csv(out/'gap_predictions.csv',dtype={'recording':str,'pid':str});need(len(a)==17045*5 and set(a.seed)==set(SEEDS),'Gap seed coverage mismatch')
    rows=[]
    for seed in SEEDS:
        z=compare(a[a.seed==seed],reference(root,reg,'bigru',seed))
        need(z.aware.isin(range(5)).all() and z.unaware.isin(range(5)).all(),'Invalid gap predictions')
        # Derive the affected-recording subset from the epoch geometry, not a hand-selected outcome.
        mask={key:len(edges(r.original_index.to_numpy(),r.onset_seconds.to_numpy()))>2 for key,r in z.groupby('recording',sort=False)}
        affected=z.recording.map(mask);need(affected.equals(z.has_gap.astype(bool)),'Gap support mismatch');need((z.loc[~affected,'aware']==z.loc[~affected,'unaware']).all(),'Unexpected change in contiguous records')
        for scope,subset in [('All held-out',z),('Recordings with gaps',z[affected])]:
            need(len(subset)>0,'Empty gap subset')
            for cond in ('aware','unaware'):
                rows.append(dict(seed=seed,scope=scope,condition=cond,recordings=subset.recording.nunique(),epochs=len(subset),**measure(subset.true_stage,subset[cond])))
    g=pd.DataFrame(rows); t=pd.read_csv(out/'timing_per_repeat.csv');need(len(t)==18 and not t.duplicated(['model','repeat']).any() and set(t.model)==set(MODELS) and t.groupby('model').repeat.apply(lambda x:set(x)=={1,2,3}).all(),'Timing coverage mismatch')
    need(t.seed.eq(7).all() and t.epochs.eq(17045).all() and t.prediction_mismatches.eq(0).all() and np.isfinite(t[['seconds','peak_allocated_mib']]).all().all() and (t[['seconds','peak_allocated_mib']]>0).all().all(),'Invalid matched timing evidence')
    tp=pd.read_csv(out/'timing_predictions.csv',dtype={'recording':str,'pid':str});need(len(tp)==18*17045,'Timing prediction count mismatch')
    for model in MODELS:
        for rep in (1,2,3): compare(tp[(tp.model==model)&(tp.repeat==rep)],reference(root,reg,model,7))
    d['publication_gap_per_seed']=g;d['publication_source_timing']=t;d['publication_source_device']=m['device']
    print('Additional source replay: 5 gap seeds, 18 matched timing runs; historical external results unchanged',flush=True)


def extension_tables(d,table,src):
    import pandas as pd
    if 'publication_gap_per_seed' not in d: return
    g=d['publication_gap_per_seed'];t=d['publication_source_timing'];src(g,'boas_gap_per_seed');src(t,'boas_matched_efficiency_per_repeat')
    rows=[]
    for scope in ('All held-out','Recordings with gaps'):
        a=g[g.scope==scope];w=a.pivot(index='seed',columns='condition',values='macro_f1'); row={'Population':scope,'Recordings':int(a.recordings.iloc[0]),'Epochs':int(a.epochs.iloc[0])}
        for c in ('aware','unaware'):
            x=a[a.condition==c];row[f'{c.capitalize()} accuracy (%)']=f'{100*x.accuracy.mean():.2f} ({100*x.accuracy.std():.2f})';row[f'{c.capitalize()} macro-F1 (%)']=f'{100*x.macro_f1.mean():.2f} ({100*x.macro_f1.std():.2f})'
        delta=100*(w.aware-w.unaware);row['Aware minus unaware F1 (pp)']=f'{delta.mean():.2f} ({delta.std():.2f})';rows.append(row)
    table(pd.DataFrame(rows),'boas_gap_ablation')
    from .publication_training import NAMES
    t=t.assign(epochs_per_second=t.epochs/t.seconds);a=t.groupby('model').agg(median_seconds=('seconds','median'),min_seconds=('seconds','min'),max_seconds=('seconds','max'),median_epochs_per_second=('epochs_per_second','median'),max_peak_allocated_mib=('peak_allocated_mib','max')).loc[list(MODELS)].reset_index();a['device']=d['publication_source_device'];a['model']=a.model.map(NAMES);table(a,'boas_matched_efficiency')
