"""BOAS-only SleepDG backbone benchmark (not full SleepDG).
Reuses the verified E08 evaluation protocol without modifying existing results.
"""
import argparse
import concurrent.futures as cf
import fcntl
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/second_paper'
TRAIN = ROOT / 'scripts/14b_train_published_benchmarks.py'
PILOT = ROOT / 'scripts/14a_published_benchmark_pilot.py'
CAL = ROOT / 'scripts/12b_source_coral_calibration.py'
OLD = ROOT / 'scripts/12_external_evaluation.py'
TRAIN_OUT = BASE / 'published_benchmarks/full_data_L1_v1'
PRIOR_OUT = BASE / 'published_benchmarks/overnight_comparison_v1'
PRIOR_RUNNER = ROOT / 'scripts/15_overnight_benchmarks.py'
OUT = BASE / 'published_benchmarks/sleepdg_backbone_v1'
DG_REPO = ROOT / 'external_models/SleepDG'
DG_COMMIT = '01d209d4fda874933a277a88bccdca6e3835e884'
EXT = BASE / 'external_evaluation/six_cohort_five_seed_L1_partial_coral_v1'
HELD = BASE / 'boas_heldout/optimized_five_seed_L1_v1'
PROTOCOL = EXT / 'FROZEN_EXTERNAL_PROTOCOL.json'
GEOMETRY = HELD / 'test_geometry.json'
SEEDS = (7, 42, 99, 123, 2025)
MODELS = ('tiny', 'deep', 'sleepdg')
ALL_MODELS = ('cnn', 'bigru', *MODELS)
CONDS = ('raw', 'partial', 'full')
METRICS = ['accuracy','macro_f1','weighted_f1','cohen_kappa',
           'f1_wake','f1_n1','f1_n2','f1_n3','f1_rem']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(f'Refusing to overwrite different result: {path}')
        return
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(content)
    os.replace(tmp, path)


def save(path, data):
    write(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False))


def verify_files(folder, files):
    for name, digest in files.items():
        assert sha(folder / name) == digest, (folder, name)


def imp(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def dg_sources():
    commit = subprocess.check_output(['git','-C',str(DG_REPO),'rev-parse','HEAD'], text=True).strip()
    assert commit == DG_COMMIT, commit
    changes = subprocess.check_output(['git','-C',str(DG_REPO),'status','--porcelain','--untracked-files=no'], text=True).strip()
    assert not changes, 'Upstream SleepDG tracked files modified'
    return {name:sha(DG_REPO/name) for name in ('models/__init__.py','models/encoder.py','models/transformer.py')}


def training_config():
    # Existing controlled benchmark training engine. Its fallback sequence key
    # is named deep_sequence_length; both length keys are deliberately 20.
    trainer = imp(TRAIN, 'sleepdg_training_engine')
    trainer.CONFIG = dict(trainer.CONFIG, deep_sequence_length=20,
        tiny_sequence_length=20, validation_context='nonoverlapping_20_epoch_blocks_with_short_tails')
    return trainer


def training_identity(seed, config):
    return {'model':'sleepdg','seed':seed,'script_sha256':sha(__file__),
        'training_engine_sha256':sha(TRAIN),'pilot_script_sha256':sha(PILOT),
        'geometry_sha256':sha(BASE/'boas_temporal_features_L1_v1/temporal_geometry.json'),
        'calibration_sha256':sha(BASE/'boas_source_coral_calibration_v1/calibration_matrices.json'),
        'upstream_commit':DG_COMMIT,'upstream_files':dg_sources(),
        'configuration':config,'boas_test_used':False,'external_data_used':False,
        'objective':'weighted_supervised_classification_only',
        'adaptations':['6 EEG channels; 128 Hz; first convolution kernel 63 stride 8 padding 31',
        'upstream CNN, transformer and 512-dimensional projection retained',
        'short tails use sliced positional embeddings; no padded epochs',
        'no decoder, reconstruction loss or multi-source alignment loss']}


def build_model():
    import torch
    from torch import nn
    from types import SimpleNamespace
    dg_sources()
    sys.path.insert(0,str(DG_REPO))
    import models.encoder as upstream
    assert Path(upstream.__file__).resolve() == DG_REPO/'models/encoder.py'
    class SleepDGBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = upstream.Encoder(SimpleNamespace(dropout=.1))
            self.encoder.epoch_encoder.encoder[0] = nn.Conv1d(6,64,kernel_size=63,stride=8,padding=31,bias=False)
            self.classifier = nn.Linear(512,5)

        def encode(self, x):
            # Upstream squeezes singleton batches: restore N x 512 explicitly.
            return self.encoder.epoch_encoder(x).reshape(x.shape[0],512)

        def classify(self, features):
            seq = self.encoder.seq_encoder
            chunks = []
            for a in range(0,features.shape[1],20):
                f = features[:,a:a+20]
                # Original upstream forward for complete blocks; exact same
                # layers with sliced position embeddings for shorter tails.
                if f.shape[1] == 20:
                    z = seq(f)
                else:
                    z = seq.ln(seq.layers(seq.dropout(f + seq.pos_embedding[:,:f.shape[1]])))
                chunks.append(self.classifier(self.encoder.fc_mu(z)))
            return torch.cat(chunks,dim=1)

        def forward(self, x):
            b,t,c,n = x.shape
            assert c == 6 and n == 3840 and 1 <= t <= 20
            return self.classify(self.encode(x.reshape(b*t,c,n)).reshape(b,t,512))
    return SleepDGBackbone()


def train_sleepdg(seed):
    import torch
    import numpy as np
    torch.set_num_threads(2)
    trainer = training_config()
    pilot = trainer.pilot
    pilot.verify_repositories()
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    device=torch.device('cuda:0')
    assert torch.cuda.mem_get_info(0)[0]>=5*1024**3
    folder=OUT/'training'/f'seed_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'TRAINING_COMPLETED.json').exists():
        training_info('sleepdg',seed)
        print('Existing SleepDG training verified.',flush=True)
        return
    ident=training_identity(seed,trainer.CONFIG)
    pilot.set_seed(seed)
    # Separate smoke model, so testing cannot change training initialization.
    smoke=build_model().to(device).train()
    for t in (1,19,20):
        x=torch.randn(2,t,6,3840,device=device)
        o=smoke(x)
        assert o.shape==(2,t,5) and torch.isfinite(o).all()
        o.square().mean().backward()
        smoke.zero_grad(set_to_none=True)
    del smoke,x,o
    torch.cuda.empty_cache()
    pilot.set_seed(seed)
    model=build_model().to(device)
    population=pilot.load_population()
    counts=np.bincount(np.concatenate([r['y'] for r in population['train']]),minlength=5)
    assert counts.tolist()==[13836,3289,51322,3521,13559]
    weights=np.sqrt(counts.sum()/(5*counts)); weights/=weights.mean()
    weights=torch.tensor(weights,dtype=torch.float32,device=device)
    torch.cuda.reset_peak_memory_stats()
    joint=trainer.train_phase(model,'sleepdg',seed,'joint',population,weights,device,folder/'joint',ident)
    params=sum(p.numel() for p in model.parameters())
    summary={'status':'FULL_TRAINING_COMPLETED','fingerprint':ident,'model':'sleepdg','seed':seed,
        'inference_parameters':params,'total_parameters':params,'best_epoch':joint['best_epoch'],
        'joint_epochs':joint['epochs_run'],'pretraining_epochs':0,'training_seconds':joint['training_seconds'],
        'validation':joint['validation'],'checkpoint_sha256':sha(folder/'joint/best_validation_model.pt'),
        'training_epochs_per_pass':85527,'validation_epochs':17187,
        'peak_gpu_mib':torch.cuda.max_memory_allocated()/1024**2,
        'boas_test_used':False,'external_data_used':False}
    save(folder/'TRAINING_COMPLETED.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


def training_info(model, seed):
    if model != 'sleepdg':
        return imp(PRIOR_RUNNER,'prior_benchmark_runner').training_info(model,seed)
    folder=OUT/'training'/f'seed_{seed}'
    s=read(folder/'TRAINING_COMPLETED.json'); fp=s['fingerprint']
    assert s['status']=='FULL_TRAINING_COMPLETED' and s['model']==model and s['seed']==seed
    # Validate exact reused configuration without importing torch in coordinator.
    assert fp==training_identity(seed,fp['configuration'])
    assert s['boas_test_used'] is False and s['external_data_used'] is False
    assert s['training_epochs_per_pass']==85527 and s['validation_epochs']==17187
    done=read(folder/'joint/PHASE_COMPLETED.json')
    assert done['fingerprint']==fp and done['phase']=='joint'
    verify_files(folder/'joint',done['files'])
    ck=folder/'joint/best_validation_model.pt'
    assert sha(ck)==s['checkpoint_sha256']
    assert s['validation']==done['validation'] and s['best_epoch']==done['best_epoch']
    return s,ck


def current_trainers():
    """Find actual local Python training processes, not shell wrappers or grep."""
    found = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            args = (p / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if not args or not Path(args[0]).name.startswith('python'):
                continue
            if not any(Path(a).name == TRAIN.name for a in args[1:] if a):
                continue
            if (p / 'cwd').resolve() == ROOT:
                found.append(int(p.name))
        except (OSError, ValueError):
            continue
    return sorted(found)


def wait_for_existing():
    while True:
        pids = current_trainers()
        if not pids:
            break
        print('Waiting for existing training PIDs:', pids, flush=True)
        time.sleep(60)
    # Do not compete with unrelated CUDA compute jobs either.
    while True:
        apps = subprocess.check_output([
            'nvidia-smi','--query-compute-apps=pid', '--format=csv,noheader,nounits'
        ], text=True).strip()
        pids = [line.strip() for line in apps.splitlines() if line.strip().isdigit()]
        if not pids:
            break
        print('Waiting for existing GPU compute PIDs:', pids, flush=True)
        time.sleep(60)
    print('Existing training/compute processes finished.', flush=True)


def run_workers(tasks, worker_kind):
    tasks = _queue(tasks)
    def worker(gpu):
        while True:
            try:
                model, seed = tasks.get_nowait()
            except queue.Empty:
                return
            env = os.environ.copy()
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu),
                       CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2',
                       MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            log = OUT / 'logs' / f'{worker_kind}_{model}_{seed}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--train' if worker_kind == 'train' else '--evaluate']
            cmd += ['--model',model,'--seed',str(seed)]
            print(f'GPU {gpu}: starting {worker_kind} {model} seed {seed}; log={log}', flush=True)
            with log.open('a') as f:
                f.write(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} GPU {gpu} ===\n')
                f.flush()
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
            print(f'GPU {gpu}: finished {worker_kind} {model} seed {seed}', flush=True)
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, g) for g in range(4)]
        errors = []
        for future in cf.as_completed(futures):
            try:
                future.result()
            except Exception as e:
                errors.append(str(e))
        if errors:
            raise RuntimeError(f'{worker_kind} failed: {errors}; see {OUT / "logs"}')


def _queue(items):
    q = queue.Queue()
    for item in items:
        q.put(item)
    return q


def check_references():
    p = read(PROTOCOL)
    assert p['status'] == 'EXPLORATORY_ONLY' and p['scientific_certifications'] == 0
    assert p['selected_alpha'] == .5 and p['conditions'] == {'raw':0.,'partial':.5,'full':1.}
    assert p['source_covariance_partition'] == 'train' and p['source_epochs'] == 85527
    assert p['external_stage_arrays_opened_during_fit'] is False
    assert p['anphy_mask_applied'] is False
    assert p['continuity_policy'] == 'index_and_onset' and p['continuity_tolerance_seconds'] == .25
    assert sha(BASE / 'boas_source_coral_calibration_v1/calibration_matrices.json') == p['calibration_sha256']
    assert sha(BASE / 'boas_source_coral_calibration_v1/SELECTED_ALIGNMENT.json') == p['alignment_selection_sha256']
    assert len(p['records']) == 108 and sum(r['scored_epochs'] for r in p['records']) == 110084
    assert len({(r['dataset'],r['subject']) for r in p['records']}) == 101
    done = read(EXT / 'EVALUATION_COMPLETED.json')
    assert done['protocol_sha256'] == sha(PROTOCOL)
    verify_files(EXT, done['files'])
    g = read(GEOMETRY)
    assert g['status'] == 'RETROSPECTIVE_HELDOUT' and g['adaptation'] is False
    assert len(g['records']) == 17 and sum(r['epochs'] for r in g['records']) == 17045
    assert len({r['pid'] for r in g['records']}) == 15
    for seed in SEEDS:
        e = EXT / f'seed_{seed}'
        d = read(e / 'EVALUATION_COMPLETED.json')
        assert d['protocol_sha256'] == sha(PROTOCOL) and d['seed'] == seed
        verify_files(e, d['files'])
        h = HELD / f'seed_{seed}'
        d = read(h / 'EVALUATION_COMPLETED.json')
        assert d['fingerprint']['geometry_sha256'] == sha(GEOMETRY)
        assert d['fingerprint']['seed'] == seed and d['adaptation'] is False
        for model, subdir in [('cnn','boas_cnn_full_data_loss_L1_v1'),('bigru','boas_temporal_controls_L1_v1/bigru')]:
            checkpoint = BASE / subdir / f'seed_{seed}/best_validation_model.pt'
            digest = sha(checkpoint)
            assert digest == p['model_hashes'][str(seed)][model+'_sha256']
            assert digest == d['fingerprint'][model+'_sha256']
        verify_files(h, d['files'])
    return p, g


def identity(model, seed, ck):
    if model != 'sleepdg':
        return imp(PRIOR_RUNNER,'prior_benchmark_runner').identity(model,seed,ck)
    return {'model':model,'seed':seed,'checkpoint_sha256':sha(ck),
            'runner_sha256':sha(__file__),'pilot_sha256':sha(PILOT),
            'calibration_code_sha256':sha(CAL),'external_code_sha256':sha(OLD),
            'protocol_sha256':sha(PROTOCOL),'geometry_sha256':sha(GEOMETRY)}


def evaluate(model_name, seed):
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device('cuda:0')
    s, ck = training_info(model_name, seed)
    ident = identity(model_name,seed,ck)
    folder = OUT / model_name / f'seed_{seed}'
    done_path = folder / 'EVALUATION_COMPLETED.json'
    if done_path.exists():
        done = read(done_path)
        assert done['identity'] == ident
        verify_files(folder,done['files'])
        print('Previously completed evaluation verified.', flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    pilot = imp(PILOT, 'overnight_pilot')
    old = imp(OLD, 'overnight_old')
    cal = imp(CAL, 'overnight_cal')
    pilot.verify_repositories()
    pilot.set_seed(seed)
    protocol, geometry = read(PROTOCOL), read(GEOMETRY)
    records = old.scan_population(ROOT, protocol['cohorts'])
    assert records == protocol['records']
    assert model_name=='sleepdg'
    model = build_model().to(device)
    state = torch.load(ck, map_location='cpu', weights_only=True)
    assert state['fingerprint'] == s['fingerprint'] and state['phase'] == 'joint'
    assert state['epoch'] == s['best_epoch']
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    assert sum(p.numel() for name,p in model.named_parameters() if not name.startswith('pretrain_head.')) == s['inference_parameters']

    @torch.inference_mode()
    def infer(x, ix, onset, matrix=None):
        assert len(x)==len(ix)==len(onset)>0 and x.shape[1:]==(6,3840)
        assert np.all(np.diff(ix)>0) and np.isfinite(onset).all()
        cuts = (np.diff(ix)!=1) | (np.abs(np.diff(onset)-30)>.25)
        edges = np.r_[0,np.flatnonzero(cuts)+1,len(x)]
        xx = torch.from_numpy(np.ascontiguousarray(x)).to(device)
        if matrix is not None:
            xx = cal.transform(xx, np.asarray(matrix,dtype=np.float64))
        f = torch.cat([model.encode(xx[a:a+32]) for a in range(0,len(xx),32)])
        pred = np.full(len(x),-1,dtype=np.int64)
        for a,b in zip(edges[:-1],edges[1:]):
            logits = model.classify(f[a:b].unsqueeze(0))
            assert logits.shape==(1,b-a,5) and torch.isfinite(logits).all()
            pred[a:b] = logits.argmax(-1).squeeze(0).cpu().numpy()
        assert np.isin(pred,range(5)).all()
        return pred

    # Confirm inference matches the saved validation checkpoint before test use.
    # Load just validation NPZs: no train arrays or external labels needed here.
    val_geom = read(pilot.GEOMETRY)
    vy, vp = [], []
    for r in val_geom['records']:
        if r['partition'] != 'validation':
            continue
        path = ROOT/'data/processed/boas_epochs'/f"{r['recording']}.npz"
        assert path.stat().st_size == r['source_bytes'] and path.stat().st_mtime_ns == r['source_mtime_ns']
        assert sha(ROOT/r['events_path']) == r['events_sha256']
        with np.load(path,allow_pickle=False) as z:
            x,y,ix = z['X'],z['y'],z['original_indices']
        assert np.array_equal(y,r['labels']) and np.array_equal(ix,r['original_indices'])
        vp.append(infer(x,ix,np.asarray(r['onsets']))); vy.append(y)
    y,p = np.concatenate(vy),np.concatenate(vp)
    assert len(y)==17187
    vm = old.measure(y,p)
    for key in ('accuracy','macro_f1','weighted_f1','cohen_kappa'):
        assert abs(vm[key]-s['validation'][key]) <= 1e-4,(key,vm[key],s['validation'][key])
    assert abs(vm['f1_n1']-s['validation']['stage_f1']['N1'])<=1e-4
    print('Validation checkpoint metrics reproduced.',flush=True)

    def check_pair(df, ref, keys):
        cols = keys + ['true_stage','onset_seconds']
        a = df[cols].sort_values(keys).reset_index(drop=True)
        b = ref[cols].sort_values(keys).reset_index(drop=True)
        assert len(a)==len(b) and not a.duplicated(keys).any() and not b.duplicated(keys).any()
        for col in keys+['true_stage']:
            assert a[col].astype(str).equals(b[col].astype(str)), col
        assert np.allclose(a.onset_seconds,b.onset_seconds,rtol=0,atol=1e-8)

    held = []
    for r in geometry['records']:
        path=ROOT/r['file']
        assert path.stat().st_size==r['source_bytes'] and path.stat().st_mtime_ns==r['source_mtime_ns']
        assert sha(ROOT/r['event_file'])==r['event_sha256']
        with np.load(path,allow_pickle=False) as z:
            x,y,ix=z['X'],z['y'],z['original_indices']
        assert x.dtype==np.float32 and np.isfinite(x).all()
        assert np.array_equal(y,r['labels']) and np.array_equal(ix,r['indices'])
        onset=np.asarray(r['onsets'])
        held.append(pd.DataFrame({'recording':r['recording'],'pid':str(r['pid']),
            'original_index':ix,'onset_seconds':onset,'true_stage':y,'raw':infer(x,ix,onset)}))
    h=pd.concat(held,ignore_index=True)
    assert len(h)==17045
    href=pd.read_csv(HELD/f'seed_{seed}/paired_epoch_predictions.csv',dtype={'pid':str})
    check_pair(h,href,['recording','pid','original_index'])
    print('Held-out predictions paired with existing reference.',flush=True)

    ext=[]
    for i,r in enumerate(records,1):
        assert old.stamp(r['file'])==r['stamp']
        x,y,ix,onset=old.read_scored(r['file'])
        assert len(y)==r['scored_epochs']
        m=protocol['matrices'][r['dataset']][r['subject']]
        assert r['subject'] not in m['donor_participants']
        A=np.asarray(m['full_transform']); Ap=np.asarray(m['partial_transform'])
        assert np.allclose(Ap,.5*np.eye(6)+.5*A,rtol=0,atol=1e-12)
        row={'dataset':r['dataset'],'subject':r['subject'],'recording':r['name'],
             'original_index':ix,'onset_seconds':onset,'true_stage':y}
        for cond,mat in [('raw',None),('partial',Ap),('full',A)]:
            row[cond]=infer(x,ix,onset,mat)
        ext.append(pd.DataFrame(row))
        if i%5==0 or i==len(records):
            print(f'{model_name} {seed}: external {i}/{len(records)}',flush=True)
    e=pd.concat(ext,ignore_index=True)
    assert len(e)==110084
    eref=pd.read_csv(EXT/f'seed_{seed}/paired_epoch_predictions.csv',dtype={'subject':str})
    check_pair(e,eref,['dataset','subject','recording','original_index'])
    outputs={'heldout_predictions.csv':h,'external_predictions.csv':e}
    for name,df in outputs.items():
        write(folder/name,df.to_csv(index=False))
    save(done_path,{'identity':ident,'validation_reproduced':True,
         'heldout_epochs':len(h),'external_epochs':len(e),'status':'EXPLORATORY_EXTERNAL_RETROSPECTIVE_HELDOUT',
         'files':{name:sha(folder/name) for name in outputs}})
    print('Evaluation complete.',flush=True)


def summarize():
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score,cohen_kappa_score,f1_score
    pooled, people, val, complexity = [], [], [], []
    def measures(y,p):
        f = f1_score(y,p,labels=range(5),average=None,zero_division=0)
        return dict(accuracy=accuracy_score(y,p),macro_f1=f.mean(),
            weighted_f1=f1_score(y,p,labels=range(5),average='weighted',zero_division=0),
            cohen_kappa=cohen_kappa_score(y,p,labels=range(5)),
            **dict(zip(METRICS[4:],f)))
    def collect(df,seed,model,partition,cond,col):
        if partition=='heldout':
            df=df.assign(dataset='BOAS_test',subject=df.pid.astype(str))
        for ds,g in list(df.groupby('dataset'))+([('ALL',df)] if partition=='external' else []):
            pooled.append({'partition':partition,'dataset':ds,'seed':seed,'model':model,'condition':cond,
                'epochs':len(g),**measures(g.true_stage,g[col])})
        for (ds,pid),g in df.groupby(['dataset','subject']):
            people.append({'partition':partition,'dataset':ds,'subject':str(pid),'seed':seed,'model':model,
                           'condition':cond,'epochs':len(g),**measures(g.true_stage,g[col])})
    for seed in SEEDS:
        for model in MODELS:
            s,ck=training_info(model,seed)
            folder=(OUT if model=='sleepdg' else PRIOR_OUT)/model/f'seed_{seed}'
            done=read(folder/'EVALUATION_COMPLETED.json')
            assert done['identity']==identity(model,seed,ck)
            verify_files(folder,done['files'])
            h=pd.read_csv(folder/'heldout_predictions.csv',dtype={'pid':str})
            e=pd.read_csv(folder/'external_predictions.csv',dtype={'subject':str})
            collect(h,seed,model,'heldout','raw','raw')
            for cond in CONDS:
                collect(e,seed,model,'external',cond,cond)
            v=s['validation']
            val.append({'model':model,'seed':seed,**{k:v[k] for k in METRICS[:4]},
                        'f1_n1':v['stage_f1']['N1']})
            complexity.append({'model':model,'seed':seed,'parameters':s['inference_parameters'],
                'training_seconds':s['training_seconds'],'peak_gpu_mib':s['peak_gpu_mib'],
                'pretraining_epochs':s['pretraining_epochs'],'joint_epochs':s['joint_epochs']})
        h=pd.read_csv(HELD/f'seed_{seed}/paired_epoch_predictions.csv',dtype={'pid':str})
        e=pd.read_csv(EXT/f'seed_{seed}/paired_epoch_predictions.csv',dtype={'subject':str})
        for model in ('cnn','bigru'):
            collect(h,seed,model,'heldout','raw',model)
            for cond in CONDS:
                collect(e,seed,model,'external',cond,f'{model}_{cond}')
            vr=BASE/('boas_cnn_full_data_loss_L1_v1' if model=='cnn' else 'boas_temporal_controls_L1_v1/bigru')/f'seed_{seed}'
            vs=read(vr/'validation_summary.json')
            assert sha(vr/'best_validation_model.pt')==vs['checkpoint_sha256']
            v=vs['validation']
            val.append({'model':model,'seed':seed,**{k:v[k] for k in METRICS[:4]},'f1_n1':v['n1_f1']})
            complexity.append({'model':model,'seed':seed,'parameters':87909 if model=='cnn' else 170986})
    p=pd.DataFrame(pooled); u=pd.DataFrame(people); v=pd.DataFrame(val); c=pd.DataFrame(complexity)
    assert len(p)==5*5*(1+7*3) and len(u)==5*5*(15+101*3)
    assert not u.duplicated(['partition','dataset','subject','seed','model','condition']).any()
    assert np.isfinite(u[METRICS].to_numpy()).all(), 'Undefined participant metric; inspect before summary'
    ext=u[u.partition=='external']
    cohort=ext.groupby(['seed','dataset','model','condition'])[METRICS].mean().reset_index()
    balanced=cohort.groupby(['seed','model','condition'])[METRICS].mean().reset_index()
    def mean_sd(df,group,metrics):
        z=df.groupby(group)[metrics].agg(['mean','std']); z.columns=['_'.join(col) for col in z.columns]
        return z.reset_index()
    v_summary=mean_sd(v,['model'],METRICS[:4]+['f1_n1'])
    h_summary=mean_sd(p[p.partition=='heldout'],['model'],METRICS)
    h_participant=mean_sd(u[u.partition=='heldout'].groupby(['seed','model'])[METRICS].mean().reset_index(),['model'],METRICS)
    x_summary=mean_sd(balanced,['model','condition'],METRICS)
    x_pooled=mean_sd(p[p.partition=='external'],['dataset','model','condition'],METRICS)
    w=ext.pivot(index=['dataset','subject','seed'],columns=['model','condition'],values='macro_f1')
    assert len(w)==505 and not w.isna().any().any()
    contrasts=[]
    for model in ALL_MODELS:
        for cand,ref in [('partial','raw'),('full','raw'),('partial','full')]:
            contrasts.append((f'{model}_{cand}_vs_{ref}',(model,cand),(model,ref)))
    for model in MODELS:
        for cond in CONDS:
            contrasts.append((f'bigru_vs_{model}_{cond}',('bigru',cond),(model,cond)))
        contrasts.append((f'proposed_vs_{model}_raw',('bigru','partial'),(model,'raw')))
    rng=np.random.default_rng(2025); B=20000
    effects=[]; stats=[]; by_cohort=[]; by_seed=[]; negative=[]
    signs=np.asarray(list(itertools.product([-1,1],repeat=6)))
    for name,a,b in contrasts:
        delta=w[a]-w[b]
        per=delta.groupby(level=['dataset','subject']).mean()
        cm=per.groupby(level='dataset').mean(); observed=cm.mean()
        boot=np.zeros(B)
        for _,g in per.groupby(level='dataset'):
            values=g.to_numpy(); ii=rng.integers(0,len(values),size=(B,len(values)))
            boot+=values[ii].mean(axis=1)/6
        lo,hi=np.quantile(boot,[.025,.975])
        null=(signs*cm.to_numpy()).mean(axis=1)
        stats.append({'contrast':name,'equal_cohort_gain':observed,'conditional_ci_low':lo,'conditional_ci_high':hi,
            'equal_participant_gain':per.mean(),'improved':int((per>0).sum()),'worsened':int((per<0).sum()),
            'unchanged':int((per==0).sum()),'cohorts_improved':int((cm>0).sum()),
            'exploratory_signflip_p':np.mean(np.abs(null)>=abs(observed)-1e-12)})
        effects.extend({'contrast':name,'dataset':ds,'subject':pid,'gain':g} for (ds,pid),g in per.items())
        by_cohort.extend({'contrast':name,'dataset':ds,'gain':g} for ds,g in cm.items())
        sm=delta.groupby(level=['seed','dataset']).mean().groupby(level='seed').mean()
        by_seed.extend({'contrast':name,'seed':seed,'gain':g} for seed,g in sm.items())
    for model in ALL_MODELS:
        pa=(w[model,'partial']-w[model,'raw']).groupby(level=['dataset','subject']).mean()
        fu=(w[model,'full']-w[model,'raw']).groupby(level=['dataset','subject']).mean()
        for fh in (False,True):
            for ph in (False,True):
                negative.append({'model':model,'full_harmed':fh,'partial_harmed':ph,'participants':int(((fu<0)==fh).mul((pa<0)==ph).sum())})
    st=pd.DataFrame(stats); pv=st.exploratory_signflip_p.to_numpy(); order=np.argsort(pv); adjusted=np.empty(len(pv))
    adjusted[order]=np.minimum(1,np.maximum.accumulate(pv[order]*(len(pv)-np.arange(len(pv)))))
    st['holm_adjusted_p']=adjusted
    tables={'validation_individual.csv':v,'validation_mean_sd.csv':v_summary,'pooled_metrics.csv':p,
        'participant_metrics.csv':u,'heldout_mean_sd.csv':h_summary,'heldout_participant_mean_sd.csv':h_participant,
        'external_equal_cohort_mean_sd.csv':x_summary,'external_pooled_mean_sd.csv':x_pooled,
        'external_cohort_participant_metrics.csv':cohort,'external_seed_balanced_metrics.csv':balanced,
        'external_paired_macro_f1_statistics.csv':st,'external_participant_effects.csv':pd.DataFrame(effects),
        'external_cohort_effects.csv':pd.DataFrame(by_cohort),'external_seed_effects.csv':pd.DataFrame(by_seed),
        'external_negative_transfer_paired_counts.csv':pd.DataFrame(negative),'model_complexity.csv':c}
    for name,df in tables.items(): write(OUT/name,df.to_csv(index=False))
    # Compact human-readable report for the next conversation.
    display=['model','accuracy_mean','macro_f1_mean','macro_f1_std','cohen_kappa_mean','f1_n1_mean']
    report='=== VALIDATION ===\n'+v_summary[display].to_string(index=False)
    report+='\n\n=== BOAS HELD-OUT (pooled) ===\n'+h_summary[display].to_string(index=False)
    report+='\n\n=== EXTERNAL (equal cohort, participant mean) ===\n'+x_summary[['condition']+display].to_string(index=False)
    report+='\n\n=== EXTERNAL PAIRED MACRO-F1 ===\n'+st.to_string(index=False)
    report+='\n\n=== PARAMETER COUNTS ===\n'+c.groupby('model').parameters.first().to_string()
    report+='\n\n=== NEGATIVE TRANSFER ===\n'+pd.DataFrame(negative).to_string(index=False)
    report+='\n\nSleepDG-backbone: BOAS-only supervised CNN-transformer adaptation, not full SleepDG.\nEXPLORATORY external evaluation; RETROSPECTIVE held-out evaluation.\n'
    write(OUT/'FINAL_REPORT.txt',report)
    save(OUT/'PIPELINE_COMPLETED.json',{'status':'COMPLETE_EXPLORATORY_EXTERNAL_RETROSPECTIVE_HELDOUT',
        'seeds':list(SEEDS),'new_benchmark_training_runs':5,'new_benchmark_evaluations':5,
        'models_in_comparison':list(ALL_MODELS),'external_epochs':110084,'heldout_epochs':17045,
        'alpha':.5,'scientific_certifications':0,'files':{n:sha(OUT/n) for n in [*tables,'FINAL_REPORT.txt']},
        'limitations':['Adapted published architectures, not exact reproductions','Previously inspected external cohorts',
        'Unresolved external source verification; ANPHY artifact masks not applied','LOSO unlabeled target donor EEG; not zero-shot',
        'Calibration selected using BOAS synthetic shifts; common alpha applied to all architectures',
        'Conditional bootstrap on frozen predictions and shared donor matrices, no covariance refitting',
        'Training time and GPU memory only available for adapted published models in this table; not a matched inference timing benchmark',
        'SleepDG backbone only; no decoder, reconstruction or multi-source feature alignment; original method not evaluated']})
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--train',action='store_true')
    modes.add_argument('--evaluate',action='store_true')
    parser.add_argument('--model',choices=['sleepdg'])
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    if args.train or args.evaluate:
        assert args.model=='sleepdg' and args.seed is not None
        if args.train: train_sleepdg(args.seed)
        else: evaluate(args.model,args.seed)
        return
    assert args.model is None and args.seed is None
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for path in (TRAIN,PILOT,CAL,OLD,PROTOCOL,GEOMETRY,PRIOR_RUNNER): assert path.is_file(),path
        prior=read(PRIOR_OUT/'PIPELINE_COMPLETED.json')
        assert prior['status']=='COMPLETE_EXPLORATORY_EXTERNAL_RETROSPECTIVE_HELDOUT'
        verify_files(PRIOR_OUT,prior['files'])
        check_references(); dg_sources()
        wait_for_existing()
        # Existing benchmark runs remain untouched.
        for model in ('tiny','deep'):
            for seed in SEEDS: training_info(model,seed)
        tasks=[]
        for seed in (7,2025,42,123,99):
            if (OUT/'training'/f'seed_{seed}'/'TRAINING_COMPLETED.json').exists():
                training_info('sleepdg',seed)
            else: tasks.append(('sleepdg',seed))
        print('Remaining SleepDG backbone training jobs:',tasks,flush=True)
        run_workers(tasks,'train')
        for seed in SEEDS: training_info('sleepdg',seed)
        run_workers([('sleepdg',seed) for seed in SEEDS],'evaluate')
        summarize()
        print('PIPELINE COMPLETE:',OUT/'FINAL_REPORT.txt',flush=True)

if __name__=='__main__':
    main()
