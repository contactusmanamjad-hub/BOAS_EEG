"""E14.5: BOAS train/validation-only DeepSleepNet joint-training sensitivity."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/second_paper/published_benchmarks'
ORIGINAL = BASE / 'full_data_L1_v1/deep'
OUT = BASE / 'E14_5_deep_validation_sensitivity_v1'
TRAIN = ROOT / 'scripts/14b_train_published_benchmarks.py'
SEEDS = [7, 42, 99, 123, 2025]
MODES = ['frozen_encoder', 'reduced_encoder_lr']


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def verify_phase(folder):
    d = read(folder / 'PHASE_COMPLETED.json')
    for name, digest in d['files'].items():
        assert sha(folder / name) == digest, (folder, name)
    assert 'best_validation_model.pt' in d['files']
    return d


def source_info(seed):
    f = ORIGINAL / f'seed_{seed}'
    summary = read(f / 'TRAINING_COMPLETED.json')
    identity = summary['fingerprint']
    assert summary['status'] == 'FULL_TRAINING_COMPLETED'
    assert identity['model'] == 'deep' and identity['seed'] == seed
    assert not identity['boas_test_used'] and not identity['external_data_used']
    assert sha(TRAIN) == identity['script_sha256']
    assert sha(ROOT / 'scripts/14a_published_benchmark_pilot.py') == identity['pilot_script_sha256']
    pre = verify_phase(f / 'pretrain')
    joint = verify_phase(f / 'joint')
    assert pre['fingerprint'] == joint['fingerprint'] == identity
    assert pre['phase'] == 'pretrain' and joint['phase'] == 'joint'
    assert summary['checkpoint_sha256'] == joint['files']['best_validation_model.pt']
    return f, identity, pre, joint


def worker(mode, seed):
    import numpy as np
    import torch
    spec = importlib.util.spec_from_file_location('original_deep_trainer', TRAIN)
    T = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = T
    spec.loader.exec_module(T)
    torch.set_num_threads(2)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    device = torch.device('cuda:0')
    assert torch.cuda.mem_get_info(0)[0] >= 5 * 1024**3
    f, original_identity, pre, joint = source_info(seed)
    assert T.fingerprint('deep', seed) == original_identity
    T.verify_pilots()
    assert T.CONFIG['deep_finetune_cnn_lr'] == 3e-5
    assert T.CONFIG['learning_rate'] == 3e-4
    T.CONFIG = copy.deepcopy(T.CONFIG)
    T.pilot.set_seed(seed)

    if mode == 'frozen_encoder':
        class FrozenEncoder(T.pilot.DeepSleepNetAdapted):
            def train(self, mode=True):
                super().train(mode)
                self.small.eval()
                self.large.eval()
                return self
        model = FrozenEncoder().to(device)
        for branch in (model.small, model.large):
            branch.requires_grad_(False)
            branch.eval()
        # Keep feature_dropout and all temporal regularization unchanged.
        def optimizer_for(model, model_mode, phase):
            assert model_mode == 'deep' and phase == 'joint'
            params = [p for n, p in model.named_parameters()
                      if p.requires_grad and not n.startswith('pretrain_head.')]
            assert params
            return torch.optim.AdamW(params, lr=T.CONFIG['learning_rate'],
                                     weight_decay=T.CONFIG['weight_decay'])
        T.optimizer_for = optimizer_for
    else:
        assert mode == 'reduced_encoder_lr'
        T.CONFIG['deep_finetune_cnn_lr'] = 3e-6
        model = T.pilot.DeepSleepNetAdapted().to(device)

    pre_path = f / 'pretrain/best_validation_model.pt'
    checkpoint = T.load_checkpoint(pre_path)
    assert checkpoint['fingerprint'] == original_identity
    assert checkpoint['phase'] == 'pretrain'
    assert checkpoint['epoch'] == pre['best_epoch']
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    original_encoder = {n: v.clone() for n,v in checkpoint['model_state_dict'].items()
                        if n.startswith(('small.', 'large.'))}
    del checkpoint
    if mode == 'frozen_encoder':
        model.train()
        assert not model.small.training and not model.large.training
        assert model.feature_dropout.training and model.shortcut.training
        assert all(not p.requires_grad for b in (model.small,model.large) for p in b.parameters())

    identity = {
        **T.fingerprint('deep', seed),
        'sensitivity_mode': mode,
        'sensitivity_script_sha256': sha(Path(__file__)),
        'pretrained_checkpoint_sha256': pre['files']['best_validation_model.pt'],
        'encoder_frozen': mode == 'frozen_encoder',
        'encoder_batchnorm_frozen': mode == 'frozen_encoder',
        'feature_dropout_training': True,
        'effective_encoder_lr': 0.0 if mode == 'frozen_encoder' else 3e-6,
    }
    if mode == 'frozen_encoder':
        identity['configuration'] = {**T.CONFIG, 'deep_finetune_cnn_lr': 0.0}
    folder = OUT / mode / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / 'TRAINING_COMPLETED.json'

    if summary_path.exists():
        summary = read(summary_path)
        assert summary['fingerprint'] == identity
        done = verify_phase(folder / 'joint')
        assert done['fingerprint'] == identity
        assert summary['checkpoint_sha256'] == done['files']['best_validation_model.pt']
        print(f'{mode} seed={seed}: completed checkpoint verified', flush=True)
        return

    population = T.pilot.load_population()
    assert set(population) >= {'train', 'validation'}
    assert sum(len(r['y']) for r in population['train']) == 85527
    assert sum(len(r['y']) for r in population['validation']) == 17187
    counts = np.bincount(np.concatenate([r['y'] for r in population['train']]), minlength=5)
    assert counts.tolist() == [13836,3289,51322,3521,13559]
    w = (counts.sum() / (5*counts)) ** T.CONFIG['class_weight_exponent']
    w /= w.mean()
    weights = torch.tensor(w, dtype=torch.float32, device=device)
    print(f'START {mode} seed={seed} from verified pretraining', flush=True)
    done = T.train_phase(model, 'deep', seed, 'joint', population, weights,
                         device, folder / 'joint', identity)
    if mode == 'frozen_encoder':
        for n, v in model.state_dict().items():
            if n in original_encoder:
                assert torch.equal(v.cpu(), original_encoder[n]), ('Frozen encoder changed', n)
        print('Frozen encoder parameters and buffers unchanged.', flush=True)
    assert sha(pre_path) == identity['pretrained_checkpoint_sha256']
    assert sha(f / 'joint/best_validation_model.pt') == joint['files']['best_validation_model.pt']
    summary = dict(status='FULL_TRAINING_COMPLETED', fingerprint=identity,
                   model='deep', seed=seed, sensitivity_mode=mode,
                   best_epoch=done['best_epoch'], joint_epochs=done['epochs_run'],
                   pretraining_epochs=pre['epochs_run'],
                   training_seconds=done['training_seconds'],
                   validation=done['validation'],
                   checkpoint_sha256=done['files']['best_validation_model.pt'],
                   inference_parameters=sum(p.numel() for n,p in model.named_parameters() if not n.startswith('pretrain_head.')),
                   total_parameters=sum(p.numel() for p in model.parameters()),
                   training_epochs_per_pass=85527, validation_epochs=17187,
                   frozen_encoder_verified=mode == 'frozen_encoder',
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,
                   boas_test_used=False, external_data_used=False)
    T.atomic_json(summary_path, summary)
    print(f'COMPLETE {mode} seed={seed} F1={done["validation"]["macro_f1"]:.6f}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', choices=MODES)
    p.add_argument('--seed', type=int, choices=SEEDS)
    a = p.parse_args()
    if a.worker:
        assert a.seed is not None
        worker(a.worker, a.seed)
        return
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m,s) for m in MODES for s in SEEDS]
    baseline = []
    for s in SEEDS:
        _, _, pre, joint = source_info(s)
        baseline.append(dict(configuration='original', seed=s, macro_f1=joint['validation']['macro_f1'],
                             best_epoch=joint['best_epoch'], joint_epochs=joint['epochs_run'],
                             pretrain_macro_f1=pre['validation']['macro_f1']))
    print('All original pretraining and joint checkpoint hashes verified.', flush=True)
    def run(gpu, assigned):
        for mode, seed in assigned:
            folder = OUT / mode / f'seed_{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
            with (folder / 'worker.log').open('a', encoding='utf-8') as log:
                with subprocess.Popen([sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker', mode, '--seed', str(seed)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        log.write(line); log.flush()
                        print(f'[GPU {gpu} {mode} seed={seed}] {line.rstrip()}', flush=True)
                    assert proc.wait() == 0, (gpu, mode, seed, 'worker failed')
    with ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(run,g,jobs[g::4]) for g in range(4)]
        for f in as_completed(futures):
            f.result()
    rows = baseline[:]
    for mode, seed in jobs:
        folder = OUT / mode / f'seed_{seed}'
        m = read(folder / 'TRAINING_COMPLETED.json')
        done = verify_phase(folder / 'joint')
        assert m['fingerprint'] == done['fingerprint']
        assert m['fingerprint']['sensitivity_script_sha256'] == sha(Path(__file__))
        assert m['checkpoint_sha256'] == done['files']['best_validation_model.pt']
        assert not m['boas_test_used'] and not m['external_data_used']
        if mode == 'frozen_encoder': assert m['frozen_encoder_verified']
        pre_f1 = next(r['pretrain_macro_f1'] for r in baseline if r['seed']==seed)
        rows.append(dict(configuration=mode, seed=seed, macro_f1=m['validation']['macro_f1'],
                         best_epoch=m['best_epoch'], joint_epochs=m['joint_epochs'], pretrain_macro_f1=pre_f1))
    df = pd.DataFrame(rows)
    assert len(df)==15 and df.groupby('configuration').seed.nunique().eq(5).all()
    wide = df.pivot(index='seed', columns='configuration', values='macro_f1')
    stats = df.groupby('configuration').macro_f1.agg(['mean','std']).sort_values('mean', ascending=False)
    stats['gain_vs_original_pp'] = 100*(stats['mean']-stats.loc['original','mean'])
    winner = max(['original',*MODES], key=lambda m: stats.loc[m,'mean'])
    df.to_csv(OUT/'validation_per_seed.csv',index=False)
    stats.to_csv(OUT/'validation_configuration_summary.csv')
    print('\n=== VALIDATION PER SEED ===\n'+wide.to_string())
    print('\n=== VALIDATION CONFIGURATION SUMMARY ===\n'+stats.to_string())
    result = dict(status='VALIDATION_SENSITIVITY_COMPLETE', selected_configuration=winner,
                  selection_metric='mean BOAS validation macro-F1 across five seeds; exact ties favor original, then frozen',
                  seed_count=5, additional_training_runs=10, external_data_used=False, boas_test_used=False,
                  script_sha256=sha(Path(__file__)), files={n:sha(OUT/n) for n in ['validation_per_seed.csv','validation_configuration_summary.csv']})
    (OUT/'VALIDATION_SENSITIVITY_COMPLETED.json').write_text(json.dumps(result,indent=2))
    print('\n=== FINAL STATUS ===')
    print('Selected configuration:',winner)
    print('New joint runs verified: 10/10')
    print('Original checkpoints preserved. No external or held-out test evaluation.')
    print('Output:',OUT)
    print('E14_5_COMPLETED')

if __name__=='__main__':
    main()
