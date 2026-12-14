#!/usr/bin/env python3
"""BOAS EEG: registry-backed verification and saved-prediction metric replay."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_SHA = '15522b145ab3b3aaa84eee86cc8487b4a2142079c2a01c038661351a1736508c'
REGISTRY_SHA = 'f19fb57d9c429377c27ba2062ea8bf653fe18f529553d928d9953bbca9b032be'
KEY = ['dataset', 'subject', 'recording', 'original_index']
META = KEY + ['true_stage', 'onset_seconds']
PKEY = ['population', 'seed', 'dataset', 'subject', 'model', 'condition']
METRICS = ['accuracy', 'macro_f1', 'weighted_f1', 'cohen_kappa', 'f1_wake', 'f1_n1', 'f1_n2', 'f1_n3', 'f1_rem']


def require(ok, message):
    if not ok:
        raise RuntimeError(str(message))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inside(base, name):
    # Resolve historical registry paths without editing frozen evidence.
    candidate = base / name
    old = ROOT / 'outputs/second_paper'
    archived = ROOT / 'archive/frozen_experiments'
    if candidate.is_relative_to(old):
        require(not old.is_symlink() and not archived.is_symlink(), 'Unexpected migration symlink')
        require(old.is_dir() != archived.is_dir(), 'Historical location ambiguous or missing')
        if archived.is_dir():
            candidate = archived / candidate.relative_to(old)
    for folder in ('scripts', 'tests'):
        legacy = ROOT / folder
        if candidate.is_relative_to(legacy):
            candidate = ROOT / 'archive/frozen_code' / folder / candidate.relative_to(legacy)
            break
    p = candidate.resolve()
    require(p.is_relative_to(ROOT), f'Path outside project: {name}')
    return p


def load():
    c = ROOT / 'configs/experiment.json'
    r = ROOT / 'configs/artifact_registry.json'
    require(sha(c) == CONFIG_SHA, 'Experiment configuration changed')
    require(sha(r) == REGISTRY_SHA, 'Artifact registry changed')
    return read(c), read(r)


def verify(c, r):
    checked = {}

    def check(p, expected, size=None):
        require(p.is_file(), f'Missing: {p}')
        if size is not None:
            require(p.stat().st_size == size, f'Size mismatch: {p}')
        if p not in checked:
            checked[p] = sha(p)
        require(checked[p] == expected, f'Hash mismatch: {p}')

    def identity(entry):
        p = inside(ROOT, entry['path'])
        check(p, entry['sha256'], entry['bytes'])
        return p

    def manifest(p):
        m = read(p)
        for name, digest in m['files'].items():
            child = inside(p.parent, name)
            check(child, digest)
            if child.name in {'EVALUATION_COMPLETED.json', 'COMPLETED.json'}:
                manifest(child)
        return m

    identity(r['baseline'])
    for name, digest in r['original_source_hashes'].items():
        check(inside(ROOT, name), digest)
    print('Original source identities:', len(r['original_source_hashes']), 'verified', flush=True)
    for name, entry in r['experiments'].items():
        p = identity(entry['manifest'])
        m = manifest(p)
        require(m['status'] == entry['status'], f'Status mismatch: {name}')
        require(len(m['files']) == entry['verified_files'], f'File count mismatch: {name}')
        if name == 'E15.3c':
            for filename, digest in m['source_files'].items():
                check(inside(ROOT, filename), digest)
        print(name, '| manifest and listed files verified', flush=True)
    for entry in r['protocols'].values():
        identity(entry)
    require(set(r['checkpoints']) == set(c['models']), 'Model registry mismatch')
    for model, entries in r['checkpoints'].items():
        require(set(entries) == set(map(str, c['seeds'])), f'Seed mismatch: {model}')
        for entry in entries.values():
            identity(entry)
        print(model, '| selected checkpoints verified:', len(entries), flush=True)
    for name, entry in r['supplementary_analyses'].items():
        for item in entry['files']:
            identity(item)
        print(name, '| registered fingerprints verified', flush=True)
    print('Unique verified files:', len(checked), flush=True)
    return len(checked)


def measure(y, p):
    import numpy as np
    require(np.isin(y, range(5)).all() and np.isin(p, range(5)).all(), 'Invalid stage code')
    mat = np.bincount(5*y.astype(int) + p.astype(int), minlength=25).reshape(5,5)
    support, predicted, tp = mat.sum(1), mat.sum(0), mat.diagonal()
    n = mat.sum()
    require(n > 0, 'Empty participant')
    f = np.divide(2*tp, support+predicted, out=np.zeros(5), where=(support+predicted)>0)
    acc = tp.sum()/n
    chance = support.astype(float) @ predicted / float(n)**2
    kappa = (acc-chance)/(1-chance) if chance != 1 else np.nan
    return dict(zip(METRICS, [acc, f.mean(), f @ support/n, kappa, *f]))


def replay(c, r):
    import numpy as np
    import pandas as pd
    e13 = inside(ROOT, r['experiments']['E13']['directory'])
    e146 = inside(ROOT, r['experiments']['E14.6']['directory'])
    models = list(c['models'])
    populations = {'clock_only':c['external_evaluation']['clock_only_epochs'], 'strict_qc':c['external_evaluation']['strict_qc_epochs']}
    conditions = ['raw','partial','full']

    def ordered(path):
        d = pd.read_csv(path, dtype={'subject':str}).sort_values(KEY).reset_index(drop=True)
        require(not d.duplicated(KEY).any(), f'Duplicate epoch: {path}')
        return d

    def pair(a,b):
        pd.testing.assert_frame_equal(a[KEY+['true_stage']], b[KEY+['true_stage']], check_dtype=False)
        require(np.allclose(a.onset_seconds,b.onset_seconds,rtol=0,atol=1e-8), 'Epoch onset mismatch')

    rows = []
    for pop,n in populations.items():
        g = ordered(e13/f'{pop}_geometry.csv')
        require(len(g)==n and g.groupby(KEY[:2]).ngroups==101 and g.groupby(KEY[:3]).ngroups==108, f'Geometry mismatch: {pop}')
        require(set(g.dataset)==set(c['external_datasets']), 'Cohort mismatch')
        for seed in c['seeds']:
            d = ordered(e13/f'seed_{seed}/{pop}_paired_epoch_predictions.csv')
            b = ordered(e146/f'seed_{seed}/{pop}_predictions.csv')
            pair(d,g); pair(b,g)
            for cond in conditions:
                d[f'deep_frozen_{cond}'] = b[cond].to_numpy()
            for (ds,subject), z in d.groupby(KEY[:2]):
                y = z.true_stage.to_numpy()
                for model in models:
                    for cond in conditions:
                        p = z[f'{model}_{cond}'].to_numpy()
                        rows.append(dict(population=pop,seed=seed,dataset=ds,subject=subject,model=model,condition=cond,epochs=len(y),**measure(y,p)))
            print(pop, '| seed',seed,'|',n,'paired epochs replayed',flush=True)
    new = pd.DataFrame(rows)
    old = pd.concat([pd.read_csv(e13/'external_participant_metrics.csv',dtype={'subject':str}),pd.read_csv(e146/'selected_external_participant_metrics.csv',dtype={'subject':str})],ignore_index=True)
    old = old[old.model.isin(models)]
    cols = PKEY+['epochs']+METRICS
    # Compare all metrics, not just the headline mean.
    a = new[cols].sort_values(PKEY).reset_index(drop=True)
    b = old[cols].sort_values(PKEY).reset_index(drop=True)
    require(len(a)==len(b)==15150 and not a.duplicated(PKEY).any(), 'Participant row count mismatch')
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=0,atol=1e-10)
    cohort = new.groupby(['population','seed','dataset','model','condition'])[METRICS].mean().reset_index()
    balanced = cohort.groupby(['population','seed','model','condition'])[METRICS].mean().reset_index()
    summary = balanced.groupby(['population','model','condition'])[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(x) for x in summary.columns]
    summary = summary.reset_index()
    ref = pd.read_csv(e146/'all_models_external_summary.csv')
    ref = ref[ref.model.isin(models)]
    sk = ['population','model','condition']
    pd.testing.assert_frame_equal(summary.sort_values(sk).reset_index(drop=True),ref[summary.columns].sort_values(sk).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=0,atol=1e-10)
    out = ROOT/'outputs/reproduction'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True, exist_ok=False)
    tables = {'participant_metrics.csv':new,'cohort_seed_metrics.csv':cohort,'equal_cohort_seed_metrics.csv':balanced,'external_summary.csv':summary}
    for name,frame in tables.items():
        frame.to_csv(out/name,index=False)
    report = dict(status='SAVED_PREDICTION_METRICS_REPRODUCED',config_sha256=CONFIG_SHA,registry_sha256=REGISTRY_SHA,runner_sha256=sha(Path(__file__)),participant_metric_rows=len(new),summary_rows=len(summary),populations=populations,training=False,inference=False,files={name:sha(out/name) for name in tables})
    (out/'REPLAY_COMPLETED.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('\n=== STRICT QC PRIMARY COMPARISON ===')
    display = summary[summary.population=='strict_qc'][['model','condition','accuracy_mean','macro_f1_mean','macro_f1_std']].sort_values('macro_f1_mean',ascending=False)
    print(display.to_string(index=False))
    print('Participant metric rows matched:',len(new))
    print('Summary rows matched:',len(summary))
    print('Replay output:',out)
    print('E17_3_SAVED_PREDICTION_REPLAY_COMPLETED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['status','verify','replay'])
    args = parser.parse_args()
    c,r = load()
    print('Project:',c['project'])
    print('Primary population:',c['external_evaluation']['primary_reported_population'])
    print('Models:',', '.join(c['models']))
    print('Seeds:',c['seeds'])
    if args.command == 'status':
        print('Configuration and registry SHA-256 verified; artifacts not yet checked.')
        return
    print('\n=== REGISTERED ARTIFACT VERIFICATION ===')
    verify(c,r)
    print('REGISTERED_ARTIFACTS_VERIFIED')
    if args.command == 'replay':
        print('\n=== SAVED PREDICTION METRIC REPLAY ===')
        replay(c,r)
    print('No training or inference performed; historical files unchanged.')


if __name__ == '__main__':
    main()
