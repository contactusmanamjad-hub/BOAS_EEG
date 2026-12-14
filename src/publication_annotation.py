"""Retrospective annotation-uncertainty sensitivity from verified saved metrics."""
import numpy as np
import pandas as pd


def annotation_sensitivity(metrics):
    p = metrics.loc[metrics.population.eq('strict_qc')].copy()
    keys = ['dataset','subject','seed','model','condition']
    if len(p) != 7575 or p.duplicated(keys).any():
        raise RuntimeError('Unexpected strict-QC metric grid')
    w = p.pivot(index=['dataset','subject','seed'], columns=['model','condition'], values='macro_f1').sort_index()
    if w.shape != (505,15) or not np.isfinite(w.to_numpy()).all() or not ((w>=0)&(w<=1)).all().all():
        raise RuntimeError('Invalid paired macro-F1 grid')
    if set(w.index.get_level_values('seed')) != {7,42,99,123,2025} or not w.groupby(level=['dataset','subject']).size().eq(5).all():
        raise RuntimeError('Incomplete seed coverage')
    e = p.groupby(['dataset','subject']).epochs
    if not e.nunique().eq(1).all(): raise RuntimeError('Inconsistent epoch support')
    epochs=e.first()
    rng=np.random.default_rng(2025); B=20000
    draws={ds:rng.integers(0,g.index.get_level_values('subject').nunique(),size=(B,g.index.get_level_values('subject').nunique())) for ds,g in w.groupby(level='dataset',sort=True)}
    scenarios={'strict_qc':(), 'exclude_richsleep':('RichSleep',), 'exclude_richsleep_anphy':('RichSleep','ANPHY')}
    contrasts={'partial_vs_raw':(('bigru','partial'),('bigru','raw')), 'partial_vs_full':(('bigru','partial'),('bigru','full')), 'bigru_vs_deep_partial':(('bigru','partial'),('deep_frozen','partial')), 'proposed_vs_cnn_raw':(('bigru','partial'),('cnn','raw'))}
    rows=[]; effects=[]; scores=[]
    expected={'strict_qc':(6,101,110060,55,30), 'exclude_richsleep':(5,77,80708,37,19), 'exclude_richsleep_anphy':(4,48,56515,25,13)}
    for scenario,excluded in scenarios.items():
        cohorts=[ds for ds in sorted(draws) if ds not in excluded]
        keep=w.index.get_level_values('dataset').isin(cohorts)
        sub=w.loc[keep]; people=sub.groupby(level=['dataset','subject']).mean()
        cohort_scores=people.groupby(level='dataset').mean().mean()*100
        ep=int(epochs.loc[epochs.index.get_level_values('dataset').isin(cohorts)].sum())
        raw=100*people['bigru','raw']; full=100*people['bigru','full']; partial=100*people['bigru','partial']
        fh=full<raw-1e-9; ph=partial<raw-1e-9
        observed=(len(cohorts),len(people),ep,int(fh.sum()),int(ph.sum()))
        if observed!=expected[scenario]: raise RuntimeError(f'Population or negative transfer mismatch: {scenario}: {observed}')
        row=dict(scenario=scenario,cohorts=len(cohorts),participants=len(people),epochs=ep,proposed_macro_f1_pct=cohort_scores['bigru','partial'],full_harmed=int(fh.sum()),partial_harmed=int(ph.sum()),rescued=int((fh&~ph).sum()),newly_harmed=int((~fh&ph).sum()))
        for (model,condition),score in cohort_scores.items(): scores.append(dict(scenario=scenario,model=model,condition=condition,macro_f1_pct=score))
        for label,(a,b) in contrasts.items():
            delta=(w[a]-w[b]).groupby(level=['dataset','subject']).mean().sort_index()
            values=[delta.xs(ds,level='dataset').to_numpy() for ds in cohorts]
            gain=100*np.mean([v.mean() for v in values]); boot=100*np.mean([v[draws[ds]].mean(axis=1) for ds,v in zip(cohorts,values)],axis=0)
            lo,hi=np.quantile(boot,[.025,.975]); retained=delta.loc[delta.index.get_level_values('dataset').isin(cohorts)]
            effects.append(dict(scenario=scenario,contrast=label,gain_pp=gain,conditional_ci_low_pp=lo,conditional_ci_high_pp=hi,improved=int((100*retained>1e-10).sum()),participants=len(retained),bootstrap_replicates=B,bootstrap_seed=2025,covariance_refitted=False))
            row[label+'_pp']=gain
            row[label+'_ci_low_pp']=lo; row[label+'_ci_high_pp']=hi
        rows.append(row)
    out=pd.DataFrame(rows); ef=pd.DataFrame(effects)
    check=ef.query("scenario == 'strict_qc' and contrast == 'partial_vs_raw'").iloc[0]
    if tuple(round(float(check[k]),2) for k in ['gain_pp','conditional_ci_low_pp','conditional_ci_high_pp'])!=(2.74,1.78,3.74): raise RuntimeError('Historical bootstrap mismatch')
    return out,ef,pd.DataFrame(scores)


def extend_robustness(q, metrics, src):
    summary,effects,scores=annotation_sensitivity(metrics)
    src(summary,'annotation_sensitivity_populations'); src(effects,'annotation_sensitivity_paired_effects'); src(scores,'annotation_sensitivity_model_scores')
    fields=['proposed_macro_f1_pct','partial_vs_raw_pp','partial_vs_full_pp','proposed_vs_cnn_raw_pp']
    s=summary.set_index('scenario')
    for name in ['strict_qc','exclude_richsleep']:
        if not np.allclose(q.loc[name,fields].astype(float),s.loc[name,fields].astype(float),atol=1e-6,rtol=0): raise RuntimeError(f'Historical robustness mismatch: {name}')
    q=q.copy(); q.loc['exclude_richsleep_anphy',fields]=s.loc['exclude_richsleep_anphy',fields]
    for field in ['cohorts','participants','epochs','full_harmed','partial_harmed','rescued','newly_harmed','partial_vs_raw_ci_low_pp','partial_vs_raw_ci_high_pp','partial_vs_full_ci_low_pp','partial_vs_full_ci_high_pp']:
        q[field]=s[field].reindex(q.index)
    return q
