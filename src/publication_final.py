"""Final publication reporting: principal paired effects and supplemental experiment replay."""
from pathlib import Path

CONTRASTS = [
    ('bigru_partial_vs_raw','BiGRU partial vs. raw','bigru','partial','bigru','raw'),
    ('bigru_partial_vs_full','BiGRU partial vs. full','bigru','partial','bigru','full'),
    ('cnn_partial_vs_raw','CNN partial vs. raw','cnn','partial','cnn','raw'),
    ('bigru_vs_cnn_partial','BiGRU vs. CNN (partial)','bigru','partial','cnn','partial'),
    ('proposed_vs_cnn_raw','BiGRU partial vs. CNN raw','bigru','partial','cnn','raw'),
    ('bigru_vs_tiny_partial','BiGRU vs. TinySleepNet (partial)','bigru','partial','tiny','partial'),
    ('bigru_vs_sleepdg_partial','BiGRU vs. SleepDG (partial)','bigru','partial','sleepdg','partial'),
    ('bigru_matched_vs_frozen','BiGRU vs. selected DeepSleepNet (partial)','bigru','partial','deep_frozen','partial'),
]


def principal_effects(d, table, src):
    import numpy as np
    import pandas as pd
    from .visualization import need, zero_safe
    p=d['participant_metrics.csv'].query("population == 'strict_qc'")
    q=p.groupby(['dataset','subject','model','condition']).macro_f1.mean().unstack(['model','condition'])
    need(len(q)==101 and q.notna().all().all(),'Incomplete paired population')
    h=d['paired_macro_f1_statistics.csv'].query("population == 'strict_qc'")
    s=d['paired_effects.csv']
    rows=[]
    for key,label,m,c,m0,c0 in CONTRASTS:
        selected=m0=='deep_frozen'
        source=s[(s.comparison==key)&(s.condition=='partial')] if selected else h[h.contrast==key]
        need(len(source)==1,f'Nonunique principal contrast: {key}')
        r=source.iloc[0]
        delta=100*(q[m,c]-q[m0,c0]);cohort=delta.groupby(level='dataset').mean()
        gain=float(r['gain_pp' if selected else 'equal_cohort_gain_pp'])
        need(np.isclose(cohort.mean(),gain,atol=1e-8,rtol=0),f'Paired gain mismatch: {key}')
        # Archived count convention uses numerical tolerance in percentage points.
        nplus=int((delta>1e-10).sum()); nminus=int((delta< -1e-10).sum()); neq=len(delta)-nplus-nminus
        need(nplus==r.improved and int((cohort>1e-10).sum())==r.cohorts_improved,f'Paired count mismatch: {key}')
        if not selected: need(nminus==r.worsened and neq==r.unchanged,'Historical count mismatch')
        lo=float(r.conditional_ci_low_pp); hi=float(r.conditional_ci_high_pp)
        need(np.isfinite([gain,lo,hi]).all() and lo<=hi,'Invalid archived interval')
        rows.append(dict(contrast=key,label=label,gain_pp=gain,conditional_ci_low_pp=lo,conditional_ci_high_pp=hi,improved=nplus,worsened=nminus,unchanged=neq,participants=len(delta),cohorts_improved=int(r.cohorts_improved),statistical_source='E14.6 selected checkpoint; no adjusted test' if selected else 'E14.1 historical family (non-DeepSleepNet contrast)',historical_holm_p=None if selected else float(r.holm_adjusted_p)))
    a=pd.DataFrame(rows);src(a,'principal_paired_effects_full_precision')
    t=pd.DataFrame({'Contrast':a.label,'Gain (pp)':a.gain_pp.map(lambda v:zero_safe(v,2)),'Conditional 95% CI (pp)':[f'[{zero_safe(l,2)}, {zero_safe(h,2)}]' for l,h in zip(a.conditional_ci_low_pp,a.conditional_ci_high_pp)],'Improved':[f'{n}/{total}' for n,total in zip(a.improved,a.participants)]})
    table(t,'principal_paired_effects')


def manuscript_inventory(out, captions):
    """Output map for the current paper; does not overwrite a user's Overleaf sources."""
    tables={'1':'dataset_inventory','2':'boas_partition_inventory','3':'model_training_configuration','4':'boas_heldout_selected_comparison','5':'external_performance','6':'principal_paired_effects','S1':'cohort_performance','S2':'stage_f1','S3':'participant_negative_transfer','S4':'proposed_robustness_scenarios','S5':'isruc_human_agreement','S6':'boas_heldout_stage_f1','S7':'source_alignment_calibration','S8':'boas_temporal_control_ablation'}
    figures=['study_methodology','proposed_architecture','overall_performance','cohort_generalization','participant_analysis','stage_classification']
    supp=['boas_heldout_performance','deep_validation_training_history','robustness_sensitivity','cohen_kappa_analysis','participant_stage_heatmap','cohort_heterogeneity','covariance_heterogeneity','spectral_heterogeneity','isruc_scorer_agreement','computational_efficiency']
    if (out/'tables/boas_gap_ablation.csv').exists(): tables['S9']='boas_gap_ablation'
    if (out/'tables/boas_matched_efficiency.csv').exists(): tables['S10']='boas_matched_efficiency'
    tables['S11']='cohort_bootstrap_sensitivity'; tables['S12']='benchmark_architecture_details'; tables['S13']='architecture_development'
    lines=['# Manuscript output map','','Generated files are the source of truth; LaTeX fragments still need the manuscript float, label, caption and explanatory notes. Historical efficiency Figure S10 is not a new benchmark. New source-only supplemental tables, if present, are separate from the external population.','', '| Table | CSV and LaTeX basename |','|---|---|']
    for k,v in tables.items():
        for ext in ('csv','tex'):
            if not (out/'tables'/f'{v}.{ext}').is_file(): raise RuntimeError(f'Missing mapped table {v}.{ext}')
        lines.append(f'| {k} | `tables/{v}` |')
    lines+=['','| Figure | PDF |','|---|---|']
    for folder,keys,prefix in [('main',figures,''),('supplementary',supp,'S')]:
        for i,v in enumerate(keys,1):
            if not (out/'figures'/folder/f'{v}.pdf').is_file(): raise RuntimeError(f'Missing mapped figure {v}')
            lines.append(f'| {prefix}{i} | `figures/{folder}/{v}.pdf` |')
    (out/'MANUSCRIPT_OUTPUT_MAP.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
