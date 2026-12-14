#!/usr/bin/env python3
"""BOAS publication plots from frozen results. Run downloaded file to install."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil

MODELS = ['bigru', 'cnn', 'deep_frozen', 'tiny', 'sleepdg']
NAMES = {'bigru':'CNN + BiGRU', 'cnn':'CNN', 'deep_frozen':'DeepSleepNet*', 'tiny':'TinySleepNet*', 'sleepdg':'SleepDG*'}
CONDS = ['raw', 'full', 'partial']
CNAMES = {'raw':'Raw', 'full':'Full CORAL', 'partial':'Partial CORAL'}
COLORS = {'raw':'#777777', 'full':'#D55E00', 'partial':'#0072B2'}
COHORTS = ['ANPHY','EESM17','EESM23','ISRUC_III','RichSleep','Surrey']
DSNAMES = dict(zip(COHORTS,['ANPHY','EESM17','EESM23','ISRUC III','RichSleep','Surrey']))
DSCOLORS = dict(zip(COHORTS,['#0072B2','#E69F00','#009E73','#CC79A7','#D55E00','#56B4E9']))
EXPECTED = dict(zip(COHORTS,[29,9,10,10,24,19]))
SEEDS = [7,42,99,123,2025]
STAGES = ['Wake','N1','N2','N3','REM']
F1 = ['f1_wake','f1_n1','f1_n2','f1_n3','f1_rem']
METRICS = ['accuracy','macro_f1','weighted_f1','cohen_kappa',*F1]


def need(ok, message):
    if not ok: raise RuntimeError(message)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def stamp(): return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def load_data(root):
    import pandas as pd
    import boas
    need(boas.ROOT.resolve()==root.resolve(),'Wrong project root')
    _,reg=boas.load()
    fingerprints={}
    def record(p, digest):
        need(sha(p)==digest, f'Checksum mismatch: {p}')
        fingerprints[str(p.relative_to(root))]=digest
        return p
    def csv(p): return pd.read_csv(p,dtype={'subject':str})
    base=root/'outputs/final_results'
    prov=json.loads((base/'PROVENANCE.json').read_text())
    files=prov['files']
    data={n:csv(record(base/n,files[n])) for n in ['participant_metrics.csv','cohort_seed_metrics.csv','equal_cohort_seed_metrics.csv','external_summary.csv']}
    # Read the selected, registry-pinned E15.1 manifest, not an arbitrary latest run.
    entry=reg['experiments']['E15.1']['manifest']
    man=record(boas.inside(root,entry['path']),entry['sha256'])
    manifest=json.loads(man.read_text())
    for n in ['cohort_characteristics.csv','cohort_confusion_matrices.csv','cohort_region_metrics.csv','participant_stage_metrics.csv']:
        data[n]=csv(record(man.parent/n,manifest['files'][n]))
    for regname,names in [('E14.1_statistics',['paired_macro_f1_statistics.csv','negative_transfer_summary.csv'])]:
        entries=reg['supplementary_analyses'][regname]['files']
        for n in names:
            matches=[x for x in entries if Path(x['path']).name==n]
            need(len(matches)==1,f'Registry lookup not unique: {n}')
            x=matches[0]; data[n]=csv(record(boas.inside(root,x['path']),x['sha256']))
    entry=reg['experiments']['E14.6']['manifest']
    man=record(boas.inside(root,entry['path']),entry['sha256'])
    m=json.loads(man.read_text())
    data['paired_effects.csv']=csv(record(man.parent/'paired_effects.csv',m['files']['paired_effects.csv']))
    load_heterogeneity(root,data,fingerprints,reg,record,csv,boas.inside)
    load_efficiency_and_robustness(root,data,reg,record,csv,boas.inside)
    from .publication_source import load_source
    load_source(root, data, reg, record, boas.inside)
    record(root/'src/publication_source.py', sha(root/'src/publication_source.py'))
    from .publication_metadata import load_metadata
    load_metadata(root, data, reg, record, boas.inside)
    record(root/'src/publication_metadata.py', sha(root/'src/publication_metadata.py'))
    from .publication_training import load_training
    load_training(root, data, reg, record, boas.inside)
    record(root/'src/publication_training.py', sha(root/'src/publication_training.py'))
    from .publication_experiments import load_extensions
    load_extensions(root, data, reg, record)
    for name in ("publication_final.py", "publication_experiments.py", "publication_annotation.py", "publication_review.py"):
        record(root/"src"/name,sha(root/"src"/name))
    from .publication_development import load_development
    load_development(root, data, reg, record, boas.inside)
    record(root/"src/publication_development.py", sha(root/"src/publication_development.py"))
    return data,fingerprints


def validate(d):
    import numpy as np
    import pandas as pd
    p=d['participant_metrics.csv']; keys=['population','seed','dataset','subject','model','condition']
    need(len(p)==15150 and not p.duplicated(keys).any(),'Participant grid is incomplete or duplicated')
    need(set(p.population)=={'strict_qc','clock_only'} and set(p.seed)==set(SEEDS) and set(p.model)==set(MODELS) and set(p.condition)==set(CONDS),'Unexpected primary configuration')
    for pop,total in [('strict_qc',110060),('clock_only',110091)]:
        z=p[p.population==pop]; e=z.groupby(['dataset','subject']).epochs
        need(e.nunique().eq(1).all() and e.size().eq(75).all(),'Participant pair mismatch')
        need(e.first().groupby(level=0).size().to_dict()==EXPECTED and e.first().sum()==total,'Participant/epoch inventory mismatch')
        need(np.isfinite(z[[k for k in METRICS if k!='cohen_kappa']]).all().all(),'Unexpected missing metric')
    c=p.groupby(['population','seed','dataset','model','condition'],as_index=False)[METRICS].mean()
    b=c.groupby(['population','seed','model','condition'],as_index=False)[METRICS].mean()
    s=b.groupby(['population','model','condition'])[METRICS].agg(['mean','std']);s.columns=['_'.join(x) for x in s.columns];s=s.reset_index()
    for a,n,k in [(c,'cohort_seed_metrics.csv',['population','seed','dataset','model','condition']),(b,'equal_cohort_seed_metrics.csv',['population','seed','model','condition']),(s,'external_summary.csv',['population','model','condition'])]:
        old=d[n];pd.testing.assert_frame_equal(a.sort_values(k).reset_index(drop=True),old[a.columns].sort_values(k).reset_index(drop=True),check_dtype=False,check_exact=False,atol=1e-9,rtol=0)
    cc=d['cohort_characteristics.csv'].set_index('dataset');need(cc.participants.to_dict()==EXPECTED and cc.epochs.sum()==110060 and cc.recordings.sum()==108,'Cohort inventory mismatch')
    return p[p.population=='strict_qc'].copy()


def load_heterogeneity(root, data, fingerprints, reg, record, csv, inside):
    groups = {
        'E15.1':['pooled_stage_mix_sensitivity.csv','common_stage_mix.csv'],
        'E15.2a':['cohort_covariance_performance.csv','descriptive_associations.csv','isruc_n3_confusion.csv'],
        'E15.2b':['cohort_stage_spectra.csv','cohort_n3_n2_contrast.csv','isruc_n3_paired_spectral_contrast.csv'],
        'E15.3c':['human_agreement.csv','human_confusion.csv','model_n3_agreement_subsets.csv','participant_balanced_reference_summary.csv']}
    for key,names in groups.items():
        entry=reg['experiments'][key]['manifest']
        man=record(inside(root,entry['path']),entry['sha256'])
        m=json.loads(man.read_text())
        for name in names:
            data[name]=csv(record(man.parent/name,m['files'][name]))


def heterogeneity_panels(d, save, table, src, panel, supp):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    # Stage proportions and pooled common-mix sensitivity are descriptive, not primary macro-F1.
    cc=d['cohort_characteristics.csv'].set_index('dataset').loc[COHORTS]
    mix=d['pooled_stage_mix_sensitivity.csv'].query("model == 'bigru' and condition == 'partial'").set_index('dataset').loc[COHORTS]
    need(np.allclose(cc[[s+'_pct' for s in STAGES]].sum(axis=1),100,atol=.01),'Stage composition invalid')
    x=np.arange(6);labels=[DSNAMES[s] for s in COHORTS]
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.8),layout='constrained');a,b,c,e=axs.flat
    bottom=np.zeros(6)
    for s,color in zip(STAGES,['#999999','#E69F00','#56B4E9','#0072B2','#009E73']):
        y=cc[s+'_pct'].to_numpy();a.bar(x,y,bottom=bottom,color=color,label=s,width=.7);bottom+=y
    a.set_ylabel('Epoch composition (%)');a.legend(ncol=5,frameon=False,fontsize=6,loc='lower center',bbox_to_anchor=(.5,1.15));a.set_ylim(0,100);panel(a,'A','Sleep-stage composition')
    b.bar(x,cc.transition_edges_pct,color=[DSCOLORS[k] for k in COHORTS]);b.set_ylabel('Transitions / valid edges (%)');panel(b,'B','Temporal heterogeneity')
    for j,(k,l,col) in enumerate([('pooled_accuracy','Observed','#777777'),('common_stage_mix_accuracy','Common stage mix','#0072B2')]):
        c.bar(x+(j-.5)*.34,100*mix[k],width=.32,color=col,label=l)
    c.set_ylim(0,100);c.set_ylabel('Pooled accuracy (%)');c.legend(frameon=False,fontsize=7);panel(c,'C','Stage-mix sensitivity')
    r=d['cohort_region_metrics.csv'].query("model == 'bigru' and condition == 'partial'")
    for ds in COHORTS:
        z=r[r.dataset==ds].set_index('region').loc[['boundary','near','stable']];e.plot(range(3),100*z.accuracy_mean,'o-',color=DSCOLORS[ds],label=DSNAMES[ds],ms=3,lw=1)
    e.set_xticks(range(3),['Boundary','Near','Stable']);e.set_ylabel('Participant-balanced accuracy (%)');e.legend(frameon=False,ncol=2,fontsize=6);panel(e,'D','Transition-region accuracy')
    for ax in [a,b,c]:ax.set_xticks(x,labels,rotation=30,ha='right')
    save(fig,'cohort_heterogeneity','Strict-QC cohorts. A: pooled reference stage mix. B: transitions among valid adjacent epoch edges. C: observed pooled epoch accuracy versus accuracy reweighted to a common stage mix, averaged across five seeds; descriptive sensitivity, not causal adjustment. D: participant-balanced within-cohort region accuracy, averaged across seeds; incomplete regions omitted from this panel.',supp)
    src(mix.reset_index(),'common_stage_mix_sensitivity_fractions');src(d['common_stage_mix.csv'],'common_stage_weights');src(r,'heterogeneity_region_accuracy_fractions')
    t=mix[['pooled_accuracy','common_stage_mix_accuracy']].mul(100).rename(columns={'pooled_accuracy':'Observed accuracy (%)','common_stage_mix_accuracy':'Common mix accuracy (%)'});t['Difference (pp)']=mix.common_mix_minus_observed_pp;table(t.reset_index(),'stage_mix_sensitivity')
    # Covariance distances from frozen pre-alignment signal grid.
    cv=d['cohort_covariance_performance.csv'].set_index('dataset').loc[COHORTS]
    assoc=d['descriptive_associations.csv'];q=assoc.query("scope == 'six_cohort_means_descriptive' and feature == 'own_source_cov_distance' and outcome == 'partial_gain_pp'")
    need(len(q)==1 and int(q.n.iloc[0])==6,'Covariance association missing')
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.3),layout='constrained');a,b=axs
    for j,(k,l,col) in enumerate([('own_source_cov_distance','Own vs source','#777777'),('donor_source_cov_distance','Donor vs source','#0072B2')]):a.bar(x+(j-.5)*.34,cv[k],width=.32,color=col,label=l)
    a.set_xticks(x,labels,rotation=30,ha='right');a.set_ylabel('Relative Frobenius distance');a.legend(frameon=False);panel(a,'A','Covariance shift')
    for ds in COHORTS:b.scatter(cv.loc[ds,'own_source_cov_distance'],cv.loc[ds,'partial_gain_pp'],s=35,color=DSCOLORS[ds],label=DSNAMES[ds])
    b.axhline(0,color='.5',ls='--',lw=.7);b.set(xlabel='Own–source covariance distance',ylabel='Partial − raw macro-F1 (pp)');b.legend(frameon=False,ncol=2,fontsize=6);panel(b,'B',f'Six-cohort association (ρ = {q.spearman_rho.iloc[0]:.2f})')
    save(fig,'covariance_heterogeneity','Cohort means of participant-level covariance distances (relative Frobenius norm, reference denominator), computed on the frozen signal-only QC grid. Performance gains use strict-QC scored epochs. B: six cohort means only, descriptive Spearman association; no causal inference or significance test.',supp)
    src(cv.reset_index(),'cohort_covariance_diagnostics');table(assoc[assoc.scope=='six_cohort_means_descriptive'],'covariance_descriptive_associations')
    # Spectral aggregation is median of participant medians; normalized relative power, not amplitude.
    sp=d['cohort_stage_spectra.csv'];order=['BOAS_train']+COHORTS;labs=['BOAS train']+labels
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.45),layout='constrained');a,b=axs;xx=np.arange(7)
    for j,(stage,col) in enumerate([('N2','#56B4E9'),('N3','#0072B2')]):
        z=sp[sp.stage==stage].set_index('dataset').loc[order];need(z.delta_all.between(0,1).all(),'Relative power outside fraction range');a.bar(xx+(j-.5)*.35,100*z.delta_all,width=.33,color=col,label=stage)
    a.set_xticks(xx,labs,rotation=35,ha='right');a.set_ylabel('Relative delta power (%)');a.set_ylim(0,100);a.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1.15));panel(a,'A','N2 and N3 spectra')
    paired=d['isruc_n3_paired_spectral_contrast.csv']; features=['slow_frontal','delta_frontal','delta_central','sigma_central','delta_all'];fl=['Frontal slow','Frontal delta','Central delta','Central sigma','All-channel delta']
    agg=[]
    for j,cond in enumerate(['raw','partial']):
        z=paired[paired.condition==cond];need(len(z)>0 and not z.subject.duplicated().any(),'Invalid ISRUC spectral pairing')
        for i,k in enumerate(features):
            vals=100*z[k].dropna();med=vals.median();b.scatter(np.full(len(vals),i+(j-.5)*.27)+np.linspace(-.055,.055,len(vals)),vals,s=11,color=COLORS[cond],alpha=.6);b.scatter(i+(j-.5)*.27,med,marker='D',s=31,color=COLORS[cond],edgecolor='white',linewidth=.5,zorder=4);agg.append(dict(condition=cond,feature=k,participants=len(vals),median_difference_pp=med))
    b.axhline(0,color='.5',lw=.8,ls='--');b.set_xticks(range(5),fl,rotation=35,ha='right');b.set_ylabel('Relative power difference (pp)');b.legend(handles=[Line2D([0],[0],marker='D',ls='',color=COLORS[c],label=CNAMES[c]) for c in ['raw','partial']],frameon=False);panel(b,'B','ISRUC: true N3, paired groups')
    save(fig,'spectral_heterogeneity','A: median across participants of within-participant median relative delta (0.5–4 Hz) power, standardized six-channel EEG, denominator 0.5–30 Hz; BOAS training only and strict-QC external cohorts. B: within-participant contrast of true N3 epochs predicted N3 by at least three seeds minus true N3 epochs predicted N2 by at least three seeds. Dots are participants; diamonds are medians. Separate paired support per alignment. Relative power, not native amplitude; associations are exploratory, not evidence of annotation error or a causal mechanism.',supp)
    src(sp,'cohort_stage_relative_power_fractions');src(d['cohort_n3_n2_contrast.csv'],'cohort_paired_n3_n2_relative_power_fractions');anon=paired.copy();mapping={s:f'ISRUC-{i+1:02d}' for i,s in enumerate(sorted(anon.subject.unique()))};anon['participant']=anon.subject.map(mapping);src(anon.drop(columns='subject'),'isruc_paired_relative_power_fractions');table(pd.DataFrame(agg),'isruc_paired_spectral_contrasts')
    # Agreement sensitivity: no assertion that the second scorer is independent.
    h=d['human_agreement.csv'];scopes=['all_10','nonidentical_sequences_only'];hh=h.set_index('scope').loc[scopes].reset_index();need(hh.participants.tolist()==[10,7],'Unexpected scorer scopes')
    n=d['model_n3_agreement_subsets.csv'].query("model == 'bigru' and condition == 'partial' and scope in @scopes and group == 'both_N3'")
    need(n.groupby('scope').seed.nunique().to_dict()=={s:5 for s in scopes} and len(n)==10,'Scorer N3 seed coverage mismatch')
    z=n.groupby('scope')[['epochs','predicted_N2_pct','predicted_N3_pct']].mean().loc[scopes];z['Other (%)']=100-z.predicted_N2_pct-z.predicted_N3_pct
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained');a,b=axs
    hc=d['human_confusion.csv'].query("scope == 'all_10'").pivot(index='scorer1',columns='scorer2',values='row_pct').reindex(index=STAGES,columns=STAGES);need(hc.notna().all().all(),'Scorer confusion incomplete')
    im=a.imshow(hc,vmin=0,vmax=100,cmap='Blues');a.set_xticks(range(5),STAGES);a.set_yticks(range(5),STAGES);a.set(xlabel='Scorer 2',ylabel='Scorer 1');panel(a,'A','Human scorer agreement (%)')
    for i in range(5):
        for j in range(5):a.text(j,i,f'{hc.iloc[i,j]:.1f}',ha='center',va='center',fontsize=7,color='white' if hc.iloc[i,j]>55 else 'black')
    fig.colorbar(im,ax=a,shrink=.8);bottom=np.zeros(2)
    for k,l,col in [('predicted_N2_pct','Predicted N2','#D55E00'),('predicted_N3_pct','Predicted N3','#0072B2'),('Other (%)','Other','#999999')]:b.bar(range(2),z[k],bottom=bottom,color=col,width=.58,label=l);bottom+=z[k].to_numpy()
    b.set_xticks(range(2),['All 10\nparticipants','7 non-identical\nsequences']);b.set_ylim(0,100);b.set_ylabel('Predictions on agreed N3 (%)');b.legend(frameon=False,fontsize=7,loc='lower center',bbox_to_anchor=(.5,-.29),ncol=2);panel(b,'B','N3 errors despite scorer agreement')
    save(fig,'isruc_scorer_agreement','A: pooled human scorer row-normalized confusion for ten ISRUC participants. B: BiGRU partial CORAL predictions among epochs both scorers called N3, five-seed average. Sensitivity excludes three participants with identical scoring sequences; scorer independence has not been established. Original scorer remains primary. Persistent N3 errors cannot be attributed solely to disagreement.',supp)
    src(hh,'human_agreement_aggregate');src(hc.reset_index(),'human_confusion_row_pct');src(n,'agreed_n3_predictions_by_seed');table(hh,'isruc_human_agreement');table(z.reset_index(),'isruc_agreed_n3_predictions');table(d['participant_balanced_reference_summary.csv'],'isruc_reference_sensitivity_fractions')


def kappa_panels(s, c, p, alias, save, table, src, panel, supp):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import TwoSlopeNorm
    # Preserve the registered aggregation convention for the overall/cohort values.
    # Participant contrasts require all five finite seed estimates in both conditions.
    k=p[['dataset','subject','seed','model','condition','cohen_kappa']].copy()
    k['cohen_kappa']=k.cohen_kappa.where(np.isfinite(k.cohen_kappa))
    need(k.cohen_kappa.dropna().between(-1,1).all(),'Kappa outside coefficient range')
    q=k.groupby(['dataset','subject','model','condition'],as_index=False).agg(kappa=('cohen_kappa','mean'),valid_seeds=('cohen_kappa','count'))
    q=q.merge(alias,on=['dataset','subject'],validate='many_to_one').drop(columns='subject')
    q['complete_kappa']=q.kappa.where(q.valid_seeds==len(SEEDS))
    src(q,'participant_kappa_seed_support')
    w=q.pivot(index=['dataset','participant','model'],columns='condition',values='complete_kappa').reset_index()
    w['partial_minus_raw']=w.partial-w.raw
    w['partial_minus_full']=w.partial-w.full
    src(w,'participant_kappa_paired_effects')
    summary=[]
    for m in MODELS:
        z=w[w.model==m]
        for ds in ['All',*COHORTS]:
            a=z if ds=='All' else z[z.dataset==ds]
            for ref in ['raw','full']:
                v=a['partial_minus_'+ref].dropna();eps=1e-10
                summary.append(dict(model=m,dataset=ds,contrast='partial_minus_'+ref,total_participants=len(a),paired_participants=len(v),excluded_undefined=len(a)-len(v),mean_delta_kappa=v.mean(),median_delta_kappa=v.median(),improved=int((v>eps).sum()),worsened=int((v< -eps).sum()),unchanged=int((v.abs()<=eps).sum())))
    table(pd.DataFrame(summary),'participant_kappa_effects')
    fig,axs=plt.subplots(2,2,figsize=(7.1,6.0),layout='constrained');a,b,e,f=axs.flat
    for j,(cond,marker) in enumerate(zip(CONDS,['o','s','D'])):
        z=s[s.condition==cond].set_index('model').loc[MODELS]
        a.errorbar(z.cohen_kappa_mean,np.arange(len(MODELS))+(j-1)*.23,xerr=z.cohen_kappa_std,fmt=marker,ms=4,capsize=2,lw=1,color=COLORS[cond],label=CNAMES[cond])
    a.set_yticks(range(len(MODELS)),[NAMES[m] for m in MODELS]);a.invert_yaxis();a.set_xlabel('Cohen’s κ');a.grid(axis='x',alpha=.2);a.legend(frameon=False,fontsize=6);panel(a,'A','Overall agreement')
    h=c[c.condition=='partial'].pivot(index='model',columns='dataset',values='cohen_kappa_mean').loc[MODELS,COHORTS]
    src(h.reset_index(),'partial_cohort_kappa')
    arr=h.to_numpy();finite=arr[np.isfinite(arr)];need(finite.size>0,'No finite cohort kappa')
    cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dddddd');im=b.imshow(arr,aspect='auto',cmap=cmap,vmin=min(0,float(finite.min())),vmax=1)
    b.set_xticks(range(len(COHORTS)),[DSNAMES[k] for k in COHORTS],rotation=35,ha='right');b.set_yticks(range(len(MODELS)),[NAMES[m] for m in MODELS]);panel(b,'B','Partial CORAL by cohort')
    for i,j in np.ndindex(arr.shape):
        v=arr[i,j];rgba=im.cmap(im.norm(v));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
        b.text(j,i,f'{v:.2f}' if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=7,color='black' if not np.isfinite(v) or lum>.53 else 'white')
    fig.colorbar(im,ax=b,label='κ',shrink=.75)
    g=w[w.model=='bigru'];pair=g.dropna(subset=['raw','partial']);need(len(pair)>0,'No paired participant kappa')
    lo=min(0,float(pair[['raw','partial']].min().min()));hi=max(.1,float(pair[['raw','partial']].max().max()));lo=max(-1,lo-.04);hi=min(1,hi+.04)
    for ds in COHORTS:
        z=pair[pair.dataset==ds];e.scatter(z.raw,z.partial,s=14,color=DSCOLORS[ds],alpha=.8,edgecolors='none')
        v=z.partial_minus_raw.sort_values().to_numpy();j=COHORTS.index(ds)
        if len(v):
            bp=f.boxplot(v,positions=[j],widths=.55,patch_artist=True,showfliers=False);bp['boxes'][0].set(facecolor=DSCOLORS[ds],alpha=.23);bp['medians'][0].set(color='.15')
            f.scatter(j+np.linspace(-.15,.15,len(v)),v,s=12,color=DSCOLORS[ds],alpha=.8,linewidths=0)
    e.plot([lo,hi],[lo,hi],ls='--',color='.5',lw=.8);e.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Raw κ',ylabel='Partial CORAL κ');e.set_aspect('equal');panel(e,'C',f'Paired BiGRU agreement (n={len(pair)})')
    f.axhline(0,color='.5',lw=.8,ls='--');f.set_xticks(range(len(COHORTS)),[DSNAMES[k] for k in COHORTS],rotation=35,ha='right');f.set_ylabel('Partial − raw κ');panel(f,'D','Participant-level change')
    save(fig,'cohen_kappa_analysis',f'Cohen’s kappa coefficients (not percentages). A: registered equal-cohort participant-balanced mean and sample SD across five seeds. B: within-cohort participant-balanced mean across five seeds. C–D: proposed BiGRU, one point per cohort-specific participant with finite kappa for all five seeds in both conditions; {len(pair)} of 101 participants included. Colors identify cohorts in the order shown in D. Boxplots show median and IQR, with 1.5 IQR whiskers. Undefined coefficients are not replaced with zero. Paired effects are descriptive; no new hypothesis tests. Asterisks denote adapted benchmark architectures.',supp)


def load_efficiency_and_robustness(root, data, reg, record, csv, inside):
    # All primary files are already verified; use the same frozen registry for extensions.
    def registered(key, name):
        hits=[x for x in reg['supplementary_analyses'][key]['files'] if Path(x['path']).name==name]
        need(len(hits)==1,f'Expected one registered {key}/{name}')
        x=hits[0];return csv(record(inside(root,x['path']),x['sha256']))
    for key,name,dest in [
        ('E14.4_efficiency','performance_efficiency.csv','efficiency'),
        ('E14.3a_tail_sensitivity','main_contrasts.csv','tail_sensitivity'),
        ('E14.3b_clock_sensitivity','main_contrasts.csv','clock_sensitivity'),
        ('E14.1_statistics','leave_one_cohort_out_sensitivity.csv','leave_one_out')]:
        data[dest]=registered(key,name)
    ent=reg['experiments']['E14.6']['manifest'];man=record(inside(root,ent['path']),ent['sha256']);m=json.loads(man.read_text())
    for n in ['heldout_per_seed.csv','heldout_summary.csv']:
        data[n]=csv(record(man.parent/n,m['files'][n]))
    base=man.parent.parent.parent
    sel=record(base/'VALIDATION_SENSITIVITY_COMPLETED.json',m['selection_sha256']);selection=json.loads(sel.read_text())
    need(selection['selected_configuration']=='frozen_encoder' and not selection['external_data_used'] and not selection['boas_test_used'],'Unexpected model selection')
    data['validation_per_seed.csv']=csv(record(base/'validation_per_seed.csv',selection['files']['validation_per_seed.csv']))
    import pandas as pd
    histories=[]
    for mode in ['frozen_encoder','reduced_encoder_lr']:
        for seed in SEEDS:
            folder=base/mode/f'seed_{seed}'/'joint';phase=folder/'PHASE_COMPLETED.json'
            phase_info=json.loads(phase.read_text())
            # Phase manifest is local evidence, not independently registry-pinned; cross-check its selected validation result.
            record(phase,sha(phase));h=csv(record(folder/'training_history.csv',phase_info['files']['training_history.csv']))
            v=data['validation_per_seed.csv'].query('configuration == @mode and seed == @seed')
            need(len(v)==1 and len(h)>0 and not h.epoch.duplicated().any(),'Training history identity mismatch')
            row=h[h.epoch==v.best_epoch.iloc[0]]
            need(len(row)==1 and abs(row.validation_macro_f1.iloc[0]-v.macro_f1.iloc[0])<1e-8,'Training history disagrees with pinned validation selection')
            need(abs(h.validation_macro_f1.max()-v.macro_f1.iloc[0])<1e-8,'Training history best score mismatch')
            h=h[['epoch','training_loss','validation_macro_f1','validation_kappa']].copy();h['configuration']=mode;h['seed']=seed;histories.append(h)
    data['training_history']=pd.concat(histories,ignore_index=True)


def efficiency_robustness_panels(d, save, table, src, panel, supp):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    names={**NAMES,'deep_original':'DeepSleepNet original*','deep':'DeepSleepNet original*'}
    from .publication_source import source_panels
    source_panels(d, save, table, src, panel, supp)
    # Historical timing data: never relabel original DeepSleepNet as frozen.
    e=d['efficiency'].query("population == 'strict_qc'").copy();em=['bigru','cnn','tiny','sleepdg','deep'];need(not e.duplicated(['model','condition']).any() and set(e.model)==set(em) and len(e)==15,'Efficiency grid mismatch')
    need(e.prediction_mismatches.eq(0).all(),'Historical timing prediction mismatch')
    e=e.set_index(['model','condition']).loc[pd.MultiIndex.from_product([em,CONDS])].reset_index();src(e[['model','condition','parameters','epochs','median_seconds','min_seconds','max_seconds','median_epochs_per_second','max_peak_allocated_mib','max_peak_reserved_mib','prediction_mismatches']],'historical_efficiency_measurements')
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.1),layout='constrained');a,b,c,f=axs.flat;x=np.arange(len(em));labs=[names[k] for k in em]
    p=e[e.condition=='partial'].set_index('model').loc[em];a.bar(x,p.parameters,color='#0072B2');a.set_yscale('log');a.set_ylabel('Parameters (log scale)');panel(a,'A','Model size')
    for j,k in enumerate(CONDS):
        z=e[e.condition==k].set_index('model').loc[em];off=(j-1)*.24
        b.bar(x+off,z.median_epochs_per_second,width=.22,color=COLORS[k],label=CNAMES[k]);c.bar(x+off,z.max_peak_allocated_mib,width=.22,color=COLORS[k]);f.bar(x+off,z.median_seconds,width=.22,color=COLORS[k])
    b.set_yscale('log');b.set_ylabel('Epochs/s (log scale)');b.legend(frameon=False,fontsize=6);panel(b,'B','Throughput');c.set_ylabel('Peak allocated MiB');panel(c,'C','GPU memory');f.set_yscale('log');f.set_ylabel('Median seconds (log scale)');panel(f,'D','Inference time')
    for ax in axs.flat:ax.set_xticks(x,labs,rotation=35,ha='right',fontsize=6)
    save(fig,'computational_efficiency','Historical matched benchmark on one RTX 2080 Ti, seed 7, three repeats, 6,192 epochs, excluding disk I/O, preprocessing, covariance fitting and warmup. Peak allocated memory is the maximum across repetitions. DeepSleepNet original is timed; the later frozen-encoder checkpoint was not separately timed. No new timing or inference was performed.',supp)
    table(e[['model','condition','parameters','median_seconds','median_epochs_per_second','max_peak_allocated_mib']].assign(model=lambda z:z.model.map(names)),'historical_computational_efficiency')
    v=d['validation_per_seed.csv'];configs=['original','reduced_encoder_lr','frozen_encoder'];need(len(v)==15 and set(v.configuration)==set(configs) and not v.duplicated(['configuration','seed']).any() and v.groupby('configuration').seed.apply(lambda x:set(x)==set(SEEDS)).all(),'Validation seed grid mismatch')
    vs=v.groupby('configuration').macro_f1.agg(['mean','std']).loc[configs];need(vs['mean'].idxmax()=='frozen_encoder','Selection mismatch');src(v,'deep_validation_per_seed');hist=d['training_history'];src(hist,'deep_joint_training_history')
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.3),layout='constrained');a,b,c,f=axs.flat
    for seed,g in v.groupby('seed'):a.plot(range(3),100*g.set_index('configuration').loc[configs].macro_f1,'o-',lw=.8,ms=3,alpha=.65,label=str(seed))
    a.set_xticks(range(3),['Fine-tuned','Reduced LR','Frozen'],rotation=15);a.set_ylabel('Validation macro-F1 (%)');panel(a,'A','Configuration selection');a.legend(title='Seed',frameon=False,fontsize=6,ncol=2)
    for mode,col in [('frozen_encoder','#0072B2'),('reduced_encoder_lr','#D55E00')]:
        for seed,g in hist[hist.configuration==mode].groupby('seed'):
            g=g.sort_values('epoch');label={'frozen_encoder':'Frozen encoder','reduced_encoder_lr':'Reduced-LR encoder'}[mode] if seed==SEEDS[0] else None
            b.plot(g.epoch,100*g.validation_macro_f1,color=col,alpha=.65,lw=.8,label=label);c.plot(g.epoch,g.training_loss,color=col,alpha=.65,lw=.8);f.plot(g.epoch,g.validation_kappa,color=col,alpha=.65,lw=.8)
    b.legend(frameon=False,fontsize=6);b.set_ylabel('Validation macro-F1 (%)');panel(b,'B','Joint validation F1');c.set_ylabel('Training loss');panel(c,'C','Joint training loss');f.set_ylabel('Validation κ');panel(f,'D','Joint validation agreement')
    for ax in [b,c,f]:ax.set_xlabel('Joint training epoch');ax.grid(alpha=.15)
    save(fig,'deep_validation_training_history','DeepSleepNet validation-only configuration selection. A: paired fixed seeds for all three configurations. B–D: individual historical joint training runs for frozen and reduced-LR encoders; curves stop at actual last epoch, with no interpolation. Original joint training curves are not included here. History files are checked against local phase manifests and best validation F1 against the pinned selection table; the phase manifests themselves are not independently registry-pinned. No held-out or external data were used for this configuration selection.',supp)
    t=vs.reset_index();t['mean (%)']=100*t.pop('mean');t['SD (pp)']=100*t.pop('std');table(t,'deep_validation_configuration')
    # Sensitivity summaries concern the proposed model, not superseded DeepSleepNet.
    tail=d['tail_sensitivity'];clock=d['clock_sensitivity'];need(not tail.scenario.duplicated().any() and not clock.scenario.duplicated().any(),'Duplicate sensitivity scenarios');q=pd.concat([tail,clock[clock.scenario!='strict_qc']],ignore_index=True).set_index('scenario');order=['strict_qc','isruc_tail_trimmed','exclude_richsleep','exclude_epctl23','epctl23_minus30'];need(set(order).issubset(q.index),'Missing sensitivity scenario');q=q.loc[order]
    from .publication_annotation import extend_robustness
    q=extend_robustness(q,d['participant_metrics.csv'],src)
    src(q.reset_index(),'proposed_sensitivity_pp');table(q.reset_index(),'proposed_robustness_scenarios')
    loo=d['leave_one_out'].query("population == 'strict_qc'");src(loo,'leave_one_cohort_out_pp')
    # Use exact registered contrast names discovered in the data via partial/raw/full tokens.
    contrasts=[k for k in loo.contrast.unique() if 'bigru' in k.lower() and 'partial' in k.lower() and 'cnn' not in k.lower() and 'deep' not in k.lower() and 'sleepdg' not in k.lower() and 'tiny' not in k.lower() and ('raw' in k.lower() or 'full' in k.lower())]
    fig,axs=plt.subplots(1,2,figsize=(7.1,4.1),layout='constrained');a,b=axs;y=np.arange(len(q));labels=['Primary strict QC','ISRUC tail trimmed','Exclude RichSleep','Exclude ANPHY recording','ANPHY clock −30 s','Exclude RichSleep + ANPHY']
    a.plot(q.proposed_macro_f1_pct,y,'o',color='#0072B2');a.axvline(q.proposed_macro_f1_pct.iloc[0],ls='--',color='.5',lw=.8);a.set_yticks(y,labels);a.invert_yaxis();a.set_xlabel('Proposed macro-F1 (%)');panel(a,'A','Population sensitivity')
    for j,(k,label,col) in enumerate([('partial_vs_raw_pp','Partial − raw','#0072B2'),('partial_vs_full_pp','Partial − full','#D55E00')]):b.plot(q[k],y+(j-.5)*.18,'o',label=label,color=col,ms=4)
    b.axvline(0,color='.5',ls='--',lw=.8);b.set_yticks(y,['']*len(y));b.invert_yaxis();b.set_xlabel('Gain (pp)');b.legend(frameon=False,fontsize=6);panel(b,'B','Alignment sensitivity')
    save(fig,'robustness_sensitivity','Exploratory sensitivity of equal-cohort participant-balanced proposed BiGRU macro-F1 to ISRUC tail trimming, cohort/participant exclusion, and alternative ANPHY recording clock. Cohort exclusions change the evaluation population; the alternative clock is not established as correct. The joint RichSleep and ANPHY exclusion is recomputed from verified frozen metrics. Points are descriptive; conditional intervals for cohort exclusions are in the robustness table.',supp)


def methodology_panels(save, table, src):
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    blue='#0072B2'; teal='#007F75'; orange='#B45117'; ink='#233447'; gray='#F2F4F6'
    def canvas(height):
        fig,ax=plt.subplots(figsize=(7.2,height));fig.subplots_adjust(left=.025,right=.975,top=.98,bottom=.025)
        ax.set(xlim=(0,100),ylim=(0,100));ax.axis('off');return fig,ax
    def box(ax,x,y,w,h,title,body='',color=blue,face='white',fs=8):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.35,rounding_size=1.0',edgecolor=color,facecolor=face,linewidth=1.0))
        ax.text(x+w/2,y+h*(.70 if body else .50),title,ha='center',va='center',fontsize=fs,fontweight='bold',color=color)
        if body:ax.text(x+w/2,y+h*.30,body,ha='center',va='center',fontsize=fs-.5,color=ink,linespacing=1.25)
    def arrow(ax,x1,y1,x2,y2,color=ink,dashed=False):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,linewidth=1,color=color,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=0))
    def section(ax,x,y,t,color):ax.text(x,y,t,fontweight='bold',fontsize=10,color=color,va='center')
    fig,ax=canvas(6.6)
    section(ax,2,97,'A  Source-only learning (BOAS)',blue);section(ax,53,97,'B  External evaluation',teal)
    box(ax,2,83,45,10,'BOAS PSG: 128 recordings / 100 PIDs','Participant-grouped split: 70 / 15 / 15 PIDs',blue,gray)
    box(ax,53,83,45,10,'Six external cohorts','108 recordings / 101 cohort-specific PIDs',teal,gray)
    arrow(ax,24.5,83,24.5,79);arrow(ax,75.5,83,75.5,79)
    box(ax,2,66,45,13,'Source EEG preparation','6 channels · 128 Hz · 30 s\nEpoch-wise channel standardization',blue)
    box(ax,53,66,45,13,'External EEG harmonization','6 channels · 128 Hz · 30 s\nClock correction; retained evaluation epochs',teal)
    ax.plot([13,37],[64,64],color=ink,lw=1);ax.plot([24.5,24.5],[66,64],color=ink,lw=1);arrow(ax,13,64,13,62);arrow(ax,37,64,37,62);arrow(ax,75.5,66,75.5,62)
    box(ax,2,47,22,15,'Source training','92 recordings\n85,527 epochs\nAll five architectures',blue,fs=7.5)
    box(ax,27,47,20,15,'Source validation','19 recordings\n17,187 epochs\nModel / alpha selection',blue,fs=7.5)
    box(ax,53,47,45,15,'Unlabeled donor covariance','Other participants in the same cohort\nExclude all recordings of evaluated person\nSignal-only statistics',teal)
    arrow(ax,13,47,13,42);arrow(ax,37,47,37,42);arrow(ax,75.5,47,75.5,42)
    box(ax,2,29,45,13,'Frozen models + source calibration','Train covariance $C_s$; validation-selected $\\alpha=0.5$\nCNN, BiGRU, TinySleepNet\nfrozen DeepSleepNet, SleepDG',blue)
    box(ax,53,29,45,13,'Participant-excluded CORAL','Raw $I$  |  Full $A$  |  Partial $(I+A)/2$\nApply to evaluated EEG; re-standardize aligned epochs',teal)
    arrow(ax,47,35.5,53,35.5,blue,True)
    arrow(ax,24.5,29,24.5,24);arrow(ax,75.5,29,75.5,24)
    box(ax,2,12,45,12,'Frozen model inference','Held-out BOAS: 15 PIDs, 17 recordings\n17,045 epochs; frozen final inference',blue)
    box(ax,53,12,45,12,'External inference and scoring','110,060 strict-QC epochs; frozen models\nAccuracy · macro-F1 · Cohen’s kappa',teal)
    # Transfer frozen models from the model/calibration block, not source test output.
    ax.plot([47,50,50],[31,31,18],color=blue,lw=1,ls="--");arrow(ax,50,18,53,18,blue,True)
    ax.text(50,5,'Five seeds • participants averaged within cohort • cohorts weighted equally',ha='center',va='center',fontsize=8,color=ink,fontweight='bold')
    ax.text(50,1,'Raw = strict zero-shot; aligned = unsupervised target-cohort calibration.',ha='center',va='center',fontsize=7,color=orange)
    save(fig,'study_methodology','Source-only model training and source-validation selection; target covariance uses unlabeled signals from other participants of the same external cohort, excluding all recordings of the evaluated participant. The original target covariance is retained for the strict-QC evaluation. Dashed arrows transfer frozen model or source calibration information, not BOAS test predictions. Raw inference does not use target calibration. External reference labels are used for eligibility and scoring, not fitting the alignment or models. The source held-out test has 15 participants. The external analysis is exploratory.')
    fig,ax=canvas(4.9)
    section(ax,2,96,'A  Source-trained CNN and gap-aware residual BiGRU',blue)
    box(ax,2,75,18,15,'EEG epoch','$6\\times3840$\n30 s at 128 Hz',blue,gray)
    box(ax,25,75,49,15,'Frozen CNN encoder','3 Conv1D blocks: 32 / 64 / 128; kernels 15 / 9 / 7\nBN + GELU; max pool 2 after first two',blue)
    box(ax,79,75,19,15,'Average pool','128 features\nper epoch',blue)
    arrow(ax,20,82.5,25,82.5);arrow(ax,74,82.5,79,82.5)
    arrow(ax,88.5,75,88.5,70);arrow(ax,88.5,70,24,70);arrow(ax,24,70,24,64);arrow(ax,70,70,70,64)
    box(ax,2,49,44,15,'Frozen CNN classifier','128 → 64 → 5; GELU\nDropout 0.40 during CNN training',blue)
    box(ax,52,49,46,15,'Residual temporal branch','BiGRU: 64 units per direction, 1 layer\nHead: 128 → 64 → 5; GELU, dropout 0.15',teal)
    arrow(ax,24,49,24,44);arrow(ax,70,49,70,44);arrow(ax,24,44,50,44);arrow(ax,70,44,50,44);arrow(ax,50,44,50,39)
    box(ax,26,28,48,11,'Add CNN logits + temporal correction','Argmax → Wake / N1 / N2 / N3 / REM',blue,gray)
    section(ax,2,22,'B  Independent contiguous sequences',teal)
    for i,x in enumerate([4,15,26,48,59,70,81]):
        box(ax,x,7,9,9,'Epoch',color=teal,fs=7)
        if i in [0,1,3,4,5]:ax.add_patch(FancyArrowPatch((x+9,11.5),(x+11,11.5),arrowstyle='<->',mutation_scale=7,linewidth=1,color=teal,shrinkA=0,shrinkB=0))
    ax.plot([40,40],[5,18],color=orange,ls='--',lw=1.2);ax.text(40,19,'Reset',ha='center',va='center',fontsize=7,color=orange)
    ax.text(50,1,'Split at recording boundaries, index gaps, or onset differences outside 30 ± 0.25 s.',ha='center',fontsize=7.5,color=ink)
    save(fig,'proposed_architecture','The frozen source CNN outputs 128-dimensional epoch features and five logits. A single-layer bidirectional GRU operates separately on contiguous runs, producing a five-logit residual correction that is added to the CNN logits. Max pooling uses kernel 2; adaptive average pooling yields one feature vector per epoch. Dropout is active during the relevant training phase, not inference. Bidirectional context uses future epochs within a segment; this is offline staging, not a causal streaming model. The diagram is a schematic, not a signal plot.')
    t=pd.DataFrame([('CNN encoder','Conv1D widths','6 → 32 → 64 → 128'),('CNN encoder','Kernel sizes','15, 9, 7'),('CNN encoder','Pooling','Max pool 2 (first two); adaptive average pool 1'),('CNN head','Widths / dropout','128 → 64 → 5 / 0.40'),('Temporal branch','BiGRU','1 layer, 64 units per direction'),('Temporal head','Widths / dropout','128 → 64 → 5 / 0.15'),('Temporal branch','Output','Add residual to frozen CNN logits'),('Alignment','Full / partial','A = source root × inverse donor root; (I + A)/2'),('Temporal geometry','Split criterion','Index not consecutive or |onset step − 30 s| > 0.25 s'),('CNN + BiGRU','Parameters','170986')],columns=['Component','Setting','Value'])
    table(t,'proposed_architecture_settings');src(t,'proposed_architecture_settings')


def zero_safe(value, digits=3):
    text=f"{value:.{digits}f}"
    return text[1:] if text.startswith('-') and float(text)==0 else text


def acquisition_table(cc):
    # Curated from earlier local acquisition audits, not estimated from resampled arrays.
    import pandas as pd
    native = [
        ('ANPHY','1000','Not established','TP9/TP10 proxy (recon.)'),
        ('EESM17','200','Cz','Cz to mastoids (recon.)'),
        ('EESM23','250','Average','Avg. to M1/M2 (recon.)'),
        ('ISRUC_III','200','Selected cross-mastoid derivations','Cross-mastoid, direct'),
        ('RichSleep','200','Selected cross-mastoid derivations','Cross-mastoid, direct'),
        ('Surrey','128 (11); 256 (8)','Selected cross-mastoid derivations','Cross-mastoid, direct'),
    ]
    meta=pd.DataFrame(native,columns=['dataset','native_hz','source_reference','selected_montage'])
    fields=['dataset','recordings','participants','epochs',*[k+'_pct' for k in STAGES],'transition_edges_pct','sequence_breaks']
    t=cc[fields].merge(meta,on='dataset',validate='one_to_one')
    need(len(t)==6 and t.native_hz.notna().all(),'Acquisition metadata coverage mismatch')
    t['processed_hz']=128
    return t


def compact_table(df,name):
    import pandas as pd
    if name=='architecture_development':
        from .publication_development import compact_development
        return compact_development(df)
    if name=='cohort_bootstrap_sensitivity':
        return pd.DataFrame({'Contrast':df.contrast,'Gain (pp)':df.gain_pp.map(lambda x:f'{x:.2f}'),'Cohort 95% CI (pp)':[f'[{a:.2f}, {b:.2f}]' for a,b in zip(df.cohort_ci_low_pp,df.cohort_ci_high_pp)],'Positive':[f'{a}/{b}' for a,b in zip(df.positive_cohorts,df.cohorts)],'LOCO (pp)':[f'[{a:.2f}, {b:.2f}]' for a,b in zip(df.loo_min_pp,df.loo_max_pp)]})
    if name=='boas_matched_efficiency':
        return pd.DataFrame({'Model':df.model,'Median (s)':df.median_seconds.map(lambda x:f'{x:.4f}'),'Range (s)':[f'{a:.4f}--{b:.4f}' for a,b in zip(df.min_seconds,df.max_seconds)],'Epochs/s':df.median_epochs_per_second.map(lambda x:f'{x:.0f}'),'Peak MiB':df.max_peak_allocated_mib.map(lambda x:f'{x:.1f}'),'Ratio range':[f'{a:.2f}--{b:.2f}' for a,b in zip(df.ratio_min,df.ratio_max)]})
    if name=='proposed_robustness_scenarios':
        labels={'strict_qc':'Strict QC','isruc_tail_trimmed':'ISRUC tail trimmed','exclude_richsleep':'Exclude RichSleep','exclude_epctl23':'Exclude ANPHY recording','epctl23_minus30':'ANPHY clock -30 s','exclude_richsleep_anphy':'Exclude RichSleep + ANPHY'}
        def gain(r,k):
            v=f"{r[k+'_pp']:.2f}"; lo=r[k+'_ci_low_pp']; hi=r[k+'_ci_high_pp']
            return v if pd.isna(lo) else f'{v} [{lo:.2f}, {hi:.2f}]'
        return pd.DataFrame({'Scenario':df.scenario.map(labels),'Macro-F1 (%)':df.proposed_macro_f1_pct.map(lambda x:f'{x:.2f}'),'P-R (pp)':df.apply(lambda r:gain(r,'partial_vs_raw'),axis=1),'P-F (pp)':df.apply(lambda r:gain(r,'partial_vs_full'),axis=1)})
    if name=='external_cohort_characteristics':
        return df[['dataset','recordings','participants','epochs','native_hz','selected_montage']].rename(columns={'dataset':'Cohort','recordings':'Rec.','participants':'N','epochs':'Epochs','native_hz':'Native Hz','selected_montage':'EEG derivation'}).assign(Cohort=lambda t:t.Cohort.map(DSNAMES))
    if name in ('exploratory_paired_statistics_original_family','selected_deep_paired_effects'):
        a=df.copy()
        first=name.startswith('exploratory')
        gain='equal_cohort_gain_pp' if first else 'gain_pp'
        def short(t):
            for old,new in [('bigru_partial_vs_frozen','BiGRU P vs Deep*'),('bigru_matched_vs_frozen','BiGRU vs Deep*'),('proposed','Ours (P)'),('bigru','BiGRU'),('sleepdg','DG'),('tiny','Tiny'),('cnn','CNN'),('partial','P'),('full','F'),('raw','R'),('_vs_',' vs '),('_',' ')]:t=t.replace(old,new)
            return t
        t=pd.DataFrame({'Contrast':a['contrast' if first else 'comparison'].map(short), 'Gain [95% CI] (pp)':[f'{zero_safe(g,2)} [{zero_safe(l,2)}, {zero_safe(h,2)}]' for g,l,h in zip(a[gain],a.conditional_ci_low_pp,a.conditional_ci_high_pp)]})
        if first:
            t['N (+/-/=)']=[f'{i}/{j}/{k}' for i,j,k in zip(a.improved,a.worsened,a.unchanged)]
            t['Cohorts +']=a.cohorts_improved.to_numpy();t['p']=a.exploratory_signflip_p.to_numpy();t['Holm p']=a.holm_adjusted_p.to_numpy()
        else:
            t.insert(1,'Condition',a.condition.map({'raw':'R','full':'F','partial':'P'}).to_numpy());t['N +']=a.improved.to_numpy();t['Cohorts +']=a.cohorts_improved.to_numpy()
        return t
    return df



def format_publication_tex(tex, name):
    """Presentation only: preserve CSVs and rank displayed means, not SDs."""
    import re
    lines=tex.splitlines(); start=lines.index(r'\midrule')+1; end=lines.index(r'\bottomrule')
    rows=[line.removesuffix(r' \\').split(' & ') for line in lines[start:end]]
    proposed=lambda x:x in ('CNN + BiGRU','CNN--BiGRU','CNN-BiGRU')
    bold=lambda x:r'\textbf{'+x+'}'
    performance=name in ('boas_heldout_selected_comparison','external_performance','stage_f1','boas_heldout_stage_f1','cohort_performance','boas_temporal_control_ablation')
    if performance:
        offset=3 if name=='cohort_performance' else 2 if name in ('external_performance','stage_f1') else 1
        model_col=1 if name=='cohort_performance' else 0
        groups={}
        for i,row in enumerate(rows):
            groups.setdefault(tuple(row[j] for j in range(offset) if j!=model_col),[]).append(i)
        for ids in groups.values():
            for j in range(offset,len(rows[ids[0]])):
                try: vals=[float(rows[i][j].split()[0]) for i in ids]
                except ValueError: continue
                for i,v in zip(ids,vals):
                    if v==max(vals): rows[i][j]=bold(rows[i][j])
        for row in rows:
            if proposed(row[model_col]): row[model_col]='CNN--BiGRU (proposed)'
    elif name in ('model_training_configuration','benchmark_architecture_details','boas_matched_efficiency'):
        for i,row in enumerate(rows):
            if proposed(row[0]):
                row[0]='CNN--BiGRU (proposed)'
                if name!='boas_matched_efficiency': rows[i]=[bold(x) for x in row]
    else: return tex
    lines[start:end]=[' & '.join(row)+r' \\' for row in rows]
    return '\n'.join(lines)+'\n'


def build(root, out, d, fingerprints, dpi=600):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch
    p=validate(d)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','axes.axisbelow':True})
    main=out/'figures/main'; supp=out/'figures/supplementary'; tables=out/'tables'; source=out/'source_data'
    for f in [main,supp,tables,source]: f.mkdir(parents=True,exist_ok=False)
    captions=[]
    def panel(ax,label,title): ax.set_title(f'{label}  {title}',loc='left',fontweight='bold',pad=8)
    def save(fig,name,caption,folder=main):
        for ax in fig.axes:
            for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
                if tick.get_text() in ('CNN + BiGRU','CNN--BiGRU','CNN-BiGRU','CNN–BiGRU'):
                    tick.set_color('#0072B2'); tick.set_fontweight('bold')
        for ext in ['pdf','svg','png']:
            fig.savefig(folder/f'{name}.{ext}',dpi=dpi if ext=='png' else 150,bbox_inches='tight',pad_inches=.08)
        plt.close(fig); captions.append(f'## {name}\n\n{caption}\n'); print('Figure:',name,flush=True)
    def table(df,name):
        # Full numeric CSV precision is retained; publication TeX uses compact layouts.
        df.to_csv(tables/f'{name}.csv',index=False,float_format='%.8g')
        display=compact_table(df,name)
        formats={'benchmark_architecture_details':r'p{0.19\linewidth}p{0.24\linewidth}p{0.45\linewidth}', 'cohort_bootstrap_sensitivity':r'p{0.29\linewidth}rrrr', 'boas_matched_efficiency':r'p{0.23\linewidth}rrrrr'}
        options={'column_format':formats[name]} if name in formats else {}
        (tables/f'{name}.tex').write_text(format_publication_tex(display.to_latex(index=False,escape=True,float_format=lambda x:zero_safe(x,3),na_rep='--',**options),name),encoding='utf-8')
    def src(df,name): df.to_csv(source/f'{name}.csv',index=False,float_format='%.10g')
    def legend(fig): fig.legend(handles=[Line2D([0],[0],marker=m,color=COLORS[c],label=CNAMES[c],linestyle='none',markersize=5) for c,m in zip(CONDS,['o','s','D'])],loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,1.01))
    s=d['external_summary.csv'].query("population == 'strict_qc'").set_index(['model','condition'])
    order=pd.MultiIndex.from_product([MODELS,CONDS],names=['model','condition'])
    s=s.loc[order].reset_index(); src(s,'external_summary_fractions')
    ext=s[['model','condition']].copy()
    for m in METRICS:
        for stat in ['mean','std']:
            ext[f'{m}_{stat}'+('_pct' if m!='cohen_kappa' else '')]=s[f'{m}_{stat}']*(100 if m!='cohen_kappa' else 1)
    src(ext,'external_summary_percentages')
    def fmt(mean,sd,digits=2): return f'{mean:.{digits}f} ({sd:.{digits}f})'
    report=ext[['model','condition']].copy();report['model']=report.model.map(NAMES);report['condition']=report.condition.map(CNAMES)
    for m,label in [('accuracy','Accuracy (%)'),('macro_f1','Macro-F1 (%)'),('weighted_f1','Weighted F1 (%)'),('cohen_kappa','Kappa')]:
        suffix='' if m=='cohen_kappa' else '_pct';report[label]=[fmt(a,b,3 if m=='cohen_kappa' else 2) for a,b in zip(ext[m+'_mean'+suffix],ext[m+'_std'+suffix])]
    table(report,'external_performance')
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.25),layout='constrained')
    for ax,metric,title,label in zip(axs,['macro_f1','accuracy'],['Macro-F1','Accuracy'],['A','B']):
        for j,(c,marker) in enumerate(zip(CONDS,['o','s','D'])):
            z=s[s.condition==c].set_index('model').loc[MODELS]
            ax.errorbar(100*z[f'{metric}_mean'],np.arange(5)+(j-1)*.23,xerr=100*z[f'{metric}_std'],fmt=marker,ms=4,capsize=2,lw=1,color=COLORS[c])
        ax.set_yticks(range(5),[NAMES[m] for m in MODELS] if label=='A' else ['']*5); ax.invert_yaxis();ax.set_xlabel(f'{title} (%)');ax.grid(axis='x',alpha=.22);panel(ax,label,title)
    # Reserve legend space without overlapping axis titles.
    fig.get_layout_engine().set(rect=(0,0,1,.9));legend(fig)
    save(fig,'overall_performance','Equal-cohort, participant-balanced means over five seeds; error bars are sample SD across seeds, not confidence intervals. Asterisks indicate adapted benchmark architectures. Strict-QC population.')
    c=d['cohort_seed_metrics.csv'].query("population == 'strict_qc'").groupby(['dataset','model','condition'])[METRICS].agg(['mean','std']);c.columns=['_'.join(x) for x in c.columns];c=c.reset_index();src(c,'cohort_summary_fractions')
    ct=c[['dataset','model','condition']].copy()
    for m in ['macro_f1','accuracy']:
        for st in ['mean','std']:ct[f'{m}_{st}_pct']=100*c[f'{m}_{st}']
    src(ct,'cohort_performance_percentages')
    report=ct[['dataset','model','condition']].copy();report['model']=report.model.map(NAMES);report['condition']=report.condition.map(CNAMES)
    for m,label in [('macro_f1','Macro-F1 (%)'),('accuracy','Accuracy (%)')]:report[label]=[fmt(a,b) for a,b in zip(ct[m+'_mean_pct'],ct[m+'_std_pct'])]
    report['Cohen kappa']=[f'{a:.3f} ({b:.3f})' for a,b in zip(c.cohen_kappa_mean,c.cohen_kappa_std)]
    table(report,'cohort_performance')
    w=c.pivot(index='model',columns=['condition','dataset'],values='macro_f1_mean').loc[MODELS]
    z=100*w['partial'][COHORTS];gain=100*(w['partial'][COHORTS]-w['raw'][COHORTS]);
    fig,axs=plt.subplots(2,1,figsize=(7.1,4.6),layout='constrained')
    for ax,df,lab,title,cmap in zip(axs,[z,gain],['A','B'],['Partial CORAL macro-F1 (%)','Partial minus raw (percentage points)'],['viridis','RdBu']):
        arr=df.to_numpy(); lim=max(abs(arr.min()),abs(arr.max()),1e-6)
        im=ax.imshow(arr,aspect='auto',cmap=cmap,**({'vmin':-lim,'vmax':lim} if lab=='B' else {'vmin':0,'vmax':100}))
        ax.set_xticks(range(6),[DSNAMES[k] for k in COHORTS]);ax.set_yticks(range(5),[NAMES[m] for m in MODELS]);panel(ax,lab,title)
        for i in range(5):
            for j in range(6):
                rgba=im.cmap(im.norm(arr[i,j])); lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
                ax.text(j,i,zero_safe(arr[i,j],1),ha='center',va='center',color='black' if lum>.53 else 'white',fontsize=8)
        fig.colorbar(im,ax=ax,pad=.02,shrink=.88)
    save(fig,'cohort_generalization','Each cell is participant-balanced within its cohort and averaged over the five seeds. Gain is a paired difference of means; positive values favor partial alignment. Asterisks indicate adapted architectures.')
    # Average seeds first; each cohort-specific person contributes exactly one point.
    pm=p.groupby(['dataset','subject','model','condition'],as_index=False)[METRICS].mean()
    alias=pm[['dataset','subject']].drop_duplicates().sort_values(['dataset','subject']);alias['participant']=alias.dataset+'-'+(alias.groupby('dataset').cumcount()+1).astype(str).str.zfill(2)
    pm=pm.merge(alias,on=['dataset','subject'],validate='many_to_one').drop(columns='subject');src(pm,'participant_seed_mean_fractions')
    wide=pm.pivot(index=['dataset','participant','model'],columns='condition',values='macro_f1').reset_index()
    for k in ['raw','full','partial']:wide[k]*=100
    wide['partial_minus_raw_pp']=wide.partial-wide.raw;wide['partial_minus_full_pp']=wide.partial-wide.full
    src(wide,'participant_alignment_effects_pp')
    g=wide[wide.model=='bigru'].copy(); eps=1e-9
    neg=[]
    for m,q in wide.groupby('model'):
        fh=q.full<q.raw-eps;ph=q.partial<q.raw-eps
        neg.append(dict(model=m,participants=len(q),full_harmed=int(fh.sum()),partial_harmed=int(ph.sum()),rescued_by_partial=int((fh&~ph).sum()),newly_harmed_by_partial=int((~fh&ph).sum()),partial_improved=int((q.partial_minus_raw_pp>eps).sum()),partial_worsened=int(ph.sum()),partial_unchanged=int((q.partial_minus_raw_pp.abs()<=eps).sum())))
    neg=pd.DataFrame(neg).set_index('model').loc[MODELS].reset_index();table(neg,'participant_negative_transfer')
    fig,axs=plt.subplots(2,2,figsize=(7.1,6.0),layout='constrained')
    a,b,cax,e=axs.flat
    for ds in COHORTS:
        q=g[g.dataset==ds];a.scatter(q.raw,q.partial,s=14,color=DSCOLORS[ds],alpha=.8,label=DSNAMES[ds],edgecolors='none')
    a.plot([0,100],[0,100],ls='--',color='.5',lw=.8);a.set(xlim=(0,100),ylim=(0,100),xlabel='Raw macro-F1 (%)',ylabel='Partial macro-F1 (%)');a.set_aspect('equal');panel(a,'A','Paired participant scores')
    q=g.sort_values('partial_minus_raw_pp');b.bar(np.arange(len(q)),q.partial_minus_raw_pp,color=[DSCOLORS[x] for x in q.dataset],width=1,linewidth=0);b.axhline(0,color='.3',lw=.8);b.set(xlabel='Participants ranked by gain',ylabel='Partial − raw (pp)');panel(b,'B','Individual alignment effects')
    for j,ds in enumerate(COHORTS):
        q=g[g.dataset==ds].partial_minus_raw_pp.to_numpy();bp=cax.boxplot(q,positions=[j],widths=.58,patch_artist=True,showfliers=False);bp['boxes'][0].set(facecolor=DSCOLORS[ds],alpha=.23);bp['medians'][0].set(color='.15');jitter=np.linspace(-.16,.16,len(q));cax.scatter(j+jitter,np.sort(q),s=10,color=DSCOLORS[ds],alpha=.8,linewidths=0)
    cax.axhline(0,color='.5',lw=.8,ls='--');cax.set_xticks(range(6),[DSNAMES[k] for k in COHORTS],rotation=28,ha='right');cax.set_ylabel('Partial − raw (pp)');panel(cax,'C','Cohort-wise participant effects')
    for j,c in enumerate(['full','partial']):e.barh(np.arange(5)+(j-.5)*.34,neg[f'{c}_harmed'],height=.32,color=COLORS[c],label=CNAMES[c])
    e.set_yticks(range(5),[NAMES[m] for m in MODELS]);e.invert_yaxis();e.set_xlabel('Participants harmed (of 101)');e.set_xlim(0,101);e.legend(frameon=False,loc='lower right');panel(e,'D','Negative transfer vs raw')
    fig.get_layout_engine().set(rect=(0,0,1,.94));fig.legend(handles=[Patch(facecolor=DSCOLORS[k],label=DSNAMES[k]) for k in COHORTS],ncol=3,loc='upper center',bbox_to_anchor=(.5,1.01),frameon=False)
    save(fig,'participant_analysis','Each point or bar represents one cohort-specific participant, after averaging five seeds. A: raw versus partial BiGRU; B: sorted partial-minus-raw gains; C: cohort-specific gain distributions (box: median and IQR; whiskers: 1.5 IQR); D: counts of participants with decreased macro-F1 relative to raw, with a 1e-9 percentage-point numerical tolerance. Counts are descriptive; participants are not independent across alignment conditions.')
    # Subject-stage heatmap masks stages not present in reference annotations.
    st=d['participant_stage_metrics.csv'];st=st[(st.model=='bigru')&(st.condition=='partial')].copy();need(not st.duplicated(['seed','dataset','subject','stage']).any(),'Duplicate stage rows')
    st=st.groupby(['dataset','subject','stage'],as_index=False).agg(f1=('f1','mean'),support=('support','first'),support_versions=('support','nunique'),seeds=('seed','nunique'))
    need(len(st)==505 and st.support_versions.eq(1).all() and st.seeds.eq(5).all(),'Stage support or pairing mismatch')
    st=st.merge(alias,on=['dataset','subject'],validate='many_to_one').drop(columns=['subject','support_versions','seeds']);st['f1_pct']=100*st.f1;src(st,'participant_stage_f1_support')
    h=st.assign(display=st.f1_pct.where(st.support>0)).pivot(index=['dataset','participant'],columns='stage',values='display').reindex(columns=STAGES)
    rows=pd.MultiIndex.from_tuples([i for ds in COHORTS for i in h.index if i[0]==ds],names=h.index.names);h=h.loc[rows]
    fig,ax=plt.subplots(figsize=(5.3,8),layout='constrained');cmap=plt.get_cmap('viridis').copy();cmap.set_bad('#dddddd');im=ax.imshow(h.to_numpy(),aspect='auto',vmin=0,vmax=100,cmap=cmap)
    ax.set_xticks(range(5),STAGES);starts=np.r_[0,np.cumsum([EXPECTED[k] for k in COHORTS])];ax.set_yticks((starts[:-1]+starts[1:]-1)/2,[f'{DSNAMES[k]} ({EXPECTED[k]})' for k in COHORTS]);
    for k in starts[1:-1]:ax.axhline(k-.5,color='white',lw=1.2)
    ax.tick_params(axis='both',labelsize=10);ax.set_xlabel('Reference stage',fontsize=11);ax.set_ylabel('Participants grouped by cohort',fontsize=11);cb=fig.colorbar(im,ax=ax,label='Seed-mean F1 (%)',shrink=.65);cb.ax.tick_params(labelsize=9);cb.ax.yaxis.label.set_size(10);
    missing=int((st.support==0).sum())
    if missing:
        ax.legend(handles=[Patch(facecolor='#dddddd',edgecolor='#999999',label='No reference epochs')],loc='upper center',bbox_to_anchor=(.5,1.045),frameon=False,fontsize=9)
    mask_note=f'{missing} cells with no reference epochs are gray and masked only for visualization.' if missing else 'All participant-stage cells have reference support.'
    save(fig,'participant_stage_heatmap','BiGRU with partial CORAL: one row per participant, grouped by cohort. '+mask_note+' Primary macro-F1 retains the fixed five-class definition, including zero for absent classes.',supp)
    # Stage and temporal analysis: proposed model only, with pooled count matrices clearly labeled.
    conf=d['cohort_confusion_matrices.csv'];conf=conf[(conf.model=='bigru')&(conf.condition=='partial')];need(conf.groupby('seed')['count'].sum().to_dict()=={k:110060 for k in SEEDS},'Confusion epoch totals mismatch')
    mat=conf.groupby(['true_stage','predicted_stage'])['count'].sum().unstack().reindex(index=STAGES,columns=STAGES);need(mat.notna().all().all(),'Missing confusion cells');row=100*mat.div(mat.sum(axis=1),axis=0);src(row.reset_index(),'pooled_confusion_row_pct');src(mat.reset_index(),'pooled_confusion_counts_across_seeds')
    reg=d['cohort_region_metrics.csv'];reg=reg[(reg.model=='bigru')&(reg.condition.isin(CONDS))];src(reg,'proposed_cohort_region_metrics')
    fig,axs=plt.subplots(1,2,figsize=(7.1,3.25),layout='constrained');a,b=axs
    for j,c in enumerate(CONDS):
        z=s[(s.model=='bigru')&(s.condition==c)].iloc[0];a.bar(np.arange(5)+(j-1)*.24,[100*z[k+'_mean'] for k in F1],width=.23,yerr=[100*z[k+'_std'] for k in F1],capsize=2,color=COLORS[c],label=CNAMES[c],error_kw={'lw':.7})
    a.set_xticks(range(5),STAGES);a.set_ylim(0,105);a.set_ylabel('F1 (%)');a.legend(frameon=False,loc='upper left');panel(a,'A','Stage-wise performance')
    im=b.imshow(row.to_numpy(),vmin=0,vmax=100,cmap='Blues');b.set_xticks(range(5),STAGES);b.set_yticks(range(5),STAGES);b.set(xlabel='Predicted stage',ylabel='Reference stage');panel(b,'B','Partial CORAL confusion (%)')
    for i in range(5):
        for j in range(5):b.text(j,i,f'{row.iloc[i,j]:.1f}',ha='center',va='center',color='white' if row.iloc[i,j]>55 else 'black',fontsize=7)
    fig.colorbar(im,ax=b,shrink=.8);save(fig,'stage_classification','A: equal-cohort participant-balanced stage F1 means and sample SD over five seeds, proposed model across alignments. B: row-normalized pooled epoch confusion matrix summed over five seeds; each underlying epoch appears once per seed, so the counts are not independent observations and are not the primary participant-balanced metric.')
    acq=d['publication_external_acquisition'];table(acq,'external_cohort_characteristics');src(acq,'external_cohort_characteristics_with_acquisition')
    from .publication_metadata import metadata_tables
    metadata_tables(d, table, src)
    from .publication_training import training_tables
    training_tables(d, table, src)
    stage=ext[['model','condition']].copy();stage['model']=stage.model.map(NAMES);stage['condition']=stage.condition.map(CNAMES)
    for k,label in zip(F1,STAGES):stage[label+' (%)']=[fmt(a,b) for a,b in zip(ext[k+'_mean_pct'],ext[k+'_std_pct'])]
    table(stage,'stage_f1')
    stats=d['paired_macro_f1_statistics.csv'];stats=stats[(stats.population=='strict_qc')&~stats.contrast.str.contains('deep',case=False)];table(stats,'exploratory_paired_statistics_original_family')
    # Do not combine old multiplicity family with newly selected benchmark comparisons.
    sel=d['paired_effects.csv'];table(sel[sel.comparison.isin(['bigru_partial_vs_frozen','bigru_matched_vs_frozen'])],'selected_deep_paired_effects')
    from .publication_final import principal_effects, manuscript_inventory
    principal_effects(d, table, src)
    from .publication_experiments import extension_tables
    from .publication_review import extend_timing_table, review_tables
    def extension_table(frame,name):
        if name=='boas_matched_efficiency': frame=extend_timing_table(frame,d,src)
        table(frame,name)
    extension_tables(d, extension_table, src)
    review_tables(d, table, src)
    from .publication_development import development_tables
    development_tables(d, table, src)
    heterogeneity_panels(d, save, table, src, panel, supp)
    kc=d['cohort_seed_metrics.csv'].query("population == 'strict_qc'").groupby(['dataset','model','condition'],as_index=False).cohen_kappa.mean().rename(columns={'cohen_kappa':'cohen_kappa_mean'})
    kappa_panels(s, kc, p, alias, save, table, src, panel, supp)
    efficiency_robustness_panels(d, save, table, src, panel, supp)
    methodology_panels(save, table, src)
    (out/'figure_captions.md').write_text('# Publication figure captions (draft)\n\n'+'\n'.join(captions),encoding='utf-8')
    (out/'NOTES.md').write_text('''# Interpretation and units\n\nStrict-QC external population, 108 recordings and 101 cohort-specific participants; 110,060 unique epochs. Participant results are seed averages (five fixed seeds), not independent seed-participant observations. Main comparison is equal-cohort weighted. Performance tables report mean (sample SD across five seeds). Percentages and percentage-point differences are labeled; kappa is a coefficient. Published benchmark architectures are adaptations. Partial CORAL is unsupervised target-cohort calibration, not strict zero-shot. The external analyses are exploratory. Conditional intervals do not establish new-cohort generalization. The exploratory Holm values retain the original test family; selected DeepSleepNet contrasts are kept separately, with no new adjusted p-values. Participant aliases replace original identifiers but are not proof of de-identification; review before sharing. No training or inference was run. Figure numbers are not final. Source comparison uses 25 audited held-out prediction files (35 model-seed evaluations including historical DeepSleepNet and MLP), with epoch identity and registered checkpoint identity checks. Validation macro-F1 is read from archived summaries; frozen DeepSleepNet validation selection remains registry-pinned. Calibration ranking is recomputed from saved participant metrics; no raw EEG or checkpoint binaries are loaded. Additional source input hashes are pinned in configs/publication_source_inputs.json.\n\nAcquisition metadata in the cohort table is curated from the earlier local native-file and sidecar audits; it is not inferred from harmonized arrays. All inputs were harmonized to 128 Hz. BOAS PSG sidecars report 256 Hz and M1 (left mastoid); the preprocessing selects six PSG EEG channels without explicit re-referencing. The distributed PID grouping gives 100 distinct identifiers, whereas the dataset README reports 108 individuals. Source counts use the registered train/validation geometry and audited held-out labels, cross-checked against the frozen preprocessing manifest. External native rates remain curated except the EESM23 inventory check; they are not established by resampled arrays. ANPHY TP9/TP10 are reference proxies, not confirmed A1/A2 equivalents; EESM17 and EESM23 use reconstructed mastoid derivations, whose exact equivalence is not independently certified. Direct cross-mastoid describes the available selected derivation, not the original hardware reference. Native reference for ANPHY is not established by these audits. The compact LaTeX cohort table reports acquisition and sample counts; the CSV retains stage composition and transition metrics. Statistical TeX combines interval bounds and participant counts (R = raw, F = full CORAL, P = partial CORAL; N + = improved participants; Cohorts + = improved cohorts; intervals conditional on observed cohorts); full numeric CSVs retain the original exploratory test family and separate selected DeepSleepNet comparisons. Kappa display uses three decimals; numerical CSVs retain precision. Training metadata replay instantiates frozen architecture definitions on CPU for parameter counting; no trained model is loaded or prediction inference performed. The active pretraining count excludes unused temporal layers, and temporal optimization excludes the auxiliary head and any frozen encoder. BiGRU batch unit is one contiguous segment; benchmark joint training uses sequences (short tails retained). All use AdamW and weighted cross-entropy; detailed learning rates, scheduler and stopping settings, dropout and parameter breakdowns are in source_data. CNN and residual controls save checkpoints only for a validation macro-F1 gain greater than 0.001, whereas adapted benchmark checkpoints save the strict maximum and use 0.001 for patience. CNN settings are from fixed archived L1 code and history; its summary does not pin that script. Phase manifests are locally checksum-pinned evidence, not independently registered for every phase. Principal checkpoints are hashed when available; absent binaries are explicitly labeled as historical local verification only.\n''',encoding='utf-8')
    manuscript_inventory(out, captions)
    with (out/'NOTES.md').open('a',encoding='utf-8') as f:
        f.write('\nPrincipal paired effects are exported together for display only; historical Holm and selected DeepSleepNet inference families are not merged. Figure S5 masks missing stages only when present. Optional source-only gap and matched timing tables, if present, are replayed from a separate local completion manifest; they do not replace historical external timing or change primary results. No inference is performed in the publication builder itself.\n')
    with (out/'NOTES.md').open('a',encoding='utf-8') as f:
        f.write('\nAnnotation sensitivity: RichSleep alone and RichSleep plus ANPHY are excluded retrospectively from frozen predictions. Conditional intervals use 20,000 shared within-cohort participant bootstrap draws (seed 2025), fixed training seeds and donor transforms; no covariance refitting or confirmatory testing. Missing intervals in the robustness table were not computed. Full precision and negative-transfer denominators are in source_data/annotation_sensitivity_populations.csv.\n')
    with (out/'NOTES.md').open('a',encoding='utf-8') as f:
        f.write('\nScientific review V6: exact enumeration of 46,656 ordered cohort resamples preserves within-cohort dependencies of frozen effects. Intervals are exploratory and conditional on frozen predictions, with no covariance refitting; six availability-selected cohorts do not establish population-level inference. LOCO denotes leave-one-cohort-out. Timing ratios are comparator duration divided by CNN--BiGRU duration at the same repeat index, not randomized paired runs; full precision, CV and ratio variability are exported. Architecture details are transcribed from checksum-pinned source definitions and supplemented with verified training configuration.\n')
    with (out/'NOTES.md').open('a',encoding='utf-8') as f:
        f.write('\nTable S13: historical BOAS validation screening, pooled epochs; mean (sample SD), five seeds for weighting/CNN and matched seeds 7 and 2025 for exploratory temporal variants. L1 is reused as the standard CNN reference. Individual screening runs report no test access, but a preliminary evaluation accessed the internal test partition on 25 November 2026 before later screening. Independence of design decisions from earlier test results cannot be established. No new training, inference or statistical equivalence claim.\n')
    outputs={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
    (out/'PUBLICATION_COMPLETED.json').write_text(json.dumps(dict(status='PUBLICATION_CONSOLIDATED_V7',population='strict_qc',training=False,inference=False,additional_source_experiment_replayed=('publication_gap_per_seed' in d),inputs=fingerprints,visualization_sha256=sha(Path(__file__)),outputs=outputs),indent=2)+'\n')
    print('Figures:',len(captions),'| Tables:',len(list(tables.glob('*.csv'))),'| Output:',out,flush=True)
    print('PUBLICATION_CONSOLIDATED_V7',flush=True)


def generate(root):
    root=Path(root).resolve();print('=== VERIFY PUBLICATION INPUTS ===',flush=True)
    d,f=load_data(root);out=root/'outputs/publication'/stamp();build(root,out,d,f)


def install(root):
    root=Path(root).resolve();step=root/'scripts/05_results.py';module=root/'src/visualization.py';readme=root/'README.md';docs=root/'docs/PIPELINE.md'
    old=step.read_text();anchor='    a=p.parse_args()\n';need(old.count(anchor)==1 and 'if a.mode=="saved":' in old and '--publication' not in old,'Unexpected or already updated Step 05')
    need(not module.exists(),'Visualization module already exists; refusing overwrite')
    new=old.replace(anchor,'    p.add_argument("--publication",action="store_true",help="Generate publication figures and tables from verified frozen results")\n'+anchor+'    if a.publication:\n        if a.mode != "saved": p.error("--publication requires saved mode")\n        from src.visualization import generate\n        generate(ROOT)\n        return\n')
    compile(new,str(step),'exec');code=Path(__file__).read_bytes();compile(code,str(module),'exec')
    addition='\n## Publication figures and tables\n\n```bash\npython -B -u scripts/05_results.py --publication\n```\n\nReads checksum-verified canonical external metrics and selected registered analyses; produces PDF, SVG, 600-DPI PNG, CSV and LaTeX tables, plot source data, captions and a checksum manifest in a new timestamped directory under `outputs/publication/`. No new training or inference. Participant metrics are averaged over the five seeds before subject-level plots. Publication generation is separate from fresh source evaluation.\n'
    backup=root/'archive/maintenance_code'/('publication_'+stamp());backup.mkdir(parents=True,exist_ok=False)
    originals={p:p.read_bytes() for p in [step,readme,docs]}
    for p,data in originals.items(): (backup/p.name).write_bytes(data)
    try:
        with module.open('xb') as f:f.write(code)
        step.write_text(new,encoding='utf-8')
        for p in [readme,docs]:p.write_bytes(originals[p]+addition.encode())
    except BaseException:
        for p,data in originals.items():p.write_bytes(data)
        if module.exists():module.unlink()
        raise
    print('Installed src/visualization.py; updated Step 05, README and PIPELINE.md')
    print('Backups:',backup)


if __name__=='__main__':
    install(Path.cwd())
