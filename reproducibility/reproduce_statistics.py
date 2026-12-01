#!/usr/bin/env python3
"""Recompute frozen-prediction AP, CGM intervals, and paired gap CI.

This reproduces statistics from saved labels, predictions, weights and cluster
IDs. It does not reconstruct annotations/splits, train heads, or recalculate
embeddings. The cgm() variance calculation is copied from the frozen
scripts/run_performance_gate.py implementation (source hash is in the manifest).
"""
from __future__ import annotations
import hashlib, importlib.metadata as md, json, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score

HERE=Path(__file__).resolve().parent
DATA=HERE/'frozen_test_bundle.npz'
OUT=HERE/'reproduced'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def cgm(values, group, arch, component, weights, alpha=.05):
    """Frozen two-way CGM interval for signed weighted group mean or paired contrast."""
    v=np.asarray(values,float);g=np.asarray(group);a=np.asarray(arch).astype(str);c=np.asarray(component).astype(str);w=np.asarray(weights,float)
    valid=np.isfinite(v)&np.isfinite(w)&(w>0)
    v,g,a,c,w=v[valid],g[valid],a[valid],c[valid],w[valid]
    if len(v)==0:return {"status":"INVALID_NO_ROWS"}
    score=w*v
    ag=pd.Series(score).groupby(a).sum().to_numpy();cg=pd.Series(score).groupby(c).sum().to_numpy()
    ix=pd.Series(score).groupby(pd.Series(a)+"\x1f"+pd.Series(c)).sum().to_numpy()
    Ga,Gc=len(ag),len(cg)
    if Ga<2 or Gc<2:return {"status":"INCONCLUSIVE_VARIANCE","G_arch":Ga,"G_component":Gc}
    va=Ga/(Ga-1)*float(ag@ag);vc=Gc/(Gc-1)*float(cg@cg);vi=len(ix)/(len(ix)-1)*float(ix@ix) if len(ix)>1 else 0.
    var=va+vc-vi
    if not np.isfinite(var) or var<0:return {"status":"INCONCLUSIVE_VARIANCE","variance":var,"V_arch":va,"V_component":vc,"V_intersection":vi,"G_arch":Ga,"G_component":Gc}
    df=min(Ga,Gc)-1;mean=float(score.sum());se=float(np.sqrt(var));crit=float(student_t.ppf(1-alpha/2,df))
    return {"status":"OK","estimate":mean,"variance":var,"se":se,"df":df,"critical_value":crit,
            "ci_lower":mean-crit*se,"ci_upper":mean+crit*se,"ci_halfwidth":crit*se,
            "V_arch":va,"V_component":vc,"V_intersection":vi,"G_arch":Ga,"G_component":Gc}

def ap_per_protein(y,p):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.asarray([average_precision_score(yi,pi) for yi,pi in zip(y,p)],float)

def interval_delta(ap, mask_core, mask_seen, weights, arch, comp, alpha=.05):
    ic=np.flatnonzero(mask_core);is_=np.flatnonzero(mask_seen)
    wc=np.asarray(weights[ic],float);ws=np.asarray(weights[is_],float)
    keepc=wc>0;keeps=ws>0
    ic,wc=ic[keepc],wc[keepc];is_,ws=is_[keeps],ws[keeps]
    if not len(ic) or not len(is_):return {"status":"INVALID_NO_POSITIVE_WEIGHT_GROUP"}
    wc=wc/wc.sum();ws=ws/ws.sum()
    mc=float(np.sum(ap[ic]*wc));ms=float(np.sum(ap[is_]*ws));delta=ms-mc
    centered=np.r_[ap[ic]-mc,-(ap[is_]-ms)]
    ww=np.r_[wc,ws];gg=np.r_[np.zeros(len(ic),int),np.ones(len(is_),int)]
    aa=np.r_[np.asarray(arch)[ic],np.asarray(arch)[is_]]
    cc=np.r_[np.asarray(comp)[ic],np.asarray(comp)[is_]]
    fit=cgm(centered,gg,aa,cc,ww,alpha)
    if fit['status']=='OK':
        fit['estimate']=delta;fit['ci_lower']=delta-fit['critical_value']*fit['se'];fit['ci_upper']=delta+fit['critical_value']*fit['se']
    fit.update({'weighted_ap_core':mc,'weighted_ap_seen':ms,'n_core_positive_weight':len(ic),'n_seen_positive_weight':len(is_),
                'ess_core':float(1/np.sum(wc**2)),'ess_seen':float(1/np.sum(ws**2))})
    return fit

def main():
    if not DATA.is_file():
        raise SystemExit(f"Missing {DATA.name}. Download the inputs as described in README.md.")
    OUT.mkdir(exist_ok=True)
    z=np.load(DATA,allow_pickle=False)
    n=len(z['accessions']); group=z['group'].astype(str);core=group=='core_sdua';seen=group=='seen_reference'
    if int(core.sum())!=406 or int(seen.sum())!=466 or len(np.unique(z['accessions']))!=872:raise RuntimeError('frozen cohort invariant failure')
    if len(np.unique(z['GO_terms']))!=371 or z['y'].shape!=(872,371):raise RuntimeError('label shape/order invariant failure')
    if not np.isfinite(z['overlap_weight']).all():raise RuntimeError('non-finite weights')
    if not all(np.isfinite(z[k]).all() for k in z.files if k.endswith('_pred')):raise RuntimeError('non-finite scores')
    results=[];contrasts=[];paired=[]
    model_keys={k[:-5]:k for k in z.files if k.endswith('_pred')}
    for model,key in model_keys.items():
        if model.startswith('E1_ECOD_') or model.startswith('E2_ECOD_'):
            continue # ECOD predictions are only evaluated on their frozen selected intersection.
        pred=z[key];ap=ap_per_protein(z['y'],pred)
        for g,mask in [('core_sdua',core),('seen_reference',seen)]:
            w=z['overlap_weight'][mask].astype(float);positive=w>0;wn=w[positive]/w[positive].sum()
            arch=z['pfam_architecture'][mask].astype(str);comp=z['sequence_component'][mask].astype(str)
            results.append({'analysis':'full_primary','model':model,'group':g,'n':int(mask.sum()),'positive_weight_n':int(positive.sum()),
              'architectures':int(len(np.unique(arch))),'components':int(len(np.unique(comp))),
              'raw_protein_mean_AP':float(ap[mask].mean()),'weighted_AP':float(np.sum(wn*ap[mask][positive])),
              'ESS':float(1/np.sum(wn**2))})
        fit=interval_delta(ap,core,seen,z['overlap_weight'],z['pfam_architecture'],z['sequence_component'])
        contrasts.append({'analysis':'full_primary','model':model,'alpha':.05,**fit})

    # M1/M2 Bonferroni corroboration intervals: two-sided alpha=.025.
    for model in ['M1_Pfam_bag','M2_Pfam_bag_order']:
        ap=ap_per_protein(z['y'],z[model+'_pred'])
        fit=interval_delta(ap,core,seen,z['overlap_weight'],z['pfam_architecture'],z['sequence_component'],alpha=.025)
        contrasts.append({'analysis':'corroboration_97_5','model':model,'alpha':.025,**fit})

    # Paired 650M−8M difference in weighted seen−core gaps, on accession-aligned rows.
    ap8=ap_per_protein(z['y'],z['M3_ESM2_8M_pred']);ap650=ap_per_protein(z['y'],z['ESM2_650M_post_gate_pred'])
    pair_delta=ap650-ap8
    fit=interval_delta(pair_delta,core,seen,z['overlap_weight'],z['pfam_architecture'],z['sequence_component'])
    paired.append({'contrast':'(ESM2-650M seen−core gap) − (ESM2-8M seen−core gap)','alpha':.05,**fit})

    selected=z['ecod_selected_intersection'].astype(bool)
    # Post-outcome exploratory Pfam M1/M2 on the frozen ECOD-selected 229/309 intersection.
    for model in ['M1_Pfam_bag','M2_Pfam_bag_order']:
        ap=ap_per_protein(z['y'],z[model+'_pred'])
        cm=core&selected;sm=seen&selected;mask=cm|sm
        fit=interval_delta(ap,cm,sm,z['overlap_weight'],z['pfam_architecture'],z['sequence_component'])
        for g,gm in [('core_sdua',cm),('seen_reference',sm)]:
            raww=z['overlap_weight'][gm];pos=raww>0;wn=raww[pos]/raww[pos].sum()
            results.append({'analysis':'matched_pfam_post_outcome','model':model,'group':g,'n':int(gm.sum()),'positive_weight_n':int(pos.sum()),
              'architectures':int(np.unique(z['pfam_architecture'][gm]).size),'components':int(np.unique(z['sequence_component'][gm]).size),
              'raw_protein_mean_AP':float(ap[gm].mean()),'weighted_AP':float(np.sum(wn*ap[gm][pos])),'ESS':float(1/np.sum(wn**2))})
        contrasts.append({'analysis':'matched_pfam_post_outcome','model':model,'alpha':.05,**fit})

    # Existing ECOD selected-intersection E1/E2 and reused ESM2-8M: use ECOD H architecture clusters.
    ecod_cluster=z['ecod_architecture'].astype(str)
    for model in ['E1_ECOD_H_bag','E2_ECOD_H_bag_order','M3_ESM2_8M']:
        ap=ap_per_protein(z['y'],z[model+'_pred'])
        cm=core&selected;sm=seen&selected
        fit=interval_delta(ap,cm,sm,z['overlap_weight'],ecod_cluster,z['sequence_component'])
        contrasts.append({'analysis':'existing_ecod_selected_intersection','model':model,'alpha':.05,**fit})

    pd.DataFrame(results).to_csv(OUT/'reproduced_group_metrics.csv',index=False)
    pd.DataFrame(contrasts).to_csv(OUT/'reproduced_contrasts.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'reproduced_paired_gap_contrasts.csv',index=False)

    # Compare against reference values generated from frozen result artifacts; tolerate AP implementation roundoff only.
    refs=pd.read_csv(HERE/'frozen_reference_results.csv')
    calc=[]
    def get_contrast(analysis,model):
        return next(r for r in contrasts if r['analysis']==analysis and r['model']==model)
    for r in refs.itertuples(index=False):
        if r.analysis=='full_primary':
            got=get_contrast('full_primary',r.model)
            value=got[r.metric]
        elif r.analysis=='corroboration_97_5':
            got=get_contrast('corroboration_97_5',r.model);value=got[r.metric]
        elif r.analysis=='paired_650m_minus_8m':
            got=paired[0];value=got[r.metric]
        elif r.analysis=='matched_pfam_post_outcome':
            got=get_contrast('matched_pfam_post_outcome',r.model);value=got[r.metric]
        elif r.analysis=='existing_ecod_selected_intersection':
            got=get_contrast('existing_ecod_selected_intersection',r.model);value=got[r.metric]
        else:raise RuntimeError('unknown reference analysis '+r.analysis)
        diff=abs(float(value)-float(r.value));passed=diff<=float(r.tolerance)
        calc.append({'analysis':r.analysis,'model':r.model,'metric':r.metric,'reference':float(r.value),'recomputed':float(value),'abs_difference':diff,'tolerance':float(r.tolerance),'status':'PASS' if passed else 'FAIL','source_file':r.source_file})
    checks=pd.DataFrame(calc);checks.to_csv(OUT/'numeric_regression_check.csv',index=False)
    run={'status':'PASS' if checks.status.eq('PASS').all() else 'FAIL','scope':'frozen-prediction statistical reproduction; no training or embedding reconstruction',
      'command':'python reproduce_statistics.py','python':platform.python_version(),
      'dependencies':{x:md.version(x) for x in ['numpy','pandas','scipy','scikit-learn']},
      'inputs':{'frozen_test_bundle.npz_sha256':sha(DATA),'frozen_reference_results.csv_sha256':sha(HERE/'frozen_reference_results.csv')},
      'source_method':'scripts/run_performance_gate.py:cgm and interval_delta; cgm function copied verbatim except docstring/formatting; paired gap uses accession-aligned AP difference with same routine',
      'tolerance_policy':'1e-6 for AP and interval endpoints; 1e-12 for variance components/SE/df when expected reference precision supports it; per-row tolerances are recorded in reference CSV',
      'checks':{'n':len(checks),'pass':int(checks.status.eq('PASS').sum()),'fail':int(checks.status.eq('FAIL').sum())},
      'variance_decomposition_ESM2_8M':get_contrast('full_primary','M3_ESM2_8M'),
      'paired_650m_minus_8m':paired[0],
      'limitations':['Does not reconstruct Swiss-Prot/GOA/Pfam/ECOD data processing, split graph, train/validation embeddings or fitted heads.','ECOD reproduction is restricted to saved selected-intersection predictions and requires the included ECOD H-architecture IDs; it does not reproduce ECOD feature construction or head fitting.','Intervals condition on saved predictions, labels, fixed weights and cluster IDs.']}
    (OUT/'reproduction_run_manifest.json').write_text(json.dumps(run,indent=2)+'\n')
    if run['status']!='PASS':raise SystemExit('NUMERIC_REGRESSION_FAILED')
    print(json.dumps(run['checks'],indent=2))

if __name__=='__main__':main()
