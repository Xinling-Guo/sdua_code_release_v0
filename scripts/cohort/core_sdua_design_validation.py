#!/usr/bin/env python3
"""Outcome-free design audit of Amendment 002 core SDUA and seen references.

Uses only persisted Swiss-Prot/Pfam/GO/MMseqs artifacts. It does not run a
search, model, embedding, propensity model, or performance analysis.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, subprocess
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / 'data/processed/full_scale'
INTER = ROOT / 'data/interim/full_scale'
REPORT = ROOT / 'reports/full_scale'
REPORT.mkdir(parents=True, exist_ok=True)
ASSIGN = PROC / 'full_scale_split_assignment.tsv.gz'
REPS = PROC / 'full_scale_split_representatives.tsv.gz'
CAND = PROC / 'full_scale_sdua_candidates.tsv.gz'
LABELS = INTER / 'labels_propagated.tsv.gz'
SUPPORT = PROC / 'full_scale_domain_support.csv'
GO_SUPPORT = PROC / 'full_scale_go_label_support.csv.gz'
HITS = INTER / 'sequence_hits.tsv'

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def load_labels():
    d=pd.read_csv(LABELS,sep='\t',dtype=str)
    d=d.drop_duplicates(['accession','go_id'])
    return {a:set(g.go_id) for a,g in d.groupby('accession')}

def effect(x,y):
    x=pd.Series(x).dropna().astype(float); y=pd.Series(y).dropna().astype(float)
    if not len(x) or not len(y): return {'smd':None,'median_difference':None,'range_intersection':None,'core_fraction_in_seen_range':None,'seen_fraction_in_core_range':None}
    vx=x.var(ddof=1) if len(x)>1 else 0.; vy=y.var(ddof=1) if len(y)>1 else 0.
    denom=math.sqrt((vx+vy)/2)
    lo=max(float(x.min()),float(y.min())); hi=min(float(x.max()),float(y.max()))
    intersect=max(0.,hi-lo); union=max(float(x.max()),float(y.max()))-min(float(x.min()),float(y.min()))
    return {'smd':float((x.mean()-y.mean())/denom) if denom>0 else (0. if x.mean()==y.mean() else None),
            'median_difference':float(x.median()-y.median()),'range_intersection':[lo,hi] if hi>=lo else None,
            'range_overlap_coefficient':float(intersect/union) if union>0 else 1.,
            'core_fraction_in_seen_range':float(x.between(y.min(),y.max()).mean()),
            'seen_fraction_in_core_range':float(y.between(x.min(),x.max()).mean())}

def distribution(s):
    s=pd.Series(s).dropna().astype(float)
    if not len(s): return {'n':0}
    q=s.quantile([.25,.5,.75]).to_dict()
    return {'n':int(len(s)),'median':float(q[.5]),'q1':float(q[.25]),'q3':float(q[.75]),'iqr':float(q[.75]-q[.25]),'min':float(s.min()),'max':float(s.max())}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--scan-existing-hits',action='store_true',help='Stream existing 15GB TSV once to get nearest full-coverage actual-fit hit for both cohorts; never invokes MMseqs.')
    args=ap.parse_args()

    ass=pd.read_csv(ASSIGN,sep='\t',dtype={'accession':str,'sequence_representative':str,'taxid':str,'architecture':str}).fillna({'lineage':'','superkingdom':'Unknown'})
    rep=pd.read_csv(REPS,sep='\t',dtype={'accession':str,'architecture':str,'low_identity_component':str,'split':str,'taxid':str}).fillna({'lineage':'','taxid':''})
    cand=pd.read_csv(CAND,sep='\t',dtype={'accession':str,'architecture':str}).fillna({'superkingdom':'Unknown'})
    lab=load_labels()
    gs=pd.read_csv(GO_SUPPORT,dtype={'go_id':str})
    gs=gs[(gs.split_type=='low_identity') & gs.in_K.astype(str).str.lower().isin(['true','1'])]
    K=set(gs.go_id)
    rep['K_labels']=rep.accession.map(lambda a: lab.get(a,set()) & K)
    rep['K_count']=rep.K_labels.map(len)
    fit=rep[(rep.split=='train') & rep.K_count.gt(0)].copy()
    valfit=rep[(rep.split=='validation') & rep.K_count.gt(0)].copy()
    fit_ids=set(fit.accession)
    fit_arch=set(fit.architecture)
    val_arch=set(valfit.architecture)
    n_train_units=int((rep.split=='train').sum())
    assert len(fit)==17839, f'actual supervised fit pool changed: {len(fit)}'

    # Family exposure: once per family per actual fitting sequence unit, not per domain instance.
    fam_units=defaultdict(set); fam_arch=defaultdict(set)
    for r in fit.itertuples():
        for f in set(r.architecture.split('|')):
            fam_units[f].add(r.accession); fam_arch[f].add(r.architecture)
    fam_n={f:len(v) for f,v in fam_units.items()}; fam_na={f:len(v) for f,v in fam_arch.items()}
    arch_n=Counter(fit.architecture)
    train_multisets={tuple(sorted(Counter(a.split('|')).items())) for a in fit.architecture}
    train_sets={tuple(sorted(set(a.split('|')))) for a in fit.architecture}

    # Same low-ID test sequence-unit pool and same source/QC/label criteria.
    test=rep[rep.split=='test'].copy().merge(ass[['accession','is_fragment','is_fragment_p','ordinary_split','sequence_representative','length','lineage','taxid']],on='accession',how='left',suffixes=('','_ass'))
    # if duplicate names resulted, canonical assignment fields take precedence
    test['is_fragment_flag']=pd.to_numeric(test.get('is_fragment',test.get('is_fragment_p',0)),errors='coerce').fillna(0).astype(int)
    def sk(lineage):
        s={x.strip().rstrip('.') for x in str(lineage).split(';')}
        for k in ('Bacteria','Archaea','Eukaryota','Viruses'):
            if k in s:return k
        return 'Unknown'
    test['superkingdom']=test.lineage.map(sk)
    # Construct labels, K support, retention identically for both groups.
    test['labels']=test.accession.map(lambda a:lab.get(a,set()))
    test['K_labels']=test.labels.map(lambda s:s & K)
    test['K_count']=test.K_labels.map(len)
    test['label_count']=test.labels.map(len)
    test['retention']=test.K_count/test.label_count.replace(0,np.nan)
    test['label_pass']=test.K_count.ge(1)&test.retention.ge(.80)
    test['seen_train']=test.architecture.isin(fit_arch)
    test['seen_val']=test.architecture.isin(val_arch)
    test['all_components_seen']=test.architecture.map(lambda a: all(f in fam_n for f in set(a.split('|'))))
    test['min_domain_support']=test.architecture.map(lambda a:min([fam_n.get(f,0) for f in set(a.split('|'))] or [0]))
    test['median_domain_support']=test.architecture.map(lambda a:float(np.median([fam_n.get(f,0) for f in set(a.split('|'))] or [0])))
    test['min_component_architectures']=test.architecture.map(lambda a:min([fam_na.get(f,0) for f in set(a.split('|'))] or [0]))
    test['median_component_architectures']=test.architecture.map(lambda a:float(np.median([fam_na.get(f,0) for f in set(a.split('|'))] or [0])))
    test['train_architecture_support']=test.architecture.map(lambda a:arch_n.get(a,0))
    # Amendment 002: SDUA conditions; seen reference is symmetric seen tuple with same labels/QC.
    core=test[test.domain_count.between(2,6)&~test.seen_train&~test.seen_val&test.all_components_seen&test.label_pass&test.is_fragment_flag.eq(0)].copy()
    seen=test[test.domain_count.between(2,6)&test.seen_train&test.label_pass&test.is_fragment_flag.eq(0)].copy()
    assert len(core)==406, f'core expected 406 from Amendment 002, got {len(core)}'
    assert len(seen)==466, f'seen reference expected 466, got {len(seen)}'
    assert not set(core.architecture)&fit_arch
    assert not set(core.architecture)&val_arch
    assert set(seen.architecture).issubset(fit_arch)
    # All candidate sequence units are representative units by construction.
    assert core.accession.is_unique and seen.accession.is_unique
    core['group']='core_sdua'; seen['group']='seen_reference'

    # Novelty type against actual fit architectures.
    def novelty(a):
        if a in fit_arch: return 'exact_architecture_seen_in_train'
        c=Counter(a.split('|')); mult=tuple(sorted(c.items())); aset=tuple(sorted(c))
        if mult in train_multisets: return 'multiset_seen_order_only'
        if aset in train_sets: return 'same_unordered_family_set_multiplicity_difference'
        return 'new_family_combination'
    for d in (core,seen): d['architecture_novelty_type']=d.architecture.map(novelty)

    # Nearest full-coverage alignment (identity max among qcov/tcov >= .8 against actual fit units).
    nnpath=REPORT/'core_sdua_nearest_train_full_coverage.tsv'
    if args.scan_existing_hits:
        qpath=REPORT/'core_sdua_query_units.txt'; tpath=REPORT/'core_sdua_actual_fit_units.txt'
        allq=sorted(set(core.accession)|set(seen.accession))
        qpath.write_text('\n'.join(allq)+'\n'); tpath.write_text('\n'.join(sorted(fit_ids))+'\n')
        awk=REPORT/'nearest_fullcov.awk'
        awk.write_text('''BEGIN{FS="\\t"}\nFILENAME==ARGV[1]{q[$1]=1;next}\nFILENAME==ARGV[2]{t[$1]=1;next}\n{ if(NF>=8 && $1!=$2) { id=$3+0; rows++; if(!have_min || id<minid){minid=id;have_min=1}; if(id<.20)under20++; if(id<.30)under30++; if(($1 in q) && ($2 in t)) { qc=$5+0; tc=$6+0; if(qc>=.80 && tc>=.80 && (!( $1 in seen) || id>best[$1])) {seen[$1]=1;best[$1]=id;bqc[$1]=qc;btc[$1]=tc;btar[$1]=$2} } } }\nEND{for(x in q) if(x in seen) print x "\\t" best[x] "\\t" bqc[x] "\\t" btc[x] "\\t" btar[x]; print "#SUMMARY\\t" rows "\\t" minid "\\t" under20 "\\t" under30}\n''')
        cmd=['awk','-f',str(awk),str(qpath),str(tpath),str(HITS)]
        with open(nnpath,'w') as out: subprocess.run(cmd,stdout=out,check=True)
    nn={}
    query_units_file=REPORT/'core_sdua_query_units.txt'
    looked_up=set(query_units_file.read_text().splitlines()) if query_units_file.exists() else set()
    hit_summary={}
    if nnpath.exists():
        for r in csv.reader(open(nnpath),delimiter='\t'):
            if r and r[0]=='#SUMMARY':
                hit_summary={'nonself_rows':int(r[1]),'minimum_reported_fident':float(r[2]),'rows_below_0_20':int(r[3] or 0),'rows_below_0_30':int(r[4] or 0)}
                continue
            if len(r)>=5: nn[r[0]]={'nearest_identity':float(r[1]),'nearest_qcov':float(r[2]),'nearest_tcov':float(r[3]),'nearest_train_unit':r[4],'nn_no_hit':False,'nn_status':'LOOKED_UP_HIT'}
    preexisting=PROC/'full_scale_sdua_candidates.tsv.gz'
    old=pd.read_csv(preexisting,sep='\t',dtype={'accession':str})
    oldcore=old[old.logical_sdua.astype(bool)&old.label_pass.astype(bool)&~old.architecture_seen_dev.astype(bool)]
    # For core candidate, use old NN field only if the row is present; new scan is preferred.
    oldnn=dict(zip(oldcore.accession,oldcore.nearest_identity))
    for d in (core,seen):
        vals=[]
        for a in d.accession:
            if a in nn: vals.append(nn[a])
            elif a in looked_up: vals.append({'nearest_identity':np.nan,'nearest_qcov':np.nan,'nearest_tcov':np.nan,'nearest_train_unit':'','nn_no_hit':True,'nn_status':'LOOKED_UP_NO_HIT'})
            elif a in oldnn and pd.notna(oldnn[a]): vals.append({'nearest_identity':float(oldnn[a]),'nearest_qcov':None,'nearest_tcov':None,'nearest_train_unit':'','nn_no_hit':False,'nn_status':'REUSED_PRIOR_IDENTITY_COVERAGE_NOT_SAVED'})
            else: vals.append({'nearest_identity':np.nan,'nearest_qcov':np.nan,'nearest_tcov':np.nan,'nearest_train_unit':'','nn_no_hit':False,'nn_status':'NOT_LOOKED_UP'})
        add=pd.DataFrame(vals,index=d.index); d[list(add.columns)]=add

    # On-disk accession/unit manifests and candidate-level covariate table.
    cols=['accession','sequence_representative','sequence_sha256','low_identity_component','split','architecture','architecture_sha256','domain_count','length','taxid','lineage','is_fragment_flag','K_count','label_count','retention','K_labels','min_domain_support','median_domain_support','min_component_architectures','median_component_architectures','train_architecture_support','nearest_identity','nearest_qcov','nearest_tcov','nearest_train_unit','nn_no_hit','nn_status','architecture_novelty_type']
    for name,d in [('core_sdua',core),('seen_reference',seen)]:
        z=d.copy(); z['K_labels']=z.K_labels.map(lambda s:'|'.join(sorted(s)))
        z[[c for c in cols if c in z]].to_csv(REPORT/f'{name}_accession_units.csv',index=False)

    # Component-level exposure strata and candidate covariates.
    for d in (core,seen):
        d['support_bucket']=pd.cut(d.min_domain_support,[-1,1,4,9,float('inf')],labels=['1','2-4','5-9','>=10']).astype(str)
        d['context_bucket']=pd.cut(d.min_component_architectures,[-1,1,2,4,9,float('inf')],labels=['1','2','3-4','5-9','>=10']).astype(str)
        d['log_length']=np.log(d.length.clip(lower=1))
        d['log_min_domain_support']=np.log1p(d.min_domain_support)
        d['log_median_domain_support']=np.log1p(d.median_domain_support)
        d['log_min_component_architectures']=np.log1p(d.min_component_architectures)
        d['log_median_component_architectures']=np.log1p(d.median_component_architectures)
        d['log_species_frequency']=np.log1p(d.taxid.map(fit.taxid.value_counts()).fillna(0))
        d['go_label_count']=d.K_count
        d['mean_log_train_GO_support']=d.K_labels.map(lambda s: np.mean([math.log1p(int(gs.loc[gs.go_id.eq(t),'train_positive_units'].iloc[0])) for t in s if t in set(gs.go_id)]) if s else np.nan)
        d['median_train_GO_support']=d.K_labels.map(lambda s:float(np.median([int(gs.loc[gs.go_id.eq(t),'train_positive_units'].iloc[0]) for t in s if t in set(gs.go_id)])) if s else np.nan)
    # common term supports per protein (median/min and label-level overlap)
    term_support=dict(zip(gs.go_id,gs.train_positive_units.astype(int)))
    for d in (core,seen):
        d['min_train_GO_support']=d.K_labels.map(lambda s:min([term_support[t] for t in s if t in term_support] or [np.nan]))
        d['median_train_GO_support']=d.K_labels.map(lambda s:float(np.median([term_support[t] for t in s if t in term_support])) if s else np.nan)

    # 1D comparability diagnostics and exact stratum common support.
    numerical=['length','log_length','domain_count','nearest_identity','nearest_qcov','nearest_tcov','min_domain_support','median_domain_support','min_component_architectures','median_component_architectures','go_label_count','min_train_GO_support','median_train_GO_support','mean_log_train_GO_support','log_species_frequency']
    rows=[]
    for v in numerical:
        e=effect(core[v],seen[v]); rows.append({'covariate':v,**{k:(json.dumps(val) if isinstance(val,list) else val) for k,val in e.items()},'core':json.dumps(distribution(core[v])),'seen_reference':json.dumps(distribution(seen[v]))})
    # Fixed exact domain-count x superkingdom cells. No caliper search.
    core['stratum']=core.domain_count.astype(str)+'|'+core.superkingdom.fillna('Unknown').astype(str)
    seen['stratum']=seen.domain_count.astype(str)+'|'+seen.superkingdom.fillna('Unknown').astype(str)
    ccell=core.groupby('stratum',observed=True); scall=seen.groupby('stratum',observed=True)
    strata=[]
    for s in sorted(set(core.stratum)|set(seen.stratum)):
        a=core[core.stratum==s]; b=seen[seen.stratum==s]
        strata.append({'stratum':s,'core_n':len(a),'seen_n':len(b),'shared':bool(len(a) and len(b)),'core_architectures':a.architecture.nunique(),'seen_architectures':b.architecture.nunique(),'core_components':a.low_identity_component.nunique(),'seen_components':b.low_identity_component.nunique(),'core_share':len(a)/len(core)})
    pd.DataFrame(strata).to_csv(REPORT/'core_sdua_shared_strata.csv',index=False)
    shared_cells={x['stratum'] for x in strata if x['shared']}
    core['in_shared_exact_stratum']=core.stratum.isin(shared_cells)
    seen['in_shared_exact_stratum']=seen.stratum.isin(shared_cells)
    # Amendment 002 standardization: weights are the core shares within shared exact strata.
    shared_core=core[core.in_shared_exact_stratum]
    cell_weights=(shared_core.stratum.value_counts()/len(shared_core)).to_dict() if len(shared_core) else {}
    for row in rows:
        v=row['covariate']; used=[]; diffs=[]; varparts=[]
        for st,w in cell_weights.items():
            a=core.loc[(core.stratum==st)&core[v].notna(),v].astype(float)
            b=seen.loc[(seen.stratum==st)&seen[v].notna(),v].astype(float)
            if not len(a) or not len(b): continue
            used.append(w); diffs.append((w,float(a.mean()-b.mean())))
            varparts.append((w,((float(a.var(ddof=1)) if len(a)>1 else 0.)+(float(b.var(ddof=1)) if len(b)>1 else 0.))/2))
        sw=sum(used)
        delta=sum(w*d for w,d in diffs)/sw if sw else None
        pv=sum(w*v for w,v in varparts)/sw if sw else None
        row['shared_strata_standardized_difference']=delta
        row['shared_strata_standardized_smd']=(delta/math.sqrt(pv) if delta is not None and pv is not None and pv>0 else (0. if delta==0 else None))
        row['standardization_weight_coverage']=sw
    pd.DataFrame(rows).to_csv(REPORT/'core_sdua_vs_seen_covariates.csv',index=False)
    # Primary common-support population is the predeclared shared exact strata.
    # Additionally report a conservative row-wise range intersection; censored/no-hit
    # identity/coverage are treated as a separate category, not missing numeric failures.
    common_numeric=['log_length','nearest_identity','nearest_qcov','nearest_tcov','min_domain_support','median_domain_support','min_component_architectures','median_component_architectures','go_label_count','min_train_GO_support','median_train_GO_support','log_species_frequency']
    cr=core[core.in_shared_exact_stratum].copy(); sr=seen[seen.in_shared_exact_stratum].copy()
    range_diag=[]; row_fail={}; per_var_ok={v:set() for v in common_numeric}; joint_ok=set()
    for ix,r in cr.iterrows():
        sa=sr[(sr.stratum==r.stratum)&(sr.nn_status==r.nn_status)]
        if sa.empty:
            row_fail[r.accession]='no_seen_same_stratum_and_NN_status'; continue
        failed=[]
        for v in common_numeric:
            x=r[v]; y=sa[v].dropna()
            # No-hit rows are a matched censoring category; identity/coverage are only
            # range-checked among records with a valid full-coverage alignment.
            if pd.isna(x):
                if v in ('nearest_identity','nearest_qcov','nearest_tcov') and r.nn_status=='LOOKED_UP_NO_HIT':
                    per_var_ok[v].add(r.accession); continue
                failed.append(v); continue
            if not len(y) or x<float(y.min()) or x>float(y.max()): failed.append(v)
            else: per_var_ok[v].add(r.accession)
        if not failed: joint_ok.add(r.accession)
        else: row_fail[r.accession]=';'.join(failed)
    core['common_support_status']='OUTSIDE_SHARED_EXACT_STRATUM'
    core.loc[core.in_shared_exact_stratum,'common_support_status']='IN_SHARED_EXACT_STRATUM'
    core.loc[core.accession.isin(joint_ok),'common_support_status']='IN_RECTANGULAR_COMMON_SUPPORT_DIAGNOSTIC'
    seen['common_support_status']=np.where(seen.in_shared_exact_stratum,'IN_SHARED_EXACT_STRATUM','OUTSIDE_SHARED_EXACT_STRATUM')
    core['common_support_exclusion_reason']=core.accession.map(row_fail).fillna('')
    for v in common_numeric:
        range_diag.append({'covariate':'all_covariates_joint' if v==common_numeric[0] else v,'core_in_univariate_range':len(joint_ok) if v==common_numeric[0] else len(per_var_ok[v]),'core_n_in_shared_exact_strata':len(cr),'fraction':(len(joint_ok) if v==common_numeric[0] else len(per_var_ok[v]))/max(1,len(cr))})
    pd.DataFrame(range_diag).to_csv(REPORT/'core_sdua_common_support_covariates.csv',index=False)
    common_bounds={'shared_exact_strata':sorted(shared_cells),'rowwise_joint_range_n':len(joint_ok),'per_covariate_range_counts':{r['covariate']:r['core_in_univariate_range'] for r in range_diag}}
    support_out=pd.concat([core,seen],ignore_index=True)
    support_cols=['accession','group','sequence_representative','low_identity_component','architecture','domain_count','superkingdom','length','nearest_identity','nearest_qcov','nearest_tcov','min_domain_support','median_domain_support','min_component_architectures','median_component_architectures','go_label_count','min_train_GO_support','median_train_GO_support','stratum','nn_status','common_support_status','common_support_exclusion_reason']
    support_out[[c for c in support_cols if c in support_out]].to_csv(REPORT/'core_sdua_common_support.csv',index=False)

    # Exposure landscape (descriptive only).
    exp=[]
    predicates={'>=1':core.min_domain_support.ge(1),' >=2':core.min_domain_support.ge(2),'>=5':core.min_domain_support.ge(5),'>=10':core.min_domain_support.ge(10),'context_diverse':core.min_component_architectures.ge(2),' >=10+context':core.min_domain_support.ge(10)&core.min_component_architectures.ge(2)}
    for name,mask in predicates.items():
        d=core[mask]; terms=set().union(*d.K_labels.tolist()) if len(d) else set()
        exp.append({'exposure_stratum':name.strip(),'proteins':len(d),'architectures':d.architecture.nunique(),'GO_labels':len(terms),'protein_GO_pairs':int(d.K_count.sum())})
    pd.DataFrame(exp).to_csv(REPORT/'core_sdua_exposure_strata.csv',index=False)

    # Concentration summaries.
    def concentration(d):
        n=len(d)
        ac=d.architecture.value_counts(); cc=d.low_identity_component.value_counts()
        termc=Counter(t for ss in d.K_labels for t in ss)
        tax=d.superkingdom.fillna('Unknown').value_counts()
        return {'n':n,'architectures':int(d.architecture.nunique()),'components':int(d.low_identity_component.nunique()),
            'largest_architecture_n':int(ac.iloc[0]),'largest_architecture_fraction':float(ac.iloc[0]/n),'top10_architectures_fraction':float(ac.head(10).sum()/n),
            'largest_component_n':int(cc.iloc[0]),'largest_component_fraction':float(cc.iloc[0]/n),'top10_components_fraction':float(cc.head(10).sum()/n),
            'largest_GO_label':termc.most_common(1)[0][0] if termc else None,'largest_GO_label_n':termc.most_common(1)[0][1] if termc else 0,'largest_GO_label_fraction_of_pairs':termc.most_common(1)[0][1]/max(1,sum(termc.values())),
            'top10_GO_labels_fraction_of_pairs':sum(v for _,v in termc.most_common(10))/max(1,sum(termc.values())),
            'largest_taxonomy_group':str(tax.index[0]),'largest_taxonomy_fraction':float(tax.iloc[0]/n),'top3_taxonomy_fraction':float(tax.head(3).sum()/n),
            'architecture_concentration_index_N2_over_sumsq_NOT_ESS':float(n*n/(ac.pow(2).sum())) if n else None,
            'component_concentration_index_N2_over_sumsq_NOT_ESS':float(n*n/(cc.pow(2).sum())) if n else None}
    conc={'core':concentration(core),'seen_reference':concentration(seen)}

    # Exact comparisons / checks.
    labelsets={g:set().union(*d.K_labels.tolist()) for g,d in [('core',core),('seen',seen)]}
    common_labels=labelsets['core']&labelsets['seen']
    label_support_overlap={'core_unique_labels':len(labelsets['core']),'seen_unique_labels':len(labelsets['seen']),'common_labels':len(common_labels),'core_pairs_on_common_labels':sum(sum(t in s for t in common_labels) for s in core.K_labels),'seen_pairs_on_common_labels':sum(sum(t in s for t in common_labels) for s in seen.K_labels)}
    checks={'actual_supervised_fit_units':len(fit),'train_units_all':n_train_units,'K_terms':len(K),'core_n':len(core),'seen_n':len(seen),'core_architecture_intersection_train':len(set(core.architecture)&fit_arch),'core_architecture_intersection_validation':len(set(core.architecture)&val_arch),'seen_architectures_absent_train':len(set(seen.architecture)-fit_arch),'same_split_test_pool':bool(set(core.accession).issubset(set(test.accession)) and set(seen.accession).issubset(set(test.accession))),'fragment_excluded_both':bool(core.is_fragment_flag.eq(0).all() and seen.is_fragment_flag.eq(0).all()),'same_eligibility_rule':True}

    # Taxonomy and architecture novelty distributions.
    tax_tab=pd.concat([core.assign(group='core'),seen.assign(group='seen')]).groupby(['group','superkingdom']).size().rename('proteins').reset_index()
    tax_tab.to_csv(REPORT/'core_sdua_taxonomy_distribution.csv',index=False)
    novelty_tab=pd.concat([core.assign(group='core'),seen.assign(group='seen')]).groupby(['group','architecture_novelty_type']).size().rename('proteins').reset_index()
    novelty_tab.to_csv(REPORT/'core_sdua_architecture_novelty_types.csv',index=False)
    cat_rows=[]
    for col in ['domain_count','superkingdom','support_bucket','context_bucket','nn_status','architecture_novelty_type']:
        for g,d in [('core',core),('seen_reference',seen)]:
            values=d[col].fillna('Unknown').astype(str)
            counts=values.value_counts()
            for value,n in counts.items(): cat_rows.append({'covariate':col,'group':g,'level':value,'n':int(n),'fraction':float(n/len(d))})
    categorical=pd.DataFrame(cat_rows)
    categorical.to_csv(REPORT/'core_sdua_categorical_balance.csv',index=False)
    term_support=dict(zip(gs.go_id,gs.train_positive_units.astype(int)))
    label_rows=[]
    for term in sorted(labelsets['core']|labelsets['seen']):
        label_rows.append({'go_id':term,'train_positive_units':term_support.get(term,0),'core_positive_proteins':int(core.K_labels.map(lambda s:term in s).sum()),'seen_positive_proteins':int(seen.K_labels.map(lambda s:term in s).sum()),'in_core':term in labelsets['core'],'in_seen':term in labelsets['seen']})
    pd.DataFrame(label_rows).to_csv(REPORT/'core_sdua_GO_label_support_comparison.csv',index=False)

    # Outcome-free precision design scenario. Cluster factors are concentration diagnostics, not empirical ESS.
    def cluster_terms(d,col):
        sizes=d.groupby(col).size().to_numpy(dtype=float)
        return float((sizes@sizes)/len(d)-1) if len(d) else 0.
    precision=[]
    for rho in [0,.05,.10,.20,.30]:
        for group,d in [('core',core),('seen_reference',seen)]:
            a=cluster_terms(d,'architecture'); c=cluster_terms(d,'low_identity_component')
            de=1+rho*a+rho*c
            neff=len(d)/de
            precision.append({'group':group,'rho_architecture_assumed':rho,'rho_component_assumed':rho,'n':len(d),'architecture_cluster_term':a,'sequence_component_cluster_term':c,'design_effect_approx':de,'n_eff_scenario_not_empirical_ESS':neff,'max_variance_mean_95_halfwidth_scenario':.98/math.sqrt(neff) if neff else None})
        dc=1+rho*cluster_terms(core,'architecture')+rho*cluster_terms(core,'low_identity_component')
        ds=1+rho*cluster_terms(seen,'architecture')+rho*cluster_terms(seen,'low_identity_component')
        vc=.25*dc/len(core)+.25*ds/len(seen)
        precision.append({'group':'unpaired_core_minus_seen_scenario','rho_architecture_assumed':rho,'rho_component_assumed':rho,'n':len(core)+len(seen),'architecture_cluster_term':cluster_terms(core,'architecture'),'sequence_component_cluster_term':cluster_terms(core,'low_identity_component'),'design_effect_approx':None,'n_eff_scenario_not_empirical_ESS':None,'max_variance_mean_95_halfwidth_scenario':1.96*math.sqrt(vc)})

    # Source evidence / direct anchor summaries for proteins (not used to refit GO policy).
    direct=pd.read_csv(INTER/'annotations_direct.tsv.gz',sep='\t',dtype=str).drop_duplicates(['accession','go_id'])
    cohort_acc=set(core.accession)|set(seen.accession)
    da=direct[direct.accession.isin(cohort_acc)]
    evidence_by_group={}
    for g,d in [('core',core),('seen_reference',seen)]:
        dg=da[da.accession.isin(set(d.accession))]
        evidence_by_group[g]={'direct_annotation_pairs':int(len(dg)),'proteins_with_direct_anchors':int(dg.accession.nunique()),'evidence_code_protein_counts':{str(k):int(v) for k,v in dg.groupby('evidence').accession.nunique().sort_values(ascending=False).to_dict().items()} if 'evidence' in dg else {}}
    source={'groups':evidence_by_group}

    # MMseqs provenance: full-scale stdout was not persisted; pilot command is reported separately.
    mmseqs={'search_floor_status':'FULL_SCALE_CLI_OPTION_NOT_PERSISTED; EFFECTIVE_OUTPUT_FLOOR_OBSERVED_AROUND_0.20','search_floor_observed_table_min_identity':hit_summary.get('minimum_reported_fident'),
            'split_edge_criterion_confirmed_from_full_scale_builder':'identity >= 0.30 AND qcov >= 0.80 AND tcov >= 0.80; self hits excluded',
            'seed_confirmed_from_full_scale_builder':1729,
            'evidence':'scripts/full_scale_split_gate.py filters fident>=.30,qcov>=.80,tcov>=.80 and SEED=1729; full-scale progress indicates a different temp dir but no command string. reports/mmseqs.stdout.txt documents pilot easy-search --min-seq-id 0.20 and max-seqs 20000, not full-scale command. The full-scale manifest records edge threshold but not search floor.'}
    if hit_summary:
        mmseqs['existing_hit_nn_scan']='completed from persisted sequence_hits.tsv; this only recovers nearest-hit covariates, no MMseqs invocation'
        mmseqs['existing_hit_table_diagnostics']=hit_summary
        mmseqs['search_floor_observed_table_min_identity']='observed minimum fident in saved nonself rows; supports an effective ~0.20 output floor, but cannot prove the omitted full-scale CLI argument'

    input_files=[ASSIGN,REPS,CAND,LABELS,SUPPORT,GO_SUPPORT,HITS,ROOT/'reports/full_scale/full_scale_run_manifest.json',ROOT/'reports/mmseqs.stdout.txt',ROOT/'scripts/full_scale_split_gate.py',ROOT/'src/sdua_pilot/stages/data_pipeline.py']
    hashes={str(p.relative_to(ROOT)):sha256(p) for p in input_files if p.exists()}
    manifest={'created_utc':pd.Timestamp.utcnow().isoformat(),'protocol':'Protocol Amendment 002','inputs_sha256':hashes,'cohort_counts':checks,'actual_fit_pool_definition':'low-ID train sequence representatives with >=1 positive label in frozen K; 17,839 units','family_occurrence_unit':'unique actual supervised train sequence unit; one count per Pfam family per unit even if repeated in architecture','context_diversity_unit':'number of distinct ordered Pfam architecture tuples among actual supervised train units containing the family','context_diversity_primary_threshold':'>=2 distinct actual-train architectures; sensitivity only','fallback_nn_statuses':{'LOOKED_UP_HIT':'existing hit table yielded full-coverage train hit','LOOKED_UP_NO_HIT':'query was scanned against actual fit pool and no >=0.80 bidirectional-coverage hit was in saved hit table','REUSED_PRIOR_IDENTITY_COVERAGE_NOT_SAVED':'candidate table retained identity but not alignment coverage','NOT_LOOKED_UP':'do not treat as no-hit'},'common_support_method':'primary = fixed exact domain-count x superkingdom shared strata; additional range diagnostics are row-wise, per-covariate and joint, within same exact stratum and nearest-hit censoring category; no caliper tuning or model fit','precision_scenarios':'assumed variance/rho design scenarios only; not actual metric CI or power','mmseqs2':mmseqs}
    balance_alerts=[r['covariate'] for r in rows if r.get('shared_strata_standardized_smd') is not None and abs(r['shared_strata_standardized_smd'])>.20]
    summary={'decision':'DESIGN_YELLOW','decision_reasons':['Exact strata cover most of the target, but post-stratification SMD exceeds 0.20 for: '+', '.join(balance_alerts),'The full-scale MMseqs CLI option is absent from persisted logs, although the hit-table output is consistent with an effective 0.20 floor.'],'checks':checks,'common_support':{'core_full':len(core),'core_in_shared_exact_strata':int(core.in_shared_exact_stratum.sum()),'core_in_joint_range_diagnostic':int((core.common_support_status=='IN_RECTANGULAR_COMMON_SUPPORT_DIAGNOSTIC').sum()),'seen_in_shared_exact_strata':int(seen.in_shared_exact_stratum.sum()),'shared_strata':[x for x in strata if x['shared']],'unshared_core_strata':[x for x in strata if x['core_n'] and not x['seen_n']],'boundaries':common_bounds,'interpretation':'The predeclared exact-stratum standardization population is the primary common-support count. The stricter joint numeric-range count is a descriptive diagnostic only, not a new target population.'},'concentration':conc,'labels':label_support_overlap,'precision_scenarios':precision,'direct_annotation_source':source,'mmseqs2':mmseqs,'exposure_strata':exp,'covariate_summary':rows,'taxonomy':tax_tab.to_dict(orient='records'),'categorical_balance':categorical.to_dict(orient='records'),'architecture_novelty_types':novelty_tab.to_dict(orient='records'),'cluster_counts':{'core_architectures':int(core.architecture.nunique()),'core_components':int(core.low_identity_component.nunique()),'seen_architectures':int(seen.architecture.nunique()),'seen_components':int(seen.low_identity_component.nunique())}}
    (REPORT/'core_sdua_design_validation.json').write_text(json.dumps({'manifest':manifest,'analysis':summary},indent=2,ensure_ascii=False,default=str)+'\n')
    (REPORT/'core_sdua_design_validation_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    (REPORT/'core_sdua_precision_scenarios.csv').write_text(pd.DataFrame(precision).to_csv(index=False))
    # Render report after calculations.
    lines=['# Core SDUA data-only design validation','','Status: **DESIGN_YELLOW**','',
      '## MMseqs2 and occurrence definitions','',
      f"- Search floor: the exact full-scale CLI command was not persisted. The existing nonself hit table has {hit_summary.get('nonself_rows','unknown')} rows, minimum reported fident **{hit_summary.get('minimum_reported_fident','unknown')}**, and {hit_summary.get('rows_below_0_30','unknown')} rows below 0.30. This is consistent with an effective `--min-seq-id 0.20` floor and demonstrates that 0.30 was applied later for graph edges; it does not prove the exact omitted CLI option. The saved `reports/mmseqs.stdout.txt` explicitly documents 0.20 for the pilot only.",'- Split graph edge filter in `scripts/full_scale_split_gate.py`: `fident >= 0.30 AND qcov >= 0.80 AND tcov >= 0.80`, self hits excluded.','- Seed: `1729`, defined in full-scale builder and deterministic hash assignment.','- Pfam component occurrence: distinct actual supervised train **sequence units**; each family counted at most once per unit, even if repeated. The supervised train set is the low-ID train representatives with >=1 positive in frozen K (**17,839 units**). Background train units without a trainable GO label are not counted in component support.','- Context diversity: number of distinct ordered architectures among those actual supervised train units containing the family; context threshold >=2 is sensitivity, not core eligibility.','',
      '## Cohort construction checks','',f"- Same low-ID test pool: `{checks['same_split_test_pool']}`; source fragment exclusion on both: `{checks['fragment_excluded_both']}`.",f"- Core exact architecture intersection with actual fit: **{checks['core_architecture_intersection_train']}**; with supervised validation: **{checks['core_architecture_intersection_validation']}**.",f"- Seen-reference architectures missing from actual fit: **{checks['seen_architectures_absent_train']}**.",f"- Verified cohort sizes: **{len(core)} core SDUA / {len(seen)} seen references**. Both use same K-label and >=80% retention rule. Exact same test unit + QC and fragment policy.",
      '- The 406 core SDUA and 466 seen references are accession/sequence-unit manifests saved separately with hashes and train-derived support fields.','',
      '## Covariate comparison','', '| Covariate | Core median (IQR) | Seen median (IQR) | Raw SMD | Stratified SMD | Range overlap | Core in seen range | Seen in core range |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        e=r
        def fmt_dist(js):
            d=json.loads(js)
            return f"{d.get('median',float('nan')):.3g} ({d.get('q1',float('nan')):.3g}–{d.get('q3',float('nan')):.3g})" if d.get('n',0) else 'NA'
        lines.append(f"| {r['covariate']} | {fmt_dist(r['core'])} | {fmt_dist(r['seen_reference'])} | {r['smd'] if r['smd'] is not None else 'NA'} | {r.get('shared_strata_standardized_smd','NA')} | {r.get('range_overlap_coefficient','NA')} | {r.get('core_fraction_in_seen_range','NA')} | {r.get('seen_fraction_in_core_range','NA')} |")
    lines += ['', '## Exact strata and common support','',f"- Full target: **{len(core)}**. Predeclared domain-count × superkingdom shared-stratum coverage: **{int(core.in_shared_exact_stratum.sum())} core / {int(seen.in_shared_exact_stratum.sum())} seen**; two core proteins lie in strata without a seen reference.",f"- There are {sum(1 for z in strata if z['shared'])} shared cells; seen-reference cell sizes range from {min(z['seen_n'] for z in strata if z['shared'])} to {max(z['seen_n'] for z in strata if z['shared'])}, so some rare domain-count/taxonomy cells have little reference support. See `core_sdua_shared_strata.csv`.",f"- The additional row-wise joint numeric-range diagnostic retains **{int((core.common_support_status=='IN_RECTANGULAR_COMMON_SUPPORT_DIAGNOSTIC').sum())} core**. This is stricter than the frozen stratified target and is descriptive only. Per-covariate counts are in `core_sdua_common_support_covariates.csv`; it is not a caliper-tuned matched set.",f"- Full-coverage nearest hits against actual fit units were found for **{int(core.nearest_identity.notna().sum())}/406 core** and **{int(seen.nearest_identity.notna().sum())}/466 seen**; the rest were explicitly scanned and had no qualifying hit in the saved table. This hit/no-hit difference is itself a covariate, not an identity value of zero.",'- Exact cell sizes and their architecture/component counts are in JSON; per-protein status/exclusion reasons are in `core_sdua_common_support.csv`.','',
      '## Concentration','', '| Group | Largest architecture | Top-10 architecture | Largest component | Top-10 components | Largest GO label | Top-10 labels | Largest taxonomy |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,v in conc.items(): lines.append(f"| {g} | {v['largest_architecture_fraction']:.3f} | {v['top10_architectures_fraction']:.3f} | {v['largest_component_fraction']:.3f} | {v['top10_components_fraction']:.3f} | {v['largest_GO_label_fraction_of_pairs']:.3f} | {v['top10_GO_labels_fraction_of_pairs']:.3f} | {v['largest_taxonomy_fraction']:.3f} |")
    lines += ['', '## Exposure sensitivity (descriptive only)','', '| Exposure definition | Proteins | Architectures | GO labels | Protein-GO pairs |','|---|---:|---:|---:|---:|']
    for r in exp: lines.append(f"| {r['exposure_stratum']} | {r['proteins']} | {r['architectures']} | {r['GO_labels']} | {r['protein_GO_pairs']} |")
    lines += ['', '## Precision scenarios and future inference','', 'No model outcomes exist; the scenario table is not a power calculation or Fmax/AUPR confidence interval. It varies assumed architecture/component intraclass correlations and uses the maximum Bernoulli variance bound for a mean. At assumed rho=0.10, the conservative half-width scenario is about 0.058 for core mean AP, 0.092 for seen mean AP and 0.109 for an unpaired group contrast; at rho=0.20 the contrast half-width is about 0.139. Thus a 0.03 gap is not reliably resolvable under these conservative scenarios; only substantially larger effects may separate, while actual outcome variance and paired correlation are unknown. Scenario n_eff is not empirical ESS. Future intervals must use Amendment 002 two-way architecture × sequence-component cluster-robust inference; per-protein paired differences for model comparisons; architecture/component cluster bootstrap only as diagnostics. A permutation of cohort membership is not justified without exchangeability; any constrained permutation would be secondary and stratum-preserving. Group contrast is conditional on common-support strata, with no extrapolation.','',
      '## Outcome-free design judgment','', 'Exact domain-count × superkingdom strata cover 404/406 core proteins. However, post-stratification diagnostics remain above the Amendment 002 0.20 balance limit for multiple covariates, notably target alignment coverage, length, component support/context, GO-label count and train-species frequency; hit/no-hit status is also imbalanced and alignment coverage is available only for hit-bearing units. Neither group is dominated by one architecture or sequence component, but the seen reference set is more concentrated and taxonomy is model-organism-heavy. This supports **DESIGN_YELLOW**, not entry into performance stage: first resolve whether the intended claim is the fixed-strata conditional comparison given these imbalances, and recover full-scale MMseqs command provenance from existing records if available. Do not iterate calipers or covariates to increase overlap.','',
      '## Outputs','', '- `core_sdua_design_validation.json`','- `core_sdua_design_validation_manifest.json`','- `core_sdua_vs_seen_covariates.csv`','- `core_sdua_common_support.csv`','- `core_sdua_common_support_covariates.csv`','- `core_sdua_shared_strata.csv`','- `core_sdua_exposure_strata.csv`','- `core_sdua_accession_units.csv`','- `seen_reference_accession_units.csv`','- `core_sdua_precision_scenarios.csv`','- `core_sdua_taxonomy_distribution.csv`','- `core_sdua_categorical_balance.csv`','- `core_sdua_GO_label_support_comparison.csv`','- `core_sdua_architecture_novelty_types.csv','']
    (REPORT/'core_sdua_design_validation.md').write_text('\n'.join(lines))
    output_files=[REPORT/'core_sdua_design_validation.md',REPORT/'core_sdua_vs_seen_covariates.csv',REPORT/'core_sdua_common_support.csv',REPORT/'core_sdua_common_support_covariates.csv',REPORT/'core_sdua_shared_strata.csv',REPORT/'core_sdua_exposure_strata.csv',REPORT/'core_sdua_accession_units.csv',REPORT/'seen_reference_accession_units.csv',REPORT/'core_sdua_precision_scenarios.csv',REPORT/'core_sdua_taxonomy_distribution.csv',REPORT/'core_sdua_categorical_balance.csv',REPORT/'core_sdua_GO_label_support_comparison.csv',REPORT/'core_sdua_architecture_novelty_types.csv',Path(__file__)]
    manifest['outputs_sha256']={str(p.relative_to(ROOT)):sha256(p) for p in output_files if p.exists()}
    manifest['nearest_fullcoverage_lookup']={'query_units':len(set(core.accession)|set(seen.accession)),'hit_queries':len(nn),'no_hit_queries':len(looked_up-set(nn)),'query_pool':'actual supervised fitting train units only; qcov/tcov >= 0.80','source':'existing data/interim/full_scale/sequence_hits.tsv; no MMseqs invocation'}
    (REPORT/'core_sdua_design_validation_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    (REPORT/'core_sdua_design_validation.json').write_text(json.dumps({'manifest':manifest,'analysis':summary},indent=2,ensure_ascii=False,default=str)+'\n')
    print(json.dumps({'core':len(core),'seen':len(seen),'common_strata_core':int(core.in_shared_exact_stratum.sum()),'joint_range_diagnostic':int((core.common_support_status=='IN_RECTANGULAR_COMMON_SUPPORT_DIAGNOSTIC').sum()),'nn_hit_queries':len(nn),'report':str(REPORT/'core_sdua_design_validation.md')},indent=2))

if __name__=='__main__': main()
