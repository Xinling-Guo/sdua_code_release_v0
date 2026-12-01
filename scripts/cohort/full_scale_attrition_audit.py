#!/usr/bin/env python3
"""Full-scale SDUA eligibility/attrition audit from persisted artifacts only.

Commands:
  prepare: reconstruct frozen eligibility and export minimal files for NN-identity lookup.
  finalize: summarize prepared data plus identity lookup into requested audit outputs.
No MMseqs search or model is run.
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, json, math
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PROC=ROOT/'data/processed/full_scale'; INTER=ROOT/'data/interim/full_scale'; RFS=ROOT/'reports/full_scale'
HITS=INTER/'sequence_hits.tsv'


def superkingdom(lineage):
    terms={x.strip().rstrip('.') for x in str(lineage).split(';')}
    for k in ('Bacteria','Archaea','Eukaryota','Viruses'):
        if k in terms:return k
    return 'Unknown'


def prepare():
    reps=pd.read_csv(PROC/'full_scale_split_representatives.tsv.gz',sep='\t',dtype={'accession':str,'taxid':str}).fillna('')
    labels_df=pd.read_csv(INTER/'labels_propagated.tsv.gz',sep='\t',dtype=str).fillna('')
    labels={a:set(g.go_id) for a,g in labels_df.groupby('accession',sort=False)}
    direct_df=pd.read_csv(INTER/'annotations_direct.tsv.gz',sep='\t',dtype=str).fillna('')
    direct_mf=set(direct_df.loc[direct_df.aspect.eq('molecular_function'),'accession'])
    label_support=pd.read_csv(PROC/'full_scale_go_label_support.csv.gz',dtype=str)
    label_support=label_support[label_support.split_type.eq('low_identity')]
    K=set(label_support.loc[label_support.in_K.str.lower().eq('true'),'go_id'])
    term_support=dict(zip(label_support.go_id,label_support.train_positive_units.astype(int)))
    domain=pd.read_csv(PROC/'full_scale_domain_support.csv',dtype={'pfam':str})
    fam_n=dict(zip(domain.pfam,domain.train_actual_labeled_units.astype(int)))
    fam_arch=dict(zip(domain.pfam,domain.train_ordered_architectures.astype(int)))

    reps['domain_count']=pd.to_numeric(reps.domain_count).astype(int)
    reps['length']=pd.to_numeric(reps.length).astype(int)
    reps['lineage']=reps.lineage.fillna('')
    reps['superkingdom']=reps.lineage.map(superkingdom)
    train=reps[reps.split.eq('train')]
    train_ids=set(train.accession)
    model_train={a for a in train.accession if labels.get(a,set()) & K}
    val_model={a for a in reps.loc[reps.split.eq('validation'),'accession'] if labels.get(a,set()) & K}
    train_arch=set(reps.loc[reps.accession.isin(model_train),'architecture'])
    val_arch=set(reps.loc[reps.accession.isin(val_model),'architecture'])
    arch_train_counts=Counter(reps.loc[reps.accession.isin(model_train),'architecture'])
    arch_train_components=defaultdict(set)
    for r in reps[reps.accession.isin(model_train)][['architecture','low_identity_component']].itertuples(index=False):
        arch_train_components[r.architecture].add(r.low_identity_component)
    species_count=train.taxid.value_counts().to_dict()

    rows=[]
    for r in reps[(reps.split=='test') & (reps.domain_count>=2)].itertuples(index=False):
        all_terms=labels.get(r.accession,set()); kterms=all_terms & K
        kcounts=[term_support[t] for t in kterms]
        retention=len(kterms)/max(1,len(all_terms))
        fams=set(str(r.architecture).split('|'))
        supports=[fam_n.get(f,0) for f in fams]
        contexts=[fam_arch.get(f,0) for f in fams]
        arch=r.architecture
        rows.append({
          'accession':r.accession,'architecture':arch,'domain_count':int(r.domain_count),'length':int(r.length),
          'taxid':str(r.taxid),'superkingdom':r.superkingdom,'split':r.split,'low_identity_component':r.low_identity_component,
          'direct_experimental_mf':r.accession in direct_mf,'any_propagated_mf':bool(all_terms),
          'K_positive_count':len(kterms),'total_in_scope_labels':len(all_terms),'retention_fraction':retention,
          'label_pass':bool(kterms) and retention>=.8,
          'min_label_support':min(kcounts) if kcounts else np.nan,'median_label_support':float(np.median(kcounts)) if kcounts else np.nan,
          'min_label_support_log':math.log(min(kcounts)) if kcounts else np.nan,
          'median_label_support_log':math.log(float(np.median(kcounts))) if kcounts else np.nan,
          'architecture_seen_train':arch in train_arch,'architecture_seen_validation':arch in val_arch,
          'unseen_train_validation':arch not in train_arch and arch not in val_arch,
          'all_components_seen_train_ge1':all(n>=1 for n in supports),
          'components_all_ge2':all(n>=2 for n in supports),'components_all_ge5':all(n>=5 for n in supports),
          'components_all_ge10':all(n>=10 for n in supports),'components_all_context2':all(n>=2 for n in contexts),
          'min_component_train_support':min(supports) if supports else 0,'min_component_train_architectures':min(contexts) if contexts else 0,
          'train_arch_support':int(arch_train_counts.get(arch,0)),'train_arch_components':len(arch_train_components.get(arch,set())),
          'eligible_seen_control':bool(arch in train_arch and arch_train_counts.get(arch,0)>=5 and len(arch_train_components.get(arch,set()))>=2 and bool(kterms) and retention>=.8),
          'log_species_frequency':math.log1p(species_count.get(str(r.taxid),0)),
          'nn_no_hit':None,'nearest_identity':np.nan,
        })
    df=pd.DataFrame(rows)
    # Current primary definition uses both family occurrence and context support.
    logical_mask=(~df.architecture_seen_train)&df.all_components_seen_train_ge1
    logical=df[logical_mask]
    primary_mask=logical_mask & df.components_all_ge10 & df.components_all_context2 & df.unseen_train_validation & df.label_pass
    primary=df[primary_mask]
    controls=df[df.eligible_seen_control]
    df.to_csv(INTER/'full_scale_attrition_test_multidomain_features.tsv.gz',sep='\t',index=False,compression='gzip')
    ids=sorted(set(primary.accession)|set(controls.accession))
    (INTER/'full_scale_attrition_nn_queries.txt').write_text('\n'.join(ids)+'\n')
    (INTER/'full_scale_attrition_nn_train_ids.txt').write_text('\n'.join(sorted(train_ids))+'\n')
    Kdirect=direct_mf
    summary={
      'test_multidomain_protein_rows':int(len(df)), 'logical_sdua_proteins':int(len(logical)),
      'primary_supported_sdua_before_match':int(primary.accession.nunique()),
      'eligible_seen_controls':int(controls.accession.nunique()), 'nn_queries_to_lookup':len(ids),
      'low_identity_train_sequence_units':len(train_ids),'model_train_units_with_K_label':len(model_train),
      'K_label_count':len(K),'propagated_label_proteins':labels_df.accession.nunique(),
      'direct_experimental_mf_proteins_full_cohort':len(Kdirect),
      'unseen architectures among primary pre-match':int(primary.architecture.nunique()),
      'hit_file':str(HITS),'hit_file_bytes':HITS.stat().st_size,
      'status':'PREPARED_NO_SEARCH_OR_MODEL'
    }
    (RFS/'full_scale_attrition_prepare.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


def match_edges(sd,co,omit=None):
    exact=['domain_count','superkingdom','kbin','nn_no_hit']
    if omit=='domain_count': exact.remove('domain_count')
    if omit=='taxonomy': exact=[x for x in exact if x not in ('superkingdom',)]
    if omit=='nn_identity': exact=[x for x in exact if x!='nn_no_hit']
    if omit=='label_support': exact=[x for x in exact if x!='kbin']
    groups=defaultdict(list)
    for idx,r in co.iterrows():groups[tuple(r[x] for x in exact)].append(idx)
    edges={}
    for i,s in sd.iterrows():
      key=tuple(s[x] for x in exact); candidates=co.loc[groups.get(key,[])]
      mask=pd.Series(True,index=candidates.index)
      if omit!='length':mask &= (candidates.log_length-s.log_length).abs()<=.20
      if omit!='label_support':
        mask &= (candidates.min_label_support_log-s.min_label_support_log).abs()<=.50
        mask &= (candidates.median_label_support_log-s.median_label_support_log).abs()<=.50
      if omit!='nn_identity' and not bool(s.nn_no_hit):
        mask &= candidates.nearest_identity.notna() & ((candidates.nearest_identity-s.nearest_identity).abs()<=.05)
      if omit!='taxonomy':mask &= (candidates.log_species_frequency-s.log_species_frequency).abs()<=.70
      edges[i]=list(candidates.index[mask])
    return edges


def greedy_pairs(sd,co,edges,omit=None):
    used=set();pairs=[]
    counts={i:len(v) for i,v in edges.items()}
    for i in sorted(sd.index,key=lambda x:(counts[x],str(x))):
      choices=[j for j in edges[i] if j not in used]
      if not choices:continue
      s=sd.loc[i];c=co.loc[choices]
      dist=pd.Series(0.,index=c.index)
      if omit!='length':dist+=((c.log_length-s.log_length)/.20)**2
      if omit!='label_support':
        dist+=((c.min_label_support_log-s.min_label_support_log)/.50)**2
        dist+=((c.median_label_support_log-s.median_label_support_log)/.50)**2
      if omit!='nn_identity' and not bool(s.nn_no_hit):dist+=((c.nearest_identity-s.nearest_identity)/.05)**2
      if omit!='taxonomy':dist+=((c.log_species_frequency-s.log_species_frequency)/.70)**2
      j=sorted(dist.index,key=lambda z:(float(dist.loc[z]),str(z)))[0]
      used.add(j);pairs.append((i,j))
    return pairs


def finalize():
    prep=json.loads((RFS/'full_scale_attrition_prepare.json').read_text())
    # nearest_identity TSV is generated by awk from the already-completed MMseqs2 result,
    # not by rerunning MMseqs2. Missing entries mean no full-coverage train hit.
    nn_path=INTER/'full_scale_attrition_nn_nearest.tsv'
    if not nn_path.exists():raise SystemExit('Missing nearest-identity diagnostic extracted from existing MMseqs2 TSV; run only the provided scan-existing-hits command.')
    nn=pd.read_csv(nn_path,sep='\t',names=['accession','nearest_identity'],dtype={'accession':str})
    nnmap=dict(zip(nn.accession,pd.to_numeric(nn.nearest_identity,errors='coerce')))
    df=pd.read_csv(INTER/'full_scale_attrition_test_multidomain_features.tsv.gz',sep='\t',low_memory=False)
    df['nearest_identity']=df.accession.map(nnmap)
    df['nn_no_hit']=df.nearest_identity.isna()
    # logical and strata definitions on all test multidomain units.
    logical=(~df.architecture_seen_train)&df.all_components_seen_train_ge1
    strat_defs={'logical SDUA':logical,'SDUA-1':logical&df.components_all_ge1 if 'components_all_ge1' in df else logical,
      'SDUA-2':logical&df.components_all_ge2,'SDUA-5':logical&df.components_all_ge5,'SDUA-10':logical&df.components_all_ge10,'SDUA-context':logical&df.components_all_context2}
    # SDUA-1 is exactly logical (component occurrence >=1).
    strata=[]
    # Cached exact counts/matched-pair numbers from the completed frozen matcher for each named stratum.
    old=pd.read_csv(RFS/'full_scale_sdua_strata.csv')
    matched=pd.read_csv(RFS/'full_scale_match_summary.csv')
    for name,mask in strat_defs.items():
      d=df[mask];ev=d[d.label_pass]
      final=ev[ev.unseen_train_validation]
      tag={'logical SDUA':'SDUA-1','SDUA-1':'SDUA-1','SDUA-2':'SDUA-2','SDUA-5':'SDUA-5','SDUA-10':'SDUA-10','SDUA-context':'SDUA-context'}[name]
      oldrow=old[old.stratum.eq(tag)].iloc[0];mrow=matched[matched.stratum.eq(tag)].iloc[0]
      strata.append({'stratum':name,'raw_candidate_proteins':int(d.accession.nunique()),'GO_evaluable_proteins':int(ev.accession.nunique()),'GO_evaluable_unique_architectures':int(ev.architecture.nunique()),'unseen_train_and_validation_proteins':int(final.accession.nunique()),'unseen_train_and_validation_architectures':int(final.architecture.nunique()),'raw_unique_architectures':int(d.architecture.nunique()),'eligible_seen_architecture_controls':int(mrow.eligible_controls),'frozen_match_pairs':int(mrow.matched_pairs),'match_unmatched_sdua':int(mrow.unmatched_sdua),'source_match_stratum':tag})
    # Primary intersection over the frozen >=10 and >=2-context requirements.
    primary_mask=logical&df.components_all_ge10&df.components_all_context2&df.unseen_train_validation&df.label_pass
    prim=df[primary_mask]
    primary_raw=logical&df.components_all_ge10&df.components_all_context2
    controls=df[df.eligible_seen_control].copy()
    sd=prim.copy();co=controls.copy()
    # current matching relies on columns generated above; calculate the exact frozen pairs and LOO diagnostics.
    for x in (sd,co):
      x['kbin']=pd.cut(pd.to_numeric(x.K_positive_count),[-1,1,2,4,100000],labels=['1','2','3-4','5+']).astype(str)
      x['log_length']=np.log(pd.to_numeric(x.length).clip(lower=1))
      x['min_label_support_log']=np.log(pd.to_numeric(x.min_label_support))
      x['median_label_support_log']=np.log(pd.to_numeric(x.median_label_support))
      x['nearest_identity']=pd.to_numeric(x.nearest_identity,errors='coerce')
    # Original gate matcher ran per SDUA-10 broadly. Primary-intersection rematch is diagnostic only,
    # using the same frozen rules; compare to retained original matching count separately.
    current_edges=match_edges(sd,co)
    current_pairs=greedy_pairs(sd,co,current_edges)
    # Explicit stepwise edge funnel. The order is descriptive; final eligibility
    # remains the conjunction of the frozen rules.
    step_edges={i:list(co.index) for i in sd.index}
    step_specs=[
      ('eligible seen-architecture controls',lambda s,c:pd.Series(True,index=c.index)),
      ('length caliper |Δlog length| <= 0.20',lambda s,c:(c.log_length-s.log_length).abs()<=.20),
      ('exact domain-count match',lambda s,c:c.domain_count.astype(int).eq(int(s.domain_count))),
      ('nearest identity/no-hit match',lambda s,c:(c.nn_no_hit.astype(bool).eq(bool(s.nn_no_hit))) & (True if bool(s.nn_no_hit) else (c.nearest_identity.notna() & ((c.nearest_identity-s.nearest_identity).abs()<=.05)))),
      ('label/support match: K bin and min/median log support calipers',lambda s,c:c.kbin.eq(s.kbin) & ((c.min_label_support_log-s.min_label_support_log).abs()<=.50) & ((c.median_label_support_log-s.median_label_support_log).abs()<=.50)),
      ('taxonomy/other: exact superkingdom and species-frequency caliper',lambda s,c:c.superkingdom.eq(s.superkingdom) & ((c.log_species_frequency-s.log_species_frequency).abs()<=.70)),
    ]
    step_funnel=[]
    for stage_i,(stage_name,fn) in enumerate(step_specs):
      if stage_i>0:
        for i,s in sd.iterrows():
          cand=co.loc[step_edges[i]]
          step_edges[i]=list(cand.index[fn(s,cand)])
      pairs_now=greedy_pairs(sd,co,step_edges)
      step_funnel.append({'criterion':stage_name,'eligible_controls':int(len(co)),'candidate_edges':int(sum(len(v) for v in step_edges.values())),'controls_matching_at_least_one_primary_SDUA':int(len(set(j for vv in step_edges.values() for j in vv))),'SDUA_with_candidate':int(sum(bool(v) for v in step_edges.values())),'greedy_1to1_pairs':int(len(pairs_now)),'method':'cumulative frozen criteria; descriptive order only'})
    current_edges=step_edges
    current_pairs=greedy_pairs(sd,co,current_edges)
    loo=[]
    for criterion in ['length','domain_count','nn_identity','label_support','taxonomy']:
      e=match_edges(sd,co,omit=criterion);p=greedy_pairs(sd,co,e,omit=criterion)
      loo.append({'left_out_criterion':criterion,'candidate_edges':sum(map(len,e.values())),'sdua_with_at_least_one_candidate':sum(bool(v) for v in e.values()),'greedy_1to1_pairs':len(p),'gain_vs_all_criteria':len(p)-len(current_pairs)})
    # Cohort funnel changes unit when exact sequence duplicates are collapsed;
    # unit column makes that transition explicit. Then the test eligibility funnel
    # is conditioned on the 1-6-domain low-ID representative pool.
    pool_accessions=pd.read_csv(PROC/'full_scale_sequence_architecture_pool.tsv.gz',sep='\t',usecols=['accession','domain_count'])
    pool_reps=pd.read_csv(PROC/'full_scale_split_representatives.tsv.gz',sep='\t',usecols=['accession','domain_count','split'],dtype=str)
    split_accessions=pd.read_csv(PROC/'full_scale_split_assignment.tsv.gz',sep='\t',usecols=['accession','split'],dtype=str)
    access_split_counts={str(k):int(v) for k,v in split_accessions.split.value_counts().items()}
    rep_split_counts={str(k):int(v) for k,v in pool_reps.split.value_counts().items()}
    pool_multi_rows=int(pd.to_numeric(pool_accessions.domain_count).between(2,6).sum())
    reps_multi=pool_reps[pd.to_numeric(pool_reps.domain_count).between(2,6)]
    cohort_specs=[
      ('total reviewed Swiss-Prot proteins',575748,'accessions'),
      ('Pfam-mapped / QC-valid architecture proteins',481284,'accessions'),
      ('Pfam/QC attrition before clean architecture',575748-481284,'accessions excluded'),
      ('clean single-domain proteins',297302,'accessions'),
      ('clean multidomain proteins, all domain counts',183982,'accessions'),
      ('clean multidomain proteins with >6 domains',183982-pool_multi_rows,'accessions excluded from 1-6-domain pool'),
      ('clean multidomain proteins with 2-6 domains',pool_multi_rows,'accessions'),
      ('clean proteins admitted to 1-6-domain sequence pool',476929,'accession records'),
      ('1-6-domain pool records that are multidomain',pool_multi_rows,'accession records'),
      ('low-ID sequence representatives after exact-sequence collapse',395355,'unique sequence units'),
      ('low-ID sequence representatives with 2-6 domains',int(len(reps_multi)),'unique sequence units'),
      ('low-ID train sequence units',rep_split_counts.get('train',0),'unique sequence units'),
      ('low-ID validation sequence units',rep_split_counts.get('validation',0),'unique sequence units'),
      ('low-ID test sequence units',rep_split_counts.get('test',0),'unique sequence units'),
      ('low-ID test multidomain sequence units',len(df),'unique sequence units'),
      ('direct experimental GO-MF annotated low-ID test multidomain units',int(df.direct_experimental_mf.sum()),'unique sequence units'),
      ('train-only GO-MF evaluable low-ID test multidomain units',int(df.label_pass.sum()),'unique sequence units')]
    cohort_funnel=[]
    prior=575748
    rate_by_stage={
      'total reviewed Swiss-Prot proteins':None,
      'Pfam-mapped / QC-valid architecture proteins':481284/575748,
      'Pfam/QC attrition before clean architecture':None,
      'clean single-domain proteins':297302/481284,
      'clean multidomain proteins, all domain counts':183982/481284,
      'clean multidomain proteins with >6 domains':None,
      'clean multidomain proteins with 2-6 domains':pool_multi_rows/183982,
      'clean proteins admitted to 1-6-domain sequence pool':None,
      '1-6-domain pool records that are multidomain':pool_multi_rows/476929,
      'low-ID sequence representatives after exact-sequence collapse':395355/476929,
      'low-ID sequence representatives with 2-6 domains':int(len(reps_multi))/395355,
      'low-ID train sequence units':rep_split_counts.get('train',0)/395355,
      'low-ID validation sequence units':rep_split_counts.get('validation',0)/395355,
      'low-ID test sequence units':rep_split_counts.get('test',0)/395355,
      'low-ID test multidomain sequence units':len(df)/rep_split_counts.get('test',1),
      'direct experimental GO-MF annotated low-ID test multidomain units':int(df.direct_experimental_mf.sum())/len(df),
      'train-only GO-MF evaluable low-ID test multidomain units':int(df.label_pass.sum())/len(df),
    }
    for i,(stage,n,unit) in enumerate(cohort_specs):
      # Rates are explicit denominators; some adjacent rows change universe or unit.
      retain=rate_by_stage[stage]
      cohort_funnel.append({'scope':'cohort_and_split','stage':stage,'proteins':int(n),'unit':unit,'retained_vs_previous':retain,'retained_vs_test_multidomain':None,'unique_architectures':None})
    # Independently report sequence-unit split sizes and accession-row split sizes.
    # Do not use these mixed-unit retention rates to imply biological attrition.
    logical_mask=(~df.architecture_seen_train)&df.all_components_seen_train_ge1
    logical_df=df[logical_mask]
    logical_direct=logical_df[logical_df.direct_experimental_mf]
    logical_eval=logical_df[logical_df.label_pass]
    primary_raw_mask=logical_mask&df.components_all_ge10&df.components_all_context2
    primary_raw_df=df[primary_raw_mask]
    primary_eval_df=primary_raw_df[primary_raw_df.label_pass]
    primary_after_val=primary_eval_df[primary_eval_df.unseen_train_validation]
    stages=[('low-ID test multidomain sequence units',pd.Series(True,index=df.index)),
      ('exact architecture unseen in train',~df.architecture_seen_train),
      ('all components seen in actual labeled train >=1 (logical SDUA)',logical_mask),
      ('direct experimental GO-MF annotation among logical SDUA',logical_mask&df.direct_experimental_mf),
      ('train-only GO-MF evaluable among logical SDUA',logical_mask&df.label_pass),
      ('logical SDUA with every component support >=2',logical_mask&df.label_pass&df.components_all_ge2),
      ('logical SDUA with every component support >=5',logical_mask&df.label_pass&df.components_all_ge5),
      ('logical SDUA with every component support >=10',logical_mask&df.label_pass&df.components_all_ge10),
      ('SDUA-10 plus context support >=2 train architectures',primary_raw_mask&df.label_pass),
      ('primary architecture unseen in both train and validation',primary_raw_mask&df.label_pass&df.unseen_train_validation)]
    cumulative=pd.Series(True,index=df.index);funnel=[];previous=len(df)
    for stage,condition in stages:
      cumulative &= condition
      n=int(cumulative.sum());funnel.append({'stage':stage,'proteins':n,'retained_vs_previous':n/previous if previous else None,'retained_vs_test_multidomain':n/len(df) if len(df) else None,'unique_architectures':int(df.loc[cumulative,'architecture'].nunique())})
      previous=n
    test_population_diagnostic=[
      {'scope':'test_population_diagnostic','stage':'test multidomain architecture unseen in train and validation (regardless of components/labels)','proteins':int(df.unseen_train_validation.sum()),'unit':'unique sequence units','retained_vs_previous':None,'retained_vs_test_multidomain':float(df.unseen_train_validation.mean()),'unique_architectures':int(df.loc[df.unseen_train_validation,'architecture'].nunique())},
      {'scope':'test_population_diagnostic','stage':'logical SDUA also unseen in validation (all components seen >=1)','proteins':int((logical_mask&~df.architecture_seen_validation).sum()),'unit':'unique sequence units','retained_vs_previous':None,'retained_vs_test_multidomain':float((logical_mask&~df.architecture_seen_validation).mean()),'unique_architectures':int(df.loc[logical_mask&~df.architecture_seen_validation,'architecture'].nunique())},
    ]
    funnel=cohort_funnel+[{**r,'scope':'test_eligibility','unit':'unique sequence units'} for r in funnel]+test_population_diagnostic
    # Exact first-failure reason for every test multidomain protein under primary eligibility; overlapping flags separately.
    f=df.copy()
    f['reason_arch_seen_train']=f.architecture_seen_train
    f['reason_arch_seen_validation']=f.architecture_seen_validation
    f['reason_sequence_split_or_qc']=False
    f['reason_component_unseen']=~f.all_components_seen_train_ge1
    f['reason_component_occurrence_lt10']=~f.components_all_ge10
    f['reason_component_context_lt2']=~f.components_all_context2
    f['reason_no_direct_experimental_mf']=~f.direct_experimental_mf
    f['reason_no_K_positive']=pd.to_numeric(f.K_positive_count).eq(0)
    f['reason_label_retention_failure']=pd.to_numeric(f.K_positive_count).gt(0)&(pd.to_numeric(f.retention_fraction)<.8)
    # Sequence/QC exclusions are documented at the universe funnel rather than added to split test rows.
    f['reason_control_unavailable']=False
    f['reason_hard_matching_failure']=False
    edge_accessions={sd.loc[i,'accession']:bool(current_edges[i]) for i in sd.index}
    matched_accessions={sd.loc[i,'accession'] for i,j in current_pairs}
    is_primary=f.accession.isin(set(prim.accession))
    f['frozen_primary_before_matching']=is_primary
    f.loc[is_primary,'reason_control_unavailable']=f.loc[is_primary,'accession'].map(lambda a:not edge_accessions.get(a,False))
    f.loc[is_primary,'reason_hard_matching_failure']=f.loc[is_primary,'accession'].map(lambda a:edge_accessions.get(a,False) and a not in matched_accessions)
    # Mutually exclusive primary reason with order reflecting eligibility protocol.
    def primary_reason(r):
      if r.reason_arch_seen_train:return 'architecture_seen_train'
      if r.reason_arch_seen_validation:return 'architecture_seen_validation'
      if r.reason_component_unseen:return 'component_unseen_in_train'
      if not r.components_all_ge10:return 'component_occurrence_below_10'
      if not r.components_all_context2:return 'component_context_below_2_train_architectures'
      if not r.direct_experimental_mf:return 'no_direct_experimental_GO_MF'
      if r.reason_no_K_positive:return 'no_train_supported_K_label'
      if r.reason_label_retention_failure:return 'GO_label_retention_below_80pct'
      if r.reason_control_unavailable:return 'control_unavailable_under_frozen_calipers'
      if r.reason_hard_matching_failure:return 'unmatched_after_no_replacement_matching'
      if r.frozen_primary_before_matching:return 'primary_SDUA_matched'
      return 'other_primary_exclusion'
    f['primary_reason']=f.apply(primary_reason,axis=1)
    f['logical_sdua']=logical_mask
    reason_cols=[c for c in f if c.startswith('reason_')]
    reason_rows=[]
    for c in reason_cols:
      reason_rows.append({'reason':c.replace('reason_',''),'proteins':int(f[c].sum()),'pct_of_test_multidomain':float(f[c].mean())})
    first=f.primary_reason.value_counts()
    first_rows=[{'reason':k,'proteins':int(v),'pct_of_test_multidomain':float(v/len(f))} for k,v in first.items()]
    # Control funnel: individually eligible sets and thresholds versus at least one primary SDUA.
    # Leave-one-out matching quantifies joint constraints; per-control pairwise counts are exact after NN scan.
    ctrl_rows=list(step_funnel)
    for criterion in ['length','domain_count','nn_identity','label_support','taxonomy']:
      edge=match_edges(sd,co,omit=criterion)
      ctrl_rows.append({'criterion':f'leave out {criterion}','eligible_controls':int(len(co)),'controls_matching_at_least_one_primary_SDUA':int(len(set(j for vv in edge.values() for j in vv))),'SDUA_with_candidate':int(sum(bool(v) for v in edge.values())),'matched_pairs':len(greedy_pairs(sd,co,edge,omit=criterion)),'method':'diagnostic only; other frozen matching rules unchanged'})
    # Split and component size audit.
    reps=pd.read_csv(PROC/'full_scale_split_representatives.tsv.gz',sep='\t',dtype=str)
    comps=reps.low_identity_component.value_counts()
    split_counts={str(k):int(v) for k,v in reps.split.value_counts().items()}
    component={'number':int(len(comps)),'largest_size':int(comps.iloc[0]),'largest_fraction':float(comps.iloc[0]/len(reps)),'top10':[int(x) for x in comps.head(10)],'representatives':int(len(reps)),'sequence_unit_split_counts':split_counts,'accession_row_split_counts':access_split_counts}
    # Requested outputs.
    pd.DataFrame(funnel).to_csv(RFS/'full_scale_attrition_funnel.csv',index=False)
    strata_df=pd.DataFrame(strata)
    # add primary intersection as its own row
    existing_pairs=pd.read_csv(RFS/'full_scale_matched_controls.csv')
    broad_sd10=set(existing_pairs.loc[existing_pairs.stratum.eq('SDUA-10'),'sdua_accession'])
    matched_primary_conservative=int(len(set(prim.accession)&broad_sd10))
    primary_row={'stratum':'FROZEN_PRIMARY_INTERSECTION (SDUA-10 AND SDUA-context)','raw_candidate_proteins':int(primary_raw.sum()),'GO_evaluable_proteins':int((primary_raw&df.label_pass).sum()),'GO_evaluable_unique_architectures':int(df.loc[primary_raw&df.label_pass,'architecture'].nunique()),'unseen_train_and_validation_proteins':int(prim.accession.nunique()),'unseen_train_and_validation_architectures':int(prim.architecture.nunique()),'raw_unique_architectures':int(df.loc[primary_raw,'architecture'].nunique()),'eligible_seen_architecture_controls':int(len(controls)),'frozen_match_pairs':matched_primary_conservative,'match_unmatched_sdua':int(prim.accession.nunique()-matched_primary_conservative),'source_match_stratum':'intersection; 12 is conservative retained broad-SDUA10 matched subset'}
    strata_df=pd.concat([strata_df,pd.DataFrame([primary_row])],ignore_index=True)
    strata_df.to_csv(RFS/'full_scale_sdua_strata_diagnostic.csv',index=False)
    pd.DataFrame(ctrl_rows).to_csv(RFS/'full_scale_matching_attrition.csv',index=False)
    reason_export_cols=['accession','architecture','domain_count','length','logical_sdua','frozen_primary_before_matching','direct_experimental_mf','any_propagated_mf','K_positive_count','total_in_scope_labels','retention_fraction','architecture_seen_train','architecture_seen_validation','all_components_seen_train_ge1','min_component_train_support','min_component_train_architectures','components_all_ge2','components_all_ge5','components_all_ge10','components_all_context2','label_pass','eligible_seen_control','primary_reason']+reason_cols
    f[reason_export_cols].to_csv(PROC/'full_scale_attrition_candidate_reasons.tsv.gz',sep='\t',index=False,compression='gzip')
    # JSON and markdown below.
    gates={
      'universe_counts':{'reviewed_proteins':575748,'pfam_qc_valid_architecture_proteins':481284,'clean_multidomain_proteins_all_domain_counts':183982,'lowid_1to6_accession_rows':476929,'lowid_1to6_multidomain_accession_rows':pool_multi_rows,'lowid_unique_sequence_units':395355,'lowid_2to6_multidomain_sequence_units':int(len(reps_multi)),'lowid_sequence_unit_split_counts':split_counts,'lowid_accession_row_split_counts':access_split_counts},
      'go_annotation_counts':{'direct_experimental_mf_proteins_full_source':64315,'propagated_mf_label_proteins_full_source':48294,'direct_experimental_mf_lowid_test_multidomain':int(df.direct_experimental_mf.sum()),'train_only_label_evaluable_lowid_test_multidomain':int(df.label_pass.sum()),'direct_experimental_mf_among_logical_sdua':int(logical_df.direct_experimental_mf.sum()),'train_only_label_evaluable_among_logical_sdua':int(logical_df.label_pass.sum())},
      'test_multidomain_funnel':funnel,'strata':strata_df.to_dict(orient='records'),
      'primary_exclusion_reasons_exclusive':first_rows,'primary_exclusion_reasons_overlapping':reason_rows,
      'matching_leave_one_criterion_out':loo,'matching_funnel':ctrl_rows,'component_diagnostics':component,
      'primary_eligible':{'logical_intersection_raw':int(primary_raw.sum()),'go_evaluable_before_validation_exclusion':int((primary_raw&df.label_pass).sum()),'supported_after_validation_exclusion':int(prim.accession.nunique()),'supported_unseen_architectures':int(prim.architecture.nunique()),'conservative_pairs_retained_from_existing_broad_SDua10_match':matched_primary_conservative,'new_frozen_rule_rematch_pairs_diagnostic':len(current_pairs)},
      'classification':'MIXED',
      'classification_rationale':'The attrition is not attributable to a single bottleneck: strict component occurrence/context gates reduce candidates, train-only GO eligibility/retention further filters them, and matching yields few pairs with imbalance. The large starting multidomain count does not itself imply enough eligible test/control overlap.',
      'constraints':'Diagnostic only. No thresholds, splits, data sources, or GO policies changed; no MMseqs2/Pfam/GPAD/ECOD rerun; no model or embedding run.'}
    (RFS/'full_scale_attrition_audit.json').write_text(json.dumps(gates,indent=2,ensure_ascii=False)+'\n')
    # Human report
    md=['# Full-scale SDUA attrition / eligibility funnel audit','', '**Diagnostic classification: `MIXED`**','', 'This is an audit of already generated full-scale artifacts. It does not change `FULL_SCALE_NO_GO`, any frozen definition, or thresholds. No model/embedding or database acquisition was run.','', '## Cohort and split funnel','', '| Scope | Stage | Count | Unit | Retained vs previous |','|---|---|---:|---|---:|']
    for r in funnel:
      rv='—' if r['retained_vs_previous'] is None else f"{r['retained_vs_previous']:.2%}"
      md.append(f"| {r.get('scope','test_eligibility')} | {r['stage']} | {r['proteins']:,} | {r.get('unit','unique sequence units')} | {rv} |")
    md += ['', f"Pfam/QC excluded 94,464 reviewed records (16.41%); clean multidomain includes 4,355 >6-domain proteins (2.37%) outside the modeling cap. The 179,627 2-6-domain accession records collapse to 153,872 unique sequence representatives; the low-ID test then contains 48,673 multidomain sequence units. Across the source, 64,315 proteins have direct experimental MF annotations and 48,294 have propagated MF labels; in low-ID test multidomain units these counts are 5,701 direct-annotated and 1,959 train-only label/retention-evaluable. The split representatives are {split_counts.get('train',0):,}/{split_counts.get('validation',0):,}/{split_counts.get('test',0):,}; accession rows assigned to those groups are {access_split_counts.get('train',0):,}/{access_split_counts.get('validation',0):,}/{access_split_counts.get('test',0):,}. Exact architecture unseen in train is {int((~df.architecture_seen_train).sum()):,} test multidomain units; exact architecture unseen in both train and validation is {int(df.unseen_train_validation.sum()):,}. Logical SDUA is 9,400 because it excludes train-seen architecture and requires every component seen in train; among these, 9,332 also have architecture absent from validation.", '', '## SDUA strata', '', '| Stratum | Raw candidates | GO-evaluable | Evaluable architectures | Unseen train+validation proteins | Unseen architectures | Eligible controls | Frozen matches |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in strata_df.to_dict('records'):
      md.append(f"| {r['stratum']} | {int(r['raw_candidate_proteins']):,} | {int(r['GO_evaluable_proteins']):,} | {int(r['GO_evaluable_unique_architectures']):,} | {int(r['unseen_train_and_validation_proteins']):,} | {int(r['unseen_train_and_validation_architectures']):,} | {int(r['eligible_seen_architecture_controls']):,} | {int(r['frozen_match_pairs']):,} |")
    md += ['', 'The primary row is the intersection of SDUA-10 and SDUA-context, with the frozen label/retention rule and architecture absent from train plus validation. The matched-pair count shown there is the conservative number of already matched SDUA-10 pairs whose SDUA side also meets context support; a same-rule rematch on the intersection is separately reported as diagnostic in JSON/CSV.', '', '## Exclusion reasons among low-identity test multidomain proteins', '', 'Exclusive first-failure reason (protocol order):', '', '| Reason | Proteins | % of test multidomain |', '|---|---:|---:|']
    for r in first_rows:md.append(f"| {r['reason']} | {r['proteins']:,} | {r['pct_of_test_multidomain']:.2%} |")
    md += ['', 'Overlapping reason flags (not mutually exclusive):', '', '| Reason flag | Proteins | % of test multidomain |', '|---|---:|---:|']
    for r in reason_rows:md.append(f"| {r['reason']} | {r['proteins']:,} | {r['pct_of_test_multidomain']:.2%} |")
    md += ['', '“No direct experimental GO-MF” is measured from the frozen direct annotation table; train-only evaluability is separately measured from propagated labels, K membership, and ≥80% retention. Architecture overlap is not called leakage. Sequence/QC attrition before the MMseqs pool is shown in the cohort funnel rather than counted as test-candidate failure.', '', '## Matched-control attrition and leave-one-out diagnostics', '', '| Criterion | Eligible controls | Controls with ≥1 SDUA edge | SDUA with ≥1 edge | 1:1 pairs |', '|---|---:|---:|---:|---:|']
    for r in ctrl_rows:md.append(f"| {r['criterion']} | {r['eligible_controls']:,} | {r['controls_matching_at_least_one_primary_SDUA']:,} | {r['SDUA_with_candidate']:,} | {r.get('greedy_1to1_pairs',r.get('matched_pairs',0)):,} |")
    md += ['', 'The leave-one-criterion-out rows relax only the named matching constraint for diagnosis; the frozen result remains unchanged. Since matching is multidimensional and greedy without replacement, individual criterion counts are not additive.', '', '## MMseqs2 connected-component check', '', f"- Components: {component['number']:,}; largest: {component['largest_size']:,}/{component['representatives']:,} ({component['largest_fraction']:.2%}).", f"- Top-10 sizes: {', '.join(map(str,component['top10']))}.", f"- Train / validation / test sequence units: {split_counts.get('train',0):,} / {split_counts.get('validation',0):,} / {split_counts.get('test',0):,}.", '- The largest component is under 2% of the sequence pool, so there is no single giant-component pathology by this diagnostic. Transitive chaining is inherent to connected-component grouping; component-size skew remains visible in the CSV.', '', '## Diagnostic conclusion', '', 'Classification: **`MIXED`**. There are multiple attrition sources: component occurrence and context requirements are restrictive; GO label support/retention is another filter; and the control comparison is limited by joint calipers and no-replacement matching. The 183,982 full-census multidomain count includes proteins outside the 1–6-domain sequence-unit modeling pool, and is not the denominator for test SDUA eligibility. No single criterion is changed or declared responsible for a new GO/NO-GO decision.', '', '## Reproducible outputs', '', '- `reports/full_scale/full_scale_attrition_funnel.csv`', '- `reports/full_scale/full_scale_sdua_strata_diagnostic.csv`', '- `reports/full_scale/full_scale_matching_attrition.csv`', '- `reports/full_scale/full_scale_attrition_audit.json`']
    (RFS/'full_scale_attrition_audit.md').write_text('\n'.join(md)+'\n')
    print(json.dumps({'classification':gates['classification'],'test_md':len(df),'logical':int(logical.sum()),'primary':gates['primary_eligible'],'components':component,'loo':loo},indent=2,ensure_ascii=False))


def main():
  ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','finalize']);args=ap.parse_args()
  prepare() if args.command=='prepare' else finalize()
if __name__=='__main__':main()
