#!/usr/bin/env python3
"""Full-scale deterministic splits, train-only support strata and matched-control feasibility."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,math,os,sys
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PROT=ROOT/'data/interim/full_scale/proteins.tsv.gz'; ARCH=ROOT/'data/interim/full_scale/architectures.tsv.gz'; LABELS=ROOT/'data/interim/full_scale/labels_propagated.tsv.gz'
HITS=ROOT/'data/interim/full_scale/sequence_hits.tsv'; PROC=ROOT/'data/processed/full_scale'; REP=ROOT/'reports'; RFS=REP/'full_scale'; FASTA=ROOT/'data/interim/full_scale/pool.fasta'
for x in (PROC,RFS):x.mkdir(parents=True,exist_ok=True)
SEED=1729

def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def split(group):
 v=int(sha(f'split:{SEED}:{group}'),16)/2**256
 return 'train' if v<.60 else ('validation' if v<.70 else 'test')
class UF:
 def __init__(self,ids):self.p={x:x for x in ids};self.r={x:0 for x in ids}
 def find(self,x):
  p=self.p[x]
  if p!=x:self.p[x]=self.find(p)
  return self.p[x]
 def union(self,a,b):
  a=self.find(a);b=self.find(b)
  if a==b:return
  if self.r[a]<self.r[b]:a,b=b,a
  self.p[b]=a
  if self.r[a]==self.r[b]:self.r[a]+=1
 def minmembers(self):
  out={}
  for x in self.p:
   r=self.find(x);out[r]=min(out.get(r,x),x)
  return {x:out[self.find(x)] for x in self.p}
def superkingdom(lineage):
 terms={x.strip().rstrip('.') for x in str(lineage).split(';')}
 for k in ('Bacteria','Archaea','Eukaryota','Viruses'):
  if k in terms:return k
 return 'Unknown'
def taxonomy_group(proteins):
 return dict(zip(proteins.accession,proteins.lineage.map(superkingdom)))
def prepare_fasta():
 p=pd.read_csv(PROT,sep='\t',dtype={'accession':str,'taxid':str}).fillna('')
 a=pd.read_csv(ARCH,sep='\t',dtype={'accession':str})
 x=a.merge(p[['accession','sequence','sequence_md5']],on='accession',how='inner')
 x['sequence_sha256']=x.sequence.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
 x=x[x.domain_count.between(1,6)].sort_values('accession')
 # One exact sequence representative only; duplicate accessions are assigned to its split later.
 reps=x.drop_duplicates('sequence_sha256',keep='first')
 with FASTA.open('w') as f:
  for r in reps.itertuples():f.write(f'>{r.accession}\n{r.sequence}\n')
 mapdf=x[['accession','sequence_sha256','architecture','domain_count']].copy()
 mapdf['sequence_representative']=mapdf.groupby('sequence_sha256').accession.transform('min')
 mapdf.to_csv(PROC/'full_scale_sequence_architecture_pool.tsv.gz',sep='\t',index=False,compression='gzip')
 summary={'cohort':len(p),'valid_architecture_records':len(a),'low_identity_sequence_pool_records':len(x),'unique_sequence_representatives':len(reps),'fasta':str(FASTA),'fasta_bytes':FASTA.stat().st_size,'created_utc':datetime.now(timezone.utc).isoformat()}
 (RFS/'sequence_pool.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

def parse_labels(accessions):
 labs=defaultdict(set)
 for chunk in pd.read_csv(LABELS,sep='\t',dtype=str,chunksize=500000):
  chunk=chunk[chunk.accession.isin(accessions)]
  for r in chunk[['accession','go_id']].drop_duplicates().itertuples(index=False):labs[r.accession].add(r.go_id)
 return labs
def get_split_map(reps, all_arch, id_edges=True):
 ids=reps.accession.tolist();idset=set(ids)
 # Connect exact sequence and same taxon+nonempty primary gene groups.
 gene_groups=defaultdict(list)
 for r in all_arch.itertuples():
  if r.taxid and r.gene_primary:gene_groups[(r.taxid,r.gene_primary)].append(r.sequence_representative)
 for key in list(gene_groups):gene_groups[key]=sorted(set(gene_groups[key]))
 ordinary=UF(ids)
 for members in gene_groups.values():
  first=members[0]
  for x in members[1:]:ordinary.union(first,x)
 ord_min=ordinary.minmembers();ordinary_s={x:split(ord_min[x]) for x in ids}
 low=UF(ids)
 for members in gene_groups.values():
  first=members[0]
  for x in members[1:]:low.union(first,x)
 qualifying=0;rows=0
 if id_edges:
  if not HITS.exists():raise FileNotFoundError(HITS)
  with open(HITS,'rt',encoding='utf-8',errors='replace') as f:
   for line in f:
    c=line.rstrip('\n').split('\t')
    if len(c)<8:continue
    q,t=c[0],c[1]
    if q==t or q not in idset or t not in idset:continue
    rows+=1
    try:ident,qcov,tcov=float(c[2]),float(c[4]),float(c[5])
    except ValueError:continue
    if ident>=.30 and qcov>=.80 and tcov>=.80:low.union(q,t);qualifying+=1
 low_min=low.minmembers();low_s={x:split(low_min[x]) for x in ids}
 return ordinary_s,low_s,ord_min,low_min,{'all_vs_all_rows_scanned':rows,'qualifying_edges_directed':qualifying}
def scan_nearest(train_ids, all_ids):
 nearest={x:(None,None) for x in all_ids}; local={x:(None,None) for x in all_ids}; idset=set(all_ids);train=set(train_ids)
 with open(HITS,'rt',encoding='utf-8',errors='replace') as f:
  for line in f:
   c=line.rstrip('\n').split('\t')
   if len(c)<8:continue
   q,t=c[0],c[1]
   if q==t or q not in idset or t not in train:continue
   try:i,qc,tc,b=float(c[2]),float(c[4]),float(c[5]),float(c[7])
   except ValueError:continue
   if b>local[q][1] if local[q][1] is not None else True:local[q]=(i,b)
   if qc>=.8 and tc>=.8 and (nearest[q][0] is None or i>nearest[q][0]):nearest[q]=(i,b)
 return nearest,local
def split_support(reps, splitmap, labels, archcol='architecture'):
 train=[a for a in reps.accession if splitmap[a]=='train']
 term_units=defaultdict(set);term_arch=defaultdict(set);term_comp=defaultdict(set)
 compmap=defaultdict(set)
 for r in reps.itertuples():
  if splitmap[r.accession]=='train':
   for f in set(r.architecture.split('|')):compmap[f].add(r.accession)
 for a in train:
  for t in labels.get(a,set()):term_units[t].add(a);term_arch[t].add(reps.loc[a,archcol]);term_comp[t].add(splitmap.get(a,''))
 # replace component count with low-ID component identities supplied separately in reps column
 if 'low_identity_component' in reps.columns:
  comp_lookup=dict(zip(reps.accession,reps.low_identity_component))
  term_comp=defaultdict(set)
  for a in train:
   for t in labels.get(a,set()):term_comp[t].add(comp_lookup[a])
 K={t for t,u in term_units.items() if len(u)>=50 and len(term_comp[t])>=3 and len(term_arch[t])>=2 and len(train)-len(u)>=50}
 return K,term_units,term_arch,term_comp,compmap

def make_features(reps, labels, K, term_support, domain_support, domain_arches, arch_train_count, arch_train_components, nearest, lineage, train_arch, dev_arch):
 records=[];famsets={};k_labels={};label_support=term_support
 for r in reps.itertuples():
  ls=labels.get(r.accession,set()); ks=ls&K; fams=set(r.architecture.split('|'));famsets[r.accession]=fams;k_labels[r.accession]=ks
  sups=sorted(label_support[t] for t in ks)
  iden=nearest.get(r.accession,(None,None))[0]
  records.append({'accession':r.accession,'architecture':r.architecture,'domain_count':int(r.domain_count),'length':int(r.length),'taxid':str(r.taxid),'superkingdom':lineage.get(r.accession,'Unknown'),'split':r.split,'K_positive_count':len(ks),'total_in_scope_labels':len(ls),'retention_fraction':len(ks)/max(1,len(ls)),'label_pass':bool(ks) and len(ks)/max(1,len(ls))>=.8,'min_label_support':min(sups) if sups else None,'median_label_support':float(np.median(sups)) if sups else None,'nearest_identity':iden,'nn_no_hit':iden is None,'log_species_frequency':math.log1p(r.species_frequency),'min_label_support_log':math.log(min(sups)) if sups else None,'median_label_support_log':math.log(float(np.median(sups))) if sups else None,'log_length':math.log(max(1,int(r.length)))})
 df=pd.DataFrame(records).set_index('accession',drop=False)
 df['architecture_seen_train']=df.architecture.isin(train_arch)
 df['architecture_seen_dev']=df.architecture.isin(dev_arch)
 df['all_components_seen_train']=[famsets[a].issubset(domain_support.keys()) for a in df.index]
 df['logical_sdua']=df.split.eq('test')&df.domain_count.ge(2)&~df.architecture_seen_train&df.all_components_seen_train
 df['supported_primary_domain']=df.logical_sdua&~df.architecture_seen_dev
 for k in [1,2,5,10]:
  df[f'domain_support_ge_{k}']=[all(domain_support.get(f,0)>=k for f in famsets[a]) for a in df.index]
 df['context_support']=[all(len(domain_arches.get(f,set()))>=2 for f in famsets[a]) for a in df.index]
 df['train_arch_support']=[arch_train_count.get(x,0) for x in df.architecture]
 df['train_arch_components']=[arch_train_components.get(x,0) for x in df.architecture]
 df['eligible_seen_control']=df.split.eq('test')&df.domain_count.ge(2)&df.architecture_seen_train&df.train_arch_support.ge(5)&df.train_arch_components.ge(2)&df.label_pass
 return df,famsets,k_labels

def match_one(sd, co, stratum):
 if sd.empty or co.empty:return pd.DataFrame(),{'stratum':stratum,'sdua':len(sd),'eligible_controls':len(co),'matched_pairs':0,'unmatched_sdua':len(sd),'max_abs_smd':None}
 exact=['domain_count','superkingdom','kbin','nn_no_hit']
 sd=sd.copy();co=co.copy()
 def kb(x):return '1' if x==1 else ('2' if x==2 else ('3-4' if x<=4 else '5+'))
 sd['kbin']=sd.K_positive_count.map(kb);co['kbin']=co.K_positive_count.map(kb)
 groups=defaultdict(list)
 for a,r in co.iterrows():groups[tuple(r[x] for x in exact)].append(a)
 controls={k:co.loc[ids] for k,ids in groups.items()}
 candidate_counts={};
 def eligible(s, c):
  mask=(c.log_length-s.log_length).abs().le(.20)&(c.min_label_support_log-s.min_label_support_log).abs().le(.50)&(c.median_label_support_log-s.median_label_support_log).abs().le(.50)&(c.log_species_frequency-s.log_species_frequency).abs().le(.70)
  if not s.nn_no_hit:mask &= c.nearest_identity.notna()&(c.nearest_identity-s.nearest_identity).abs().le(.05)
  return c[mask]
 group_by_sd={}
 for a,s in sd.iterrows():
  key=tuple(s[x] for x in exact);c=controls.get(key,co.iloc[0:0]);cand=eligible(s,c);candidate_counts[a]=len(cand);group_by_sd[a]=cand.index.tolist()
 order=sorted(sd.index,key=lambda a:(candidate_counts[a],a));used=set();pairs=[]
 for a in order:
  cand=[c for c in group_by_sd[a] if c not in used]
  if not cand:continue
  s=sd.loc[a]; cdf=co.loc[cand]
  # Frozen covariate-distance: standardized by fixed calipers, then accession tie-break.
  d=((cdf.log_length-s.log_length)/.20)**2+((cdf.min_label_support_log-s.min_label_support_log)/.50)**2+((cdf.median_label_support_log-s.median_label_support_log)/.50)**2+((cdf.log_species_frequency-s.log_species_frequency)/.70)**2
  if not s.nn_no_hit:d=d+((cdf.nearest_identity-s.nearest_identity)/.05)**2
  c=min(d.sort_values(kind='stable').index,key=lambda x:(float(d.loc[x]),x));used.add(c);pairs.append({'stratum':stratum,'sdua_accession':a,'control_accession':c,'architecture':s.architecture,'control_architecture':co.loc[c,'architecture'],'candidate_controls_before_matching':candidate_counts[a]})
 pdf=pd.DataFrame(pairs)
 metrics={}
 if len(pdf):
  left=sd.loc[pdf.sdua_accession];right=co.loc[pdf.control_accession]
  for col in ['log_length','min_label_support_log','median_label_support_log','nearest_identity','log_species_frequency']:
   x=left[col].dropna().astype(float);y=right[col].dropna().astype(float)
   denom=math.sqrt((x.var(ddof=1)+y.var(ddof=1))/2) if len(x)>1 and len(y)>1 else 0
   metrics[col]=float((x.mean()-y.mean())/denom) if denom else None
 summary={'stratum':stratum,'sdua':len(sd),'eligible_controls':len(co),'matched_pairs':len(pdf),'unmatched_sdua':len(sd)-len(pdf),'max_abs_smd':max([abs(x) for x in metrics.values() if x is not None],default=None),'smd':metrics,'candidate_count_median':float(np.median(list(candidate_counts.values()))) if candidate_counts else None}
 return pdf,summary

def gate():
 p=pd.read_csv(PROT,sep='\t',dtype={'accession':str,'taxid':str}).fillna('')
 p['sequence_sha256']=p.sequence.map(lambda s:hashlib.sha256(s.encode()).hexdigest())
 a=pd.read_csv(ARCH,sep='\t',dtype={'accession':str})
 x=a.merge(p,on='accession',how='inner',suffixes=('','_p'))
 x=x[x.domain_count.between(1,6)].sort_values('accession')
 x['sequence_representative']=x.groupby('sequence_sha256').accession.transform('min')
 all_arch=x.copy()
 reps=x[x.accession.eq(x.sequence_representative)].copy().set_index('accession',drop=False)
 all_arch=all_arch.drop(columns=['sequence'],errors='ignore')
 reps=reps.drop(columns=['sequence'],errors='ignore')
 if not FASTA.exists():raise SystemExit('Run prepare-fasta first')
 # Need precomputed all-vs-all hit table to assign low-identity components.
 if not HITS.exists():raise SystemExit(f'Run MMseqs2 all-vs-all and save {HITS}')
 ordinary,low,ord_min,low_min,hit_counts=get_split_map(reps,all_arch)
 reps['split']=[low[z] for z in reps.accession]
 reps['ordinary_split']=[ordinary[z] for z in reps.accession]
 reps['low_identity_component']=[low_min[z] for z in reps.accession]
 reps['ordinary_component']=[ord_min[z] for z in reps.accession]
 # Preserve deterministic pool table and sequence-unit representatives.
 all_arch['split']=[low[a] for a in all_arch.sequence_representative]
 all_arch['ordinary_split']=[ordinary[a] for a in all_arch.sequence_representative]
 all_arch['sequence_sha256']=all_arch.sequence_sha256
 # Map accession rows to sequence-unit group names; supports are computed on reps only.
 all_arch.to_csv(PROC/'full_scale_split_assignment.tsv.gz',sep='\t',index=False,compression='gzip')
 reps.reset_index(drop=True)[['accession','sequence_sha256','low_identity_component','split','ordinary_split','architecture','architecture_sha256','domain_count','length','taxid','lineage','gene_primary']].to_csv(PROC/'full_scale_split_representatives.tsv.gz',sep='\t',index=False,compression='gzip')
 # Train nearest-neighbor identity is computed after the deterministic split.
 nearest,local=scan_nearest(set(reps.loc[reps.split.eq('train'),'accession']),set(reps.accession))
 reps['nearest_identity']=[nearest[a][0] for a in reps.accession];reps['local_best_identity']=[local[a][0] for a in reps.accession];reps['nn_no_hit']=reps.nearest_identity.isna()
 labels=parse_labels(set(reps.accession))
 lineage=taxonomy_group(p)
 # Taxon frequency is train-only and recomputed on unique sequence units.
 train0=reps[reps.split.eq('train')]
 species=train0.taxid.value_counts().to_dict();reps['species_frequency']=[species.get(t,0) for t in reps.taxid]
 # Label vocabulary/support separately for ordinary and low-identity splits.
 out_strata=[];match_rows=[];match_summaries=[];all_candidates=[];overlaps=[];label_tables=[];domain_tables=[]
 for splitname,splitmap in [('low_identity',low),('ordinary',ordinary)]:
  r=reps.copy();r['split']=[splitmap[a] for a in r.accession]
  r['low_identity_component']=r.low_identity_component if splitname=='low_identity' else r.ordinary_component
  # Build train-only term support and train architecture/component diversity.
  train=r[r.split.eq('train')];counts=Counter();tarch=defaultdict(set);tcomp=defaultdict(set)
  for a in train.accession:
   for term in labels.get(a,set()):counts[term]+=1;tarch[term].add(r.at[a,'architecture']);tcomp[term].add(r.at[a,'low_identity_component'])
  ntrain=len(train);K={t for t,n in counts.items() if n>=50 and len(tcomp[t])>=3 and len(tarch[t])>=2 and ntrain-n>=50}
  term_support={t:counts[t] for t in K}
  model_train=set(a for a in train.accession if labels.get(a,set())&K)
  train_arch=set(r.loc[r.accession.isin(model_train),'architecture']);dev_arch=set(r.loc[r.split.isin(['train','validation'])&r.accession.isin(set(a for a in r.accession if labels.get(a,set())&K)),'architecture'])
  # Keep the low-identity invariant references explicitly. The loop also
  # computes ordinary-split diagnostics; those must not overwrite the sets
  # used to assert the primary low-identity SDUA invariant below.
  if splitname=='low_identity':
   lowid_train_arch=set(train_arch);lowid_dev_arch=set(dev_arch)
  family_support=Counter();family_arch=defaultdict(set)
  arch_train_count=Counter();arch_train_components=defaultdict(set)
  for a in model_train:
   arch=r.at[a,'architecture'];arch_train_count[arch]+=1;arch_train_components[arch].add(r.at[a,'low_identity_component'])
   for f in set(arch.split('|')):family_support[f]+=1;family_arch[f].add(arch)
  fam_arch_count={f:len(v) for f,v in family_arch.items()}
  labelsupport_rows=[{'split_type':splitname,'go_id':t,'train_positive_units':counts[t],'train_components':len(tcomp[t]),'train_architectures':len(tarch[t]),'unobserved_train_units':ntrain-counts[t],'in_K':t in K} for t in counts]
  label_tables.extend(labelsupport_rows)
  feat,famsets,klabels=make_features(r,labels,K,{t:counts[t] for t in K},family_support,family_arch,arch_train_count,{a:len(c) for a,c in arch_train_components.items()},nearest,lineage,train_arch,dev_arch)
  # features architecture support component counts are joined by exact architecture.
  feat['train_arch_components']=[len(arch_train_components.get(a,set())) for a in feat.architecture]
  feat['ordinary_or_lowid']=splitname
  test=feat[(feat.split=='test')&(feat.domain_count>=2)]
  eligible=test[test.label_pass]
  test_arch_set=set(r.loc[r.split.eq('test'),'architecture']); arch_seen=Counter(r.loc[r.accession.isin(model_train),'architecture'])
  overlap=int(eligible.architecture.isin(train_arch).sum()); denominator=len(eligible)
  overlaps.append({'split':splitname,'numerator_architecture_seen_train':overlap,'denominator_label_eligible_multidomain_test':denominator,'rate':overlap/max(1,denominator),'unique_test_architectures':int(eligible.architecture.nunique()),'train_architectures':len(train_arch),'K_labels':len(K),'label_eligible_test_proteins':denominator})
  if splitname=='ordinary':continue
  # Recreate actual train/validation architecture exposure from supervised units.
  actual_val=set(a for a in r.loc[r.split.eq('validation'),'accession'] if labels.get(a,set())&K)
  val_arch=set(r.loc[r.accession.isin(actual_val),'architecture'])
  # Primary test covariates and candidates.
  feat['architecture_seen_dev']=feat.architecture.isin(train_arch|val_arch)
  strata_defs={'SDUA-1':lambda a:all(family_support.get(f,0)>=1 for f in a),'SDUA-2':lambda a:all(family_support.get(f,0)>=2 for f in a),'SDUA-5':lambda a:all(family_support.get(f,0)>=5 for f in a),'SDUA-10':lambda a:all(family_support.get(f,0)>=10 for f in a),'SDUA-context':lambda a:all(fam_arch_count.get(f,0)>=2 for f in a)}
  logical=feat[feat.logical_sdua]
  for name,pred in strata_defs.items():
   candidates=logical[logical.accession.map(lambda a:pred(famsets[a]))].copy()
   candidates['stratum']=name
   strict=candidates[candidates.label_pass & ~candidates.architecture.isin(val_arch)]
   controls=feat[feat.eligible_seen_control].copy()
   pdf,ms=match_one(strict,controls,name)
   if len(pdf):match_rows.append(pdf)
   match_summaries.append(ms)
   out_strata.append({'split':'low_identity','stratum':name,'logical_sdua_proteins':len(candidates),'logical_sdua_unseen_train_architectures':int(candidates.architecture.nunique()),'with_ge1_train_eligible_GO_MF_label':int(candidates.K_positive_count.gt(0).sum()),'diagnostic_ge1_eligible_labels':int(candidates.K_positive_count.ge(1).sum()),'diagnostic_ge2_eligible_labels':int(candidates.K_positive_count.ge(2).sum()),'diagnostic_ge3_eligible_labels':int(candidates.K_positive_count.ge(3).sum()),'label_retention_pass':int(candidates.label_pass.sum()),'evaluable_sdua_proteins':len(strict),'evaluable_unseen_architectures':int(strict.architecture.nunique()),'eligible_seen_controls':int(len(controls)),'matched_pairs':int(ms['matched_pairs']),'unmatched_sdua':int(ms['unmatched_sdua']),'max_abs_smd':ms['max_abs_smd'],'median_K_label_count':float(candidates.K_positive_count.median()) if len(candidates) else None,'median_retention':float(candidates.retention_fraction.median()) if len(candidates) else None})
   for _,z in candidates.iterrows():
    row=z.to_dict();row.update({'stratum':name,'supported_evaluable':bool(z.accession in set(strict.accession)),'failure_reason':'' if z.accession in set(strict.accession) else ('label_support_or_retention' if not z.label_pass else 'architecture_seen_in_validation')})
    all_candidates.append(row)
  # Train-only component and GO support tables for primary split.
  for f,n in family_support.items():domain_tables.append({'pfam':f,'train_actual_labeled_units':n,'train_ordered_architectures':fam_arch_count.get(f,0),'train_only':True})
  # Add control details and candidate file after all strata.
 pd.DataFrame(out_strata).to_csv(RFS/'full_scale_sdua_strata.csv',index=False)
 pd.DataFrame(overlaps).to_csv(RFS/'full_scale_architecture_overlap.csv',index=False)
 pd.DataFrame(label_tables).to_csv(PROC/'full_scale_go_label_support.csv.gz',index=False,compression='gzip')
 pd.DataFrame(domain_tables).drop_duplicates('pfam').to_csv(PROC/'full_scale_domain_support.csv',index=False)
 pd.DataFrame(all_candidates).to_csv(PROC/'full_scale_sdua_candidates.tsv.gz',sep='\t',index=False,compression='gzip')
 if match_rows:pd.concat(match_rows,ignore_index=True).to_csv(RFS/'full_scale_matched_controls.csv',index=False)
 pd.DataFrame(match_summaries).to_csv(RFS/'full_scale_match_summary.csv',index=False)
 # Main low-identity strict overlap invariant.
 strict_acc={r['accession'] for r in all_candidates if r['supported_evaluable']}
 strict_arch=set(reps.loc[reps.accession.isin(strict_acc),'architecture'])
 assert not strict_arch.intersection(lowid_train_arch), 'Strict SDUA architecture overlaps actual low-identity train pool'
 if strict_arch.intersection(lowid_dev_arch):raise AssertionError('strict supported architecture appears in low-identity development pool')
 # Candidate and split QC summaries.
 s_counts=Counter(reps.split);o_counts=Counter(reps.ordinary_split)
 nearest_stats={'lowid_test_no_hit':int(reps.loc[reps.split.eq('test'),'nn_no_hit'].sum()),'lowid_test_total':int(reps.split.eq('test').sum())}
 counts={'full_swissprot_proteins':len(p),'valid_architecture_proteins':len(a),'low_identity_sequence_units':len(reps),'clean_multidomain_proteins':int(a.domain_count.between(2,6).sum()),'unique_ordered_architectures_all_clean':int(a.architecture.nunique()),'low_identity_split_counts':dict(s_counts),'ordinary_split_counts':dict(o_counts),'hit_counts':hit_counts,'nearest_identity_censoring':nearest_stats,'generated_utc':datetime.now(timezone.utc).isoformat()}
 (RFS/'full_scale_gate_core.json').write_text(json.dumps(counts,indent=2,ensure_ascii=False)+'\n')
 pd.DataFrame([{'split':'low_identity','assignment_count':dict(s_counts)},{'split':'ordinary','assignment_count':dict(o_counts)}]).to_json(PROC/'full_scale_split_counts.json',orient='records',indent=2)
 print(json.dumps(counts,indent=2,ensure_ascii=False))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare-fasta','gate']);args=ap.parse_args()
 prepare_fasta() if args.command=='prepare-fasta' else gate()
if __name__=='__main__':main()
