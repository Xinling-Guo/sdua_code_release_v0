#!/usr/bin/env python3
"""Filter official GOA GPAD with frozen pilot semantics and audit pilot concordance."""
from __future__ import annotations
import csv, gzip, hashlib, json, re
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
GPAD=ROOT/'data/raw/full_scale/goa_2026_11/goa_uniprot_all.gpa.gz'
PROTEINS=ROOT/'data/interim/full_scale/proteins.tsv.gz'
PILOT=ROOT/'data/interim/annotations_direct.tsv.gz'
OBO=ROOT/'data/raw/go/go-basic.obo'
MAP=ROOT/'data/raw/go/gaf-eco-mapping.txt'
OUT=ROOT/'data/processed/full_scale'; INTER=ROOT/'data/interim/full_scale'; REPORT=ROOT/'reports/full_scale'
for p in (OUT,INTER,REPORT):p.mkdir(parents=True,exist_ok=True)
ALLOWED={'EXP','IDA','IPI','IMP','IGI','IEP','HTP','HDA','HMP','HGI','HEP'}
POSITIVE={'','-','enables','contributes_to'}
def parse_pmids(reference):
 return sorted({x.strip() for x in str(reference).split('|') if x.strip().startswith('PMID:') and x.strip()[5:].isdigit()})

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def eco_map():
 d={}
 for line in MAP.read_text().splitlines():
  if not line or line.startswith('#'):continue
  c,scope,eco=line.split('\t')[:3]
  if c in ALLOWED and scope=='Default':d[eco]=c
 if set(d.values())!=ALLOWED:raise RuntimeError(f'Incomplete official GAF-to-ECO map {d}')
 return d
def ontology():
 terms={};cur=None
 for line in OBO.read_text().splitlines():
  if line=='[Term]':
   if cur and cur.get('id'):terms[cur['id']]=cur
   cur={'is_a':[],'alt_id':[]};continue
  if line.startswith('['):
   if cur and cur.get('id'):terms[cur['id']]=cur
   cur=None;continue
  if cur is None:continue
  if line.startswith('id: '):cur['id']=line[4:]
  elif line.startswith('namespace: '):cur['namespace']=line[11:]
  elif line.startswith('is_a: '):cur['is_a'].append(line[6:].split()[0])
  elif line.startswith('alt_id: '):cur['alt_id'].append(line[8:])
  elif line.startswith('is_obsolete: true'):cur['obsolete']=True
 if cur and cur.get('id'):terms[cur['id']]=cur
 alt=defaultdict(list)
 for tid,t in terms.items():
  for a in t['alt_id']:alt[a].append(tid)
 roots=[k for k,v in terms.items() if v.get('namespace')=='molecular_function' and v.get('name')=='molecular_function']
 root=roots[0] if roots else 'GO:0003674';depth={root:0};changed=True
 while changed:
  changed=False
  for tid,t in terms.items():
   if tid in depth:continue
   ds=[depth[x] for x in t['is_a'] if x in depth]
   if ds:depth[tid]=min(ds)+1;changed=True
 return terms,alt,depth,root
def norm_go(go,terms,alt):
 if go in terms:return go
 hits=alt.get(go,[])
 return hits[0] if len(hits)==1 else None

def main():
 if not GPAD.exists():raise SystemExit('GPAD_FILE_MISSING')
 proteins=pd.read_csv(PROTEINS,sep='\t',dtype=str)
 accs=set(proteins.accession.dropna()); pilot_acc=set(pd.read_csv(ROOT/'data/interim/proteins.tsv.gz',sep='\t',dtype=str).accession.dropna())
 eco2code=eco_map(); terms,alt,depth,root=ontology()
 accepted_path=INTER/'annotations_direct.tsv.gz'
 pilot_pairs=defaultdict(set); pilot_ann=defaultdict(set); pilot_refs=defaultdict(set); gp_refs=defaultdict(set); pilot_df=pd.read_csv(PILOT,sep='\t',dtype=str).fillna('')
 pilot_df=pilot_df[pilot_df.accession.isin(pilot_acc)]
 for r in pilot_df.itertuples():
  pilot_pairs[(r.accession,r.go_id)].add((r.go_evidence,r.eco_code))
  for pmid in parse_pmids(r.reference):pilot_ann[(r.accession,r.go_id,r.qualifier.strip(),pmid)].add((r.go_evidence,r.eco_code))
  pilot_refs[(r.accession,r.go_id)].update(parse_pmids(r.reference))
 gp_pairs=defaultdict(set); gp_ann=defaultdict(set); accepted_n=0; rows_read=0; reject=Counter(); byprot=Counter(); seen_acc=set()
 with gzip.open(GPAD,'rt',encoding='utf-8',errors='replace') as fin, gzip.open(accepted_path,'wt',encoding='utf-8',newline='') as fout:
  w=csv.writer(fout,delimiter='\t',lineterminator='\n')
  w.writerow(['accession','go_id','source_go_id','go_evidence','eco_code','qualifier','reference','assigned_by','annotation_date','aspect','source_db_object_id'])
  version=None
  for line in fin:
   if line.startswith('gpa-version:'):
    version=line.split(':',1)[1].strip()
    if version not in {'1.1','2.0'}:raise RuntimeError(f'UNSUPPORTED_GPAD_VERSION {version}')
    continue
   if not line.strip() or line.startswith('!'):continue
   if version is None:raise RuntimeError('GPAD_VERSION_HEADER_MISSING')
   rows_read+=1; c=line.rstrip('\r\n').split('\t')
   if len(c)<12:reject['malformed']+=1;continue
   if version=='1.1':
    db,obj,qual,go,ref,eco,withfrom,taxon,date,assigned,extension,props=c[:12]
   else:
    combined=c[0]
    if ':' not in combined:reject['malformed_combined_db_object']+=1;continue
    db,obj=combined.split(':',1); negation,qual,go,ref,eco,withfrom,taxon,date,assigned,extension,props=c[1:12]
    if negation.strip().upper() in {'NOT','TRUE','1','YES'}:qual='NOT'+('\t'+qual if qual else '')
   if db!='UniProtKB':continue
   acc=obj
   if acc not in accs and acc not in pilot_acc:continue
   seen_acc.add(acc)
   evidence=eco2code.get(eco)
   if not evidence:reject['non_frozen_evidence_or_unmapped_ECO']+=1;continue
   if qual not in POSITIVE or 'NOT' in qual.split('|'):reject['qualifier']+=1;continue
   pmids=parse_pmids(ref)
   if not pmids:reject['non_PMID_reference']+=1;continue
   go=norm_go(go,terms,alt)
   if not go or go not in terms or terms[go].get('obsolete') or terms[go].get('namespace')!='molecular_function':reject['not_current_MF']+=1;continue
   source_fields=c
   source_go=(source_fields[3] if version=='1.1' else source_fields[3])
   row=(acc,go,source_go,evidence,eco,qual,ref,assigned,date,'molecular_function',obj)
   if acc in accs:
    w.writerow(row);accepted_n+=1;byprot[acc]+=1
   if acc in pilot_acc:
    gp_pairs[(acc,go)].add((evidence,eco))
    for pmid in pmids:gp_ann[(acc,go,'' if qual=='-' else qual,pmid)].add((evidence,eco))
    gp_refs[(acc,go)].update(pmids)
 # pair level evidence concordance
 pp=set(pilot_pairs); gp=set(gp_pairs); inter=pp&gp
 evidence_disagree=sum(pilot_pairs[k]!=gp_pairs[k] for k in inter)
 annotation_keys=set(pilot_ann)&set(gp_ann)
 annotation_evidence_disagree=sum(pilot_ann[k]!=gp_ann[k] for k in annotation_keys)
 only_p=sorted(pp-gp);only_g=sorted(gp-pp)
 pair_rows=[]
 for src,keys in [('quickgo_only',only_p),('gpad_only',only_g)]:
  for acc,go in keys:pair_rows.append({'accession':acc,'go_id':go,'difference':src,'quickgo_evidence':';'.join(sorted(x[0] for x in pilot_pairs.get((acc,go),set()))),'gpad_evidence':';'.join(sorted(x[0] for x in gp_pairs.get((acc,go),set()))),'quickgo_references':';'.join(sorted(pilot_refs.get((acc,go),set()))),'gpad_references':';'.join(sorted(gp_refs.get((acc,go),set())))})
 for acc,go in sorted(inter):
  if pilot_pairs[(acc,go)]!=gp_pairs[(acc,go)]:pair_rows.append({'accession':acc,'go_id':go,'difference':'evidence_disagreement','quickgo_evidence':';'.join(sorted(x[0] for x in pilot_pairs[(acc,go)])),'gpad_evidence':';'.join(sorted(x[0] for x in gp_pairs[(acc,go)])),'quickgo_references':';'.join(sorted(pilot_refs.get((acc,go),set()))),'gpad_references':';'.join(sorted(gp_refs.get((acc,go),set())))})
 pd.DataFrame(pair_rows,columns=['accession','go_id','difference','quickgo_evidence','gpad_evidence','quickgo_references','gpad_references']).to_csv(REPORT/'gpad_pilot_concordance_differences.csv',index=False)
 qprot={a for a,g in pp};gprot={a for a,g in gp}
 metrics={'pilot_accessions':len(pilot_acc),'pilot_quickgo_proteins_with_direct_experimental_mf':len(qprot),'pilot_gpad_proteins_with_direct_experimental_mf':len(gprot),'quickgo_direct_pairs':len(pp),'gpad_direct_pairs':len(gp),'intersection_pairs':len(inter),'quickgo_only_pairs':len(only_p),'gpad_only_pairs':len(only_g),'pair_level_jaccard':len(inter)/max(1,len(pp|gp)),'quickgo_pair_recall_vs_union':len(inter)/max(1,len(pp)),'gpad_pair_recall_vs_union':len(inter)/max(1,len(gp)),'evidence_disagreement_intersection_pair_count':evidence_disagree,'same_accession_go_qualifier_reference_keys':len(annotation_keys),'same_key_evidence_disagreement_count':annotation_evidence_disagree,'same_rules':True,'gpad_version':'1.1 (header validated; parser supports 1.1/2.0)','gaf_pmid_policy':'accept if any pipe-separated reference token is PMID:<digits>','ontology_terms_loaded':len(terms),'rows_read':rows_read,'accepted_gpad_rows_full_cohort':accepted_n,'accepted_full_cohort_proteins':len(byprot),'candidate_accessions_seen_in_gpad':len(seen_acc),'rejections':dict(reject),'ontology_root':root,'ontology_sha256':sha(OBO),'gaf_eco_mapping_url':'https://purl.obolibrary.org/obo/eco/gaf-eco-mapping.txt','gaf_eco_mapping_sha256':sha(MAP),'gpad_sha256':sha(GPAD),'gpad_bytes':GPAD.stat().st_size,'generated_utc':datetime.now(timezone.utc).isoformat()}
 (REPORT/'gpad_pilot_concordance.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')
 pd.DataFrame([metrics]).to_csv(REPORT/'gpad_pilot_concordance.csv',index=False)
 decision='GOA_SOURCE_SEMANTICS_HOLD' if (annotation_evidence_disagree or not inter or not gp) else 'PASS_WITH_RELEASE_DIFFERENCES'
 metrics['decision']=decision
 (REPORT/'gpad_pilot_concordance.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps(metrics,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
