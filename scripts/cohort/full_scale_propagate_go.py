#!/usr/bin/env python3
"""Propagate frozen direct experimental GO-MF labels over GO is_a only."""
import gzip,csv,json,hashlib
from collections import defaultdict,Counter
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data/interim/full_scale/annotations_direct.tsv.gz'; O=ROOT/'data/raw/go/go-basic.obo'; OUT=ROOT/'data/interim/full_scale/labels_propagated.tsv.gz'; REP=ROOT/'reports/full_scale'
ALLOWED={'EXP','IDA','IPI','IMP','IGI','IEP','HTP','HDA','HMP','HGI','HEP'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 terms={};cur=None
 for line in O.read_text().splitlines():
  if line=='[Term]':
   if cur and cur.get('id'):terms[cur['id']]=cur
   cur={'is_a':[],'alt_id':[]};continue
  if line.startswith('['):
   if cur and cur.get('id'):terms[cur['id']]=cur
   cur=None;continue
  if cur is None:continue
  if line.startswith('id: '):cur['id']=line[4:]
  elif line.startswith('name: '):cur['name']=line[6:]
  elif line.startswith('namespace: '):cur['namespace']=line[11:]
  elif line.startswith('is_a: '):cur['is_a'].append(line[6:].split()[0])
  elif line.startswith('alt_id: '):cur['alt_id'].append(line[8:])
  elif line.startswith('is_obsolete: true'):cur['obsolete']=True
 if cur and cur.get('id'):terms[cur['id']]=cur
 alt=defaultdict(list)
 for k,v in terms.items():
  for a in v['alt_id']:alt[a].append(k)
 root=next((k for k,v in terms.items() if v.get('namespace')=='molecular_function' and v.get('name')=='molecular_function'),'GO:0003674')
 depth={root:0};change=True
 while change:
  change=False
  for k,v in terms.items():
   if k in depth:continue
   ds=[depth[x] for x in v['is_a'] if x in depth]
   if ds:depth[k]=min(ds)+1;change=True
 ann=pd.read_csv(D,sep='\t',dtype=str).fillna(''); invalid=Counter(); missing=set(); direct=[]
 for r in ann.itertuples():
  go=r.go_id
  if go not in terms and len(alt.get(go,[]))==1:go=alt[go][0]
  if go not in terms or terms[go].get('obsolete') or terms[go].get('namespace')!='molecular_function':invalid['not_current_mf']+=1;missing.add(r.source_go_id);continue
  direct.append((r.accession,go,r.source_go_id,r.go_evidence,r.reference))
 unique={}
 for row in direct:unique.setdefault((row[0],row[1]),row)
 missing_fraction=len(missing)/max(1,ann.source_go_id.nunique())
 with gzip.open(OUT,'wt',encoding='utf-8',newline='') as f:
  w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['accession','go_id','direct_go_id','evidence','reference','is_direct','depth'])
  propagated=set()
  for acc,go,source_go,evidence,ref in unique.values():
   todo=[go];seen={go}
   while todo:
    node=todo.pop()
    for parent in terms[node]['is_a']:
     if parent in terms and parent not in seen:seen.add(parent);todo.append(parent)
   for term in seen:
    if depth.get(term,-1)<3:continue
    key=(acc,term)
    if key in propagated:continue
    propagated.add(key);w.writerow([acc,term,go,evidence,ref,int(term==go),depth[term]])
 counts={'direct_rows':len(ann),'unique_direct_protein_go_pairs':int(ann[['accession','go_id']].drop_duplicates().shape[0]),'direct_experimental_mf_proteins':int(ann.accession.nunique()),'propagated_protein_go_pairs':len(propagated),'propagated_label_proteins':len({a for a,t in propagated}),'ontology_terms':len(terms),'ontology_root':root,'ontology_data_version':next((x.split(':',1)[1].strip() for x in O.read_text().splitlines() if x.startswith('data-version:')),''),'ontology_sha256':sha(O),'invalid_rows':dict(invalid),'missing_or_obsolete_source_terms':len(missing),'missing_fraction':missing_fraction,'status':'PASS' if missing_fraction<=.01 else 'BLOCKED_SOURCE_VERSION','generated_utc':datetime.now(timezone.utc).isoformat()}
 (REP/'full_scale_go_propagation.json').write_text(json.dumps(counts,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps(counts,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
