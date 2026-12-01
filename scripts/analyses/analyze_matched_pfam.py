#!/usr/bin/env python3
"""One-time post-outcome Pfam scoring on the frozen ECOD-selected intersection.
No model fitting; reads frozen M1/M2 score archives and calls the frozen CGM helper.
"""
from __future__ import annotations
import hashlib, json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reports/post_outcome_ecod_matched_pfam'
sys.path.insert(0,str(ROOT/'scripts'))
from run_performance_gate import cgm

def sha(p:Path)->str:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def ess(w):
 w=np.asarray(w,float);return float(w.sum()**2/(w@w)) if len(w) and (w@w)>0 else 0.
def concentration(values):
 v=pd.Series(values,dtype='string').value_counts();n=int(v.sum())
 return {'unique':int(len(v)),'largest_n':int(v.iloc[0]) if n else 0,'largest_fraction':float(v.iloc[0]/n) if n else None,'top10_n':int(v.iloc[:10].sum()) if n else 0,'top10_fraction':float(v.iloc[:10].sum()/n) if n else None}
def ap_rows(y,p):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  return np.asarray([average_precision_score(yi,pi) for yi,pi in zip(y,p)],float)
def main():
 inputs={};results=[];perprotein=[]
 manifest=pd.read_csv(ROOT/'reports/ecod_replication/cohort_manifest.csv',dtype=str).fillna('')
 manifest['concordant_replication_member']=manifest.concordant_replication_member.str.lower().eq('true')
 selected=manifest[manifest.concordant_replication_member].copy()
 K=(ROOT/'plan/performance_gate_v1/GO_vocabulary_K.txt').read_text().splitlines()
 inputs['plan/performance_gate_v1/GO_vocabulary_K.txt']=sha(ROOT/'plan/performance_gate_v1/GO_vocabulary_K.txt')
 weights=pd.read_csv(ROOT/'plan/performance_gate_v1/fixed_overlap_weights.csv')
 inputs['plan/performance_gate_v1/fixed_overlap_weights.csv']=sha(ROOT/'plan/performance_gate_v1/fixed_overlap_weights.csv')
 # Recheck frozen prerequisites; do not recompute or change the selected population.
 if len(selected)!=538 or selected.accession.duplicated().any():raise RuntimeError('selected manifest count/ID integrity failure')
 if selected.groupby('original_group').size().to_dict()!={'core_sdua':229,'seen_reference':309}:raise RuntimeError('group membership count changed')
 for group, group_npz in [('core_sdua','core_sdua'),('seen_reference','seen_reference')]:
  unitpath=ROOT/f'plan/performance_gate_v1/{group}_test_units.csv';inputs[str(unitpath.relative_to(ROOT))]=sha(unitpath)
  units=pd.read_csv(unitpath,dtype={'accession':str,'sequence_sha256':str})
  s=selected[selected.original_group.eq(group)].copy()
  s=s.merge(units[['accession','sequence_sha256','architecture','low_identity_component']],on='accession',how='left',validate='one_to_one',suffixes=('_ecod','_pfam'))
  if s.sequence_sha256_ecod.isna().any() or not (s.sequence_sha256_ecod==s.sequence_sha256_pfam).all():raise RuntimeError('sequence hash alignment failure')
  s['pfam_architecture']=s.architecture
  s['weight_raw']=s.accession.map(weights[weights.group.eq(group)].set_index('accession').overlap_weight)
  if s.weight_raw.isna().any() or not np.allclose(s.weight_raw,s.overlap_weight.astype(float),rtol=0,atol=1e-14):raise RuntimeError('weight mismatch')
  s['weight_normalized']=s.weight_raw/s.weight_raw.sum()
  for model in ['M1_Pfam_bag','M2_Pfam_bag_order']:
   p=ROOT/f'results/performance_gate_v1/scores/{model}/{group_npz}.npz';inputs[str(p.relative_to(ROOT))]=sha(p)
   z=np.load(p,allow_pickle=False)
   ids=z['accessions'].astype(str).tolist();idx={a:i for i,a in enumerate(ids)}
   if len(idx)!=len(ids) or set(ids)!=set(units.accession.astype(str)):raise RuntimeError(f'{model}/{group}: accession mismatch')
   if z['K'].astype(str).tolist()!=K:raise RuntimeError(f'{model}/{group}: K order mismatch')
   if z['pred'].shape!=(len(units),len(K)) or z['y'].shape!=(len(units),len(K)):raise RuntimeError('matrix shape mismatch')
   loc=[idx[a] for a in s.accession.astype(str)]
   y=z['y'][loc];pred=z['pred'][loc]
   if not np.isfinite(pred).all():raise RuntimeError('nonfinite selected prediction')
   # Both model archives store the same fixed GO truth for a group.
   if model=='M1_Pfam_bag':reference_truth=y.copy()
   elif not np.array_equal(y,reference_truth):raise RuntimeError('M1/M2 truth mismatch')
   ap=ap_rows(y,pred)
   raw=float(ap.mean())
   weighted=float(np.average(ap,weights=s.weight_raw))
   positive=s.weight_raw.to_numpy(float)>0
   ap_pos=ap[positive];w=s.weight_raw.to_numpy(float)[positive]
   wn=w/w.sum()
   arch=s.loc[positive,'pfam_architecture'].astype(str).to_numpy()
   comp=s.loc[positive,'low_identity_component'].astype(str).to_numpy()
   results.append({'model':model,'group':group,'selected_proteins':len(s),'positive_weight_proteins':int(positive.sum()),'pfam_architectures':int(s.pfam_architecture.nunique()),'positive_weight_pfam_architectures':int(pd.Series(arch).nunique()),'sequence_components':int(s.low_identity_component.nunique()),'positive_weight_sequence_components':int(pd.Series(comp).nunique()),'raw_protein_mean_AP':raw,'weighted_AP':weighted,'ESS':ess(w),'architecture_largest_fraction_all_units':concentration(s.pfam_architecture)['largest_fraction'],'architecture_top10_fraction_all_units':concentration(s.pfam_architecture)['top10_fraction'],'architecture_largest_fraction_positive_weight':concentration(arch)['largest_fraction'],'architecture_top10_fraction_positive_weight':concentration(arch)['top10_fraction'],'component_largest_fraction_all_units':concentration(s.low_identity_component)['largest_fraction'],'component_top10_fraction_all_units':concentration(s.low_identity_component)['top10_fraction'],'component_largest_fraction_positive_weight':concentration(comp)['largest_fraction'],'component_top10_fraction_positive_weight':concentration(comp)['top10_fraction'],'weight_sum_raw':float(w.sum()),'weight_sum_normalized':float(wn.sum())})
   for a,ap_i,w_i,arch_i,comp_i in zip(s.accession,ap,s.weight_raw,s.pfam_architecture,s.low_identity_component):
    perprotein.append({'model':model,'group':group,'accession':a,'protein_AP':float(ap_i),'original_overlap_weight':float(w_i),'selected_group_normalized_weight':float(w_i/s.weight_raw.sum()),'pfam_architecture':arch_i,'low_identity_component':comp_i})
 # Calculate each model's gap using the original frozen two-way CGM helper.
 table=pd.DataFrame(results)
 for model in ['M1_Pfam_bag','M2_Pfam_bag_order']:
  gcore=table[(table.model==model)&(table.group=='core_sdua')].iloc[0]
  gseen=table[(table.model==model)&(table.group=='seen_reference')].iloc[0]
  pp=pd.DataFrame([r for r in perprotein if r['model']==model])
  core=pp[pp.group.eq('core_sdua')].copy();seen=pp[pp.group.eq('seen_reference')].copy()
  # Recover signed centered influence inputs exactly as interval_delta: group AP centered,
  # seen sign +, core sign -; CGM weights normalized within each selected group.
  apc=core.protein_AP.to_numpy(float);aps=seen.protein_AP.to_numpy(float)
  wc=core.original_overlap_weight.to_numpy(float);ws=seen.original_overlap_weight.to_numpy(float)
  mc=float(np.average(apc,weights=wc));ms=float(np.average(aps,weights=ws));gap=ms-mc
  vals=np.r_[apc-mc,-(aps-ms)]
  wnorm=np.r_[wc/wc.sum(),ws/ws.sum()]
  groups=np.r_[np.zeros(len(core),int),np.ones(len(seen),int)]
  arch=np.r_[core.pfam_architecture.astype(str),seen.pfam_architecture.astype(str)]
  comp=np.r_[core.low_identity_component.astype(str),seen.low_identity_component.astype(str)]
  ci=cgm(vals,groups,arch,comp,wnorm,.05)
  if ci.get('status')=='OK':ci.update({'estimate':gap,'ci_lower':gap-ci['critical_value']*ci['se'],'ci_upper':gap+ci['critical_value']*ci['se']})
  else:raise RuntimeError(f'CI not estimable for {model}: {ci}')
  results.append({'model':model,'group':'contrast','selected_proteins':len(core)+len(seen),'positive_weight_proteins':len(core)+len(seen),'pfam_architectures':int(pd.Series(arch).nunique()),'sequence_components':int(pd.Series(comp).nunique()),'weighted_seen_minus_core_gap':gap,'ci95_lower':ci['ci_lower'],'ci95_upper':ci['ci_upper'],'ci_se':ci['se'],'ci_df':ci['df'],'ci_variance':ci['variance'],'V_architecture':ci['V_arch'],'V_sequence_component':ci['V_component'],'V_intersection':ci['V_intersection'],'G_architecture':ci['G_arch'],'G_sequence_component':ci['G_component'],'ci_status':ci['status'],'core_ESS':float(gcore.ESS),'seen_ESS':float(gseen.ESS),'core_weighted_AP':float(gcore.weighted_AP),'seen_weighted_AP':float(gseen.weighted_AP),'core_raw_AP':float(gcore.raw_protein_mean_AP),'seen_raw_AP':float(gseen.raw_protein_mean_AP)})
  inputs[f'frozen_CGM_helper_sha:{model}']=sha(ROOT/'scripts/run_performance_gate.py')
 # Restore rows and persist complete output.
 pd.DataFrame(results).to_csv(OUT/'matched_intersection_pfam_results.csv',index=False)
 pd.DataFrame(perprotein).to_csv(OUT/'matched_intersection_pfam_per_protein.csv',index=False)
 execution={'analysis':'POST_OUTCOME_MATCHED_INTERSECTION_PFAM','status':'ANALYSIS_COMPLETED_VALID','created_local':'2026-11-13','timezone':'Asia/Shanghai','selection':'Existing ECOD concordant_replication_member=True rows only','models':['M1_Pfam_bag','M2_Pfam_bag_order'],'new_model_training':False,'new_embeddings':False,'new_ECOD_processing':False,'new_MMseqs':False,'weights':'Original overlap weights restricted to selected units and normalized within each group; propensity not refit','AP':'Per-protein average_precision_score over frozen 371 labels','contrast':'weighted seen minus weighted core','CI':'Existing scripts/run_performance_gate.py::cgm, two-sided alpha .05, Pfam architecture x original low-ID sequence-component clusters; no method changes','input_sha256':inputs,'analysis_spec_sha256':sha(OUT/'analysis_specification.md'),'analysis_script_sha256':sha(Path(__file__)),'outputs_sha256':{}}
 # hash outputs after they exist
 for rel in ['matched_intersection_pfam_results.csv','matched_intersection_pfam_per_protein.csv','input_alignment_and_eligibility.md','pre_analysis_alignment_check.json','analysis_specification.md']:
  execution['outputs_sha256'][f'reports/post_outcome_ecod_matched_pfam/{rel}']=sha(OUT/rel)
 (OUT/'run_manifest_and_hashes.md').write_text('# Run manifest and hashes\n\n```json\n'+json.dumps(execution,indent=2)+'\n```\n')
 print(pd.DataFrame(results).to_string(index=False))
 print('OUTPUT',OUT)
if __name__=='__main__':main()
