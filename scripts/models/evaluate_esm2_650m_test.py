#!/usr/bin/env python3
"""One locked test evaluation and frozen paired contrasts for ESM2-650M."""
from __future__ import annotations
import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;FREEZE=ROOT/'plan/performance_gate_v1'
sys.path.insert(0,str(ROOT/'scripts'));from run_performance_gate import y_matrix,cgm
RESULT=ROOT/'results/esm2_650m_supplementary'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def norm(w):return np.asarray(w,float)/np.sum(w)
def interval(v,df,w,sign=1.):
 mean=float(np.average(v,weights=w));centered=(v-mean)*sign
 ci=cgm(centered,np.zeros(len(df)),df.architecture,df.low_identity_component,norm(w),alpha=.05)
 if ci['status']=='OK':ci.update({'estimate':mean*sign,'ci_lower':mean*sign-ci['critical_value']*ci['se'],'ci_upper':mean*sign+ci['critical_value']*ci['se']})
 return ci
def main():
 lockp=OUT/'test_stage_lock.json'
 if not lockp.exists():raise RuntimeError('TEST_STAGE_LOCK_MISSING')
 lock=json.loads(lockp.read_text())
 if lock.get('status')!='TEST_STAGE_LOCKED' or lock.get('test_results_seen'):raise RuntimeError('TEST_LOCK_INVALID_OR_ALREADY_EVALUATED')
 if not (OUT/'artifacts/embeddings_650m/core/features.npz').is_file() or not (OUT/'artifacts/embeddings_650m/seen/features.npz').is_file():raise RuntimeError('TEST_EMBEDDING_STAGES_INCOMPLETE')
 k=(FREEZE/'GO_vocabulary_K.txt').read_text().splitlines();head=joblib.load(RESULT/'head_esm2_650m.joblib')
 if head['K']!=k:raise RuntimeError('HEAD_K_MISMATCH')
 groups={};scores={};rows=[]
 for g in ['core','seen']:
  fn='core_sdua_test_units.csv' if g=='core' else 'seen_reference_test_units.csv'
  df=pd.read_csv(FREEZE/fn,dtype={'accession':str,'sequence_sha256':str})
  if sha(FREEZE/fn)!=lock['frozen_test_manifests'][g]:raise RuntimeError(f'TEST_MANIFEST_HASH_CHANGED:{g}')
  z=np.load(OUT/f'artifacts/embeddings_650m/{g}/features.npz',allow_pickle=False)
  if not np.array_equal(z['accessions'],df.accession.to_numpy()) or not np.array_equal(z['sequence_sha256'],df.sequence_sha256.to_numpy()):raise RuntimeError(f'TEST_FEATURE_ORDER_OR_HASH_MISMATCH:{g}')
  x=head['scaler'].transform(z['embedding']);pred=head['model'].predict_proba(x).astype(np.float32)
  y=y_matrix(df,k)
  if pred.shape!=y.shape or not np.isfinite(pred).all():raise RuntimeError(f'TEST_SCORE_SHAPE_OR_FINITE:{g}')
  ap=np.asarray([average_precision_score(y[i],pred[i]) for i in range(len(df))])
  np.savez_compressed(RESULT/f'{g}_scores.npz',accessions=df.accession.to_numpy(dtype=str),K=np.asarray(k),y=y,pred=pred,per_protein_ap=ap)
  groups[g]=(df,y,ap);scores[g]=(pred,y);rows.append({'model':'ESM2-650M','group':g,'n_units':len(df),'labels':len(k),
    'protein_mean_AP':float(ap.mean()),'protein_weighted_AP':None,'score_file_sha256':sha(RESULT/f'{g}_scores.npz')})
 # Frozen overlap weights, aligned by accession and untouched.
 wt=pd.read_csv(FREEZE/'fixed_overlap_weights.csv',dtype={'accession':str});ww={}
 for g in ['core','seen']:
  name='core_sdua' if g=='core' else 'seen_reference';sub=wt[wt.group.eq(name)].set_index('accession')
  df=groups[g][0];ww[g]=sub.loc[df.accession,'overlap_weight'].to_numpy(float)
  if not np.isfinite(ww[g]).all() or (ww[g]<0).any():raise RuntimeError(f'INVALID_FROZEN_WEIGHTS:{g}')
  rows[0 if g=='core' else 1]['protein_weighted_AP']=float(np.average(groups[g][2],weights=ww[g]))
 # Absolute ESM2-650M weighted seen-minus-core gap and its frozen 95% two-way CI.
 dc,yc,ac=groups['core'];ds,ys,ass=groups['seen'];mc=float(np.average(ac,weights=ww['core']));ms=float(np.average(ass,weights=ww['seen']));gap=ms-mc
 vals=np.r_[ac-mc,-(ass-ms)];groupsig=np.r_[np.zeros(len(dc),int),np.ones(len(ds),int)]
 arch=np.r_[dc.architecture.to_numpy(),ds.architecture.to_numpy()];comp=np.r_[dc.low_identity_component.to_numpy(),ds.low_identity_component.to_numpy()]
 weights=np.r_[norm(ww['core']),norm(ww['seen'])]
 gapci=cgm(vals,groupsig,arch,comp,weights,alpha=.05)
 if gapci['status']=='OK':gapci.update({'estimate':gap,'ci_lower':gap-gapci['critical_value']*gapci['se'],'ci_upper':gap+gapci['critical_value']*gapci['se']})
 # Reuse saved M3 predictions and verify exact test alignment/labels.
 old={}
 for g in ['core','seen']:
  name='core_sdua' if g=='core' else 'seen_reference';p=np.load(ROOT/f'results/performance_gate_v1/scores/M3_ESM2_8M/{name}.npz',allow_pickle=False)
  df,y,ap=groups[g]
  if not np.array_equal(p['accessions'],df.accession.to_numpy()) or not np.array_equal(p['K'],np.asarray(k)) or not np.array_equal(p['y'],y):raise RuntimeError(f'ESM8M_PAIRED_ALIGNMENT_MISMATCH:{g}')
  old[g]=np.asarray([average_precision_score(y[i],p['pred'][i]) for i in range(len(df))])
 paired={}
 for g,df,y,ap in [('core',dc,yc,ac),('seen',ds,ys,ass)]:
  d=ap-old[g];w=ww[g];unwci=interval(d,df,np.ones(len(df)))
  wci=interval(d,df,w)
  paired[g]={'n':len(df),'ESM650_minus_ESM8M_raw_mean_AP':float(d.mean()),'raw_CI95':unwci,
             'ESM650_minus_ESM8M_weighted_mean_AP':float(np.average(d,weights=w)),'weighted_CI95':wci,
             'ess':float(w.sum()**2/(w@w))}
 delta_gap=(ms-mc)-(float(np.average(old['seen'],weights=ww['seen']))-float(np.average(old['core'],weights=ww['core'])))
 paired_gap=np.r_[ (ass-old['seen'])-np.average(ass-old['seen'],weights=ww['seen']),
                  -((ac-old['core'])-np.average(ac-old['core'],weights=ww['core']))]
 pairci=cgm(paired_gap,groupsig,arch,comp,weights,alpha=.05)
 if pairci['status']=='OK':pairci.update({'estimate':delta_gap,'ci_lower':delta_gap-pairci['critical_value']*pairci['se'],'ci_upper':delta_gap+pairci['critical_value']*pairci['se']})
 # Preserve exact test prediction arrays and primary estimates in a supplementary-only namespace.
 result={'status':'POST_GATE_SUPPLEMENTARY_MODEL_EVALUATION_COMPLETE','created_utc':datetime.now(timezone.utc).isoformat(),
   'historical_performance_gate':'PERFORMANCE_YELLOW_UNCHANGED','model':'ESM2-650M frozen supplementary probe',
   'primary_absolute_AP':rows,'weighted_seen_minus_core_gap':gap,'weighted_gap_CI95_two_way_architecture_x_sequence_component':gapci,
   'paired_ESM650_minus_ESM8M':paired,'paired_difference_of_weighted_gaps_ESM650_minus_ESM8M':delta_gap,
   'paired_difference_of_gaps_CI95_two_way_architecture_x_sequence_component':pairci,
   'frozen_weights_sha256':sha(FREEZE/'fixed_overlap_weights.csv'),'test_lock_sha256':sha(lockp),
   'head_sha256':sha(RESULT/'head_esm2_650m.joblib'),'test_feature_sha256':{g:sha(OUT/f'artifacts/embeddings_650m/{g}/features.npz') for g in ['core','seen']},
   'test_results_opened_once':True,'new_model_or_embedding_variants':False}
 (RESULT/'test_evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
 pd.DataFrame(rows).to_csv(RESULT/'absolute_ap.csv',index=False)
 pd.DataFrame([{'comparison':k,'estimate':v.get('estimate'),'ci_lower':v.get('ci_lower'),'ci_upper':v.get('ci_upper'),'status':v.get('status')} for k,v in [('ESM650_gap',gapci),('ESM650_minus_ESM8M_gap',pairci)]]+
   [{'comparison':f'ESM650_minus_ESM8M_{g}_{kind}','estimate':d[f'ESM650_minus_ESM8M_{kind}_mean_AP'],'ci_lower':d[f'{kind}_CI95'].get('ci_lower'),'ci_upper':d[f'{kind}_CI95'].get('ci_upper'),'status':d[f'{kind}_CI95'].get('status')} for g,d in paired.items() for kind in ['raw','weighted']],
   ).to_csv(RESULT/'contrasts.csv',index=False)
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
