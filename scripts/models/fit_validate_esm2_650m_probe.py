#!/usr/bin/env python3
"""Fit the already-frozen CPU linear probe and run its validation diagnostic."""
from __future__ import annotations
import hashlib,json,os,sys,time
from datetime import datetime,timezone
from pathlib import Path
import joblib,numpy as np,pandas as pd,sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent;FREEZE=ROOT/'plan/performance_gate_v1'
sys.path.insert(0,str(ROOT/'scripts'))
from run_performance_gate import y_matrix,fit_head,cgm,sha as sha_file
RESULT=ROOT/'results/esm2_650m_supplementary'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 if not (OUT/'execution_authorization_record.json').exists():raise RuntimeError('EXECUTION_AUTHORIZATION_RECORD_MISSING')
 tr=pd.read_csv(FREEZE/'supervised_train_units.csv',dtype={'accession':str,'sequence_sha256':str})
 va=pd.read_csv(FREEZE/'supervised_validation_units.csv',dtype={'accession':str,'sequence_sha256':str})
 k=(FREEZE/'GO_vocabulary_K.txt').read_text().splitlines()
 edir=ROOT/'reports/esm2_650m_gpu_preflight/artifacts/embeddings_650m'
 tz=np.load(edir/'train/features.npz',allow_pickle=False);vz=np.load(edir/'validation/features.npz',allow_pickle=False)
 for name,z,df in [('train',tz,tr),('validation',vz,va)]:
  if not np.array_equal(z['accessions'],df.accession.to_numpy()) or not np.array_equal(z['sequence_sha256'],df.sequence_sha256.to_numpy()):raise RuntimeError(f'{name.upper()}_FEATURE_ORDER_OR_SEQUENCE_HASH_MISMATCH')
  if z['embedding'].shape!=(len(df),1280) or not np.isfinite(z['embedding']).all():raise RuntimeError(f'{name.upper()}_FEATURE_SHAPE_OR_FINITE_ERROR')
 if len(k)!=371:raise RuntimeError('FROZEN_K_MISMATCH')
 yt,yv=y_matrix(tr,k),y_matrix(va,k)
 if yt.shape!=(17839,371) or yv.shape!=(3123,371):raise RuntimeError('FROZEN_LABEL_SHAPE_MISMATCH')
 cfg={'C':1.0,'penalty':'l2','solver':'liblinear','class_weight':None,'fit_intercept':True,'intercept_scaling':1.0,
      'max_iter':1000,'tol':1e-4,'random_state':1729,'n_jobs':1,'threshold':0.5,'threshold_status':'fixed_by_protocol'}
 t0=time.perf_counter();scaler=StandardScaler(copy=True);xtr=scaler.fit_transform(tz['embedding']);xv=scaler.transform(vz['embedding'])
 model,fitinfo=fit_head(xtr,yt)
 if fitinfo['nonconverged_label_count']:raise RuntimeError(f"HEAD_NONCONVERGENCE:{fitinfo['nonconverged_label_count']}")
 pred=model.predict_proba(xv).astype(np.float32)
 if pred.shape!=(3123,371) or not np.isfinite(pred).all():raise RuntimeError('VALIDATION_SCORE_SHAPE_OR_FINITE_ERROR')
 ap=np.asarray([average_precision_score(yv[i],pred[i]) for i in range(len(yv))])
 # The frozen P0 archive stores accession strings as an object array. A separate
 # validated, non-pickle copy is made before fitting so this stage can keep
 # allow_pickle=False for every input it reads.
 p0=np.load(OUT/'artifacts/p0_validation_alignment_safe.npz',allow_pickle=False)
 if not np.array_equal(p0['accessions'],va.accession.to_numpy()) or not np.array_equal(p0['K'],np.asarray(k)):raise RuntimeError('P0_VALIDATION_ALIGNMENT_MISMATCH')
 ap0=np.asarray([average_precision_score(yv[i],p0['pred'][i]) for i in range(len(va))]);delta=ap-ap0
 ci=cgm(delta-delta.mean(),np.zeros(len(va)),va.architecture,va.low_identity_component,np.full(len(va),1/len(va)),alpha=.05)
 if ci['status']=='OK':ci.update({'estimate':float(delta.mean()),'ci_lower':float(delta.mean()-ci['critical_value']*ci['se']),'ci_upper':float(delta.mean()+ci['critical_value']*ci['se'])})
 RESULT.mkdir(parents=True,exist_ok=True);headpath=RESULT/'head_esm2_650m.joblib'
 joblib.dump({'scaler':scaler,'model':model,'K':k,'config':cfg},headpath,compress=3)
 np.savez_compressed(RESULT/'validation_scores.npz',accessions=va.accession.to_numpy(dtype=str),K=np.asarray(k),y=yv,pred=pred,per_protein_ap=ap)
 report={'status':'VALIDATED_FIXED_PROBE','created_utc':datetime.now(timezone.utc).isoformat(),'model':'ESM2-650M supplementary frozen probe',
   'train_units':len(tr),'validation_units':len(va),'labels':len(k),'feature_dim':1280,'head_config':cfg,'sklearn':sklearn.__version__,
   'fit_seconds':fitinfo['fit_wall_seconds'],'total_scaler_fit_head_validation_seconds':time.perf_counter()-t0,
   'nonconverged_label_count':fitinfo['nonconverged_label_count'],'validation_protein_mean_AP':float(ap.mean()),
   'P0_validation_protein_mean_AP':float(ap0.mean()),'validation_AP_delta':float(delta.mean()),'validation_two_way_CI':ci,
   'head_sha256':sha(headpath),'validation_scores_sha256':sha(RESULT/'validation_scores.npz'),
   'train_features_sha256':sha(edir/'train/features.npz'),'validation_features_sha256':sha(edir/'validation/features.npz'),
   'K_sha256':sha(FREEZE/'GO_vocabulary_K.txt'),'threshold':0.5,'no_hyperparameter_search':True}
 (OUT/'validation_probe_report.json').write_text(json.dumps(report,indent=2)+'\n')
 # The model and all training/validation decisions are now locked before test extraction.
 lock={'status':'TEST_STAGE_LOCKED','locked_utc':datetime.now(timezone.utc).isoformat(),'historical_gate':'PERFORMANCE_YELLOW_UNCHANGED',
   'protocol_sha256':sha(OUT/'esm2_650m_supplementary_protocol_amendment.md'),
   'embedding_script_sha256':sha(OUT/'run_full_esm2_650m_embeddings.py'),'probe_script_sha256':sha(Path(__file__).resolve()),
   'frozen_test_manifests':{s:sha(FREEZE/f) for s,f in [('core','core_sdua_test_units.csv'),('seen','seen_reference_test_units.csv')]},
   'head_sha256':sha(headpath),'validation_report_sha256':sha(OUT/'validation_probe_report.json'),
   'train_matrix_sha256':sha(edir/'train/features.npz'),'validation_matrix_sha256':sha(edir/'validation/features.npz'),
   'model_config':cfg,'K_sha256':sha(FREEZE/'GO_vocabulary_K.txt'),'test_results_seen':False}
 (OUT/'test_stage_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':main()
