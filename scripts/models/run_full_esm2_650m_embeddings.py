#!/usr/bin/env python3
"""Resumable frozen ESM2-650M embedding extraction, one split per invocation."""
from __future__ import annotations
import argparse,csv,gzip,hashlib,json,os,sys,time,subprocess
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
import numpy as np,pandas as pd,torch,esm

ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
FREEZE=ROOT/'plan/performance_gate_v1'; PROTEINS=ROOT/'data/interim/full_scale/proteins.tsv.gz'
CKPT=OUT/'artifacts/hub/checkpoints/esm2_t33_650M_UR50D.pt'; EXPECTED=2604537549
CFG={'model':'esm2_t33_650M_UR50D','layer':33,'precision':'float32','window':1022,'stride':512,
     'pooling':'overlap-average residue representation then sequence mean','seed':1729,'microbatch_ladder':[8,4,2,1]}
GROUP_FILES={'train':'supervised_train_units.csv','validation':'supervised_validation_units.csv',
             'core':'core_sdua_test_units.csv','seen':'seen_reference_test_units.csv'}

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def win_starts(L):
 if L<=1022:return [0]
 return sorted(set(list(range(0,L-1022+1,512))+[L-1022]))
def atomic_json(path,obj):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(tmp,path)
def atomic_npz(path,**kw):
 tmp=path.with_suffix(path.suffix+'.tmp.npz');np.savez(tmp,**kw);os.replace(tmp,path)
def unit_path(split,acc):return OUT/'artifacts'/'embeddings_650m'/split/'units'/f'{acc}.npz'
def save_unit(split,acc,seqsha,vec,ckptsha):
 p=unit_path(split,acc);p.parent.mkdir(parents=True,exist_ok=True)
 atomic_npz(p,accession=np.asarray(acc),sequence_sha256=np.asarray(seqsha),checkpoint_sha256=np.asarray(ckptsha),
            config_sha256=np.asarray(hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest()),embedding=vec.astype(np.float32))
def load_unit(p,acc,seqsha,ckptsha):
 try:
  z=np.load(p,allow_pickle=False)
  ok=(str(z['accession'])==acc and str(z['sequence_sha256'])==seqsha and str(z['checkpoint_sha256'])==ckptsha and
      str(z['config_sha256'])==hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest() and
      z['embedding'].shape==(1280,) and np.isfinite(z['embedding']).all())
  return bool(ok)
 except Exception:return False

def load_sequences(wanted):
 seqs={}
 with gzip.open(PROTEINS,'rt',newline='') as f:
  rd=csv.DictReader(f,delimiter='\t')
  for row in rd:
   a=row.get('accession','')
   if a in wanted:
    if a in seqs:raise RuntimeError(f'DUPLICATE_SEQUENCE:{a}')
    seqs[a]=row.get('sequence','')
    if len(seqs)==len(wanted):break
 if set(seqs)!=wanted:raise RuntimeError(f'SOURCE_MISSING:{len(wanted-set(seqs))}')
 return seqs

def state_write(path,cursor,batch_now,active,pending,runid):
 payload={'cursor':np.asarray(cursor,dtype=np.int64),'batch_now':np.asarray(batch_now,dtype=np.int64),'runid':np.asarray(runid),
          'active_accessions':np.asarray(list(active),dtype='U32'),'pending_accessions':np.asarray(list(pending),dtype='U32')}
 for i,(acc,(arr,cnt,seqsha)) in enumerate(active.items()):
  payload[f'a{i}']=arr;payload[f'c{i}']=cnt;payload[f's{i}']=np.asarray(seqsha);payload[f'id{i}']=np.asarray(acc)
 if pending:
  payload['pending_matrix']=np.vstack(list(pending.values())).astype(np.float32)
 atomic_npz(path,**payload)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=GROUP_FILES,required=True);ap.add_argument('--allow-run',action='store_true');a=ap.parse_args()
 if not a.allow_run:raise SystemExit('Require --allow-run after the execution authorization record is written.')
 if not torch.cuda.is_available():raise RuntimeError('CUDA_UNAVAILABLE')
 if CKPT.stat().st_size!=EXPECTED:raise RuntimeError('CHECKPOINT_SIZE_MISMATCH')
 ckptsha=sha(CKPT);ci=json.loads((OUT/'checkpoint_integrity.json').read_text())
 if ckptsha!=ci['sha256']:raise RuntimeError('CHECKPOINT_HASH_MISMATCH')
 src=FREEZE/GROUP_FILES[a.stage];source_df=pd.read_csv(src,dtype={'accession':str,'sequence_sha256':str});df=source_df.copy()
 if df.accession.duplicated().any():raise RuntimeError('DUPLICATE_FROZEN_UNIT')
 manifestsha=sha(src);expected_n={'train':17839,'validation':3123,'core':406,'seen':466}[a.stage]
 if len(df)!=expected_n:raise RuntimeError(f'FROZEN_COUNT_MISMATCH:{a.stage}:{len(df)}')
 outdir=OUT/'artifacts'/'embeddings_650m'/a.stage;outdir.mkdir(parents=True,exist_ok=True)
 progress=outdir/'progress.npz';logp=outdir/'stage_log.jsonl';matrix=outdir/'features.npz'
 if matrix.exists():
  z=np.load(matrix,allow_pickle=False)
  if len(z['accessions'])==len(df) and np.array_equal(z['accessions'],df.accession.to_numpy()):
   print(json.dumps({'stage':a.stage,'status':'ALREADY_COMPLETE','features_sha256':sha(matrix)}));return
 if a.stage in ('core','seen'):
  lock=OUT/'test_stage_lock.json'
  if not lock.exists():raise RuntimeError('TEST_STAGE_LOCK_MISSING')
 # Check every already-completed unit output; a malformed file is a hard stop, not silently recomputed.
 complete=set()
 for r in source_df.itertuples(index=False):
  p=unit_path(a.stage,r.accession)
  if p.exists():
   if not load_unit(p,r.accession,r.sequence_sha256,ckptsha):raise RuntimeError(f'EXISTING_UNIT_FEATURE_HASH_OR_SHAPE_MISMATCH:{r.accession}')
   complete.add(r.accession)
 # Keep the window ordering deterministic and stable across restarts.
 df=df.sort_values(['length','accession']).reset_index(drop=True)
 # Load the exact split units only. Keeping the all-unit ordering stable is needed
 # to interpret the resumable window cursor after completed-unit checkpoints.
 seqs=load_sequences(set(df.accession))
 for r in source_df.itertuples(index=False):
  if r.accession in seqs:
   s=seqs[r.accession]
   if hashlib.sha256(s.encode('ascii')).hexdigest()!=r.sequence_sha256 or len(s)!=int(r.length):raise RuntimeError(f'SEQUENCE_HASH_OR_LENGTH_MISMATCH:{r.accession}')
 # Full-list windows make progress cursor stable; completed units are skipped only after resume consistency checks.
 windows=[];last={}
 for ri,r in enumerate(df.itertuples(index=False)):
  s=seqs[r.accession]
  for wi,st in enumerate(win_starts(len(s))):
   windows.append((r.accession,st,s[st:st+1022],len(s),wi,len(win_starts(len(s)))))
  last[r.accession]=len(win_starts(len(s)))-1
 # Existing progress resumes an interrupted stage. Stage lock pins the exact source and representation.
 scriptsha=sha(Path(__file__).resolve())
 active={};pending={};cursor=0;batch_now=8;runid=f'{a.stage}:{manifestsha}:{ckptsha}:{hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()).hexdigest()}:{scriptsha}'
 if progress.exists():
  z=np.load(progress,allow_pickle=False)
  if str(z['runid'])!=runid:raise RuntimeError('PROGRESS_STATE_PROVENANCE_MISMATCH')
  cursor=int(z['cursor']);batch_now=int(z['batch_now'])
  for i,acc in enumerate(z['active_accessions']):active[str(acc)]=(z[f'a{i}'].copy(),z[f'c{i}'].copy(),str(z[f's{i}']))
  for i,acc in enumerate(z['pending_accessions']):pending[str(acc)]=z['pending_matrix'][i].copy()
  # Commit pending vectors first; checkpoint cursor already advanced, so no inference is repeated.
  for acc,vec in pending.items():
   row=df.loc[df.accession.eq(acc)].iloc[0];save_unit(a.stage,acc,row.sequence_sha256,vec,ckptsha)
  pending={};state_write(progress,cursor,batch_now,active,pending,runid)
  for acc,(arr,cnt,_) in active.items():
   if acc not in seqs:seqs[acc]=load_sequences({acc})[acc]
 else:
  if any(unit_path(a.stage,r.accession).exists() for r in df.itertuples(index=False)):
   raise RuntimeError('UNIT_FILES_EXIST_WITHOUT_RESUMABLE_PROGRESS_STATE')
  state_write(progress,0,batch_now,active,pending,runid)
 # If state points past a completed unit but no committed file exists, provenance is incomplete.
 seen_finished=set()
 for acc in last:
  indices=[i for i,w in enumerate(windows) if w[0]==acc]
  if indices and max(indices)<cursor:
   if not unit_path(a.stage,acc).exists():raise RuntimeError(f'RESUME_OUTPUT_MISSING_BEFORE_CURSOR:{acc}')
   seen_finished.add(acc)
 torch.manual_seed(1729);torch.cuda.manual_seed_all(1729);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 model,alphabet=esm.pretrained.esm2_t33_650M_UR50D();model.eval().to('cuda');torch.cuda.synchronize();converter=alphabet.get_batch_converter()
 attemptlog=logp.open('a')
 def log(obj):attemptlog.write(json.dumps(obj,sort_keys=True)+'\n');attemptlog.flush()
 log({'event':'STAGE_START_OR_RESUME','time_utc':datetime.now(timezone.utc).isoformat(),'stage':a.stage,'cursor':cursor,
      'units':len(df),'windows_total':len(windows),'already_completed_units':len(complete),'resume_batch':batch_now,
      'checkpoint_sha256':ckptsha,'manifest_sha256':manifestsha,'cuda_device':torch.cuda.get_device_name(0)})
 tstage=time.perf_counter();ooms=[];attempts=0
 try:
  while cursor<len(windows):
   bs=min(batch_now,len(windows)-cursor);chunk=windows[cursor:cursor+bs]
   _,_,tokens=converter([(f'{w[0]}:{w[1]}',w[2]) for w in chunk])
   try:
    tokens=tokens.cuda();torch.cuda.reset_peak_memory_stats();t0=time.perf_counter()
    with torch.inference_mode():reps=model(tokens,repr_layers=[33],return_contacts=False)['representations'][33].float()
    torch.cuda.synchronize();elapsed=time.perf_counter()-t0
    if reps.shape!=(len(chunk),tokens.shape[1],1280):raise RuntimeError(f'EMBED_SHAPE:{tuple(reps.shape)}')
    if not torch.isfinite(reps).all():raise RuntimeError('NONFINITE_REPRESENTATION')
    repcpu=reps.cpu().numpy();new_pending={}
    for i,(acc,st,frag,L,wi,nw) in enumerate(chunk):
     if acc not in active:active[acc]=(np.zeros((L,1280),np.float32),np.zeros(L,np.uint8),str(df.loc[df.accession.eq(acc),'sequence_sha256'].iloc[0]))
     arr,cnt,seqsha=active[acc];n=len(frag);arr[st:st+n]+=repcpu[i,1:n+1];cnt[st:st+n]+=1
     if wi==nw-1:
      if np.any(cnt==0):raise RuntimeError(f'UNCOVERED_RESIDUE:{acc}')
      vec=(arr/cnt[:,None]).mean(axis=0)
      if vec.shape!=(1280,) or not np.isfinite(vec).all():raise RuntimeError(f'BAD_POOLED_EMBEDDING:{acc}')
      new_pending[acc]=vec.astype(np.float32);del active[acc]
    cursor+=len(chunk);attempts+=1
    state_write(progress,cursor,batch_now,active,new_pending,runid)
    for acc,vec in new_pending.items():
     seqsha=str(df.loc[df.accession.eq(acc),'sequence_sha256'].iloc[0]);save_unit(a.stage,acc,seqsha,vec,ckptsha)
    state_write(progress,cursor,batch_now,active,{},runid)
    log({'event':'BATCH_PASS','cursor_next':cursor,'batch_windows':len(chunk),'microbatch':bs,'seconds':elapsed,
      'windows_per_second':len(chunk)/elapsed,'tokens':int(tokens.numel()),'peak_allocated_bytes':int(torch.cuda.max_memory_allocated()),
      'peak_reserved_bytes':int(torch.cuda.max_memory_reserved()),'free_vram_bytes':int(torch.cuda.mem_get_info()[0]),
      'completed_units':len(new_pending),'oom_count':len(ooms)})
    del tokens,reps,repcpu
   except torch.cuda.OutOfMemoryError as e:
    free=int(torch.cuda.mem_get_info()[0]);pa=int(torch.cuda.max_memory_allocated());pr=int(torch.cuda.max_memory_reserved())
    ooms.append({'cursor':cursor,'microbatch':bs,'error':str(e),'free_vram_bytes':free,'peak_allocated_bytes':pa,'peak_reserved_bytes':pr})
    log({'event':'OOM_RETRY','cursor':cursor,'microbatch':bs,'error':str(e),'free_vram_bytes':free,'peak_allocated_bytes':pa,'peak_reserved_bytes':pr})
    del tokens
    if 'reps' in locals():del reps
    torch.cuda.empty_cache();torch.cuda.synchronize();lower=[x for x in [8,4,2,1] if x<bs]
    if not lower:raise RuntimeError(f'UNRESOLVED_OOM_AT_MICROBATCH_1:{ooms}')
    batch_now=max(lower);state_write(progress,cursor,batch_now,active,{},runid);continue
   except Exception as e:
    log({'event':'FATAL_ERROR','cursor':cursor,'type':type(e).__name__,'error':str(e)});raise
 finally:attemptlog.close()
 if active:raise RuntimeError('INCOMPLETE_ACTIVE_SEQUENCE_STATE_AT_STAGE_END')
 # Every frozen unit must now have exactly one verified, finite feature vector.
 ordered=[]
 for r in source_df.itertuples(index=False):
  p=unit_path(a.stage,r.accession)
  if not p.is_file() or not load_unit(p,r.accession,r.sequence_sha256,ckptsha):raise RuntimeError(f'FINAL_UNIT_FEATURE_MISSING_OR_INVALID:{r.accession}')
  z=np.load(p,allow_pickle=False);ordered.append(z['embedding'])
 mat=np.vstack(ordered).astype(np.float32)
 if mat.shape!=(len(source_df),1280) or not np.isfinite(mat).all():raise RuntimeError('FINAL_MATRIX_SHAPE_OR_FINITE_FAILURE')
 atomic_npz(matrix,accessions=source_df.accession.to_numpy(dtype=str),sequence_sha256=source_df.sequence_sha256.to_numpy(dtype=str),embedding=mat,
            checkpoint_sha256=np.asarray(ckptsha),source_manifest_sha256=np.asarray(manifestsha),config_json=np.asarray(json.dumps(CFG,sort_keys=True)))
 logp.parent.mkdir(parents=True,exist_ok=True)
 with logp.open('a') as lf:
  lf.write(json.dumps({'event':'STAGE_COMPLETE','time_utc':datetime.now(timezone.utc).isoformat(),'stage':a.stage,'units':len(source_df),'windows':len(windows),
      'inference_loop_seconds':time.perf_counter()-tstage,'matrix_sha256':sha(matrix),'oom_events':ooms,'microbatch_final':batch_now},sort_keys=True)+'\n')
 print(json.dumps({'stage':a.stage,'status':'COMPLETE','units':len(df),'windows':len(windows),'matrix':str(matrix),
                   'matrix_sha256':sha(matrix),'oom_events':ooms,'microbatch_final':batch_now},indent=2))

if __name__=='__main__':main()
