"""Execute only the locked original-cohort extension. Artifacts stay under OUT."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from runtime_common import OUT, ROOT, FROZEN, DIAMOND, GROUP, rows, sha, stamp, check_protocol, atomic_json, log, group_path

sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'reports/final_minor_verification/corrected_results'))
from run_performance_gate import cgm, prior_scores
from aligned_cgm import checked_cohort, keyed_reorder

K = (FROZEN/'GO_vocabulary_K.txt').read_text().splitlines()
K_INDEX = {x:i for i,x in enumerate(K)}
COMPARISONS = [('DIAMOND','ESM2-8M'),('ESM2-150M','ESM2-8M'),('ESM2-150M','ESM2-650M')]
CONFIG = dict(C=1., penalty='l2', solver='liblinear', class_weight=None, fit_intercept=True,
              intercept_scaling=1., max_iter=1000, tol=1e-4, random_state=1729)

def atomic_npz(path, **content):
    tmp = path.with_suffix('.npz.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**content)
    tmp.replace(path)

def dump(obj,path):
    tmp=path.with_suffix('.joblib.part')
    joblib.dump(obj,tmp,compress=0)
    tmp.replace(path)

def targets(members):
    y = np.zeros((len(members),len(K)),dtype=np.uint8)
    for i,row in enumerate(members):
        y[i,[K_INDEX[x] for x in row['K_labels'].split('|')]]=1
    return y

def per_ap(y,p):
    assert y.shape==p.shape and np.isfinite(p).all() and all(y.sum(axis=1)>0)
    return np.asarray([average_precision_score(yy,pp) for yy,pp in zip(y,p)])

def save_scores(path, members, p, protocol):
    p=np.asarray(p,np.float32)
    y=targets(members)
    ap=per_ap(y,p)
    atomic_npz(path,accessions=[r['accession'] for r in members],sequence_sha256=[r['sequence_sha256'] for r in members],
               K=K,y=y,pred=p,per_protein_ap=ap,lock=protocol)
    return ap

def freeze_checks():
    assert len(K)==371 and len(K_INDEX)==371
    lock=check_protocol()
    expected=json.loads((OUT/'implementation_lock_v1.json').read_text())
    assert expected['protocol_lock_sha256']==lock
    assert expected['evaluator_sha256']==sha(Path(__file__))
    return lock

def load_features(stage,members,protocol):
    path=OUT/'150m'/stage/'features.npz'
    with np.load(path,allow_pickle=False) as features:
        assert features['lock'].item()==protocol and features['manifest_sha256'].item()==sha(group_path(stage))
        assert features['accessions'].tolist()==[r['accession'] for r in members]
        assert features['sequence_sha256'].tolist()==[r['sequence_sha256'] for r in members]
        arr=features['embedding']
        assert arr.shape==(len(members),640) and arr.dtype==np.float32 and np.isfinite(arr).all()
    return arr,sha(path)

def fit_binary(i, matrix, target, dest, provenance):
    path=dest/f'head_{i:03d}.joblib'
    if path.exists():
        item=joblib.load(path)
        assert item['provenance']==provenance and item['label']==K[i]
        assert item['head'].get_params()==LogisticRegression(**CONFIG).get_params()
        return i,int(item['head'].n_iter_.max()),'cached'
    before=time.perf_counter()
    y=target[:,i]
    assert set(np.unique(y))=={0,1}
    head=LogisticRegression(**CONFIG).fit(matrix,y)
    count=int(head.n_iter_.max())
    if count>=CONFIG['max_iter']:
        raise RuntimeError('Nonconverged head: '+K[i])
    dump(dict(label=K[i],head=head,provenance=provenance,seconds=time.perf_counter()-before),path)
    return i,count,'new'

def predict(model,mat):
    transformed=model['scaler'].transform(mat)
    return np.column_stack([est.predict_proba(transformed)[:,1] for est in model['heads']]).astype(np.float32)

def fit(protocol):
    started=time.perf_counter()
    dest=OUT/'150m'
    comp=dest/'heads'
    comp.mkdir(exist_ok=True)
    tr=rows('train')
    va=rows('validation')
    matrix,trsha=load_features('train',tr,protocol)
    xval,vasha=load_features('validation',va,protocol)
    yt=targets(tr)
    scaler=StandardScaler().fit(matrix)
    state=hashlib.sha256()
    for a in (scaler.mean_,scaler.var_,scaler.scale_,yt):
        state.update(a.tobytes())
    provenance=dict(train_sha256=trsha,K_sha256=sha(FROZEN/'GO_vocabulary_K.txt'),
                    config=CONFIG,scaler_targets_sha256=state.hexdigest(),protocol_sha256=protocol,
                    evaluator_sha256=sha(Path(__file__)),sklearn=sklearn.__version__,numpy=np.__version__)
    before_fit=time.perf_counter()
    transformed=scaler.transform(matrix)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        stream=Parallel(n_jobs=4,return_as='generator_unordered',batch_size=1)(
            delayed(fit_binary)(i,transformed,yt,comp,provenance) for i in range(len(K)))
        details=[]
        for item in stream:
            details.append(item)
            if len(details)%25==0 or len(details)==len(K):
                log(OUT/'logs/150m_fit_progress.jsonl',dict(done=len(details),seconds=time.perf_counter()-before_fit))
    fit_seconds=time.perf_counter()-before_fit
    assert len(details)==371
    heads=[joblib.load(comp/f'head_{i:03d}.joblib')['head'] for i in range(len(K))]
    assert all(h.n_iter_.max()<1000 for h in heads)
    model=dict(scaler=scaler,heads=heads,provenance=provenance,K=K)
    dump(model,dest/'head.joblib')
    pred=predict(model,xval)
    ap=save_scores(dest/'validation.npz',va,pred,protocol)
    p0=per_ap(targets(va),prior_scores(yt,len(va)))
    status=dict(status='VALIDATED_FIXED_HEAD',fit_seconds=fit_seconds,stage_seconds=time.perf_counter()-started,
                fit_jobs=4,head_count=len(heads),nonconverged=0,max_iter=max(v for _,v,_ in details),
                iterations_by_label={K[i]:v for i,v,_ in sorted(details)},cached_heads=sum(s=='cached' for _,_,s in details),
                validation_protein_AP=float(ap.mean()),validation_P0_AP=float(p0.mean()),
                validation_features_sha256=vasha,train_features_sha256=trsha,sklearn=sklearn.__version__)
    atomic_json(dest/'validation_report.json',status)
    atomic_json(OUT/'150m_test_lock.json',
                dict(locked_at_utc=stamp(),protocol_lock_sha256=protocol,head_sha256=sha(dest/'head.joblib'),
                     validation_score_sha256=sha(dest/'validation.npz'),
                     validation_report_sha256=sha(dest/'validation_report.json'),test_outcomes_read=False))
    print(json.dumps({k:v for k,v in status.items() if k!='iterations_by_label'}),flush=True)

def compare_archive(path,members,known_sha=None):
    if known_sha and sha(path)!=known_sha:
        raise RuntimeError('Frozen comparator checksum mismatch: '+str(path))
    ids=[r['accession'] for r in members]
    with np.load(path,allow_pickle=False) as f:
        assert f['K'].tolist()==K
        ap_pred=keyed_reorder(f['accessions'],f['pred'],ids,str(path))
        truth=keyed_reorder(f['accessions'],f['y'],ids,str(path))
        assert np.array_equal(truth,targets(members))
        if 'sequence_sha256' in f:
            assert keyed_reorder(f['accessions'],f['sequence_sha256'],ids,str(path)).tolist()==[r['sequence_sha256'] for r in members]
    return per_ap(truth,ap_pred), ap_pred

def diamond(protocol):
    dest=OUT/'diamond'
    dest.mkdir(exist_ok=True)
    started=time.perf_counter()
    groups={s:rows(s) for s in GROUP}
    allrows={r['accession']:r for group in groups.values() for r in group}
    assert len(allrows)==sum(len(g) for g in groups.values())
    seqs={}
    with gzip.open(ROOT/'data/interim/full_scale/proteins.tsv.gz','rt') as f:
        for raw in csv.DictReader(f,delimiter='\t'):
            a=raw['accession']
            if a in allrows:
                seq=raw['sequence']
                assert a not in seqs and len(seq)==int(allrows[a]['length'])
                assert hashlib.sha256(seq.encode('ascii')).hexdigest()==allrows[a]['sequence_sha256']
                seqs[a]=seq
                if len(seqs)==len(allrows):
                    break
    assert len(seqs)==len(allrows)
    for split,group in groups.items():
        with (dest/(split+'.fasta')).open('w') as f:
            for r in group:
                a=r['accession']
                f.write(f'>{a}\n{seqs[a]}\n')
    train=groups['train']
    train_index={r['accession']:i for i,r in enumerate(train)}
    y=targets(train)
    prior=prior_scores(y,1)[0]
    nohit={}
    for stage,grp in [('core','core_sdua'),('seen','seen_reference')]:
        _,saved=compare_archive(ROOT/f'results/performance_gate_v1/scores/P0_label_prior/{grp}.npz',groups[stage])
        assert np.array_equal(saved,np.broadcast_to(prior,saved.shape))
    assert subprocess.check_output([DIAMOND,'version'],text=True).strip()=='diamond version 2.0.14'
    command=['--sensitive','--evalue','1e-3','--max-target-seqs','25','--threads','4']
    fields=['qseqid','sseqid','pident','length','qlen','slen','evalue','bitscore','qcovhsp','scovhsp']
    def execute(args):
        mark=time.perf_counter()
        with (dest/'search.log').open('a') as f:
            subprocess.run(['/usr/bin/time','-v',str(DIAMOND),*args],cwd=dest,check=True,stdout=f,stderr=f)
        return time.perf_counter()-mark
    timings={'makedb':execute(['makedb','--in','train.fasta','--db','train','--threads','4'])}
    for stage in ('validation','core','seen'):
        if stage=='core':
            atomic_json(dest/'test_lock.json',dict(protocol_lock_sha256=protocol,locked_at_utc=stamp(),
                train_fasta_sha256=sha(dest/'train.fasta'),train_database_sha256=sha(dest/'train.dmnd'),
                validation_scores_sha256=sha(dest/'validation.npz'),parameters=command,fields=fields))
        name=stage+'.hits.tsv'
        members=groups[stage]
        hit={r['accession']:{} for r in members}
        timings[stage]=execute(['blastp','--db','train','--query',stage+'.fasta','--out',name,'--outfmt','6',*fields,*command])
        with (dest/name).open() as f:
            for raw in csv.reader(f,delimiter='\t'):
                q,a=raw[:2]
                assert q in hit and a in train_index and len(raw)==10
                e,b=float(raw[6]),float(raw[7])
                assert int(raw[4])==int(allrows[q]['length']) and int(raw[5])==int(allrows[a]['length'])
                if q==a or allrows[q]['sequence_sha256']==allrows[a]['sequence_sha256']:
                    continue
                if math.isfinite(e) and 0<=e<=1e-3 and math.isfinite(b) and b>0:
                    hit[q][a]=max(hit[q].get(a,0),b)
        scores=[]
        with (dest/(stage+'.neighbors.csv')).open('w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(['accession','eligible_unique_hits','used_hits','bitscore_denominator','top_hits'])
            for query in members:
                q=query['accession']
                top=sorted(hit[q].items(),key=lambda kv:(-kv[1],kv[0]))[:5]
                denominator=sum(b for _,b in top)
                if top:
                    numer=sum(b*y[train_index[a]].astype(float) for a,b in top)
                    scores.append(numer/denominator)
                else:
                    scores.append(prior)
                wr.writerow([q,len(hit[q]),len(top),denominator,json.dumps(top)])
        ap=save_scores(dest/(stage+'.npz'),members,np.asarray(scores),protocol)
        nohit[stage]=dict(n=len(members),no_hit=sum(not h for h in hit.values()),
                          hit_counts=dict(Counter(len(h) for h in hit.values())),mean_AP=float(ap.mean()))
    atomic_json(dest/'execution.json',dict(protocol_lock_sha256=protocol,timing_seconds=timings,
                  stage_seconds=time.perf_counter()-started,counts=nohit,train=len(train),
                  prior_exactly_matches_saved=True))

def predict_test(protocol):
    dest=OUT/'150m'
    lock=json.loads((OUT/'150m_test_lock.json').read_text())
    assert lock['protocol_lock_sha256']==protocol and lock['head_sha256']==sha(dest/'head.joblib')
    assert lock['validation_score_sha256']==sha(dest/'validation.npz')
    model=joblib.load(dest/'head.joblib')
    assert model['provenance']['evaluator_sha256']==sha(Path(__file__)) and model['K']==K
    begin=time.perf_counter()
    for stage in ('core','seen'):
        members=rows(stage)
        features,_=load_features(stage,members,protocol)
        save_scores(dest/(stage+'.npz'),members,predict(model,features),protocol)
    atomic_json(dest/'prediction_timing.json',dict(seconds=time.perf_counter()-begin))

def inference(v, weights, meta, signs):
    center=[float(np.average(x,weights=w)) for x,w in zip(v,weights)]
    point=sum(m*s for m,s in zip(center,signs))
    values=np.concatenate([(x-m)*s for x,m,s in zip(v,center,signs)])
    w=np.concatenate([a/a.sum() for a in weights])
    g=np.concatenate([np.full(len(x),i) for i,x in enumerate(v)])
    arch=np.concatenate([m.architecture.to_numpy() for m in meta])
    comp=np.concatenate([m.low_identity_component.to_numpy() for m in meta])
    assert all(len(x)==len(values) for x in (w,g,arch,comp))
    info=cgm(values,g,arch,comp,w,alpha=.05)
    p=None
    if info['status']=='OK':
        crit=info['critical_value']
        se=info['se']
        info.update(estimate=point,ci_lower=point-crit*se,ci_upper=point+crit*se,degenerate_variance=se==0)
        if se>0:
            p=float(2*student_t.sf(abs(point/se),info['df']))
    else:
        info.update(estimate=point,ci_lower=None,ci_upper=None)
    info['p_nominal']=p
    return {k:(None if isinstance(x,float) and not math.isfinite(x) else x) for k,x in info.items()}

def holm(values):
    vals=[1 if p is None else p for p in values]
    ranked=sorted(range(len(vals)),key=vals.__getitem__)
    result=[None]*len(vals)
    last=0
    for i,j in enumerate(ranked):
        last=min(1,max(last,(len(vals)-i)*vals[j]))
        if values[j] is not None:
            result[j]=last
    return result

def stats(protocol):
    began=time.perf_counter()
    old8=json.loads((ROOT/'reports/performance_gate/run_manifest.json').read_text())
    old650=json.loads((ROOT/'results/esm2_650m_supplementary/test_evaluation.json').read_text())
    weights=pd.read_csv(FROZEN/'fixed_overlap_weights.csv',dtype={'accession':str})
    ap={m:[] for m in ('DIAMOND','ESM2-150M','ESM2-8M','ESM2-650M')}
    meta=[]
    w=[]
    hashes={}
    proteins=[]
    for stage,group in [('core','core_sdua'),('seen','seen_reference')]:
        members=rows(stage)
        cohort=checked_cohort(pd.DataFrame(members),weights,group)
        assert cohort.accession.tolist()==[r['accession'] for r in members]
        wt=cohort.overlap_weight.to_numpy(float)
        assert np.isfinite(wt).all() and (wt>=0).all() and int((wt>0).sum())==(404 if stage=='core' else 466)
        assert (cohort.architecture!='').all() and (cohort.low_identity_component!='').all()
        w.append(wt)
        meta.append(cohort)
        check_8=old8['test_score_sha256'][f'M3_ESM2_8M/{group}']
        check_650=next(x['score_file_sha256'] for x in old650['primary_absolute_AP'] if x['group']==stage)
        for m,p,h in [('DIAMOND',OUT/f'diamond/{stage}.npz',None),('ESM2-150M',OUT/f'150m/{stage}.npz',None),
                      ('ESM2-8M',ROOT/f'results/performance_gate_v1/scores/M3_ESM2_8M/{group}.npz',check_8),
                      ('ESM2-650M',ROOT/f'results/esm2_650m_supplementary/{stage}_scores.npz',check_650)]:
            vals,_=compare_archive(p,members,h)
            hashes[str(p.relative_to(ROOT))]=sha(p)
            ap[m].append(vals)
            for a,v,weight in zip(cohort.accession,vals,wt):
                proteins.append(dict(model=m,group=group,accession=a,overlap_weight=weight,AP=v))
    raw=[np.ones(len(a)) for a in w]
    absolute=[]
    contrasts=[]
    for model in ('DIAMOND','ESM2-150M'):
        v=ap[model]
        for i,g in enumerate(('core','seen')):
            absolute.append(dict(model=model,group=g,n=len(v[i]),positive_weight_n=int((w[i]>0).sum()),
                 raw_AP=float(v[i].mean()),weighted_AP=float(np.average(v[i],weights=w[i])),
                 ESS=float(w[i].sum()**2/(w[i]@w[i]))))
        contrasts.append(dict(contrast=model,scope='seen_minus_core',raw_estimate=float(v[1].mean()-v[0].mean()),
                              **inference(v,w,meta,[-1,1])))
    paired=[]
    for first,second in COMPARISONS:
        v=[a-b for a,b in zip(ap[first],ap[second])]
        name=f'{first} minus {second}'
        for i,g in enumerate(('core','seen')):
            for metric,cw in [('raw',raw),('weighted',w)]:
                paired.append(dict(contrast=name,group=g,metric=metric,**inference([v[i]],[cw[i]],[meta[i]],[1])))
        contrasts.append(dict(contrast=name,scope='paired_seen_minus_core',raw_estimate=float(v[1].mean()-v[0].mean()),
                              **inference(v,w,meta,[-1,1])))
    for r,p in zip(contrasts,holm([r['p_nominal'] for r in contrasts])):
        r['p_holm_family_5']=p
    for k,v in [('model_absolute',absolute),('contrasts',contrasts),('paired_group_gains',paired),('per_protein_AP',proteins)]:
        pd.DataFrame(v).to_csv(OUT/(k+'.csv'),index=False)
    atomic_json(OUT/'extension_results.json',dict(status='POST_OUTCOME_EXTENSION_COMPLETE',protocol_lock_sha256=protocol,
                absolute=absolute,contrasts=contrasts,paired_group_gains=paired,prediction_hashes=hashes,
                statistics_seconds=time.perf_counter()-began))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('step',choices=['diamond','fit','predict','stats'])
    args=parser.parse_args()
    protocol=freeze_checks()
    {'diamond':diamond,'fit':fit,'predict':predict_test,'stats':stats}[args.step](protocol)
