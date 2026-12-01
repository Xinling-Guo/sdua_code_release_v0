"""ProtT5 v2 heads and the two locked comparisons."""
import argparse
import hashlib
import json
import sys
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed, parallel_config
from sklearn.preprocessing import StandardScaler
from common import OUT, ROOT, V1, FROZEN, TEST_LOCK, lock, log, sha, stamp, rows, group_path, atomic_json

from evaluate_extension import (K, CONFIG, targets, per_ap, fit_binary, dump, predict, save_scores,
                                compare_archive, inference, holm, checked_cohort, prior_scores)

sys.path.insert(0,str(ROOT/'reports/final_minor_verification'))
from independent_cgm_validation import cgm_gap

def features(stage, members, protocol):
    file=OUT/'features'/stage/'features.npz'
    with np.load(file,allow_pickle=False) as z:
        assert z['lock'].item()==protocol and z['manifest'].item()==sha(group_path(stage))
        assert z['accessions'].tolist()==[r['accession'] for r in members]
        assert z['sequence_sha256'].tolist()==[r['sequence_sha256'] for r in members]
        x=z['embedding']
        assert x.shape==(len(members),1024) and x.dtype==np.float32 and np.isfinite(x).all()
    return x,sha(file)

def fit(protocol):
    started=time.perf_counter()
    tr,va=rows('train'),rows('validation')
    train,train_sha=features('train',tr,protocol)
    val,val_sha=features('validation',va,protocol)
    yt=targets(tr)
    scaler=StandardScaler().fit(train)
    signature=hashlib.sha256()
    for a in (scaler.mean_,scaler.var_,scaler.scale_,yt):
        signature.update(a.tobytes())
    provenance=dict(train_sha256=train_sha,scaler_targets_sha256=signature.hexdigest(),K_sha256=sha(FROZEN/'GO_vocabulary_K.txt'),
                    protocol_sha256=protocol,sklearn=sklearn.__version__,numpy=np.__version__,config=CONFIG)
    dest=OUT/'heads'
    dest.mkdir(exist_ok=True)
    x=scaler.transform(train)
    before=time.perf_counter()
    results=[]
    with parallel_config(backend='loky',inner_max_num_threads=1):
        tasks=Parallel(n_jobs=4,return_as='generator_unordered',batch_size=1)(
            delayed(fit_binary)(i,x,yt,dest,provenance) for i in range(len(K)))
        for row in tasks:
            results.append(row)
            if len(results)%25==0 or len(results)==371:
                log(OUT/'logs/head_progress.jsonl',dict(completed=len(results),seconds=time.perf_counter()-before))
    secs=time.perf_counter()-before
    assert len(results)==371 and max(item[1] for item in results)<1000
    heads=[joblib.load(dest/f'head_{i:03d}.joblib')['head'] for i in range(len(K))]
    model=dict(scaler=scaler,heads=heads,provenance=provenance,K=K)
    dump(model,OUT/'prott5_head.joblib')
    ap=save_scores(OUT/'validation_scores.npz',va,predict(model,val),protocol)
    prior=per_ap(targets(va),prior_scores(yt,len(va)))
    record=dict(completed=371,nonconverged=0,fit_seconds=secs,validation_ap=float(ap.mean()),
                validation_prior_ap=float(prior.mean()),cached_heads=sum(item[2]=='cached' for item in results),
                max_iterations=max(item[1] for item in results),stage_seconds=time.perf_counter()-started)
    atomic_json(OUT/'validation_report.json',record)
    used=['prott5_head.joblib','validation_scores.npz','validation_report.json',
          'features/train/features.npz','features/validation/features.npz']
    atomic_json(TEST_LOCK,dict(locked_at_utc=stamp(),protocol=protocol,sha256={r:sha(OUT/r) for r in used},
                              train_features=train_sha,validation_features=val_sha))
    print(json.dumps(record),flush=True)

def evaluate(protocol):
    start=time.perf_counter()
    test=json.loads(TEST_LOCK.read_text())
    assert test['protocol']==protocol
    for path,digest in test['sha256'].items():
        assert sha(OUT/path)==digest,path
    model=joblib.load(OUT/'prott5_head.joblib')
    assert model['provenance']['protocol_sha256']==protocol and model['K']==K and len(model['heads'])==371
    label_meta=json.loads((ROOT/'results/esm2_650m_supplementary/test_evaluation.json').read_text())
    frozen_weights=pd.read_csv(FROZEN/'fixed_overlap_weights.csv',dtype={'accession':str})
    weights,meta,new,delta=[],[],[],[]
    absolute, per_protein, gain=[],[],[]
    composite={}
    for stage,group in [('core','core_sdua'),('seen','seen_reference')]:
        m=rows(stage)
        x,digest=features(stage,m,protocol)
        assert m[0]['accession']
        score=OUT/f'{stage}_scores.npz'
        if not score.exists():
            a=save_scores(score,m,predict(model,x),protocol)
        else:
            with np.load(score,allow_pickle=False) as saved:
                assert saved['lock'].item()==protocol
            a,_=compare_archive(score,m)
        prev=ROOT/f'results/esm2_650m_supplementary/{stage}_scores.npz'
        refhash=next(r['score_file_sha256'] for r in label_meta['primary_absolute_AP'] if r['group']==stage)
        b,_=compare_archive(prev,m,refhash)
        cohort=checked_cohort(pd.DataFrame(m),frozen_weights,group)
        assert cohort.accession.tolist()==[r['accession'] for r in m]
        w=cohort.overlap_weight.to_numpy(float)
        assert np.isfinite(w).all() and (w>=0).all() and int((w>0).sum())==(404 if stage=='core' else 466)
        meta.append(cohort)
        weights.append(w)
        new.append(a)
        d=a-b
        delta.append(d)
        absolute.append(dict(group=group,n=len(a),positive_weight=int((w>0).sum()),ESS=float(w.sum()**2/(w@w)),
                 raw_AP=float(a.mean()),weighted_AP=float(np.average(a,weights=w)),
                 comparator_raw_AP=float(b.mean()),comparator_weighted_AP=float(np.average(b,weights=w))))
        for name, weight in [('raw',np.ones(len(d))),('weighted',w)]:
            gain.append(dict(group=group,metric=name,**inference([d],[weight],[cohort],[1])))
        for i, acc in enumerate(cohort.accession):
            per_protein.append(dict(group=group,accession=acc,protT5_AP=a[i],ESM2_650M_AP=b[i],gain=d[i],
                                   overlap_weight=w[i],architecture=cohort.architecture.iat[i],component=cohort.low_identity_component.iat[i]))
        composite[stage]=dict(score_sha256=sha(score),comparator_sha256=refhash,features_sha256=digest)
    cross=[]
    for name,unit in [('A_ProtT5_seen_minus_core',new),('B_paired_ProtT5_minus_ESM2_650M_seen_minus_core',delta)]:
        result=inference(unit,weights,meta,[-1,1])
        if result['status']=='OK':
            args=(unit[0],unit[1],weights[0],weights[1],meta[0].architecture,meta[1].architecture,
                  meta[0].low_identity_component,meta[1].low_identity_component)
            independent=cgm_gap(*args)
            keys=[('estimate','gap_seen_minus_core')]+[(key,key) for key in ['variance','se','df','ci_lower','ci_upper','V_arch','V_component','V_intersection']]
            err=max(abs(result[a]-independent[b]) for a,b in keys)
            assert err<=1e-12
        else:
            err=None
        cross.append(dict(contrast=name,raw_estimate=float(unit[1].mean()-unit[0].mean()),independent_max_abs_diff=err,**result))
    for item,p in zip(cross,holm([x['p_nominal'] for x in cross])):
        item['p_holm_v2_family_2']=p
    for name,record in [('absolute_AP',absolute),('contrasts_v2',cross),('paired_group_gains',gain),('per_protein_AP',per_protein)]:
        pd.DataFrame(record).to_csv(OUT/(name+'.csv'),index=False)
    atomic_json(OUT/'formal_results.json',dict(status='POST_OUTCOME_EXTENSION_V2_COMPLETE',
                  protocol_lock_sha256=protocol,absolute=absolute,contrasts=cross,paired_group_gains=gain,
                  inputs=composite,prediction_and_statistics_seconds=time.perf_counter()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['fit','evaluate'])
    phase=p.parse_args().phase
    protocol=lock()
    assert len(K)==371
    (fit if phase=='fit' else evaluate)(protocol)
