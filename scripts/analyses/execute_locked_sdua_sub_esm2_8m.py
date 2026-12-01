"""Execute the 2026-11-21T184310_CST metadata-frozen comparison."""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from fractions import Fraction
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCK = HERE / 'sdua_sub_esm2_8m_post_outcome_lock_2026-11-21T184310_CST.md'
FREEZE = ROOT / 'plan/performance_gate_v1'
ARCHIVE = ROOT / 'results/performance_gate_v1/scores/M3_ESM2_8M/core_sdua.npz'
CGM = ROOT / 'scripts/run_performance_gate.py'


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def json_out(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def csv_out(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keyed(path, keep=lambda row: True):
    data = {}
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path, 'rt', newline='') as stream:
        for row in csv.DictReader(stream):
            if keep(row):
                key = row['accession']
                require(key and key not in data, f'Duplicate or empty accession: {path}/{key}')
                data[key] = row
    return data


def verify_inputs(out):
    recorded, name = LOCK.with_suffix('.md.sha256').read_text().split()
    require(name==LOCK.name and digest(LOCK)==recorded, 'Lock SHA256 check failed')
    text = LOCK.read_text()
    hashes = dict(re.findall(r'^\| `([^`]+)`[^|]*\| `([a-f0-9]{64})` \|$', text,re.M))
    require(len(hashes)==11 and str(ARCHIVE.relative_to(ROOT)) in hashes and str(CGM.relative_to(ROOT)) in hashes,
            'Locked input hash table is incomplete')
    for path, expected in hashes.items():
        require(digest(ROOT/path)==expected, f'Locked input SHA256 mismatch: {path}')
    # Cross-check the archived score's recorded digest independently of its actual bytes.
    provenance = ROOT/'reports/performance_gate/run_manifest.json'
    recorded_score = re.findall(r'"M3_ESM2_8M/core_sdua":\s*"([a-f0-9]{64})"',provenance.read_text())
    require(recorded_score==[hashes[str(ARCHIVE.relative_to(ROOT))]],'Original score digest field disagrees with lock')
    cells = {(int(d),kind):(int(a),int(b)) for d,kind,a,b in
             re.findall(r'^\| ([3-6]) \| ([A-Za-z]+) \| (\d+) \| (\d+) \| [\d/]+ \| [\d.]+ \|',text,re.M)}
    require(len(cells)==10,'Locked cell table is incomplete')
    json_out(out/'input_verification.json',dict(status='PASS', lock=str(LOCK.relative_to(ROOT)),lock_sha256=recorded,
             input_sha256=hashes,original_score_provenance_sha256=digest(provenance),
             runner_sha256=digest(Path(__file__).resolve())))
    return cells


def cohort(locked_cells):
    core = keyed(FREEZE/'core_sdua_test_units.csv')
    fragment = keyed(HERE/'protein_fragment_exposure.csv.gz',lambda r:r['frozen_core_sdua']=='True')
    cov = keyed(ROOT/'reports/full_scale/core_sdua_common_support.csv',lambda r:r['group']=='core_sdua')
    require(len(core)==406 and core.keys()==fragment.keys()==cov.keys(), 'Core accession coverage mismatch')
    hashes = [r['sequence_sha256'] for r in core.values()]
    require(all(hashes) and len(set(hashes))==406,'Frozen core sequence SHA256 is missing or duplicated')
    candidates = []
    for a,row in core.items():
        f,c = fragment[a],cov[a]
        require(row['sequence_sha256']==f['sequence_sha256'] and row['split']==f['split']=='test'
                and row['sequence_representative']==c['sequence_representative']==a
                and all(row[k]==f[k]==c[k] for k in ('architecture','domain_count','low_identity_component')),
                f'Sequence unit provenance mismatch: {a}')
        n = int(row['domain_count'])
        if n<3:
            continue
        state = f['k2_status']
        require(state in ('SDUA-sub','all_k_windows_seen') and
                (state=='SDUA-sub')==(f['k2_sdua_sub']=='True')==(int(f['k2_unseen_window_instances'])>0),
                f'Adjacent-pair status mismatch: {a}')
        candidates.append(dict(accession=a,sequence_sha256=row['sequence_sha256'],architecture=row['architecture'],
                          component=row['low_identity_component'],cell=(n,c['superkingdom']),
                          group='A' if state=='SDUA-sub' else 'B'))
    keys = {r['cell'] for r in candidates}
    counts = Counter((r['cell'],r['group']) for r in candidates)
    observed = {cell:(counts[cell,'A'],counts[cell,'B']) for cell in keys}
    require(observed==locked_cells and Counter(r['group'] for r in candidates)=={'A':148,'B':54},
            'Reconstructed strata disagree with the lock')
    mass = {cell:Fraction(a*b,a+b) for cell,(a,b) in sorted(observed.items()) if a and b}
    pi = {h:m/sum(mass.values()) for h,m in mass.items()}
    main = [dict(r,weight=float(pi[r['cell']]/counts[r['cell'],r['group']])) for r in candidates if r['cell'] in pi]
    require(len(pi)==7 and Counter(r['group'] for r in main)=={'A':145,'B':54},
            'Main sample count mismatch')
    for group in 'AB':
        require(math.isclose(math.fsum(r['weight'] for r in main if r['group']==group),1.,abs_tol=1e-14),
                'Standardized weights do not sum to one')
    return core,main,pi


def check_archive_keys_truth(core):
    k = (FREEZE/'GO_vocabulary_K.txt').read_text().splitlines()
    require(len(k)==len(set(k))==371,'Invalid frozen K')
    indices = {label:i for i,label in enumerate(k)}
    with np.load(ARCHIVE,allow_pickle=False) as src:
        keys = src['accessions'].tolist()
        require(len(keys)==len(set(keys))==406 and set(keys)==set(core),'Archive key coverage mismatch')
        require(src['K'].tolist()==k,'Archive K order differs from frozen K')
        truth = src['y']
        require(truth.shape==(406,371) and truth.dtype.kind in 'uib','Archived truth format is invalid')
        require(np.all((truth==0)|(truth==1)) and np.all(truth.sum(axis=1)>0),'Invalid binary truths in archive')
        for i,a in enumerate(keys):
            labels = core[a]['K_labels'].split('|')
            require(len(labels)==len(set(labels))==int(core[a]['K_count']) and set(labels)<=indices.keys(),
                    f'Frozen K-positive set is invalid: {a}')
            require(set(np.flatnonzero(truth[i]))=={indices[label] for label in labels},
                    f'Archive truth does not match the frozen manifest: {a}')
        # The original score format stores accessions rather than sequence hashes.
        if 'sequence_sha256' in src.files:
            require(src['sequence_sha256'].tolist()==[core[a]['sequence_sha256'] for a in keys],
                    'Embedded sequence hash mismatch')
    return keys, truth


def read_selected_predictions(positions):
    """Materialize only selected rows from the compressed original pred.npy member."""
    wanted = sorted(set(positions))
    result = np.empty((len(wanted),371),dtype=np.float32)
    with ZipFile(ARCHIVE) as zipped, zipped.open('pred.npy') as stream:
        version = np.lib.format.read_magic(stream)
        loaders = {(1,0):np.lib.format.read_array_header_1_0,(2,0):np.lib.format.read_array_header_2_0}
        require(version in loaders,f'Unexpected archived NPY version: {version}')
        shape,fortran,dtype = loaders[version](stream)
        require(shape==(406,371) and dtype==np.dtype('float32'),
                'Unexpected archived prediction shape or dtype')
        start = stream.tell()
        if fortran:
            for column in range(shape[1]):
                for dest,idx in enumerate(wanted):
                    stream.seek(start+(column*shape[0]+idx)*dtype.itemsize)
                    result[dest,column] = np.frombuffer(stream.read(dtype.itemsize),dtype=dtype)[0]
        else:
            row_bytes = shape[1]*dtype.itemsize
            for dest,idx in enumerate(wanted):
                stream.seek(start+idx*row_bytes)
                result[dest] = np.frombuffer(stream.read(row_bytes),dtype=dtype)
    require(len(result)==199 and np.isfinite(result).all(),'Invalid selected prediction rows')
    return dict(zip(wanted,result))


def original_cgm():
    # Use the exact pinned function body without importing the historical execution pipeline.
    module = ast.parse(CGM.read_text(),filename=str(CGM))
    definition = [node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='cgm']
    require(len(definition)==1,'Frozen CGM definition not found')
    namespace = dict(np=np,pd=pd,student_t=student_t)
    exec(compile(ast.Module(body=definition,type_ignores=[]),str(CGM),'exec'),namespace)
    return namespace['cgm']


def estimate(records, ap, pi, retained=None):
    ap_by_cell = defaultdict(list)
    if retained is None:
        retained = range(len(records))
    for i in retained:
        row = records[i]
        ap_by_cell[row['cell'],row['group']].append(float(ap[i]))
    absent = [(*h,g) for h in pi for g in 'AB' if not ap_by_cell[h,g]]
    if absent:
        return None,None,absent
    centers = {key:math.fsum(values)/len(values) for key,values in ap_by_cell.items()}
    means = {g:math.fsum(float(pi[h])*centers[h,g] for h in pi) for g in 'AB'}
    return means,centers,[]


def inputs_for_cgm(records,ap,centers):
    a = [r['architecture'] for r in records]
    c = [r['component'] for r in records]
    g = np.asarray([r['group']=='B' for r in records],dtype=int)
    u = np.asarray([(1 if r['group']=='B' else -1)*r['weight']*(v-centers[r['cell'],r['group']])
                   for r,v in zip(records,ap)],dtype=float)
    return u,g,a,c


def direct_variance(scores,architecture,components):
    def variance(keys):
        cells = defaultdict(list)
        for key,score in zip(keys,scores):
            cells[key].append(float(score))
        n = len(cells)
        value = n/(n-1)*math.fsum(math.fsum(terms)**2 for terms in cells.values()) if n>1 else 0.
        return n,value
    ga,va = variance(architecture)
    gc,vc = variance(components)
    gi,vi = variance(zip(architecture,components))
    return dict(G_arch=ga,G_component=gc,G_intersection=gi,df=min(ga,gc)-1,
                V_arch=va,V_component=vc,V_intersection=vi,variance=va+vc-vi)


def scale_check(out,cgm,main,pi):
    mock = np.random.default_rng(1729).uniform(.1,.9,len(main))
    _,centers,missing = estimate(main,mock,pi)
    require(not missing,'Simulation lacks a locked cell')
    u,g,a,c = inputs_for_cgm(main,mock,centers)
    have = cgm(u,g,a,c,np.ones(len(u)),alpha=.05)
    want = direct_variance(u.tolist(),a,c)
    keys = ('V_arch','V_component','V_intersection','variance','G_arch','G_component','df')
    comparisons = {k:dict(cgm=have.get(k),direct=want[k],
         absolute_error=abs(have[k]-want[k]) if k in have and math.isfinite(have[k]) else None) for k in keys}
    good = want['variance']>0 and have['status']=='OK' and all(
         k in have and math.isclose(float(have[k]),float(want[k]),rel_tol=1e-12,abs_tol=1e-16) for k in keys)
    json_out(out/'synthetic_scale_check.json',dict(status='PASS' if good else 'MISMATCH',
             seed=1729,n=len(u),cgm_weights='ones',direct=want,cgm_status=have['status'],comparisons=comparisons))
    require(good, 'Synthetic CGM scale mismatch. See synthetic_scale_check.json. No true AP was computed.')


def inference(cgm, main,ap,pi):
    means,centers,missing = estimate(main,ap,pi)
    require(not missing,'Main estimate lost a locked cell')
    contrast = means['B']-means['A']
    u,g,a,c = inputs_for_cgm(main,ap,centers)
    clusters = dict(architecture=len(set(a)), component=len(set(c)), intersection=len(set(zip(a,c))))
    df = min(clusters['architecture'],clusters['component'])-1
    have = cgm(u,g,a,c,np.ones(len(u)),alpha=.05)
    require(have.get('G_arch')==clusters['architecture'] and have.get('G_component')==clusters['component'],
            'Real CGM cluster counts differ from metadata')
    v = have.get('variance')
    ci = None
    reason = None
    if df<1:
        reason = 'fewer_than_two_clusters_in_a_main_dimension'
    elif v is None or not math.isfinite(v):
        reason = 'nonfinite_variance'
    elif v<0:
        reason = 'negative_two_way_variance'
    elif v==0 and np.any(u!=0):
        reason = 'zero_variance_with_nonzero_unit_scores'
    else:
        require(have['status']=='OK' and have['df']==df,'Original CGM status or df mismatch')
        half = have['critical_value']*have['se']
        ci = [contrast-half,contrast+half]
        if v==0:
            reason = 'zero_variance_all_unit_scores_zero'
    status = 'INCONCLUSIVE_VARIANCE' if ci is None else 'DEGENERATE_VARIANCE' if v==0 else 'OK'
    return dict(standardized_mean_AP=means,B_minus_A=contrast,nominal_95_ci=ci,status=status,reason=reason,
                df=df,clusters=clusters,variance_components={
                    k:have[k] if math.isfinite(have[k]) else None
                    for k in ('V_arch','V_component','V_intersection','variance') if k in have})


def influence(records,ap,pi,full):
    result = []
    contributions = defaultdict(list)
    for i,row in enumerate(records):
        contributions[row['architecture']].append(i)
    for arch,discarded in sorted(contributions.items()):
        drop = set(discarded)
        removed = Counter(records[i]['group'] for i in discarded)
        cells = sorted({(*records[i]['cell'],records[i]['group']) for i in discarded})
        means,_,empty = estimate(records,ap,pi,[i for i in range(len(records)) if i not in drop])
        new = means['B']-means['A'] if means is not None else None
        result.append(dict(architecture=arch,dropped_A=removed['A'],dropped_B=removed['B'],
                    affected_cells=';'.join(f'{d}|{s}|{g}' for d,s,g in cells),
                    status='NOT_ESTIMABLE_EMPTY_CELL' if empty else 'OK',
                    lost_cells=';'.join(f'{d}|{s}|{g}' for d,s,g in empty),
                    B_minus_A=new,change_from_main=new-full if new is not None else None,
                    sign=int(np.sign(new)) if new is not None else None,
                    reverses_sign=new*full<0 if new is not None else None))
    valid = [row for row in result if row['status']=='OK']
    most = max(valid,key=lambda r:abs(r['change_from_main']))
    meta = dict(attempted=len(result),estimable=len(valid),
                range_B_minus_A=[min(r['B_minus_A'] for r in valid),max(r['B_minus_A'] for r in valid)],
                max_absolute_change=abs(most['change_from_main']),architecture_for_max_absolute_change=most['architecture'],
                signed_change_at_max=most['change_from_main'],gap_at_max=most['B_minus_A'],
                any_sign_reversal=any(r['reverses_sign'] for r in valid),
                not_estimable=[{k:r[k] for k in ('architecture','status','lost_cells','dropped_A','dropped_B')}
                               for r in result if r['status']!='OK'])
    return result,meta


def run(out):
    locked_cells = verify_inputs(out)
    core,main,pi = cohort(locked_cells)
    keys,y = check_archive_keys_truth(core)
    json_out(out/'alignment_verification.json',dict(status='PASS',aligned_accessions=len(keys),K_labels=371,
             archive_order_matches_manifest=keys==list(core),all_frozen_binary_truth_rows_verified=True,
             sequence_keys='Archive accession joined to mutually checked frozen representative accession and sequence SHA256',
             main_group_counts=dict(Counter(r['group'] for r in main))))
    cgm = original_cgm()
    scale_check(out,cgm,main,pi)
    positions = {key:i for i,key in enumerate(keys)}
    indices = [positions[r['accession']] for r in main]
    pred = read_selected_predictions(indices)
    ap = np.asarray([average_precision_score(y[i],pred[i]) for i in indices])
    require(len(ap)==199 and np.isfinite(ap).all(),'Invalid real per-protein AP')
    results = inference(cgm,main,ap,pi)
    loo,meta = influence(main,ap,pi,results['B_minus_A'])
    csv_out(out/'main_sample_per_protein_AP.csv',[dict(accession=r['accession'],sequence_sha256=r['sequence_sha256'],
             architecture=r['architecture'],low_identity_component=r['component'],domain_count=r['cell'][0],
             superkingdom=r['cell'][1],group=r['group'],weight=r['weight'],per_protein_AP=float(v))
             for r,v in zip(main,ap)])
    csv_out(out/'leave_one_architecture_out.csv',loo)
    json_out(out/'results.json',dict(status='COMPLETE',analysis='POST_OUTCOME_EXPLORATORY',model='ESM2-8M',
             lock=str(LOCK.relative_to(ROOT)),lock_sha256=digest(LOCK),
             timestamp_utc=datetime.now(timezone.utc).isoformat(),main_group_counts={'A':145,'B':54},
             number_of_shared_cells=len(pi),primary=results,architecture_influence=meta))
    print(json.dumps(dict(main=results,architecture_influence=meta),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        run(args.out)
    except Exception as exc:
        json_out(args.out/'execution_error.json',dict(status='STOPPED',reason=str(exc)))
        raise
