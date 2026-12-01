#!/usr/bin/env python3
"""Execute only the frozen PERFORMANCE_GATE_V1 stages."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as student_t
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import average_precision_score, f1_score
import joblib

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "plan/performance_gate_v1"
RESULT = ROOT / "results/performance_gate_v1"
REPORT = ROOT / "reports/performance_gate"
RESULT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)
N_LABELS = 371
SEED = 1729


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_group(name: str) -> pd.DataFrame:
    return pd.read_csv(FREEZE / f"{name}_units.csv", dtype=str).fillna("")


def k_labels() -> list[str]:
    return (FREEZE / "GO_vocabulary_K.txt").read_text().splitlines()


def y_matrix(df: pd.DataFrame, K: list[str]) -> np.ndarray:
    ix = {term: i for i, term in enumerate(K)}
    y = np.zeros((len(df), len(K)), dtype=np.uint8)
    for row, terms in enumerate(df.K_labels):
        if terms:
            for term in terms.split("|"):
                if term not in ix:
                    raise RuntimeError(f"GO_OUTSIDE_K: {term}")
                y[row, ix[term]] = 1
    return y


def feature_dicts(df: pd.DataFrame, ordered: bool) -> list[dict[str, float]]:
    output = []
    for arch in df.architecture:
        fams = arch.split("|") if arch else []
        counts = Counter(fams)
        x = {f"U:{f}": float(n) for f, n in counts.items()}
        if ordered and fams:
            x[f"START:{fams[0]}"] = 1.
            x[f"END:{fams[-1]}"] = 1.
            for left, right in zip(fams, fams[1:]):
                key = f"BG:{left}>{right}"
                x[key] = x.get(key, 0.) + 1.
        output.append(x)
    return output


def fit_head(X, Y):
    if X.shape[0] != Y.shape[0] or Y.shape[1] != N_LABELS:
        raise RuntimeError(f"MODEL_SHAPE_MISMATCH {X.shape} {Y.shape}")
    model = OneVsRestClassifier(
        LogisticRegression(C=1., penalty="l2", solver="liblinear", class_weight=None,
                           fit_intercept=True, intercept_scaling=1., max_iter=1000,
                           tol=1e-4, random_state=SEED), n_jobs=1)
    t0 = time.monotonic()
    model.fit(X, Y)
    elapsed = time.monotonic() - t0
    iters = [int(np.max(est.n_iter_)) for est in model.estimators_]
    nonconverged = [i for i, n in enumerate(iters) if n >= 1000]
    return model, {"fit_wall_seconds": elapsed, "max_iter_by_label": iters,
                   "nonconverged_label_count": len(nonconverged),
                   "nonconverged_label_indices": nonconverged}


def save_scores(model: str, split: str, y: np.ndarray, pred: np.ndarray,
                meta: pd.DataFrame, extra: dict | None = None):
    if pred.shape != y.shape:
        raise RuntimeError(f"PREDICTION_SHAPE: {model}/{split} {pred.shape} != {y.shape}")
    dest = RESULT / "scores" / model
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / f"{split}.npz", y=y.astype(np.uint8), pred=pred.astype(np.float32),
                        accessions=np.asarray(meta.accession, dtype=str), K=np.asarray(k_labels(), dtype=str))
    ap = np.asarray([average_precision_score(y[i], pred[i]) for i in range(len(y))])
    row = {"model": model, "split": split, "n_units": len(y),
           "labels": y.shape[1], "protein_mean_AP": float(ap.mean()),
           "protein_median_AP": float(np.median(ap)), "micro_AP": float(average_precision_score(y.ravel(), pred.ravel())),
           "micro_F1_at_0.5": float(f1_score(y, pred >= .5, average="micro", zero_division=0)),
           "predicted_finite_fraction": float(np.isfinite(pred).mean()), **(extra or {})}
    if row["predicted_finite_fraction"] != 1.:
        raise RuntimeError(f"NONFINITE_PREDICTION: {model}/{split}")
    return ap, row


def prior_scores(train_y: np.ndarray, n: int) -> np.ndarray:
    return np.tile((train_y.sum(axis=0) + .5) / (len(train_y) + 1.), (n, 1)).astype(np.float32)


def cpu_baselines() -> None:
    train, val = load_group("supervised_train"), load_group("supervised_validation")
    K = k_labels(); yt, yv = y_matrix(train, K), y_matrix(val, K)
    np.savez_compressed(RESULT / "train_labels.npz", y=yt, K=np.asarray(K))
    (RESULT / "scores/P0").mkdir(parents=True, exist_ok=True)
    p0v = prior_scores(yt, len(val))
    np.savez_compressed(RESULT / "scores/P0/validation.npz", y=yv, pred=p0v,
                        accessions=np.asarray(val.accession), K=np.asarray(K))
    rows = [{"model": "P0_label_prior", "split": "validation", "n_units": len(val), "labels": len(K),
             "protein_mean_AP": float(np.mean([average_precision_score(yv[i], p0v[i]) for i in range(len(yv))])),
             "micro_AP": float(average_precision_score(yv.ravel(), p0v.ravel())),
             "micro_F1_at_0.5": float(f1_score(yv, p0v >= .5, average="micro", zero_division=0)),
             "predicted_finite_fraction": 1., "threshold": .5, "threshold_status": "fixed_by_protocol"}]
    pd.DataFrame([{"go_id":term,"threshold":.5,"selection_status":"fixed_by_protocol"} for term in K]).to_csv(REPORT/"fixed_thresholds.csv",index=False)
    timing = {"created_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
              "models": {"P0_label_prior": {"fit": False, "train_units": len(train), "validation_units": len(val)}}}
    for name, ordered in [("M1_Pfam_bag", False), ("M2_Pfam_bag_order", True)]:
        t0 = time.monotonic()
        dtrain = feature_dicts(train, ordered); dval = feature_dicts(val, ordered)
        vectorizer = DictVectorizer(dtype=np.float32, sort=True)
        xtr = vectorizer.fit_transform(dtrain)
        xva = vectorizer.transform(dval)
        transformer = TfidfTransformer(norm=None, use_idf=True, smooth_idf=True, sublinear_tf=False)
        xtr = transformer.fit_transform(xtr)
        xva = transformer.transform(xva)
        model, fitinfo = fit_head(xtr, yt)
        pv = model.predict_proba(xva).astype(np.float32)
        model_dir = RESULT / "heads" / name; model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": vectorizer, "tfidf": transformer, "model": model,
                     "ordered": ordered, "K": K, "threshold": .5}, model_dir / "head.joblib", compress=3)
        oov = sum(sum(k not in vectorizer.vocabulary_ for k in x) for x in dval)
        toks = sum(len(x) for x in dval)
        extras = {"features": int(xtr.shape[1]), "validation_token_OOV_fraction": oov / max(1, toks),
                  "threshold": .5, "threshold_status": "fixed_by_protocol"}
        _, row = save_scores(name, "validation", yv, pv, val, extras); rows.append(row)
        timing["models"][name] = {**fitinfo, "wall_seconds_including_vectorize": time.monotonic()-t0,
                                   "feature_count": int(xtr.shape[1]), "train_units": len(train),
                                   "validation_units": len(val), "train_matrix_nnz": int(xtr.nnz),
                                   "validation_matrix_nnz": int(xva.nnz), "validation_OOV_tokens": oov,
                                   "validation_tokens": toks, "checkpoint_sha256": sha(model_dir / "head.joblib")}
        del dtrain, dval, xtr, xva, model, vectorizer, transformer
    pd.DataFrame(rows).to_csv(REPORT / "validation_skill.csv", index=False)
    (REPORT / "cpu_baselines_manifest.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps({"stage": "CPU_BASELINES_COMPLETE", "validation": rows,
                      "models": timing["models"]}, ensure_ascii=False))


def embed_esm(benchmark_only: bool = False) -> None:
    import torch
    import esm
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    batch_converter = alphabet.get_batch_converter()
    dataset = []
    sequence_path = ROOT / "data/interim/full_scale/proteins.tsv.gz"
    ids = set().union(*(set(load_group(x).accession) for x in
                       ["supervised_train", "supervised_validation", "core_sdua_test", "seen_reference_test"]))
    wanted = {}
    for name in ["supervised_train", "supervised_validation", "core_sdua_test", "seen_reference_test"]:
        for r in load_group(name)[["accession", "sequence_sha256"]].itertuples(index=False):
            wanted[r.accession] = r.sequence_sha256
    seqdf = pd.read_csv(sequence_path, sep="\t", usecols=["accession", "sequence"], dtype=str)
    seqdf = seqdf[seqdf.accession.isin(ids)].copy()
    if set(seqdf.accession) != ids or len(seqdf) != len(ids):
        raise RuntimeError("SEQUENCE_SOURCE_COHORT_MISMATCH")
    seqdf["sha"] = seqdf.sequence.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    if any(wanted[r.accession] != r.sha for r in seqdf.itertuples(index=False)):
        raise RuntimeError("SEQUENCE_HASH_CHANGED_SINCE_S0")
    # Predeclared uniform hash sample of 200 train units; reuse these features at full run.
    train_ids=set(load_group("supervised_train").accession)
    benchmark_rows=sorted([r for r in seqdf.itertuples(index=False) if r.accession in train_ids],
                          key=lambda r:hashlib.sha256(("embedding-cost:1729:"+r.accession).encode()).hexdigest())[:200]
    benchmark_ids={r.accession for r in benchmark_rows}
    if benchmark_only:
        seqdf=seqdf[seqdf.accession.isin(benchmark_ids)].copy()
    else:
        timing_path=REPORT/"esm_benchmark_manifest.json"
        if not timing_path.exists():raise RuntimeError("ESM_BENCHMARK_REQUIRED_BEFORE_FULL_ENCODING")
        timing=json.loads(timing_path.read_text())
        runtime_limit=6 if torch.cuda.is_available() else 12
        if timing.get("estimated_full_runtime_hours",99)>runtime_limit:raise RuntimeError("ESM_ESTIMATED_RUNTIME_EXCEEDS_FROZEN_RUNTIME_GATE")
    order=sorted(seqdf.index,key=lambda i:(len(seqdf.at[i,"sequence"]),seqdf.at[i,"accession"]))
    seqdf=seqdf.loc[order]
    model_hash = sha(Path(torch.hub.get_dir()) / "checkpoints/esm2_t6_8M_UR50D.pt")
    feature_dir = RESULT / "features"; feature_dir.mkdir(parents=True, exist_ok=True)
    expected = {a: h for a, h in wanted.items()}
    manifest = {"checkpoint": "esm2_t6_8M_UR50D", "checkpoint_sha256": model_hash,
                "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "device": str(device), "gpu_name": torch.cuda.get_device_name(0) if device.type=="cuda" else None, "seed": SEED,
                "window": 1022, "stride": 512, "pooling": "mean per-residue window representations then sequence mean",
                "precision": "float32", "units": len(seqdf), "batch_token_budget": 4096,
                "created_utc": datetime.now(timezone.utc).isoformat(), "batches": [], "embeddings": {}}
    t_all = time.monotonic(); sample_times = []
    vectors = {}
    if not benchmark_only:
        bench_path=feature_dir/"esm2_8m_benchmark200.npz"
        if not bench_path.exists():raise RuntimeError("BENCHMARK200_FEATURE_CACHE_MISSING")
        bench=np.load(bench_path,allow_pickle=False)
        for acc,vec in zip(bench["accessions"],bench["embedding"]):vectors[str(acc)]=vec
        seqdf=seqdf[~seqdf.accession.isin(vectors)].copy()
    ordered_rows = list(seqdf.itertuples(index=False))
    # Expand whole sequences into deterministic windows, then batch <=4 windows
    # (at most 4096 padded amino-acid tokens) while accumulating residue means.
    descriptors=[];nwindows={}
    for rr in ordered_rows:
        L=len(rr.sequence);starts=[0] if L<=1022 else sorted(set(list(range(0,L-1022+1,512))+[L-1022]))
        nwindows[rr.accession]=len(starts)
        for s in starts:descriptors.append((rr.accession,rr.sequence,s))
    accum={};counts={};done=Counter()
    for cursor in range(0,len(descriptors),4):
        batch=descriptors[cursor:cursor+4];t_batch=time.monotonic()
        _,_,tokens=batch_converter([(a,seq[s:s+1022]) for a,seq,s in batch]);tokens=tokens.to(device)
        if int(tokens.numel())>4096:raise RuntimeError("ESM_TOKEN_BUDGET_EXCEEDED")
        if device.type=="cuda":torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():reps=model(tokens,repr_layers=[6],return_contacts=False)["representations"][6].float()
        for i,(acc,seq,start) in enumerate(batch):
            L=len(seq);winlen=min(1022,L-start)
            if acc not in accum:
                accum[acc]=torch.zeros((L,320),device=device,dtype=torch.float32)
                counts[acc]=torch.zeros((L,1),device=device,dtype=torch.float32)
            accum[acc][start:start+winlen]+=reps[i,1:winlen+1]
            counts[acc][start:start+winlen]+=1
            done[acc]+=1
            if done[acc]==nwindows[acc]:
                if torch.any(counts[acc]==0):raise RuntimeError(f"UNCOVERED_RESIDUE:{acc}")
                vectors[acc]=(accum.pop(acc)/counts.pop(acc)).mean(dim=0).cpu().numpy().astype(np.float32)
        if device.type=="cuda":torch.cuda.synchronize();peak=int(torch.cuda.max_memory_allocated())
        else:peak=0
        sample_times.append(time.monotonic()-t_batch)
        manifest["batches"].append({"first_accession":batch[0][0],"protein_count":len(set(x[0] for x in batch)),
                                    "windows":len(batch),"padded_tokens":int(tokens.numel()),
                                    "wall_seconds":sample_times[-1],"gpu_peak_allocated_bytes":peak})
        if (cursor+len(batch))%500<4:print(f"ESM windows {cursor+len(batch)}/{len(descriptors)}",flush=True)
        del tokens,reps
    for name in ["supervised_train","supervised_validation","core_sdua_test","seen_reference_test"]:
        if benchmark_only and name!="supervised_train":
            continue
        df=load_group(name)
        if benchmark_only:
            df=df[df.accession.isin(vectors)]
        mat=np.vstack([vectors[a] for a in df.accession]);
        out=feature_dir/("esm2_8m_benchmark200.npz" if benchmark_only else f"esm2_8m_{name}.npz")
        np.savez_compressed(out,accessions=np.asarray(df.accession,dtype=str),sequence_sha256=np.asarray(df.sequence_sha256,dtype=str),embedding=mat)
        manifest["embeddings"][name]={"shape":list(mat.shape),"sha256":sha(out)}
    manifest["wall_seconds"]=time.monotonic()-t_all
    if benchmark_only:
        total_rows=pd.read_csv(sequence_path,sep="\t",usecols=["accession","sequence"],dtype=str)
        total_rows=total_rows[total_rows.accession.isin(ids)]
        def win_count(seq):
            L=len(seq);return 1 if L<=1022 else len(set(list(range(0,L-1022+1,512))+[L-1022]))
        full_windows=int(total_rows.sequence.map(win_count).sum())
        sampled_windows=sum(nwindows.values());per_window=float(sum(sample_times)/sampled_windows)
        estimated=per_window*full_windows/3600
        manifest.update({"benchmark_units":len(vectors),"benchmark_windows":sampled_windows,
                         "full_cohort_windows":full_windows,"seconds_per_window":per_window,
                         "estimated_full_runtime_hours":estimated,"cpu_wall_budget_hours":12,
                         "gpu_wall_budget_hours":6,"runtime_gate":"PASS" if estimated<=(6 if device.type=="cuda" else 12) else "HOLD"})
        (REPORT/"esm_benchmark_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        print(json.dumps({"stage":"ESM_BENCHMARK_COMPLETE","device":str(device),"benchmark_units":len(vectors),
                          "sampled_windows":sampled_windows,"full_windows":full_windows,
                          "estimated_full_runtime_hours":estimated,"runtime_gate":manifest["runtime_gate"]},ensure_ascii=False))
        return
    (REPORT/"esm_embedding_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"stage":"ESM_EMBEDDING_COMPLETE","wall_seconds":manifest["wall_seconds"],
                      "max_gpu_memory_bytes":max((b["gpu_peak_allocated_bytes"] for b in manifest["batches"]),default=0)},ensure_ascii=False))


def plm_head() -> None:
    train=load_group("supervised_train"); val=load_group("supervised_validation");K=k_labels()
    yt,yv=y_matrix(train,K),y_matrix(val,K)
    td=np.load(RESULT/"features/esm2_8m_supervised_train.npz",allow_pickle=False)
    vd=np.load(RESULT/"features/esm2_8m_supervised_validation.npz",allow_pickle=False)
    if not np.array_equal(td["accessions"],train.accession.to_numpy()) or not np.array_equal(vd["accessions"],val.accession.to_numpy()):
        raise RuntimeError("ESM_FEATURE_ACCESSION_ORDER_MISMATCH")
    if not np.array_equal(td["sequence_sha256"],train.sequence_sha256.to_numpy()) or not np.array_equal(vd["sequence_sha256"],val.sequence_sha256.to_numpy()):
        raise RuntimeError("ESM_FEATURE_SEQUENCE_HASH_MISMATCH")
    from sklearn.preprocessing import StandardScaler
    scaler=StandardScaler(copy=True)
    xtr=scaler.fit_transform(td["embedding"]);xv=scaler.transform(vd["embedding"])
    model,fitinfo=fit_head(xtr,yt);pv=model.predict_proba(xv).astype(np.float32)
    model_dir=RESULT/"heads/M3_ESM2_8M";model_dir.mkdir(parents=True,exist_ok=True)
    joblib.dump({"scaler":scaler,"model":model,"K":K,"threshold":.5},model_dir/"head.joblib",compress=3)
    _,row=save_scores("M3_ESM2_8M","validation",yv,pv,val,{"threshold":.5,"threshold_status":"fixed_by_protocol"})
    old=pd.read_csv(REPORT/"validation_skill.csv");pd.concat([old,pd.DataFrame([row])],ignore_index=True).to_csv(REPORT/"validation_skill.csv",index=False)
    result={**fitinfo,"model":"M3_ESM2_8M","fit_wall_seconds_including_scaler":fitinfo["fit_wall_seconds"],
            "feature_dim":320,"train_units":len(train),"validation_units":len(val),
            "head_sha256":sha(model_dir/"head.joblib"),"created_utc":datetime.now(timezone.utc).isoformat()}
    (REPORT/"plm_head_manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    p0=np.load(RESULT/"scores/P0/validation.npz",allow_pickle=False)
    ap_a=np.asarray([average_precision_score(yv[i],pv[i]) for i in range(len(yv))])
    ap_p=np.asarray([average_precision_score(yv[i],p0["pred"][i]) for i in range(len(yv))])
    delta=ap_a-ap_p; centered=delta-delta.mean()
    ci=cgm(centered,np.zeros(len(val)),val.architecture,val.low_identity_component,
           np.full(len(val),1/len(val)))
    if ci["status"]=="OK":
        ci["estimate"]=float(delta.mean());ci["ci_lower"]=ci["estimate"]-ci["critical_value"]*ci["se"]
        ci["ci_upper"]=ci["estimate"]+ci["critical_value"]*ci["se"]
    validation_gate={"contrast":"validation protein AP(M3)-AP(P0)","n_units":len(val),
                     "mean_delta":float(delta.mean()),"two_way_cluster_CI":ci,
                     "PASS":ci.get("status")=="OK" and ci.get("ci_lower",-1)>0,
                     "threshold":.5,"threshold_status":"fixed_by_protocol",
                     "decision":"VALIDATION_SKILL_PASS" if ci.get("status")=="OK" and ci.get("ci_lower",-1)>0 else "UNSKILLED_OR_UNCERTAIN_MODEL_HOLD"}
    (REPORT/"validation_skill_gate.json").write_text(json.dumps(validation_gate,indent=2)+"\n")
    print(json.dumps({"stage":"PLM_HEAD_COMPLETE","validation":row,"fit":result},ensure_ascii=False))


def predict_test() -> None:
    expected_heads=[RESULT/"heads/M1_Pfam_bag/head.joblib",RESULT/"heads/M2_Pfam_bag_order/head.joblib",RESULT/"heads/M3_ESM2_8M/head.joblib"]
    if not all(p.is_file() for p in expected_heads):raise RuntimeError("TEST_PREDICTION_BLOCKED_UNTIL_ALL_FROZEN_HEADS_EXIST")
    K=k_labels(); rows=[]
    groups={"core_sdua":load_group("core_sdua_test"),"seen_reference":load_group("seen_reference_test")}
    test=pd.concat(list(groups.values()),ignore_index=True)
    Y=y_matrix(test,K)
    train=load_group("supervised_train"); yt=y_matrix(train,K)
    preds={"P0_label_prior":prior_scores(yt,len(test))}
    for name in ["M1_Pfam_bag","M2_Pfam_bag_order"]:
        d=feature_dicts(test,name.endswith("order"));head=joblib.load(RESULT/f"heads/{name}/head.joblib")
        X=head["tfidf"].transform(head["vectorizer"].transform(d));preds[name]=head["model"].predict_proba(X).astype(np.float32)
    esmtest=np.load(RESULT/"features/esm2_8m_core_sdua_test.npz",allow_pickle=False)
    esmseen=np.load(RESULT/"features/esm2_8m_seen_reference_test.npz",allow_pickle=False)
    esmacc=np.concatenate([esmtest["accessions"],esmseen["accessions"]])
    esmx=np.vstack([esmtest["embedding"],esmseen["embedding"]])
    if not np.array_equal(esmacc,test.accession.to_numpy()):raise RuntimeError("TEST_ESM_ORDER_MISMATCH")
    plm=joblib.load(RESULT/"heads/M3_ESM2_8M/head.joblib")
    preds["M3_ESM2_8M"]=plm["model"].predict_proba(plm["scaler"].transform(esmx)).astype(np.float32)
    for name,pred in preds.items():
        # Preserve the two evaluation groups separately. No contrasts are inspected here.
        offset=0
        for group_name,df in groups.items():
            end=offset+len(df);yy=Y[offset:end];pp=pred[offset:end]
            _,row=save_scores(name,group_name,yy,pp,df)
            rows.append(row);offset=end
    pd.DataFrame(rows).to_csv(REPORT/"model_results.csv",index=False)
    print(json.dumps({"stage":"TEST_PREDICTIONS_SAVED_LOCKED","models":list(preds),"units":len(test),"labels":len(K)}))


def weighted_gap(ap_core, ap_seen, w_core, w_seen):
    return float(np.average(ap_seen,weights=w_seen)-np.average(ap_core,weights=w_core))


def cgm(values, group, arch, component, weights, alpha=.05):
    """Two-way CGM interval for signed weighted group mean or paired contrast."""
    v=np.asarray(values,float);g=np.asarray(group);a=np.asarray(arch).astype(str);c=np.asarray(component).astype(str);w=np.asarray(weights,float)
    valid=np.isfinite(v)&np.isfinite(w)&(w>0)
    v,g,a,c,w=v[valid],g[valid],a[valid],c[valid],w[valid]
    if len(v)==0:return {"status":"INVALID_NO_ROWS"}
    # For a signed gap, inputs should already be centered within their fixed target groups and signed.
    score=w*v
    ag=pd.Series(score).groupby(a).sum().to_numpy();cg=pd.Series(score).groupby(c).sum().to_numpy()
    ix=pd.Series(score).groupby(pd.Series(a)+"\x1f"+pd.Series(c)).sum().to_numpy()
    Ga,Gc=len(ag),len(cg)
    if Ga<2 or Gc<2:return {"status":"INCONCLUSIVE_VARIANCE","G_arch":Ga,"G_component":Gc}
    va=Ga/(Ga-1)*float(ag@ag);vc=Gc/(Gc-1)*float(cg@cg);vi=len(ix)/(len(ix)-1)*float(ix@ix) if len(ix)>1 else 0.
    var=va+vc-vi
    if not np.isfinite(var) or var<0:return {"status":"INCONCLUSIVE_VARIANCE","variance":var,"V_arch":va,"V_component":vc,"V_intersection":vi,"G_arch":Ga,"G_component":Gc}
    # Student-t uses the smaller cluster dimension minus one as frozen.
    df=min(Ga,Gc)-1; mean=float(score.sum());se=float(np.sqrt(var));crit=float(student_t.ppf(1-alpha/2,df))
    return {"status":"OK","estimate":mean,"variance":var,"se":se,"df":df,"critical_value":crit,
            "ci_lower":mean-crit*se,"ci_upper":mean+crit*se,"ci_halfwidth":crit*se,
            "V_arch":va,"V_component":vc,"V_intersection":vi,"G_arch":Ga,"G_component":Gc}


def interval_delta(ap, dfcore, dfseen, wcore, wseen, alpha=.05):
    mc=float(np.average(ap[:len(dfcore)],weights=wcore));ms=float(np.average(ap[len(dfcore):],weights=wseen));delta=ms-mc
    centered=np.r_[ap[:len(dfcore)]-mc,-(ap[len(dfcore):]-ms)]
    # Normalize within each comparison group; the manifest stores raw overlap weights.
    weights=np.r_[wcore/wcore.sum(),wseen/wseen.sum()];group=np.r_[np.zeros(len(dfcore),int),np.ones(len(dfseen),int)]
    arch=np.r_[dfcore.architecture.to_numpy(),dfseen.architecture.to_numpy()]
    comp=np.r_[dfcore.low_identity_component.to_numpy(),dfseen.low_identity_component.to_numpy()]
    out=cgm(centered,group,arch,comp,weights,alpha)
    if out["status"]=="OK":out["estimate"]=delta;out["ci_lower"]=delta-out["critical_value"]*out["se"];out["ci_upper"]=delta+out["critical_value"]*out["se"]
    return out


def bootstrap_delta(ap, dc, ds, wc, ws, axis, nrep=2000):
    rng=np.random.default_rng(SEED)
    comps=np.r_[dc.low_identity_component.astype(str),ds.low_identity_component.astype(str)]
    archc=dc.architecture.astype(str).to_numpy();archs=ds.architecture.astype(str).to_numpy()
    vals=[];n=len(ap);nc=len(dc)
    for rep in range(nrep):
        if axis=="architecture":
            m1={x:rng.poisson(1) for x in set(archc)};m2={x:rng.poisson(1) for x in set(archs)}
            mult=np.r_[[m1[x] for x in archc],[m2[x] for x in archs]]
        else:
            mc={x:rng.poisson(1) for x in set(comps)};mult=np.asarray([mc[x] for x in comps])
        rw=np.r_[wc,ws]*mult
        if rw[:nc].sum()==0 or rw[nc:].sum()==0:continue
        vals.append(np.average(ap[nc:],weights=rw[nc:])-np.average(ap[:nc],weights=rw[:nc]))
    arr=np.asarray(vals,float)
    return {"axis":axis,"requested_replicates":nrep,"valid_replicates":len(arr),
            "fraction_nonpositive":float((arr<=0).mean()) if len(arr) else None,
            "percentile_95":[float(np.quantile(arr,.025)),float(np.quantile(arr,.975))] if len(arr) else None,
            "seed":SEED}


def evaluate() -> None:
    core=load_group("core_sdua_test");seen=load_group("seen_reference_test")
    weights=pd.read_csv(FREEZE/"fixed_overlap_weights.csv")
    wc=weights[weights.group=="core_sdua"].set_index("accession").loc[core.accession,"overlap_weight"].to_numpy(float)
    ws=weights[weights.group=="seen_reference"].set_index("accession").loc[seen.accession,"overlap_weight"].to_numpy(float)
    outrows=[];all_ap={};scores={};shared_rows=[]
    K=k_labels();shared_terms=(FREEZE/"shared_187_GO_labels.txt").read_text().splitlines()
    shared_ix=np.asarray([K.index(x) for x in shared_terms],dtype=int)
    cov=pd.read_csv(ROOT/"reports/full_scale/core_sdua_common_support.csv",dtype={"accession":str})
    covmap=cov.set_index("accession").stratum.to_dict()
    strata_core=np.asarray([covmap[a] for a in core.accession]);strata_seen=np.asarray([covmap[a] for a in seen.accession])
    stdmass=pd.read_csv(FREEZE/"shared_strata_standardization.csv").set_index("stratum").core_standardization_mass.to_dict()
    models=["P0_label_prior","M1_Pfam_bag","M2_Pfam_bag_order","M3_ESM2_8M"]
    for name in models:
        dc=np.load(RESULT/f"scores/{name}/core_sdua.npz",allow_pickle=False)
        ds=np.load(RESULT/f"scores/{name}/seen_reference.npz",allow_pickle=False)
        if not np.array_equal(dc["K"],np.asarray(k_labels())) or not np.array_equal(ds["K"],np.asarray(k_labels())):
            raise RuntimeError("SCORE_LABEL_ORDER_MISMATCH")
        if not np.array_equal(dc["accessions"],core.accession.to_numpy()) or not np.array_equal(ds["accessions"],seen.accession.to_numpy()):
            raise RuntimeError("SCORE_UNIT_ORDER_MISMATCH")
        yc,ys,pc,ps=dc["y"],ds["y"],dc["pred"],ds["pred"]
        apc=np.asarray([average_precision_score(yc[i],pc[i]) for i in range(len(yc))]);aps=np.asarray([average_precision_score(ys[i],ps[i]) for i in range(len(ys))])
        ap=np.r_[apc,aps];all_ap[name]=ap;scores[name]=(yc,ys,pc,ps,apc,aps)
        wgap=interval_delta(ap,core,seen,wc,ws)
        raw=interval_delta(ap,core,seen,np.ones(len(core)),np.ones(len(seen)))
        def stratified(xc,xs,alpha=.05):
            dlt=0.;unit=[];gg=[];aa=[];cc=[];ww=[]
            for h,mass in stdmass.items():
                ic=np.flatnonzero(strata_core==h);is_=np.flatnonzero(strata_seen==h)
                if not len(ic) or not len(is_):raise RuntimeError(f"FROZEN_STRATUM_EMPTY:{h}")
                cm=float(np.mean(xc[ic]));sm=float(np.mean(xs[is_]));dlt+=mass*(sm-cm)
                unit.extend((-(xc[ic]-cm)*mass/len(ic)).tolist());unit.extend(((xs[is_]-sm)*mass/len(is_)).tolist())
                gg.extend([0]*len(ic)+[1]*len(is_));aa.extend(core.iloc[ic].architecture.tolist()+seen.iloc[is_].architecture.tolist());cc.extend(core.iloc[ic].low_identity_component.tolist()+seen.iloc[is_].low_identity_component.tolist());ww.extend([1.]* (len(ic)+len(is_)))
            ci=cgm(unit,gg,aa,cc,ww,alpha)
            if ci["status"]=="OK":ci["estimate"]=dlt;ci["ci_lower"]=dlt-ci["critical_value"]*ci["se"];ci["ci_upper"]=dlt+ci["critical_value"]*ci["se"]
            return ci
        strat=stratified(apc,aps)
        full_core_arch_w=np.asarray([1/(core.architecture.value_counts()[a]*core.architecture.nunique()) for a in core.architecture])
        full_seen_arch_w=np.asarray([1/(seen.architecture.value_counts()[a]*seen.architecture.nunique()) for a in seen.architecture])
        overlap_core=wc>0
        overlap_core_df=core.loc[overlap_core].reset_index(drop=True)
        overlap_core_ap=apc[overlap_core]
        overlap_core_arch_w=np.asarray([1/(overlap_core_df.architecture.value_counts()[a]*overlap_core_df.architecture.nunique()) for a in overlap_core_df.architecture])
        overlap_seen_arch_w=full_seen_arch_w
        arch_full_ci=interval_delta(ap,core,seen,full_core_arch_w,full_seen_arch_w)
        arch_overlap_ci=interval_delta(np.r_[overlap_core_ap,aps],overlap_core_df,seen,
                                       overlap_core_arch_w,overlap_seen_arch_w)
        shared_ap=[];shared_dfs=[];shared_ws=[]
        for yy,pp,df,wg in [(yc,pc,core,wc),(ys,ps,seen,ws)]:
            ym=yy[:,shared_ix];pm=pp[:,shared_ix];eligible=ym.sum(axis=1)>0
            vals=np.asarray([average_precision_score(ym[i],pm[i]) if eligible[i] else np.nan for i in range(len(yy))])
            shared_ap.append(vals[eligible]);shared_dfs.append(df.loc[eligible].reset_index(drop=True));shared_ws.append(wg[eligible])
        shared_ci=interval_delta(np.r_[shared_ap[0],shared_ap[1]],shared_dfs[0],shared_dfs[1],shared_ws[0],shared_ws[1])
        shared_rows.append({"model":name,"core_units":len(shared_ap[0]),"seen_units":len(shared_ap[1]),
                            "shared_187_weighted_gap":shared_ci.get("estimate"),"ci_lower":shared_ci.get("ci_lower"),
                            "ci_upper":shared_ci.get("ci_upper"),"status":shared_ci["status"]})
        row={"model":name,"core_406_AP":float(apc.mean()),"core_404_overlap_AP":float(np.average(apc,weights=wc)),
             "seen_466_AP":float(aps.mean()),"unadjusted_gap_seen_minus_core":raw["estimate"],
             "overlap_weighted_gap":wgap["estimate"],"overlap_CI_lower":wgap.get("ci_lower"),"overlap_CI_upper":wgap.get("ci_upper"),
             "stratum_standardized_gap":strat["estimate"],"stratum_CI_lower":strat.get("ci_lower"),"stratum_CI_upper":strat.get("ci_upper"),
             "architecture_macro_full_gap":arch_full_ci.get("estimate"),"architecture_macro_full_CI_lower":arch_full_ci.get("ci_lower"),
             "architecture_macro_full_CI_upper":arch_full_ci.get("ci_upper"),
             "architecture_macro_overlap_gap":arch_overlap_ci.get("estimate"),"architecture_macro_overlap_CI_lower":arch_overlap_ci.get("ci_lower"),
             "architecture_macro_overlap_CI_upper":arch_overlap_ci.get("ci_upper"),
             "raw_CI_lower":raw.get("ci_lower"),"raw_CI_upper":raw.get("ci_upper")}
        outrows.append(row)
        REPORT.mkdir(exist_ok=True,parents=True)
        # Per-label results use the same saved probabilities, never adjust K post hoc.
        labelrows=[];K=k_labels()
        for j,term in enumerate(K):
            labelrows.append({"model":name,"go_id":term,"core_positives":int(yc[:,j].sum()),"seen_positives":int(ys[:,j].sum()),
                              "core_AP":float(average_precision_score(yc[:,j],pc[:,j])) if yc[:,j].sum() else None,
                              "seen_AP":float(average_precision_score(ys[:,j],ps[:,j])) if ys[:,j].sum() else None,
                              "included_macro_secondary":bool(yc[:,j].sum()>=10 and ys[:,j].sum()>=10)})
        pd.DataFrame(labelrows).to_csv(REPORT/f"{name}_per_label_AP.csv",index=False)
    pd.DataFrame(outrows).to_csv(REPORT/"primary_contrasts.csv",index=False)
    pd.DataFrame(shared_rows).to_csv(REPORT/"shared_label_analysis.csv",index=False)

    # Paired model contrasts and frozen cluster intervals.
    pairrows=[]
    for model in models[1:]:
        dc=all_ap[model][:len(core)]-all_ap["P0_label_prior"][:len(core)]
        ds=all_ap[model][len(core):]-all_ap["P0_label_prior"][len(core):]
        mc=float(np.average(dc,weights=wc));ms=float(np.average(ds,weights=ws));m=ms-mc
        centered=np.r_[dc-mc,-(ds-ms)]
        weights_norm=np.r_[wc/wc.sum(),ws/ws.sum()]
        ci=cgm(centered,np.r_[np.zeros(len(core)),np.ones(len(seen))],
               np.r_[core.architecture,seen.architecture],
               np.r_[core.low_identity_component,seen.low_identity_component],weights_norm)
        if ci["status"]=="OK":ci["estimate"]=m;ci["ci_lower"]=m-ci["critical_value"]*ci["se"];ci["ci_upper"]=m+ci["critical_value"]*ci["se"]
        pairrows.append({"contrast":f"({model} seen-core gap) minus (P0 seen-core gap)",**ci})
    for m1,m2 in [("M1_Pfam_bag","M2_Pfam_bag_order"),("M3_ESM2_8M","M1_Pfam_bag"),("M3_ESM2_8M","M2_Pfam_bag_order")]:
        delta=all_ap[m1]-all_ap[m2];mean=float(np.average(delta[len(core):],weights=ws)-np.average(delta[:len(core)],weights=wc))
        centered=np.r_[delta[:len(core)]-np.average(delta[:len(core)],weights=wc),-(delta[len(core):]-np.average(delta[len(core):],weights=ws))]
        ci=cgm(centered,np.r_[np.zeros(len(core)),np.ones(len(seen))],np.r_[core.architecture,seen.architecture],np.r_[core.low_identity_component,seen.low_identity_component],np.r_[wc/wc.sum(),ws/ws.sum()])
        if ci["status"]=="OK":ci["estimate"]=mean;ci["ci_lower"]=mean-ci["critical_value"]*ci["se"];ci["ci_upper"]=mean+ci["critical_value"]*ci["se"]
        pairrows.append({"contrast":f"{m1} minus {m2}",**ci})
    pd.DataFrame(pairrows).to_csv(REPORT/"cluster_CI.csv",index=False)

    # Frozen primary-deficit corroboration uses a stricter 97.5% interval for the
    # two predeclared domain baselines; this avoids choosing whichever looks best.
    for name in ["M1_Pfam_bag", "M2_Pfam_bag_order"]:
        dc=np.load(RESULT/f"scores/{name}/core_sdua.npz",allow_pickle=False)
        ds=np.load(RESULT/f"scores/{name}/seen_reference.npz",allow_pickle=False)
        yc,ys,pc,ps=dc["y"],ds["y"],dc["pred"],ds["pred"]
        apc=np.asarray([average_precision_score(yc[i],pc[i]) for i in range(len(yc))])
        aps=np.asarray([average_precision_score(ys[i],ps[i]) for i in range(len(ys))])
        ci=interval_delta(np.r_[apc,aps],core,seen,wc,ws,alpha=.025)
        pairrows.append({"contrast":name+" primary deficit corroboration",**ci})
    pd.DataFrame(pairrows).to_csv(REPORT/"cluster_CI.csv",index=False)

    # Primary-versus-prior skill contrast for M3, with a paired unit-level AP difference.
    skill=all_ap["M3_ESM2_8M"]-all_ap["P0_label_prior"]
    dskill=float(np.average(skill[len(core):],weights=ws)-np.average(skill[:len(core)],weights=wc))
    mc=float(np.average(skill[:len(core)],weights=wc));ms=float(np.average(skill[len(core):],weights=ws))
    cent=np.r_[skill[:len(core)]-mc,-(skill[len(core):]-ms)]
    skillci=cgm(cent,np.r_[np.zeros(len(core)),np.ones(len(seen))],np.r_[core.architecture,seen.architecture],
                np.r_[core.low_identity_component,seen.low_identity_component],np.r_[wc/wc.sum(),ws/ws.sum()])
    if skillci["status"]=="OK":skillci["estimate"]=dskill;skillci["ci_lower"]=dskill-skillci["critical_value"]*skillci["se"];skillci["ci_upper"]=dskill+skillci["critical_value"]*skillci["se"]

    # Per-protein AP and fixed thresholds, label coverages, architecture summaries and top-10 deletions.
    mrows=[];stress=[]
    for name in models:
        ap=all_ap[name];nc=len(core);dc,ds=core.copy(),seen.copy();wcore,wseen=wc.copy(),ws.copy()
        for group_name,df,aps in [("core_sdua",dc,ap[:nc]),("seen_reference",ds,ap[nc:])]:
            for architecture,idxs in df.groupby("architecture").groups.items():
                ix=np.asarray(list(idxs),int)
                mrows.append({"model":name,"group":group_name,"architecture":architecture,"n":len(ix),"mean_AP":float(aps[ix].mean())})
        # Fixed top-10 from the pre-result manifest; remove one architecture and renormalize frozen remaining weights.
        top=pd.read_csv(FREEZE/"dominant_architectures.csv")
        for r in top[top.group=="core_sdua"].itertuples(index=False):
            keep=dc.architecture.to_numpy()!=r.architecture
            if not np.any(keep):continue
            w=wc[keep];gap=weighted_gap(ap[:nc][keep],ap[nc:],w,ws)
            remains=dc.loc[keep].reset_index(drop=True);values=ap[:nc][keep]
            archm=values.groupby(remains.architecture).mean() if isinstance(values,pd.Series) else pd.Series(values).groupby(remains.architecture).mean()
            full_seen_macro=pd.Series(ap[nc:]).groupby(ds.architecture).mean().mean()
            stress.append({"model":name,"deleted_group":"core_sdua","deleted_architecture":r.architecture,"n_deleted":int((~keep).sum()),"weighted_gap_after_deletion":gap,
                           "full_architecture_macro_gap_after_deletion":float(full_seen_macro-archm.mean())})
        for r in top[top.group=="seen_reference"].itertuples(index=False):
            keep=ds.architecture.to_numpy()!=r.architecture
            if not np.any(keep):continue
            w=ws[keep];gap=weighted_gap(ap[:nc],ap[nc:][keep],wc,w)
            remains=ds.loc[keep].reset_index(drop=True);values=pd.Series(ap[nc:][keep]).groupby(remains.architecture).mean()
            full_core_macro=pd.Series(ap[:nc]).groupby(dc.architecture).mean().mean()
            stress.append({"model":name,"deleted_group":"seen_reference","deleted_architecture":r.architecture,"n_deleted":int((~keep).sum()),"weighted_gap_after_deletion":gap,
                           "full_architecture_macro_gap_after_deletion":float(values.mean()-full_core_macro)})
    pd.DataFrame(mrows).to_csv(REPORT/"architecture_AP.csv",index=False)
    pd.DataFrame(stress).to_csv(REPORT/"architecture_stress.csv",index=False)
    boot=[]
    for name in models:
        ap=all_ap[name]
        boot.append({"model":name,**bootstrap_delta(ap,core,seen,wc,ws,"architecture")})
        boot.append({"model":name,**bootstrap_delta(ap,core,seen,wc,ws,"sequence_component")})
    pd.DataFrame(boot).to_csv(REPORT/"oneway_cluster_bootstrap.csv",index=False)
    rowmap={r["model"]:r for r in outrows}
    corroboration=[]
    ci_table=pd.read_csv(REPORT/"cluster_CI.csv")
    for name in ["M1_Pfam_bag","M2_Pfam_bag_order"]:
        r=rowmap[name]
        corroboration.append(r["overlap_weighted_gap"]>=.03 and
                             float(r["overlap_CI_lower"])>0 if pd.notna(r["overlap_CI_lower"]) else False)
    m3=rowmap["M3_ESM2_8M"]
    delta=m3["overlap_weighted_gap"];lo=m3["overlap_CI_lower"];hi=m3["overlap_CI_upper"]
    primary_signal=(delta>=.03 and lo is not None and lo>0 and hi is not None and
                    ((hi-lo)/2<=.03 or lo>=.03))
    prior_consistency=skillci.get("status")=="OK" and skillci.get("ci_lower",-1)>0
    shared_m3=next(r for r in shared_rows if r["model"]=="M3_ESM2_8M")
    consistency=(m3["unadjusted_gap_seen_minus_core"]>0 and m3["stratum_standardized_gap"]>0 and
                 shared_m3["shared_187_weighted_gap"] is not None and shared_m3["shared_187_weighted_gap"]>0 and
                 prior_consistency)
    stress_m3=[r for r in stress if r["model"]=="M3_ESM2_8M"]
    architecture_robust=(m3["architecture_macro_full_gap"]>0 and m3["architecture_macro_overlap_gap"]>0 and
                         bool(stress_m3) and all(r["weighted_gap_after_deletion"]>0 and
                         r["full_architecture_macro_gap_after_deletion"]>0 for r in stress_m3) and
                         any(rowmap[n]["architecture_macro_full_gap"]>0 for n,ok in
                             zip(["M1_Pfam_bag","M2_Pfam_bag_order"],corroboration) if ok))
    boot_m3=[r for r in boot if r["model"]=="M3_ESM2_8M"]
    bootstrap_stable=all(r["fraction_nonpositive"] is not None and r["fraction_nonpositive"]<=.05 for r in boot_m3)
    ci_valid=all(m3.get(k) is not None for k in
                 ["overlap_CI_lower","overlap_CI_upper","stratum_CI_lower","stratum_CI_upper",
                  "architecture_macro_full_CI_lower","architecture_macro_full_CI_upper"])
    validation_gate=json.loads((REPORT/"validation_skill_gate.json").read_text())
    cpu_manifest=json.loads((REPORT/"cpu_baselines_manifest.json").read_text())
    heads_converged=all(v.get("nonconverged_label_count",0)==0 for v in cpu_manifest["models"].values())
    go=(validation_gate.get("PASS",False) and heads_converged and primary_signal and any(corroboration)
        and consistency and architecture_robust and bootstrap_stable and ci_valid)
    no_signal_all=True
    for name in ["M1_Pfam_bag","M2_Pfam_bag_order","M3_ESM2_8M"]:
        r=rowmap[name];upper=r.get("overlap_CI_upper")
        if not (r["overlap_weighted_gap"]<.01 and upper is not None and upper<.03):no_signal_all=False
    if not validation_gate.get("PASS",False):
        status="PERFORMANCE_YELLOW";reason="validation ESM-versus-prior skill gate not established"
    elif go:
        status="PERFORMANCE_GO";reason="all frozen signal, adjustment, label-prior, architecture and cluster-stability conditions passed"
    elif no_signal_all:
        status="PERFORMANCE_NO_GO";reason="all three learned model gaps are near zero and exclude the frozen meaningful gap"
    else:
        status="PERFORMANCE_YELLOW";reason="at least one frozen gate remains unresolved or inconsistent; no rescue tuning permitted"
    summary={"status":status,"reason":reason,"frozen_gate_conditions":{
             "validation_skill":bool(validation_gate.get("PASS",False)),"heads_converged":bool(heads_converged),
             "M3_primary_signal":bool(primary_signal),"B_or_C_corroboration":bool(any(corroboration)),
             "raw_stratum_shared_label_and_prior_consistency":bool(consistency),
             "architecture_macro_and_top10_stability":bool(architecture_robust),
             "oneway_bootstrap_stability":bool(bootstrap_stable),"valid_two_way_intervals":bool(ci_valid)},
             "models":outrows,"M3_primary_skill_minus_P0":skillci,"architecture_stress":stress,
             "one_way_bootstrap":boot,
             "claim":"Measured-covariate-adjusted observational association in the frozen empirical overlap population; not causality or proof of domain-function mastery.",
             "created_utc":datetime.now(timezone.utc).isoformat()}
    (REPORT/"performance_gate.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    lines=["# SDUA Performance Gate","",f"Final status: {status}","",f"Decision reason: {reason}","",
           "Primary estimand: fixed overlap-weighted seen minus core protein-mean AP; a positive gap means lower AP on core SDUA.","",
           "## Frozen gate conditions","","| Condition | Status |","|---|---|"]
    for k,v in summary["frozen_gate_conditions"].items():lines.append(f"| {k} | {'PASS' if v else 'NOT_PASS'} |")
    lines += ["","## Model results","","| Model | Core AP (406) | Seen AP (466) | Weighted gap | Two-way 95% CI | Stratified gap | Architecture-macro gap |","|---|---:|---:|---:|---:|---:|---:|"]
    fmt=lambda x: f"{float(x):.4f}" if x is not None and pd.notna(x) else "NA"
    for r in outrows:
        ci=f"[{fmt(r['overlap_CI_lower'])}, {fmt(r['overlap_CI_upper'])}]" if r["overlap_CI_lower"] is not None else "INCONCLUSIVE_VARIANCE"
        lines.append(f"| {r['model']} | {fmt(r['core_406_AP'])} | {fmt(r['seen_466_AP'])} | {fmt(r['overlap_weighted_gap'])} | {ci} | {fmt(r['stratum_standardized_gap'])} | {fmt(r['architecture_macro_full_gap'])} |")
    lines += ["","## Claim boundary","",summary["claim"],"","No causal, component-mastery, or learned-function recombination conclusion is licensed by this gate.",""]
    (REPORT/"performance_gate_report.md").write_text("\n".join(lines))
    verify=json.loads((REPORT/"performance_gate_verify.json").read_text())
    esm_manifest=json.loads((REPORT/"esm_embedding_manifest.json").read_text())
    plm_manifest=json.loads((REPORT/"plm_head_manifest.json").read_text())
    runmanifest={"protocol":"PERFORMANCE_GATE_V1","status":status,"created_utc":summary["created_utc"],
                 "environment":verify["environment"],"ESM_embedding_manifest":esm_manifest,
                 "CPU_baselines":cpu_manifest,"PLM_head":plm_manifest,
                 "input_manifest_sha256":sha(FREEZE/"input_manifest.json"),
                 "test_score_sha256":{f"{m}/{g}":sha(RESULT/f"scores/{m}/{g}.npz") for m in models for g in ["core_sdua","seen_reference"]}}
    (REPORT/"run_manifest.json").write_text(json.dumps(runmanifest,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"stage":"EVALUATION_COMPLETE","status":status,"reason":reason,
                      "conditions":summary["frozen_gate_conditions"],"contrasts":outrows},ensure_ascii=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["cpu-baselines","benchmark-esm","embed","plm-head","predict-test","evaluate"]);a=ap.parse_args()
    if a.stage=="cpu-baselines":cpu_baselines()
    elif a.stage=="benchmark-esm":embed_esm(benchmark_only=True)
    elif a.stage=="embed":embed_esm()
    elif a.stage=="plm-head":plm_head()
    elif a.stage=="predict-test":predict_test()
    elif a.stage=="evaluate":evaluate()

if __name__=="__main__":main()
