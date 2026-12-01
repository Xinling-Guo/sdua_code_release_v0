#!/usr/bin/env python3
"""Execute the bounded ECOD H-group robustness replication specification."""
from __future__ import annotations
import hashlib, json, re, sys, time, warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_performance_gate import cgm, fit_head, y_matrix

FREEZE = ROOT / "plan/performance_gate_v1"
OUT = ROOT / "reports/ecod_replication"
RES = ROOT / "results/ecod_replication"
OUT.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
K = (FREEZE / "GO_vocabulary_K.txt").read_text().splitlines()
GROUP_FILES = {
    "train": "supervised_train_units.csv",
    "validation": "supervised_validation_units.csv",
    "core_sdua": "core_sdua_test_units.csv",
    "seen_reference": "seen_reference_test_units.csv",
}
SCORE_MODELS = {
    "M3_ESM2_8M": "M3_ESM2_8M",
}

def sha(p: Path) -> str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""): h.update(b)
    return h.hexdigest()

def parse_ranges(s):
    out=[]
    for x in str(s).split(","):
        m=re.fullmatch(r"\s*(\d+)\s*[-:]\s*(\d+)\s*",x)
        if not m:return None
        a,b=map(int,m.groups())
        if a<1 or b<a:return None
        out.append((a,b))
    return out or None

def overlaps(a,b):
    return any(max(x1,y1)<=min(x2,y2) for x1,x2 in a for y1,y2 in b)

def build_reconstructed_architectures(instances, accessions):
    sub=instances[instances.accession.isin(accessions)].copy()
    rows=[]
    for accession,g in sub.groupby("accession",sort=False):
        good=g[(g.coordinate_valid=="True") & g.h_group.ne("")].copy()
        if len(good)==0: continue
        good["segments"] = good["range"].map(parse_ranges)
        if good.segments.isna().any(): continue
        good["first"] = good.segments.map(lambda x:min(a for a,b in x))
        good["last"] = good.segments.map(lambda x:max(b for a,b in x))
        good=good.sort_values(["first","last","domain_id"],kind="stable")
        segs=good.segments.tolist(); n_overlap=sum(overlaps(segs[i],segs[j]) for i in range(len(segs)) for j in range(i+1,len(segs)))
        rows.append({"accession":accession,"h_architecture":"|".join(good.h_group),
                     "t_architecture":"|".join(good.t_group),"domain_count":len(good),
                     "has_overlap_conflict":bool(n_overlap),"overlap_pairs":int(n_overlap),
                     "judge_counts":";".join(f"{k}:{v}" for k,v in sorted(good.judge.value_counts().items()))})
    return pd.DataFrame(rows)

def fams(architecture): return [x for x in str(architecture).split("|") if x]

def make_dicts(df, ordered):
    out=[]
    for arch in df.ecod_architecture.fillna(""):
        hs=fams(arch); c=Counter(hs); x={f"U:{h}":float(n) for h,n in c.items()}
        if ordered and hs:
            x[f"START:{hs[0]}"]=1.; x[f"END:{hs[-1]}"]=1.
            for a,b in zip(hs,hs[1:]):
                key=f"BG:{a}>{b}";x[key]=x.get(key,0.)+1.
        out.append(x)
    return out

def ess(w):
    w=np.asarray(w,float);w=w[np.isfinite(w)&(w>0)]
    return float(w.sum()**2/(w@w)) if len(w) else 0.

def concentration(s):
    v=pd.Series(s,dtype="string").value_counts();n=int(v.sum())
    return {"unique":int(len(v)),"largest_n":int(v.iloc[0]) if n else 0,
            "largest_share":float(v.iloc[0]/n) if n else None,
            "top10_n":int(v.iloc[:10].sum()) if n else 0,
            "top10_share":float(v.iloc[:10].sum()/n) if n else None}

def cgm_gap(apc,aps,dc,ds,wc,ws):
    mc=float(np.average(apc,weights=wc));ms=float(np.average(aps,weights=ws));gap=ms-mc
    values=np.r_[apc-mc, -(aps-ms)]
    weights=np.r_[wc/wc.sum(),ws/ws.sum()]
    group=np.r_[np.zeros(len(dc),int),np.ones(len(ds),int)]
    fit=cgm(values,group,np.r_[dc.ecod_architecture,ds.ecod_architecture],
            np.r_[dc.low_identity_component,ds.low_identity_component],weights,.05)
    if fit.get("status")=="OK":
        fit["estimate"]=gap;fit["ci_lower"]=gap-fit["critical_value"]*fit["se"];fit["ci_upper"]=gap+fit["critical_value"]*fit["se"]
    return gap,fit,mc,ms

def ap_rows(y,p):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray([average_precision_score(yi,pi) for yi,pi in zip(y,p)],float)

def safe(obj):
    if isinstance(obj,dict): return {str(k):safe(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)): return [safe(x) for x in obj]
    if isinstance(obj,(np.integer,)): return int(obj)
    if isinstance(obj,(np.floating,float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj,(np.bool_,)): return bool(obj)
    return obj

def main():
    log=[]; input_hashes={}; started=datetime.now(timezone.utc).isoformat()
    def record(rel):
        p=ROOT/rel
        if not p.is_file(): raise RuntimeError(f"HOLD_INPUT missing {rel}")
        input_hashes[rel]=sha(p);return p
    try:
        inmanifest=json.loads(record("plan/performance_gate_v1/input_manifest.json").read_text())
        runmanifest=json.loads(record("reports/performance_gate/run_manifest.json").read_text())
        gate=json.loads(record("reports/performance_gate/performance_gate.json").read_text())
        if gate.get("status")!="PERFORMANCE_YELLOW": raise RuntimeError("HOLD_INPUT historical gate status changed")
        ecod_manifest=json.loads(record("reports/full_scale/ecod_swissprot_dataset_manifest.json").read_text())
        source=record("data/raw/full_scale/ecod_swissprot_zenodo_16856663/swissprot_dpam_domains.csv")
        units={}
        for group,fn in GROUP_FILES.items():
            rel=f"plan/performance_gate_v1/{fn}";p=record(rel)
            expected=inmanifest.get("outputs_sha256",{}).get(rel)
            if expected!=input_hashes[rel]: raise RuntimeError(f"HOLD_INPUT frozen hash mismatch {rel}")
            units[group]=pd.read_csv(p,dtype=str).fillna("")
        wp=record("plan/performance_gate_v1/fixed_overlap_weights.csv")
        if inmanifest.get("outputs_sha256",{}).get("plan/performance_gate_v1/fixed_overlap_weights.csv")!=input_hashes["plan/performance_gate_v1/fixed_overlap_weights.csv"]:
            raise RuntimeError("HOLD_INPUT fixed weights hash mismatch")
        kpath=record("plan/performance_gate_v1/GO_vocabulary_K.txt")
        if inmanifest.get("outputs_sha256",{}).get("plan/performance_gate_v1/GO_vocabulary_K.txt")!=input_hashes["plan/performance_gate_v1/GO_vocabulary_K.txt"] or len(K)!=371:
            raise RuntimeError("HOLD_INPUT K hash/size mismatch")
        archpath=record("data/processed/full_scale/ecod_swissprot_dpam_architectures.tsv.gz")
        instpath=record("data/processed/full_scale/ecod_swissprot_dpam_domain_instances.tsv.gz")
        rawmeta=next(x for x in ecod_manifest["files"] if x["path"].endswith("swissprot_dpam_domains.csv"))
        if rawmeta["local_sha256"]!=input_hashes[str(source.relative_to(ROOT))]: raise RuntimeError("HOLD_INPUT official ECOD source SHA256 mismatch")
        if len(units["train"])!=17839 or len(units["validation"])!=3123 or len(units["core_sdua"])!=406 or len(units["seen_reference"])!=466:
            raise RuntimeError("HOLD_INPUT frozen unit counts differ")
        allunits=pd.concat([units[g].assign(_split=g) for g in GROUP_FILES],ignore_index=True)
        if allunits.accession.duplicated().any() or allunits.sequence_sha256.duplicated().any():
            raise RuntimeError("HOLD_INPUT accession/sequence unit duplicated across frozen splits")
        component_sets={g:set(units[g].low_identity_component) for g in GROUP_FILES}
        for ga,gb in [("train","validation"),("train","core_sdua"),("train","seen_reference"),("validation","core_sdua"),("validation","seen_reference")]:
            if component_sets[ga] & component_sets[gb]: raise RuntimeError(f"HOLD_INPUT low-ID component crosses frozen splits: {ga}/{gb}")

        # Rebuild H architecture from the already downloaded, verified domain-instance table.
        inst=pd.read_csv(instpath,sep="\t",dtype=str).fillna("")
        fixed_acc=set(allunits.accession)
        reconstructed=build_reconstructed_architectures(inst,fixed_acc)
        pre=pd.read_csv(archpath,sep="\t",dtype={"accession":str}).fillna("")
        pre=pre[pre.accession.isin(fixed_acc)]
        joined=pre.merge(reconstructed,on="accession",how="outer",suffixes=("_saved","_rebuilt"),indicator=True)
        validboth=joined._merge.eq("both")
        if not validboth.all() or (joined.loc[validboth,"h_architecture_saved"]!=joined.loc[validboth,"h_architecture_rebuilt"]).any() or (joined.loc[validboth,"domain_count_saved"].astype(int)!=joined.loc[validboth,"domain_count_rebuilt"].astype(int)).any() or (joined.loc[validboth,"has_overlap_conflict_saved"].astype(str).str.lower()!=joined.loc[validboth,"has_overlap_conflict_rebuilt"].astype(str).str.lower()).any():
            bad=joined.loc[~validboth | (joined.h_architecture_saved!=joined.h_architecture_rebuilt),"accession"].head(10).tolist()
            raise RuntimeError(f"HOLD_SEMANTICS reconstructed ECOD H architecture differs from frozen processed table; examples={bad}")
        ecmap=reconstructed.set_index("accession").to_dict("index")
        for group,df in units.items():
            df["ecod_architecture"]=[ecmap.get(a,{}).get("h_architecture","") for a in df.accession]
            df["ecod_domain_count"]=[int(ecmap.get(a,{}).get("domain_count",0)) for a in df.accession]
            df["ecod_overlap_conflict"]=[bool(ecmap.get(a,{}).get("has_overlap_conflict",False)) for a in df.accession]
            df["ecod_valid"]=[bool(ecmap.get(a,{})) for a in df.accession]
            df["ecod_clean"]=[bool(ecmap.get(a,{})) and not x for a,x in zip(df.accession,df.ecod_overlap_conflict)]
            df["ecod_status"]=["CLEAN" if c else ("OVERLAP_CONFLICT" if v else "NO_VALID_ECOD_ARCHITECTURE") for c,v in zip(df.ecod_clean,df.ecod_valid)]
        # Train-only H-group exposure and exact architecture support.
        train=units["train"]; val=units["validation"]
        occ=Counter();contexts=defaultdict(set);train_arch=Counter();val_arch=Counter()
        for row in train.itertuples(index=False):
            if row.ecod_clean:
                train_arch[row.ecod_architecture]+=1
                for h in set(fams(row.ecod_architecture)):
                    occ[h]+=1;contexts[h].add(row.ecod_architecture)
        for row in val.itertuples(index=False):
            if row.ecod_clean: val_arch[row.ecod_architecture]+=1
        val_arch_set=set(val_arch)

        def classify(df,group):
            rows=[]
            for r in df.itertuples(index=False):
                a=r.ecod_architecture;hs=fams(a);clean=bool(r.ecod_clean);nd=int(r.ecod_domain_count)
                comp_seen=bool(hs) and all(occ[h]>=1 for h in set(hs))
                unseen_train=bool(a) and train_arch[a]==0
                unseen_train_val=unseen_train and a not in val_arch_set
                seen_train=bool(a) and train_arch[a]>=1
                baseok=clean and 2<=nd<=6
                if group=="core_sdua": logical=baseok and comp_seen and unseen_train_val
                else: logical=baseok and seen_train
                eligible=logical and int(r.K_count)>0
                rows.append({"accession":r.accession,"sequence_sha256":r.sequence_sha256,"original_group":group,
                             "ecod_status":r.ecod_status,"ecod_architecture":a,"ecod_domain_count":nd,
                             "clean_2_6":baseok,"all_components_seen_train":comp_seen,
                             "architecture_seen_train":seen_train,"architecture_unseen_train":unseen_train,
                             "architecture_unseen_train_and_validation":unseen_train_val,
                             "logical_ecod_sdua_or_seen":logical,"go_evaluable":eligible,
                             "exclusion_reason":"" if logical else ("NO_VALID_ARCHITECTURE" if not r.ecod_valid else "OVERLAP_CONFLICT" if r.ecod_overlap_conflict else "DOMAIN_COUNT_OUTSIDE_2_6" if clean and not 2<=nd<=6 else "COMPONENT_UNSEEN_IN_TRAIN" if group=="core_sdua" and not comp_seen else "ARCHITECTURE_SEEN_IN_TRAIN" if group=="core_sdua" and not unseen_train else "ARCHITECTURE_APPEARS_IN_VALIDATION" if group=="core_sdua" and not unseen_train_val else "ARCHITECTURE_UNSEEN_IN_TRAIN" if group=="seen_reference" and not seen_train else "OTHER")})
            return pd.DataFrame(rows)
        core_flags=classify(units["core_sdua"],"core_sdua");seen_flags=classify(units["seen_reference"],"seen_reference")
        flags=pd.concat([core_flags,seen_flags],ignore_index=True)
        # Existing comparison weights and frozen stratum metadata; no refit.
        weights=pd.read_csv(wp)
        weightmap=weights.set_index(["group","accession"])["overlap_weight"]
        strata=pd.read_csv(record("reports/full_scale/core_sdua_common_support.csv"),dtype=str).fillna("")
        stratum_map=strata.set_index("accession").stratum.to_dict()
        flags["overlap_weight"]=[float(weightmap.loc[(g,a)]) for g,a in zip(flags.original_group,flags.accession)]
        flags["fixed_stratum"]=flags.accession.map(stratum_map)
        if flags.fixed_stratum.isna().any(): raise RuntimeError("HOLD_INPUT missing fixed stratum mapping")
        flags["concordant_replication_member"]=flags.logical_ecod_sdua_or_seen.astype(bool)
        flags.to_csv(OUT/"cohort_manifest.csv",index=False)
        cohort={g:units[g].merge(flags[flags.original_group.eq(g)],on=["accession","sequence_sha256"],suffixes=("","_flag")) for g in ["core_sdua","seen_reference"]}
        cohort={g:d[d.concordant_replication_member].copy().reset_index(drop=True) for g,d in cohort.items()}
        core=cohort["core_sdua"];seen=cohort["seen_reference"]
        # Mandatory invariants on primary ECOD novelty and its seen reference.
        if len(core) and (core.architecture_seen_train.astype(bool).any() or not core.architecture_unseen_train_and_validation.astype(bool).all() or not core.all_components_seen_train.astype(bool).all()):
            raise RuntimeError("HOLD_SEMANTICS ECOD SDUA invariant failure")
        if len(seen) and not seen.architecture_seen_train.astype(bool).all(): raise RuntimeError("HOLD_SEMANTICS ECOD seen architecture invariant failure")
        common=set(core.fixed_stratum)&set(seen.fixed_stratum)
        coverage=[]
        for g,df in units.items():
            clean=df.ecod_clean.astype(bool);md=clean & (df.ecod_domain_count.astype(int)>=2)
            coverage.append({"split_group":g,"frozen_units":len(df),"with_valid_h_architecture":int(df.ecod_valid.sum()),"valid_architecture_coverage":float(df.ecod_valid.mean()),"clean_no_overlap":int(clean.sum()),"clean_multidomain":int(md.sum()),"unique_clean_architectures":int(df.loc[clean,"ecod_architecture"].nunique()),"ecod_missing_or_invalid":int((~df.ecod_valid).sum()),"overlap_conflict":int(df.ecod_overlap_conflict.sum())})
        for g,raw,flags_g in [("core_sdua",units["core_sdua"],core_flags),("seen_reference",units["seen_reference"],seen_flags)]:
            base=raw[raw.ecod_clean.astype(bool)&raw.ecod_domain_count.astype(int).between(2,6)]
            archset=set(base.ecod_architecture)
            replication=core if g=="core_sdua" else seen
            coverage.append({"split_group":g+"_replication", "frozen_units":len(raw),"valid_architecture_coverage":float(raw.ecod_valid.mean()),"with_valid_h_architecture":int(raw.ecod_valid.sum()),"clean_no_overlap":int(raw.ecod_clean.sum()),"clean_multidomain_2_6":int(len(base)),"eligible_architectures_2_6":len(archset),"eligible_architectures_seen_train":sum(a in train_arch for a in archset),"eligible_architectures_seen_validation":sum(a in val_arch_set for a in archset),"eligible_architectures_unseen_train_validation":sum(a not in train_arch and a not in val_arch_set for a in archset),"logical_candidates":int(flags_g.logical_ecod_sdua_or_seen.sum()),"go_evaluable_candidates":int(flags_g.go_evaluable.sum()),"replication_members":int(len(replication)),"unique_logical_architectures":int(flags_g.loc[flags_g.logical_ecod_sdua_or_seen,"ecod_architecture"].nunique()),"unique_replication_architectures":int(replication.ecod_architecture.nunique())})
        pd.DataFrame(coverage).to_csv(OUT/"coverage_counts.csv",index=False)

        # Fit exactly E1/E2 on the fixed train pool; missing ECOD architectures yield empty rows.
        ytrain=y_matrix(train,K); yval=y_matrix(val,K)
        model_specs={"E1_ECOD_H_bag":False,"E2_ECOD_H_bag_order":True}
        model_outputs=[]; model_hashes={}; model_logs={}; model_predictions={}
        for name,ordered in model_specs.items():
            log.append(f"Fitting {name} on {len(train)} frozen train units")
            dicts=make_dicts(train,ordered); vec=DictVectorizer(sparse=True,dtype=np.float64)
            xtr=vec.fit_transform(dicts); tf=TfidfTransformer(norm=None,use_idf=True,smooth_idf=True,sublinear_tf=False)
            xtr=tf.fit_transform(xtr)
            val_dicts=make_dicts(val,ordered)
            known=set(vec.vocabulary_)
            oov_tokens=sum(1 for row in val_dicts for token in row if token not in known)
            val_all_tokens=sum(len(row) for row in val_dicts)
            xva=tf.transform(vec.transform(val_dicts))
            model,fitmeta=fit_head(xtr,ytrain)
            if fitmeta["nonconverged_label_count"]:
                model_logs[name]={"status":"HOLD_NONCONVERGENCE",**fitmeta,"features":int(xtr.shape[1])}
                raise RuntimeError(f"HOLD_MODEL {name} nonconverged labels={fitmeta['nonconverged_label_count']}")
            pval=model.predict_proba(xva); val_ap=ap_rows(yval,pval)
            dest=RES/name;dest.mkdir(parents=True,exist_ok=True)
            import joblib
            ck=dest/"head.joblib";joblib.dump({"vectorizer":vec,"tfidf":tf,"model":model,"ordered":ordered,"K":K},ck)
            model_hashes[name+"_head_sha256"]=sha(ck)
            split_preds={"validation":pval}
            for g in ["core_sdua","seen_reference"]:
                dt=units[g];xp=tf.transform(vec.transform(make_dicts(dt,ordered)));split_preds[g]=model.predict_proba(xp)
            model_predictions[name]=split_preds
            for g in ["validation","core_sdua","seen_reference"]:
                np.savez_compressed(dest/f"{g}.npz",pred=split_preds[g],accessions=units[g].accession.to_numpy(dtype=str),K=np.asarray(K))
            model_logs[name]={"status":"FIT_OK","ordered_features":ordered,"features":int(xtr.shape[1]),"nonzero_train_features":int(xtr.nnz),"validation_OOV_tokens":int(oov_tokens),"validation_all_feature_tokens":int(val_all_tokens),"validation_OOV_token_fraction":float(oov_tokens/val_all_tokens) if val_all_tokens else 0.,"validation_mean_protein_AP":float(val_ap.mean()),"validation_AP_median":float(np.median(val_ap)),**fitmeta}
            model_outputs.append((name,val_ap))

        # Reuse already saved M3 score predictions with strict unit/K checks.
        esm_pred={}
        for g,fn in [("core_sdua","core_sdua"),("seen_reference","seen_reference")]:
            p=record(f"results/performance_gate_v1/scores/M3_ESM2_8M/{fn}.npz")
            rel=f"M3_ESM2_8M/{fn}"
            if runmanifest.get("test_score_sha256",{}).get(rel)!=input_hashes[str(p.relative_to(ROOT))]: raise RuntimeError(f"HOLD_INPUT ESM hash mismatch {rel}")
            z=np.load(p,allow_pickle=False)
            if list(z["accessions"].astype(str))!=units[g].accession.astype(str).tolist() or list(z["K"].astype(str))!=K: raise RuntimeError(f"HOLD_INPUT ESM order mismatch {rel}")
            esm_pred[g]=z["pred"]

        # Evaluate both learned ECOD models and the optional existing ESM reference.
        models_to_eval={m:{"core_sdua":model_predictions[m]["core_sdua"],"seen_reference":model_predictions[m]["seen_reference"]} for m in model_specs}
        models_to_eval["M3_ESM2_8M_REUSED"]=esm_pred
        result_rows=[];eval_status="ESTIMABLE"
        for model,preds in models_to_eval.items():
            group_aps={}
            for g,df in [("core_sdua",core),("seen_reference",seen)]:
                # Cohort rows preserve original frozen test order via flags order.
                base=units[g].set_index("accession").loc[df.accession]
                idx=units[g].reset_index().set_index("accession").loc[df.accession,"index"].to_numpy(int)
                p=preds[g][idx]
                labels=y_matrix(df,K)
                ap=ap_rows(labels,p);group_aps[g]=ap
            dc,ds=core,seen
            wc=dc.overlap_weight.to_numpy(float);ws=ds.overlap_weight.to_numpy(float)
            pc=wc>0;ps=ws>0
            common=set(dc.loc[pc,"fixed_stratum"]) & set(ds.loc[ps,"fixed_stratum"])
            rawc=float(group_aps["core_sdua"].mean()) if len(dc) else None
            raws=float(group_aps["seen_reference"].mean()) if len(ds) else None
            if pc.any(): weightedc=float(np.average(group_aps["core_sdua"][pc],weights=wc[pc]))
            else: weightedc=None
            if ps.any(): weighteds=float(np.average(group_aps["seen_reference"][ps],weights=ws[ps]))
            else: weighteds=None
            reason="OK"; gap=None; ci={}
            if not pc.any() or not ps.any(): reason="NOT_ESTIMABLE_NO_POSITIVE_WEIGHT"
            elif not common: reason="NOT_ESTIMABLE_NO_SHARED_FIXED_STRATUM"
            elif any(df.loc[mask,"ecod_architecture"].nunique()<2 or df.loc[mask,"low_identity_component"].nunique()<2 for df,mask in [(dc,pc),(ds,ps)]): reason="NOT_ESTIMABLE_CLUSTER_COUNT"
            else:
                gap,ci,_,_=cgm_gap(group_aps["core_sdua"][pc],group_aps["seen_reference"][ps],dc.loc[pc],ds.loc[ps],wc[pc],ws[ps])
                if ci.get("status")!="OK": reason="NOT_ESTIMABLE_CGM_VARIANCE"
            if reason!="OK": eval_status="NOT_ESTIMABLE"
            for g,df,ap,w,raw,weighted in [("core_sdua",dc,group_aps["core_sdua"],wc,rawc,weightedc),("seen_reference",ds,group_aps["seen_reference"],ws,raws,weighteds)]:
                archc=concentration(df.ecod_architecture);compc=concentration(df.low_identity_component)
                result_rows.append({"model":model,"group":g,"proteins":len(df),"positive_weight_proteins":int((w>0).sum()),"architectures":int(df.ecod_architecture.nunique()),"components":int(df.low_identity_component.nunique()),"raw_mean_AP":raw,"weighted_AP":weighted,"weighted_ESS":ess(w),"largest_architecture_share":archc["largest_share"],"top10_architecture_share":archc["top10_share"],"largest_component_share":compc["largest_share"],"top10_component_share":compc["top10_share"],"shared_fixed_strata":len(common)})
            result_rows.append({"model":model,"group":"contrast","proteins":len(dc)+len(ds),"positive_weight_proteins":int(pc.sum()+ps.sum()),"weighted_seen_minus_sdua_gap":gap,"ci95_lower":ci.get("ci_lower") if reason=="OK" else None,"ci95_upper":ci.get("ci_upper") if reason=="OK" else None,"ci_status":reason,"core_ESS":ess(wc),"seen_ESS":ess(ws),"G_architecture":ci.get("G_arch"),"G_component":ci.get("G_component"),"shared_fixed_strata":len(common),"ci_se":ci.get("se"),"ci_df":ci.get("df")})
        result_df=pd.DataFrame(result_rows);result_df.to_csv(OUT/"model_results.csv",index=False)

        # Retain per-unit model predictions for exact reproducibility of this evaluation.
        for model,preds in model_predictions.items():
            dest=RES/model;dest.mkdir(parents=True,exist_ok=True)
            for group in ["core_sdua","seen_reference"]:
                np.savez_compressed(dest/f"{group}_test_predictions.npz",pred=preds[group],accessions=units[group].accession.to_numpy(dtype=str),K=np.asarray(K))

        # Determine the directional label only from the two required ECOD models.
        contrasts=result_df[(result_df.group=="contrast") & result_df.model.isin(model_specs)]
        if eval_status!="ESTIMABLE" or len(contrasts)!=2 or (contrasts.ci_status!="OK").any(): direction="ECOD_NOT_ESTIMABLE"
        else:
            gaps=contrasts.weighted_seen_minus_sdua_gap.astype(float).tolist()
            direction="ECOD_DIRECTIONALLY_REPLICATES" if all(x>0 for x in gaps) else "ECOD_DOES_NOT_REPLICATE" if all(x<=0 for x in gaps) else "ECOD_MIXED"
        summary={"status":"COMPLETED","ecod_direction":direction,"historical_performance_gate":"PERFORMANCE_YELLOW","historical_gate_modified":False,
                 "cohort_estimable":eval_status=="ESTIMABLE","train_units":len(train),"validation_units":len(val),"fixed_core_parent":len(units["core_sdua"]),"fixed_seen_parent":len(units["seen_reference"]),
                 "replication_core":len(core),"replication_seen":len(seen),"common_fixed_strata":len(common),"models":model_logs,"input_sha256":input_hashes,"head_sha256":model_hashes,
                 "counts":coverage,"concordant_member_counts":{"core_sdua":len(core),"seen_reference":len(seen)},"results":result_rows}
        (OUT/"summary.json").write_text(json.dumps(safe(summary),indent=2,allow_nan=False)+"\n")
        # Full run manifest hashes all actual inputs, model heads, predictions and reports.
        outputs={}
        for p in sorted(list(OUT.glob("*.csv"))+[OUT/"summary.json"]+list(RES.rglob("*.npz"))+list(RES.rglob("*.joblib"))):
            outputs[str(p.relative_to(ROOT))]=sha(p)
        manifest={"analysis":"ECOD_H_GROUP_ONTOLOGY_ROBUSTNESS","created_utc":datetime.now(timezone.utc).isoformat(),"spec":"plan/ecod_replication_spec.md","direction":direction,
                  "historical_gate":"PERFORMANCE_YELLOW","historical_gate_modified":False,"input_sha256":input_hashes,"output_sha256":outputs,"models":model_logs,"head_sha256":model_hashes,
                  "source_record":ecod_manifest.get("record"),"source_sha256":rawmeta.get("local_sha256"),"script_sha256":sha(Path(__file__).resolve()),"architecture_rebuild":"pass; segment-level reconstructed H architectures match saved architecture table for all fixed units with valid assignment","low_id_split_isolation":"pass; no component crosses train or validation into the test split; components may be shared by the two test groups","weights":"frozen original overlap weights; no refit or trim","ci":"frozen cgm, H architecture x low-ID sequence component, 95% t interval","random_seed":1729,"training_or_embedding_recomputed":"ECOD logistic heads only; ESM2 reused"}
        (OUT/"run_manifest.json").write_text(json.dumps(safe(manifest),indent=2,allow_nan=False)+"\n")
        # Concise human report with coverage and model-level core/seen AP and contrasts.
        lines=["# ECOD H-group Ontology Robustness Replication","",f"**Result: `{direction}`**. Historical `PERFORMANCE_YELLOW` is unchanged. This is an ontology robustness analysis in the concordant intersection of the original fixed test cohorts.","",
               "## Coverage and cohort counts","","| Split | Units | Valid H | Coverage | Clean | Clean multi / 2–6 | Eligible architectures: total/train/val/unseen both | Logical / evaluable | Replication units / architectures |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in coverage:
            coverage_val=r.get("valid_architecture_coverage")
            coverage_text=f"{coverage_val:.3f}" if coverage_val is not None else ""
            arch_text=(f"{r.get('eligible_architectures_2_6','')}/{r.get('eligible_architectures_seen_train','')}/{r.get('eligible_architectures_seen_validation','')}/{r.get('eligible_architectures_unseen_train_validation','')}" if "eligible_architectures_2_6" in r else "")
            logical_text=(f"{r.get('logical_candidates','')} / {r.get('go_evaluable_candidates','')}" if "logical_candidates" in r else "")
            repl_text=(f"{r.get('replication_members','')} / {r.get('unique_replication_architectures','')}" if "replication_members" in r else "")
            lines.append(f"| {r['split_group']} | {r.get('frozen_units','')} | {r.get('with_valid_h_architecture','')} | {coverage_text} | {r.get('clean_no_overlap','')} | {r.get('clean_multidomain_2_6',r.get('clean_multidomain',''))} | {arch_text} | {logical_text} | {repl_text} |")
        lines += ["","## Protein AP and primary contrasts","","| Model | Core AP raw / weighted | Seen AP raw / weighted | Seen−SDUA weighted gap | 95% two-way CI | ESS core / seen | Status |","|---|---:|---:|---:|---:|---:|---|"]
        for model in list(model_specs)+["M3_ESM2_8M_REUSED"]:
            cr=result_df[(result_df.model==model)&(result_df.group=="core_sdua")]
            sr=result_df[(result_df.model==model)&(result_df.group=="seen_reference")]
            tr=result_df[(result_df.model==model)&(result_df.group=="contrast")]
            if not len(cr) or not len(sr) or not len(tr): continue
            c,s,trow=cr.iloc[0],sr.iloc[0],tr.iloc[0]
            ci=f"[{trow.ci95_lower:.4f}, {trow.ci95_upper:.4f}]" if pd.notna(trow.ci95_lower) else "NOT_ESTIMABLE"
            fmt=lambda x:"NA" if pd.isna(x) else f"{x:.4f}"
            lines.append(f"| {model} | {fmt(c.raw_mean_AP)} / {fmt(c.weighted_AP)} | {fmt(s.raw_mean_AP)} / {fmt(s.weighted_AP)} | {fmt(trow.weighted_seen_minus_sdua_gap)} | {ci} | {fmt(trow.core_ESS)} / {fmt(trow.seen_ESS)} | {trow.ci_status} |")
        lines += ["","ECOD gap direction is compared descriptively with the frozen Pfam primary direction. CI width and ESS are reported as precision diagnostics; the directional status is not a new confirmatory gate. No causal or domain-mastery claim is made.",""]
        (OUT/"report.md").write_text("\n".join(lines))
        # Add human report to output hashes after writing it.
        manifest["output_sha256"][str((OUT/"report.md").relative_to(ROOT))]=sha(OUT/"report.md")
        (OUT/"run_manifest.json").write_text(json.dumps(safe(manifest),indent=2,allow_nan=False)+"\n")
        log.append(f"Completed {direction} at {datetime.now(timezone.utc).isoformat()}")
        log += [f"Input SHA256 {k}: {v}" for k,v in sorted(input_hashes.items())]
        log += [f"Head SHA256 {k}: {v}" for k,v in model_hashes.items()]
        log += [f"Output SHA256 {k}: {v}" for k,v in manifest["output_sha256"].items()]
        (OUT/"execution_log.md").write_text("\n".join(log)+"\n")
        manifest["output_sha256"][str((OUT/"execution_log.md").relative_to(ROOT))]=sha(OUT/"execution_log.md")
        (OUT/"run_manifest.json").write_text(json.dumps(safe(manifest),indent=2,allow_nan=False)+"\n")
        print(json.dumps({"status":"COMPLETED","direction":direction,"core":len(core),"seen":len(seen),"models":len(model_specs),"output":str(OUT)},indent=2))
    except Exception as e:
        msg=f"{datetime.now(timezone.utc).isoformat()} STOP {e}"
        (OUT/"execution_log.md").write_text(msg+"\n")
        (OUT/"summary.json").write_text(json.dumps({"status":"HOLD","reason":str(e),"input_sha256":input_hashes},indent=2)+"\n")
        raise

if __name__=="__main__": main()
