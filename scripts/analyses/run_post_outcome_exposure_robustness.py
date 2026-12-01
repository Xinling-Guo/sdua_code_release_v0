#!/usr/bin/env python3
"""Run the frozen six-subset post-outcome exposure robustness analysis.

No model fitting or embedding generation is performed by this script.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_performance_gate import cgm  # frozen two-way CGM implementation

FREEZE = ROOT / "plan/performance_gate_v1"
SCORES = ROOT / "results/performance_gate_v1/scores"
REPORT_ROOT = ROOT / "reports/performance_gate"
OUT = REPORT_ROOT / "post_outcome_exposure"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {
    "M0": ("P0_label_prior", "P0_label_prior"),
    "M1": ("M1_Pfam_bag", "M1_Pfam_bag"),
    "M2": ("M2_Pfam_bag_order", "M2_Pfam_bag_order"),
    "M3": ("M3_ESM2_8M", "M3_ESM2_8M"),
}
CONDITIONS = [
    ("baseline_ge1", "Baseline >=1", lambda o, c: o >= 1),
    ("occurrence_ge2", "Occurrence >=2", lambda o, c: o >= 2),
    ("occurrence_ge5", "Occurrence >=5", lambda o, c: o >= 5),
    ("occurrence_ge10", "Occurrence >=10", lambda o, c: o >= 10),
    ("context_ge2", "Context diversity >=2", lambda o, c: c >= 2),
    ("occurrence_ge10_context_ge2", "Occurrence >=10 and context >=2", lambda o, c: o >= 10 and c >= 2),
]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def arch_families(s: str) -> list[str]:
    return [x for x in str(s).split("|") if x]


def cgm_delta(apc, aps, dc, ds, wc, ws):
    mc = float(np.average(apc, weights=wc))
    ms = float(np.average(aps, weights=ws))
    delta = ms - mc
    centered = np.r_[apc - mc, -(aps - ms)]
    normw = np.r_[wc / wc.sum(), ws / ws.sum()]
    group = np.r_[np.zeros(len(dc), dtype=int), np.ones(len(ds), dtype=int)]
    ans = cgm(centered, group, np.r_[dc.architecture, ds.architecture],
              np.r_[dc.low_identity_component, ds.low_identity_component], normw, .05)
    if ans.get("status") == "OK":
        ans["estimate"] = delta
        ans["ci_lower"] = delta - ans["critical_value"] * ans["se"]
        ans["ci_upper"] = delta + ans["critical_value"] * ans["se"]
    return delta, ans


def ess(w):
    w = np.asarray(w, float)
    w = w[np.isfinite(w) & (w > 0)]
    return float(w.sum() ** 2 / np.square(w).sum()) if len(w) else 0.0


def concentration(values):
    counts = pd.Series(values, dtype="string").value_counts(dropna=False)
    n = int(counts.sum())
    return {
        "unique": int(len(counts)),
        "largest_n": int(counts.iloc[0]) if n else 0,
        "largest_share": float(counts.iloc[0] / n) if n else None,
        "top10_n": int(counts.iloc[:10].sum()) if n else 0,
        "top10_share": float(counts.iloc[:10].sum() / n) if n else None,
    }


def main():
    log = []
    input_hashes = {}
    def record(path):
        p = ROOT / path if not Path(path).is_absolute() else Path(path)
        if not p.is_file():
            raise RuntimeError(f"HOLD_INPUT: missing file: {p}")
        value = sha(p)
        input_hashes[str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)] = value
        return p

    try:
        train_p = record("plan/performance_gate_v1/supervised_train_units.csv")
        core_p = record("plan/performance_gate_v1/core_sdua_test_units.csv")
        seen_p = record("plan/performance_gate_v1/seen_reference_test_units.csv")
        weight_p = record("plan/performance_gate_v1/fixed_overlap_weights.csv")
        k_p = record("plan/performance_gate_v1/GO_vocabulary_K.txt")
        strata_p = record("reports/full_scale/core_sdua_common_support.csv")
        gate_p = record("reports/performance_gate/performance_gate.json")
        primary_p = record("reports/performance_gate/primary_contrasts.csv")
        runman_p = record("reports/performance_gate/run_manifest.json")
        inputman_p = record("plan/performance_gate_v1/input_manifest.json")
        train = pd.read_csv(train_p, dtype=str).fillna("")
        core = pd.read_csv(core_p, dtype=str).fillna("")
        seen = pd.read_csv(seen_p, dtype=str).fillna("")
        weights = pd.read_csv(weight_p)
        strata = pd.read_csv(strata_p, dtype=str).fillna("")
        K = k_p.read_text().splitlines()
        if len(train) != 17839 or train.sequence_sha256.nunique() != 17839:
            raise RuntimeError(f"HOLD_INPUT: supervised train unit count/uniqueness mismatch ({len(train)}, {train.sequence_sha256.nunique()})")
        if len(core) != 406 or len(seen) != 466 or len(K) != 371 or len(set(K)) != 371:
            raise RuntimeError("HOLD_INPUT: frozen cohort/K size mismatch")
        gate = json.loads(gate_p.read_text())
        if gate.get("status") != "PERFORMANCE_YELLOW":
            raise RuntimeError(f"HOLD_INPUT: historical gate status unexpectedly {gate.get('status')}")
        runman = json.loads(runman_p.read_text())
        inputman = json.loads(inputman_p.read_text())
        if inputman.get("outputs_sha256", {}).get("plan/performance_gate_v1/supervised_train_units.csv") != input_hashes["plan/performance_gate_v1/supervised_train_units.csv"]:
            raise RuntimeError("HOLD_INPUT: train CSV hash differs from frozen input manifest")
        for rel in ["plan/performance_gate_v1/core_sdua_test_units.csv", "plan/performance_gate_v1/seen_reference_test_units.csv", "plan/performance_gate_v1/fixed_overlap_weights.csv", "plan/performance_gate_v1/GO_vocabulary_K.txt"]:
            if inputman.get("outputs_sha256", {}).get(rel) != input_hashes[rel]:
                raise RuntimeError(f"HOLD_INPUT: frozen output hash mismatch: {rel}")

        # Recompute family support from unique train sequence units, with repeats counted once.
        fam_occ: dict[str, int] = {}
        fam_context: dict[str, set[str]] = {}
        for row in train.itertuples(index=False):
            fams = set(arch_families(row.architecture))
            for fam in fams:
                fam_occ[fam] = fam_occ.get(fam, 0) + 1
                fam_context.setdefault(fam, set()).add(row.architecture)

        groups = {"core_sdua": core.copy(), "seen_reference": seen.copy()}
        for gname, df in groups.items():
            if not df.accession.is_unique or (df.split != "test").any():
                raise RuntimeError(f"HOLD_INPUT: invalid test cohort {gname}")
            minima_o, minima_c = [], []
            for a in df.architecture:
                fs = set(arch_families(a))
                if not fs:
                    raise RuntimeError(f"HOLD_SEMANTICS: empty architecture in {gname}")
                minima_o.append(min((fam_occ.get(f, 0) for f in fs), default=0))
                minima_c.append(min((len(fam_context.get(f, set())) for f in fs), default=0))
            got_o = pd.to_numeric(df.min_domain_support).to_numpy(int)
            got_c = pd.to_numeric(df.min_component_architectures).to_numpy(int)
            if not np.array_equal(got_o, np.asarray(minima_o)) or not np.array_equal(got_c, np.asarray(minima_c)):
                bad = np.flatnonzero((got_o != minima_o) | (got_c != minima_c))[:5].tolist()
                raise RuntimeError(f"HOLD_SEMANTICS: recomputed support differs for {gname} rows {bad}")
            df["_min_occ"] = minima_o
            df["_min_context"] = minima_c

        # Align the already frozen overlap weights to the exact cohort row order.
        weight_map = weights.set_index(["group", "accession"])["overlap_weight"]
        for gname, df in groups.items():
            df["_weight"] = [float(weight_map.loc[(gname, a)]) for a in df.accession]
            df["_stratum"] = df.accession.map(strata.set_index("accession").stratum)
            if df._weight.isna().any() or df._stratum.isna().any():
                raise RuntimeError(f"HOLD_INPUT: missing fixed weight/stratum for {gname}")

        # Validate all 8 prediction files, accession order, K and manifest hashes; cache AP.
        aps = {m: {} for m in MODELS}
        score_paths = {}
        for model, (dirname, _) in MODELS.items():
            for gname, df in groups.items():
                fn = "core_sdua" if gname == "core_sdua" else "seen_reference"
                p = record(f"results/performance_gate_v1/scores/{dirname}/{fn}.npz")
                relkey = f"{dirname}/{fn}"
                if runman.get("test_score_sha256", {}).get(relkey) != input_hashes[str(p.relative_to(ROOT))]:
                    raise RuntimeError(f"HOLD_INPUT: prediction hash mismatch for {relkey}")
                z = np.load(p, allow_pickle=False)
                if z["y"].shape != (len(df), 371) or z["pred"].shape != (len(df), 371):
                    raise RuntimeError(f"HOLD_INPUT: prediction shape mismatch for {relkey}")
                if list(z["accessions"].astype(str)) != df.accession.astype(str).tolist():
                    raise RuntimeError(f"HOLD_INPUT: prediction accession order mismatch for {relkey}")
                if list(z["K"].astype(str)) != K:
                    raise RuntimeError(f"HOLD_INPUT: prediction K order mismatch for {relkey}")
                if not np.isfinite(z["pred"]).all():
                    raise RuntimeError(f"HOLD_INPUT: nonfinite scores for {relkey}")
                aps[model][gname] = np.asarray([average_precision_score(y, pred) for y, pred in zip(z["y"], z["pred"])])
                score_paths[relkey] = str(p.relative_to(ROOT))

        # Baseline replication against frozen primary table, before examining subsets.
        primary = pd.read_csv(primary_p).set_index("model")
        baseline_check = {}
        for model, (_, histname) in MODELS.items():
            dc, ds = groups["core_sdua"], groups["seen_reference"]
            apc, apsn = aps[model]["core_sdua"], aps[model]["seen_reference"]
            wc, ws = dc._weight.to_numpy(float), ds._weight.to_numpy(float)
            delta, ci = cgm_delta(apc[wc > 0], apsn[ws > 0], dc.loc[wc > 0], ds.loc[ws > 0], wc[wc > 0], ws[ws > 0])
            row = primary.loc[histname]
            expected = [float(row.overlap_weighted_gap), float(row.overlap_CI_lower), float(row.overlap_CI_upper)]
            observed = [delta, ci.get("ci_lower", np.nan), ci.get("ci_upper", np.nan)]
            diffs = [abs(x-y) if np.isfinite(x) and np.isfinite(y) else float("inf") for x,y in zip(expected, observed)]
            baseline_check[model] = {"historical": expected, "recomputed": observed, "absolute_difference": diffs, "cgm_status": ci.get("status")}
            if ci.get("status") != "OK" or max(diffs) > 2e-7:
                raise RuntimeError(f"HOLD_IMPLEMENTATION: baseline mismatch for {model}: {baseline_check[model]}")

        membership = pd.concat([groups["core_sdua"].assign(group="core_sdua"), groups["seen_reference"].assign(group="seen_reference")], ignore_index=True)
        for key, label, fn in CONDITIONS:
            membership[key] = [bool(fn(o, c)) for o,c in zip(membership._min_occ, membership._min_context)]
        memcols = ["accession", "sequence_sha256", "group", "architecture", "domain_count", "low_identity_component", "_weight", "_stratum", "_min_occ", "_min_context"] + [x[0] for x in CONDITIONS]
        membership[memcols].rename(columns={"_weight":"overlap_weight", "_stratum":"fixed_stratum", "_min_occ":"min_component_train_occurrence", "_min_context":"min_component_train_architectures"}).to_csv(OUT / "subset_membership.csv", index=False)

        subset_rows, result_rows = [], []
        for cond, label, _ in CONDITIONS:
            filtered = {g: d.loc[membership.loc[membership.group.eq(g), cond].to_numpy()].copy() for g,d in groups.items()}
            # Fixed strata represented in both filtered groups; no reweighting or stratum refit.
            common_strata = set(filtered["core_sdua"]._stratum) & set(filtered["seen_reference"]._stratum)
            for g, d in filtered.items():
                w = d._weight.to_numpy(float)
                pos = w > 0
                archc = concentration(d.architecture)
                compc = concentration(d.low_identity_component)
                wpos = w[pos]
                row = {
                    "condition": cond, "condition_label": label, "group": g,
                    "proteins": len(d), "positive_weight_proteins": int(pos.sum()),
                    "unique_architectures": int(d.architecture.nunique()),
                    "unique_pf_families": int(len({f for a in d.architecture for f in arch_families(a)})),
                    "unique_low_id_components": int(d.low_identity_component.nunique()),
                    "common_fixed_strata_both_groups": len(common_strata),
                    "architecture_largest_n": archc["largest_n"], "architecture_largest_share": archc["largest_share"],
                    "architecture_top10_n": archc["top10_n"], "architecture_top10_share": archc["top10_share"],
                    "component_largest_n": compc["largest_n"], "component_largest_share": compc["largest_share"],
                    "component_top10_n": compc["top10_n"], "component_top10_share": compc["top10_share"],
                    "positive_weight_architecture_clusters": int(d.loc[pos, "architecture"].nunique()),
                    "positive_weight_component_clusters": int(d.loc[pos, "low_identity_component"].nunique()),
                    "weight_ess": ess(w), "weight_max_normalized": float(wpos.max()/wpos.sum()) if len(wpos) else None,
                    "weight_top10_normalized_share": float(np.sort(wpos/wpos.sum())[-10:].sum()) if len(wpos) else None,
                    "weight_hhi": float(np.square(wpos/wpos.sum()).sum()) if len(wpos) else None,
                }
                subset_rows.append(row)
            for model in MODELS:
                dc, ds = filtered["core_sdua"], filtered["seen_reference"]
                apc = aps[model]["core_sdua"][membership.loc[membership.group.eq("core_sdua") & membership[cond], :].index.to_numpy()]
                apsn = aps[model]["seen_reference"][membership.loc[membership.group.eq("seen_reference") & membership[cond], :].index.to_numpy() - len(core)]
                wc, ws = dc._weight.to_numpy(float), ds._weight.to_numpy(float)
                rawc = float(np.mean(apc)) if len(apc) else None
                raws = float(np.mean(apsn)) if len(apsn) else None
                posc, poss = wc > 0, ws > 0
                wac = float(np.average(apc[posc], weights=wc[posc])) if posc.any() else None
                was = float(np.average(apsn[poss], weights=ws[poss])) if poss.any() else None
                status, ci = "OK", {}
                if not posc.any() or not poss.any():
                    status = "NOT_ESTIMABLE_NO_POSITIVE_WEIGHT"
                elif not common_strata:
                    status = "NOT_ESTIMABLE_NO_SHARED_STRATA"
                elif dc.loc[posc, "architecture"].nunique() < 2 or dc.loc[posc, "low_identity_component"].nunique() < 2 or ds.loc[poss, "architecture"].nunique() < 2 or ds.loc[poss, "low_identity_component"].nunique() < 2:
                    status = "NOT_ESTIMABLE_CLUSTER_COUNT"
                else:
                    delta, ci = cgm_delta(apc[posc], apsn[poss], dc.loc[posc], ds.loc[poss], wc[posc], ws[poss])
                    if ci.get("status") != "OK":
                        status = "NOT_ESTIMABLE_CGM_VARIANCE"
                result_rows.append({
                    "condition": cond, "condition_label": label, "model": model,
                    "core_proteins": len(dc), "seen_proteins": len(ds),
                    "core_positive_weight_proteins": int(posc.sum()), "seen_positive_weight_proteins": int(poss.sum()),
                    "core_raw_protein_mean_AP": rawc, "seen_raw_protein_mean_AP": raws,
                    "core_weighted_AP": wac, "seen_weighted_AP": was,
                    "weighted_seen_minus_core_gap": (was-wac) if (was is not None and wac is not None) else None,
                    "ci95_lower": ci.get("ci_lower") if status == "OK" else None,
                    "ci95_upper": ci.get("ci_upper") if status == "OK" else None,
                    "ci95_df": ci.get("df") if status == "OK" else None,
                    "ci_status": status,
                    "core_ESS": ess(wc), "seen_ESS": ess(ws),
                    "core_architecture_clusters_positive_weight": int(dc.loc[posc,"architecture"].nunique()),
                    "seen_architecture_clusters_positive_weight": int(ds.loc[poss,"architecture"].nunique()),
                    "core_component_clusters_positive_weight": int(dc.loc[posc,"low_identity_component"].nunique()),
                    "seen_component_clusters_positive_weight": int(ds.loc[poss,"low_identity_component"].nunique()),
                    "common_fixed_strata_both_groups": len(common_strata),
                    "ci_variance": ci.get("variance"), "ci_se": ci.get("se"),
                })

        subsets = pd.DataFrame(subset_rows)
        results = pd.DataFrame(result_rows)
        subsets.to_csv(OUT / "exposure_subsets.csv", index=False)
        results.to_csv(OUT / "exposure_model_results.csv", index=False)
        # User requested a six-group CSV; this is the compact condition x model table.
        results.to_csv(OUT / "six_group_analysis_results.csv", index=False)

        manifest = {
            "analysis": "POST_OUTCOME_EXPOSURE_ROBUSTNESS",
            "status": "COMPLETED",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "historical_performance_gate_status": "PERFORMANCE_YELLOW",
            "gate_recomputed_or_modified": False,
            "analysis_is_post_outcome_exploratory": True,
            "models_retrained": False,
            "embeddings_recomputed": False,
            "ECOD_run": False,
            "train_units": int(len(train)), "core_units": int(len(core)), "seen_units": int(len(seen)), "K": len(K),
            "train_support_semantics": "distinct sequence_sha256 units containing a PF family; repeats within a unit count once; context is distinct complete ordered architecture strings",
            "baseline_reproduction": baseline_check,
            "inputs_sha256": input_hashes,
            "outputs_sha256": {},
            "script_sha256": sha(Path(__file__).resolve()),
            "script": str(Path(__file__).resolve().relative_to(ROOT)),
            "cgm_source": "scripts/run_performance_gate.py:cgm",
            "random_seed": None,
            "randomness": "none; analytic two-way CGM intervals",
            "model_score_inputs": score_paths,
            "exposure_conditions": [dict(key=k,label=l) for k,l,_ in CONDITIONS],
            "baseline_historical_check_tolerance": 2e-7,
        }
        out_paths = [OUT/x for x in ["subset_membership.csv","exposure_subsets.csv","exposure_model_results.csv","six_group_analysis_results.csv"]]
        manifest["outputs_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in out_paths}
        (OUT/"run_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        # Machine-readable summary carries the actual rows and all input validation.
        machine = {"status":"COMPLETED", "historical_gate":"PERFORMANCE_YELLOW", "gate_changed":False,
                   "baseline_reproduction":baseline_check,
                   "subset_rows":subsets.replace({np.nan:None}).to_dict("records"),
                   "model_results":results.replace({np.nan:None}).to_dict("records"),
                   "input_hashes":input_hashes, "output_hashes":manifest["outputs_sha256"]}
        (OUT/"analysis.json").write_text(json.dumps(machine, indent=2, allow_nan=False)+"\n")

        report = ["# Post-outcome Exposure Robustness Analysis", "",
                  "**Status:** Completed as exploratory robustness only. The historical `PERFORMANCE_YELLOW` is unchanged. No model was retrained, no embedding was recomputed, and ECOD was not run.", "",
                  "Exposure support was recomputed from the fixed 17,839 supervised train units and matched the frozen test metadata exactly. Baseline weighted gaps and 95% two-way CGM intervals reproduced the frozen primary contrasts within tolerance.", "",
                  "Positive gap means weighted seen-reference AP exceeds weighted core SDUA AP. Each row is a conditional subset; differences between rows are descriptive and are not interpreted as a causal exposure effect.", "",
                  "| Exposure condition | Group | Proteins (positive weight) | Architectures | PF families | ESS | Largest / top-10 architecture share | Largest / top-10 component share |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in subsets.to_dict("records"):
            report.append(f"| {r['condition_label']} | {r['group']} | {r['proteins']} ({r['positive_weight_proteins']}) | {r['unique_architectures']} | {r['unique_pf_families']} | {r['weight_ess']:.1f} | {r['architecture_largest_share']:.3f} / {r['architecture_top10_share']:.3f} | {r['component_largest_share']:.3f} / {r['component_top10_share']:.3f} |")
        report += ["", "## Model results", "", "| Condition | Model | Core AP raw / weighted | Seen AP raw / weighted | Weighted seen−core gap | 95% two-way cluster CI | ESS core / seen | Status |", "|---|---|---:|---:|---:|---:|---:|---|"]
        for r in results.to_dict("records"):
            ci = f"[{r['ci95_lower']:.4f}, {r['ci95_upper']:.4f}]" if r["ci_status"]=="OK" else "NOT_ESTIMABLE"
            f = lambda x: "NA" if x is None or pd.isna(x) else f"{x:.4f}"
            report.append(f"| {r['condition_label']} | {r['model']} | {f(r['core_raw_protein_mean_AP'])} / {f(r['core_weighted_AP'])} | {f(r['seen_raw_protein_mean_AP'])} / {f(r['seen_weighted_AP'])} | {f(r['weighted_seen_minus_core_gap'])} | {ci} | {r['core_ESS']:.1f} / {r['seen_ESS']:.1f} | {r['ci_status']} |")
        report += ["", "## Interpretation limits", "", "- The baseline row reproduces the frozen primary comparison; this secondary analysis does not change its historical gate result.", "- M0 is a label-prior reference. M1, M2, and M3 are reported without selecting a favorable model or exposure subset.", "- Small ESS, concentration, or wide/non-estimable intervals are reported as uncertainty; no threshold was relaxed to fill a subset.", "- This post-outcome analysis is exploratory and cannot upgrade the historical gate or establish causality.", ""]
        (OUT/"report.md").write_text("\n".join(report))
        # Refresh manifest with report and machine-readable output hashes.
        manifest["outputs_sha256"].update({str((OUT/x).relative_to(ROOT)):sha(OUT/x) for x in ["analysis.json","report.md"]})
        (OUT/"run_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        manifest["outputs_sha256"][str((OUT/"run_manifest.json").relative_to(ROOT))] = sha(OUT/"run_manifest.json")
        (OUT/"run_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")
        log = [f"{datetime.now(timezone.utc).isoformat()} START post-outcome exposure robustness", "Input hashes checked against frozen input/run manifests.", "Train sequence-unit uniqueness: 17,839/17,839.", "Support semantics: PASS; minima match both frozen test cohorts.", "Prediction shape/accession/K order and hash checks: PASS for 8 score files.", "Frozen baseline weighted gap and two-way 95% CI replication: PASS for all 4 models.", "Executed six exposure subsets only; no training, embeddings, ECOD, or historical gate modification.", f"Output directory: {OUT.relative_to(ROOT)}", "", "## SHA256 input validation", ""]
        log += [f"- `{name}`: `{value}`" for name, value in sorted(input_hashes.items())]
        log += ["", "## Frozen baseline replication", ""]
        log += [f"- {m}: max absolute difference = {max(v['absolute_difference']):.3g}; CGM status = {v['cgm_status']}" for m,v in baseline_check.items()]
        log += [""]
        (OUT/"execution_log.md").write_text("\n".join(log))
        print(f"COMPLETED {OUT}")
    except Exception as e:
        err = str(e)
        (OUT/"execution_log.md").write_text(f"{datetime.now(timezone.utc).isoformat()} STOP\n{err}\n")
        (OUT/"analysis.json").write_text(json.dumps({"status":"HOLD", "reason":err, "validated_input_hashes":input_hashes}, indent=2)+"\n")
        raise


if __name__ == "__main__":
    main()
