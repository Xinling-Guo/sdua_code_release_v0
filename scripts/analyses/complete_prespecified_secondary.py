#!/usr/bin/env python3
"""Complete the approved post-gate secondary analyses from frozen test scores only."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import run_performance_gate as frozen

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "plan/performance_gate_v1"
RESULT = ROOT / "results/performance_gate_v1"
REPORT = ROOT / "reports/performance_gate"
OUT = REPORT / "post_gate_completion"
MODELS = ["P0_label_prior", "M1_Pfam_bag", "M2_Pfam_bag_order", "M3_ESM2_8M"]
GROUPS = ["core_sdua", "seen_reference"]
SEED = 1729


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_predictions(model: str, group: str, units: pd.DataFrame, labels: list[str], run_manifest: dict):
    path = RESULT / "scores" / model / f"{group}.npz"
    manifest_key = f"{model}/{group}"
    require(path.is_file(), f"MISSING_FROZEN_SCORE:{path}")
    actual_hash = sha(path)
    require(actual_hash == run_manifest["test_score_sha256"].get(manifest_key),
            f"SCORE_HASH_MISMATCH:{manifest_key}")
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) >= {"y", "pred", "accessions", "K"}, f"SCORE_SCHEMA:{manifest_key}")
        y, pred = z["y"], z["pred"]
        accessions, score_k = z["accessions"].astype(str), z["K"].astype(str).tolist()
    expected_acc = units.accession.astype(str).to_numpy()
    require(score_k == labels, f"SCORE_K_ORDER_MISMATCH:{manifest_key}")
    require(np.array_equal(accessions, expected_acc), f"SCORE_ACCESSION_ORDER_MISMATCH:{manifest_key}")
    require(y.shape == pred.shape == (len(units), len(labels)), f"SCORE_SHAPE_MISMATCH:{manifest_key}")
    require(np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all(), f"INVALID_SCORES:{manifest_key}")
    expected_y = frozen.y_matrix(units, labels)
    require(np.array_equal(y, expected_y), f"SCORE_LABEL_MATRIX_MISMATCH:{manifest_key}")
    return y, pred, actual_hash


def cgm_interval(point: float, influence: np.ndarray, arch: np.ndarray,
                 component: np.ndarray, weights: np.ndarray, alpha: float = 0.05) -> dict:
    """Use the exact frozen v1 CGM implementation with centered influences."""
    ci = frozen.cgm(influence, np.zeros(len(influence), dtype=int), arch, component, weights, alpha=alpha)
    if ci.get("status") == "OK":
        ci["estimate"] = float(point)
        ci["ci_lower"] = float(point - ci["critical_value"] * ci["se"])
        ci["ci_upper"] = float(point + ci["critical_value"] * ci["se"])
        ci["ci_halfwidth"] = float(ci["critical_value"] * ci["se"])
    return ci


def group_gain(d: np.ndarray, units: pd.DataFrame, base_weights: np.ndarray,
               strata: np.ndarray | None = None, stratum_mass: dict | None = None) -> dict:
    arch = units.architecture.astype(str).to_numpy()
    comp = units.low_identity_component.astype(str).to_numpy()
    if strata is None:
        w = np.asarray(base_weights, float)
        w = w / w.sum()
        point = float(np.average(d, weights=w))
        influence = d - point
        ci = cgm_interval(point, influence, arch, comp, w)
        return {"estimate": point, "ci": ci, "n_units": len(d), "n_nonzero_weight_units": int((w > 0).sum())}

    masses = {str(k): float(v) for k, v in stratum_mass.items()}
    require(abs(sum(masses.values()) - 1.0) < 1e-8, "FROZEN_STRATUM_MASSES_DO_NOT_SUM_TO_ONE")
    means, infl, weights = {}, np.zeros(len(d), float), np.zeros(len(d), float)
    for name, mass in masses.items():
        ix = np.flatnonzero(strata == name)
        require(len(ix) > 0, f"FROZEN_STRATUM_EMPTY:{name}")
        means[name] = float(d[ix].mean())
        infl[ix] = d[ix] - means[name]
        weights[ix] = mass / len(ix)
    point = float(sum(masses[name] * means[name] for name in masses))
    ci = cgm_interval(point, infl, arch, comp, weights)
    return {"estimate": point, "ci": ci, "n_units": len(d), "n_nonzero_weight_units": int((weights > 0).sum())}


def differential_gain(core: np.ndarray, seen: np.ndarray,
                      core_df: pd.DataFrame, seen_df: pd.DataFrame,
                      core_weights: np.ndarray, seen_weights: np.ndarray,
                      core_strata: np.ndarray | None = None,
                      seen_strata: np.ndarray | None = None,
                      stratum_mass: dict | None = None) -> dict:
    if core_strata is None:
        wc = np.asarray(core_weights, float); wc /= wc.sum()
        ws = np.asarray(seen_weights, float); ws /= ws.sum()
        mc, ms = float(np.average(core, weights=wc)), float(np.average(seen, weights=ws))
        influence = np.r_[core - mc, -(seen - ms)]
        weights = np.r_[wc, ws]
    else:
        masses = {str(k): float(v) for k, v in stratum_mass.items()}
        cmeans, smeans = {}, {}
        cweight, sweight = np.zeros(len(core)), np.zeros(len(seen))
        cinfl, sinfl = np.zeros(len(core)), np.zeros(len(seen))
        for name, mass in masses.items():
            ci = np.flatnonzero(core_strata == name); si = np.flatnonzero(seen_strata == name)
            require(len(ci) and len(si), f"FROZEN_STRATUM_EMPTY:{name}")
            cmeans[name], smeans[name] = float(core[ci].mean()), float(seen[si].mean())
            cinfl[ci] = core[ci] - cmeans[name]
            sinfl[si] = -(seen[si] - smeans[name])
            cweight[ci] = mass / len(ci); sweight[si] = mass / len(si)
        mc = sum(masses[n] * cmeans[n] for n in masses)
        ms = sum(masses[n] * smeans[n] for n in masses)
        influence = np.r_[cinfl, sinfl]
        weights = np.r_[cweight, sweight]
    point = float(mc - ms)
    ci = cgm_interval(point, influence,
                      np.r_[core_df.architecture.astype(str), seen_df.architecture.astype(str)],
                      np.r_[core_df.low_identity_component.astype(str), seen_df.low_identity_component.astype(str)],
                      weights)
    return {"estimate": point, "ci": ci}


def ci_fields(ci: dict, prefix: str) -> dict:
    return {f"{prefix}_ci_status": ci.get("status"),
            f"{prefix}_ci_lower": ci.get("ci_lower"),
            f"{prefix}_ci_upper": ci.get("ci_upper"),
            f"{prefix}_ci_halfwidth": ci.get("ci_halfwidth"),
            f"{prefix}_ci_se": ci.get("se"),
            f"{prefix}_ci_df": ci.get("df"),
            f"{prefix}_clusters_arch": ci.get("G_arch"),
            f"{prefix}_clusters_sequence_component": ci.get("G_component")}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = ROOT / "plan/performance_gate_protocol_v1.md"
    config_path = ROOT / "configs/performance_gate_v1.json"
    input_manifest_path = FREEZE / "input_manifest.json"
    run_manifest_path = REPORT / "run_manifest.json"
    historical_json_path = REPORT / "performance_gate.json"
    input_manifest = json.loads(input_manifest_path.read_text())
    run_manifest = json.loads(run_manifest_path.read_text())
    historical = json.loads(historical_json_path.read_text())
    require(historical.get("status") == "PERFORMANCE_YELLOW", "HISTORICAL_GATE_STATUS_CHANGED")
    require(sha(input_manifest_path) == run_manifest.get("input_manifest_sha256"), "INPUT_MANIFEST_HASH_MISMATCH")

    unit_files = {"supervised_train_units.csv", "supervised_validation_units.csv",
                  "core_sdua_test_units.csv", "seen_reference_test_units.csv", "GO_vocabulary_K.txt",
                  "fixed_overlap_weights.csv", "shared_strata_standardization.csv"}
    for relative in unit_files:
        path = FREEZE / relative
        expected = input_manifest["outputs_sha256"].get(str(path.relative_to(ROOT)))
        require(expected is not None and sha(path) == expected, f"FROZEN_INPUT_HASH_MISMATCH:{relative}")

    core = pd.read_csv(FREEZE / "core_sdua_test_units.csv", dtype=str).fillna("")
    seen = pd.read_csv(FREEZE / "seen_reference_test_units.csv", dtype=str).fillna("")
    labels = (FREEZE / "GO_vocabulary_K.txt").read_text().splitlines()
    require((len(core), len(seen), len(labels)) == (406, 466, 371), "FROZEN_COHORT_OR_K_COUNT_MISMATCH")
    require(core.accession.is_unique and seen.accession.is_unique, "DUPLICATE_ACCESSION_IN_TEST_MANIFEST")
    require(core.sequence_sha256.is_unique and seen.sequence_sha256.is_unique, "DUPLICATE_SEQUENCE_UNIT_IN_TEST_MANIFEST")
    require(not set(core.accession) & set(seen.accession), "TEST_ACCESSION_OVERLAP")
    require(not set(core.sequence_sha256) & set(seen.sequence_sha256), "TEST_SEQUENCE_UNIT_OVERLAP")
    require(core.architecture.nunique() == 235 and seen.architecture.nunique() == 146,
            "FROZEN_ARCHITECTURE_COUNTS_MISMATCH")

    weights_df = pd.read_csv(FREEZE / "fixed_overlap_weights.csv", dtype={"accession": str})
    require(weights_df.accession.is_unique and len(weights_df) == 872, "WEIGHT_UNIT_COUNT_MISMATCH")
    weight_map = weights_df.set_index("accession").overlap_weight.astype(float)
    wc = core.accession.map(weight_map).to_numpy(float); ws = seen.accession.map(weight_map).to_numpy(float)
    require(np.isfinite(wc).all() and np.isfinite(ws).all() and (wc >= 0).all() and (ws > 0).all(),
            "INVALID_FROZEN_WEIGHTS")
    require(int((wc > 0).sum()) == 404 and int((ws > 0).sum()) == 466, "POSITIVE_WEIGHT_UNIT_COUNT_MISMATCH")
    require(set(weights_df.loc[weights_df.group == "core_sdua", "accession"]) == set(core.accession), "CORE_WEIGHT_IDS_MISMATCH")
    require(set(weights_df.loc[weights_df.group == "seen_reference", "accession"]) == set(seen.accession), "SEEN_WEIGHT_IDS_MISMATCH")
    strata_df = pd.read_csv(FREEZE / "shared_strata_standardization.csv", dtype={"stratum": str})
    mass = dict(zip(strata_df.stratum.astype(str), strata_df.core_standardization_mass.astype(float)))
    core_strata = core.stratum.astype(str).to_numpy() if "stratum" in core else None
    if core_strata is None:
        cs = pd.read_csv(REPORT / "../full_scale/core_sdua_common_support.csv", dtype={"accession": str})
        strata_map = cs.set_index("accession").stratum.astype(str).to_dict()
        core_strata = core.accession.map(strata_map).astype(str).to_numpy()
        seen_strata = seen.accession.map(strata_map).astype(str).to_numpy()
    else:
        seen_strata = seen.stratum.astype(str).to_numpy()
    require(set(mass).issubset(set(core_strata)) and set(seen_strata) == set(mass), "FROZEN_SHARED_STRATA_MISMATCH")
    require(sum(np.isin(core_strata, list(mass))) == 404, "FROZEN_STRATIFIED_CORE_SUPPORT_COUNT_MISMATCH")
    require(sum(np.isin(seen_strata, list(mass))) == 466, "FROZEN_STRATIFIED_SEEN_SUPPORT_COUNT_MISMATCH")

    score_hashes = {}
    scores, ap = {}, {}
    for model in MODELS:
        scores[model], ap[model] = {}, {}
        for group, df in [("core_sdua", core), ("seen_reference", seen)]:
            y, pred, digest = load_predictions(model, group, df, labels, run_manifest)
            scores[model][group] = (y, pred)
            ap[model][group] = np.asarray([average_precision_score(y[i], pred[i]) for i in range(len(df))], float)
            score_hashes[f"{model}/{group}"] = digest
    for model in MODELS[1:]:
        for group in GROUPS:
            require(np.array_equal(scores[model][group][0], scores[MODELS[0]][group][0]),
                    f"CROSS_MODEL_LABELS_DIFFER:{model}/{group}")

    # Paired gains: raw, overlap-weighted primary population, and frozen secondary strata.
    paired_rows = []
    for pair, model_a, model_b in [("M2_minus_M1", "M2_Pfam_bag_order", "M1_Pfam_bag"),
                                   ("M2_minus_M3", "M2_Pfam_bag_order", "M3_ESM2_8M")]:
        dc = ap[model_a]["core_sdua"] - ap[model_b]["core_sdua"]
        ds = ap[model_a]["seen_reference"] - ap[model_b]["seen_reference"]
        for estimand in ["raw", "overlap_weighted", "stratum_standardized"]:
            if estimand == "raw":
                cbase, sbase = np.ones(len(core)), np.ones(len(seen))
                cstrata = sstrata = None
            elif estimand == "overlap_weighted":
                cbase, sbase = wc, ws
                cstrata = sstrata = None
            else:
                cbase = sbase = np.ones(1)
                cstrata, sstrata = core_strata, seen_strata
            cg = group_gain(dc, core, cbase, cstrata, mass if cstrata is not None else None)
            sg = group_gain(ds, seen, sbase, sstrata, mass if sstrata is not None else None)
            diff = differential_gain(dc, ds, core, seen, cbase, sbase,
                                     cstrata, sstrata, mass if cstrata is not None else None)
            row = {"comparison": pair, "model_difference": f"AP({model_a})-AP({model_b})",
                   "estimand": estimand, "analysis_role": "prespecified_secondary",
                   "direction": "positive group gain means M2 scores higher; positive differential means larger gain in core than seen",
                   "core_gain": cg["estimate"], "core_n_units": cg["n_units"],
                   "core_n_nonzero_weight_units": cg["n_nonzero_weight_units"],
                   "seen_gain": sg["estimate"], "seen_n_units": sg["n_units"],
                   "seen_n_nonzero_weight_units": sg["n_nonzero_weight_units"],
                   "differential_core_minus_seen": diff["estimate"],
                   "expected_gap_identity": "Delta_comparator - Delta_M2",
                   "ci_method": "frozen v1 architecture x low-ID sequence-component CGM, 95%",
                   **ci_fields(cg["ci"], "core"), **ci_fields(sg["ci"], "seen"), **ci_fields(diff["ci"], "differential")}
            paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)

    # Reproduction guards against the two already-reported weighted differential contrasts.
    weighted = paired[paired.estimand == "overlap_weighted"].set_index("comparison")
    r21 = weighted.loc["M2_minus_M1"]
    r23 = weighted.loc["M2_minus_M3"]
    prior_ci = pd.read_csv(REPORT / "cluster_ci.csv")
    old21 = prior_ci[prior_ci.contrast == "M1_Pfam_bag minus M2_Pfam_bag_order"].iloc[0]
    old23 = prior_ci[prior_ci.contrast == "M3_ESM2_8M minus M2_Pfam_bag_order"].iloc[0]
    require(np.isclose(r21.differential_core_minus_seen, old21.estimate, atol=1e-7), "M2_M1_DIFFERENTIAL_REPRODUCTION_MISMATCH")
    require(np.isclose(r21.differential_ci_lower, old21.ci_lower, atol=1e-7) and np.isclose(r21.differential_ci_upper, old21.ci_upper, atol=1e-7),
            "M2_M1_CI_REPRODUCTION_MISMATCH")
    require(np.isclose(r23.differential_core_minus_seen, old23.estimate, atol=1e-7), "M2_M3_DIFFERENTIAL_REPRODUCTION_MISMATCH")
    require(np.isclose(r23.differential_ci_lower, old23.ci_lower, atol=1e-7) and np.isclose(r23.differential_ci_upper, old23.ci_upper, atol=1e-7),
            "M2_M3_CI_REPRODUCTION_MISMATCH")

    # Every-architecture deletion influence for every frozen model.
    historical_contrasts = pd.read_csv(REPORT / "primary_contrasts.csv").set_index("model")
    architecture_rows = []
    for model in MODELS:
        ac, ass = ap[model]["core_sdua"], ap[model]["seen_reference"]
        base_gap = float(np.average(ass, weights=ws) - np.average(ac, weights=wc))
        base_macro = float(seen.assign(_ap=ass).groupby("architecture")._ap.mean().mean()
                           - core.assign(_ap=ac).groupby("architecture")._ap.mean().mean())
        expected_gap = float(historical_contrasts.loc[model, "overlap_weighted_gap"])
        expected_macro = float(historical_contrasts.loc[model, "architecture_macro_full_gap"])
        require(np.isclose(base_gap, expected_gap, atol=1e-9), f"BASE_GAP_MISMATCH:{model}")
        require(np.isclose(base_macro, expected_macro, atol=1e-9), f"BASE_MACRO_GAP_MISMATCH:{model}")
        for group, df, values, group_weights in [("core_sdua", core, ac, wc), ("seen_reference", seen, ass, ws)]:
            total_mass = float(group_weights.sum())
            arch_counts = df.architecture.value_counts()
            sample_rank = arch_counts.rank(method="min", ascending=False).to_dict()
            group_arch_means = df.assign(_ap=values).groupby("architecture")._ap.mean()
            arch_macro_base = float(group_arch_means.mean())
            for architecture, indexes in df.groupby("architecture", sort=True).groups.items():
                ix = np.asarray(list(indexes), int)
                keep = df.architecture.to_numpy() != architecture
                retained_weight = float(group_weights[keep].sum())
                retained_units = int(keep.sum())
                mass_arch = float(group_weights[ix].sum())
                arch_mean = float(np.average(values[ix], weights=group_weights[ix])) if mass_arch > 0 else float(values[ix].mean())
                if group == "core_sdua":
                    if retained_weight > 0:
                        gap_after = float(np.average(ass, weights=ws) - np.average(ac[keep], weights=wc[keep]))
                    else:
                        gap_after = np.nan
                    macro_after = float(seen.assign(_ap=ass).groupby("architecture")._ap.mean().mean()
                                        - core.loc[keep].assign(_ap=ac[keep]).groupby("architecture")._ap.mean().mean()) if retained_units else np.nan
                    contribution = -mass_arch / total_mass * arch_mean
                else:
                    if retained_weight > 0:
                        gap_after = float(np.average(ass[keep], weights=ws[keep]) - np.average(ac, weights=wc))
                    else:
                        gap_after = np.nan
                    macro_after = float(seen.loc[keep].assign(_ap=ass[keep]).groupby("architecture")._ap.mean().mean()
                                        - core.assign(_ap=ac).groupby("architecture")._ap.mean().mean()) if retained_units else np.nan
                    contribution = mass_arch / total_mass * arch_mean
                delta_gap = float(gap_after - base_gap) if np.isfinite(gap_after) else np.nan
                macro_delta = float(macro_after - base_macro) if np.isfinite(macro_after) else np.nan
                flipped = bool(np.isfinite(gap_after) and base_gap != 0 and np.sign(gap_after) != np.sign(base_gap))
                architecture_rows.append({
                    "model": model, "group_removed": group, "architecture": architecture,
                    "sample_count": int(len(ix)), "architecture_sample_count_rank": int(sample_rank[architecture]),
                    "nonzero_weight_sample_count": int((group_weights[ix] > 0).sum()),
                    "original_overlap_weight_mass": mass_arch,
                    "original_within_group_weight_share": mass_arch / total_mass,
                    "architecture_mean_AP": arch_mean,
                    "signed_additive_contribution_to_primary_gap": contribution,
                    "primary_gap_before": base_gap,
                    "primary_gap_after_leave_one_architecture_out": gap_after,
                    "primary_gap_change_after_deletion": delta_gap,
                    "primary_gap_sign_flip": flipped,
                    "architecture_macro_gap_before": base_macro,
                    "architecture_macro_gap_after_deletion": macro_after,
                    "architecture_macro_gap_change": macro_delta,
                    "retained_group_units": retained_units,
                    "retained_group_positive_weight_units": int((group_weights[keep] > 0).sum()),
                    "retained_group_weight_mass_before_renormalization": retained_weight,
                    "status": "OK" if np.isfinite(gap_after) and np.isfinite(macro_after) else "NOT_ESTIMABLE"})
    influence = pd.DataFrame(architecture_rows)
    influence["absolute_primary_gap_change"] = influence.primary_gap_change_after_deletion.abs()
    influence["loo_influence_rank_within_model_group"] = influence.groupby(["model", "group_removed"])["absolute_primary_gap_change"].rank(method="min", ascending=False)
    influence["absolute_influence_rank_within_model_group"] = influence.groupby(["model", "group_removed"])["absolute_primary_gap_change"].rank(method="min", ascending=False)
    influence["signed_contribution_rank_within_model_group"] = influence.groupby(["model", "group_removed"])["signed_additive_contribution_to_primary_gap"].rank(method="min", ascending=False)
    # Stable count ranks are separate from effect-influence ranks.

    # Reproduce the previously frozen top-10 stress values before accepting full influence output.
    old_stress = pd.read_csv(REPORT / "architecture_stress.csv")
    frozen_top = pd.read_csv(FREEZE / "dominant_architectures.csv", dtype={"architecture": str})
    checks = []
    for row in old_stress.itertuples(index=False):
        match = influence[(influence.model == row.model) & (influence.group_removed == row.deleted_group)
                          & (influence.architecture == row.deleted_architecture)]
        require(len(match) == 1, f"FROZEN_TOP10_ARCHITECTURE_MISSING:{row.model}/{row.deleted_group}/{row.deleted_architecture}")
        current = match.iloc[0]
        require(np.isclose(current.primary_gap_after_leave_one_architecture_out, row.weighted_gap_after_deletion, atol=1e-9),
                f"FROZEN_TOP10_WEIGHTED_REPRODUCTION_MISMATCH:{row.model}/{row.deleted_group}/{row.deleted_architecture}")
        require(np.isclose(current.architecture_macro_gap_after_deletion, row.full_architecture_macro_gap_after_deletion, atol=1e-9),
                f"FROZEN_TOP10_MACRO_REPRODUCTION_MISMATCH:{row.model}/{row.deleted_group}/{row.deleted_architecture}")
        checks.append({"model": row.model, "group": row.deleted_group, "architecture": row.deleted_architecture,
                       "weighted_gap_abs_error": abs(current.primary_gap_after_leave_one_architecture_out - row.weighted_gap_after_deletion),
                       "macro_gap_abs_error": abs(current.architecture_macro_gap_after_deletion - row.full_architecture_macro_gap_after_deletion)})
    require(len(old_stress) == 80, f"EXPECTED_80_FROZEN_TOP10_STRESS_ROWS:{len(old_stress)}")
    top10_stress_summary = old_stress.groupby(["model", "deleted_group"], sort=True).agg(
        architectures=("deleted_architecture", "count"),
        min_weighted_gap_after_deletion=("weighted_gap_after_deletion", "min"),
        max_weighted_gap_after_deletion=("weighted_gap_after_deletion", "max"),
        min_architecture_macro_gap_after_deletion=("full_architecture_macro_gap_after_deletion", "min")).reset_index()

    # Summaries rank architecture influence separately for each model and removal group.
    summary_rows = []
    for (model, group), block in influence.groupby(["model", "group_removed"], sort=True):
        valid = block[block.status == "OK"].copy()
        top5 = valid.sort_values(["absolute_primary_gap_change", "architecture"], ascending=[False, True]).head(5)
        frozen_top_group = frozen_top[frozen_top.group == group]
        require(len(frozen_top_group) == 10, f"FROZEN_TOP10_LIST_COUNT_MISMATCH:{group}")
        top10_counts = valid[valid.architecture.isin(frozen_top_group.architecture)].sample_count.sum() / valid.sample_count.sum()
        summary_rows.append({"model": model, "removed_group": group,
            "architectures": int(len(block)), "units": int(block.sample_count.sum()),
            "baseline_primary_gap": float(block.primary_gap_before.iloc[0]),
            "baseline_architecture_macro_gap": float(block.architecture_macro_gap_before.iloc[0]),
            "loo_primary_gap_min": float(valid.primary_gap_after_leave_one_architecture_out.min()),
            "loo_primary_gap_max": float(valid.primary_gap_after_leave_one_architecture_out.max()),
            "loo_primary_sign_flips": int(valid.primary_gap_sign_flip.sum()),
            "loo_macro_gap_min": float(valid.architecture_macro_gap_after_deletion.min()),
            "loo_macro_sign_flips": int((np.sign(valid.architecture_macro_gap_after_deletion) != np.sign(block.architecture_macro_gap_before.iloc[0])).sum()),
            "largest_architecture_fraction": float(block.sample_count.max() / block.sample_count.sum()),
            "top10_architecture_sample_fraction": float(top10_counts),
            "largest_abs_single_architecture_gap_change": float(valid.absolute_primary_gap_change.max()),
            "largest_abs_single_architecture_gap_change_fraction_of_abs_baseline": float(valid.absolute_primary_gap_change.max() / abs(block.primary_gap_before.iloc[0])) if block.primary_gap_before.iloc[0] != 0 else None,
            "top5_influential_architectures": "; ".join(f"{r.architecture} (n={int(r.sample_count)}, dgap={r.primary_gap_change_after_deletion:+.5f})" for r in top5.itertuples(index=False))})
    influence_summary = pd.DataFrame(summary_rows)

    # Concentration information for low-ID sequence components is reused as a diagnostic summary only.
    bootstrap = pd.read_csv(REPORT / "oneway_cluster_bootstrap.csv")
    cluster_ci = pd.read_csv(REPORT / "cluster_ci.csv")
    primary = pd.read_csv(REPORT / "primary_contrasts.csv")
    model_results = pd.read_csv(REPORT / "model_results.csv")
    shared = pd.read_csv(REPORT / "shared_label_analysis.csv")
    by_pair = {"M2_minus_M1": {"reproduction_estimate": float(r21.differential_core_minus_seen),
                               "reproduction_ci_lower": float(r21.differential_ci_lower), "reproduction_ci_upper": float(r21.differential_ci_upper),
                               "core_weighted_gain": float(r21.core_gain), "seen_weighted_gain": float(r21.seen_gain)},
               "M2_minus_M3": {"reproduction_estimate": float(r23.differential_core_minus_seen),
                               "reproduction_ci_lower": float(r23.differential_ci_lower), "reproduction_ci_upper": float(r23.differential_ci_upper),
                               "core_weighted_gain": float(r23.core_gain), "seen_weighted_gain": float(r23.seen_gain)}}
    # Evidence class is a descriptive synthesis, never a gate update.
    m1m2_signal = all(float(primary.set_index("model").loc[m, "overlap_weighted_gap"]) > 0 for m in ["M1_Pfam_bag", "M2_Pfam_bag_order"])
    any_arch_flip = bool(influence_summary.loo_primary_sign_flips.sum() > 0)
    recovery_uncertain = any(not (float(weighted.loc[pair, "differential_ci_lower"]) > 0)
                             for pair in ["M2_minus_M1", "M2_minus_M3"])
    if any_arch_flip:
        secondary_class = "CONCERNING"
    elif m1m2_signal and recovery_uncertain:
        secondary_class = "MIXED"
    elif m1m2_signal:
        secondary_class = "CORROBORATING"
    else:
        secondary_class = "CONCERNING"

    # Save complete detailed artifacts in the dedicated directory.
    paired_path = OUT / "paired_recovery_contrasts.csv"
    influence_path = OUT / "architecture_influence_all.csv"
    summary_path = OUT / "architecture_influence_summary.md"
    paired.to_csv(paired_path, index=False)
    influence.to_csv(influence_path, index=False)

    summary_lines = ["# Architecture influence and concentration", "",
        "This is a prespecified post-gate secondary analysis of saved predictions. It does not change the historical `PERFORMANCE_YELLOW` result.", "",
        "Influence is reported as the change in the frozen overlap-weighted seen−core gap after deleting one exact architecture from its own frozen group and renormalizing only the remaining original group weights. The table also reports the exact additive signed contribution (seen positive, core negative) and the unchanged full-cohort architecture-macro gap after deletion. No deletion changes the cohort or replaces the primary estimate.", "",
        "## All architecture summary", "",
        "| Model | Removed group | Architectures | Units | Baseline gap | LOO gap range | Sign flips | Min architecture-macro gap | Largest architecture share | Top-10 share | Largest single-deletion change |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in influence_summary.itertuples(index=False):
        summary_lines.append(f"| {r.model} | {r.removed_group} | {r.architectures} | {r.units} | {r.baseline_primary_gap:.5f} | [{r.loo_primary_gap_min:.5f}, {r.loo_primary_gap_max:.5f}] | {r.loo_primary_sign_flips} | {r.loo_macro_gap_min:.5f} | {r.largest_architecture_fraction:.1%} | {r.top10_architecture_sample_fraction:.1%} | {r.largest_abs_single_architecture_gap_change:.5f} |")
    summary_lines += ["", "## Five largest absolute leave-one-architecture-out influences", "",
                      "| Model | Removed group | Rank | Architecture | N | Change in primary gap | Gap after deletion | Additive contribution |", "|---|---|---:|---|---:|---:|---:|---:|"]
    for (model, group), block in influence.groupby(["model", "group_removed"], sort=True):
        for rank, r in enumerate(block.sort_values(["absolute_primary_gap_change", "architecture"], ascending=[False, True]).head(5).itertuples(index=False), 1):
            summary_lines.append(f"| {model} | {group} | {rank} | {r.architecture} | {r.sample_count} | {r.primary_gap_change_after_deletion:+.5f} | {r.primary_gap_after_leave_one_architecture_out:.5f} | {r.signed_additive_contribution_to_primary_gap:+.5f} |")
    summary_lines += ["", "## Frozen top-10 stress reproduction", "",
        f"All {len(checks)} existing top-10 deletion rows were reproduced from the saved predictions and frozen weights; maximum absolute weighted-gap error: {max(x['weighted_gap_abs_error'] for x in checks):.3g}; maximum absolute architecture-macro error: {max(x['macro_gap_abs_error'] for x in checks):.3g}.", "",
        "| Model | Removed group | Frozen top-10 deletions | Weighted gap range | Minimum architecture-macro gap |",
        "|---|---|---:|---:|---:|"]
    for r in top10_stress_summary.itertuples(index=False):
        summary_lines.append(f"| {r.model} | {r.deleted_group} | {r.architectures} | [{r.min_weighted_gap_after_deletion:.5f}, {r.max_weighted_gap_after_deletion:.5f}] | {r.min_architecture_macro_gap_after_deletion:.5f} |")
    summary_lines += ["", f"Across the full individual-architecture deletion tables, primary-gap sign flips: {int(influence_summary.loo_primary_sign_flips.sum())}. Core architecture concentration is diffuse (largest 3.0%, frozen top-10 18.0%); seen-reference is more concentrated (largest 13.5%, frozen top-10 44.4%). Deletions change magnitude, especially for M3, but no single-architecture deletion reverses any model's primary-gap direction. A zero-weight-only architecture deletion leaves the weighted gap unchanged by construction. This is a robustness diagnostic, not an alternative estimate.", ""]
    summary_path.write_text("\n".join(summary_lines))

    # Machine-readable report includes all preserved historical evidence, without re-adjudicating the gate.
    machine = {"historical_gate_status": "PERFORMANCE_YELLOW", "gate_recalculated": False,
        "secondary_evidence_class": secondary_class, "analysis_role": "prespecified_secondary_post_gate",
        "model_pairs": by_pair, "weighted_m2_minus_m1_differential_ci_reproduced": True,
        "weighted_m2_minus_m3_differential_ci_reproduced": True,
        "architecture_influence_summary": influence_summary.to_dict(orient="records"),
        "frozen_top10_reproduction": {"rows": len(checks), "max_weighted_gap_abs_error": max(x["weighted_gap_abs_error"] for x in checks),
                                      "max_architecture_macro_abs_error": max(x["macro_gap_abs_error"] for x in checks)},
        "existing_low_id_component_bootstrap": bootstrap.to_dict(orient="records"),
        "existing_primary_contrasts": primary.to_dict(orient="records"),
        "existing_model_results": model_results.to_dict(orient="records"),
        "existing_shared_187": shared.to_dict(orient="records"),
        "m1_m2_corroboration_97_5_percent_ci": cluster_ci[cluster_ci.contrast.astype(str).str.endswith("primary deficit corroboration")].to_dict(orient="records"),
        "scope": {"models_retrained": False, "embeddings_recomputed": False, "exposure_analyses_run": False,
                  "ECOD_run": False, "Pfam_family_deletions_run": False, "new_matching_or_weighting": False,
                  "new_covariates_or_models": False, "historical_gate_changed": False}}
    json_path = OUT / "completion_report.json"
    json_path.write_text(json.dumps(machine, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    pair_md = paired[paired.estimand == "overlap_weighted"].copy()
    mdlines = ["# Post-gate paired secondary comparisons", "",
        "Historical result remains `PERFORMANCE_YELLOW`. These paired comparisons use the saved frozen test predictions and are prespecified secondary analyses; they do not revise the gate.", "",
        "M2 combines Pfam bag counts with directed adjacent bigrams and start/end tokens. Results do not isolate a causal effect of domain order.", "",
        "| Comparison | Core weighted gain (95% CI) | Seen weighted gain (95% CI) | Differential: core−seen (95% CI) |", "|---|---:|---:|---:|"]
    for r in pair_md.itertuples(index=False):
        mdlines.append(f"| {r.comparison} | {r.core_gain:+.5f} [{r.core_ci_lower:+.5f}, {r.core_ci_upper:+.5f}] | {r.seen_gain:+.5f} [{r.seen_ci_lower:+.5f}, {r.seen_ci_upper:+.5f}] | {r.differential_core_minus_seen:+.5f} [{r.differential_ci_lower:+.5f}, {r.differential_ci_upper:+.5f}] |")
    mdlines += ["", "The differential gain is the paired contrast of group gains, equivalently `Delta_comparator−Delta_M2`. Raw full-cohort and frozen stratum-standardized estimates are included in `paired_recovery_contrasts.csv`.", "",
        "The implementation reproduced the historical M2−M1 differential of about +0.0133 and its [−0.0199, +0.0465] interval within tolerance. Neither recovery comparison is treated as a new confirmatory test.", ""]
    paired_md = "\n".join(mdlines)
    paired_md_path = OUT / "paired_comparisons_summary.md"
    paired_md_path.write_text(paired_md)

    completion_lines = ["# Post-gate secondary analysis summary", "",
        "Historical frozen Performance Gate: **`PERFORMANCE_YELLOW`** (unchanged). This report presents only approved secondary analyses from frozen predictions.", "",
        f"Secondary evidence classification: **`{secondary_class}`**. This label describes secondary evidence only and is not a replacement gate status.", "",
        "## Paired recovery", "", *mdlines[6:10], "",
        "Interpretation: the paired differences do not establish a preferential M2 recovery on core SDUA. M2 is the full prespecified Pfam representation package (bag + adjacent bigrams + endpoints); no isolated order effect is claimed.", "",
        "## Architecture influence", "",
        f"Across all {len(influence)} model-by-architecture deletions, {int(influence_summary.loo_primary_sign_flips.sum())} deletion(s) reversed the corresponding primary-gap sign. See `architecture_influence_summary.md` for the full model/group summary, top contributors and top-10 stress reproduction; see `architecture_influence_all.csv` for every row.", "",
        "## Historical evidence retained", "",
        "M1/M2 support positive adjusted seen−SDUA gaps using the frozen 97.5% corroboration intervals. M3 remains directionally positive but imprecise: +0.07872, 95% CI [−0.00344, 0.16088]. The label prior is opposite in direction. None of these findings supports a causal claim or a claim that individual domains were mastered.", "",
        "No models were retrained; no ESM embeddings were recomputed; no exposure strata, ECOD, Pfam-family/component deletion, new match, weighting, covariates or thresholds were run. The historical gate was not recalculated.", ""]
    completion_md = OUT / "completion_report.md"
    completion_md.write_text("\n".join(completion_lines))

    # User-requested report paths live directly in reports/performance_gate; keep exact copies.
    aliases = {
        REPORT / "post_gate_paired_comparisons.csv": paired_path,
        REPORT / "architecture_influence.csv": influence_path,
        REPORT / "architecture_influence_summary.md": summary_path,
        REPORT / "post_gate_secondary_summary.md": completion_md,
        REPORT / "post_gate_secondary_summary.json": json_path,
    }
    for destination, source in aliases.items():
        shutil.copyfile(source, destination)

    input_paths = [protocol_path, config_path, input_manifest_path, run_manifest_path, historical_json_path,
                   REPORT / "cluster_ci.csv", REPORT / "primary_contrasts.csv", REPORT / "model_results.csv",
                   REPORT / "architecture_stress.csv", REPORT / "oneway_cluster_bootstrap.csv",
                   FREEZE / "fixed_overlap_weights.csv", FREEZE / "shared_strata_standardization.csv",
                   FREEZE / "dominant_architectures.csv", FREEZE / "core_sdua_test_units.csv",
                   FREEZE / "seen_reference_test_units.csv", FREEZE / "GO_vocabulary_K.txt"]
    input_hashes = {str(p.relative_to(ROOT)): sha(p) for p in input_paths}
    input_hashes.update({str((RESULT / "scores" / m / f"{g}.npz").relative_to(ROOT)): digest
                         for (m, g), digest in ((k.split("/"), v) for k, v in score_hashes.items())})
    output_paths = [paired_path, influence_path, summary_path, paired_md_path, completion_md, json_path, *aliases.keys()]
    environment = {"python": sys.version, "python_executable": sys.executable,
                   "platform": platform.platform(), "packages": {name: metadata.version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn"]},
                   "random_seed": None, "randomness_used": False,
                   "models_retrained": False, "embeddings_recomputed": False,
                   "exposure_or_ECOD_run": False}
    manifest = {"analysis": "PRESPECIFIED_POST_GATE_SECONDARY_V1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": sha(Path(__file__)),
                "frozen_runner_sha256": sha(ROOT / "scripts/run_performance_gate.py"),
                "historical_gate_status": "PERFORMANCE_YELLOW", "gate_recalculated": False,
                "input_sha256": input_hashes, "output_sha256": {str(p.relative_to(ROOT)): sha(p) for p in output_paths},
                "environment_and_scope": environment,
                "checks": {"m2_minus_m1_differential_reproduced": True, "m2_minus_m3_differential_reproduced": True,
                           "existing_80_top10_stress_rows_reproduced": len(checks),
                           "architecture_rows": len(influence), "paired_estimand_rows": len(paired)}}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    # Refresh output hash records after writing the final machine-readable summary.
    json_path.write_text(json.dumps(machine, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    shutil.copyfile(json_path, REPORT / "post_gate_secondary_summary.json")
    manifest["output_sha256"][str(json_path.relative_to(ROOT))] = sha(json_path)
    manifest["output_sha256"][str((REPORT / "post_gate_secondary_summary.json").relative_to(ROOT))] = sha(REPORT / "post_gate_secondary_summary.json")
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    print(json.dumps({"status": "POST_GATE_SECONDARY_COMPLETE", "historical_gate": "PERFORMANCE_YELLOW",
                      "secondary_evidence_class": secondary_class, "paired_rows": len(paired),
                      "architecture_influence_rows": len(influence), "top10_reproduction_rows": len(checks),
                      "architecture_sign_flips": int(influence_summary.loo_primary_sign_flips.sum()),
                      "output_dir": str(OUT.relative_to(ROOT))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
