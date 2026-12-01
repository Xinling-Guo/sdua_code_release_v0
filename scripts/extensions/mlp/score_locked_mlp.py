"""Score the selected epoch exactly once after the independent Pfam equivalence gate."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch

from audit_common import (FREEZE, MLP, OUT, ROOT, ROLE_FILES, certified_archive,
                          digest, now, read_json, require, write_json)

sys.path.insert(0, str(MLP))
from fit_validate import model_factory, validate, prevalence_and_ap, y_matrix

sys.path.insert(0, str(ROOT / "reports/final_minor_verification/corrected_results"))
from aligned_cgm import checked_cohort, keyed_reorder

sys.path.insert(0, str(ROOT / "reports/final_minor_verification"))
from independent_cgm_validation import cgm_gap
from run_performance_gate import cgm

SUP = ROOT / "results/esm2_650m_supplementary"
FEATURES = ROOT / "reports/esm2_650m_gpu_preflight/artifacts/embeddings_650m"
GROUP = {"core": "core_sdua", "seen": "seen_reference"}
DEST = MLP / "official_pfam_verified_test"


def safe_cgm(values, groups, a, comp, w, point):
    result = cgm(values, groups, a, comp, w, alpha=.05)
    result["estimate"] = point
    if result["status"] == "OK":
        half = result["critical_value"] * result["se"]
        result.update(ci_lower=point-half, ci_upper=point+half, ci_halfwidth=half)
    for field, value in list(result.items()):
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            result[field] = None
    return result


def gap(core, seen, c, s):
    wc, ws = c["w"], s["w"]
    mc = float(np.average(core, weights=wc))
    ms = float(np.average(seen, weights=ws))
    arch = np.r_[c["architecture"], s["architecture"]]
    comp = np.r_[c["component"], s["component"]]
    score = np.r_[-(core-mc), seen-ms]
    group = np.r_[np.zeros(len(core), int), np.ones(len(seen), int)]
    w = np.r_[wc/wc.sum(), ws/ws.sum()]
    result = safe_cgm(score, group, arch, comp, w, ms-mc)
    if result["status"] == "OK":
        independent = cgm_gap(core, seen, wc, ws, c["architecture"], s["architecture"],
                              c["component"], s["component"])
        compare = ["variance", "se", "df", "ci_lower", "ci_upper", "V_arch", "V_component", "V_intersection"]
        require(all(abs(result[field]-independent[field]) <= 1e-12 for field in compare) and
                abs(result["estimate"]-independent["gap_seen_minus_core"]) <= 1e-12, "Independent CGM mismatch")
        result.update(independent_CGM_check="PASS", G_intersection=independent["G_intersection"])
    else:
        result["independent_CGM_check"] = "INTERVAL_INCONCLUSIVE"
    return result


def group_diff(packet, weight):
    d = packet["delta"]
    point = float(np.average(d, weights=weight))
    return safe_cgm(d-point, np.zeros(len(d), int), packet["architecture"], packet["component"],
                    weight/weight.sum(), point)


def inputs(role, weights, labels, scaler):
    units = pd.read_csv(FREEZE / ROLE_FILES[role], dtype=str, keep_default_na=False)
    require(len(units) == {"core": 406, "seen": 466}[role] and units.accession.is_unique and
            units.sequence_sha256.is_unique, f"Frozen unit identities {role}")
    group_weights = checked_cohort(units, weights, GROUP[role])
    for col in ("architecture", "low_identity_component", "sequence_sha256"):
        require(np.array_equal(weights.set_index("accession").loc[units.accession, col], units[col]),
                f"Weight and manifest {col} alignment for {role}")
    w = group_weights.overlap_weight.to_numpy(float)
    require(np.isfinite(w).all() and (w >= 0).all() and
            int((w > 0).sum()) == (404 if role == "core" else 466), f"Frozen weights for {role}")
    keys = units.accession.to_numpy(dtype=str)
    seq = units.sequence_sha256.to_numpy(dtype=str)
    y = y_matrix(units, labels)
    with np.load(FEATURES / role / "features.npz", allow_pickle=False) as features:
        require(np.array_equal(features["accessions"], keys) and np.array_equal(features["sequence_sha256"], seq),
                f"650M features are not keyed/aligned for {role}")
        x = features["embedding"]
    require(x.shape == (len(units), 1280) and x.dtype == np.float32 and np.isfinite(x).all(),
            f"Frozen embedding shape/dtype for {role}")
    x = torch.from_numpy(np.ascontiguousarray(scaler.transform(x)))
    require(x.dtype == torch.float32 and torch.isfinite(x).all(), f"Standardized features invalid for {role}")
    with np.load(SUP / f"{role}_scores.npz", allow_pickle=False) as linear:
        ids = linear["accessions"].astype(str)
        actual_y = keyed_reorder(ids, linear["y"], keys, role)
        linear_p = keyed_reorder(ids, linear["pred"], keys, role)
        require(np.array_equal(actual_y, y) and np.array_equal(linear["K"], labels), f"Frozen linear truth for {role}")
        lap = prevalence_and_ap(y, linear_p)
        require(np.allclose(lap, keyed_reorder(ids, linear["per_protein_ap"], keys, role), rtol=0, atol=1e-12),
                f"Archived linear AP mismatch for {role}")
    return dict(accessions=keys, sequence_sha256=seq, architecture=units.architecture.to_numpy(str),
                component=units.low_identity_component.to_numpy(str), w=w, y=y, linear=lap, x=x)


def main():
    started = perf_counter()
    archive, receipt = certified_archive()
    gate_path = OUT / "impact/publication_impact.json"
    gate = read_json(gate_path)
    require(gate["status"] == "ORIGINAL_PAPER_INPUTS_VERIFIED_IDENTICAL" and
            gate["MLP_next_action"] == "ORIGINAL_TEST_SCORING_AUTHORIZED" and
            gate["official_archive_sha256"] == receipt["sha256"], "Pfam publication equivalence gate not passed")
    DEST.mkdir(exist_ok=True)
    if (DEST / "test_results.json").exists():
        completed = read_json(DEST / "test_results.json")
        require(completed["gate_sha256"] == digest(gate_path), "Previously scored test uses a different gate")
        return
    require(not (DEST / "scoring_started.json").exists(), "Existing scoring attempt requires diagnostic before reuse")
    lock = read_json(MLP / "input_lock.json")
    training = read_json(MLP / "validation_report.json")
    code = Path(__file__).resolve()
    launch = read_json(OUT / "audit_lock.json")
    require(launch["code_sha256"][code.name] == digest(code), "Scoring code differs from the prepared audit lock")
    for path, r in lock["files"].items():
        require(digest(ROOT / path) == r["sha256"], f"Locked input/code drift: {path}")
    path = MLP / "selected_checkpoint.pt"
    require(digest(path) == training["sha256"][path.name], "MLP checkpoint digest drift")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    labels = (FREEZE / "GO_vocabulary_K.txt").read_text().splitlines()
    require(ck["epoch"] == training["selected_epoch"] == 17 and ck["K"] == labels and len(labels) == 371 and
            ck["input_lock_sha256"] == digest(MLP / "input_lock.json"), "Selected MLP was not the locked validation optimum")
    scorer = model_factory()
    scorer.load_state_dict(ck["model_state_dict"], strict=True)
    scaler = joblib.load(SUP / "head_esm2_650m.joblib")["scaler"]
    weights = pd.read_csv(FREEZE / "fixed_overlap_weights.csv", dtype={"accession": str}).fillna({"low_identity_component":""})
    require(weights.accession.is_unique, "Duplicate frozen weight keys")
    write_json(DEST / "scoring_started.json", dict(started_at=now(), gate_sha256=digest(gate_path),
                                                    checkpoint_sha256=digest(path), scoring_code_sha256=digest(code)))
    packets = {role: inputs(role, weights, labels, scaler) for role in GROUP}
    c, s = packets["core"], packets["seen"]
    require(not (set(c["sequence_sha256"]) & set(s["sequence_sha256"])), "Frozen core and seen overlap in sequence key")
    details = {}
    for role, data in packets.items():
        logits, ap = validate(scorer, data["x"], data["y"])
        data["mlp"] = ap
        data["delta"] = ap - data["linear"]
        w = data["w"]
        details[role] = dict(n=len(ap), positive_weight_n=int((w > 0).sum()), ess=float(w.sum()**2/(w@w)),
                             MLP_unweighted_AP=float(ap.mean()),
                             linear_unweighted_AP=float(data["linear"].mean()),
                             MLP_weighted_AP=float(np.average(ap, weights=w)),
                             linear_weighted_AP=float(np.average(data["linear"], weights=w)),
                             MLP_minus_linear_paired_raw_CI95=group_diff(data, np.ones(len(ap))),
                             MLP_minus_linear_paired_weighted_CI95=group_diff(data, w))
        np.savez_compressed(DEST / f"{role}_scores.npz", accessions=data["accessions"],
                            sequence_sha256=data["sequence_sha256"], K=np.asarray(labels), y=data["y"],
                            logits=logits, MLP_per_protein_AP=ap, linear_per_protein_AP=data["linear"],
                            overlap_weights=w, architecture=data["architecture"], sequence_component=data["component"])
    effects = {name: gap(c[name], s[name], c, s) for name in ("mlp", "linear", "delta")}
    require(abs(effects["delta"]["estimate"] - (effects["mlp"]["estimate"]-effects["linear"]["estimate"])) <= 1e-12,
            "Gap point estimate and paired gap change disagree")
    document = dict(status="POST_OUTCOME_EXPLORATORY_SINGLE_READOUT_EVALUATION_COMPLETE", completed_at=now(),
                    baseline="frozen ESM2-650M linear readout",
                    selected_mlp_epoch=17, gate_sha256=digest(gate_path), checkpoint_sha256=digest(path),
                    input_lock_sha256=digest(MLP / "input_lock.json"), code_sha256=digest(code),
                    groups=details, MLP_gap_CI95=effects["mlp"], linear_gap_CI95=effects["linear"],
                    paired_MLP_minus_linear_gap_change_CI95=effects["delta"],
                    transcript_wall_seconds=perf_counter()-started,
                    new_outputs_sha256={f"{role}_scores.npz": digest(DEST / f"{role}_scores.npz") for role in GROUP})
    write_json(DEST / "test_results.json", document)
    print(json.dumps(document, indent=2), flush=True)


if __name__ == "__main__":
    main()
