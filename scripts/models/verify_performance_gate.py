#!/usr/bin/env python3
"""S0: verify the frozen SDUA Performance Gate inputs before model execution."""
from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "plan/performance_gate_v1"
REPORTS = ROOT / "reports/performance_gate"
REPORTS.mkdir(parents=True, exist_ok=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "NOT_INSTALLED"


def record(checks: list, key: str, condition: bool, observed, expected) -> None:
    checks.append({"check": key, "status": "PASS" if condition else "FAIL",
                   "observed": observed, "expected": expected})


def main() -> int:
    config = json.loads((ROOT / "configs/performance_gate_v1.json").read_text())
    manifest_path = FREEZE / "input_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    checks = []
    for section in ("inputs_sha256", "outputs_sha256"):
        for relative, expected in manifest[section].items():
            p = ROOT / relative
            got = sha(p) if p.is_file() else "MISSING"
            record(checks, f"sha256:{relative}", got == expected, got, expected)

    files = {
        "train": FREEZE / "supervised_train_units.csv",
        "validation": FREEZE / "supervised_validation_units.csv",
        "core": FREEZE / "core_sdua_test_units.csv",
        "seen": FREEZE / "seen_reference_test_units.csv",
    }
    frames = {k: pd.read_csv(p, dtype=str) for k, p in files.items()}
    expected_counts = {"train": 17839, "validation": 3123, "core": 406, "seen": 466}
    for k, df in frames.items():
        record(checks, f"cohort_count:{k}", len(df) == expected_counts[k], len(df), expected_counts[k])
        record(checks, f"unique_accessions:{k}", df.accession.is_unique,
               int(df.accession.nunique()), len(df))
        record(checks, f"unique_sequence_units:{k}", df.sequence_sha256.is_unique,
               int(df.sequence_sha256.nunique()), len(df))
        record(checks, f"split_assignment:{k}", set(df.split) == {"train" if k == "train" else "validation" if k == "validation" else "test"},
               sorted(set(df.split)), k)
        record(checks, f"labels_nonempty:{k}", df.K_labels.fillna("").ne("").all(),
               int(df.K_labels.fillna("").ne("").sum()), len(df))

    K = (FREEZE / "GO_vocabulary_K.txt").read_text().splitlines()
    shared = (FREEZE / "shared_187_GO_labels.txt").read_text().splitlines()
    record(checks, "frozen_K_size", len(K) == 371 and len(set(K)) == 371,
           {"n": len(K), "unique": len(set(K))}, {"n": 371, "unique": 371})
    record(checks, "shared_GO_size", len(shared) == 187 and set(shared) <= set(K),
           {"n": len(shared), "subset_K": set(shared) <= set(K)}, {"n": 187, "subset_K": True})
    core, seen, train, val = (frames[x] for x in ("core", "seen", "train", "validation"))
    train_arch = set(train.architecture)
    val_arch = set(val.architecture)
    record(checks, "core_architecture_unseen_train", not bool(set(core.architecture) & train_arch),
           len(set(core.architecture) & train_arch), 0)
    record(checks, "core_architecture_unseen_train_and_validation",
           not bool(set(core.architecture) & (train_arch | val_arch)),
           len(set(core.architecture) & (train_arch | val_arch)), 0)
    record(checks, "seen_architecture_seen_train", set(seen.architecture) <= train_arch,
           len(set(seen.architecture) - train_arch), 0)
    train_families = set().union(*(set(a.split("|")) for a in train.architecture))
    absent_components = sorted({pf for a in core.architecture for pf in a.split("|")} - train_families)
    record(checks, "all_core_components_seen_in_actual_supervised_train",
           len(absent_components) == 0, absent_components[:20], [])
    record(checks, "fragment_exclusion", core.is_fragment_flag.eq("0").all() and seen.is_fragment_flag.eq("0").all(),
           {"core_fragments": int(core.is_fragment_flag.ne("0").sum()),
            "seen_fragments": int(seen.is_fragment_flag.ne("0").sum())}, {"both": 0})

    groups = [set(frames[k].accession) for k in files]
    pairwise_accession_overlap = {f"{a}/{b}": len(groups[i] & groups[j])
                                 for i, a in enumerate(files) for j, b in enumerate(files) if i < j}
    record(checks, "no_accession_leakage", not any(pairwise_accession_overlap.values()),
           pairwise_accession_overlap, "all zero")
    hashes = [set(frames[k].sequence_sha256) for k in files]
    pairwise_hash_overlap = {f"{a}/{b}": len(hashes[i] & hashes[j])
                             for i, a in enumerate(files) for j, b in enumerate(files) if i < j}
    record(checks, "no_sequence_unit_leakage", not any(pairwise_hash_overlap.values()),
           pairwise_hash_overlap, "all zero")
    comps = {k: set(frames[k].low_identity_component) for k in files}
    forbidden_component_overlap = {
        "train/validation": len(comps["train"] & comps["validation"]),
        "train/test": len(comps["train"] & (comps["core"] | comps["seen"])),
        "validation/test": len(comps["validation"] & (comps["core"] | comps["seen"])),
    }
    record(checks, "no_lowID_component_split_leakage",
           not any(forbidden_component_overlap.values()), forbidden_component_overlap, "all zero")

    weight_path = FREEZE / "fixed_overlap_weights.csv"
    weights = pd.read_csv(weight_path)
    expected_weight_ids = set(core.accession) | set(seen.accession)
    actual_weight_ids = set(weights.accession)
    record(checks, "fixed_weight_unit_ids", actual_weight_ids == expected_weight_ids,
           {"n": len(actual_weight_ids), "missing": len(expected_weight_ids - actual_weight_ids),
            "extra": len(actual_weight_ids - expected_weight_ids)}, {"n": 872, "missing": 0, "extra": 0})
    positive = weights[weights.overlap_weight > 0]
    positive_counts = positive.groupby("group").size().to_dict()
    record(checks, "fixed_weight_positive_counts", positive_counts == {"core_sdua": 404, "seen_reference": 466},
           positive_counts, {"core_sdua": 404, "seen_reference": 466})
    ess = positive.groupby("group").overlap_weight.apply(lambda w: w.sum() ** 2 / (w.pow(2).sum())).to_dict()
    record(checks, "fixed_weight_ESS_matches_design", abs(ess.get("core_sdua", 0)-331.8) < .2 and abs(ess.get("seen_reference", 0)-362.8) < .2,
           ess, {"core_sdua": 331.8, "seen_reference": 362.8, "tolerance": .2})
    diag = json.loads((ROOT / "reports/full_scale/targeted_design_diagnostics.json").read_text())["analysis"]["fixed_adjustment"]
    record(checks, "design_balance_record", abs(diag["max_abs_weighted_smd"]-.1165675020) < 1e-8 and
           abs(diag["minimum_ESS_fraction"]-.7785212137) < 1e-8,
           {"max_abs_weighted_smd": diag["max_abs_weighted_smd"],
            "minimum_ESS_fraction": diag["minimum_ESS_fraction"]},
           {"max_abs_weighted_smd": .1165675020, "minimum_ESS_fraction": .7785212137})

    # Verify the actual raw sequence bytes represented by each frozen sequence hash.
    protein_path = ROOT / "data/interim/full_scale/proteins.tsv.gz"
    seqs = pd.read_csv(protein_path, sep="\t", usecols=["accession", "sequence"], dtype=str)
    seqs = seqs[seqs.accession.isin(set().union(*(set(x.accession) for x in frames.values())))].copy()
    seqs["observed_sha256"] = seqs.sequence.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    expected_hash = {r.accession: r.sequence_sha256 for df in frames.values()
                     for r in df[["accession", "sequence_sha256"]].itertuples(index=False)}
    observed_hash = dict(zip(seqs.accession, seqs.observed_sha256))
    mismatches = sorted(a for a, h in expected_hash.items() if observed_hash.get(a) != h)
    record(checks, "source_sequence_SHA256", len(mismatches) == 0,
           {"matched": len(expected_hash)-len(mismatches), "mismatches": mismatches[:10]},
           {"matched": 21834, "mismatches": 0})

    torch_status = "NOT_INSTALLED"
    cuda_runtime = "NOT_TESTED"
    try:
        import torch
        torch_status = torch.__version__
        cuda_runtime = {"available": torch.cuda.is_available(), "device_count": torch.cuda.device_count(),
                        "torch_cuda": torch.version.cuda}
    except Exception as exc:
        cuda_runtime = f"unavailable: {type(exc).__name__}: {exc}"
    gpu = "NOT_FOUND"
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], check=True, capture_output=True,
                             text=True, timeout=15).stdout.strip()
    except Exception as exc:
        gpu = f"unavailable: {type(exc).__name__}: {exc}"
    environment = {
        "utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
        "python_executable": sys.executable, "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "packages": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "torch", "fair-esm"]},
        "torch_runtime_version": torch_status, "torch_cuda_runtime": cuda_runtime, "nvidia_smi": gpu,
        "seed": 1729,
    }
    hard_failures = [x for x in checks if x["status"] == "FAIL"]
    result = {"protocol": "PERFORMANCE_GATE_V1", "stage": "S0_VERIFY",
              "status": "PERFORMANCE_GATE_ABORTED" if hard_failures else "S0_PASS",
              "hard_failure_count": len(hard_failures), "checks": checks,
              "environment": environment, "outputs": {"core": 406, "seen": 466,
              "supervised_train": 17839, "supervised_validation": 3123, "K": len(K)},
              "performance_execution_started": False}
    (REPORTS / "performance_gate_verify.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# Performance Gate S0 verification", "", f"Status: **`{result['status']}`**", "",
             "All frozen input and output hashes, cohort, architecture, fragment, sequence and weighting checks are listed below.", "",
             f"Hard failures: **{len(hard_failures)}**", "",
             "| Check | Status | Observed | Expected |", "|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['check']} | {c['status']} | `{json.dumps(c['observed'], ensure_ascii=False)}` | `{json.dumps(c['expected'], ensure_ascii=False)}` |")
    lines += ["", "## Environment", "", "```json", json.dumps(environment, ensure_ascii=False, indent=2), "```", "",
              "No predictor, embedding, or training stage was started during S0.", ""]
    (REPORTS / "performance_gate_verify.md").write_text("\n".join(lines))
    print(json.dumps({"status": result["status"], "hard_failures": hard_failures,
                      "environment": environment}, ensure_ascii=False))
    return 1 if hard_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
