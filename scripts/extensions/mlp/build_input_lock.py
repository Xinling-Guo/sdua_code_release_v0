"""Create the input lock from existing freeze and ESM2-650M receipts."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FREEZE = "plan/performance_gate_v1/"
PREFLIGHT = "reports/esm2_650m_gpu_preflight/"
RESULTS = "results/esm2_650m_supplementary/"


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return str(path.relative_to(ROOT))


def read(relative_name):
    return json.loads((ROOT / relative_name).read_text())


def main():
    lock_path = OUT / "input_lock.json"
    if lock_path.exists():
        raise FileExistsError(lock_path)
    freeze = read(FREEZE + "input_manifest.json")["outputs_sha256"]
    result = read(PREFLIGHT + "final_execution_manifest.json")
    assert result["status"] == "POST_GATE_SUPPLEMENTARY_MODEL_EVALUATION_COMPLETE"
    source = result["key_hashes"]
    previous_validation = read(PREFLIGHT + "validation_probe_report.json")
    hashes = {}

    def add(path, role, expected=None):
        actual = sha(ROOT / path)
        if expected is not None and actual != expected:
            raise ValueError(f"Digest mismatch for {path}: actual={actual}, expected={expected}")
        hashes[path] = dict(sha256=actual, role=role, expected_source_digest=expected)

    for name in ("supervised_train_units.csv", "supervised_validation_units.csv", "GO_vocabulary_K.txt",
                 "core_sdua_test_units.csv", "seen_reference_test_units.csv", "fixed_overlap_weights.csv"):
        path = FREEZE + name
        add(path, "training_input" if name.startswith(("supervised", "GO")) else "future_test_digest_only",
            freeze[path])
    for role, expected in (("train", source["train_matrix"]), ("validation", source["validation_matrix"]),
                           ("core", source["core_features"]), ("seen", source["seen_features"])):
        add(PREFLIGHT + f"artifacts/embeddings_650m/{role}/features.npz",
            "training_input" if role in {"train", "validation"} else "future_test_digest_only", expected)
    add(RESULTS + "head_esm2_650m.joblib", "training_input_trusted_scaler", source["head"])
    add(RESULTS + "validation_scores.npz", "validation_linear_comparator",
        previous_validation["validation_scores_sha256"])
    for group in ("core", "seen"):
        add(RESULTS + f"{group}_scores.npz", "future_test_digest_only", source[f"{group}_scores"])
    add(PREFLIGHT + "validation_probe_report.json", "source_receipt", source["validation_report"])
    add(PREFLIGHT + "test_stage_lock.json", "source_receipt", source["test_lock"])
    for path in (FREEZE + "input_manifest.json", PREFLIGHT + "final_execution_manifest.json",
                 "scripts/run_performance_gate.py", "reports/final_minor_verification/independent_cgm_validation.py",
                 "reports/final_minor_verification/corrected_results/recompute_650m_paired_ci.py"):
        add(path, "source_receipt_or_code")
    for name in ("validation_protocol.md", "fit_validate.py", "build_input_lock.py"):
        add(relative(OUT / name), "extension_lock_or_code")
    lock = {
        "locked_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "stage": "TRAIN_AND_VALIDATION_ONLY",
        "analysis_status": "POST_OUTCOME_EXPLORATORY_EXTENSION",
        "historical_confirmatory_identity": "ESM2-8M",
        "seed": 1729,
        "training": {"layers": [1280, 256, 371], "gelu_approximate": "none", "dropout": 0.2,
                     "lr": 0.001, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8,
                     "batch_size": 128, "max_epochs": 40, "patience": 5,
                     "dtype": "float32", "device": "cpu", "torch_threads": 2},
        "selection": "Earliest epoch with strictly highest validation protein-mean AP, no other search",
        "future_main_contrast": "(seen-SDUA)_MLP - (seen-SDUA)_linear",
        "test_payload_read": False,
        "files": hashes,
    }
    with lock_path.open("x") as handle:
        json.dump(lock, handle, indent=2)
        handle.write("\n")
    print(relative(lock_path), sha(lock_path), flush=True)


if __name__ == "__main__":
    main()
