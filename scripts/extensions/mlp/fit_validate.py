"""Fit exactly one locked 650M MLP to original supervised train units."""
import csv
from datetime import datetime
import fcntl
import json
import os
import platform
import random
import sys
from time import perf_counter, process_time
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn

from build_input_lock import OUT, ROOT, FREEZE, PREFLIGHT, RESULTS, sha

sys.path.insert(0, str(ROOT / "scripts"))
from run_performance_gate import y_matrix

SEED = 1729
N_LABELS = 371
BATCH = 128
MAX_EPOCHS = 40
PATIENCE = 5


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def require(condition, error):
    if not condition:
        raise RuntimeError(error)


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def model_factory():
    return nn.Sequential(nn.Linear(1280, 256), nn.GELU(approximate="none"), nn.Dropout(p=0.2),
                         nn.Linear(256, 371)).to(dtype=torch.float32, device="cpu")


def load_split(role, labels, expected_n):
    manifest = pd.read_csv(ROOT / (FREEZE + f"supervised_{role}_units.csv"), dtype=str).fillna("")
    require(len(manifest) == expected_n and manifest.accession.is_unique, f"{role}: unit count or key uniqueness")
    require(manifest.sequence_sha256.is_unique and manifest.sequence_sha256.str.fullmatch(r"[a-f0-9]{64}").all(),
            f"{role}: sequence hash key")
    path = ROOT / (PREFLIGHT + f"artifacts/embeddings_650m/{role}/features.npz")
    with np.load(path, allow_pickle=False) as proof:
        require(np.array_equal(proof["accessions"], manifest.accession.to_numpy(dtype=str))
                and np.array_equal(proof["sequence_sha256"], manifest.sequence_sha256.to_numpy(dtype=str)),
                f"{role}: feature accession/sequence hash alignment")
        x = proof["embedding"]
    require(x.dtype == np.float32 and x.shape == (expected_n, 1280) and np.isfinite(x).all(),
            f"{role}: feature dtype, shape or finiteness")
    y = y_matrix(manifest, labels)
    require(y.shape == (expected_n, N_LABELS) and np.all(y.sum(1) > 0) and
            np.array_equal(y.sum(1), manifest.K_count.astype(int)), f"{role}: missing or misaligned positives")
    return manifest, x, y


def prevalence_and_ap(truth, logits):
    require(truth.shape == logits.shape and np.isfinite(logits).all(), "Validation scores invalid")
    ap = np.array([average_precision_score(row_y, row_s) for row_y, row_s in zip(truth, logits)], dtype=float)
    require(np.isfinite(ap).all(), "Validation AP nonfinite")
    return ap


def validate(model, features, truth):
    model.eval()
    with torch.inference_mode():
        scores = torch.cat([model(batch) for batch in features.split(BATCH)]).numpy()
    return scores, prevalence_and_ap(truth, scores)


def main():
    start = perf_counter()
    cpu_start = process_time()
    started_at = now()
    require(not (OUT / "validation_report.json").exists(), "A completed run is already present")
    lock_path = OUT / "input_lock.json"
    lock = json.loads(lock_path.read_text())
    require(lock["stage"] == "TRAIN_AND_VALIDATION_ONLY" and lock["seed"] == SEED, "Stage or seed mismatch")
    expected_cfg = dict(layers=[1280, 256, 371], gelu_approximate="none", dropout=0.2, lr=0.001,
                        weight_decay=0.01, betas=[0.9, 0.999], eps=1e-8, batch_size=BATCH,
                        max_epochs=MAX_EPOCHS, patience=PATIENCE, dtype="float32", device="cpu", torch_threads=2)
    require(lock["training"] == expected_cfg, "Configuration differs from lock")
    for path, receipt in lock["files"].items():
        if receipt["role"] != "future_test_digest_only":
            require(sha(ROOT / path) == receipt["sha256"], f"Input/code integrity check failed: {path}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    labels = (ROOT / (FREEZE + "GO_vocabulary_K.txt")).read_text().splitlines()
    require(len(labels) == len(set(labels)) == N_LABELS, "K is not the frozen 371 unique labels")
    train, x, yt = load_split("train", labels, 17839)
    validation, xv, yv = load_split("validation", labels, 3123)
    require(not set(train.sequence_sha256) & set(validation.sequence_sha256), "Cross-split sequence duplication")
    comparator = joblib.load(ROOT / (RESULTS + "head_esm2_650m.joblib"))
    require(comparator["K"] == labels, "Linear probe label order differs")
    scaler = comparator["scaler"]
    require(scaler.n_features_in_ == 1280 and scaler.n_samples_seen_ == len(train) and
            scaler.with_mean and scaler.with_std, "Frozen scaler dimensions or settings differ")
    check_scaler = StandardScaler().fit(x)
    for field in ("mean_", "var_", "scale_"):
        require(np.allclose(getattr(check_scaler, field), getattr(scaler, field), rtol=0, atol=1e-12),
                f"Linear scaler {field} does not reproduce from frozen train only")
    features = torch.from_numpy(np.ascontiguousarray(scaler.transform(x)))
    val_features = torch.from_numpy(np.ascontiguousarray(scaler.transform(xv)))
    require(features.dtype == val_features.dtype == torch.float32 and torch.isfinite(features).all() and
            torch.isfinite(val_features).all(), "Standardized features nonfinite or wrong dtype")
    targets = torch.from_numpy(yt.astype(np.float32))
    with np.load(ROOT / (RESULTS + "validation_scores.npz"), allow_pickle=False) as reference:
        require(np.array_equal(reference["accessions"], validation.accession.to_numpy(dtype=str)) and
                np.array_equal(reference["K"], labels) and np.array_equal(reference["y"], yv),
                "Linear validation accession, K order or truth mismatch")
        linear_ap = prevalence_and_ap(yv, reference["pred"])
        require(np.allclose(linear_ap, reference["per_protein_ap"], rtol=0, atol=1e-12),
                "Linear validation AP differs from archived scores")
    model = model_factory()
    criterion = nn.BCEWithLogitsLoss(reduction="mean")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                                  weight_decay=0.01)
    model_path = OUT / "selected_checkpoint.pt"
    log_path = OUT / "epoch_metrics.tsv"
    fields = ("epoch", "train_bce", "validation_mean_protein_ap", "became_best", "no_improvement_epochs",
              "fit_seconds", "validation_seconds")
    best_mean, best_epoch, stale_epochs = -np.inf, 0, 0
    stop_reason = "max_epochs"
    fit_seconds = 0.0
    validation_seconds = 0.0
    checked_input_seconds = perf_counter() - start
    print(f"{now()} verified original train and validation inputs; starting one CPU FP32 fit", flush=True)
    with log_path.open("x", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for epoch in range(1, MAX_EPOCHS + 1):
            epoch_start = perf_counter()
            model.train()
            loss_sum = 0.0
            for idx in torch.randperm(len(train), generator=generator).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(features[idx]), targets[idx])
                require(torch.isfinite(loss), f"Nonfinite training loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach()) * len(idx)
            train_seconds = perf_counter() - epoch_start
            validation_start = perf_counter()
            scores, ap = validate(model, val_features, yv)
            val_duration = perf_counter() - validation_start
            mean_ap = float(ap.mean())
            improved = mean_ap > best_mean
            if improved:
                best_mean, best_epoch, stale_epochs = mean_ap, epoch, 0
                best_scores = scores.copy()
                tmp = model_path.with_suffix(".tmp")
                torch.save(dict(model_state_dict=model.state_dict(), K=labels, epoch=epoch,
                                validation_mean_protein_ap=mean_ap, seed=SEED, training=expected_cfg,
                                standardizer_source=RESULTS + "head_esm2_650m.joblib",
                                standardizer_source_sha256=lock["files"][RESULTS + "head_esm2_650m.joblib"]["sha256"],
                                input_lock_sha256=sha(lock_path)), tmp)
                os.replace(tmp, model_path)
            else:
                stale_epochs += 1
            fit_seconds += train_seconds
            validation_seconds += val_duration
            row = dict(epoch=epoch, train_bce=loss_sum / len(train), validation_mean_protein_ap=mean_ap,
                       became_best=improved, no_improvement_epochs=stale_epochs, fit_seconds=train_seconds,
                       validation_seconds=val_duration)
            writer.writerow(row)
            log.flush()
            print(f"{now()} epoch {epoch} loss={row['train_bce']:.6f} val_AP={mean_ap:.8f}"
                  f" best_epoch={best_epoch} stale={stale_epochs}", flush=True)
            if stale_epochs >= PATIENCE:
                stop_reason = "validation_patience"
                break
    selected = torch.load(model_path, map_location="cpu", weights_only=True)
    require(selected["epoch"] == best_epoch and selected["K"] == labels, "Saved checkpoint metadata differs")
    reloaded = model_factory()
    reloaded.load_state_dict(selected["model_state_dict"], strict=True)
    scores, ap = validate(reloaded, val_features, yv)
    require(np.array_equal(scores, best_scores) and float(ap.mean()) == best_mean,
            "Reloaded checkpoint failed exact validation reproduction")
    out_scores = OUT / "selected_validation_scores.npz"
    temp = out_scores.with_suffix(".tmp.npz")
    np.savez_compressed(temp, accessions=validation.accession.to_numpy(dtype=str),
                        sequence_sha256=validation.sequence_sha256.to_numpy(dtype=str), K=np.asarray(labels),
                        y=yv, logits=scores, per_protein_ap=ap, linear_per_protein_ap=linear_ap)
    os.replace(temp, out_scores)
    with np.load(out_scores, allow_pickle=False) as validated:
        require(np.array_equal(validated["logits"], scores) and np.array_equal(validated["y"], yv) and
                np.array_equal(validated["accessions"], validation.accession.to_numpy(dtype=str)) and
                np.array_equal(validated["sequence_sha256"], validation.sequence_sha256.to_numpy(dtype=str)) and
                np.array_equal(validated["K"], labels), "Persisted validation alignment failed")
    report = dict(status="TRAIN_VALIDATION_COMPLETE_TEST_UNSCORED", started_at=started_at, completed_at=now(),
                  train_units=len(train), validation_units=len(validation), K_labels=len(labels),
                  selected_epoch=best_epoch, evaluated_epochs=epoch, stop_reason=stop_reason,
                  parameters=sum(p.numel() for p in model.parameters()), seed=SEED,
                  validation_protein_mean_AP=best_mean, linear_validation_protein_mean_AP=float(linear_ap.mean()),
                  validation_paired_mean_AP_change_MLP_minus_linear=float((ap - linear_ap).mean()),
                  validation_logits_shape=list(scores.shape), selected_checkpoint_exact_reload_pass=True,
                  scaler_rederived_from_train_with_absolute_tolerance=1e-12,
                  feature_vectors_reused=len(train) + len(validation), features_newly_extracted=0,
                  test_payload_read=False, test_predictions_computed=False,
                  input_preparation_seconds=checked_input_seconds, fit_cpu_wall_seconds=fit_seconds,
                  epoch_validation_wall_seconds=validation_seconds,
                  stage_total_wall_seconds=perf_counter() - start,
                  stage_process_cpu_seconds=process_time() - cpu_start,
                  environment=dict(python=platform.python_version(), torch=str(torch.__version__),
                                   sklearn=sklearn.__version__, numpy=np.__version__, device="CPU",
                                   execution_dtype="float32", threads=torch.get_num_threads()),
                  sha256={f.name: sha(f) for f in (lock_path, model_path, log_path, out_scores)})
    atomic_json(OUT / "validation_report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with (OUT / "validation.flock").open("w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
