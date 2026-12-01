#!/usr/bin/env python3
"""Freeze existing Amendment 002 inputs only; no embeddings, predictors, or search."""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports/full_scale"
P = ROOT / "data/processed/full_scale"
DEST = ROOT / "plan/performance_gate_v1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    # Rerunning this command verifies the freeze rather than replacing it.
    manifest_path = DEST / "input_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for section in ("inputs_sha256", "outputs_sha256"):
            for relative, expected in old[section].items():
                if sha(ROOT / relative) != expected:
                    raise SystemExit(f"FROZEN_INPUT_DRIFT: {relative}")
        print("FROZEN_INPUTS_VERIFIED; no files replaced")
        return

    inputs = [
        P / "full_scale_split_representatives.tsv.gz",
        P / "full_scale_go_label_support.csv.gz",
        ROOT / "data/interim/full_scale/labels_propagated.tsv.gz",
        R / "core_sdua_accession_units.csv",
        R / "seen_reference_accession_units.csv",
        R / "fixed_adjustment_weights.csv",
        R / "core_sdua_common_support.csv",
        R / "targeted_design_diagnostics.json",
        ROOT / "plan/protocol_amendment_002_core_sdua.md",
        ROOT / "plan/performance_gate_protocol_v1.md",
        ROOT / "configs/performance_gate_v1.json",
        Path(__file__),
    ]
    reps = pd.read_csv(inputs[0], sep="\t", dtype=str)
    supports = pd.read_csv(inputs[1])
    ks = supports[(supports.split_type == "low_identity") &
                  supports.in_K.astype(str).str.lower().isin(["true", "1"])]
    K = sorted(set(ks.go_id))
    assert len(K) == 371
    labels = pd.read_csv(inputs[2], sep="\t", dtype=str)
    kl = labels[labels.go_id.isin(K)].drop_duplicates(["accession", "go_id"])
    labelsets = kl.groupby("accession").go_id.apply(set).to_dict()
    train = reps[(reps.split == "train") & reps.accession.isin(labelsets)].copy()
    val = reps[(reps.split == "validation") & reps.accession.isin(labelsets)].copy()
    core = pd.read_csv(inputs[3], dtype=str)
    seen = pd.read_csv(inputs[4], dtype=str)
    assert (len(train), len(val), len(core), len(seen)) == (17839, 3123, 406, 466)
    assert set(core.architecture).isdisjoint(set(train.architecture) | set(val.architecture))
    assert set(seen.architecture) <= set(train.architecture)
    assert core.architecture.nunique() == 235
    assert core.is_fragment_flag.eq("0").all() and seen.is_fragment_flag.eq("0").all()
    families = set().union(*(set(a.split("|")) for a in train.architecture))
    assert all(set(a.split("|")) <= families for a in core.architecture)
    groups = {"supervised_train": train, "supervised_validation": val,
              "core_sdua_test": core, "seen_reference_test": seen}
    ids = [set(x.accession) for x in groups.values()]
    assert all(ids[i].isdisjoint(ids[j]) for i in range(4) for j in range(i))
    assert set(train.low_identity_component).isdisjoint(set(val.low_identity_component))
    assert set(train.low_identity_component).isdisjoint(set(core.low_identity_component) | set(seen.low_identity_component))
    assert set(val.low_identity_component).isdisjoint(set(core.low_identity_component) | set(seen.low_identity_component))
    DEST.mkdir(parents=True, exist_ok=True)
    output_paths = []
    stats = {}
    for name, data in groups.items():
        data = data.copy().sort_values("accession")
        data["K_labels"] = data.accession.map(lambda a: "|".join(sorted(labelsets[a])))
        data["K_count"] = data.accession.map(lambda a: len(labelsets[a]))
        dest = DEST / f"{name}_units.csv"
        data.to_csv(dest, index=False)
        output_paths.append(dest)
        stats[name] = {
            "units": len(data),
            "observed_K_labels": len(set().union(*(labelsets[a] for a in data.accession))),
            "residues": int(data.length.astype(int).sum()),
            "max_length": int(data.length.astype(int).max()),
            "over_1022": int(data.length.astype(int).gt(1022).sum()),
        }
    corelabels = set().union(*(labelsets[a] for a in core.accession))
    seenlabels = set().union(*(labelsets[a] for a in seen.accession))
    sharedlabels = sorted(corelabels & seenlabels)
    assert (len(corelabels), len(seenlabels), len(sharedlabels)) == (261, 222, 187)
    for name, codes in [("GO_vocabulary_K.txt", K), ("shared_187_GO_labels.txt", sharedlabels)]:
        path = DEST / name
        path.write_text("\n".join(codes) + "\n")
        output_paths.append(path)
    weights = pd.read_csv(inputs[5])
    assert set(weights.accession) == set(core.accession) | set(seen.accession)
    assert (weights.groupby("group").overlap_weight.apply(lambda w: int((w > 0).sum())).to_dict()
            == {"core_sdua": 404, "seen_reference": 466})
    frozen_weights = DEST / "fixed_overlap_weights.csv"
    shutil.copyfile(inputs[5], frozen_weights)
    output_paths.append(frozen_weights)
    cells = weights[weights.overlap_weight > 0].groupby(["stratum", "group"]).size().unstack(fill_value=0)
    assert len(cells) == 12
    cells["core_standardization_mass"] = cells.core_sdua / 404
    path = DEST / "shared_strata_standardization.csv"
    cells.reset_index().to_csv(path, index=False)
    output_paths.append(path)
    dominant = []
    for name, data in [("core_sdua", core), ("seen_reference", seen)]:
        for arch, count in sorted(Counter(data.architecture).items(), key=lambda kv: (-kv[1], kv[0]))[:10]:
            dominant.append({"group": name, "architecture": arch, "n": count})
    path = DEST / "dominant_architectures.csv"
    pd.DataFrame(dominant).to_csv(path, index=False)
    output_paths.append(path)
    allunits = pd.concat(list(groups.values()), ignore_index=True)
    windows = sum(1 if int(n) <= 1022 else len(set(list(range(0, int(n) - 1022 + 1, 512)) + [int(n) - 1022]))
                  for n in allunits.length)
    stats["embedding_total"] = {"units": len(allunits), "residues": int(allunits.length.astype(int).sum()),
                                "windows": int(windows), "float32_mean_embedding_bytes": int(len(allunits) * 320 * 4)}
    shared_set = set(sharedlabels)
    stats["shared_label_secondary"] = {
        name: int(sum(bool(labelsets[a] & shared_set) for a in data.accession))
        for name, data in [("core_sdua", core), ("seen_reference", seen)]
    }
    payload = {"protocol": "PERFORMANCE_GATE_V1", "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
               "status": "FROZEN_NOT_RUN", "decision": "FREEZE_AND_RUN_PERFORMANCE_GATE",
               "counts": stats,
               "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in inputs},
               "outputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in output_paths},
               "large_input_provenance": {
                   "sequence_hits_sha256_from_prior_completed_scan": "df464ec78ff8f9659ecbcb939f76de17acb6218e0bb9853feab7515b72712ed6",
                   "sequence_hits_not_reread_or_recomputed_in_this_freeze": True,
                   "sequence_source": "data/interim/full_scale/proteins.tsv.gz; executor must verify every frozen unit SHA256 before encoding"}}
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": payload["status"], "counts": stats}, ensure_ascii=False))


if __name__ == "__main__":
    main()
