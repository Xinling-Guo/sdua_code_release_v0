#!/usr/bin/env python3
"""Parse official bulk Swiss-Prot and Pfam 39 files; build full architecture census."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/full_scale"
OUT = ROOT / "data/processed/full_scale"
INTER = ROOT / "data/interim/full_scale"
REPORT = ROOT / "reports/full_scale"
SPROT = RAW / "uniprot_2026_03/uniprot_sprot.dat.gz"
PFAM = ROOT / "data/raw/pfam39/Pfam-A.regions.tsv.gz"
PFAM_META = ROOT / "data/raw/pfam39/Pfam-A.hmm.dat.gz"
RELEASE = "UniProtKB/Swiss-Prot 2026_03 (2026-09-02)"
PFAM_RELEASE = "Pfam 39.0"

for path in (OUT, INTER, REPORT):
    path.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def parse_sprot():
    output = INTER / "proteins.tsv.gz"
    if output.exists():
        try:
            # A previous interrupted parse may leave a truncated gzip.  Reuse only
            # a fully readable cache; never treat a partial parse as a cohort.
            with gzip.open(output, "rb") as check:
                while check.read(8 * 1024 * 1024):
                    pass
            p = pd.read_csv(output, sep="\t", dtype={"accession": str, "taxid": str})
            if len(p) == p.accession.nunique():
                p.to_csv(OUT / "swissprot_manifest.tsv.gz", sep="\t", index=False, compression="gzip")
                return p
        except (EOFError, OSError, pd.errors.ParserError):
            pass
        output.unlink()
    with gzip.open(SPROT, "rt", encoding="utf-8", errors="replace") as fin, gzip.open(output, "wt", encoding="utf-8", newline="") as fout:
        writer = csv.writer(fout, delimiter="\t", lineterminator="\n")
        writer.writerow(["accession", "all_accessions", "entry_name", "sequence", "length", "taxid", "lineage", "gene_primary", "is_fragment", "sequence_md5"])
        rec = {"acs": [], "oc": [], "seq": [], "sq": False}
        for line in fin:
            if line.startswith("ID   "):
                rec["entry_name"] = line.split()[1]
                rec["is_fragment"] = "fragment" in line.lower()
            elif line.startswith("AC   "):
                rec["acs"].extend(x.strip().rstrip(";") for x in line[5:].split(";") if x.strip())
            elif line.startswith("OX   "):
                match = re.search(r"NCBI_TaxID=(\d+)", line)
                if match:
                    rec["taxid"] = match.group(1)
            elif line.startswith("OC   "):
                rec["oc"].append(line[5:].strip().rstrip(";"))
            elif line.startswith("GN   ") and "gene_primary" not in rec:
                match = re.search(r"\bName=([^; ]+)", line)
                if match:
                    rec["gene_primary"] = match.group(1)
            elif line.startswith("DE   Flags:") and "fragment" in line.lower():
                rec["is_fragment"] = True
            elif line.startswith("SQ   "):
                rec["sq"] = True
            elif rec.get("sq") and not line.startswith("//"):
                rec["seq"].append("".join(c for c in line if c.isalpha()).upper())
            if line.startswith("//"):
                seq = "".join(rec.get("seq", []))
                acs = rec.get("acs", [])
                if acs and seq:
                    writer.writerow([acs[0], "|".join(acs), rec.get("entry_name", ""), seq, len(seq), rec.get("taxid", ""),
                                     "; ".join(rec.get("oc", [])), rec.get("gene_primary", ""),
                                     int(bool(rec.get("is_fragment", False))), hashlib.md5(seq.encode("ascii")).hexdigest()])
                rec = {"acs": [], "oc": [], "seq": [], "sq": False}
    p = pd.read_csv(output, sep="\t", dtype={"accession": str, "taxid": str})
    if len(p) != p.accession.nunique():
        raise RuntimeError(f"DUPLICATE_PRIMARY_ACCESSION rows={len(p)} unique={p.accession.nunique()}")
    p.to_csv(OUT / "swissprot_manifest.tsv.gz", sep="\t", index=False, compression="gzip")
    return p


def pfam_types():
    types = {}
    pf = None
    typ = None
    with gzip.open(PFAM_META, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#=GF AC"):
                token = line.split()[2]
                pf = token.split(".")[0]
            elif line.startswith("#=GF TP"):
                typ = line.split("#=GF TP", 1)[1].strip()
            elif line.strip() == "//":
                if pf:
                    types[pf] = typ or ""
                pf, typ = None, None
    return types


def architecture_census(proteins):
    target = set(proteins.accession.astype(str))
    seq_md5 = dict(zip(proteins.accession.astype(str), proteins.sequence_md5.astype(str)))
    lengths = dict(zip(proteins.accession.astype(str), proteins.length.astype(int)))
    fragments = dict(zip(proteins.accession.astype(str), proteins.is_fragment.astype(int)))
    types = pfam_types()
    hits = defaultdict(list)
    mismatched = set()
    no_type = Counter()
    source_rows = 0
    with gzip.open(PFAM, "rt", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        expected = {"pfamseq_acc", "md5", "pfamA_acc", "seq_start", "seq_end", "ali_start", "ali_end"}
        if not expected.issubset(reader.fieldnames or []):
            raise RuntimeError(f"PFAM_SCHEMA_MISMATCH {reader.fieldnames}")
        for row in reader:
            acc = row["pfamseq_acc"]
            if acc not in target:
                continue
            source_rows += 1
            if row["md5"].lower() != seq_md5[acc].lower():
                mismatched.add(acc)
                continue
            pf = row["pfamA_acc"].split(".")[0]
            typ = types.get(pf, "")
            if not typ:
                no_type[pf] += 1
                continue
            if typ not in ("Domain", "Family"):
                continue
            try:
                start, end = int(row["seq_start"]), int(row["seq_end"])
                ali_start, ali_end = int(row["ali_start"]), int(row["ali_end"])
            except ValueError:
                hits[acc].append({"pfam": pf, "bad_coordinate": True, "type": typ, "md5": row["md5"]})
                continue
            hits[acc].append({"pfam": pf, "start": start, "end": end, "ali_start": ali_start,
                              "ali_end": ali_end, "type": typ, "md5": row["md5"]})

    accepted = []
    instances = []
    exclusions = []
    source_counts = Counter()
    overlap_pairs_total = nesting_pairs = repeat_proteins = any_overlap_proteins = 0
    for acc in sorted(target):
        raw = hits.get(acc, [])
        if acc in mismatched:
            exclusions.append({"accession": acc, "reason": "sequence_md5_mismatch"})
            source_counts["sequence_md5_mismatch"] += 1
            continue
        if not raw:
            exclusions.append({"accession": acc, "reason": "no_domain_family_instance"})
            source_counts["no_domain_family_instance"] += 1
            continue
        if any(h.get("bad_coordinate") for h in raw):
            exclusions.append({"accession": acc, "reason": "bad_coordinate"})
            source_counts["bad_coordinate"] += 1
            continue
        uniq = {}
        for h in raw:
            uniq[(h["pfam"], h["start"], h["end"])] = h
        domain_hits = sorted(uniq.values(), key=lambda h: (h["start"], h["end"], h["pfam"]))
        bad = any(not (1 <= h["start"] <= h["end"] <= lengths[acc] and h["start"] <= h["ali_start"] <= h["ali_end"] <= h["end"]) for h in domain_hits)
        if bad:
            exclusions.append({"accession": acc, "reason": "bad_coordinate"})
            source_counts["bad_coordinate"] += 1
            continue
        intervals = []
        conflicts = False
        had_overlap = False
        nested_for_protein = 0
        for i, x in enumerate(domain_hits):
            for y in domain_hits[i+1:]:
                ov = max(0, min(x["end"], y["end"]) - max(x["start"], y["start"]) + 1)
                if not ov:
                    continue
                had_overlap = True
                nested = ((x["start"] <= y["start"] and x["end"] >= y["end"]) or
                          (y["start"] <= x["start"] and y["end"] >= x["end"]))
                if nested:
                    nested_for_protein += 1
                shorter = min(x["end"] - x["start"] + 1, y["end"] - y["start"] + 1)
                if ov > 5 or ov / shorter > .10:
                    conflicts = True
        if had_overlap:
            any_overlap_proteins += 1
        overlap_pairs_total += sum(1 for i, x in enumerate(domain_hits) for y in domain_hits[i+1:]
                                   if max(0, min(x["end"], y["end"]) - max(x["start"], y["start"]) + 1) > 0)
        nesting_pairs += nested_for_protein
        if conflicts:
            exclusions.append({"accession": acc, "reason": "substantial_overlap_or_nested", "domain_count": len(domain_hits)})
            source_counts["substantial_overlap_or_nested"] += 1
            continue
        union = []
        for h in domain_hits:
            if not union or h["start"] > union[-1][1] + 1:
                union.append([h["start"], h["end"]])
            else:
                union[-1][1] = max(union[-1][1], h["end"])
        covered = sum(b-a+1 for a, b in union)
        coverage = covered / max(1, lengths[acc])
        if coverage < .40:
            exclusions.append({"accession": acc, "reason": "coverage_below_0.4", "domain_count": len(domain_hits), "coverage": coverage})
            source_counts["coverage_below_0.4"] += 1
            continue
        repeated = len({h["pfam"] for h in domain_hits}) < len(domain_hits)
        repeat_proteins += int(repeated)
        arch = "|".join(h["pfam"] for h in domain_hits)
        accepted.append({"accession": acc, "architecture": arch, "domain_count": len(domain_hits), "domain_coverage": coverage,
                         "architecture_sha256": hashlib.sha256(arch.encode()).hexdigest(), "is_fragment": fragments[acc]})
        for h in domain_hits:
            instances.append({"accession": acc, "pfam": h["pfam"], "start": h["start"], "end": h["end"],
                              "ali_start": h["ali_start"], "ali_end": h["ali_end"], "type": h["type"], "sequence_md5": h["md5"]})
    adf = pd.DataFrame(accepted)
    idf = pd.DataFrame(instances)
    exdf = pd.DataFrame(exclusions)
    adf.to_csv(INTER / "architectures.tsv.gz", sep="\t", index=False, compression="gzip")
    idf.to_csv(INTER / "pfam_instances.tsv.gz", sep="\t", index=False, compression="gzip")
    exdf.to_csv(OUT / "architecture_exclusions.tsv.gz", sep="\t", index=False, compression="gzip")
    freq = adf.groupby(["architecture", "domain_count"]).size().reset_index(name="protein_count").sort_values("protein_count", ascending=False)
    freq.to_csv(OUT / "architecture_frequency.tsv.gz", sep="\t", index=False, compression="gzip")
    repeated_arches = adf.groupby("architecture").size()
    repeated_domain_arches = {a: int(n) for a, n in repeated_arches.items()
                              if any(token in a.split("|") for token in Counter(a.split("|")) if Counter(a.split("|"))[token] > 1)}
    pfam_counts = idf.pfam.value_counts().rename_axis("pfam").reset_index(name="accepted_instances")
    pfam_counts.to_csv(OUT / "pfam_component_frequency.tsv", sep="\t", index=False)
    size_counts = adf.domain_count.value_counts().sort_index().rename_axis("domain_count").reset_index(name="proteins")
    size_counts.to_csv(REPORT / "architecture_size_distribution.csv", index=False)
    stats = {
        "release": PFAM_RELEASE, "source_url": "https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam39.0/Pfam-A.regions.tsv.gz",
        "input_rows_for_cohort": source_rows, "cohort_proteins": len(proteins), "proteins_with_md5_mismatch": len(mismatched),
        "proteins_with_any_domain_family_hit_md5_matched": sum(bool(hits.get(a)) and a not in mismatched for a in target),
        "clean_architecture_proteins": len(adf), "clean_multidomain_proteins": int(adf.domain_count.ge(2).sum()),
        "unique_ordered_architectures": int(adf.architecture.nunique()), "unique_pf_components": int(idf.pfam.nunique()),
        "proteins_with_repeated_domains": repeat_proteins, "unique_architectures_containing_repeated_domain": len(repeated_domain_arches),
        "proteins_with_repeated_domain_architecture": int(adf.architecture.isin(repeated_domain_arches).sum()),
        "proteins_with_any_overlap": any_overlap_proteins,
        "overlap_pairs": overlap_pairs_total, "nested_overlap_pairs": nesting_pairs,
        "architecture_frequency_distribution": adf.architecture.value_counts().describe().to_dict(),
        "domain_count_distribution": adf.domain_count.value_counts().sort_index().to_dict(),
        "excluded_reason_counts": dict(Counter(exdf.reason)), "missing_pfam_metadata_count": int(sum(no_type.values())),
        "created_utc": now(),
    }
    (REPORT / "pfam_architecture_census.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False, default=float) + "\n")
    return adf, idf, stats


def manifest(proteins, census):
    out = {
        "generated_utc": now(), "task": "full-scale data feasibility only; no models",
        "uniprot": {"release": RELEASE, "official_bulk_url": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.dat.gz",
                    "release_metadata_url": "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/reldate.txt",
                    "local_bytes": SPROT.stat().st_size, "sha256": sha256(SPROT), "md5": md5_file(SPROT),
                    "entries_parsed": len(proteins), "pilot_api_release": "2026_04",
                    "release_difference": "UniProt REST reported 2026_04, while the official FTP current_release/relnotes.txt identified the available complete bulk archive as 2026_03"},
        "pfam": {"release": PFAM_RELEASE, "regions_url": "https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam39.0/Pfam-A.regions.tsv.gz",
                  "metadata_url": "https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam39.0/Pfam-A.hmm.dat.gz",
                  "regions_bytes": PFAM.stat().st_size, "regions_sha256": sha256(PFAM),
                  "metadata_bytes": PFAM_META.stat().st_size, "metadata_sha256": sha256(PFAM_META),
                  "source_rows_for_cohort": census["input_rows_for_cohort"],
                  "proteins_with_any_domain_family_hit_md5_matched": census["proteins_with_any_domain_family_hit_md5_matched"],
                  "proteins_with_sequence_md5_mismatch": census["proteins_with_md5_mismatch"],
                  "clean_architecture_proteins": census["clean_architecture_proteins"]},
        "ontology": {"source_reused": "pilot data/raw/go/go-basic.obo", "sha256": sha256(ROOT / "data/raw/go/go-basic.obo"),
                     "policy": "pilot GO:0003674 MF evidence/qualifier/PMID filters and is_a propagation; min depth 3"},
        "counts": {"swissprot_proteins": len(proteins), "clean_architectures": census["clean_architecture_proteins"]},
    }
    (REPORT / "full_scale_source_manifest.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


def main():
    proteins = parse_sprot()
    print(json.dumps({"stage": "swissprot_parse", "release": RELEASE, "entries": len(proteins), "unique_accessions": proteins.accession.nunique(),
                      "fragments": int(proteins.is_fragment.sum()), "with_taxid": int(proteins.taxid.notna().sum()),
                      "mean_length": float(proteins.length.mean()), "source_size": SPROT.stat().st_size}, indent=2))
    adf, idf, census = architecture_census(proteins)
    manifest(proteins, census)
    print(json.dumps(census, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
