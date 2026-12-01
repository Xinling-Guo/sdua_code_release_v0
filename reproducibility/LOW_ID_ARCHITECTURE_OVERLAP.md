# Reproduce low-ID exact architecture overlap

Run with Python 3 from the root of this reader package.

```sh
python3 -I reproducibility/reproduce_architecture_overlap.py
```

Download the version-matched table using the [repository instructions](../README.md). The script reads the colocated `low_id_architecture_overlap_units.csv.gz`. It counts exact architecture overlap from the frozen low-ID test pool after architecture QC. The input covers all QC-passing representative sequence units with 2–6 domain instances. Architecture exposure is supplied by the frozen ordered-architecture annotations and the 17,839 actual supervised training units.

| Field | Meaning |
|---|---|
| `unit_id` | Unique opaque identifier for one representative sequence unit, stable within this frozen snapshot |
| `domain_count` | Number of domain instances, including repeats |
| `k_positive_count` | Number of unique positive propagated in-scope MF terms in the frozen 371-label training vocabulary |
| `propagated_in_scope_mf_count` | Number of unique positive propagated in-scope MF terms before restricting to that training vocabulary |
| `full_architecture_actual_train_units` | Number of actual supervised training units with the exact complete ordered architecture, including repeated domain instances |
| `source_fragment` | Frozen source fragment flag, coded as 1 for a fragment and 0 otherwise |

A zero count records zero occurrences in the relevant frozen source. Blank fields would indicate missing data and fail validation. All fields in this snapshot are populated. The opaque IDs derive from the ascending sort order of sequence SHA-256 values within the snapshot. The table omits accessions, sequences, sequence hashes, GO term IDs, and architecture tuples.

The label-eligibility rule requires at least one K-positive term and retention of at least 80% of the propagated in-scope MF terms. The script tests the retention boundary with the integer comparison `5 * k_positive_count >= 4 * propagated_in_scope_mf_count`. A positive complete-architecture training count identifies the numerator. The overlap denominator includes source fragments at this stage, and the script reports their counts and the denominator after fragment exclusion separately.

Expected output is 466 of 1,959 label-eligible units (23.79%). Seven eligible units are source fragments, with zero train-seen complete architectures among them. The nonfragment denominator is 1,952.
