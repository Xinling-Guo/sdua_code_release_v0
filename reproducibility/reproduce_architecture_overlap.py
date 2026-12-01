"""Recount exact supervised-training architecture overlap from frozen test units."""

import argparse
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path


DEFAULT_INPUT = Path(__file__).with_name("low_id_architecture_overlap_units.csv.gz")
FIELDS = (
    "unit_id",
    "domain_count",
    "k_positive_count",
    "propagated_in_scope_mf_count",
    "full_architecture_actual_train_units",
    "source_fragment",
)


def count_overlap(path):
    unit_ids = set()
    eligible = seen = fragments = seen_fragments = 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != list(FIELDS):
            raise ValueError("Input header does not match the documented schema")
        for line, row in enumerate(rows, start=2):
            if None in row or any(row[field] in ("", None) for field in FIELDS):
                raise ValueError(f"Missing or extra field at CSV line {line}")
            unit = row["unit_id"]
            if unit in unit_ids:
                raise ValueError(f"Duplicate unit ID at CSV line {line}: {unit}")
            unit_ids.add(unit)

            try:
                domains, k_positive, propagated, train_units, fragment = (
                    int(row[field]) for field in FIELDS[1:]
                )
            except ValueError as exc:
                raise ValueError(f"Non-integer value at CSV line {line}") from exc
            if not (
                2 <= domains <= 6
                and 0 <= k_positive <= min(propagated, 371)
                and train_units >= 0
                and fragment in (0, 1)
            ):
                raise ValueError(f"Out-of-range or inconsistent value at CSV line {line}")

            # Compare K / propagated >= 0.80 exactly, including ties.
            if k_positive == 0 or 5 * k_positive < 4 * propagated:
                continue
            eligible += 1
            seen += train_units > 0
            fragments += fragment
            seen_fragments += fragment == 1 and train_units > 0

    if not eligible:
        raise ValueError("No label-eligible units in the input")
    return {
        "qc_valid_low_id_multidomain_units": len(unit_ids),
        "label_eligible_units": eligible,
        "train_seen_complete_architecture_units": seen,
        "architecture_overlap_percent": f"{100 * Decimal(seen) / eligible:.2f}%",
        "eligible_source_fragments": fragments,
        "train_seen_eligible_source_fragments": seen_fragments,
        "eligible_nonfragment_units": eligible - fragments,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Missing {args.input.name}. Download the inputs as described in README.md.")
    print(json.dumps(count_overlap(args.input), indent=2))


if __name__ == "__main__":
    main()
