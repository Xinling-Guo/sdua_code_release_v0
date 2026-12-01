# Frozen inputs and attribution

The repository software uses Apache-2.0. Upstream materials retain their respective attribution and terms.

| Artifact | Contents |
| --- | --- |
| `low_id_architecture_overlap_units.csv.gz` | Frozen counts for 48,673 representative sequence units. Opaque IDs identify rows. Fields summarize label eligibility, source fragment status and exact architecture occurrences among 17,839 supervised training units. |
| `frozen_test_bundle.npz` | Test accessions and sequence hashes, ordered GO labels, binary targets, model scores, fixed weights, architecture and component IDs, and ECOD selection flags. The original cohorts contain 406 SDUA and 466 architecture-seen reference units. |
| `figures/data/*.csv` | Aggregates for Table 1 and Figures 3 and 5. Source columns identify provenance. Reader commands use the provided CSVs. |

- Protein accessions, sequence-derived hashes and source flags come from [UniProtKB/Swiss-Prot](https://www.uniprot.org/), release 2026_03. See [UniProt reuse terms](https://www.uniprot.org/help/license).
- Ordered Pfam architectures use [Pfam](https://www.ebi.ac.uk/interpro/entry/pfam/) 39.0. GO labels use the [GOA](https://www.ebi.ac.uk/GOA/) UniProt GPAD snapshot generated 2026-11-04 with GO release 2026-10-23. See [Gene Ontology data terms and attribution](https://geneontology.org/docs/go-citation-policy/).
- ECOD H-group assignments come from the [versioned Swiss-Prot DPAM assignment archive](https://doi.org/10.5281/zenodo.16856663). The archive record specifies its source files and terms.
- The external analyses are indexed in the [manuscript map](manuscript_map.tsv). The CAFA5 case analysis cites [CAFA5 Evaluation Data v2](https://doi.org/10.5281/zenodo.22381862).

The attachments support statistical verification from frozen inputs. Upstream processing, split reconstruction, model fitting and embedding extraction require the methods and source versions described in the companion article and SI.
