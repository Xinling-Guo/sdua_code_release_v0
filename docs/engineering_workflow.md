# Engineering workflow and reproduction scope

This repository contains a source snapshot organized by analysis stage. The scripts were copied from the cited project paths without changing the scientific code. Several historical entry points derive project, input, and output paths from their location in the research tree. Treat these files as source and provenance records until the required paths are configured and the exact workflow has been validated in the intended environment.

## Workflow stages

1. **Source records and cohort.** `scripts/cohort/full_scale_prepare.py` processes the Swiss-Prot and Pfam inputs. `full_scale_goa.py` and `full_scale_propagate_go.py` process and propagate GO annotations. `full_scale_split_gate.py`, `core_sdua_design_validation.py`, and `freeze_performance_gate_inputs.py` construct/check the split-specific evaluation inputs. The source records and databases are not included in this repository.
2. **Primary models.** `scripts/models/run_performance_gate.py` is the main frozen analysis entry point. `verify_performance_gate.py` checks outputs. It requires frozen group manifests, label vocabulary, data matrices, and the Python dependencies used in the original run.
3. **Extensions.** `scripts/extensions/v1/evaluate_extension.py` exposes DIAMOND, ESM2-150M, and v1 statistics. `scripts/extensions/v2/evaluate.py` evaluates ProtT5. `scripts/extensions/mlp/` contains the ESM2-650M single-MLP validation and test scoring stages. These jobs depend on separate locked protocols, embeddings, checkpoints, and local model environments.
4. **Secondary analyses.** `scripts/analyses/` includes prespecified secondary analyses, ECOD, matched-Pfam, robustness, and SDUA-sub scripts. Their frozen predictions, cohorts, weights, and cluster records are not all part of the lightweight release inputs.
5. **Statistics and figures.** The reader-facing frozen-statistics and Figure 3/5 redraw paths are described in the main README and `docs/figure_provenance.md`.

## Model coverage

| Configuration | Source location | Inputs needed beyond the lightweight release assets | Analysis role |
| --- | --- | --- | --- |
| M0 label prior | `scripts/models/run_performance_gate.py` | Frozen labels, train frequencies, test labels and groups | Diagnostic baseline |
| M1 Pfam family-count model | Same | Pfam architecture records and frozen train/test inputs | Prespecified corroboration |
| M2 Pfam ordered-feature model | Same | Pfam architecture records and frozen train/test inputs | Prespecified corroboration |
| ESM2-8M | Same | Frozen embeddings or accessible checkpoint and extraction inputs, plus frozen manifests | Sole confirmatory model |
| ESM2-650M linear readout | `scripts/models/` | 650M embeddings, locked scaler/head inputs and manifests | Supplementary encoder-size comparison |
| DIAMOND | `scripts/extensions/v1/` | Training sequence database, frozen training labels, DIAMOND binary and locked search protocol | Homology-transfer extension |
| ESM2-150M | `scripts/extensions/v1/` | 150M embeddings/checkpoint and extraction environment | Scale extension |
| ProtT5 | `scripts/extensions/v2/` | ProtT5 checkpoint/tokenizer and frozen inputs | Encoder-family extension |
| ESM2-650M single MLP | `scripts/extensions/mlp/` | 650M embeddings, training/validation/test matrices and selected checkpoint | Readout extension |

The count of nine refers to prediction configurations, not nine independent encoder families. Some configurations share representations, proteins, labels, and evaluation groups. For estimands, paired contrasts, uncertainty, and adjustment families, follow the manuscript and frozen protocols rather than inferring them from this inventory.

## Paths, environments, and data

The source snapshot preserves original stage boundaries and is not yet a single relocatable command-line package. Before executing a stage, inspect its constants and protocol references, then provide the exact frozen input roots and output location required by that stage. Do not point a test run at the original research tree if the script may write outputs there. Protein language model jobs require their respective model checkpoints, tokenizer files, GPU stack, and potentially substantial memory and storage. DIAMOND requires its executable and training database. The lightweight `reproducibility/requirements.txt` is for the two reader-facing calculations and figure redraws only. It is not the complete environment for every engineering script.

Public database and software references, attribution, and artifact-specific availability are in `docs/data_and_attribution.md`. The versioned small-input reproduction is independent of full source-data reconstruction. Do not interpret the presence of a script as evidence that its upstream data or model weights are redistributed here.

## Validation record

The lightweight reproduction was previously verified in an isolated checkout using the two SHA-256-listed input assets. The recorded results are 466/1,959 (23.79%) for architecture overlap and 127 passing numerical checks for the frozen statistics, including an ESM2-8M gap of +0.07871932 with 95% CI [−0.00343746, +0.16087610]. This check does not establish that every engineering stage can be run from a clean clone. The exact commands and receipt are in the release handoff record in the research repository.

Before scientific reuse of an engineering script, verify the input hashes, protocol version, model/configuration, output keys, and cohort ordering against the corresponding manuscript-map entry and frozen analysis record.
