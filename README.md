# SDUA reproducibility

Can protein function predictors generalize to unseen ordered architectures made of domain families observed in supervised training? This repository accompanies *Evaluating protein function prediction on unseen domain architectures built from families observed in supervised training* (manuscript v5.3.8.5).

## Reproduce the two primary results

Use [GitHub Release v0.1.0](https://github.com/Xinling-Guo/sdua_code_release_V0/releases/tag/v0.1.0) for the version-matched code and inputs. The commands below are run from the repository root after that release is available.

```sh
git clone --branch v0.1.0 https://github.com/Xinling-Guo/sdua_code_release_V0.git
cd sdua_code_release_V0
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r reproducibility/requirements.txt
python -I reproducibility/fetch_release_inputs.py
python -I reproducibility/reproduce_architecture_overlap.py
python -I reproducibility/reproduce_statistics.py
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. Alternatively, use the GitHub release page to download both assets manually. Place `low_id_architecture_overlap_units.csv.gz` and `frozen_test_bundle.npz` under `reproducibility/` and run `python -I reproducibility/fetch_release_inputs.py --check`. The Python checker verifies both SHA-256 values. Both release assets are distributed separately from Git source archives.

| Entry point | Expected result |
| --- | --- |
| `reproduce_architecture_overlap.py` | **466/1,959 (23.79%)** label-eligible low-identity multidomain units had a training-observed exact architecture. The input covers 48,673 architecture-QC units. The script also reports the seven source fragments among eligible units and the 1,952 nonfragment units. |
| `reproduce_statistics.py` | ESM2-8M seen−SDUA gap **+0.07871932** with **95% CI [−0.00343746, +0.16087610]**. The command runs **127 numerical checks** and writes the test receipt and per-analysis CSV outputs to `reproducibility/reproduced/`. |

The [overlap input guide](reproducibility/LOW_ID_ARCHITECTURE_OVERLAP.md) defines the fields and 80% label-retention rule. The overlap calculation starts after frozen architecture QC. Statistical reproduction starts from saved test labels, predictions, weights, and cluster IDs. It covers the original configurations, the corrected paired 650M−8M comparison, and the selected ECOD and matched-Pfam comparisons. The [manuscript map](docs/manuscript_map.tsv) gives the exact coverage, including which later results are available as frozen summaries.

## Redraw the statistical content of Figures 3 and 5

```sh
python -I figures/plot_figure3_review.py
python -I figures/plot_figure5_review.py
```

The commands read the committed CSVs under `figures/data/` and write vector SVG and PNG files under `figures/rendered/`. Use `figures/data/model_table1.csv` for the nine configurations in Table 1. The redraws use their own label placement and layout. See [figure provenance](docs/figure_provenance.md) for interval definitions, display conventions, and the status of the earlier plotting code.

## Cite and reuse

Cite the companion manuscript title above and the versioned GitHub Release used. The software uses [Apache License 2.0](LICENSE). See the [data and attribution notes](docs/data_and_attribution.md) for the content and upstream sources of each frozen artifact.
