# Figure and table provenance

| Output | Frozen inputs and interpretation |
| --- | --- |
| Table 1 and Figure 3a–b | `figures/data/model_table1.csv`. Unweighted and weighted means plus the seen−SDUA weighted AP gap and nominal 95% two-way cluster CI for nine configurations. The two Pfam rows also contain the prespecified 97.5% corroboration intervals. |
| Figure 3c | `figures/data/paired_figure3.csv`. Six paired comparisons on the same proteins. For each pair, subtract the SDUA group gain from the seen group gain. Uses the corrected historical 650M linear−8M interval [−0.100589, +0.046491]. |
| Figure 5a | `figures/data/ecod_coverage.csv`. Each percentage uses the original 406 or 466 proteins as denominator. The selected intersection comprises 229/309 proteins and 227/309 with positive weights. |
| Figure 5b | `ecod_results.csv`, `matched_pfam_results.csv` and `primary_results.csv` under `figures/data/`. The intersection comparisons share proteins and labels and reuse ESM2-8M predictions. The full-cohort Pfam rows provide context. Intervals are nominal 95% two-way cluster intervals. |

Figure 3c and S16 follow seen gain minus SDUA gain. S13 reports the original SDUA gain minus seen gain. The three v1 paired comparisons in Figure 3c belong to the original five-test Holm family. The ProtT5 comparison belongs to the separate two-test Holm family. Historical 650M linear−8M and single-MLP contrasts fall outside both families.

The older `figures/plot_figures.py` and `figures/prepare_figure_data.py` preserve the v5.3.4 workflow and require its original project layout and generated `figure_data/` files. The standalone commands in the README reproduce plotted estimates and intervals. The final assembled manuscript figures incorporate manual Illustrator styling.
