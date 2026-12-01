# Panel specification — frozen-result visualization only

Base: manuscript v5.3.3 and SI v5.3.2. No model fitting, prediction generation, propensity fitting or new uncertainty estimates. All main figures are designed for 6.45-inch insertion width. SVG text remains editable; PDF embeds TrueType fonts.

## Figure1: Architecture exposure and evaluation population
- Panels: a schematic domains; b split-specific overlap; c 9400→419→408→406 plus independent seen466; d novelty331/69/6
- Population / weights / interpretation: No weights except explicit positive-weight note; no flow connecting seen466 to core attrition.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `plan/performance_gate_v1/fixed_overlap_weights.csv`; `reports/full_scale/full_scale_architecture_overlap.csv`; `reports/full_scale/core_sdua_accession_units.csv`; `reports/full_scale/full_scale_attrition_funnel.csv`; `reports/pre_revision_evidence_gate/fact_and_estimand_verification.md`

## Figure2: Covariate balance and weighted population
- Panels: a all25 covariates raw/weighted absolute SMD; b n/positive n/ESS table
- Population / weights / interpretation: Missing and nonshared not zero; raw available-case vs weighted imputation disclosed. ESS not attrition.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `plan/performance_gate_v1/fixed_overlap_weights.csv`; `reports/full_scale/fixed_adjustment_balance.csv`

## Figure3: Predictive performance and architecture-associated gaps
- Panels: a weighted AP; b saved95%CGM gap; c corrected650M−8M group gains/gap change
- Population / weights / interpretation: 406/466 total,404/466 positive; original within-group normalized weights; M1/M2 decisions97.5% in tables.
- Sources: `reports/performance_gate/post_outcome_exposure/exposure_model_results.csv`; `reports/performance_gate/primary_contrasts.csv`; `reports/final_minor_verification/independent_cgm_validation.json`; `reports/final_minor_verification/corrected_results/corrected_paired_results.json`; `reports/final_minor_verification/corrected_results_manifest.json`; `reports/performance_gate/post_gate_secondary_summary.json`; `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`

## Figure4: Architecture influence and component exposure
- Panels: a saved LOO ranges for both groups; b six exposure rows,three learned model facets,n and ESS
- Population / weights / interpretation: a ranges NOT CI; b post-outcome exploratory, original subset-normalized weights, no trend line.
- Sources: `reports/performance_gate/post_outcome_exposure/exposure_model_results.csv`; `reports/performance_gate/post_outcome_exposure/exposure_subsets.csv`; `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `reports/performance_gate/architecture_influence.csv`

## Figure5: Pfam–ECOD selected intersection
- Panels: a406→387→229 and466→447→309; b same229/309 Pfam/ECOD gaps, separate full-cohort context
- Population / weights / interpretation: 227/309 positive, fixed weights; Pfam vs ECOD architecture clusters differ; no ontology causal contrast.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `reports/ecod_replication/coverage_counts.csv`; `reports/ecod_replication/model_results.csv`; `reports/post_outcome_ecod_matched_pfam/matched_intersection_pfam_results.csv`

## FigureS1: Upstream population census
- Panels: accession-level four stages ending2–6subset
- Population / weights / interpretation: 179627 subset is not full1–6 sequence pool.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `reports/full_scale/full_scale_attrition_funnel.csv`

## FigureS2: Full signed balance diagnostics
- Panels: raw/shared/weighted signedSMD; missingness counts
- Population / weights / interpretation: core−seen; mask degenerate shared zeros; raw hit observed-only, weighted median-imputed.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `reports/full_scale/fixed_adjustment_balance.csv`

## FigureS3: Complete architecture influence
- Panels: four models × both removed groups, all saved signed deletion effects
- Population / weights / interpretation: Range and points not CI; zero-weight architecture deletions retained.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `reports/performance_gate/architecture_influence.csv`

## FigureS4: Exposure concentration
- Panels: architecture/sequence-component largest and top10 shares, both groups,allconditions
- Population / weights / interpretation: Component means low-ID sequence component; descriptive all-unit counts.
- Sources: `reports/performance_gate/post_outcome_exposure/exposure_subsets.csv`; `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`

## FigureS5: Full exposure sensitivity
- Panels: M0–M3, all six fixed conditions with saved95% CI
- Population / weights / interpretation: Post-outcome exploratory; no reweighting/refit; no continuous exposure line.
- Sources: `reports/performance_gate/post_outcome_exposure/exposure_model_results.csv`; `reports/performance_gate/post_outcome_exposure/exposure_subsets.csv`; `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`

## FigureS6: ECOD coverage across frozen groups
- Panels: train/validation/core/seen validHcount/fullgroupsize
- Population / weights / interpretation: Valid coverage not clean eligibility;230train/52validation flagged features retained as documented.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `reports/ecod_replication/coverage_counts.csv`

## FigureS7: Sequence-component size distribution
- Panels: rank-size and largest10 from35152 saved components
- Population / weights / interpretation: 395355 units; largest7257; does not recover historical search CLI.
- Sources: `paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx`; `paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx`; `reports/full_scale/mmseqs_component_sizes.csv`
