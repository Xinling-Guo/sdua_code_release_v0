"""Prepare plotting-only snapshots from frozen results. No fitting, AP or CI calculation."""
from pathlib import Path
import json, hashlib, shutil
import pandas as pd
import numpy as np
from docx import Document

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
DATA = OUT / 'figure_data'
DATA.mkdir(exist_ok=True)
REGISTRY = []
CHECKS = []

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def source(rel, fields, rule, role, figures):
    p = ROOT / rel
    REGISTRY.append(dict(path=rel, sha256=sha(p), bytes=p.stat().st_size,
                         fields=fields, selection_or_transformation=rule,
                         analysis_identity=role, figures=figures))
    return p

def csv(rel, fields, rule, role, figures):
    return pd.read_csv(source(rel, fields, rule, role, figures))

def check(name, truth, detail=''):
    CHECKS.append(dict(check=name, passed=bool(truth), detail=str(detail)))
    assert truth, (name, detail)

def save(df, name):
    df.to_csv(DATA / name, index=False)

def main():
    exp = csv('reports/performance_gate/post_outcome_exposure/exposure_model_results.csv',
              'condition,model,core/seen counts,raw/weighted AP,gap,ci95_lower/upper,ESS,ci_status',
              'All six conditions retained. Baseline also cross-checks original primary estimates.',
              'Baseline original result; other conditions post-outcome exploratory', ['Figure3','Figure4','FigureS5'])
    save(exp,'exposure_results.csv')
    con = csv('reports/performance_gate/post_outcome_exposure/exposure_subsets.csv',
              'condition,group,proteins,positive_weight_proteins,architecture/component largest/top10 shares,weight_ess',
              'All 12 condition-by-group rows; component means sequence component, not Pfam family.',
              'Post-outcome descriptive concentration', ['Figure4','FigureS4','FigureS5'])
    save(con,'exposure_concentration.csv')
    primary = csv('reports/performance_gate/primary_contrasts.csv','model,overlap_weighted_gap,overlap_CI_lower/upper',
                  'Four original model rows, original primary overlap estimand only',
                  'ESM2-8M confirmatory; M1/M2 corroborating; M0 diagnostic', ['Figure3'])
    audit = json.loads(source('reports/final_minor_verification/independent_cgm_validation.json',
          'model_metrics and cgm_95 absolute-gap entries ONLY',
          'Absolute results independently verified; historical paired discrepancy status does not authorize old paired CI.',
          'Verified absolute primary and supplementary estimates', ['Figure3']).read_text())
    paired = json.loads(source('reports/final_minor_verification/corrected_results/corrected_paired_results.json',
          'corrected_formal_evaluator; group_paired_results.*.weighted_CI95',
          'Use corrected accession-aligned paired intervals; ignore superseded old_interval.',
          'Post-gate supplementary paired evaluation', ['Figure3']).read_text())
    source('reports/final_minor_verification/corrected_results_manifest.json','corrected_result,input_sha256',
           'Authority for paired-CI supersession; not rerun', 'Statistical correction audit', ['Figure3'])
    post = json.loads(source('reports/performance_gate/post_gate_secondary_summary.json',
          'm1_m2_corroboration_97_5_percent_ci', 'Retain saved 97.5% decision intervals in data; plots show 95%.',
          'Prespecified corroboration decision', ['Figure3']).read_text())
    (DATA/'corroboration_975.json').write_text(json.dumps(post['m1_m2_corroboration_97_5_percent_ci'],indent=2))
    ids = {'M0':'P0_label_prior','M1':'M1_Pfam_bag','M2':'M2_Pfam_bag_order','M3':'M3_ESM2_8M'}
    rows=[]
    for short in ['M3','M1','M2','M0']:
        r=exp[(exp.condition=='baseline_ge1') & (exp.model==short)].iloc[0]
        pr=primary[primary.model==ids[short]].iloc[0]
        for a,b in [('weighted_seen_minus_core_gap','overlap_weighted_gap'),('ci95_lower','overlap_CI_lower'),('ci95_upper','overlap_CI_upper')]:
            check(f'{short} {a} original agreement',abs(r[a]-pr[b])<1e-12)
        rows.append(dict(model=short,core=r.core_weighted_AP,seen=r.seen_weighted_AP,
                         raw_core=r.core_raw_protein_mean_AP,raw_seen=r.seen_raw_protein_mean_AP,
                         gap=r.weighted_seen_minus_core_gap,lo=r.ci95_lower,hi=r.ci95_upper))
    a=audit['cgm_95']['ESM2-650M']; met=audit['model_metrics']['ESM2-650M']
    rows.append(dict(model='650M',core=a['core_weighted_ap'],seen=a['seen_weighted_ap'],
                     raw_core=met['core_sdua']['raw_protein_mean_AP'],raw_seen=met['seen_reference']['raw_protein_mean_AP'],
                     gap=a['gap_seen_minus_core'],lo=a['ci_lower'],hi=a['ci_upper']))
    result=pd.DataFrame(rows);save(result,'primary_results.csv')
    for r in result.itertuples():
        check(f'{r.model} gap = weighted seen minus core',abs(r.gap-(r.seen-r.core))<1e-12)
        check(f'{r.model} finite ordered saved CI',np.isfinite([r.gap,r.lo,r.hi]).all() and r.lo<=r.gap<=r.hi)
    pairs=[]
    for group in ['core_sdua','seen_reference']:
        q=paired['group_paired_results'][group]['weighted_CI95']
        pairs.append(dict(contrast=group,estimate=q['estimate'],lo=q['ci_lower'],hi=q['ci_upper']))
    q=paired['corrected_formal_evaluator']
    pairs.append(dict(contrast='gap_change',estimate=q['estimate'],lo=q['ci_lower'],hi=q['ci_upper']))
    save(pd.DataFrame(pairs),'paired_650m_results.csv')
    check('Corrected paired CI',abs(q['ci_lower']+0.10058871760652408)<1e-12 and abs(q['ci_upper']-.046490747922912495)<1e-12)
    check('Paired gap direction',abs(pairs[1]['estimate']-pairs[0]['estimate']-q['estimate'])<1e-12)
    docp=source('paper/word_submission_v5_3_2_SR/SDUA_Research_Article_v5_3_3.docx',
                'Table 1, Results 3.1-3.6, all OMML', 'Base manuscript; read only', 'Author current text', ['all'])
    source('paper/word_submission_v5_3_2_SR/SDUA_Supplementary_Information_v5_3_2.docx',
           'Tables S1-S15; Supplementary Methods and figures', 'Base SI; all table contents preserved', 'Current SI', ['all'])
    import re
    tab=Document(docp).tables[0]
    for row,r in zip(tab.rows[1:],result.itertuples()):
        vals=[float(x) for c in row.cells[1:4] for x in re.findall(r'[+−-]?\d+\.\d+',c.text.replace('−','-'))]
        target=[r.raw_core,r.raw_seen,r.core,r.seen,r.gap,r.lo,r.hi]
        check(f'Table 1 {r.model} numeric agreement',len(vals)==7 and np.allclose(vals,target,atol=5.01e-5,rtol=0),vals)
    w=csv('plan/performance_gate_v1/fixed_overlap_weights.csv','accession,group,architecture,overlap_weight,normalized_weight_within_group',
          'All 872 rows. Group counts; ESS=(sum w)^2/sum(w^2). No refit or alteration.', 'Frozen primary weights', ['Figure1','Figure2'])
    summaries=[]
    for g,n,pos,arch in [('core_sdua',406,404,235),('seen_reference',466,466,146)]:
        d=w[w.group==g];ww=d.overlap_weight.to_numpy();ess=ww.sum()**2/(ww@ww)
        check(g+' population',len(d)==n and (ww>0).sum()==pos and d.architecture.nunique()==arch)
        summaries.append(dict(group=g,n=len(d),positive_weight_n=int((ww>0).sum()),architectures=d.architecture.nunique(),ESS=ess))
    save(pd.DataFrame(summaries),'population.csv')
    balance=csv('reports/full_scale/fixed_adjustment_balance.csv','all seven columns',
          'All 25 covariates; primary plot absolute SMD. Nonshared weighted NA preserved; shared degenerate zeros masked in plotting only.',
          'Outcome-free design diagnostics', ['Figure2','FigureS2'])
    save(balance,'balance.csv')
    overlap=csv('reports/full_scale/full_scale_architecture_overlap.csv','split,numerator_architecture_seen_train,denominator_label_eligible_multidomain_test,rate',
           'Both split-specific populations; no paired interpretation', 'Descriptive overlap', ['Figure1'])
    save(overlap,'overlap.csv')
    core=csv('reports/full_scale/core_sdua_accession_units.csv','accession,architecture,architecture_novelty_type',
          'All 406 core units; value counts of frozen novelty classification', 'Descriptive novelty', ['Figure1'])
    nov=core.architecture_novelty_type.value_counts().rename_axis('category').reset_index(name='n');save(nov,'novelty.csv')
    check('novelty counts',sorted(nov.n)==[6,69,331])
    funnel=csv('reports/full_scale/full_scale_attrition_funnel.csv','scope,stage,proteins,unit',
          'Upstream census and >=1 logical/evaluable stages only; do not substitute old strict-primary 103 for current core.',
          'Data attrition descriptive', ['Figure1','FigureS1']);save(funnel,'attrition_source.csv')
    source('reports/pre_revision_evidence_gate/fact_and_estimand_verification.md','accession overlap and frozen cohorts',
           'Audited cohort meanings and split denominator qualification', 'Independent audit', ['Figure1'])
    # 408 is recorded in current Results 3.1, independently audited before final two fragment exclusions.
    check('408 stage present in current text',any('408 proteins' in p.text for p in Document(docp).paragraphs))
    influence=csv('reports/performance_gate/architecture_influence.csv',
          'model,group_removed,architecture,primary_gap_before/after_leave_one_architecture_out,primary_gap_change_after_deletion,sample_count',
          'All models and both removed groups; summarize min/max saved LOO gaps without CI calculation.',
          'Prespecified secondary architecture influence, executed post-gate', ['Figure4','FigureS3'])
    save(influence,'architecture_influence.csv')
    inf=influence.groupby(['model','group_removed']).agg(gap=('primary_gap_before','first'),lo=('primary_gap_after_leave_one_architecture_out','min'),hi=('primary_gap_after_leave_one_architecture_out','max'),architectures=('architecture','nunique')).reset_index()
    save(inf,'influence_ranges.csv')
    ec=csv('reports/ecod_replication/coverage_counts.csv','split_group,frozen_units,with_valid_h_architecture,clean_no_overlap,replication_members',
           'Coverage separate from clean selected eligibility; core/seen replication rows supply final 229/309.', 'Selected ECOD supplementary', ['Figure5','FigureS6']);save(ec,'ecod_coverage.csv')
    er=csv('reports/ecod_replication/model_results.csv','model,group,weighted_AP,weighted_seen_minus_sdua_gap,ci95_lower/upper,positive_weight_proteins,architectures',
           'Read saved group and contrast rows; ECOD-H architecture clusters.', 'Selected ECOD supplementary', ['Figure5']);save(er,'ecod_results.csv')
    mp=csv('reports/post_outcome_ecod_matched_pfam/matched_intersection_pfam_results.csv',
           'model,group,selected_proteins,positive_weight_proteins,weighted_AP,gap,ci95_lower/upper,ESS',
           'Contrast rows for saved gaps; counts ONLY from group rows (contrast row positive_weight_proteins is an inconsistent aggregate).',
           'Post-outcome exploratory same-population Pfam', ['Figure5']);save(mp,'matched_pfam_results.csv')
    check('Selected population and positive weights',set(mp[mp.group=='core_sdua'].selected_proteins)=={229} and set(mp[mp.group=='core_sdua'].positive_weight_proteins)=={227} and set(mp[mp.group=='seen_reference'].positive_weight_proteins)=={309})
    comp=csv('reports/full_scale/mmseqs_component_sizes.csv','component_representative,sequence_representatives',
          'All saved components sorted by size; log axes display only, no new graph.', 'Split diagnostic', ['FigureS7']);save(comp,'component_sizes.csv')
    check('Saved graph dimensions',len(comp)==35152 and comp.sequence_representatives.sum()==395355 and comp.sequence_representatives.max()==7257)
    (OUT/'input_source_manifest.json').write_text(json.dumps(REGISTRY,indent=2))
    (OUT/'checks/numeric_source_checks.json').write_text(json.dumps(CHECKS,indent=2))
    specifications={
      'Figure1':('Architecture exposure and evaluation population','a schematic domains; b split-specific overlap; c 9400→419→408→406 plus independent seen466; d novelty331/69/6','No weights except explicit positive-weight note; no flow connecting seen466 to core attrition.'),
      'Figure2':('Covariate balance and weighted population','a all25 covariates raw/weighted absolute SMD; b n/positive n/ESS table','Missing and nonshared not zero; raw available-case vs weighted imputation disclosed. ESS not attrition.'),
      'Figure3':('Predictive performance and architecture-associated gaps','a weighted AP; b saved95%CGM gap; c corrected650M−8M group gains/gap change','406/466 total,404/466 positive; original within-group normalized weights; M1/M2 decisions97.5% in tables.'),
      'Figure4':('Architecture influence and component exposure','a saved LOO ranges for both groups; b six exposure rows,three learned model facets,n and ESS','a ranges NOT CI; b post-outcome exploratory, original subset-normalized weights, no trend line.'),
      'Figure5':('Pfam–ECOD selected intersection','a406→387→229 and466→447→309; b same229/309 Pfam/ECOD gaps, separate full-cohort context','227/309 positive, fixed weights; Pfam vs ECOD architecture clusters differ; no ontology causal contrast.'),
      'FigureS1':('Upstream population census','accession-level four stages ending2–6subset','179627 subset is not full1–6 sequence pool.'),
      'FigureS2':('Full signed balance diagnostics','raw/shared/weighted signedSMD; missingness counts','core−seen; mask degenerate shared zeros; raw hit observed-only, weighted median-imputed.'),
      'FigureS3':('Complete architecture influence','four models × both removed groups, all saved signed deletion effects','Range and points not CI; zero-weight architecture deletions retained.'),
      'FigureS4':('Exposure concentration','architecture/sequence-component largest and top10 shares, both groups,allconditions','Component means low-ID sequence component; descriptive all-unit counts.'),
      'FigureS5':('Full exposure sensitivity','M0–M3, all six fixed conditions with saved95% CI','Post-outcome exploratory; no reweighting/refit; no continuous exposure line.'),
      'FigureS6':('ECOD coverage across frozen groups','train/validation/core/seen validHcount/fullgroupsize','Valid coverage not clean eligibility;230train/52validation flagged features retained as documented.'),
      'FigureS7':('Sequence-component size distribution','rank-size and largest10 from35152 saved components','395355 units; largest7257; does not recover historical search CLI.')}
    lines=['# Panel specification — frozen-result visualization only','',
           'Base: manuscript v5.3.3 and SI v5.3.2. No model fitting, prediction generation, propensity fitting or new uncertainty estimates. All main figures are designed for 6.45-inch insertion width. SVG text remains editable; PDF embeds TrueType fonts.','']
    for name,(title,panels,rules) in specifications.items():
        src=[r['path'] for r in REGISTRY if name in r['figures'] or 'all' in r['figures']]
        lines += [f'## {name}: {title}',f'- Panels: {panels}',f'- Population / weights / interpretation: {rules}', '- Sources: '+ '; '.join(f'`{p}`' for p in src),'']
    (OUT/'panel_specification.md').write_text('\n'.join(lines))
    (OUT/'checks/source_limitations.md').write_text('# Source qualifications\n\n- Corrected paired JSON supersedes old 650M paired CI; the absolute entries in independent_cgm_validation.json remain valid.\n- Matched-Pfam contrast rows list positive_weight_proteins=538 although group rows show227+309=536. This plotting package uses the verified group rows and does not modify the historical CSV. Counts are explicitly separated from contrast rows.\n- Source nearest-hit values/cluster IDs are inherited, not newly searched.\n- No new ECOD subset balance or feature-configuration analysis is performed.\n- Historical PERFORMANCE_YELLOW remains unchanged.\n')
    print(f'Prepared plotting snapshots; {len(CHECKS)} checks passed; {len(REGISTRY)} sources hashed.')

if __name__=='__main__': main()
