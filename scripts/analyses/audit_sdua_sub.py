"""Count ordered contiguous Pfam windows using only the frozen SDUA data inputs."""
from collections import Counter, defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FREEZE = ROOT / 'plan/performance_gate_v1'
DESIGN = ROOT / 'reports/full_scale/core_sdua_design_validation_manifest.json'
REPS = ROOT / 'data/processed/full_scale/full_scale_split_representatives.tsv.gz'
ASSIGN = ROOT / 'data/processed/full_scale/full_scale_split_assignment.tsv.gz'
LABELS = ROOT / 'data/interim/full_scale/labels_propagated.tsv.gz'
KS = (2, 3, 4)
DOMAIN_COUNTS = range(2, 7)
GROUP_NAMES = ('low_id_qc_2to6', 'go_label_eligible_before_fragment',
               'go_label_and_nonfragment_eligible', 'frozen_core_sdua', 'frozen_seen_reference')
PATTERNS = {3: 'all_pairs_seen_at_least_one_triple_unseen',
            4: 'all_triples_seen_at_least_one_quadruple_unseen'}
STATUS_ALL_SEEN = 'all_k_windows_seen'
STATUS_POSITIVE = 'SDUA-sub'


def require(test, detail):
    if not test:
        raise ValueError(detail)


def file_hash(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    compressed = path.suffix == '.gz'
    opener = gzip.open if compressed else open
    with opener(path, 'rt', newline='') as stream:
        yield from csv.DictReader(stream, delimiter='\t' if compressed else ',')


def checked_index(rows, label):
    index = {}
    hashes = set()
    for row in rows:
        acc = row['accession']
        seq = row['sequence_sha256']
        require(acc and seq and acc not in index and seq not in hashes, f'{label}: duplicate sequence/accession {acc}')
        index[acc] = row
        hashes.add(seq)
    return index


def domains(row):
    arch = tuple(row['architecture'].split('|'))
    require(len(arch) == int(row['domain_count']) and all(arch), f"Malformed ordered architecture {row['accession']}")
    return arch


def verify_inputs():
    manifest_path = FREEZE / 'input_manifest.json'
    frozen = json.loads(manifest_path.read_text())
    design = json.loads(DESIGN.read_text())
    approved = {**frozen['outputs_sha256'], **frozen['inputs_sha256'], **design['inputs_sha256']}
    manifests = {name: FREEZE / f'{name}_units.csv' for name in
                 ('supervised_train', 'supervised_validation', 'core_sdua_test', 'seen_reference_test')}
    paths = [*manifests.values(), FREEZE/'GO_vocabulary_K.txt', REPS, ASSIGN, LABELS]
    hashes = {}
    for file in paths:
        key = str(file.relative_to(ROOT))
        actual = file_hash(file)
        require(actual == approved.get(key), f'Input differs from the frozen SHA256: {key}')
        hashes[key] = actual
    for file in (manifest_path, DESIGN):
        hashes[str(file.relative_to(ROOT))] = file_hash(file)
    return manifests, hashes


def pool_and_eligibility(frozen):
    test = checked_index(
        (r for r in read(REPS) if r['split']=='test' and 2<=int(r['domain_count'])<=6), 'low-ID test')
    require(len(test)==48673, 'Frozen low-ID multidomain pool count mismatch')
    require(set(frozen['core_sdua_test']) | set(frozen['seen_reference_test']) <= set(test), 'Test manifest outside the test pool')
    fragment = {}
    for row in read(ASSIGN):
        a = row['accession']
        if a not in test:
            continue
        source = test[a]
        require(a not in fragment and row['sequence_representative']==a and all(row[x]==source[x] for x in (
                'sequence_sha256','architecture','architecture_sha256','domain_count','split')),f'Test row did not align: {a}')
        require(row['is_fragment'] in {'0','1'},f'Unusable frozen fragment flag for {a}')
        fragment[a] = int(row['is_fragment'])
    require(fragment.keys()==test.keys(), 'Missing frozen fragment flag')
    go = defaultdict(set)
    for line in read(LABELS):
        if line['accession'] in test:
            go[line['accession']].add(line['go_id'])
    k_vocab = set((FREEZE/'GO_vocabulary_K.txt').read_text().splitlines())
    require(len(k_vocab)==371, 'Frozen GO-MF vocabulary size mismatch')
    train = Counter(domains(r) for r in frozen['supervised_train'].values())
    val = Counter(domains(r) for r in frozen['supervised_validation'].values())
    families = {family for arch in train for family in arch}
    training_windows = {k:{arch[i:i+k] for arch in train for i in range(len(arch)-k+1)} for k in KS}
    rows = []
    core = set()
    seen = set()
    for a,source in test.items():
        arch = domains(source)
        count = len(arch)
        full_train = train[arch]
        full_val = val[arch]
        labels = go.get(a, set())
        n_all = len(labels)
        n_k = len(labels & k_vocab)
        label_reason = ('no_propagated_in_scope_GO_MF' if not n_all else
                        'no_train_K_positive' if not n_k else
                        'label_retention_below_0.80' if 5*n_k<4*n_all else 'pass')
        label_pass = label_reason == 'pass'
        eligible = label_pass and fragment[a]==0
        missing_families = sorted(set(arch)-families)
        all_seen = not missing_families
        core_member = a in frozen['core_sdua_test']
        seen_member = a in frozen['seen_reference_test']
        exclusions = []
        if full_train:
            exclusions.append('exact_architecture_seen_in_actual_train')
        if full_val:
            exclusions.append('exact_architecture_seen_in_actual_validation')
        if missing_families:
            exclusions.append('constituent_family_unseen_in_actual_train')
        if not label_pass:
            exclusions.append(label_reason)
        if fragment[a]:
            exclusions.append('source_fragment')
        if not exclusions:
            core.add(a)
        if eligible and full_train:
            seen.add(a)
        if core_member or seen_member:
            manifest = frozen['core_sdua_test' if core_member else 'seen_reference_test'][a]
            require(all(manifest[x]==source[x] for x in (
                'sequence_sha256','architecture','architecture_sha256','domain_count','split')),
                f'Frozen cohort row mismatch for {a}')
            require(int(manifest['K_count'])==n_k and int(manifest['label_count'])==n_all and
                    int(manifest['is_fragment_flag'])==fragment[a], f'Frozen label/fragment counts disagree for {a}')
        row = dict(accession=a, sequence_sha256=source['sequence_sha256'], split=source['split'],
                   low_identity_component=source['low_identity_component'], accepted_architecture_qc=True,
                   architecture=source['architecture'], domain_count=count,
                   full_architecture_seen_train=bool(full_train), full_architecture_seen_validation=bool(full_val),
                   full_architecture_actual_train_units=full_train, full_architecture_actual_validation_units=full_val,
                   all_constituent_families_seen_train=all_seen, unseen_constituent_families=';'.join(missing_families),
                   source_fragment=bool(fragment[a]), propagated_in_scope_GO_MF_count=n_all, train_K_positive_count=n_k,
                   label_retention=n_k/n_all if n_all else None, go_eligible=label_pass, go_eligibility_reason=label_reason,
                   go_and_nonfragment_eligible=eligible, frozen_core_sdua=core_member, frozen_seen_reference=seen_member,
                   core_exclusion_reasons=';'.join(exclusions))
        for k in KS:
            tag = f'k{k}'
            subsets = tuple(arch[i:i+k] for i in range(count-k+1))
            unseen = tuple((i,s) for i,s in enumerate(subsets,1) if s not in training_windows[k])
            applicable = count>=k
            status = ('not_applicable_domain_count' if not applicable else
                      'constituent_family_unseen' if not all_seen else
                      STATUS_POSITIVE if unseen else STATUS_ALL_SEEN)
            row.update({f'{tag}_status':status,
                        f'{tag}_scope':'equals_domain_count' if count==k else 'proper_fragment' if count>k else 'not_applicable',
                        f'{tag}_window_instances':len(subsets) if applicable else None,
                        f'{tag}_unseen_window_instances':len(unseen) if applicable else None,
                        f'{tag}_unseen_starts_1_based':';'.join(str(i) for i,_ in unseen),
                        f'{tag}_unseen_windows':';'.join('|'.join(s) for _,s in unseen),
                        f'{tag}_sdua_sub':status==STATUS_POSITIVE if applicable else None})
            if applicable and (full_train or seen_member):
                require(not unseen, f'Train-seen complete architecture has unseen window at {a}, k={k}')
            if row[f'{tag}_sdua_sub'] and eligible and not full_train and not full_val:
                require(core_member, f'All original eligibility passes yet {a} is absent from frozen SDUA core (k={k})')
        for k,name in PATTERNS.items():
            row[name] = (row[f'k{k-1}_status']==STATUS_ALL_SEEN and row[f'k{k}_sdua_sub']) if count>=k else None
        rows.append(row)
    require(core==set(frozen['core_sdua_test']) and seen==set(frozen['seen_reference_test']),
            'Reconstructed original evaluation membership does not match the manifests')
    require(sum(r['go_eligible'] for r in rows)==1959, 'Frozen low-ID GO/retention count mismatch')
    return rows, {k:len(training_windows[k]) for k in KS}


def architecture_count(rows):
    return len({r['architecture'] for r in rows})


def counts(rows, prefix):
    return {f'{prefix}_proteins':len(rows),f'{prefix}_unique_full_architectures':architecture_count(rows)}


def exposures(group, rows, d):
    for k in KS:
        remaining = [r for r in rows if r['domain_count']>=k]
        with_families = [r for r in remaining if r['all_constituent_families_seen_train']]
        positives = [r for r in with_families if r[f'k{k}_sdua_sub']]
        yield dict(population=group, total_domain_count=d, k=k, **counts(rows,'population'),
                   **counts(remaining,'applicable'), **counts(with_families,'applicable_all_families_seen'),
                   **counts([r for r in with_families if r[f'k{k}_status']==STATUS_ALL_SEEN],'all_k_windows_seen'),
                   **counts(positives,'sdua_sub'),
                   **counts([r for r in positives if r['domain_count']==k],'sdua_sub_equals_total_domains'),
                   **counts([r for r in positives if r['domain_count']>k],'sdua_sub_proper_fragment'),
                   **counts([r for r in positives if r['full_architecture_seen_train']],'sdua_sub_full_arch_seen_train'),
                   **counts([r for r in positives if r['full_architecture_seen_validation']],'sdua_sub_full_arch_seen_validation'),
                   **counts([r for r in positives if not r['full_architecture_seen_train'] and
                             not r['full_architecture_seen_validation']],'sdua_sub_full_arch_absent_train_validation'),
                   **counts([r for r in remaining if r['domain_count']==k and not r['full_architecture_seen_train']
                             and r[f'k{k}_status']==STATUS_ALL_SEEN],'whole_test_window_seen_inside_longer_train_arch'),
                   sdua_sub_pct_of_applicable=round(100*len(positives)/len(remaining),6) if remaining else None)


def nested(group, rows, d):
    for k,name in PATTERNS.items():
        pool = [r for r in rows if r['domain_count']>=k]
        prior = [r for r in pool if r[f'k{k-1}_status']==STATUS_ALL_SEEN]
        positive = [r for r in prior if r[name]]
        yield dict(population=group, total_domain_count=d, pattern=name, longer_k=k, **counts(rows,'population'),
                   **counts(pool,'applicable'), **counts(prior,'shorter_k_all_windows_seen'),
                   **counts(positive,'pattern'), **counts([r for r in positive if r['domain_count']==k],'pattern_equals_total_domains'),
                   **counts([r for r in positive if r['domain_count']>k],'pattern_proper_fragment'))


def csv_out(path, rows, fields=None):
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',newline='') as stream:
        keys = list(rows[0]) if fields is None else fields
        writer = csv.DictWriter(stream,fieldnames=keys,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    files,hashes = verify_inputs()
    frozen = {name:checked_index(read(file),name) for name,file in files.items()}
    require([len(frozen[n]) for n in files]==[17839,3123,406,466],'Frozen population counts differ')
    roles = [set(r['sequence_sha256'] for r in rows.values()) for rows in frozen.values()]
    require(len(set.union(*roles))==sum(map(len,roles)),'Frozen manifests are not disjoint')
    rows,vocab = pool_and_eligibility(frozen)
    populations = dict(zip(GROUP_NAMES, (rows, [r for r in rows if r['go_eligible']],
                    [r for r in rows if r['go_and_nonfragment_eligible']], [r for r in rows if r['frozen_core_sdua']],
                    [r for r in rows if r['frozen_seen_reference']])))
    stats = [line for name,items in populations.items() for line in exposures(name,items,'all')]
    domains_stats = [line for name,items in populations.items() for d in DOMAIN_COUNTS
                     for line in exposures(name,[r for r in items if r['domain_count']==d],d)]
    nested_stats = [line for name,items in populations.items() for d in ('all',*DOMAIN_COUNTS)
                    for line in nested(name,items if d=='all' else [r for r in items if r['domain_count']==d],d)]
    outside = [dict(r,positive_k=';'.join(str(k) for k in KS if r[f'k{k}_sdua_sub']))
               for r in rows if not r['frozen_core_sdua'] and any(r[f'k{k}_sdua_sub'] for k in KS)]
    require(all(r['core_exclusion_reasons'] and not r['full_architecture_seen_train'] for r in outside),
            'A positive outside core lacks an original eligibility exclusion')
    reason_stats = []
    for subset in ('any',*KS):
        candidates = outside if subset=='any' else [r for r in outside if r[f'k{subset}_sdua_sub']]
        reasons = sorted({reason for r in candidates for reason in r['core_exclusion_reasons'].split(';')})
        for reason in reasons:
            matching = [r for r in candidates if reason in r['core_exclusion_reasons'].split(';')]
            singleton = [r for r in matching if r['core_exclusion_reasons']==reason]
            reason_stats.append(dict(k=subset,reason=reason,**counts(candidates,'outside_core_denominator'),
                                     **counts(matching,'with_reason'),**counts(singleton,'only_this_reason')))
    combo_stats = []
    for combo in sorted({r['core_exclusion_reasons'] for r in outside}):
        selected = [r for r in outside if r['core_exclusion_reasons']==combo]
        combo_stats.append(dict(exclusion_combination=combo,**counts(selected,'outside_core')))
    outputs = {
        'protein_fragment_exposure.csv.gz':rows,
        'exposure_by_population.csv':stats,
        'exposure_by_domain_count.csv':domains_stats,
        'nested_novelty.csv':nested_stats,
        'outside_core_sdua_sub_candidates.csv.gz':outside,
        'outside_core_exclusion_reasons.csv':reason_stats,
        'outside_core_exclusion_combinations.csv':combo_stats,
    }
    for name,table in outputs.items():
        csv_out(OUT/name,table)
    audit = dict(input_sha256=hashes, output_sha256={name:file_hash(OUT/name) for name in outputs},
                 supervised_train_units=17839, supervised_validation_units=3123, train_distinct_ordered_window_vocabulary=vocab,
                 cohorts={name:counts(items,'population') for name,items in populations.items()},
                 outside_core_any_k=counts(outside,'outside_core'),
                 outside_core_reason_counts=reason_stats,
                 checks=dict(frozen_core_and_seen_membership_exactly_reproduced=True,
                             seen_reference_missing_defined_windows=0,
                             sub_k_positives_passing_all_core_eligibility_outside_original_core=0,
                             exact_train_architecture_implies_all_contiguous_windows_seen=True))
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({key:audit[key] for key in ('cohorts','outside_core_any_k','checks')},indent=2))


if __name__=='__main__':
    main()
