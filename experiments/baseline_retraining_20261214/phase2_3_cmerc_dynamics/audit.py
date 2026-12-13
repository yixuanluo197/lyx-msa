"""Read-only six-Seed source/environment and Train-only curriculum audit.

This script hashes checkpoints without deserializing tensors and performs no
model construction, forward, training, or Test data/label access. Aggregate
comparisons contain no raw Dialogue IDs, labels, probabilities, or difficulty.
"""
import argparse
import csv
from itertools import combinations, groupby
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import kendalltau, rankdata

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from baseline_seed_visual_extension import report as reused
from baseline_protocol_repair.provenance import sha256
from hybrid_feature_reproduction.train import order_for_training as original_order

SEEDS = reused.SEEDS
EPOCHS = (1, 20, 40, 80)
STATUS = 'READ_ONLY_TRAIN_VALIDATION_DYNAMICS_AUDIT_NOT_CAUSAL_EVIDENCE'
DEFAULT_NEW = Path('/data2/yb/paper/.lyx-baseline-phase2_2-runs-20261211/iemocap')
PUBLIC_OLD = REPO/'experiments/baseline_retraining_20261211/phase2_2_seed_and_meld_visual'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def rank_similarity(a, b):
    """Average tied ranks for Spearman; Kendall's tie-corrected tau-b."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    require(a.ndim == b.ndim == 1 and len(a) == len(b) and len(a) >= 2,
            'Rank comparisons require aligned nontrivial one-dimensional cohorts')
    require(np.isfinite(a).all() and np.isfinite(b).all(), 'Nonfinite difficulty')
    ties_a, ties_b = len(a)-len(np.unique(a)), len(b)-len(np.unique(b))
    result = {'spearman': None, 'kendall_tau_b': None, 'ties_a': ties_a, 'ties_b': ties_b,
              'status': 'ESTIMABLE', 'statistical_significance_claim': False}
    if len(np.unique(a)) == 1 or len(np.unique(b)) == 1:
        return {**result, 'status': 'NOT_ESTIMABLE_CONSTANT_DIFFICULTY'}
    result['spearman'] = float(np.corrcoef(rankdata(a, method='average'), rankdata(b, method='average'))[0,1])
    result['kendall_tau_b'] = float(kendalltau(a, b, variant='b').statistic)
    require(all(math.isfinite(result[k]) for k in ('spearman','kendall_tau_b')), 'Unexplained nonfinite rank coefficient')
    return result


def curriculum_order(scores, epoch, rate):
    """Exactly reproduce stable ascending difficulty, then Canonical-order restore."""
    scores = np.asarray(scores, dtype=np.float64)
    require(scores.ndim == 1 and len(scores) and np.isfinite(scores).all(), 'Invalid difficulty roster')
    require(isinstance(epoch, int) and epoch >= 1 and 0 < rate <= 1, 'Invalid curriculum schedule')
    ranked = sorted(range(len(scores)), key=lambda i: scores[i])
    ratio = min(1.0, round(rate*epoch, 2))
    selected = sorted(ranked[:int(ratio*len(scores))])
    return ranked, selected, ratio


def prefix_similarity(a, b, epoch, rate):
    require(len(a) == len(b), 'Prefix comparison requires the same Canonical cohort')
    rank_a, restored_a, ratio = curriculum_order(a, epoch, rate)
    rank_b, restored_b, ratio_b = curriculum_order(b, epoch, rate)
    require(ratio == ratio_b and len(restored_a) == len(restored_b), 'Curriculum sizes differ')
    n = len(restored_a)
    intersection = len(set(restored_a) & set(restored_b))
    union = len(set(restored_a) | set(restored_b))
    return {'course_ratio': ratio, 'selected_a': n, 'selected_b': n,
            'intersection': intersection, 'union': union,
            'jaccard': intersection/union if union else None,
            'same_size_overlap_rate': intersection/n if n else None,
            'restored_order_equal': restored_a == restored_b,
            'rank_prefix_order_equal': rank_a[:n] == rank_b[:n],
            'restored_position_agreement': sum(x==y for x,y in zip(restored_a,restored_b))/n if n else None,
            'status': 'ESTIMABLE' if n else 'NOT_ESTIMABLE_EMPTY_PREFIX'}


def validate_difficulty(record, canonical_groups, teacher, child, *, seed, source_lock, input_sha, difficulty_sha):
    required = {'role':'train','dataset':'IEMOCAP','objective':'weighted_nll','model':'m3net',
                'seed':seed,'test_labels_read':False,'source_lock_sha256':source_lock,
                'input_sha256':input_sha,'unknown_supervised_rows':0,
                'm3net_checkpoint_sha256':teacher['checkpoint_sha256'],
                'm3net_selection_sha256':teacher['selection_sha256']}
    require(all(record.get(k) == v for k,v in required.items()), 'Train-only difficulty provenance changed')
    require(child['difficulty'] == {'sha256':difficulty_sha, 'teacher_checkpoint_sha256':teacher['checkpoint_sha256']},
            'CMERC consumed a different difficulty/Teacher')
    rows = record['dialogues']
    require(len(rows) == len(canonical_groups) and len({r['id'] for r in rows}) == len(rows),
            'Difficulty Dialogue bijection changed')
    require([(r['id'],r['utterances'],r['known']) for r in rows] == canonical_groups,
            'Difficulty Canonical context/order/known mask changed')
    require(record['context_rows'] == sum(r[1] for r in canonical_groups)
            and record['known_supervised_rows'] == sum(r[2] for r in canonical_groups),
            'Difficulty context/supervision denominator changed')
    require(all(math.isfinite(r[k]) for r in rows for k in ('difficulty','modality_rank','context_rank')),
            'Nonfinite saved difficulty')
    return np.asarray([r['difficulty'] for r in rows], dtype=np.float64)


def curriculum_rows(scores):
    require(set(scores) == set(SEEDS), 'All six predeclared Seeds are required')
    rows = []
    for a,b in combinations(SEEDS,2):
        ranks = rank_similarity(scores[a],scores[b])
        for epoch in (None,*EPOCHS):
            prefix = prefix_similarity(scores[a],scores[b],epoch,.15) if epoch else {}
            # Fixed common schema; missing coefficients are explicit for prefix-only rows.
            rows.append({'seed_a':a,'seed_b':b,'dataset':'IEMOCAP','train_dialogues':len(scores[a]),
                         'analysis':'CURRICULUM_PREFIX' if epoch else 'FULL_DIFFICULTY_RANKING',
                         'epoch':epoch if epoch else '',
                         'spearman_average_ties':ranks['spearman'] if not epoch else None,
                         'kendall_tau_b':ranks['kendall_tau_b'] if not epoch else None,
                         'extra_tied_items_a':ranks['ties_a'],'extra_tied_items_b':ranks['ties_b'],
                         **{k:prefix.get(k) for k in ('course_ratio','selected_a','selected_b','intersection','union',
                             'jaccard','same_size_overlap_rate','restored_order_equal','rank_prefix_order_equal',
                             'restored_position_agreement')},
                         'estimability':prefix.get('status',ranks['status']),
                         'statistical_significance_claim':False})
    require(len(rows)==75, 'Missing pair/schedule comparisons')
    return rows


def flatten(record, prefix=''):
    result = {}
    for key,value in sorted(record.items()):
        name = prefix+'.'+key if prefix else key
        if isinstance(value,dict):
            result.update(flatten(value,name))
        else:
            result[name] = json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False)
    return result


def diff_rows(category, values):
    seeds = sorted(values)
    result = []
    for field in sorted(set().union(*(set(x) for x in values.values()))):
        present = [field in values[s] for s in seeds]
        data = [values[s].get(field) for s in seeds]
        comparison = ('NOT_PRESENT_IN_ALL_SOURCES' if not all(present) else
                      ('ALL_PRESENT_EQUAL' if len(set(data))==1 else 'ALL_PRESENT_DIFFERENT'))
        result.append({'category':category,'field':field,'comparison':comparison,
                       **{'seed_'+str(s): values[s].get(field,'NOT_PRESENT') for s in seeds}})
    return result


def digest(record):
    import hashlib
    return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def specs():
    return reused.seed_specs(DEFAULT_NEW,DEFAULT_NEW/'execution_source',
        '/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2',
        '/data2/yb/paper/.lyx-baseline-phase2-runs-20261211-r2/execution_source',
        '/data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211',
        '/data2/yb/paper/.lyx-baseline-phase2_1-runs-20261211/execution_source')


def collect(source_root):
    published = read(PUBLIC_OLD/'IEMOCAP_SOURCE_MANIFEST.json')
    canonical = reused.canonical_metadata(source_root,'train')
    groups = []
    for dialogue,items in groupby(zip(canonical['keys'],canonical['known']), key=lambda x:x[0][0]):
        values = list(items)
        groups.append((dialogue,len(values),sum(bool(x[1]) for x in values)))
    require(len(groups)==108, 'Canonical Train Dialogue count changed')
    scores, source_maps, environments, configurations, runtimes, proofs = {}, {}, {}, {}, {}, {}
    audit_files = {str(PUBLIC_OLD/'IEMOCAP_SOURCE_MANIFEST.json'):sha256(PUBLIC_OLD/'IEMOCAP_SOURCE_MANIFEST.json'),
                   canonical['receipt']['path']:canonical['receipt']['sha256']}
    for spec in specs():
        seed,private,snapshot = spec['seed'],spec['private'],spec['snapshot']
        with reused.scoped_validator(seed,spec['status'],spec['config']):
            result = reused.previous.collect(private,snapshot,verify_checkpoints=True)
        old = published['source_audits'][str(seed)]
        require(result['source_lock_sha256']==old['source_lock_sha256']
                and result['private_receipts_sha256']==old['private_receipts_sha256'],
                'Actual execution differs from completed Phase2.2 publication')
        rows = {r['model']:r for r in result['results']}
        case = private/'cases/IEMOCAP/weighted_nll'
        path = case/'difficulty.json'
        scores[seed] = validate_difficulty(read(path),groups,rows['m3net'],read(case/'runs/cmerc/effective.json'),
            seed=seed,source_lock=result['source_lock_sha256'],input_sha=rows['m3net']['input_sha256'],difficulty_sha=sha256(path))
        source_maps[seed] = result['source_lock']['files_sha256']
        original_path = Path(original_order.__code__.co_filename).resolve()
        relative_path = original_path.relative_to(REPO).as_posix()
        require(sha256(original_path)==source_maps[seed][relative_path], 'Original order function differs from actual frozen execution')
        for epoch in EPOCHS:
            ranked,restored,ratio = curriculum_order(scores[seed],epoch,.15)
            actual_order,actual_ratio = original_order([None]*len(scores[seed]),
                spec['config']('IEMOCAP','cmerc','weighted_nll'),ranked,epoch)
            require(actual_order==restored and actual_ratio==ratio, 'Curriculum reconstruction differs from original runtime order')
        env = read(snapshot/'FROZEN_ENVIRONMENT.json')
        environments[seed] = flatten({'runtime':env['runtime'],
            'backend_extensions':env['backend_verification']['extension_versions'],
            'launch_environment':env['launch_environment'],
            'required_additional_launch_environment':env['required_additional_launch_environment']})
        configurations[seed] = flatten({m:spec['config']('IEMOCAP',m,'weighted_nll') for m in ('m3net','cmerc')})
        runtime = result['runtime_verification']
        actual = {}
        for name in result['private_receipts_sha256']:
            if name.startswith('invocations/') and name.endswith('.json') and not name.endswith('_imports.json'):
                invocation = read(private/name)
                if invocation.get('phase')=='train':
                    actual[invocation['model']] = invocation['gpu']
        require(set(actual)=={'m3net','cmerc'}, 'Missing actual training hardware receipt')
        runtimes[seed] = flatten({'hardware':actual,
            'external_module_count':len(runtime['external_module_files_sha256']),
            'external_module_files_sha256_digest':digest(runtime['external_module_files_sha256']),
            'source_commit':result['source_lock']['git_commit'],
            'source_lock_sha256':result['source_lock_sha256']})
        input_manifest = result['input_manifests']['IEMOCAP/weighted_nll']['train']
        require(input_manifest['metadata']['sha256']==canonical['receipt']['sha256'], 'Canonical metadata not the actual training input')
        proofs[str(seed)] = {'source_lock_sha256':result['source_lock_sha256'],
            'source_commit':result['source_lock']['git_commit'], 'difficulty_sha256':sha256(path),
            'm3net_checkpoint_sha256':rows['m3net']['checkpoint_sha256'],
            'cmerc_checkpoint_sha256':rows['cmerc']['checkpoint_sha256'],
            'selected_epochs':{m:rows[m]['selected_epoch'] for m in rows},
            'checkpoint_bytes_verified':True,'same_seed_train_only_teacher_verified':True,
            'original_runtime_curriculum_order_verified':True,
            'epochs_per_model':80,'known_train_rows':5112,'unknown_train_context_rows':51,
            'verified_invocations':runtime['verified_invocations'],
            'private_receipts_sha256':result['private_receipts_sha256']}
        for name in ('SOURCE_LOCK.json','FROZEN_ENVIRONMENT.json','FROZEN_CONFIG.json'):
            audit_files[str(snapshot/name)] = sha256(snapshot/name)
    common = set.intersection(*(set(x) for x in source_maps.values()))
    changed_common = sorted(k for k in common if len({x[k] for x in source_maps.values()})>1)
    diff = []
    for category,values in [('frozen_source_sha256',source_maps),('frozen_runtime_environment',environments),
                            ('actual_configuration',configurations),('verified_training_runtime',runtimes)]:
        diff.extend(diff_rows(category,values))
    evidence = {'status':STATUS,'seeds':list(SEEDS),'source_files':audit_files,'canonical_train_metadata':canonical['receipt'],
        'per_seed_proofs':proofs,'common_frozen_paths':len(common),'changed_common_frozen_paths':changed_common,
        'checkpoint_tensors_deserialized':0,'model_forward_runs':0,'training_runs':0,'test_data_accessed':False,
        'forward_count_scope':'source_environment_and_curriculum_audit_only; B/C diagnostics separately recorded',
        'p_values_reported':False,'output_scope':'aggregate_source_environment_and_curriculum_only',
        'source_formulas':{'difficulty':'(rank_modality+rank_context+speakers)/(speakers+context_length)',
            'ratio':'min(1.0, round(0.15*epoch,2))','selection':'stable ascending saved difficulty; first int(ratio*N); restore sorted Canonical indices',
            'full_cohort_epoch':7,'requested_epochs':list(EPOCHS)},
        'ranking_summary':{'pair_count':15,'ties':'Spearman average ranks; Kendall tau-b; exact-equal saved float scores only'},
        'historical_context':'MELD XP10/XP11 Dropout uses an earlier protocol; existing summaries are context, not an IEMOCAP intervention.'}
    return diff,curriculum_rows(scores),evidence


def write_csv(path,rows):
    require(rows and all(set(x)==set(rows[0]) for x in rows), 'Inconsistent aggregate output schema')
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',default='/data2/yb/paper/lyx-msa/CMERC')
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    paths=[args.output/n for n in ('SOURCE_ENV_DIFF.csv','CURRICULUM_STABILITY.csv','AUDIT_EVIDENCE.json')]
    require(not any(p.exists() for p in paths), 'Preserve existing audit outputs')
    differences,curriculum,evidence=collect(args.source_root)
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(paths[0],differences);write_csv(paths[1],curriculum)
    paths[2].write_text(json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'source_environment_rows':len(differences),'curriculum_rows':len(curriculum),
                      'seed_pairs':15,'common_paths':evidence['common_frozen_paths'],
                      'changed_common':evidence['changed_common_frozen_paths']}))


if __name__=='__main__': main()
