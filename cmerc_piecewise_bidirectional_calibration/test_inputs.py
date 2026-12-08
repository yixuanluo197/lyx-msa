"""Post-freeze, label-blind reuse of signed independent Test perturbation assets."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from .heldout import _Projection, project_json, read_npz_members, sha256_file, validate_frozen_lock, STATUS

__test__ = False


BASE = "1675716fcf93bf3af62c999cd821ae7a0499e082"
COVERAGE_COMMIT = "ffc2006"
COVERAGE_SOURCE = "reports/cmerc_behavioral_reliability_calibration/trimodal_test_coverage/SOURCE_MANIFEST.json"
REGISTRY = "cmerc_test_selection_diagnostic/manifests/SOURCE_ASSETS.json"
SEEDS = tuple(range(20261203,20261208))
MODES = ("text","audio","visual")
PRIMARY = {"text":("mild",), "audio":("pitch_p1","pitch_m1","timbre_mild"),
           "visual":("occlusion_20","blur_sigma2")}
FIELDS = ("dialogue_id","utterance_id","source_utterance_index")
CASE_FIELDS = ("index","condition","start","stop","positions","source_sha256","edited_sha256","valid","reason")
SUPPLEMENT_FIELDS = {'mode','condition','index','edited_sha256','source_sha256','key','clean_log_probabilities',
    'corrupted_log_probabilities','checkpoint_sha256','pair_id','feature_patch_sha256',
    'dataset','split','model','seed','status'}
HEX = re.compile(r"[0-9a-f]{64}\Z")


class MissingTestPredictions(ValueError):
    """The signed assets need supplemental frozen forwards, not silent dropping."""


def object_fields(raw):
    """Return root value byte spans, decoding names but no values."""
    parser=_Projection(raw);position=parser.ws(0)
    if position>=len(parser.raw) or parser.raw[position]!=123:
        raise ValueError("Expected JSON object for blind metadata")
    position=parser.ws(position+1);result={}
    while parser.raw[position]!=125:
        end=parser.string_end(position);name=json.loads(parser.raw[position:end])
        if name in result:raise ValueError("Duplicate source metadata field")
        position=parser.ws(end)
        if parser.raw[position]!=58:raise ValueError("Missing source metadata colon")
        start=parser.ws(position+1);end=parser.skip(start);result[name]=parser.raw[start:end]
        position=parser.ws(end)
        if parser.raw[position]==125:break
        if parser.raw[position]!=44:raise ValueError("Missing metadata comma")
        position=parser.ws(position+1)
    if parser.ws(position+1)!=len(parser.raw):raise ValueError("Trailing source metadata")
    return result


def array_values(raw):
    """Yield array element bytes without materializing excluded nested values."""
    parser=_Projection(raw);position=parser.ws(0)
    if position>=len(parser.raw) or parser.raw[position]!=91:raise ValueError("Expected metadata array")
    position=parser.ws(position+1)
    while parser.raw[position]!=93:
        end=parser.skip(position);yield parser.raw[position:end];position=parser.ws(end)
        if parser.raw[position]==93:break
        if parser.raw[position]!=44:raise ValueError("Missing metadata array comma")
        position=parser.ws(position+1)
    if parser.ws(position+1)!=len(parser.raw):raise ValueError("Trailing metadata array")


def boolean_flag(raw, name, *, required=True):
    """Read a declared access flag only if its lexical value is a boolean literal.

    These metadata names may contain 'labels', but never contain target values.
    The literal check occurs before any decoding, rejecting arrays or numbers.
    """
    fields=object_fields(raw)
    if name not in fields:
        if required:raise ValueError("Missing label-blind source access declaration: "+name)
        return None
    value=fields[name]
    if value not in (b"true",b"false"):raise ValueError("Access flag must be a boolean literal")
    return value==b"true"


def _git(repo, revision, path):
    return subprocess.check_output(["git","show",f"{revision}:{path}"],cwd=repo)


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _keys(raw_keys):return tuple((str(d),str(u),int(i)) for d,u,i in raw_keys)


def _key_sha(keys):return _sha(json.dumps(keys,separators=(",",":"),ensure_ascii=False).encode())


def _canonical_sha(value):return _sha(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def physical_identity(case):
    return case["mode"],case["condition"],int(case["index"]),case["edited_sha256"]


def _remap(path, source_root, recorded_root):
    path=Path(path)
    if path.is_absolute():
        try:path=path.relative_to(recorded_root)
        except ValueError:raise ValueError("Recorded Test source escaped its frozen repository") from None
    if ".." in path.parts:raise ValueError("Escaped Test source path")
    return source_root/path


def _checked_source(record, source_root, recorded_root):
    path=_remap(record["path"],source_root,recorded_root)
    if sha256_file(path)!=record["sha256"]:raise ValueError("Signed Test source changed: "+path.name)
    return path


def _registry(repo, source_root):
    raw=_git(repo,BASE,REGISTRY)
    seed_fields={str(seed):{"cmerc":{"checkpoint":True,"checkpoint_sha256":True,
                  "selection":True,"selection_sha256":True,"effective_config":True,
                  "effective_config_sha256":True,"selected_epoch":True,
                  "validation_predictions_sha256":True,
                  "test_predictions":{"path":True,"sha256":True}}} for seed in SEEDS}
    datasets={}
    for name,ds in (("iemocap_d","IEMOCAP"),("meld_minmax_b","MELD")):
        datasets[name]={"dataset":True,"arm":True,"root":True,"aligned":True,"epochs":True,
            "test_keys_sha256":True,"test_utterances":True,"test_dialogues":True,
            "ref_test_feature_shard":{"path":True,"sha256":True},
            "test_binding":{"sources":{f"{ds}/{m}":{"path":True,"sha256":True} for m in MODES},
                "coverage":{ds:{mode:{name:True for name in ('rows','official_valid','rebuilt_valid','common_valid','common_keys_sha256')}
                    for mode in ('audio','visual')}}},
            "seeds":seed_fields}
    value=project_json(raw,{"canonical":{"path":True,"sha256":True},"canonical_sha256":True,
                            "seeds":True,"datasets":datasets})
    if tuple(value["seeds"])!=SEEDS:raise ValueError("Original CMERC seed registry differs")
    recorded_root=Path(value["canonical"]["path"]).parent.parent
    for group in value["datasets"].values():
        group["root"]=str(_remap(group["root"],source_root,recorded_root))
        group["aligned"]=str(_remap(group["aligned"],source_root,recorded_root))
        for record in group['test_binding']['sources'].values():
            record['path']=str(_remap(record['path'],source_root,recorded_root))
        for entry in group["seeds"].values():
            for name in ("checkpoint","selection","effective_config"):
                entry["cmerc"][name]=str(_remap(entry["cmerc"][name],source_root,recorded_root))
    return value,recorded_root,_sha(raw)


def _cases(raw, mode, keys, feature_rows):
    fields=object_fields(raw);result=[];seen=set()
    for fragment in array_values(fields["cases"]):
        case=project_json(fragment,CASE_FIELDS)
        if not case.get("valid",True):
            if "label" in str(case.get("reason","")).lower():raise ValueError("Test technical eligibility used labels")
            continue
        case["mode"]=mode
        index=case["index"];positions=case["positions"]
        if (type(index) is not int or not 0<=index<len(keys) or case["condition"] not in PRIMARY[mode]
                or type(case["start"]) is not int or type(case["stop"]) is not int
                or not 0<=case["start"]<case["stop"]<=feature_rows
                or len(positions)!=case["stop"]-case["start"] or len(set(positions))!=len(positions)
                or any(type(position) is not int or not 0<=position<len(keys) for position in positions)
                or index not in positions):
            raise ValueError("Signed independent Test case has invalid target/context extent")
        if (not HEX.fullmatch(case["source_sha256"]) or not HEX.fullmatch(case["edited_sha256"])
                or case["source_sha256"]==case["edited_sha256"]):raise ValueError("Invalid independent physical Test edit")
        identity=physical_identity(case)
        if identity in seen:raise ValueError("Duplicate physical version within one fixed Test condition")
        seen.add(identity);case["key"]=keys[index];case["position_keys"]=[keys[i] for i in positions]
        if any(key[0]!=case["key"][0] for key in case["position_keys"]):raise ValueError("Edited context crosses Dialogues")
        result.append(case)
    if {r["condition"] for r in result}!=set(PRIMARY[mode]):raise ValueError("Missing global frozen Test condition")
    return result


def _log_probabilities(values,n,classes):
    if values.shape!=(n,classes) or values.dtype.kind!="f" or not np.isfinite(values).all() or (values>0).any():
        raise ValueError("Malformed frozen Test log probabilities")
    probabilities=np.exp(values.astype(np.float64))
    if not np.allclose(probabilities.sum(axis=1),1,rtol=0,atol=2e-6):raise ValueError("Malformed frozen Test Softmax")
    return probabilities


def _clean(record,source_root,recorded_root,canonical_count,canonical_dialogues,expected_key_sha):
    path=_checked_source(record,source_root,recorded_root)
    archive=read_npz_members(path,(*FIELDS,"log_probabilities"))
    raw_keys=list(zip(*(archive[name].tolist() for name in FIELDS),strict=True));keys=_keys(raw_keys)
    if (len(keys)!=len(set(keys)) or len(keys)!=canonical_count
            or {key[0] for key in keys}!=set(map(str,canonical_dialogues))
            or _key_sha(raw_keys)!=expected_key_sha):raise ValueError("Original Clean Test roster is not complete Canonical Test")
    return path,raw_keys,keys,archive["log_probabilities"]


def audit_test_sources(source_root,repo,private):
    """Authenticate full feature cases and identify only missing frozen forwards.

    Does not read labels, known/correct arrays or historical Test performance.
    Existing signed paired archives cover only the previous tri-modal cohort.
    """
    source_root,repo,private=map(Path,(source_root,repo,private))
    parameters,freeze=validate_frozen_lock(private/'FROZEN_E2_PARAMETERS.json',private/'FREEZE_LOCK.json')
    stage=source_root/'formal_modality_interference/local/trimodal_equal_abs_test_v1'
    public_raw=_git(repo,COVERAGE_COMMIT,COVERAGE_SOURCE)
    public=project_json(public_raw,{"PRIMARY_MODEL":True,"split":True,"seeds":True,"run_lock_sha256":True,
        "scoring_lock_sha256":True,"datasets":{ds:{"canonical_keys_sha256":True,"pair_plan_sha256":True,
        "modality_index_sha256":{mode:True for mode in MODES}} for ds in ("IEMOCAP","MELD")}})
    if public['PRIMARY_MODEL']!='CMERC' or public['split']!='test' or tuple(public['seeds'])!=SEEDS:
        raise ValueError("Historical Test source declaration differs")
    run_raw=(stage/'RUN_LOCK.json').read_bytes();score_raw=(stage/'SCORING_LOCK.json').read_bytes()
    if _sha(run_raw)!=public['run_lock_sha256'] or _sha(score_raw)!=public['scoring_lock_sha256']:
        raise ValueError("Historical Test asset lock signature differs")
    if boolean_flag(run_raw,'test_labels_accessed_at_lock') is not False:
        raise ValueError("Historical Test generation was not label-blind")
    run=project_json(run_raw,{"primary_conditions":{m:True for m in MODES},'formal_validation_protocol_sha256':True})
    if any(set(run['primary_conditions'][m])!=set(PRIMARY[m]) for m in MODES):
        raise ValueError("Historical Test strengths differ from the frozen Validation protocol")
    if run['formal_validation_protocol_sha256']!=parameters['frozen_validation_protocol_sha256']:
        raise ValueError("Historical Test perturbation protocol differs from the frozen Validation protocol")
    scoring=project_json(score_raw,{"predictions":{ds:{str(seed):True for seed in SEEDS} for ds in ('IEMOCAP','MELD')}})
    registry,recorded_root,registry_sha=_registry(repo,source_root)
    canonical_path=_checked_source(registry['canonical'],source_root,recorded_root)
    canonical=project_json(canonical_path.read_bytes(),{'datasets':{ds:{'splits':{'test':{'utterance_count':True,'dialogue_ids':True}}} for ds in ('IEMOCAP','MELD')}})['datasets']
    contexts={};dataset_evidence={}
    for group in registry['datasets'].values():
        dataset=group['dataset'];signed=public['datasets'][dataset];classes={'IEMOCAP':6,'MELD':7}[dataset]
        split=canonical[dataset]['splits']['test'];clean={};raw_keys_ref=None;keys_ref=None
        for seed in SEEDS:
            entry=group['seeds'][str(seed)]['cmerc']
            if entry['checkpoint_sha256']!=parameters['datasets'][dataset]['seeds'][str(seed)]['checkpoint_sha256']:
                raise ValueError("Test checkpoint differs from frozen Validation calibration")
            path,raw_keys,keys,logs=_clean(entry['test_predictions'],source_root,recorded_root,
                split['utterance_count'],split['dialogue_ids'],group['test_keys_sha256'])
            if raw_keys_ref is None:raw_keys_ref,keys_ref=raw_keys,keys
            elif raw_keys!=raw_keys_ref:raise ValueError("Original Clean canonical Test order differs across seeds")
            probabilities=_log_probabilities(logs,len(keys),classes)
            clean[seed]={'path':path,'logs':logs,'probabilities':probabilities}
        if _key_sha(raw_keys_ref)!=signed['canonical_keys_sha256']:
            raise ValueError("Historical perturbation positions differ from complete original Clean Test order")
        feature_arrays={};all_cases=[];index_evidence={}
        for mode in MODES:
            index_path=stage/dataset/(mode+'.json');raw=index_path.read_bytes()
            if _sha(raw)!=signed['modality_index_sha256'][mode]:raise ValueError("Signed Test condition index changed")
            meta=project_json(raw,['dataset','modality','split','feature_sha256','roster_sha256'])
            if (meta['dataset'],meta['modality'],meta['split'])!=(dataset,mode,'test'):raise ValueError("Wrong Test source role")
            if mode=='audio' and boolean_flag(raw,'test_labels_opened',required=False) is True:
                raise ValueError("Audio feature generation used Test labels")
            array_path=stage/dataset/(mode+'.npy')
            if sha256_file(array_path)!=meta['feature_sha256']:raise ValueError("Signed independent Test features changed")
            array=np.load(array_path,allow_pickle=False,mmap_mode='r')
            dimensions={'text':(4,1024),'audio':((1582,) if dataset=='IEMOCAP' else (300,)),'visual':(342,)}
            if array.dtype!=np.float32 or array.shape[1:]!=dimensions[mode] or not np.isfinite(array).all():
                raise ValueError("Invalid frozen Test feature archive")
            feature_arrays[mode]=array
            cases=_cases(raw,mode,keys_ref,len(array));all_cases.extend(cases)
            index_evidence[mode]={'index_sha256':_sha(raw),'feature_sha256':meta['feature_sha256'],
                'physical_cases':len(cases),'target_utterances':len({c['index'] for c in cases}),
                'condition_counts':dict(Counter(c['condition'] for c in cases))}
        case_map={physical_identity(c):c for c in all_cases}
        plan_path=stage/dataset/'PAIR_PLAN.json';plan_raw=plan_path.read_bytes()
        if _sha(plan_raw)!=signed['pair_plan_sha256'] or boolean_flag(plan_raw,'labels_opened') is not False:
            raise ValueError("Historical Test pair-plan signature or blind declaration differs")
        plan_fields=object_fields(plan_raw);candidates=[]
        for fragment in array_values(plan_fields['candidates']):
            case=project_json(fragment,(*CASE_FIELDS,'mode'));identity=physical_identity(case)
            if identity not in case_map or any(case[name]!=case_map[identity][name] for name in ('start','stop','positions','source_sha256')):
                raise ValueError("Old paired prediction references an unregistered physical feature case")
            candidates.append(case_map[identity])
        if len({physical_identity(c) for c in candidates})!=len(candidates):raise ValueError("Duplicate old Test pair")
        for seed in SEEDS:
            entry=group['seeds'][str(seed)]['cmerc'];prediction_path=stage/dataset/f'{seed}.npz'
            expected_sha=scoring['predictions'][dataset][str(seed)]
            if sha256_file(prediction_path)!=expected_sha:raise ValueError("Signed old paired Test prediction changed")
            receipt_raw=(stage/dataset/f'{seed}.json').read_bytes()
            receipt=project_json(receipt_raw,['dataset','seed','model','role','checkpoint_sha256','prediction_sha256','pair_plan_sha256','pairs'])
            if (receipt['dataset'],receipt['seed'],receipt['model'],receipt['role'],receipt['checkpoint_sha256'],receipt['prediction_sha256'],receipt['pair_plan_sha256'],receipt['pairs'])!=(dataset,seed,'cmerc','test',entry['checkpoint_sha256'],expected_sha,signed['pair_plan_sha256'],len(candidates)) or boolean_flag(receipt_raw,'labels_accessed') is not False:
                raise ValueError("Old paired Test receipt does not bind the frozen source")
            names=(*FIELDS,'clean_log_probabilities','corrupted_log_probabilities')
            with np.load(prediction_path,allow_pickle=False) as archive:
                arrays={name:archive[name] for name in names}
            paired_keys=_keys(list(zip(*(arrays[name].tolist() for name in FIELDS),strict=True)))
            if paired_keys!=keys_ref:raise ValueError("Historical paired archive lost full Canonical Clean identities")
            p=_log_probabilities(arrays['clean_log_probabilities'],len(keys_ref),classes)
            q=_log_probabilities(arrays['corrupted_log_probabilities'],len(candidates),classes)
            if (not np.array_equal(p.argmax(axis=1),clean[seed]['probabilities'].argmax(axis=1))
                    or np.max(np.abs(p-clean[seed]['probabilities']))>1e-4):
                raise ValueError("Historical full Clean replay differs from original frozen Test predictions")
            existing={}
            for i,case in enumerate(candidates):
                if paired_keys[case['index']]!=case['key']:
                    raise ValueError("Old paired Clean prediction differs from original canonical Clean")
                existing[physical_identity(case)]={'case':case,'clean_log_probabilities':arrays['clean_log_probabilities'][case['index']].copy(),
                    'corrupted_log_probabilities':arrays['corrupted_log_probabilities'][i].copy(),'checkpoint_sha256':entry['checkpoint_sha256']}
            missing=[case for case in all_cases if physical_identity(case) not in existing]
            contexts[dataset,seed]={'dataset':dataset,'seed':seed,'keys':keys_ref,'raw_keys':raw_keys_ref,
                'group':group,'test_binding':group['test_binding'],'clean_log_probabilities':clean[seed]['logs'],'c0':clean[seed]['probabilities'].max(axis=1),
                'clean_top1':clean[seed]['probabilities'].argmax(axis=1),'feature_arrays':feature_arrays,
                'expected_cases':all_cases,'cases':missing,'existing':existing,
                'parameters_path':str(private/'FROZEN_E2_PARAMETERS.json'),'freeze_lock_path':str(private/'FREEZE_LOCK.json')}
        dataset_evidence[dataset]={'canonical_rows':len(keys_ref),'canonical_keys_sha256':_key_sha(raw_keys_ref),
            'all_independent_physical_cases':len(all_cases),'existing_paired_cases_per_seed':len(candidates),
            'missing_paired_cases_per_seed':len(all_cases)-len(candidates),'indices':index_evidence,
            'pair_plan_sha256':signed['pair_plan_sha256'],
            'original_clean_prediction_sha256':{str(seed):group['seeds'][str(seed)]['cmerc']['test_predictions']['sha256'] for seed in SEEDS},
            'old_paired_prediction_sha256':scoring['predictions'][dataset]}
    provenance={'status':STATUS,'visual':'V0','labels_read':False,'known_masks_read':False,'prior_test_metrics_read':False,
        'source_registry_commit':BASE,'source_registry_path':REGISTRY,'source_registry_sha256':registry_sha,
        'historical_source_commit':COVERAGE_COMMIT,'historical_source_manifest_sha256':_sha(public_raw),
        'historical_run_lock_sha256':public['run_lock_sha256'],'historical_scoring_lock_sha256':public['scoring_lock_sha256'],
        'historical_perturbation_protocol_sha256':run['formal_validation_protocol_sha256'],
        'parameters_sha256':sha256_file(private/'FROZEN_E2_PARAMETERS.json'),'freeze_lock_sha256':sha256_file(private/'FREEZE_LOCK.json'),
        'datasets':dataset_evidence,'label_source_deferred_until_prediction_seal':True}
    (private/'SIGNED_TEST_ASSET_AUDIT.json').write_text(json.dumps(provenance,indent=2,allow_nan=False)+'\n')
    return {'contexts':contexts,'provenance':provenance,'source_root':source_root,'repo':repo,'private':private}


def _supplement(context,extra,private):
    if not context['cases']:
        if extra:raise ValueError("No supplemental predictions were requested")
        return [],None
    if not isinstance(extra,tuple) or len(extra)!=2:
        raise MissingTestPredictions("Missing full signed supplemental prediction receipt")
    records,receipt=extra
    expected={'status':STATUS,'phase':'full_missing','dataset':context['dataset'],'seed':context['seed'],
        'model':'cmerc','parameters_sha256':sha256_file(private/'FROZEN_E2_PARAMETERS.json'),
        'freeze_lock_sha256':sha256_file(private/'FREEZE_LOCK.json'),
        'checkpoint_sha256':context['group']['seeds'][str(context['seed'])]['cmerc']['checkpoint_sha256'],
        'record_count':len(context['cases']),
        'case_identities_sha256':_canonical_sha([physical_identity(c) for c in context['cases']])}
    if (any(receipt.get(k)!=value for k,value in expected.items())
            or receipt.get('labels_accessed') is not False or receipt.get('complete_missing_set') is not True):
        raise ValueError("Supplemental Test receipt is incomplete, unbound or not a full label-blind run")
    if (receipt.get('e1_used') is not False or receipt.get('supervision_accessed') is not False
            or receipt.get('clean_original_top1_exact') is not True
            or receipt.get('all_original_input_fingerprints_unchanged') is not True
            or receipt.get('no_new_perturbations_or_features') is not True):
        raise ValueError("Supplemental Test forward lacks the required independent-input QC")
    replay_error=receipt.get('clean_probability_max_abs_error')
    if (not isinstance(replay_error,(float,int)) or not np.isfinite(replay_error)
            or not 0<=replay_error<=1e-4):
        raise ValueError("Supplemental Clean replay exceeds the frozen probability tolerance")
    path=Path(receipt['records_path']).resolve()
    if not path.is_relative_to(private.resolve()) or sha256_file(path)!=receipt['records_sha256']:
        raise ValueError("Supplemental Test record bytes changed or escaped the experiment")
    loaded=[]
    with path.open('rb') as stream:
        for line in stream:
            if set(object_fields(line))!=SUPPLEMENT_FIELDS:raise ValueError("Unexpected or label-bearing supplemental record fields")
            row=project_json(line,SUPPLEMENT_FIELDS)
            if (row['dataset'],row['seed'],row['split'],row['model'],row['status'])!=(context['dataset'],context['seed'],'test','cmerc',STATUS):
                raise ValueError("Supplemental Test record scope differs")
            loaded.append(row)
    if (len(records)!=len(context['cases']) or _canonical_sha(records)!=receipt['records_canonical_sha256']
            or _canonical_sha(loaded)!=receipt['records_canonical_sha256']):
        raise ValueError("Supplemental in-memory records differ from their sealed JSONL")
    return records,receipt


def complete_blind_test(audit,supplements):
    """Join signed old pairs with newly sealed missing-only forward records."""
    contexts=audit['contexts'];jobs=[];availability=[];private_rows=[];supplement_evidence={};matrix_digests={}
    validate_frozen_lock(audit['private']/'FROZEN_E2_PARAMETERS.json',audit['private']/'FREEZE_LOCK.json')
    for (dataset,seed),context in sorted(contexts.items()):
        expected={physical_identity(c):c for c in context['expected_cases']};records=dict(context['existing'])
        extra,receipt=_supplement(context,supplements.get((dataset,seed)),audit['private'])
        if receipt is not None:supplement_evidence[f'{dataset}/{seed}']=receipt
        for record in extra:
            identity=physical_identity(record)
            if identity not in expected or identity in records:raise ValueError("Unexpected or duplicate supplemental Test forward")
            case=expected[identity]
            if tuple(record['key'])!=case['key'] or record['source_sha256']!=case['source_sha256']:
                raise ValueError("Supplemental Test identity differs from registered physical edit")
            if record['checkpoint_sha256']!=context['group']['seeds'][str(seed)]['cmerc']['checkpoint_sha256']:
                raise ValueError("Supplemental Test forward used another checkpoint")
            records[identity]={'case':case,'clean_log_probabilities':np.asarray(record['clean_log_probabilities']),
                'corrupted_log_probabilities':np.asarray(record['corrupted_log_probabilities']),'checkpoint_sha256':record['checkpoint_sha256']}
        if set(records)!=set(expected):
            raise MissingTestPredictions(f'{dataset}/{seed}: {len(set(expected)-set(records))} missing independent Test predictions')
        n=len(context['keys']);matrix=np.full((n,15),np.nan);observed=np.zeros(matrix.shape,dtype=bool)
        grouped=defaultdict(list);classes={'IEMOCAP':6,'MELD':7}[dataset]
        clean=np.exp(context['clean_log_probabilities'].astype(np.float64))
        for identity,record in records.items():
            case=record['case'];index=case['index']
            p=_log_probabilities(np.asarray(record['clean_log_probabilities'])[None,:],1,classes)[0]
            q=_log_probabilities(np.asarray(record['corrupted_log_probabilities'])[None,:],1,classes)[0]
            if np.argmax(p)!=context['clean_top1'][index] or np.max(np.abs(p-clean[index]))>1e-4:
                raise ValueError("Supplemental Clean replay is inconsistent with original C0")
            drop=context['c0'][index]-q[context['clean_top1'][index]]
            mu=float(np.argmax(q)!=context['clean_top1'][index])*float(q.max())
            grouped[index,case['mode'],case['condition']].append((float(drop),mu))
        by_mode=defaultdict(list)
        for (index,mode,condition),values in grouped.items():
            by_mode[index,mode].append(np.asarray(values,dtype=float).mean(axis=0))
        for (index,mode),values in by_mode.items():
            d,mu=np.asarray(values).mean(axis=0);m=MODES.index(mode)
            matrix[index,5*m+1:5*m+3]=[d,mu];observed[index,5*m+1:5*m+3]=True
        mask=np.column_stack([observed[:,m*5:(m+1)*5].any(axis=1) for m in range(3)])
        patterns=[''.join(letter for letter,take in zip('TAV',flags) if take) or 'NONE' for flags in mask]
        for pattern in ('NONE','T','A','V','TA','TV','AV','TAV'):
            count=patterns.count(pattern)
            availability.append({'dataset':dataset,'seed':seed,'split':'test','pattern':pattern,'n_utterances':count,
                'canonical_denominator':n,'coverage':count/n,'status':STATUS,'visual':'V0'})
        for index,key in enumerate(context['keys']):
            private_rows.append({'dataset':dataset,'seed':seed,'key':key,'pattern':patterns[index],
                'status':STATUS,'split':'test','visual':'V0','physical_condition_k':{
                    f'{mode}:{condition}':len(values) for (position,mode,condition),values in grouped.items() if position==index}})
        matrix_path=audit['private']/f'{dataset}_{seed}_blind_behavior.npz'
        np.savez_compressed(matrix_path,features=matrix,observed=observed,
                            **{name:np.asarray([key[j] for key in context['keys']]) for j,name in enumerate(FIELDS)})
        matrix_digests[matrix_path.name]=sha256_file(matrix_path)
        jobs.append({'dataset':dataset,'seed':seed,'keys':context['keys'],'groups':np.asarray([k[0] for k in context['keys']]),
            'c0':context['c0'].copy(),'clean_top1':context['clean_top1'].copy(),'features':matrix,'observed':observed,
            'checkpoint_sha256':context['group']['seeds'][str(seed)]['cmerc']['checkpoint_sha256']})
    path=audit['private']/'BLIND_TEST_AVAILABILITY.jsonl'
    with path.open('w') as stream:
        for row in private_rows:stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    provenance={**audit['provenance'],'completed_independent_pairs':True,'supplemental_forward_receipts':supplement_evidence,
        'private_availability_sha256':sha256_file(path),'private_behavior_arrays_sha256':matrix_digests,
        'all_canonical_rows_retained':True}
    return jobs,provenance,availability


def load_blind_test(source_root,repo,private,*,supplements=None,audit=None):
    audit=audit if audit is not None else audit_test_sources(source_root,repo,private)
    return complete_blind_test(audit,supplements or {})


def assemble_blind_inputs(audit,supplement_paths):
    """Accept live (records,receipt) pairs or immutable receipt paths from workers."""
    private=audit['private']
    validate_frozen_lock(private/'FROZEN_E2_PARAMETERS.json',private/'FREEZE_LOCK.json')
    supplements={}
    receipt_fields=['status','phase','dataset','seed','model','split','parameters_sha256','freeze_lock_sha256',
        'checkpoint_sha256','record_count','case_identities_sha256','complete_missing_set','records_path',
        'records_sha256','records_canonical_sha256','clean_original_top1_exact','clean_probability_max_abs_error',
        'clean_log_probability_max_abs_error','clean_batches_replayed','all_original_input_fingerprints_unchanged',
        'no_new_perturbations_or_features','supervision_accessed','e1_used','elapsed_seconds','q_cases_per_second']
    for key,value in supplement_paths.items():
        if isinstance(value,tuple):supplements[key]=value;continue
        receipt_path=Path(value).resolve()
        if not receipt_path.is_relative_to(private.resolve()):raise ValueError("Supplemental receipt escaped the experiment")
        raw=receipt_path.read_bytes();receipt=project_json(raw,receipt_fields)
        receipt['labels_accessed']=boolean_flag(raw,'labels_accessed')
        record_path=Path(receipt['records_path']).resolve()
        if not record_path.is_relative_to(private.resolve()) or sha256_file(record_path)!=receipt['records_sha256']:
            raise ValueError("Supplemental record signature differs before projection")
        rows=[]
        with record_path.open('rb') as stream:
            for line in stream:
                if set(object_fields(line))!=SUPPLEMENT_FIELDS:raise ValueError("Unexpected supplemental record fields")
                rows.append(project_json(line,SUPPLEMENT_FIELDS))
        supplements[key]=(rows,receipt)
    return complete_blind_test(audit,supplements)


def label_sources_after_prediction_seal(source_root,repo,private,seal_path=None):
    """Resolve signed label descriptors only after all ten prediction seals pass.

    This returns paths/hashes/schema metadata, not Test label values. The separate
    heldout.read_test_labels_after_seal entry point performs the actual decode.
    """
    from .heldout import verify_prediction_seal
    source_root,repo,private=map(Path,(source_root,repo,private))
    verify_prediction_seal(seal_path or private/'PREDICTION_SEAL.json',
        parameters_path=private/'FROZEN_E2_PARAMETERS.json',freeze_lock_path=private/'FREEZE_LOCK.json')
    raw=_git(repo,BASE,REGISTRY)
    # The forbidden-name check on the generic blind projector is intentionally
    # bypassed only here, after the global pre-label prediction gate succeeds.
    allowed={'canonical':{'path':True},'datasets':{name:{'dataset':True,'label_schema':True,
        'label_file':{'path':True,'sha256':True}} for name in ('iemocap_d','meld_minmax_b')}}
    parser=_Projection(raw);metadata,end=parser.take(0,allowed)
    if parser.ws(end)!=len(parser.raw):raise ValueError("Trailing original label metadata")
    recorded_root=Path(metadata['canonical']['path']).parent.parent
    result={}
    for group in metadata['datasets'].values():
        result[group['dataset']]={'path':_remap(group['label_file']['path'],source_root,recorded_root),
            'sha256':group['label_file']['sha256'],'label_schema':'av' if group['label_schema']=='av' else 'masked',
            'original_label_schema':group['label_schema']}
    return result
