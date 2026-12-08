"""Synthetic source/aggregation checks, without opening any real held-out data."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import test_inputs as inputs
from .heldout import STATUS,sha256_file


def freeze(tmp_path):
    params=tmp_path/'FROZEN_E2_PARAMETERS.json';lock=tmp_path/'FREEZE_LOCK.json'
    params.write_text(json.dumps({'status':STATUS,'fit_split':'validation'}))
    lock.write_text(json.dumps({'status':STATUS,'fit_split':'validation','test_assets_opened_before_freeze':False,
        'sealed_at_utc':'2026-12-08T00:00:00Z','parameters_sha256':sha256_file(params)}))


def case(mode,condition,index=0,version=1):
    return {'mode':mode,'condition':condition,'index':index,'start':version-1,'stop':version,
        'positions':[index],'source_sha256':'0'*64,'edited_sha256':f'{version:064x}',
        'key':('d',f'u{index}',index),'position_keys':[('d',f'u{index}',index)]}


def test_metadata_spans_and_boolean_flags_do_not_decode_target_values():
    raw=b'{"labels":'+b'1'*10000+b',"labels_opened":false,"seed":1}'
    fields=inputs.object_fields(raw)
    assert fields['labels']==b'1'*10000
    assert inputs.boolean_flag(raw,'labels_opened') is False
    with pytest.raises(ValueError,match='boolean literal'):
        inputs.boolean_flag(b'{"labels_opened":[1,2]}','labels_opened')


def test_array_elements_skip_unknown_nested_values():
    values=list(inputs.array_values(b'[{"label":{"x":[1,2]}},{"x":true}]'))
    assert len(values)==2 and values[1]==b'{"x":true}'


def test_case_reader_preserves_all_versions_and_rejects_duplicates():
    rows=[case('text','mild',version=1),case('text','mild',version=2)]
    raw=json.dumps({'cases':rows}).encode();keys=(('d','u0',0),('d','u1',1))
    actual=inputs._cases(raw,'text',keys,2)
    assert len(actual)==2 and actual[0]['key']==keys[0] and actual[0]['position_keys']==[keys[0]]
    with pytest.raises(ValueError,match='Duplicate physical'):
        inputs._cases(json.dumps({'cases':[rows[0],rows[0]]}).encode(),'text',keys,2)


def test_case_reader_requires_every_frozen_global_condition():
    with pytest.raises(ValueError,match='Missing global'):
        inputs._cases(json.dumps({'cases':[case('audio','pitch_p1')]}).encode(),'audio',(('d','u0',0),),1)


def test_case_reader_does_not_accept_label_based_technical_exclusions():
    raw=json.dumps({'cases':[{'valid':False,'reason':'unknown_label'}]}).encode()
    with pytest.raises(ValueError,match='eligibility used labels'):
        inputs._cases(raw,'text',(('d','u0',0),),1)


def context(tmp_path):
    freeze(tmp_path)
    p=np.array([[.8,.04,.04,.04,.04,.04],[.9,.02,.02,.02,.02,.02]])
    cases=[case('text','mild',version=1),case('text','mild',version=2),
           case('audio','pitch_p1',version=3),case('audio','pitch_p1',version=4),
           case('audio','pitch_m1',version=5),case('audio','timbre_mild',version=6)]
    qs=[np.array(q) for q in [[.7,.06,.06,.06,.06,.06],[.3,.6,.025,.025,.025,.025],
         [.7,.06,.06,.06,.06,.06],[.3,.6,.025,.025,.025,.025],
         [.75,.05,.05,.05,.05,.05],[.8,.04,.04,.04,.04,.04]]]
    existing={inputs.physical_identity(c):{'case':c,'clean_log_probabilities':np.log(p[0]),
              'corrupted_log_probabilities':np.log(q),'checkpoint_sha256':'a'*64} for c,q in zip(cases,qs)}
    ctx={'dataset':'IEMOCAP','seed':20261203,'keys':(('d','u0',0),('d','u1',1)),
         'clean_log_probabilities':np.log(p),'c0':p.max(axis=1),'clean_top1':p.argmax(axis=1),
         'group':{'seeds':{'20261203':{'cmerc':{'checkpoint_sha256':'a'*64}}}},
         'cases':[],'expected_cases':cases,'existing':existing}
    return {'contexts':{('IEMOCAP',20261203):ctx},'private':tmp_path,'provenance':{}},ctx


def test_condition_then_modality_averaging_is_not_flat_version_average(tmp_path):
    audit,ctx=context(tmp_path)
    jobs,proof,availability=inputs.complete_blind_test(audit,{})
    job,=jobs;x=job['features'];observed=job['observed']
    assert x.shape==(2,15) and observed.shape==x.shape
    assert x[0,1]==pytest.approx(.3) and x[0,2]==pytest.approx(.3)
    assert x[0,6]==pytest.approx((.3+.05+0)/3)
    assert x[0,7]==pytest.approx((.3+0+0)/3)
    assert not np.isclose(x[0,6],(.1+.5+.05+0)/4)
    assert np.isnan(x[1]).all() and not observed[1].any()
    assert np.array_equal(job['c0'],ctx['c0'])
    assert not {'r0','known','labels','e1'} & job.keys()
    assert proof['all_canonical_rows_retained']
    assert next(r for r in availability if r['pattern']=='TA')['n_utterances']==1
    assert next(r for r in availability if r['pattern']=='NONE')['n_utterances']==1


def test_missing_independent_pairs_cannot_be_silently_omitted(tmp_path):
    audit,ctx=context(tmp_path)
    missing=ctx['expected_cases'][0];ctx['existing'].pop(inputs.physical_identity(missing));ctx['cases']=[missing]
    with pytest.raises(inputs.MissingTestPredictions,match='full signed'):
        inputs.complete_blind_test(audit,{})


def test_supplement_requires_full_phase_exact_hashes_and_no_label_fields(tmp_path):
    audit,ctx=context(tmp_path);c=ctx['expected_cases'][0];ctx['cases']=[c]
    record={k:c[k] for k in ['mode','condition','index','edited_sha256','source_sha256','key']}
    record.update(clean_log_probabilities=ctx['clean_log_probabilities'][0].tolist(),
                  corrupted_log_probabilities=ctx['clean_log_probabilities'][0].tolist(),
                  checkpoint_sha256='a'*64,pair_id='pair',feature_patch_sha256='b'*64,
                  dataset='IEMOCAP',seed=20261203,split='test',model='cmerc',status=STATUS)
    records=[record];path=tmp_path/'forward.jsonl';path.write_text(json.dumps(record)+'\n')
    receipt={'status':STATUS,'phase':'full_missing','dataset':'IEMOCAP','seed':20261203,'model':'cmerc',
       'parameters_sha256':sha256_file(tmp_path/'FROZEN_E2_PARAMETERS.json'),
       'freeze_lock_sha256':sha256_file(tmp_path/'FREEZE_LOCK.json'),'checkpoint_sha256':'a'*64,
       'record_count':1,'case_identities_sha256':inputs._canonical_sha([inputs.physical_identity(c)]),
       'labels_accessed':False,'complete_missing_set':True,'records_path':str(path),'records_sha256':sha256_file(path),
       'records_canonical_sha256':inputs._canonical_sha(records),'e1_used':False,'supervision_accessed':False,
       'clean_original_top1_exact':True,'all_original_input_fingerprints_unchanged':True,
       'no_new_perturbations_or_features':True,'clean_probability_max_abs_error':0.}
    assert inputs._supplement(ctx,(records,receipt),tmp_path)[0]==records
    with pytest.raises(ValueError,match='incomplete'):
        inputs._supplement(ctx,(records,{**receipt,'phase':'smoke'}),tmp_path)
    path.write_text(path.read_text()+' ')
    with pytest.raises(ValueError,match='bytes changed'):
        inputs._supplement(ctx,(records,receipt),tmp_path)


def test_log_probability_checks_need_no_correctness_or_labels():
    p=np.array([[.8,.04,.04,.04,.04,.04]])
    assert np.allclose(inputs._log_probabilities(np.log(p),1,6),p)
    with pytest.raises(ValueError,match='Malformed'):
        inputs._log_probabilities(np.zeros((1,6)),1,6)


def test_label_descriptor_lookup_is_gated_before_registry_read(tmp_path,monkeypatch):
    freeze(tmp_path);calls=[]
    monkeypatch.setattr(inputs,'_git',lambda *_:calls.append('registry') or b'{}')
    with pytest.raises(FileNotFoundError):
        inputs.label_sources_after_prediction_seal(tmp_path,tmp_path,tmp_path)
    assert not calls


def test_registry_projection_keeps_original_binding_without_label_metadata(tmp_path,monkeypatch):
    groups={}
    for group_name,dataset in [('iemocap_d','IEMOCAP'),('meld_minmax_b','MELD')]:
        groups[group_name]={'dataset':dataset,'arm':'D','root':'/recorded/runs','aligned':'/recorded/aligned.json',
            'epochs':1,'test_keys_sha256':'a'*64,'test_utterances':2,'test_dialogues':1,
            'ref_test_feature_shard':{'path':'/recorded/reference.npz','sha256':'b'*64},
            'test_binding':{'sources':{f'{dataset}/{mode}':{'path':f'/recorded/{mode}.npz','sha256':'c'*64} for mode in ['audio','visual']},
                'coverage':{dataset:{mode:{'rows':2,'official_valid':2,'rebuilt_valid':2,'common_valid':2,'common_keys_sha256':'d'*64} for mode in ['audio','visual']}}},
            'seeds':{str(seed):{'cmerc':{'checkpoint':'/recorded/best.pt','checkpoint_sha256':'e'*64,
                'selection':'/recorded/selection.json','selection_sha256':'f'*64,
                'effective_config':'/recorded/effective.json','effective_config_sha256':'a'*64,'selected_epoch':1,
                'validation_predictions_sha256':'b'*64,'test_predictions':{'path':'/recorded/predictions.npz','sha256':'c'*64}}} for seed in inputs.SEEDS},
            'label_file':{'path':'POISON_LABEL_PATH','sha256':'POISON_LABEL_HASH'},'label_schema':'POISON_SCHEMA'}
    raw=json.dumps({'canonical':{'path':'/recorded/canonical_split/manifest.json','sha256':'a'*64},
                    'canonical_sha256':'a'*64,'seeds':inputs.SEEDS,'datasets':groups}).encode()
    monkeypatch.setattr(inputs,'_git',lambda *_:raw)
    actual,recorded,_=inputs._registry(tmp_path,tmp_path)
    assert recorded==Path('/recorded')
    for group in actual['datasets'].values():
        assert not {'label_file','label_schema'}&group.keys()
        assert group['seeds']['20261203']['cmerc']['validation_predictions_sha256']=='b'*64
        assert group['test_binding']['coverage'][group['dataset']]['visual']['common_valid']==2
        assert group['test_binding']['sources'][group['dataset']+'/audio']['path']==str(tmp_path/'audio.npz')


def test_original_clean_loader_checks_complete_canonical_roster_without_known_mask(tmp_path,monkeypatch):
    path=tmp_path/'clean.npz';raw_keys=[('d','u0',0),('d','u1',1)]
    np.savez_compressed(path,dialogue_id=np.array(['d','d']),utterance_id=np.array(['u0','u1']),
        source_utterance_index=np.array([0,1]),log_probabilities=np.log([[.8,.2],[.4,.6]]),
        known=np.array([False,False]),labels=np.array([object(),object()],dtype=object))
    monkeypatch.setattr(inputs,'_checked_source',lambda *_:path)
    result=inputs._clean({},tmp_path,tmp_path,2,['d'],inputs._key_sha(raw_keys))
    assert len(result[2])==2 and result[3].shape==(2,2)
    with pytest.raises(ValueError,match='complete Canonical'):
        inputs._clean({},tmp_path,tmp_path,1,['d'],inputs._key_sha(raw_keys))


def test_postseal_label_descriptors_normalize_historical_masked_schema(tmp_path,monkeypatch):
    from . import heldout
    checks=[]
    monkeypatch.setattr(heldout,'verify_prediction_seal',lambda *a,**k:checks.append('verified'))
    metadata={'canonical':{'path':'/recorded/canonical_split/manifest.json'},'datasets':{
        'iemocap_d':{'dataset':'IEMOCAP','label_schema':'av',
                    'label_file':{'path':'/recorded/i.pkl','sha256':'a'*64}},
        'meld_minmax_b':{'dataset':'MELD','label_schema':'hybrid',
                        'label_file':{'path':'/recorded/m.pkl','sha256':'b'*64}}}}
    def registry(*_):
        assert checks==['verified']
        return json.dumps(metadata).encode()
    monkeypatch.setattr(inputs,'_git',registry)
    sources=inputs.label_sources_after_prediction_seal(tmp_path,tmp_path,tmp_path)
    assert sources['IEMOCAP']['label_schema']=='av'
    assert sources['MELD']['label_schema']=='masked'
    assert sources['MELD']['original_label_schema']=='hybrid'
    assert sources['MELD']['path']==tmp_path/'m.pkl'
