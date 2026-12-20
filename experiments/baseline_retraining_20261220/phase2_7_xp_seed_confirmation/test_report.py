"""CPU tests for fixed-seed aggregation and protocol validation."""
import json
import math

import pytest

from experiments.baseline_retraining_20261220.phase2_7_xp_seed_confirmation import report


def row(seed, model, value):
    return {'seed':seed,'model':model,**{key:value for key in report.METRICS},
            'mean_confidence':value,'confidence_minus_accuracy':value,
            'correct_mean_confidence':value,'incorrect_mean_confidence':value}


def fixture():
    return [row(seed,model,.5 if model=='m3net' else .4)
            for seed in report.SEEDS for model in report.MODELS]


def test_same_seed_comparisons_and_descriptive_sd():
    summaries,pairs = report.summarize(fixture())
    assert len(pairs)==5
    assert all(p['ece_cmerc_better'] and not p['weighted_f1_cmerc_better'] for p in pairs)
    assert all(math.isclose(p['ece_delta'],-.1) for p in pairs)
    assert all(x['ece_sd_ddof1']==0 for x in summaries)


def test_no_missing_or_duplicated_seed():
    rows=fixture()
    for corrupt in (rows[:-1],rows[:-1]+[rows[0]]):
        with pytest.raises(ValueError,match='Incomplete'):
            report.summarize(corrupt)


def test_config_only_seed_and_status_change():
    config=report.phase2.configuration('IEMOCAP','cmerc','weighted_nll')
    config.update(seed=42,status='confirmation')
    report.verify_config(config,42,'cmerc')
    for changed in ({**config,'lr':.0002},{**config,'rank_weight':0.},
                    {**config,'seed':2024}):
        with pytest.raises(ValueError):
            report.verify_config(changed,42,'cmerc')


def order_fixture(tmp_path, model):
    difficulty={'dialogues':[{'id':str(i),'difficulty':108-i,'utterances':2,'known':1}
                             for i in range(108)]}
    records=[]
    epochs=[]
    for epoch in range(1,81):
        ratio=min(1.,round(.15*epoch,2)) if model=='cmerc' else 1.
        order=list(range(108-int(ratio*108),108)) if model=='cmerc' else list(range(108))
        records.append({'seed':42,'model':model,'epoch':epoch,'train_order_sha256':report.digest(order),
                        'train_dialogues':len(order),'course_ratio':ratio})
        epochs.append({'epoch':epoch,'train_dialogues':len(order),'course_ratio':ratio,
                       'train_supervised':len(order),'train_utterances':2*len(order),
                       'optimizer_updates':1})
    path=tmp_path/'training_orders.jsonl'
    path.write_text(''.join(json.dumps(record)+'\n' for record in records))
    return path,difficulty,epochs,records


@pytest.mark.parametrize('model', ['m3net','cmerc'])
def test_train_order_and_curriculum(tmp_path,model):
    path,difficulty,epochs,records=order_fixture(tmp_path,model)
    report.verify_orders(path,42,model,epochs,difficulty,80)
    records[0]['train_order_sha256']='bad'
    path.write_text(''.join(json.dumps(record)+'\n' for record in records))
    with pytest.raises(ValueError,match='order/curriculum'):
        report.verify_orders(path,42,model,epochs,difficulty,80)


def test_execution_binding_changes_rejected():
    report.verify_binding({'seed':42,'a':'x'},{'seed':42})
    with pytest.raises(ValueError,match='binding'):
        report.verify_binding({'seed':2024},{'seed':42})


def test_xp04_public_archive_uses_five_seed_aggregate():
    result=report.xp04_public_aggregate()
    assert result['role']=='historical_public_test_aggregate_only'
    assert result['models']['m3net']['ece_percent_mean']==14.7691
    assert result['models']['cmerc']['ece_percent_mean']==6.7169
    assert len(result['sha256'])==64
