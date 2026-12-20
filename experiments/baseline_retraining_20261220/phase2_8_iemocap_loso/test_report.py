"""CPU verification tests for the LOSO report and heldout scope."""
import json
import math

import numpy as np
import pytest

from experiments.baseline_retraining_20261220.phase2_8_iemocap_loso import report


def metadata(rows):
    return {'keys':[(d,u) for d,u,_ in rows], 'labels':np.array([y for _,_,y in rows])}


def source_fixture():
    train=metadata([('Ses01A','u1',0),('Ses01A','u2',-1),('Ses02A','u3',1),
                    ('Ses03A','u4',2),('Ses04A','u5',3)])
    validation=metadata([('Ses01B','u6',1),('Ses02B','u7',2)])
    return train,validation


def test_fold_preserves_order_support_and_feature_overlap():
    train,valid=source_fixture()
    seen=set()
    for f in report.FOLDS:
        r=report.reconstruct_fold(train,valid,f)
        assert set(r['train']['dialogue_ids']).isdisjoint(r['validation']['dialogue_ids'])
        assert not seen.intersection(r['validation']['keys'])
        seen.update(r['validation']['keys'])
        if f==1:
            v=r['validation']
            assert v['keys']==[('Ses01A','u1'),('Ses01A','u2'),('Ses01B','u6')]
            assert v['receipt']['known_supervised_rows']==2
            assert v['receipt']['unknown_context_rows']==1
            assert v['receipt']['original_canonical_train_rows']==2
            assert v['receipt']['original_canonical_train_known_rows']==1
            assert v['receipt']['original_canonical_validation_known_rows']==1
    assert seen==set(train['keys']+valid['keys'])


def test_reject_session5_and_original_role_overlap():
    train,valid=source_fixture()
    with pytest.raises(ValueError,match='Only Session 1–4'):
        report.reconstruct_fold(train,metadata([('Ses05A','u5',0)]),1)
    with pytest.raises(ValueError,match='roles overlap'):
        report.reconstruct_fold(train,metadata([('Ses01A','u7',0)]),1)


def test_capacity_fallback_preserves_consecutive_original_blocks():
    lengths=[500,500,200,100]
    expected=[[0],[1],[2,3]]
    # Original batch size=2; first exceeds 952 and splits.
    observed=report.batch_evidence(lengths,list(range(4)),size=2)
    assert observed=={'batch_count':3,'max_batch_utterances':500,'oversized_blocks_split':1,
                     'batch_groups_sha256':report.digest(expected)}
    with pytest.raises(ValueError,match='whole Dialogue'):
        report.batch_evidence([953],[0])


def fake_grid():
    return [{'fold':f,'seed':s,'model':m,
             'selected_epoch':3,'late10_weighted_f1':.4,'late10_ece':.3,'late10_nll':.5,
             **{k:.6 if m=='m3net' else .5 for k in (*report.METRICS,*report.CONFIDENCE)}}
            for f in report.FOLDS for s in report.SEEDS for m in report.MODELS]


def test_full_grid_pairs_and_fold_summary():
    rows=fake_grid(); summary,folds,pairs=report.summaries(rows)
    assert len(pairs)==12 and len(folds)==8 and len(summary)==2
    assert all(r['ece_cmerc_better'] and not r['weighted_f1_cmerc_better'] for r in pairs)
    assert all(math.isclose(r['ece_delta'],-.1) for r in pairs)
    assert all(r['ece_sd_ddof1']==0 for r in folds)
    with pytest.raises(ValueError,match='Incomplete'):
        report.summaries(rows[:-1])
    with pytest.raises(ValueError,match='Incomplete'):
        report.summaries(rows[:-1]+[rows[0]])


def test_pooled_requires_unique_coverage_and_recomputes_nonlinear_metric():
    y=np.array([0,1,-1,0])
    p=np.array([[.8,.04,.04,.04,.04,.04],[.8,.04,.04,.04,.04,.04],
                [.8,.04,.04,.04,.04,.04],[.6,.08,.08,.08,.08,.08]])
    keys=[('Ses01A','u1'),('Ses01A','u2'),('Ses02A','u3'),('Ses02A','u4')]
    parts=[{'keys':keys[:2],'labels':y[:2],'logp':np.log(p[:2])},
           {'keys':keys[2:],'labels':y[2:],'logp':np.log(p[2:])}]
    metrics=report.pooled_metrics(parts,set(keys))
    assert metrics['known_rows']==3 and metrics['canonical_rows']==4
    assert math.isclose(metrics['accuracy'],2/3)
    assert math.isclose(metrics['ece'],(2*.3+.4)/3)
    assert math.isclose(metrics['brier_multiclass'],
                        np.square(p[[0,1,3]]-np.eye(6)[y[[0,1,3]]]).sum(1).mean())
    with pytest.raises(ValueError,match='Incomplete or duplicate'):
        report.pooled_metrics(parts+parts,set(keys))


def test_dynamic_validation_confusion():
    expected={'receipt':{'rows':3,'known_supervised_rows':2,'unknown_context_rows':1,
                         'supervised_label_counts':[1,1,0,0,0,0]}}
    matrix=[[1,0,0,0,0,0],[1,0,0,0,0,0],*[ [0]*6 for _ in range(4)]]
    value={'weighted_f1':1/3,'macro_f1':1/9,'accuracy':.5,'ece':.2,'nll':.8,'brier':.5,
           'known':2,'canonical_rows':3,'unknown_context_rows':1,'confusion':matrix}
    assert report.normalize_validation(value,expected)['accuracy']==.5
    with pytest.raises(ValueError,match='count changed'):
        report.normalize_validation({**value,'known':646},expected)


def test_report_includes_feature_exposure_and_pooled_pair():
    rows=fake_grid()
    summary,fold_summary,pairs=report.summaries(rows)
    pooled=[{k:v for k,v in row.items() if k!='fold'} for row in rows if row['fold']==1]
    reference=[{k:v for k,v in row.items() if k!='fold'} for row in rows if row['fold']==1]
    table=[]
    for f in report.FOLDS:
        for role in ('train','validation'):
            table.append({'fold':f,'role':role,'dialogues':1,'known_supervised_rows':10,
                          'unknown_context_rows':0,'original_canonical_train_known_rows':9,
                          'original_canonical_train_known_pct':90.,
                          'original_canonical_validation_known_rows':1})
    result={'rows':rows,'pairs':pairs,'summary':summary,'fold_summary':fold_summary,
            'pooled':pooled,'pooled_summary':report.pooled_summary(pooled),'fold_table':table,
            'reference':reference,
            'manifest':{'batch_totals':[{'oversized_blocks_split':0,'batch_count':1,'max_batch_utterances':10}]}}
    text=report.render_report(result)
    assert '90.00%' in text
    assert 'Pooled 每 Seed 重算' in text
    assert '改善 12/12' in text
