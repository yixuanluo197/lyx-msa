import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from .run import legacy_signal,read_rows,ROSTER_SHA
from .fusion import digest,pool_digest
from .review import blind_select,canonical_archive_key,strata

class SignalTest(unittest.TestCase):
    def test_source_and_published_utterance_indices_are_not_conflated(self):
        row={'split':'train','dialogue_id':107,'utterance_id':8,'source_utterance_index':7}
        bridge={('train',107,8,7):8}
        self.assertEqual(canonical_archive_key(row,bridge),(107,8,8))
        with self.assertRaises(KeyError):canonical_archive_key({**row,'source_utterance_index':8},bridge)

    def test_silent_static_crop_never_produces_sync(self):
        gray=np.zeros((50,64,64),dtype=np.uint8)
        result=legacy_signal(gray,np.arange(50)/25,np.zeros(50))
        self.assertEqual(result['legacy_activity'],0)
        self.assertIsNone(result['legacy_sync'])

    def test_roster_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'features_reconstructed';p.mkdir();(p/'train_validation_input_manifest.jsonl').write_text('{}')
            with self.assertRaisesRegex(ValueError,'hash drift'):read_rows(Path(d))

    def test_other_normal_faces_do_not_make_a_supported_target_identity_ambiguous(self):
        row={'historical_v0':False,'track_count':2,'identity':[{'supported':True},{'supported':False}],
             'methods':{'v0_both_asd':{'accepted':False,'reason':'NO_TRACK_WITH_REQUIRED_EVIDENCE'}}}
        self.assertEqual(strata(row),['audio_visual_not_confirmed'])
        row['methods']['v0_both_asd']['reason']='CROSS_SHOT_IDENTITY_AMBIGUOUS'
        self.assertEqual(strata(row),['identity_ambiguous'])

    def test_blind_sample_deduplicates_overlapping_rejection_strata(self):
        rows=[]
        for i in range(30):
            rows.append({'split':'validation','group':'confirmation','dialogue_id':i,'utterance_id':0,'source_utterance_index':0,
                         'video_path':'x','historical_v0':False,'track_count':2,
                         'identity':[{'supported':False,'reason':'TARGET_IDENTITY_NOT_VERIFIED'},{'supported':False,'reason':'TARGET_IDENTITY_NOT_VERIFIED'}],
                         'methods':{'v0_both_asd':{'accepted':False}}})
        for i in range(30,60):
            rows.append({'split':'validation','group':'confirmation','dialogue_id':i,'utterance_id':0,'source_utterance_index':0,
                         'video_path':'x','historical_v0':False,'track_count':1,'identity':[{'supported':True,'reason':'ok'}],
                         'methods':{'v0_both_asd':{'accepted':False}}})
        selected=blind_select(rows,limit=8)
        self.assertTrue(all((stratum=='identity_ambiguous')==(r['dialogue_id']<30) for split,stratum,r in selected))
        keys=[(s,r['dialogue_id'],r['utterance_id']) for s,t,r in selected]
        self.assertEqual(len(keys),16)
        self.assertEqual(len(keys),len(set(keys)))

    def test_blind_sample_deterministic_confirmation_dialogues(self):
        rows=[]
        for i in range(30):
            rows.append({'split':'validation','group':'confirmation' if i>5 else 'development',
                         'dialogue_id':i//2,'utterance_id':i,'source_utterance_index':i,
                         'video_path':'x','historical_v0':False,'track_count':1,'identity':[{'supported':True,'reason':'ok'}],
                         'methods':{'v0_both_asd':{'accepted':True}}})
        a=blind_select(rows,limit=6);b=blind_select(rows,limit=6)
        self.assertEqual(a,b)
        chosen=[r for split,s,r in a if s=='newly_accepted']
        self.assertEqual(len(chosen),6)
        self.assertEqual(len({r['dialogue_id'] for r in chosen}),6)
        self.assertTrue(all(r['group']=='confirmation' for r in chosen))

if __name__=='__main__':unittest.main()

class ComputeRegressionTest(unittest.TestCase):
    def test_missing_media_keeps_both_rows_and_denominator(self):
        import json
        from argparse import Namespace
        from .run import compute
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/'old';private=root/'private';rows=[]
            alignment=private/'alignment';alignment.mkdir(parents=True)
            (alignment/'RUN_MANIFEST.json').write_text(json.dumps({'roster_sha256':ROSTER_SHA,'run_signature':'dummy'}))
            for split in ('train','validation'):
                row={'split':split,'dialogue_id':1,'utterance_id':0,'source_utterance_index':0,
                     'speaker':'Ross','video_path':None,'video_sha256':None}
                rows.append(row);key='1_0_0'
                cp=old/'cases'/split;cp.mkdir(parents=True)
                (cp/(key+'.json')).write_text(json.dumps({**row,'tracks':[],'original_valid':False,'decode_reason':'MISSING_VIDEO'}))
                sp=private/'signals'/split;sp.mkdir(parents=True)
                np.savez(sp/(key+'.npz'),audio_16k=np.empty(0,dtype=np.float32))
                from .run import file_sha
                (sp/(key+'.json')).write_text(json.dumps({'tracks':[],'pool_sha256':pool_digest([]),'archive_sha256':file_sha(sp/(key+'.npz')),'input_sha256':digest({'video_sha':None,'pool':pool_digest([]),'code':digest({})})}))
                ap=alignment/split;ap.mkdir()
                (ap/(key+'.json')).write_text(json.dumps({'split':split,'alignment_available':False,'speech_intervals_s':[],'source_hashes':{'run_signature':'dummy','roster':ROSTER_SHA,'media':None}}))
            from hashlib import sha256
            pool=sha256()
            for row in rows:pool.update((row['split']+'/1_0_0/'+pool_digest([])+'\n').encode())
            result=compute(Namespace(old=old,private=private),rows,{'pool_sha256':pool.hexdigest(),'source_code_sha256':{}})
            self.assertEqual(len(result),2)
            self.assertTrue(all(not out['accepted'] and out['reason']=='MISSING_VIDEO' for row in result for out in row['methods'].values()))
            self.assertEqual(json.loads((private/'FUSION_RECEIPT.json').read_text())['rows'],2)
            ap=alignment/'train/1_0_0.json';content=json.loads(ap.read_text());content['source_hashes']['media']='drift';ap.write_text(json.dumps(content))
            with self.assertRaisesRegex(ValueError,'CTC per-row'):
                compute(Namespace(old=old,private=private),rows,{'pool_sha256':pool.hexdigest(),'source_code_sha256':{}})
            content['source_hashes']['media']=None;ap.write_text(json.dumps(content))
            sp=private/'signals/train/1_0_0.json';content=json.loads(sp.read_text());content['pool_sha256']='drift';sp.write_text(json.dumps(content))
            with self.assertRaisesRegex(ValueError,'pool drift'):
                compute(Namespace(old=old,private=private),rows,{'pool_sha256':pool.hexdigest(),'source_code_sha256':{}})
