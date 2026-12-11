import unittest
from copy import deepcopy
from .fusion import METHODS, pool_digest, select


def track(target=.8, other=.2, talk=2., light=2., shot=0):
    return {'shot':shot,'identity':[1.,0.], 'identity_scores':{'Ross':target,'Joey':other},
            'identity_conflict':False, 'frame_boxes':[[0,1,2,20,20]],
            'scores':{k:{'mean':v,'active_fraction':.9} for k,v in [('talknet',talk),('light_asd',light)]}}


def signal():
    return {'legacy_activity':2., 'legacy_sync':.3,'aligned_sync':.4,'ctc_speech_fraction':.6}


class FusionTest(unittest.TestCase):
    def test_same_pool_and_no_mutation(self):
        tracks=[track()]; before=deepcopy(tracks)
        out=select(tracks,'Ross',[signal()],{'alignment_available':True,'word_coverage':1.})
        self.assertEqual(tuple(out),METHODS)
        self.assertTrue(all(v['indices']==[0] for v in out.values()))
        self.assertEqual(tracks,before)

    def test_active_non_target_cannot_become_canonical(self):
        out=select([track(.3,.8)],'Ross',[signal()],{'alignment_available':True,'word_coverage':1.})
        self.assertTrue(all(not r['accepted'] for r in out.values()))

    def test_unknown_role_never_added_from_asd(self):
        out=select([track()],'Unknown',[signal()],{'alignment_available':True,'word_coverage':1.})
        self.assertTrue(all(not r['accepted'] for r in out.values()))

    def test_full_requires_actual_alignment(self):
        out=select([track()],'Ross',[signal()])
        self.assertTrue(out['v0_both_asd']['accepted'])
        self.assertFalse(out['full_v4']['accepted'])
        self.assertEqual(out['full_v4']['reason'],'CTC_ALIGNMENT_UNAVAILABLE')

    def test_numeric_transcript_is_not_silently_treated_as_full_ctc(self):
        out=select([track()],'Ross',[signal()],{'alignment_available':True,'word_coverage':1.,'unsupported_number_present':True})
        self.assertFalse(out['full_v4']['accepted'])
        self.assertEqual(out['full_v4']['reason'],'CTC_UNSUPPORTED_NUMERIC_TRANSCRIPT')

    def test_two_asd_disagreement_not_false_consensus(self):
        tracks=[track(talk=3,light=1),track(talk=1,light=3)]
        signals=[{**signal(),'legacy_sync':None} for _ in tracks]
        out=select(tracks,'Ross',signals)
        self.assertFalse(out['v0_both_asd']['accepted'])
        self.assertEqual(out['talknet']['indices'],[0]); self.assertEqual(out['light_asd']['indices'],[1])

    def test_cross_shot_identity_conflict_rejects(self):
        tracks=[track(),track(shot=1)]; tracks[1]['identity']=[0.,1.]
        out=select(tracks,'Ross',[signal(),signal()])
        self.assertFalse(out['talknet']['accepted'])
        self.assertEqual(out['talknet']['reason'],'CROSS_SHOT_IDENTITY_AMBIGUOUS')

    def test_pool_hash_detects_geometry_and_evidence_changes(self):
        a=[track()]; b=deepcopy(a); b[0]['frame_boxes'][0][1]+=1
        self.assertNotEqual(pool_digest(a),pool_digest(b))
        with self.assertRaises(ValueError):select(a,'Ross',[])

if __name__=='__main__':unittest.main()
