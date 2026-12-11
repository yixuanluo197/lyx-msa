import unittest
try:
 from .identity import approved_expansion_candidates,score_identity
except ImportError:
 from identity import approved_expansion_candidates,score_identity
class IdentityTests(unittest.TestCase):
 def test_asd_not_identity(self):self.assertFalse(score_identity({'Ross':.9},'Joanna')['identity_supported'])
 def test_margin(self):self.assertFalse(score_identity({'Ross':.9,'Joey':.85},'Ross')['identity_supported']);self.assertTrue(score_identity({'Ross':.9,'Joey':.3},'Ross')['identity_supported'])
 def test_review_gate(self):
  rows=[{'split':'train','source_key':str(i),'role':'Joanna','dialogue_id':i,'media_sha256':str(i),'reviews':[{'reviewer_id':x,'reviewer_type':'human','identity_correct':True,'target_speaking':True,'track_stable':True} for x in ['a','b']]} for i in [1,2]]
  self.assertIn('Joanna',approved_expansion_candidates(rows)[0]);rows[1]['reviews'][1]['reviewer_type']='assistant';self.assertEqual(approved_expansion_candidates(rows)[0],{})
if __name__=='__main__':unittest.main()
