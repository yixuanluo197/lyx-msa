import unittest
import numpy as np
try:
 from .alignment import ctc_force_align,lagged_sync,mouth_motion,normalize_transcript
except ImportError:
 from alignment import ctc_force_align,lagged_sync,mouth_motion,normalize_transcript
class AlignmentTests(unittest.TestCase):
 def test_exhaustive_ctc_oracle(self):
  """Independent enumeration checks every path, not the DP recurrence."""
  import itertools
  rng=np.random.default_rng(20261211)
  for frames in range(1,7):
   for target in ([1],[2],[1,1],[1,2],[2,1],[2,2],[1,2,1]):
    with self.subTest(frames=frames,target=target):
     raw=rng.normal(size=(frames,3));lp=raw-np.log(np.exp(raw).sum(1))[:,None];best=-np.inf
     for path in itertools.product(range(3),repeat=frames):
      collapsed=[];previous=None
      for token in path:
       if token!=previous and token!=0:collapsed.append(token)
       previous=token
      if collapsed==target:best=max(best,sum(lp[t,token] for t,token in enumerate(path)))
     result=ctc_force_align(lp,target)
     self.assertEqual(result['available'],bool(np.isfinite(best)))
     if result['available']:
      selected=np.zeros(frames,dtype=int)
      for segment in result['segments']:selected[segment['start_frame']:segment['stop_frame']]=segment['token']
      actual=sum(lp[t,token] for t,token in enumerate(selected))
      self.assertAlmostEqual(actual,best,places=10)
 def test_canonical_missing_media(self):
  try:from .ctc_run import decode
  except ImportError:from ctc_run import decode
  row={"video_path":None};self.assertEqual(decode(row),(row,None,"MISSING_MEDIA"))
 def test_repeated_tokens_require_blank(self):
  lp=np.log(np.array([[.05,.95],[.95,.05],[.05,.95]]));r=ctc_force_align(lp,[1,1]);self.assertTrue(r['available']);self.assertEqual([s['start_frame'] for s in r['segments']],[0,2])
  self.assertFalse(ctc_force_align(lp[:1],[1,1])['available'])
 def test_empty(self):
  with self.assertRaises(ValueError):ctc_force_align(np.empty((0,3)),[1])
  self.assertFalse(ctc_force_align(np.zeros((2,3)),[])['available'])
 def test_shot_no_bridge(self):
  x=np.zeros((4,64,64));x[1,36:55,21:43]=1;x[2]=100
  t,m,s=mouth_motion(x,[0,.04,.08,.5],[0,0,1,1]);self.assertEqual(len(t),1);self.assertAlmostEqual(m[0],25)
 def test_silence_and_constant(self):
  t=np.arange(30)/25;self.assertFalse(lagged_sync(t,np.ones(30),np.ones(30))['sync_supported']);self.assertEqual(lagged_sync(t,np.sin(t),np.zeros(30))['reason'],'SILENT_AUDIO')
 def test_lag_confirmation(self):
  rng=np.random.default_rng(31);a=np.exp(rng.normal(size=100));t=np.arange(5,95)/25;m=np.log(a[7:97]);r=lagged_sync(t,m,a);self.assertTrue(r['sync_supported']);self.assertAlmostEqual(r['selected_lag_s'],.08)
 def test_normalization(self):self.assertEqual(normalize_transcript('He’s [laughing] okay.'),"HE'S OKAY")
if __name__=='__main__':unittest.main()
