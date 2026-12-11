"""Verify complete, single-signature private CTC outputs and emit aggregates."""
import argparse,json
from collections import Counter
from pathlib import Path
import numpy as np
try:
 from .ctc_run import load_rows,sha256
except ImportError:
 from ctc_run import load_rows,sha256

def summarize(roster,directory):
 root=Path(directory);manifest=json.loads((root/'RUN_MANIFEST.json').read_text());signature=manifest['run_signature'];
 if sha256(roster)!=manifest['roster_sha256']:raise ValueError('Roster changed after frozen CTC run')
 rows=load_rows(roster);numeric_sources=Counter(r['split'] for r in rows if any(c.isdigit() for c in (r['text'] or '')));expected={root/r['split']/f"{r['dialogue_id']}_{r['utterance_id']}_{r['source_utterance_index']}.json" for r in rows};actual=set(root.glob('train/*.json'))|set(root.glob('validation/*.json'))
 if expected!=actual:raise ValueError(f'Output key mismatch missing={len(expected-actual)} extra={len(actual-expected)}')
 groups={'train':[],'validation':[]}
 for p in sorted(expected):
  x=json.loads(p.read_text())
  if x['source_hashes']['run_signature']!=signature:raise ValueError(f'Mixed run signatures: {p.name}')
  intervals=x['speech_intervals_s'];duration=x.get('audio_duration_s',0)
  if any(not 0<=a<b<=duration+.04 for a,b in intervals):raise ValueError('Invalid speech timestamp')
  if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):raise ValueError('Overlapping word intervals')
  groups[x['split']].append(x)
 report={'run_signature':signature,'expected_rows':len(expected),'verified_rows':len(actual),'single_signature_verified':True,'status':'PENDING_HUMAN_REVIEW','statistics_do_not_estimate_alignment_or_identity_accuracy':True}
 for split,xs in groups.items():
  durations=[x['audio_duration_s'] for x in xs if 'audio_duration_s' in x];conf=[x['confidence'] for x in xs if 'confidence' in x];wc=[x['word_coverage'] for x in xs];accepted=[x for x in xs if x['alignment_available']];eligible=[x for x in accepted if not x.get('unsupported_number_present',False)];speech=[sum(b-a for a,b in x['speech_intervals_s'])/x['audio_duration_s'] for x in xs if x.get('audio_duration_s')]
  report[split]={'utterances':len(xs),'monotone_path':sum(x['success'] for x in xs),'confident_normalized_alignment':len(accepted),'confident_normalized_alignment_rate':len(accepted)/len(xs),'confident_and_no_unsupported_number':len(eligible),'confident_and_no_unsupported_number_rate':len(eligible)/len(xs),'numeric_reference_rows':numeric_sources[split],'reason_counts':dict(Counter(x['reason'] for x in xs)),'confidence_p05_p50_p95':np.quantile(conf,[.05,.5,.95]).tolist() if conf else [],'normalized_word_coverage_p05_p50_p95':np.quantile(wc,[.05,.5,.95]).tolist(),'speech_fraction_p05_p50_p95':np.quantile(speech,[.05,.5,.95]).tolist() if speech else [],'aligned_audio_hours':sum(durations)/3600}
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--roster',required=True);p.add_argument('--directory',required=True);p.add_argument('--output',required=True);a=p.parse_args();report=summarize(a.roster,a.directory);Path(a.output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
