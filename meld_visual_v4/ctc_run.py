"""Offline frozen Wav2Vec2 CTC timing on MELD Train/Validation only.

Fixed cached clips/boxes are never extended: this is a within-clip MELD-FAIR
inspired timing control, not the original cross-clip reconstruction pipeline.
No transcript, token sequence, emotion label or logits is written to outputs.
"""
import argparse,concurrent.futures,hashlib,json,os,subprocess,time,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
try:
 from .alignment import ctc_force_align,normalize_transcript
 from .identity import sha256
except ImportError:
 from alignment import ctc_force_align,normalize_transcript
 from identity import sha256

def load_rows(path):
 rows=[]
 for line in Path(path).open():
  x=json.loads(line)
  if x.get('dataset')!='MELD' or x.get('split') not in ('train','validation'):continue
  keys=('split','dialogue_id','utterance_id','source_utterance_index','video_path','video_sha256','media_start_seconds','media_end_seconds','text')
  rows.append({k:x.get(k) for k in keys})
 if Counter(x['split'] for x in rows)!=Counter(train=9989,validation=1109):raise ValueError('Canonical roster count changed')
 return rows

def decode(row):
 if not row.get('video_path'):return row,None,'MISSING_MEDIA'
 p=Path(row['video_path'])
 if not p.is_file():return row,None,'MISSING_MEDIA'
 if sha256(p)!=row['video_sha256']:return row,None,'MEDIA_HASH_MISMATCH'
 cmd=[str(Path(sys.executable).with_name('ffmpeg')),'-v','error','-threads','1','-i',str(p)]
 if row['media_start_seconds'] is not None:cmd+=['-ss',str(row['media_start_seconds'])]
 if row['media_end_seconds'] is not None:cmd+=['-t',str(row['media_end_seconds']-row['media_start_seconds'])]
 cmd+=['-vn','-ac','1','-ar','16000','-f','f32le','pipe:1']
 try:
  raw=subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60).stdout
  audio=np.frombuffer(raw,dtype='<f4').copy()
  if len(audio)<400:return row,None,'TOO_SHORT_AUDIO'
  return row,audio,None
 except (subprocess.SubprocessError,OSError):return row,None,'AUDIO_DECODE_FAILED'

def speech_intervals(result,tokens,separator,frame_stride):
 intervals=[];word_scores=[];current=[]
 for s,t in zip(result['segments'],tokens):
  if t==separator:
   if current:
    intervals.append([current[0]['start_frame']*frame_stride,current[-1]['stop_frame']*frame_stride]);word_scores.append(float(np.mean([x['mean_log_probability'] for x in current])));current=[]
  else:current.append(s)
 if current:
  intervals.append([current[0]['start_frame']*frame_stride,current[-1]['stop_frame']*frame_stride]);word_scores.append(float(np.mean([x['mean_log_probability'] for x in current])))
 return intervals,word_scores

def main():
 import torch,transformers
 from transformers import Wav2Vec2ForCTC,Wav2Vec2Processor
 ap=argparse.ArgumentParser();ap.add_argument('--roster',required=True);ap.add_argument('--model',required=True);ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--batch-size',type=int,default=4);args=ap.parse_args()
 torch.set_num_threads(1);torch.manual_seed(20261211)
 out=Path(args.output);out.mkdir(parents=True,exist_ok=True);rows=load_rows(args.roster)
 if args.limit:
  by={s:[x for x in rows if x['split']==s] for s in ('train','validation')};rows=by['train'][:args.limit//2]+by['validation'][:args.limit-args.limit//2]
 manifest={'method':'WITHIN_CLIP_FROZEN_CTC_TIMING','not_full_meld_fair':True,'canonical_order_preserved':True,'human_review_status':'PENDING_HUMAN_REVIEW','allowed_splits':['train','validation'],'model_source':'facebook/wav2vec2-large-960h-lv60-self','model_revision':'54074b1c16f4de6a5ad59affb4caa8f2ea03a119','roster_sha256':sha256(args.roster),'code_hashes':{Path(__file__).name:sha256(__file__),'alignment.py':sha256(Path(__file__).with_name('alignment.py'))},'model_hashes':{p.name:sha256(p) for p in Path(args.model).iterdir() if p.name in ('pytorch_model.bin','config.json','vocab.json','preprocessor_config.json','tokenizer_config.json')},'torch':torch.__version__,'transformers':transformers.__version__,'device':os.environ.get('CUDA_VISIBLE_DEVICES'),'sample_rate':16000,'fixed_word_log_probability_threshold':-2.5,'fixed_required_word_coverage':.8,'batch_size':args.batch_size,'rows':len(rows),'normalization':'ASCII upper, curly apostrophes preserved; bracketed non-speech and unsupported symbols removed; digits not expanded','original_meld_fair_commit':'0503d90a0c34491bdc43a7a518169f5c1c4bf7a4'}
 signature=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();manifest['run_signature']=signature
 (out/'RUN_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');model=Wav2Vec2ForCTC.from_pretrained(args.model,local_files_only=True).eval().cuda();processor=Wav2Vec2Processor.from_pretrained(args.model,local_files_only=True);vocab=processor.tokenizer.get_vocab();blank=processor.tokenizer.pad_token_id;separator=vocab['|'];started=time.time();counts=Counter()
 pool=concurrent.futures.ThreadPoolExecutor(max_workers=4)
 for start in range(0,len(rows),args.batch_size):
  batch=rows[start:start+args.batch_size];decoded=list(pool.map(decode,batch));good=[];results=[]
  for row,a,error in decoded:
   reference=normalize_transcript(row['text']);tokens=[vocab[c] for c in reference.replace(' ','|') if c in vocab]
   base={'split':row['split'],'alignment_available':False,'success':False,'reason':error or 'PENDING','word_coverage':0.,'speech_intervals_s':[],'source_hashes':{'media':row['video_sha256'],'roster':manifest['roster_sha256'],'run_signature':signature},'human_review_status':'PENDING_HUMAN_REVIEW'}
   if error or not tokens:base['reason']=error or 'EMPTY_NORMALIZED_REFERENCE';results.append((row,base));continue
   good.append((row,a,tokens,base))
  if good:
   inputs=processor([x[1] for x in good],sampling_rate=16000,padding=True,return_tensors='pt')
   with torch.inference_mode():logits=model(inputs.input_values.cuda(),attention_mask=inputs.attention_mask.cuda() if 'attention_mask' in inputs else None).logits.float().log_softmax(-1).cpu().numpy()
   lengths=model._get_feat_extract_output_lengths(torch.tensor([len(x[1]) for x in good])).tolist()
   for i,(row,a,tokens,base) in enumerate(good):
    aligned=ctc_force_align(logits[i,:lengths[i]],tokens,blank)
    if aligned['available']:
     stride=float(model.config.inputs_to_logits_ratio)/16000;intervals,ws=speech_intervals(aligned,tokens,separator,stride);coverage=float(np.mean(np.asarray(ws)>=-2.5)) if ws else 0.;confidence=aligned['mean_token_log_probability'];passed=coverage>=.8 and confidence>=-2.5
     base.update(alignment_available=passed,success=True,reason='CONFIDENT_MONOTONE_CTC_PATH' if passed else 'LOW_CONFIDENCE_CTC_PATH',word_coverage=coverage,speech_intervals_s=intervals,confidence=float(np.exp(confidence)),mean_token_log_probability=confidence,word_count=len(ws),audio_duration_s=len(a)/16000,ctc_frames=lengths[i],unsupported_number_present=any(c.isdigit() for c in row['text']))
    else:base['reason']=aligned['reason']
    results.append((row,base))
  for row,result in results:
   dest=out/row['split']/f"{row['dialogue_id']}_{row['utterance_id']}_{row['source_utterance_index']}.json";dest.parent.mkdir(exist_ok=True);temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(result,separators=(',',':'))+'\n');temp.replace(dest);counts[f"{row['split']}:{result['reason']}"]+=1
  if start%100==0 or start+args.batch_size>=len(rows):print(json.dumps({'completed':min(start+args.batch_size,len(rows)),'total':len(rows),'elapsed_s':time.time()-started,'counts':dict(counts)}),flush=True)
 pool.shutdown();(out/'SUMMARY.json').write_text(json.dumps({'rows':len(rows),'counts':dict(counts),'elapsed_s':time.time()-started,'run_signature':signature},indent=2)+'\n')
if __name__=='__main__':main()
