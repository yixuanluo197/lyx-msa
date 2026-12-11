"""Read-only fixed-pool MELD V4 reconstruction, no Test or YuNet calls.

Private signals retain crops/audio; public outputs are aggregate CSVs only.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import numpy as np
from .fusion import METHODS, POLICY, digest, identity, pool_digest, select

SOURCE = Path('/data2/yb/paper/lyx-msa/CMERC')
OLD = SOURCE/'formal_modality_interference/local/meld_visual_reconstruction_v3/final'
PRIVATE = Path('/data2/yb/paper/.lyx-baseline-phase2_2-runs-20261211/visual_v4')
ROSTER = 'features_reconstructed/train_validation_input_manifest.jsonl'
ROSTER_SHA = '6bdbc9da4ac0899b5f4a23dc8bafe5459d5c3e2a973a833550c1ba1d1c8f0e09'
COUNTS = {'train':9989,'validation':1109}
FIELDS = ('dialogue_id','utterance_id','source_utterance_index')


def file_sha(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def name(row):return '_'.join(str(row[f]) for f in FIELDS)


def require(ok,message):
    if not ok:raise ValueError(message)


def read_rows(source):
    path=Path(source)/ROSTER
    require(file_sha(path)==ROSTER_SHA,'Canonical Train/Validation roster hash drift')
    rows=[]
    for line in path.open():
        raw=json.loads(line)
        require(raw['split'] in ('train','validation'),'Forbidden split in signed source')
        if raw['dataset']!='MELD':continue
        rows.append({k:raw[k] for k in (*FIELDS,'split','speaker','video_path','video_sha256',
                                      'media_start_seconds','media_end_seconds')})
    for split,n in COUNTS.items():require(sum(r['split']==split for r in rows)==n,'Canonical coverage mismatch')
    require(len({(r['split'],name(r)) for r in rows})==sum(COUNTS.values()),'Duplicate source keys')
    return sorted(rows,key=lambda r:(r['split'],*(r[f] for f in FIELDS)))


def case_path(old,row):return Path(old)/'cases'/row['split']/(name(row)+'.json')

def fixed_tracks(case):
    if 'standard_tracks' in case:return case['standard_tracks']
    require(bool(case.get('decode_reason')) and not case.get('tracks'),'Missing standard pool without explicit decode rejection')
    return []


def authenticate(source,old,repo):
    """Reuse original verifier: complete shards, signatures, models and each NPZ."""
    from meld_visual_reconstruction_v3.assets import load_assets
    from meld_visual_reconstruction_v3.finalize import collect_records, core_signatures
    from meld_visual_reconstruction_v3.run import upstream_receipts
    assets=load_assets(Path(source),Path(repo))
    protocol_sha=file_sha(Path(repo)/'meld_visual_reconstruction_v3/PROTOCOL.json')
    code=core_signatures(repo)
    cases,evidence=collect_records(assets,Path(old),protocol_sha,code,upstream_receipts(Path(old)))
    return evidence, assets['manifest'], {k:str(v) for k,v in assets['paths'].items()}


def freeze(args,rows):
    private=Path(args.private);private.mkdir(parents=True,exist_ok=True)
    evidence,assets,paths=authenticate(args.source,args.old,args.repo)
    files={str(p.relative_to(args.repo)):file_sha(p) for p in sorted((args.repo/'meld_visual_v4').glob('*.py'))}
    pool=sha256();track_counts=Counter()
    for row in rows:
        path=case_path(args.old,row);case=json.loads(path.read_bytes())
        tracks=fixed_tracks(case);pool.update((row['split']+'/'+name(row)+'/'+pool_digest(tracks)+'\n').encode())
        track_counts[row['split']]+=len(tracks)
    locked={'policy':POLICY,'source_code_sha256':files,'roster_sha256':ROSTER_SHA,
            'pool_sha256':pool.hexdigest(),'pool_tracks':dict(track_counts),
            'old_run_evidence':evidence,'source_assets':assets,'asset_paths':paths,
            'source_root':str(args.source),'old_root':str(args.old),'repo':str(args.repo),
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.repo,text=True).strip(),
            'hostname':platform.node(),'test_accessed':False,'frozen_before_new_confirmation_signals':True}
    path=private/'LOCKED_PROTOCOL.json'
    if path.exists():
        previous=json.loads(path.read_bytes())
        require(previous==locked,'Frozen protocol/source/pool changed; new run required')
    else:
        write_json(path,locked)
        shutil.copytree(args.repo/'meld_visual_v4',private/'code_snapshot/meld_visual_v4',ignore=shutil.ignore_patterns('__pycache__'))
        for package in ('meld_visual_reconstruction_v3','meld_visual_coverage_expansion'):
            shutil.copytree(args.repo/package,private/'code_snapshot'/package,ignore=shutil.ignore_patterns('__pycache__','test_*'))
    return locked


def _crop(frames,times,boxes):
    import cv2
    height,width=frames.shape[1:3];gray=[]
    for t,(x,y,w,h) in zip(times,boxes):
        x1,y1=max(0,int(x)),max(0,int(y));x2,y2=min(width,int(x+w)),min(height,int(y+h))
        crop=frames[t,y1:y2,x1:x2]
        require(crop.size>0,'Empty frozen face rectangle')
        gray.append(cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(64,64)))
    return np.stack(gray) if gray else np.empty((0,64,64),dtype=np.uint8)


def legacy_signal(gray,times,envelope):
    """8-Hz fixed-box proxy of original motion/sync; not native V0 parity."""
    if len(times)<2:return {'legacy_activity':0.,'legacy_sync':None,'legacy_pairs':0}
    # Keep observed 25-Hz dense crops at nearest 8-Hz positions, no padded frames.
    take=np.unique(np.clip(np.searchsorted(times,np.arange(times[0],times[-1]+1e-8,.125)),0,len(times)-1))
    x=gray[take].astype(np.float64);t=times[take]
    diff=np.abs(np.diff(x,axis=0))
    motion=np.maximum(0,diff[:,36:55,21:43].mean((1,2))-.55*diff[:,20:34,21:43].mean((1,2)))
    t=t[1:];scores=[]
    for lag in (-.125,0.,.125):
        hit=t+lag;keep=(hit>=times[0])&(hit<=min(times[-1],(len(envelope)-1)/25))
        if keep.sum()<4:continue
        a=np.log(np.maximum(np.interp(hit[keep],np.arange(len(envelope))/25,envelope),1e-4));m=motion[keep]
        if np.std(a)>1e-4 and np.std(m)>1e-4:scores.append((float(np.corrcoef(a,m)[0,1]-abs(lag)*.32),int(keep.sum()),float(lag)))
    best=max(scores) if scores else (None,0,None)
    return {'legacy_activity':float(motion.mean()) if len(motion) else 0.,'legacy_sync':best[0],
            'legacy_pairs':best[1],'legacy_lag_s':best[2]}


def extract_signal(job):
    row,old,private,repo,code_sha=job
    import cv2
    import imageio_ffmpeg
    from meld_visual_reconstruction_v3.frontend import frozen_video_utilities
    from .alignment import mouth_motion,lagged_sync
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    case=json.loads(case_path(old,row).read_bytes());tracks=fixed_tracks(case)
    root=Path(private)/'signals'/row['split'];path=root/(name(row)+'.json');archive=path.with_suffix('.npz')
    sig=digest({'video_sha':row['video_sha256'],'pool':pool_digest(tracks),'code':code_sha})
    if path.exists():
        value=json.loads(path.read_bytes());require(value['input_sha256']==sig and file_sha(archive)==value['archive_sha256'],'Signal cache drift')
        return {'split':row['split'],'name':name(row),'cached':True,'tracks':len(tracks)}
    start=time.monotonic();arrays={};stats=[];error=None;frames=None;audio=np.empty(0,dtype=np.float32)
    if not row['video_path']:error='MISSING_VIDEO'
    elif not tracks:error='NO_STABLE_TRACK'
    else:
        require(file_sha(row['video_path'])==row['video_sha256'],'Source media hash drift')
        utility=frozen_video_utilities(Path(repo)/'extractor_reconstruction/visual/extract_visual.py')
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();bounds=(row['media_start_seconds'],row['media_end_seconds'])
        try:
            frames=utility.video_frames(ffmpeg,row['video_path'],bounds,{'width':768,'height':432,'fps':25})
            raw=utility.decode(ffmpeg,row['video_path'],bounds,['-map','0:a:0','-vn','-ac','1','-ar','16000','-f','s16le'])
            audio=np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768
        except utility.DecodeError as exc:error='MEDIA_DECODE_FAILURE:'+str(exc)
    if frames is not None and not error:
        n=min(len(frames),int(np.ceil(len(audio)/640)));frames=frames[:n];audio=audio[:n*640]
        padded=np.pad(audio,(0,(-len(audio))%640));envelope=np.sqrt(np.mean(padded.reshape(-1,640)**2,axis=1)) if len(padded) else np.empty(0)
        if len(envelope)==0 or envelope.max()<1e-4:error='NO_USABLE_AUDIO'
        arrays['audio_envelope']=envelope.astype(np.float32)
        for i,track in enumerate(tracks):
            observed=np.asarray(track['frame_boxes'],dtype=float)
            ids=observed[:,0].astype(int);keep=ids<n;ids=ids[keep];observed=observed[keep]
            if len(ids)<2:
                stats.append({'legacy_activity':0.,'legacy_sync':None,'signal_error':'INSUFFICIENT_REAL_FRAMES'})
                arrays[f't{i}_times']=np.empty(0);arrays[f't{i}_motion']=np.empty(0);arrays[f't{i}_shots']=np.empty(0,dtype=np.int32)
                arrays[f't{i}_crops']=np.empty((0,64,64),dtype=np.uint8);continue
            dense=np.arange(ids[0],ids[-1]+1);boxes=np.column_stack([np.interp(dense,ids,observed[:,j]) for j in range(1,5)])
            gray=_crop(frames,dense,boxes);times=dense/25.
            t,m,s=mouth_motion(gray,times,np.full(len(times),track['shot'],dtype=np.int32))
            sync=lagged_sync(t,m,envelope,s)
            item={**legacy_signal(gray,times,envelope),'sync':sync,'new_sync':sync.get('penalized_correlation') if sync['sync_supported'] else None}
            arrays[f't{i}_times']=t.astype(np.float32);arrays[f't{i}_motion']=m.astype(np.float32);arrays[f't{i}_shots']=s.astype(np.int32)
            # Encode observed crops only, never interpolated face crops.
            take=np.linspace(0,len(ids)-1,min(len(ids),32),dtype=int)
            arrays[f't{i}_crops']=_crop(frames,ids[take],observed[take,1:5])
            item['observed_denseface_frames']=len(take);stats.append(item)
    if error and not stats:
        stats=[{'legacy_activity':0.,'legacy_sync':None,'signal_error':error} for _ in tracks]
    arrays['audio_16k']=audio
    root.mkdir(parents=True,exist_ok=True)
    temporary=archive.with_suffix('.partial.npz');np.savez_compressed(temporary,**arrays);temporary.replace(archive)
    write_json(path,{'input_sha256':sig,'pool_sha256':pool_digest(tracks),'tracks':stats,'error':error,
                     'archive_sha256':file_sha(archive),'elapsed_s':time.monotonic()-start,'test_accessed':False})
    return {'split':row['split'],'name':name(row),'cached':False,'tracks':len(tracks),'error':error,'elapsed_s':time.monotonic()-start}


def signals(args,rows,locked):
    chosen=rows
    if args.limit:
        # Only development dialogues in small technical acceptance; no performance tuning.
        from meld_visual_reconstruction_v3.assets import dialogue_group
        # Balance historical accept controls and three failure strata across splits.
        named={'Chandler','Joey','Monica','Phoebe','Rachel','Ross'}
        buckets=defaultdict(list)
        for row in rows:
            if dialogue_group(row['split'],row['dialogue_id'])!='development':continue
            case=json.loads(case_path(args.old,row).read_bytes())
            stratum=('original_accept' if case['original_valid'] else 'missing_template' if row['speaker'] not in named else
                     'no_stable_track' if not fixed_tracks(case) else 'speaker_verification_failure')
            buckets[row['split'],stratum].append(row)
        chosen=[];used=set();per_bucket=max(1,args.limit//8)
        for bucket,candidates in sorted(buckets.items()):
            candidates.sort(key=lambda r:digest(['V4-technical-smoke-v1',r['split'],name(r)]))
            kept=0
            for row in candidates:
                if (row['split'],row['dialogue_id']) in used:continue
                chosen.append(row);used.add((row['split'],row['dialogue_id']));kept+=1
                if kept==per_bucket:break
        chosen=chosen[:args.limit]
    jobs=[(r,str(args.old),str(args.private),str(args.repo),digest(locked['source_code_sha256'])) for r in chosen]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,item in enumerate(pool.map(extract_signal,jobs,chunksize=1)):
            if (i+1)%32==0 or i+1==len(jobs):print(json.dumps({'completed':i+1,'total':len(jobs),'latest':item}),flush=True)
    write_json(args.private/('PILOT_SIGNAL_RECEIPT.json' if args.limit else 'FULL_SIGNAL_RECEIPT.json'),
               {'completed':len(jobs),'source_code_sha256':locked['source_code_sha256'],'pool_sha256':locked['pool_sha256'],
                'limit':args.limit,'hostname':platform.node(),'test_accessed':False})


def compute(args,rows,locked):
    from .alignment import lagged_sync
    from meld_visual_reconstruction_v3.assets import dialogue_group
    result=[];counts=Counter();actual_pool=sha256()
    ctc_manifest=json.loads((args.private/'alignment/RUN_MANIFEST.json').read_bytes())
    require(ctc_manifest['roster_sha256']==ROSTER_SHA,'CTC roster signature mismatch')
    for row in rows:
        case=json.loads(case_path(args.old,row).read_bytes());tracks=fixed_tracks(case)
        actual_pool.update((row['split']+'/'+name(row)+'/'+pool_digest(tracks)+'\n').encode())
        path=args.private/'signals'/row['split']/(name(row)+'.json')
        require(path.exists(),'Full fixed-pool signal extraction incomplete')
        signal=json.loads(path.read_bytes());stats=signal['tracks']
        require(signal.get('pool_sha256')==pool_digest(tracks),'Signal fixed-track pool drift')
        expected=digest({'video_sha':row['video_sha256'],'pool':pool_digest(tracks),'code':digest(locked['source_code_sha256'])})
        require(signal.get('input_sha256')==expected,'Signal source/pool/media lineage drift')
        ap=args.private/'alignment'/row['split']/(name(row)+'.json')
        require(ap.exists(),'CTC row missing: full method cannot interpret unfinished data as rejection')
        alignment=json.loads(ap.read_bytes())
        require(alignment['split']==row['split'] and alignment['source_hashes']['run_signature']==ctc_manifest['run_signature'] and alignment['source_hashes']['roster']==ROSTER_SHA and alignment['source_hashes']['media']==row['video_sha256'],'CTC per-row signature/media/roster mismatch')
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as archive:
            require(file_sha(path.with_suffix('.npz'))==signal['archive_sha256'],'Signal archive drift')
            for i,item in enumerate(stats):
                item['ctc_speech_fraction']=0.;item['aligned_sync']=None
                if alignment.get('alignment_available') and f't{i}_times' in archive and len(archive[f't{i}_times']):
                    times=archive[f't{i}_times'];intervals=alignment['speech_intervals_s'];speech=np.zeros(len(times),dtype=bool)
                    for a,b in intervals:speech|=(times>=a)&(times<=b)
                    item['ctc_speech_fraction']=float(speech.mean())
                    sync=lagged_sync(times,archive[f't{i}_motion'],archive['audio_envelope'],archive[f't{i}_shots'],speech_intervals_s=intervals)
                    item['aligned_sync_detail']=sync
                    if sync['sync_supported']:item['aligned_sync']=sync['penalized_correlation']
        selected=select(tracks,row['speaker'],stats,alignment)
        if case.get('decode_reason'):
            for outcome in selected.values():outcome['reason']=case['decode_reason']
        entry={**row,'group':dialogue_group(row['split'],row['dialogue_id']),
               'historical_v0':case['original_valid'],'pool_sha256':pool_digest(tracks),
               'track_count':len(tracks),'methods':selected,'signals':stats,
               'identity':[{ 'supported':v[0],'reason':v[1],'target':v[2],'margin':v[3]} for v in [identity(t,row['speaker']) for t in tracks]],
               'alignment_available':alignment.get('alignment_available',False),
               'alignment_sha256':file_sha(ap) if ap.exists() else None,'source_case_sha256':file_sha(case_path(args.old,row))}
        result.append(entry)
        for method,out in selected.items():counts[row['split']+'/'+method]+=out['accepted']
    require(actual_pool.hexdigest()==locked['pool_sha256'],'Actual complete pool differs from frozen pool')
    out=args.private/'candidate_rows.jsonl'
    with out.open('w') as f:
        for item in result:f.write(json.dumps(item,allow_nan=False)+'\n')
    write_json(args.private/'FUSION_RECEIPT.json',{'rows':len(result),'counts':dict(counts),'candidate_rows_sha256':file_sha(out),
               'pool_sha256':actual_pool.hexdigest(),'ctc_run_signature':ctc_manifest['run_signature'],'policy_sha256':digest(POLICY),'test_accessed':False})
    print(json.dumps(dict(counts)),flush=True)
    return result



def track_feature_signature(signal,checkpoint_sha):
    return digest({'signal_archive_sha256':signal['archive_sha256'],'checkpoint_sha256':checkpoint_sha,
                   'crop_geometry':POLICY['denseface_crop'],'maximum_observed_frames':32,
                   'encoder_graph_sha256':'ce1127abb2d58d26e3b7966d0b8b14e5cbc6e9652525d48c309424cf89a1b54f'})


def preencode(args,rows):
    """Stream frozen DenseFace while CPU signals finish; no selection fitting.

    All positively identity-supported tracks are encoded as a fixed superset of
    every method's eventual selected tracks, so this cannot select by outcomes.
    """
    import torch
    from audio_visual_reconstruction.denseface import Encoder
    locked=json.loads((args.private/'LOCKED_PROTOCOL.json').read_bytes())
    checkpoint=locked['asset_paths']['denseface_checkpoint'];checkpoint_sha=file_sha(checkpoint)
    model=Encoder.load(checkpoint=checkpoint,device='cuda:0',frame_batch_size=128)
    completed=encoded=0
    for row in rows:
        path=args.private/'signals'/row['split']/(name(row)+'.json');wait_start=time.monotonic()
        while not path.exists():
            if time.monotonic()-wait_start>3600:raise TimeoutError('Signal row not ready: '+name(row))
            time.sleep(1)
        signal=json.loads(path.read_bytes());sig=track_feature_signature(signal,checkpoint_sha)
        target=args.private/'track_features'/row['split']/(name(row)+'.json');archive=target.with_suffix('.npz')
        if target.exists():
            cached=json.loads(target.read_bytes());require(cached['input_sha256']==sig and file_sha(archive)==cached['archive_sha256'],'Track encoding cache drift')
        else:
            case=json.loads(case_path(args.old,row).read_bytes());pool=fixed_tracks(case);indices=[];features=[];frames=[];fail=[]
            require(file_sha(path.with_suffix('.npz'))==signal['archive_sha256'],'Signal NPZ drift before encoding')
            with np.load(path.with_suffix('.npz'),allow_pickle=False) as source:
                for i,track in enumerate(pool):
                    if not identity(track,row['speaker'])[0]:continue
                    crops=source[f't{i}_crops'] if f't{i}_crops' in source else np.empty((0,64,64),dtype=np.uint8)
                    if len(crops)<2:fail.append({'track':i,'reason':'INSUFFICIENT_REAL_OBSERVED_CROPS'});continue
                    vector=model.encode(crops).astype(np.float64).mean(axis=0)
                    require(np.isfinite(vector).all() and np.linalg.norm(vector)>0,'Invalid frozen DenseFace output')
                    indices.append(i);features.append(vector);frames.append(len(crops));encoded+=1
            target.parent.mkdir(parents=True,exist_ok=True)
            temp=archive.with_suffix('.partial.npz')
            np.savez_compressed(temp,track_index=np.asarray(indices,dtype=np.int64),features=np.asarray(features,dtype=np.float64).reshape(-1,342),frame_counts=np.asarray(frames,dtype=np.int64));temp.replace(archive)
            write_json(target,{'input_sha256':sig,'archive_sha256':file_sha(archive),'tracks_encoded':len(indices),'failures':fail,'checkpoint_sha256':checkpoint_sha})
        completed+=1
        if completed%500==0:print(json.dumps({'preencoded_cases':completed,'total':len(rows),'newly_encoded_tracks':encoded}),flush=True)
    write_json(args.private/'PREENCODING_RECEIPT.json',{'completed':completed,'newly_encoded_tracks':encoded,'checkpoint_sha256':checkpoint_sha,
               'execution':{'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'device':torch.cuda.get_device_name(0),'precision':'float32','frame_batch_size':128},
               'test_accessed':False})


def encode(args,rows):
    """Frozen DenseFace342 from saved real observed fixed boxes, common geometry."""
    import torch
    from audio_visual_reconstruction.denseface import Encoder
    locked=json.loads((args.private/'LOCKED_PROTOCOL.json').read_bytes())
    model=Encoder.load(checkpoint=locked['asset_paths']['denseface_checkpoint'],device='cuda:0',frame_batch_size=128)
    candidates=[json.loads(x) for x in (args.private/'candidate_rows.jsonl').read_text().splitlines()]
    failures=[];export_summary=[]
    for split in COUNTS:
        subset=[r for r in candidates if r['split']==split];features={m:np.zeros((len(subset),342),dtype=np.float32) for m in METHODS}
        valid={m:np.zeros(len(subset),dtype=bool) for m in METHODS}
        frame_counts={m:np.zeros(len(subset),dtype=np.int64) for m in METHODS}
        for j,row in enumerate(subset):
            use=sorted({i for out in row['methods'].values() for i in out['indices']});vectors={};lengths={}
            signal_path=args.private/'signals'/split/(name(row)+'.json')
            signal=json.loads(signal_path.read_bytes())
            cached_path=args.private/'track_features'/split/(name(row)+'.json')
            if cached_path.exists():
                cache=json.loads(cached_path.read_bytes());signature=track_feature_signature(signal,file_sha(locked['asset_paths']['denseface_checkpoint']))
                require(cache['input_sha256']==signature and file_sha(cached_path.with_suffix('.npz'))==cache['archive_sha256'],'Frozen track feature cache lineage mismatch')
                with np.load(cached_path.with_suffix('.npz'),allow_pickle=False) as c:
                    for k,i in enumerate(c['track_index']):vectors[int(i)]=c['features'][k];lengths[int(i)]=int(c['frame_counts'][k])
            with np.load(args.private/'signals'/split/(name(row)+'.npz'),allow_pickle=False) as source:
                for i in use:
                    if i in vectors:continue
                    crops=source[f't{i}_crops'] if f't{i}_crops' in source else np.empty((0,64,64),dtype=np.uint8)
                    if len(crops)<2:
                        failures.append({'split':split,'row_key':name(row),'track':i,'reason':'INSUFFICIENT_REAL_OBSERVED_CROPS'})
                        continue
                    vectors[i]=model.encode(crops).astype(np.float64).mean(axis=0);lengths[i]=len(crops)
            for m in METHODS:
                ids=row['methods'][m]['indices']
                if ids and all(i in vectors for i in ids):
                    vector=sum(vectors[i]*lengths[i] for i in ids)/sum(lengths[i] for i in ids)
                    if not np.isfinite(vector).all() or np.linalg.norm(vector)<=0:
                        failures.append({'split':split,'row_key':name(row),'method':m,'reason':'NONFINITE_OR_ZERO_ENCODED_VECTOR'})
                        continue
                    features[m][j]=vector;valid[m][j]=True;frame_counts[m][j]=sum(lengths[i] for i in ids)
            if (j+1)%500==0:print(json.dumps({'encoding_split':split,'completed':j+1,'total':len(subset)}),flush=True)
        destination=args.private/'features';destination.mkdir(exist_ok=True)
        np.savez_compressed(destination/(split+'.npz'),**features,**{m+'_valid':v for m,v in valid.items()},
                            **{m+'_frame_count':v for m,v in frame_counts.items()},
                            **{f:np.asarray([r[f] for r in subset],dtype=np.int64) for f in FIELDS})
        with np.load(destination/(split+'.npz'),allow_pickle=False) as exported:
            for m in METHODS:
                require(exported[m].shape==(len(subset),342) and np.isfinite(exported[m]).all(),'Export must be finite native 342-D')
                require(np.array_equal(exported[m+'_valid'],valid[m]),'Readback validity mismatch')
                accepted=np.asarray([r['methods'][m]['accepted'] for r in subset])
                require(np.all(~valid[m]|accepted),'Feature valid without technical acceptance')
                require(np.all(exported[m][~valid[m]]==0),'Invalid feature payload must stay masked zero')
                count=frame_counts[m][valid[m]];norm=np.linalg.norm(exported[m][valid[m]],axis=1)
                export_summary.append({'split':split,'method':m,'total':len(subset),'selector_accepted':int(accepted.sum()),'valid_features':int(valid[m].sum()),
                                       'unencodable_accepts':int(np.sum(accepted&~valid[m])),'coverage':float(valid[m].mean()),
                                       'actual_observed_frames_min':int(count.min()) if len(count) else None,'actual_observed_frames_max':int(count.max()) if len(count) else None,
                                       'actual_observed_frames_mean':float(count.mean()) if len(count) else None,
                                       'norm_min':float(norm.min()) if len(norm) else None,'norm_max':float(norm.max()) if len(norm) else None,'all_finite':True,'native_dimension':342})
    write_json(args.private/'FEATURE_EXPORT_FAILURES.json',{'failures':failures,'count':len(failures),'status':'technical accepts without encodable tracks remain invalid in feature archive'})
    write_json(args.private/'DENSEFACE_RECEIPT.json',{'encoding_failures':len(failures),'method_summaries':export_summary,'execution':{'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'device_name':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'precision':'float32','frame_batch_size':128},'checkpoint_sha256':file_sha(locked['asset_paths']['denseface_checkpoint']),
               'dimension':342,'frozen':True,'geometry':POLICY['denseface_crop'],'test_accessed':False,
               'archives':{s:file_sha(args.private/'features'/(s+'.npz')) for s in COUNTS}})


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--old',type=Path,default=OLD)
    p.add_argument('--private',type=Path,default=PRIVATE);p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--stage',choices=('freeze','signals','compute','preencode','encode','report'),required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int)
    p.add_argument('--report',type=Path)
    args=p.parse_args();rows=read_rows(args.source)
    if args.stage=='freeze':freeze(args,rows);return
    locked=json.loads((args.private/'LOCKED_PROTOCOL.json').read_bytes())
    current={str(x.relative_to(args.repo)):file_sha(x) for x in sorted((args.repo/'meld_visual_v4').glob('*.py'))}
    if args.stage=='signals':
        require(current==locked['source_code_sha256'],'Signal source differs from frozen snapshot')
    else:
        # Postprocessing fixes are separately declared; selection and sync stay frozen.
        for component in ('fusion.py','alignment.py','identity.py'):
            key='meld_visual_v4/'+component
            require(current[key]==locked['source_code_sha256'][key],'Frozen selection/identity/sync source changed')
        require(POLICY==locked['policy'],'Frozen V4 selection policy changed')
        write_json(args.private/(args.stage.upper()+'_SOURCE_MANIFEST.json'),
                   {'stage':args.stage,'source_root':str(args.repo),'hostname':platform.node(),'source_code_sha256':current,'inference_source_sha256':locked['source_code_sha256'],
                    'policy_sha256':digest(POLICY),'frozen_pool_sha256':locked['pool_sha256'],
                    'postprocessing_changes':'Explicit missing-media handling, non-encodable crop audit, aggregate/report diagnostics; frozen signals and selection unchanged',
                    'test_accessed':False})
    if args.stage=='signals':signals(args,rows,locked)
    elif args.stage=='compute':
        from .ctc_audit import summarize
        audit=summarize(args.source/ROSTER,args.private/'alignment')
        require(audit['verified_rows']==sum(COUNTS.values()) and audit['single_signature_verified'],'Full CTC lineage audit incomplete')
        write_json(args.private/'CTC_AUDIT_REFERENCE.json',audit)
        compute(args,rows,locked)
    elif args.stage=='preencode':preencode(args,rows)
    elif args.stage=='encode':encode(args,rows)
    else:
        from .review import report
        report(args,locked)

if __name__=='__main__':main()
