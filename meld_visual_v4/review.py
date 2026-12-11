"""Aggregate reporting and deterministic, method-blind private review packages."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import numpy as np
from .fusion import METHODS, POLICY, digest
from .run import COUNTS, ROSTER, ROSTER_SHA, file_sha, fixed_tracks, name, write_json

STRATA=('newly_accepted','originally_accepted','identity_ambiguous','audio_visual_not_confirmed','no_stable_track')
REVIEW_POLICY={'state':'PENDING_HUMAN_REVIEW','seed':'MELD-V4-frozen-pool-blind-review-v1',
              'reviewers':2,'target_per_split_stratum':12,'dialogues':'confirmation only; at most one per split/stratum/dialogue',
              'instructions':'Review real-time video with audio, then track contact sheets. Independently judge Canonical Speaker identity, speaking status, track continuity and timing. Do not infer truth from acceptance or model agreement.',
              'primary_population':'Accepts split by original/new; rejects without stable tracks -> no_stable; no positive target identity or explicit cross-shot/strong identity conflict -> identity_ambiguous; otherwise audio_visual_not_confirmed. Technical strata are not ground truth.',
              'uncertainty_analysis':'Account for stratified sampling weights and Dialogue clustering; do not pool stratified cases as independent unweighted accuracy.',
              'fields':['reviewer_id','target_visible','correct_identity','actively_speaking','track_continuity','audio_video_sync','uncertainty','notes'],
              'pass_rule':'Both independent reviewers confirm identity, active speaking and reliable track/sync; disagreements or unscorable cases do not count as correct. No promotion before completed independent reviews.',
              'test_accessed':False}


def csv_write(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows)
    if fields is None:fields=list(rows[0]) if rows else []
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)


def strata(row):
    """One technical primary population; other visible identities are expected."""
    outcome=row['methods']['v0_both_asd']
    if outcome['accepted']:
        return ['originally_accepted' if row['historical_v0'] else 'newly_accepted']
    if not row['track_count']:
        return ['no_stable_track']
    if not any(x['supported'] for x in row['identity']) or outcome.get('reason') in ('CROSS_SHOT_IDENTITY_AMBIGUOUS','STRONG_IDENTITY_CONFLICT'):
        return ['identity_ambiguous']
    return ['audio_visual_not_confirmed']


def blind_select(rows,limit=12):
    selected=[];used_cases=set()
    for split in COUNTS:
        for stratum in STRATA:
            candidates=[r for r in rows if r['split']==split and r['group']=='confirmation' and strata(r) and strata(r)[0]==stratum and r.get('video_path')]
            candidates.sort(key=lambda r:digest([REVIEW_POLICY['seed'],split,stratum,name(r)]))
            used=set()
            for row in candidates:
                if row['dialogue_id'] in used or (split,name(row)) in used_cases:continue
                selected.append((split,stratum,row));used.add(row['dialogue_id']);used_cases.add((split,name(row)))
                if len(used)==limit:break
    return selected


def blind_package(rows,private,old):
    import cv2
    private=Path(private);root=private/'blind_review';root.mkdir(exist_ok=True)
    write_json(root/'REVIEW_PROTOCOL.json',REVIEW_POLICY)
    selected=blind_select(rows);mapping={};counts=Counter();taskrows=[]
    for i,(split,stratum,row) in enumerate(sorted(selected,key=lambda v:digest([REVIEW_POLICY['seed'],'blind-order',v[0],name(v[2]),v[1]]))):
        token='case_'+str(i+1).zfill(4);folder=root/token;folder.mkdir(exist_ok=True)
        video=folder/'clip.mp4'
        if not video.exists():video.symlink_to(row['video_path'])
        tracks=sorted(set(row['methods']['v0_both_asd']['indices']))
        if not tracks:tracks=list(range(min(row['track_count'],4)))
        cards=[];timelines=[]
        pool=fixed_tracks(json.loads((old/'cases'/split/(name(row)+'.json')).read_bytes()))
        with np.load(private/'signals'/split/(name(row)+'.npz'),allow_pickle=False) as source:
            for j in tracks:
                field=f't{j}_crops'
                if field not in source or len(source[field])==0:continue
                pixels=source[field];take=np.linspace(0,len(pixels)-1,3,dtype=int)
                strip=np.concatenate([cv2.resize(pixels[k],(128,128)) for k in take],axis=1)
                observed=pool[j]['frame_boxes'];sample=np.linspace(0,len(observed)-1,min(len(observed),32),dtype=int)
                if len(sample)!=len(pixels):raise ValueError('Review crop timestamps cannot be matched to actual observed frames')
                anchors=[observed[int(sample[k])][0]/25 for k in take]
                strip=np.pad(strip,((22,0),(0,0)),constant_values=255)
                cv2.putText(strip,'track_'+str(len(cards)+1)+': '+', '.join(f'{t:.2f}s' for t in anchors),(3,15),cv2.FONT_HERSHEY_SIMPLEX,.35,0,1)
                timelines.append({'track_id':'track_'+str(len(cards)+1),'shot':pool[j]['shot'],'start_s':pool[j]['start']/25,'stop_s':pool[j]['stop']/25,
                                  'contact_sheet_anchor_seconds':anchors,'observed_boxes_time_xywh':[[b[0]/25,*b[1:]] for b in observed]})
                cards.append(strip)
        if cards:cv2.imwrite(str(folder/'track_contact_sheet.png'),np.concatenate(cards,axis=0))
        write_json(folder/'TRACK_TIMELINE.json',{'coordinate_canvas':[768,432],'fps':25,'box_coordinates':'existing aspect-preserving centered letterbox canvas; observed detections only','candidate_tracks':timelines})
        # Reviewer task deliberately omits method, score, accepted flag and stratum.
        task={'case_id':token,'canonical_speaker':row['speaker'],'clip':'clip.mp4','track_contact_sheet':'track_contact_sheet.png' if cards else '', 'track_timeline':'TRACK_TIMELINE.json',
              'instruction':'Read REVIEW_PROTOCOL.json and review the full clip with audio; contact sheets are track candidates, not truth.'}
        write_json(folder/'task.json',task)
        mapping[token]={'split':split,'stratum':stratum,'row_key':name(row),'dialogue_id':row['dialogue_id'],'methods':row['methods'],
                        'video_sha256':row['video_sha256'],'candidate_track_indices':tracks}
        taskrows.append({'case_id':token,**{f:'' for f in REVIEW_POLICY['fields']}});counts[split,stratum]+=1
    for reviewer in ('A','B'):
        p=root/('REVIEWER_'+reviewer+'.csv')
        if not p.exists():csv_write(p,taskrows)
    write_json(private/'BLIND_REVIEW_PRIVATE_MAPPING.json',mapping)
    write_json(private/'HUMAN_REVIEW_PACKAGE_SUMMARY.json',{'unique_cases':len(mapping),'unique_dialogues_by_split':{s:len({r['dialogue_id'] for r in mapping.values() if r['split']==s}) for s in COUNTS},'completed_human_cases':0,'future_uncertainty':'Account for stratified sampling weights and cluster by Dialogue; cases across strata can share Dialogue and are not independent observations','status':'PENDING_HUMAN_REVIEW'})
    return [{'split':s,'stratum':t,'sampled_cases':counts[s,t],'eligible_primary_stratum_population':sum(r['split']==s and r['group']=='confirmation' and bool(r.get('video_path')) and bool(strata(r)) and strata(r)[0]==t for r in rows),'target_cases':REVIEW_POLICY['target_per_split_stratum'],'sample_shortfall':REVIEW_POLICY['target_per_split_stratum']-counts[s,t],'sampled_unique_dialogues':len({r['dialogue_id'] for r in mapping.values() if r['split']==s and r['stratum']==t}),'completed_independent_human_cases':0,
             'matching_accuracy':'NOT_ESTIMABLE','review_status':'PENDING_HUMAN_REVIEW',
             'review_protocol_sha256':file_sha(root/'REVIEW_PROTOCOL.json')} for s in COUNTS for t in STRATA]



def evidence_contribution(rows,old):
    from meld_visual_reconstruction_v3.selection import select as raw_select
    output=[];failures=[]
    for split in COUNTS:
        block=[r for r in rows if r['split']==split];track_den=sum(r['track_count'] for r in block)
        utterance=Counter();tracks=Counter();track_fail=Counter();shot_fail=Counter();shot_den=0
        for row in block:
            case=json.loads((old/'cases'/split/(name(row)+'.json')).read_bytes());pool=fixed_tracks(case)
            local=set();failed_shots={}
            for i,(track,signal,ident) in enumerate(zip(pool,row['signals'],row['identity'])):
                events={'track_present'};bad=set()
                if ident['supported']:events.add('SFace_positive_target')
                else:bad.add(ident['reason'])
                if signal.get('legacy_activity',0)>=POLICY['mouth_activity']:events.add('legacy_proxy_mouth_pass')
                else:bad.add('LEGACY_PROXY_LOW_MOUTH_ACTIVITY')
                sync=signal.get('legacy_sync')
                if sync is not None and sync>=POLICY['sync']:events.add('legacy_proxy_sync_pass')
                else:bad.add('LEGACY_PROXY_SYNC_UNAVAILABLE' if sync is None else 'LEGACY_PROXY_LOW_SYNC')
                if {'SFace_positive_target','legacy_proxy_mouth_pass','legacy_proxy_sync_pass'}<=events:events.add('identity_mouth_sync_track')
                active=[]
                for model in ('talknet','light_asd'):
                    score=track.get('scores',{}).get(model,{})
                    if score.get('mean',-1)>0 and score.get('active_fraction',0)>=.5:
                        events.add(model+'_track_active');active.append(model)
                    else:bad.add(model.upper()+'_TRACK_NOT_ACTIVE')
                if len(active)==2:events.add('both_asd_track_active')
                if signal.get('new_sync') is not None:events.add('heldout_lag_sync_pass')
                else:bad.add('HELDOUT_LAG_SYNC_NOT_CONFIRMED')
                if signal.get('aligned_sync') is not None:events.add('ctc_speech_heldout_sync_pass')
                else:bad.add('CTC_SPEECH_SYNC_NOT_CONFIRMED')
                tracks.update(events);local|=events;track_fail.update(bad)
                failed_shots.setdefault(track['shot'],set()).update(bad)
            utterance.update(local);shot_den+=len(failed_shots)
            for failed in failed_shots.values():shot_fail.update(failed)
            utterance['ctc_alignment_available']+=row['alignment_available']
            for method in METHODS:utterance[method+'_accepted']+=row['methods'][method]['accepted']
            for model in ('talknet','light_asd'):
                ids,_,_=raw_select(pool,model,{'minimum_active_fraction':.5,'minimum_track_margin':.5,'minimum_cross_shot_identity_cosine':.5})
                utterance[model+'_raw_speaking_track_accepted']+=bool(ids)
            ids,_,_=raw_select(pool,None,{'minimum_active_fraction':.6,'minimum_track_margin':.5,'minimum_cross_shot_identity_cosine':.5},combined=True)
            utterance['both_asd_raw_same_track_accepted']+=bool(ids)
        for scope,counters,denominator in [('utterance',utterance,len(block)),('track',tracks,track_den)]:
            for evidence,count in sorted(counters.items()):
                output.append({'split':split,'scope':scope,'evidence':evidence,'count':count,'denominator':denominator,'fraction':count/denominator if denominator else 0.,'interpretation':'technical evidence, not human accuracy','status':'PENDING_HUMAN_REVIEW'})
        for scope,counters,denominator in [('track',track_fail,track_den),('shot',shot_fail,shot_den)]:
            for reason,count in sorted(counters.items()):
                failures.append({'split':split,'scope':scope,'reason':reason,'count':count,'denominator':denominator,'fraction':count/denominator if denominator else 0.,'overlap_allowed':True,'status':'PENDING_HUMAN_REVIEW'})
    return output,failures



def canonical_archive_key(row,index_bridge):
    source_key=(row['split'],row['dialogue_id'],row['utterance_id'],row['source_utterance_index'])
    return (row['dialogue_id'],row['utterance_id'],index_bridge[source_key])

def historical_failure_recovery(rows,source,actual,locked):
    output=[];bridge={}
    if file_sha(source/ROSTER)!=ROSTER_SHA:raise ValueError('Canonical index bridge roster hash drift')
    for line in (source/ROSTER).open():
        r=json.loads(line)
        if r['split'] not in ('train','validation'):raise ValueError('Forbidden index bridge split')
        if r['dataset']=='MELD':bridge[(r['split'],r['dialogue_id'],r['utterance_id'],r['source_utterance_index'])]=r['utterance_index']
    for split in COUNTS:
        path=source/'features_reconstructed_v2/full_generation/MELD/visual'/(split+'.npz')
        expected=locked['source_assets']['source_sha256'][str(path)]
        if file_sha(path)!=expected:raise ValueError('Frozen original V0 visual shard changed')
        with np.load(path,allow_pickle=False) as f:
            # Frozen V0 shard indexes canonical published order, not raw source order.
            use='utterance_index'
            keys=list(zip(f['dialogue_id'].tolist(),f['utterance_id'].tolist(),f[use].tolist()))
            reasons={key:str(reason) for key,reason in zip(keys,f['missing_reason'])}
            valid={key:bool(v) for key,v in zip(keys,f['valid'])}
            media={key:str(v) for key,v in zip(keys,f['input_sha256'])}
            if len(keys)!=len(set(keys)):raise ValueError('Repeated original V0 archive key')
        part=[r for r in rows if r['split']==split]
        for row in part:
            key=canonical_archive_key(row,bridge)
            if media[key]!=(row['video_sha256'] or ''):raise ValueError('Original V0 media alignment mismatch')
            if valid[key]!=row['historical_v0']:raise ValueError('Original V0 mask disagreement')
        for reason in sorted(set(reasons.values())-set([''])):
            rejected=[r for r in part if reasons[canonical_archive_key(r,bridge)]==reason]
            for method in METHODS:
                technical=sum(r['methods'][method]['accepted'] for r in rejected)
                usable=sum(actual[split,name(r),method] for r in rejected)
                output.append({'split':split,'method':method,'historical_failure_reason':reason,'historical_rejected_denominator':len(rejected),
                               'new_technical_accepts':technical,'new_technical_accept_rate':technical/len(rejected),
                               'new_actual_visual_valid':usable,'actual_recovery_rate':usable/len(rejected),
                               'remaining_rejected':len(rejected)-usable,'human_confirmed_recovered':'NOT_ESTIMABLE',
                               'human_recovered_denominator':0,'real_unrecoverable':'NOT_ESTIMABLE','status':'PENDING_HUMAN_REVIEW'})
    return output


def report(args,locked):
    require=lambda ok,msg: None if ok else (_ for _ in ()).throw(ValueError(msg))
    rows=[json.loads(x) for x in (args.private/'candidate_rows.jsonl').read_text().splitlines()]
    ctc_audit=json.loads((args.private/'CTC_AUDIT_REFERENCE.json').read_bytes())
    require(len(rows)==sum(COUNTS.values()),'Incomplete candidate rows')
    output=Path(args.report);output.mkdir(parents=True,exist_ok=True)
    masks=[]
    for split in COUNTS:
        source=locked['source_assets']['coverage'][split]
        for field,description in [('v0_valid','Historical independently reconstructed V0 raw mask'),('original_common_mask','Historical downstream official-valid AND reconstructed-valid reference only')]:
            masks.append({'split':split,'mask':field,'description':description,'valid':source[field],'total':source['rows'],'coverage':source[field]/source['rows'],'official_numeric_features_used_as_model_input':False})
    csv_write(output/'HISTORICAL_MASK_REFERENCE.csv',masks)
    upper=[]
    named={'Chandler','Joey','Monica','Phoebe','Rachel','Ross'}
    for split in COUNTS:
        block=[r for r in rows if r['split']==split]
        for condition,count,meaning in [
            ('source_media_available',sum(bool(r['video_path']) for r in block),'Resource upper bound with current media; not target visibility'),
            ('at_least_one_fixed_pool_track',sum(r['track_count']>0 for r in block),'Fixed detector/track pool upper bound; any face is not necessarily target'),
            ('six_existing_named_templates',sum(r['speaker'] in named for r in block),'Identity protocol upper bound without reviewed new templates'),
            ('positive_target_identity_track',sum(any(i['supported'] for i in r['identity']) for r in block),'Current aggregate SFace guard upper bound; not human identity correctness'),
            ('mandatory_ctc_quality_and_no_number',ctc_audit[split]['confident_and_no_unsupported_number'],'Full-only CTC gate upper bound; not audiovisual sync accuracy or physical recoverability')]:
            upper.append({'split':split,'condition':condition,'upper_count':count,'total':len(block),'upper_fraction':count/len(block),'meaning':meaning,'actual_target_visibility':'NOT_ESTIMABLE','status':'PENDING_HUMAN_REVIEW'})
    csv_write(output/'CONDITIONAL_RECOVERABILITY_BOUNDS.csv',upper)

    comparisons=[];failures=[];speaker=[]
    for split,total in COUNTS.items():
        block=[r for r in rows if r['split']==split];historical=sum(r['historical_v0'] for r in block)
        require(len(block)==total,'Split roster changed')
        for group in ('all','development','confirmation'):
            subset=block if group=='all' else [r for r in block if r['group']==group]
            n=len(subset)
            comparisons.append({'split':split,'group':group,'method':'historical_v0_native_8fps','pool':'historical frontend reference only',
                                 'total':n,'technical_accepted':sum(r['historical_v0'] for r in subset),'technical_rejected':n-sum(r['historical_v0'] for r in subset),
                                 'technical_coverage':sum(r['historical_v0'] for r in subset)/n,
                                 'retained_historical_v0':sum(r['historical_v0'] for r in subset),'new_accepts':0,
                                 'lost_historical_v0':0,'historical_v0_denominator':sum(r['historical_v0'] for r in subset),'historical_v0_retained_rate':1.,'historical_rejected_denominator':n-sum(r['historical_v0'] for r in subset),'new_technical_accept_rate':0.,'new_correct_accept_rate':'NOT_ESTIMABLE','false_accept_rate':'NOT_ESTIMABLE','new_correct_human_denominator':0,'false_accept_human_denominator':0,'identity_accuracy':'NOT_ESTIMABLE','active_speaker_accuracy':'NOT_ESTIMABLE',
                                 'human_reviewed':0,'wrong_match_count':'NOT_ESTIMABLE','status':'PENDING_HUMAN_REVIEW'})
            for method in METHODS:
                accepted=[r for r in subset if r['methods'][method]['accepted']]
                retained=sum(r['historical_v0'] for r in accepted);old=sum(r['historical_v0'] for r in subset)
                comparisons.append({'split':split,'group':group,'method':method,'pool':'V3 standard fixed YuNet pool',
                                     'total':n,'technical_accepted':len(accepted),'technical_rejected':n-len(accepted),'technical_coverage':len(accepted)/n,
                                     'retained_historical_v0':retained,'new_accepts':len(accepted)-retained,
                                     'lost_historical_v0':old-retained,'historical_v0_denominator':old,'historical_v0_retained_rate':retained/old if old else 'NOT_ESTIMABLE','historical_rejected_denominator':n-old,'new_technical_accept_rate':(len(accepted)-retained)/(n-old) if n>old else 'NOT_ESTIMABLE','new_correct_accept_rate':'NOT_ESTIMABLE','false_accept_rate':'NOT_ESTIMABLE','new_correct_human_denominator':0,'false_accept_human_denominator':0,'identity_accuracy':'NOT_ESTIMABLE','active_speaker_accuracy':'NOT_ESTIMABLE',
                                     'human_reviewed':0,'wrong_match_count':'NOT_ESTIMABLE','status':'PENDING_HUMAN_REVIEW'})
        for method in METHODS:
            reasons=Counter(r['methods'][method]['reason'] for r in block if not r['methods'][method]['accepted'])
            for reason,n in sorted(reasons.items()):
                baseline=[r for r in block if not r['historical_v0']]
                failures.append({'split':split,'method':method,'failure_reason':reason,'remaining_count':n,
                                 'newly_accepted_historical_rejections':sum(r['methods'][method]['accepted'] for r in baseline),
                                 'historical_rejected':len(baseline),'human_confirmed_recovered':'NOT_ESTIMABLE',
                                 'real_unrecoverable':'NOT_ESTIMABLE','status':'PENDING_HUMAN_REVIEW'})
        for role in sorted({r['speaker'] for r in block}):
            part=[r for r in block if r['speaker']==role]
            speaker.append({'split':split,'speaker':role,'utterances':len(part),'with_stable_track':sum(r['track_count']>0 for r in part),
                            'with_target_identity_support':sum(any(i['supported'] for i in r['identity']) for r in part),
                            'v0_both_asd_accepted':sum(r['methods']['v0_both_asd']['accepted'] for r in part),
                            'full_v4_accepted':sum(r['methods']['full_v4']['accepted'] for r in part),
                            'with_available_ctc':sum(r['alignment_available'] for r in part),
                            'human_identity_denominator':0,'identity_matching_accuracy':'NOT_ESTIMABLE','status':'PENDING_HUMAN_REVIEW'})
    encoding=json.loads((args.private/'DENSEFACE_RECEIPT.json').read_bytes())
    actual={}
    for split in COUNTS:
        block=[r for r in rows if r['split']==split]
        with np.load(args.private/'features'/(split+'.npz'),allow_pickle=False) as f:
            for field in ('dialogue_id','utterance_id','source_utterance_index'):
                require(np.array_equal(f[field],np.asarray([r[field] for r in block])), 'Feature export row identity mismatch')
            for method in METHODS:
                flags=f[method+'_valid'];accepted=np.asarray([r['methods'][method]['accepted'] for r in block])
                require(np.all(~flags|accepted),'Visual valid not technically accepted')
                require(f[method].shape==(len(block),342) and np.isfinite(f[method]).all(),'Invalid DenseFace feature export')
                for r,v in zip(block,flags):actual[split,name(r),method]=bool(v)
    for comparison in comparisons:
        split=comparison['split'];group=comparison['group'];method=comparison['method']
        part=[r for r in rows if r['split']==split and (group=='all' or r['group']==group)]
        valid=[r for r in part if r['historical_v0']] if method=='historical_v0_native_8fps' else [r for r in part if actual[split,name(r),method]]
        retained=sum(r['historical_v0'] for r in valid);old=comparison['historical_v0_denominator'];rejected=comparison['historical_rejected_denominator']
        comparison.update(actual_visual_valid=len(valid),actual_visual_coverage=len(valid)/len(part),
                          unencodable_accepts=comparison['technical_accepted']-len(valid),actual_historical_retained=retained,
                          actual_historical_retained_rate=retained/old if old else 'NOT_ESTIMABLE',actual_new_accepted=len(valid)-retained,
                          actual_new_accept_rate=(len(valid)-retained)/rejected if rejected else 'NOT_ESTIMABLE')
    paired=[]
    pairs=[(a,b) for i,a in enumerate(METHODS) for b in METHODS[i+1:]]
    for split in COUNTS:
        part=[r for r in rows if r['split']==split]
        for a,b in pairs:
            counts=Counter((actual[split,name(r),a],actual[split,name(r),b]) for r in part)
            common=[r for r in part if actual[split,name(r),a] and actual[split,name(r),b]]
            same=sum(r['methods'][a]['indices']==r['methods'][b]['indices'] for r in common)
            paired.append({'split':split,'method_a':a,'method_b':b,'total':len(part),'both_actual_valid':counts[True,True],
                           'a_only':counts[True,False],'b_only':counts[False,True],'neither':counts[False,False],
                           'net_delta_n':counts[False,True]-counts[True,False],'b_minus_a_coverage':(counts[False,True]-counts[True,False])/len(part),
                           'common_same_selected_tracks':same,'common_different_selected_tracks':len(common)-same,
                           'is_accuracy_improvement':False,'status':'PENDING_HUMAN_REVIEW'})
    csv_write(output/'PAIRED_VISUAL_DECISIONS.csv',paired)

    csv_write(output/'VISUAL_FEATURE_ENCODING_AUDIT.csv',encoding['method_summaries'])
    csv_write(output/'HISTORICAL_FAILURE_RECOVERY.csv',historical_failure_recovery(rows,args.source,actual,locked))

    # Raw ASD reference documents the difference between speaking activity and identity acceptance.
    from meld_visual_reconstruction_v3.selection import select as raw_select
    rawrows=[]
    for split in COUNTS:
        for method in ('talknet','light_asd'):
            total=active=identity_filtered=guarded_added=guarded_total=0
            for r in rows:
                if r['split']!=split:continue
                case=json.loads((args.old/'cases'/split/(name(r)+'.json')).read_bytes())
                indices,reason,_=raw_select(fixed_tracks(case),method,
                    {'minimum_active_fraction':.5,'minimum_track_margin':.5,'minimum_cross_shot_identity_cosine':.5})
                guarded=r['methods'][method]['accepted']
                total+=1;active+=bool(indices);identity_filtered+=bool(indices) and not guarded
                guarded_added+=not bool(indices) and guarded;guarded_total+=guarded
            rawrows.append({'split':split,'model':method,'total':total,'raw_asd_activity_accepted':active,
                            'filtered_by_positive_canonical_identity_guard':identity_filtered,'raw_rejected_guarded_accepted':guarded_added,
                            'both_raw_and_guarded_accepted':active-identity_filtered,'guarded_accepted_total':guarded_total,
                            'raw_and_guarded_both_rejected':total-active-guarded_added,'is_identity_accuracy':False})
    contribution, multi_failures=evidence_contribution(rows,args.old)
    csv_write(output/'EVIDENCE_CONTRIBUTION.csv',contribution)
    csv_write(output/'TRACK_SHOT_FAILURE_COUNTS.csv',multi_failures)
    csv_write(output/'VISUAL_ABLATION_COMPARISON.csv',comparisons)
    csv_write(output/'SPEAKER_MATCHING_DIAGNOSTIC.csv',speaker)
    csv_write(output/'COVERAGE_AND_FAILURE_ANALYSIS.csv',failures)
    review=blind_package(rows,args.private,args.old);review_summary=json.loads((args.private/'HUMAN_REVIEW_PACKAGE_SUMMARY.json').read_bytes());csv_write(output/'HUMAN_REVIEW_MANIFEST.csv',review)
    csv_write(output/'ASD_IDENTITY_GUARD_DIAGNOSTIC.csv',rawrows)
    allrows=[r for r in comparisons if r['group']=='all']
    table='\n'.join('|'+ '|'.join([r['split'],r['method'],str(r['actual_visual_valid'])+'/'+str(r['total']),f"{100*r['actual_visual_coverage']:.2f}%",str(r['new_accepts']),str(r['lost_historical_v0'])])+'|' for r in allrows)
    unsupported={s:sum(all(i['reason']=='MISSING_REVIEWED_ROLE_TEMPLATE' for i in r['identity']) for r in rows if r['split']==s and r['identity']) for s in COUNTS}
    named_roles={'Chandler','Joey','Monica','Phoebe','Rachel','Ross'}
    identity_cap={s:sum(r['speaker'] in named_roles for r in rows if r['split']==s) for s in COUNTS}
    ctc={s:sum(r['alignment_available'] for r in rows if r['split']==s) for s in COUNTS}
    identities={s:sum(any(i['supported'] for i in r['identity']) for r in rows if r['split']==s) for s in COUNTS}
    receipts={p.name:file_sha(p) for p in args.private.glob('*RECEIPT.json') if p.name!='PUBLIC_REPORT_RECEIPT.json'}
    paired_text='\n'.join(f"- {p['split']}: {p['method_b']}相对{p['method_a']}新增{p['b_only']}、失去{p['a_only']}条，共同接受中{p['common_different_selected_tracks']}条选中轨迹集合不同。" for p in paired if (p['method_a'],p['method_b']) in {('v0_fixed_pool','v0_talknet'),('v0_fixed_pool','v0_light_asd'),('v0_fixed_pool','v0_both_asd'),('talknet','v0_talknet'),('light_asd','v0_light_asd'),('v0_both_asd','full_v4')})
    text=f'''# MELD Visual V4 实测报告\n\n状态：**PENDING_HUMAN_REVIEW**。仅 Canonical Train/Validation，无 Test、无下游模型训练。\n\n## 共同检测池与预冻结规则\n\n七方案统一读取签名 V3 `final/cases/*/standard_tracks`，未纳入既有 `improved_tracks`，故本轮结论限于共同标准检测池，不评判改进前端带来的增益；既有 YuNet 检测、框、轨迹、SFace 及两个 ASD 分数固定；未重跑检测或 ASD。池 SHA-256：`{locked['pool_sha256']}`。旧 V0 的原生 8 FPS 前端仅作历史参考，不能把不同前端产生的差异归因于融合。开发/确认 Dialogue 复用 V3 的固定 SHA 分组，所有新阈值在确认信号计算前冻结，未根据覆盖结果调参。\n\n所有主方法都要求正向目标身份支持（目标相似度≥0.45、相对第二角色差≥0.12、无强冲突）；跨镜头身份余弦≥0.5。ASD 不是 Canonical Speaker 身份真值。独立 raw ASD 活跃轨迹接受率另见 ASD_IDENTITY_GUARD_DIAGNOSTIC.csv，明确列出原接受被滤除、原拒绝但新守卫接受、二者共同接受/拒绝四格计数；移除不兼容镜头后可恢复部分原先跨镜头拒绝的话语，因此新守卫总数不等于原数简单减过滤数；其身份过滤只是技术证据，不能当作已确认误匹配。\n\n历史V0独立raw重建覆盖为Train4012/9989（40.16%）、Validation445/1109（40.13%）；旧下游official AND rebuilt共同mask仅2786/9989（27.89%）、421/1109（37.96%）。这两种口径不同，见HISTORICAL_MASK_REFERENCE.csv。本轮7候选使用独立重建质量mask，不因官方缓存为零排除；不将官方特征数值作为模型输入。\n\nV0 固定池回放是 **代理回放**：旧逐身份帧分数与 landmark 对齐图像未被缓存，因此使用既有框的灰度64和缓存聚合身份分数，8 Hz 子采样运动≥1.4、同步相关≥0.15；不能宣称与原生 V0 完全一致。融合按同一目标轨迹上的身份和嘴动/同步或 ASD 证据接受，绝非逐话语接受布尔并集。完整方案额外要求 ASD 支持、MELD-FAIR-inspired within-clip CTC variant（现成HF32-symbol官方预训练权重，不是FAIR原torchaudio29-symbol checkpoint或完整FAIR复现）的实际 CTC 规范化保留词覆盖≥0.8且排除未展开数字文本（本地无num2words，不把删去数字后的覆盖当作完整原文覆盖）、轨迹中对齐语音支持≥0.2、静音排除及早段选择延迟/后段确认同步≥0.15。旧 V0 本来已有短 lag 搜索；V4 新增的是镜头/静音门控、连续时间戳和分时确认，而非首次支持 lag。有效参数分别是legacy proxy最少4对、新heldout同步最少8对；冻结POLICY里的minimum_sync_pairs=4仅对应旧proxy，新helper实际默认8在全部signals一致生效，未事后修改。\n\n## 实际覆盖与保留\n\n|Split|方案|实际可编码有效/总数|实际视觉覆盖率|较历史新增|历史失去|\n|---|---|---:|---:|---:|---:|\n{table}\n\nCTC 技术对齐可用：{ctc}。共同池存在正向目标身份轨迹：{identities}。共同池有轨迹但角色无模板：{unsupported}。六角色既有冻结模板覆盖的协议条件上界为 {identity_cap}，即 Train 8306/9989=83.15%、Validation 953/1109=85.93%；即使六角色每条全部可恢复，严格身份条件下也无法达到90%。缺少审核身份模板导致的覆盖上限是本协议条件上界，不能解释成目标实际不可见率；目标真实不可见、检测遗漏与身份验证失败必须由盲审区分。当前原始媒体确实缺失各1条，这是“现有源媒体条件下”无法提取的确定资源缺口；其余真实不可恢复数量不可估计，不能由拒绝原因直接推断。CONDITIONAL_RECOVERABILITY_BOUNDS.csv 分别列现有媒体、固定轨迹池、六角色模板和正向身份守卫的条件上界，任何一项都不等于目标说话人真实可见率。\n\n## 各证据贡献与拒绝分母\n\nVISUAL_ABLATION_COMPARISON.csv 明确列出各方法拒绝数、原V0保留率（以原接受为分母）、新技术接受率（以原拒绝为分母）；新增正确接受率与误接受率因独立人审分母0保持NOT_ESTIMABLE。EVIDENCE_CONTRIBUTION.csv按话语和轨迹分别记录身份、嘴动、同步、两个ASD、双模型一致、CTC与完整门控各级数量；不同单位不混用。HISTORICAL_FAILURE_RECOVERY.csv 从签名Canonical roster显式桥接source_utterance_index与published utterance_index（两者不保证相同），逐键核验媒体SHA和原valid后，对原V0逐类拒绝原因给出同分母实际恢复率；TRACK_SHOT_FAILURE_COUNTS.csv独立统计每条轨迹/镜头多种拒绝证据，原因可重叠且不可相加为话语拒绝总数；逐方法主拒绝原因仅为路由解释，最后镜头的原因不代表全部镜头。\n\n同键配对的技术覆盖变化（不是准确率提升）如下，完整分母见PAIRED_VISUAL_DECISIONS.csv：\n\n{paired_text}\n\n## DenseFace 与来源\n\n冻结342维 DenseFace 权重，不训练。新候选全部独立编码既有 observed bounding box 的64×64灰度裁剪，每轨至多32个实际observed帧、先帧均值再按实际参与编码帧数加权池化（超过32帧的轨迹权重截断为32，不是原轨总帧数或时长）。实际不可编码接受数为 {sum(r['unencodable_accepts'] for r in encoding['method_summaries'])}（跨方法计数）；逐方法真实帧数、范数、有限性和selector/导出mask核验见 VISUAL_FEATURE_ENCODING_AUDIT.csv。未回填 V0 旧向量；未把插值帧用于 DenseFace。因原 landmark 未保存，本轮框裁剪几何不同于历史 landmark 对齐，不能作为“同裁剪编码器一致性”实验。此限制必须在未来下游输入研究中单独验证。私有新特征、身份向量、视频、音频、裁剪与逐样本决定不上传。\n\n## 人工审核和研究判断\n\n真实新增审核模板数量为0，故未进行身份模板扩充。接受、拒绝的确认 Dialogue 分层盲审材料实际写入私有 blind_review，提供匿名原片实时音频、联系表真实时间锚点和固定池完整observed框时间线（不暴露方法/分数）；行政映射独立保存在包外；包含新增接受、原接受、身份歧义、音画未确认及无稳定轨迹，不挑选成功案例。先为全体候选固定唯一首个主stratum，再做跨层话语全局去重，每层同Dialogue最多一例；跨层不同话语仍可共享Dialogue，未来整体误差估计必须同时考虑分层抽样权重与Dialogue聚类，不能把相关话语视为独立样本。本轮实际抽样 {review_summary["unique_cases"]} 个唯一话语，按split的唯一Dialogue数量 {review_summary["unique_dialogues_by_split"]}；各层目标/实际/短缺见HUMAN_REVIEW_MANIFEST.csv。两位 reviewer 独立空白表尚未填写；身份匹配准确率、ASD匹配准确率、新增正确接受率、误接受率与其估计误差均不可估计。技术接受不等于正式正确。\n\n本轮没有可靠达到90%覆盖的证据。Full强制CTC且无未展开数字资格本身已限制Train最多5504/9989=55.10%、Validation643/1109=57.98%，再叠身份/ASD/同步守卫只会更低；因此Full是保守质量对照，不是追求高覆盖的默认替代。低CTC置信度可能来自LibriSpeech到sitcom域差异、噪声/重叠、非逐字文本、极短片段或局部错位，不能据此宣称真实音画不同步或视觉不可恢复。将来可在盲审后研究CTC是否应作为可选证据，本轮不事后取消门控。更严格的身份与时间验证可能降低技术接受，这不是已证实质量下降。应优先审查 v0_both_asd 的新增/保留样本及 full_v4 的同步拒绝，验证保守确认门控是否过严；不得据未审核的覆盖率选择正式特征。人审完成前不具备宣称新视觉质量优于 V0 或直接进入正式 MELD 下游重训练的条件。建议保留 V0 历史输入，V4 作为候选独立保存，先做身份/同步盲审，再研究身份模板扩充和 landmark 可复现存储。\n\n## 源码冻结与交付修复\n\n初始11个V4源码/测试在 signals 启动前独立冻结，原Git HEAD尚不包含这些新增文件。随后compute缺媒体分支变量遮蔽被修复，并补全池/媒体/CTC签名复核、可编码mask核验和聚合报告；这些后处理修复以独立source manifest记录，未更改原signals、身份/同步helper或选择规则。PREENCODE、COMPUTE、ENCODE、REPORT的实际源码哈希分开保存。FROZEN_TO_DELIVERY_SOURCE.patch可从交付源码反向恢复原11文件；PREENCODE_TO_DELIVERY_SOURCE.patch和COMPUTE_TO_DELIVERY_SOURCE.patch分别恢复后续独立执行快照，FROZEN_SOURCE_RECOVERY.json记录反向SHA逐文件一致和再正向恢复交付字节的实际验证。请在隔离副本应用恢复patch，不修改正在运行的源目录。\n\n## 可复现证据\n\n代码：meld_visual_v4/run.py、fusion.py、review.py、alignment.py、identity.py、ctc_run.py。运行入口依次为 --stage freeze/signals/compute/encode/report。严格来源核验复用 V3 collect_records，覆盖四个完整 shard receipt、原始媒体/输入签名/每个特征 NPZ。来源 roster SHA-256：`{locked['roster_sha256']}`。私有 receipts SHA：`{json.dumps(receipts,sort_keys=True)}`。完整 SOURCE/POLICY/模型和池哈希保存在私有 LOCKED_PROTOCOL.json；公开 manifest 由总报告整合。\n'''
    (output/'MELD_VISUAL_V4_REPORT.md').write_text(text)
    write_json(args.private/'PUBLIC_REPORT_RECEIPT.json',{'reports':{p.name:file_sha(p) for p in output.glob('*') if p.is_file() and p.name in ('VISUAL_ABLATION_COMPARISON.csv','SPEAKER_MATCHING_DIAGNOSTIC.csv','COVERAGE_AND_FAILURE_ANALYSIS.csv','HUMAN_REVIEW_MANIFEST.csv','MELD_VISUAL_V4_REPORT.md','ASD_IDENTITY_GUARD_DIAGNOSTIC.csv','EVIDENCE_CONTRIBUTION.csv','TRACK_SHOT_FAILURE_COUNTS.csv','VISUAL_FEATURE_ENCODING_AUDIT.csv','HISTORICAL_FAILURE_RECOVERY.csv','HISTORICAL_MASK_REFERENCE.csv','PAIRED_VISUAL_DECISIONS.csv','CONDITIONAL_RECOVERABILITY_BOUNDS.csv')},'test_accessed':False})
