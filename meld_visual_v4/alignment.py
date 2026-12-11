"""Shot-bounded audio/mouth synchronization and frozen CTC timestamp helpers."""
import math
import re
import unicodedata
import numpy as np


def mouth_motion(gray_frames, times_s, shot_ids=None):
    """Preserve lower-minus-upper-face motion; normalize observation time gaps.

    The historical 8Hz implementation only compares adjacent frames. Cached
    V3 observations can be sparse, so rates are expressed per second and never
    bridge shots or gaps over 0.30 seconds. These are motion proxies, not speech
    or identity truth. Expected input is fixed-box gray64 crops.
    """
    x=np.asarray(gray_frames);t=np.asarray(times_s,dtype=float)
    if x.shape!=(len(t),64,64) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid fixed-box crop series')
    shots=np.zeros(len(t),dtype=int) if shot_ids is None else np.asarray(shot_ids)
    if shots.shape!=t.shape:raise ValueError('Shot array shape mismatch')
    out_t=[];out_v=[];out_s=[]
    for i in range(1,len(t)):
        dt=t[i]-t[i-1]
        if shots[i]!=shots[i-1] or dt>.30:continue
        difference=np.abs(x[i].astype(np.float64)-x[i-1].astype(np.float64))
        lower=float(difference[36:55,21:43].mean());upper=float(difference[20:34,21:43].mean())
        out_t.append(t[i]);out_v.append(max(0.,lower-.55*upper)/dt);out_s.append(shots[i])
    return np.asarray(out_t),np.asarray(out_v),np.asarray(out_s)


def lagged_sync(times_s, motion, audio_envelope, shot_ids=None, *, audio_times_s=None,
                audio_rate_hz=25., maximum_lag_s=.24, lag_step_s=.04,
                minimum_pairs=8, minimum_correlation=.15, minimum_variation=1e-4,
                silence_relative=.05, lag_penalty_per_s=.32, speech_intervals_s=None):
    """Select lag on one temporal half, verify on the other, retain threshold.

    Splits are contiguous early/late observations within each shot. The result
    reports both lagged and zero-lag correlations. No max-lag search alone can
    create a technical acceptance. Audio silence and no-motion are rejected;
    windows never cross a shot's observed time range.
    """
    t=np.asarray(times_s,dtype=float);m=np.asarray(motion,dtype=float);a=np.asarray(audio_envelope,dtype=float)
    at=np.arange(len(a),dtype=float)/audio_rate_hz if audio_times_s is None else np.asarray(audio_times_s,dtype=float)
    shots=np.zeros(len(t),dtype=int) if shot_ids is None else np.asarray(shot_ids)
    if t.ndim!=1 or m.shape!=t.shape or shots.shape!=t.shape or a.ndim!=1 or at.shape!=a.shape:raise ValueError('Signal shape mismatch')
    if not all(np.isfinite(x).all() for x in (t,m,a,at)) or np.any(np.diff(t)<=0) or np.any(np.diff(at)<=0) or np.any(a<0):raise ValueError('Invalid signal values or timing')
    empty={'sync_supported':False,'reason':'INSUFFICIENT_SYNC_SUPPORT','selected_lag_s':None,
           'aligned_correlation':None,'zero_lag_correlation':None,'heldout_correlation':None,
           'valid_pairs':0,'active_pairs':0,'silence_fraction':1.,'minimum_correlation':minimum_correlation,
           'threshold_lowered':False,'lag_selection':'early_half_choose_late_half_confirm'}
    if len(a)<2 or len(t)<minimum_pairs:return empty
    if np.std(m)<=minimum_variation:return {**empty,'reason':'NO_VARIABLE_MOUTH_SIGNAL'}
    if np.max(a)<1e-4:return {**empty,'reason':'SILENT_AUDIO'}
    silence=max(1e-4,float(np.quantile(a,.95))*silence_relative)
    ranges={s:(float(t[shots==s].min()),float(t[shots==s].max())) for s in np.unique(shots)}
    lags=np.arange(-maximum_lag_s,maximum_lag_s+lag_step_s/2,lag_step_s)
    if not np.any(np.isclose(lags,0)):lags=np.append(lags,0.)
    def measure(lag):
        shifted=t+lag;keep=(shifted>=at[0])&(shifted<=at[-1])
        for s,(lo,hi) in ranges.items():keep&=(shots!=s)|((shifted>=lo)&(shifted<=hi))
        if speech_intervals_s is not None:
            in_speech=np.zeros(len(t),dtype=bool)
            for lo,hi in speech_intervals_s:in_speech|=(shifted>=lo)&(shifted<=hi)
            keep&=in_speech
        sampled=np.interp(shifted,at,a)
        ids=np.flatnonzero(keep)
        active=int(np.sum(sampled[keep]>=silence))
        if len(ids)<minimum_pairs or active<minimum_pairs//2:return None
        split=len(ids)//2;early=ids[:split];late=ids[split:]
        log=np.log(np.maximum(sampled,1e-4))
        def corr(ii):
            return float(np.corrcoef(log[ii],m[ii])[0,1]) if len(ii)>=3 and np.std(log[ii])>minimum_variation and np.std(m[ii])>minimum_variation else None
        full,train,test=corr(ids),corr(early),corr(late)
        if any(v is None or not math.isfinite(v) for v in (full,train,test)):return None
        return {'lag':float(lag),'correlation':full,'early':train,'late':test,'pairs':len(ids),'active':active,
                'silence_fraction':float(np.mean(sampled[keep]<silence)),'criterion':train-abs(lag)*lag_penalty_per_s}
    records=[r for lag in lags if (r:=measure(float(lag))) is not None]
    zero=measure(0.)
    if not records:return empty
    best=max(records,key=lambda r:(r['criterion'],-abs(r['lag'])))
    penalized=best['correlation']-abs(best['lag'])*lag_penalty_per_s
    supported=penalized>=minimum_correlation and best['late']>=minimum_correlation
    return {**empty,'sync_supported':bool(supported),'reason':'SHOT_AND_HELDOUT_SYNC_SUPPORTED' if supported else 'LAG_NOT_CONFIRMED',
            'selected_lag_s':best['lag'],'aligned_correlation':best['correlation'],'penalized_correlation':penalized,
            'zero_lag_correlation':zero['correlation'] if zero else None,'heldout_correlation':best['late'],
            'valid_pairs':best['pairs'],'active_pairs':best['active'],'silence_fraction':best['silence_fraction'],
            'evaluated_lags':len(records)}


def normalize_transcript(text):
    text=unicodedata.normalize('NFKD',str(text).replace('’', "'").replace('‘', "'")).encode('ascii','ignore').decode().upper()
    text=re.sub(r'\[[^\]]*\]|\([^)]*\)',' ',text)
    return re.sub(r'\s+',' ',re.sub("[^A-Z' ]",' ',text)).strip()


def ctc_force_align(log_probs, tokens, blank=0):
    """Standard monotone CTC Viterbi; no external ctc-segmentation dependency."""
    lp=np.asarray(log_probs,dtype=np.float64);tokens=list(map(int,tokens))
    if lp.ndim!=2 or len(lp)==0 or not np.isfinite(lp).all() or any(x<0 or x>=lp.shape[1] for x in tokens):raise ValueError('Invalid CTC emissions/tokens')
    if not tokens:return {'available':False,'reason':'EMPTY_REFERENCE'}
    states=np.full(2*len(tokens)+1,blank,dtype=int);states[1::2]=tokens
    previous=np.full(len(states),-np.inf);previous[0]=lp[0,blank];previous[1]=lp[0,tokens[0]]
    trace=np.zeros((len(lp),len(states)),dtype=np.uint8)
    skip=(states!=blank)&(states!=np.roll(states,2));skip[:2]=False
    for frame in range(1,len(lp)):
        options=np.stack((previous,np.r_[-np.inf,previous[:-1]],np.r_[[-np.inf]*2,previous[:-2]]))
        options[2,~skip]=-np.inf;choice=np.argmax(options,axis=0);trace[frame]=choice
        previous=options[choice,np.arange(len(states))]+lp[frame,states]
    state=len(states)-1 if previous[-1]>=previous[-2] else len(states)-2
    if not np.isfinite(previous[state]):return {'available':False,'reason':'REFERENCE_LONGER_THAN_CTC_PATH'}
    path=[]
    for frame in range(len(lp)-1,-1,-1):
        path.append(state);state-=int(trace[frame,state])
    path=np.asarray(path[::-1]);segments=[]
    for i,token in enumerate(tokens):
        frames=np.flatnonzero(path==2*i+1)
        if not len(frames):return {'available':False,'reason':'INCOMPLETE_CTC_PATH'}
        segments.append({'token_index':i,'token':token,'start_frame':int(frames[0]),'stop_frame':int(frames[-1]+1),
                         'mean_log_probability':float(lp[frames,token].mean())})
    return {'available':True,'reason':'MONOTONE_CTC_PATH','segments':segments,
            'mean_token_log_probability':float(np.mean([s['mean_log_probability'] for s in segments]))}
