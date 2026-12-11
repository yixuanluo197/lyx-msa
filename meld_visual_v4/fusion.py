"""Identity-safe selection on one frozen YuNet/V3 standard-track pool.

All thresholds are historical frozen rules, not fitted on confirmation cases.
Cached mean SFace scores are an aggregate identity proxy, not the original
per-frame V0 identity-agreement test. No acceptance is a human accuracy label.
"""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np

METHODS = ('v0_fixed_pool', 'talknet', 'light_asd', 'v0_talknet', 'v0_light_asd',
           'v0_both_asd', 'full_v4')
POLICY = {
    'status': 'PENDING_HUMAN_REVIEW', 'splits': ['train', 'validation'],
    'pool': 'signed V3 final standard_tracks only; no new detection or track association',
    'fps': 25, 'sample_rate': 16000, 'decode_size': [768, 432],
    'identity_target': .45, 'identity_margin': .12, 'cross_shot_cosine': .5,
    'mouth_activity': 1.4, 'sync': .15, 'same_role_sync_margin': .08,
    'asd_mean': 0., 'asd_fraction': .5, 'asd_margin': .5,
    'both_asd_fraction': .6,
    'maximum_sync_lag_s': .24, 'minimum_sync_pairs': 4,
    'minimum_ctc_speech_fraction': .2,
    'minimum_ctc_word_coverage': .8,
    'exclude_unsupported_numeric_transcripts': True,
    'denseface_crop': '64x64 grayscale of existing observed bounding boxes; no new alignment landmarks',
    'denseface_maximum_observed_frames': 32,
    'template_expansion': 'only independently reviewed Train identities; none inferred from ASD',
    'rule_selection': 'predeclared before new confirmation signals; no threshold tuning',
    'full_requires_alignment': True,
}


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def pool_digest(tracks):
    """Bind frame geometry, identities, ASD evidence, and ordering as one pool."""
    return digest(tracks)


def identity(track, speaker, policy=POLICY):
    scores = track.get('identity_scores', {})
    if speaker not in scores:
        return False, 'MISSING_REVIEWED_ROLE_TEMPLATE', None, None
    target = float(scores[speaker])
    other = max((float(v) for k, v in scores.items() if k != speaker), default=-1.)
    margin = target-other
    if track.get('identity_conflict', False):
        return False, 'STRONG_IDENTITY_CONFLICT', target, margin
    if target < policy['identity_target'] or margin < policy['identity_margin']:
        return False, 'TARGET_IDENTITY_NOT_VERIFIED', target, margin
    return True, 'AGGREGATE_SFACE_TARGET_SUPPORTED', target, margin


def _asd_winner(block, tracks, model, fraction, policy):
    ranked = sorted((i for i in block if model in tracks[i].get('scores', {})),
                    key=lambda i: (-tracks[i]['scores'][model]['mean'], i))
    if not ranked:
        return None
    i = ranked[0]
    score = tracks[i]['scores'][model]
    if score['mean'] <= policy['asd_mean'] or score['active_fraction'] < fraction:
        return None
    if len(ranked)>1 and score['mean']-tracks[ranked[1]]['scores'][model]['mean'] < policy['asd_margin']:
        return None
    return i


def _cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a@b / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-12))


def select(tracks, speaker, signals, alignment=None, policy=POLICY):
    """Return all seven methods on exactly the same supplied track indices.

    Single ASD models and fusion require positive named identity evidence.
    Unknown-role ASD activity remains descriptive and cannot expand templates.
    Fusion acts on a selected, compatible track, never a union of utterance flags.
    """
    if len(signals) != len(tracks):
        raise ValueError('Every frozen track requires an explicit signal record')
    by_shot = defaultdict(list)
    for i,t in enumerate(tracks):
        by_shot[t['shot']].append(i)
    output = {m: {'indices': [], 'decisions': []} for m in METHODS}
    id_evidence = [identity(t, speaker, policy) for t in tracks]
    for shot, block in sorted(by_shot.items()):
        talk = _asd_winner(block, tracks, 'talknet', policy['asd_fraction'], policy)
        light = _asd_winner(block, tracks, 'light_asd', policy['asd_fraction'], policy)
        talk_both = _asd_winner(block, tracks, 'talknet', policy['both_asd_fraction'], policy)
        light_both = _asd_winner(block, tracks, 'light_asd', policy['both_asd_fraction'], policy)
        both = talk_both if talk_both is not None and talk_both == light_both else None
        v0 = [i for i in block if id_evidence[i][0] and signals[i].get('legacy_activity', 0)>=policy['mouth_activity']
              and signals[i].get('legacy_sync') is not None and signals[i]['legacy_sync']>=policy['sync']]
        v0.sort(key=lambda i: (-signals[i]['legacy_sync'], -id_evidence[i][2], i))
        if len(v0)>1 and signals[v0[0]]['legacy_sync']-signals[v0[1]]['legacy_sync'] < policy['same_role_sync_margin']:
            v0 = []
        base = v0[0] if v0 else None
        options = {
            'v0_fixed_pool': [base], 'talknet': [talk], 'light_asd': [light],
            'v0_talknet': [talk, base], 'v0_light_asd': [light, base],
            'v0_both_asd': [both, base], 'full_v4': [both, talk, light, base],
        }
        for method, candidates in options.items():
            chosen = None
            reason = 'NO_TRACK_WITH_REQUIRED_EVIDENCE'
            if not block:
                reason = 'NO_STABLE_TRACK'
            for i in dict.fromkeys(candidates):
                if i is None:
                    continue
                if not id_evidence[i][0]:
                    reason = id_evidence[i][1]
                    continue
                if method == 'full_v4':
                    if not alignment or not alignment.get('alignment_available', False):
                        reason = 'CTC_ALIGNMENT_UNAVAILABLE'
                        continue
                    if alignment.get('unsupported_number_present', False):
                        reason = 'CTC_UNSUPPORTED_NUMERIC_TRANSCRIPT'
                        continue
                    if alignment.get('word_coverage', 0) < policy['minimum_ctc_word_coverage']:
                        reason = 'CTC_ALIGNMENT_LOW_WORD_COVERAGE'
                        continue
                    signal = signals[i]
                    if signal.get('aligned_sync') is None or signal['aligned_sync'] < policy['sync']:
                        reason = 'SPEECH_GATED_SYNC_NOT_VERIFIED'
                        continue
                    if signal.get('ctc_speech_fraction', 0) < policy['minimum_ctc_speech_fraction']:
                        reason = 'INSUFFICIENT_ALIGNED_SPEECH_SUPPORT'
                        continue
                    # Require active-speaker support in addition to aligned motion.
                    if i not in (talk, light):
                        reason = 'NO_ASD_TARGET_SUPPORT'
                        continue
                chosen = i
                reason = 'TECHNICAL_IDENTITY_AND_SPEECH_SUPPORTED'
                break
            if chosen is not None:
                output[method]['indices'].append(chosen)
            output[method]['decisions'].append({'shot': int(shot), 'track': chosen, 'reason': reason})
    for method, result in output.items():
        indices = result['indices']
        if any(_cosine(tracks[i]['identity'], tracks[j]['identity']) < policy['cross_shot_cosine']
               for a,i in enumerate(indices) for j in indices[a+1:]):
            result['indices'] = []
            result['reason'] = 'CROSS_SHOT_IDENTITY_AMBIGUOUS'
        else:
            result['reason'] = ('TECHNICAL_IDENTITY_AND_SPEECH_SUPPORTED' if indices else
                                result['decisions'][-1]['reason'] if result['decisions'] else 'NO_STABLE_TRACK')
        result['accepted'] = bool(result['indices'])
    return output
