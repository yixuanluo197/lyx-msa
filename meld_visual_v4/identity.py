"""Frozen SFace identity evidence; human-reviewed Train expansion gate."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

ROLES = ('Chandler', 'Joey', 'Monica', 'Phoebe', 'Rachel', 'Ross')

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def audit_templates(path):
    """Return only aggregate geometry, never identity vectors."""
    with np.load(path,allow_pickle=False) as data:
        arrays={role:np.asarray(data[role],dtype=np.float64) for role in data.files}
    if set(arrays)!=set(ROLES):raise ValueError('Expected exactly the historical six role templates')
    normalized={}
    rows=[]
    for role,x in arrays.items():
        if x.ndim!=2 or x.shape[1]!=128 or not np.isfinite(x).all() or len(x)<1:raise ValueError('Invalid SFace template')
        n=np.linalg.norm(x,axis=1)
        if np.any(n<1e-8):raise ValueError('Zero identity template')
        y=x/n[:,None];normalized[role]=y
        within=y@y.T;off=within[~np.eye(len(y),dtype=bool)]
        rows.append({'role':role,'prototypes':len(y),'dimension':128,'norm_min':float(n.min()),'norm_max':float(n.max()),
                     'within_role_cosine_mean':float(off.mean()) if len(off) else None,
                     'within_role_cosine_min':float(off.min()) if len(off) else None})
    pairs=[]
    for i,a in enumerate(ROLES):
        for b in ROLES[i+1:]:
            c=normalized[a]@normalized[b].T
            pairs.append({'role_a':a,'role_b':b,'cross_cosine_max':float(c.max()),'cross_cosine_mean':float(c.mean())})
    return {'template_sha256':sha256(path),'roles':rows,'cross_role_pairs':pairs,
            'identity_accuracy_estimated':False,'human_review_status':'PENDING_HUMAN_REVIEW'}


def score_identity(identity_scores, canonical_role, *, minimum_target=.45, minimum_margin=.12):
    """No template means no positive identity claim, regardless of ASD activity."""
    scores={str(k):float(v) for k,v in identity_scores.items()}
    if not all(np.isfinite(v) and -1.00001<=v<=1.00001 for v in scores.values()):raise ValueError('Invalid identity cosine')
    if canonical_role not in scores:
        return {'identity_supported':False,'reason':'NO_REVIEWED_OR_FROZEN_ROLE_TEMPLATE',
                'target_similarity':None,'second_similarity':None,'target_margin':None,'nearest_role':max(scores,key=scores.get) if scores else None}
    second=max((v for k,v in scores.items() if k!=canonical_role),default=-1.)
    target=scores[canonical_role];margin=target-second
    supported=target>=minimum_target and margin>=minimum_margin
    return {'identity_supported':bool(supported),'reason':'TARGET_AND_MARGIN_SUPPORTED' if supported else 'IDENTITY_AMBIGUOUS_OR_CONFLICT',
            'target_similarity':target,'second_similarity':second,'target_margin':margin,'nearest_role':max(scores,key=scores.get),
            'minimum_target':minimum_target,'minimum_margin':minimum_margin,'human_correctness_claim':False}


def approved_expansion_candidates(records, *, minimum_dialogues=2):
    """Require two distinct human reviewers and two Train Dialogues per identity.

    Empty/automatic reviews cannot be promoted. This returns source references
    only; callers separately authenticate and append embeddings in a NEW file.
    """
    eligible=defaultdict(list);rejected=Counter()
    for row in records:
        reviews=row.get('reviews',[])
        valid=[r for r in reviews if r.get('reviewer_type')=='human' and r.get('reviewer_id') and
               r.get('identity_correct') is True and r.get('target_speaking') is True and r.get('track_stable') is True]
        if row.get('split')!='train':rejected['NOT_TRAIN']+=1;continue
        if len({r['reviewer_id'] for r in valid})<2:rejected['TWO_INDEPENDENT_HUMAN_PASSES_MISSING']+=1;continue
        if not row.get('media_sha256') or not row.get('role') or not row.get('source_key'):rejected['SOURCE_PROVENANCE_MISSING']+=1;continue
        eligible[row['role']].append(row)
    approved={}
    for role,rs in eligible.items():
        if len({str(r.get('dialogue_id')) for r in rs})>=minimum_dialogues and len({r['media_sha256'] for r in rs})>=minimum_dialogues:
            approved[role]=rs
        else:rejected['INSUFFICIENT_DISTINCT_TRAIN_DIALOGUES']+=len(rs)
    return approved,dict(rejected)
