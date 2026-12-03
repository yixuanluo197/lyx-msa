"""Released supervised objectives on the independent Canonical label mask."""
import torch
from torch.nn import functional as F

IEM_CLASS_PRIORS = (.086747, .144406, .227883, .160585, .127711, .252668)


def classification_loss(logits, labels, label_mask, dataset):
    if logits.shape[:2] != labels.shape or label_mask.shape != labels.shape or label_mask.dtype != torch.bool:
        raise ValueError("Invalid supervised shapes or mask")
    count = {"IEMOCAP": 6, "MELD": 7}[dataset]
    if logits.shape[-1] != count:
        raise ValueError("Classification head does not match Canonical labels")
    scores = logits[label_mask]
    target = labels[label_mask]
    if not len(target):
        return scores.sum()
    logp = F.log_softmax(scores, dim=-1)
    if dataset == "IEMOCAP":
        weights = logits.new_tensor(IEM_CLASS_PRIORS).reciprocal()
        return F.nll_loss(logp, target, weight=weights)
    # Released code applies the factor to log-p and averages all class columns.
    target_hot = F.one_hot(target, num_classes=count).to(dtype=logp.dtype)
    return -((1-target_hot*logp).pow(2.5)*logp).mean()
