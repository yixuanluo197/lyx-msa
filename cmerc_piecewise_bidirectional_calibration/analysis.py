"""Aggregate Validation/Test comparisons and coefficient directions."""

from collections import defaultdict
import numpy as np

from cmerc_availability_aware_exploratory.analysis import score
from .protocol import STATUS, METRICS, COLUMNS, FEATURES


def coefficient_stability(fold_sets):
    groups=defaultdict(list)
    for dataset,seed,model,columns,folds in fold_sets:
        bias_name="alpha" if model.startswith("Piecewise") else "intercept"
        for row in folds:
            values=[row[bias_name],*row["coefficients"]]
            names=[bias_name,*[FEATURES[index] for index in columns]]
            for name,value in zip(names,values,strict=True):groups[dataset,model,name,seed].append(float(value))
    rows=[];across=defaultdict(list)
    for (dataset,model,feature,seed),values in sorted(groups.items()):
        values=np.asarray(values)
        row={"dataset":dataset,"model":model,"feature":feature,"seed":seed,"type":"within_seed_folds",
             "n_folds":len(values),"mean":float(values.mean()),"std":float(values.std(ddof=1)),
             "positive_fraction":float(np.mean(values>1e-8)),"negative_fraction":float(np.mean(values < -1e-8)),
             "near_zero_fraction":float(np.mean(np.abs(values)<=1e-8)),"status":STATUS}
        rows.append(row);across[dataset,model,feature].append(row)
    for (dataset,model,feature),group in sorted(across.items()):
        values=np.array([r["mean"] for r in group])
        rows.append({"dataset":dataset,"model":model,"feature":feature,"seed":"ALL","type":"across_seed_fold_means",
                     "n_seeds":len(values),"mean":float(values.mean()),"std":float(values.std(ddof=1)),
                     "positive_seeds":int((values>1e-8).sum()),"negative_seeds":int((values < -1e-8).sum()),
                     "positive_fraction":float(np.mean([r["positive_fraction"] for r in group])),
                     "negative_fraction":float(np.mean([r["negative_fraction"] for r in group])),"status":STATUS})
    return rows


def test_scores(dataset,seed,arrays,labels,direction_tolerance=1e-12):
    """Call only after all ten prediction exports have been sealed."""
    labels=np.asarray(labels)
    if labels.shape!=arrays["c0"].shape:raise ValueError("Post-seal Test labels must cover the complete prediction roster")
    known=(labels>=0)&(labels<({"IEMOCAP":6,"MELD":7}[dataset]))
    y=(arrays["clean_top1"]==labels).astype(int)
    active=arrays["available"]
    models={"E0":"c0","E1":"e1","Piecewise_Bias":"piecewise_bias","Logit_E2":"logit_e2","Piecewise_E2":"piecewise_e2"}
    rows=[];bins=[]
    for model,field in models.items():
        p=arrays[field]
        for scope,take in (("full_test",known),("active_subset",known&active)):
            row={"dataset":dataset,"seed":seed,"model":model,"scope":scope,"status":STATUS,
                 "n_canonical":len(labels),"n_evaluable":int(take.sum()),"n_unknown_labels":int((~known).sum()),
                 "n_active_canonical":int(active.sum()),"n_active_evaluable":int((known&active).sum())}
            for direction,flag in (("up",p-arrays["c0"]>direction_tolerance),("down",p-arrays["c0"] < -direction_tolerance),
                                   ("unchanged",np.abs(p-arrays["c0"])<=direction_tolerance)):
                row[direction+"_fraction_full_canonical"]=float(flag.mean())
                row[direction+"_fraction_active"]=float(flag[active].mean()) if active.any() else None
            if not take.any():
                row.update(execution_status="EMPTY_SUBSET",**dict.fromkeys(METRICS));rows.append(row);continue
            values=score(y[take],p[take]);row.update(execution_status="OK",**values)
            for reference,other in models.items():
                compared=score(y[take],arrays[other][take])
                for metric in METRICS:
                    row[f"delta_{metric}_vs_{reference}"]=values[metric]-compared[metric] if values[metric] is not None and compared[metric] is not None else None
            rows.append(row)
        membership=np.searchsorted(np.linspace(0,1,16)[1:],p[known],side="left")
        for bin_index in range(15):
            take=membership==bin_index
            bins.append({"dataset":dataset,"seed":seed,"model":model,"bin":bin_index,"n":int(take.sum()),
                         "sum_confidence":float(p[known][take].sum()),"sum_correct":int(y[known][take].sum()),"status":STATUS})
    return rows,bins


def summarize_test(rows):
    groups=defaultdict(list)
    for row in rows:groups[row["dataset"],row["model"],row["scope"]].append(row)
    result=[]
    for (dataset,model,scope),group in sorted(groups.items()):
        valid=[r for r in group if r["execution_status"]=="OK"]
        row={"dataset":dataset,"model":model,"scope":scope,"n_seeds":len(valid),"status":STATUS,
             **{name:group[0][name] for name in ("n_canonical","n_evaluable","n_unknown_labels","n_active_canonical","n_active_evaluable")}}
        fields=[*METRICS,*[name for name in group[0] if name.startswith("delta_") or name.endswith("_fraction_full_canonical") or name.endswith("_fraction_active")]]
        for field in fields:
            values=[r[field] for r in valid if r.get(field) is not None]
            row[field+"_mean"]=float(np.mean(values)) if values else None
            row[field+"_std"]=float(np.std(values,ddof=1)) if len(values)>1 else None
        for reference in ("E0","E1","Piecewise_Bias","Logit_E2"):
            for metric in ("brier","nll"):
                row[f"{metric}_improved_seeds_vs_{reference}"]=sum(r.get(f"delta_{metric}_vs_{reference}",0)<0 for r in valid)
        result.append(row)
    return result
