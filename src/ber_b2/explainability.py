"""SHAP and grouped permutation importance with SA_Code-cluster uncertainty."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .utils import safe_to_csv

SHAP_EXPLAINER_SETTINGS={"algorithm":"TreeExplainer","feature_perturbation":"tree_path_dependent","model_output":"raw"}

def compute_shap_values(model,X:pd.DataFrame)->np.ndarray:
    import shap
    explainer=shap.TreeExplainer(model,feature_perturbation="tree_path_dependent",model_output="raw")
    values=explainer.shap_values(X)
    if isinstance(values,list): values=values[-1]
    values=np.asarray(values)
    if values.ndim==3: values=values[:,:,-1]
    if values.shape!=(len(X),X.shape[1]): raise RuntimeError(f"Unexpected SHAP shape {values.shape}")
    return values

def _source_column_map(feature_names,encoded_to_source):
    out={}
    for i,name in enumerate(feature_names): out.setdefault(encoded_to_source.get(name,name),[]).append(i)
    return out

def aggregate_encoded_importance(shap_values:np.ndarray,feature_names:list[str],encoded_to_source:dict[str,str])->tuple[pd.DataFrame,pd.DataFrame]:
    """Aggregate signed encoded contributions before taking absolute values.

    Summing absolute dummy-level SHAP values rewards high-cardinality variables.
    The corrected grouped measure first sums signed contributions from all encoded
    levels of a source feature for each row, then computes mean absolute magnitude.
    """
    values=np.asarray(shap_values,dtype=float)
    encoded=pd.DataFrame({"encoded_feature":feature_names,"mean_abs_shap":np.abs(values).mean(axis=0)})
    encoded["feature_group"]=encoded.encoded_feature.map(encoded_to_source).fillna(encoded.encoded_feature)
    rows=[]
    for source,idx in _source_column_map(feature_names,encoded_to_source).items():
        grouped_contribution=values[:,idx].sum(axis=1)
        rows.append({"feature_group":source,"mean_abs_shap":float(np.abs(grouped_contribution).mean()),"mean_signed_shap":float(grouped_contribution.mean()),"n_encoded_columns":len(idx)})
    grouped=pd.DataFrame(rows).sort_values("mean_abs_shap",ascending=False)
    total=float(grouped.mean_abs_shap.sum()); grouped["normalised_mean_abs_shap"]=grouped.mean_abs_shap/max(total,1e-15)
    return encoded.sort_values("mean_abs_shap",ascending=False),grouped

def cluster_bootstrap_shap(shap_values,feature_names,groups,encoded_to_source,*,n_boot=500,random_state=42,output_dir=None):
    rng=np.random.default_rng(random_state); groups=pd.Series(groups).reset_index(drop=True).astype(str); unique=groups.unique(); values=np.asarray(shap_values,dtype=float); mapping=_source_column_map(feature_names,encoded_to_source); source_names=list(mapping); grouped_matrix=np.column_stack([values[:,mapping[s]].sum(axis=1) for s in source_names]); arr=groups.to_numpy(); rows=[]
    for b in range(int(n_boot)):
        sampled=rng.choice(unique,size=len(unique),replace=True); positions=np.concatenate([np.flatnonzero(arr==g) for g in sampled]); importance=np.abs(grouped_matrix[positions]).mean(axis=0); total=max(float(importance.sum()),1e-15)
        part=pd.DataFrame({"feature_group":source_names,"value":importance,"normalised_value":importance/total}); part["bootstrap_id"]=b+1; part["rank"]=part.value.rank(ascending=False,method="min"); rows.append(part)
        if (b+1)%max(1,n_boot//10)==0: print(f"SHAP cluster bootstrap {b+1}/{n_boot}")
    long=pd.concat(rows,ignore_index=True); summary=long.groupby("feature_group").agg(mean_abs_shap=("value","mean"),sd_abs_shap=("value","std"),q025_abs_shap=("value",lambda x:x.quantile(.025)),q975_abs_shap=("value",lambda x:x.quantile(.975)),mean_normalised_importance=("normalised_value","mean"),median_rank=("rank","median"),top10_frequency=("rank",lambda x:float((x<=10).mean()))).reset_index().sort_values(["median_rank","mean_abs_shap"],ascending=[True,False])
    if output_dir is not None:
        out=Path(output_dir); safe_to_csv(long,out/"xgboost_shap_bootstrap_long.csv"); safe_to_csv(summary,out/"xgboost_shap_bootstrap_summary.csv")
    return summary

def grouped_permutation_importance(model,X:pd.DataFrame,y,encoded_to_source,*,n_repeats=10,random_state=42)->pd.DataFrame:
    """Permute all encoded columns from a source feature together."""
    rng=np.random.default_rng(random_state); y=np.asarray(y,dtype=int); baseline_prob=np.asarray(model.predict_proba(X)[:,1],dtype=float); base_pos=average_precision_score(y,baseline_prob); base_neg=average_precision_score(1-y,1-baseline_prob); base=(base_pos+base_neg)/2; mapping=_source_column_map(list(X.columns),encoded_to_source); rows=[]
    for source,idx in mapping.items():
        drops=[]
        for _ in range(int(n_repeats)):
            perm=rng.permutation(len(X)); Xp=X.copy(); Xp.iloc[:,idx]=X.iloc[perm,idx].to_numpy(); prob=np.asarray(model.predict_proba(Xp)[:,1],dtype=float); score=(average_precision_score(y,prob)+average_precision_score(1-y,1-prob))/2; drops.append(base-score)
        rows.append({"feature_group":source,"baseline_macro_pr_auc":base,"mean_macro_pr_auc_drop":float(np.mean(drops)),"sd_macro_pr_auc_drop":float(np.std(drops,ddof=1)) if len(drops)>1 else 0.0,"q025_drop":float(np.quantile(drops,.025)),"q975_drop":float(np.quantile(drops,.975)),"n_repeats":int(n_repeats),"n_encoded_columns":len(idx)})
    return pd.DataFrame(rows).sort_values("mean_macro_pr_auc_drop",ascending=False)

def select_complete_group_sample(df:pd.DataFrame,*,group_col="SA_Code",max_rows=20000,county_col="__county",target_col="below_B2",random_state=42):
    if group_col not in df: raise ValueError(f"{group_col!r} is required")
    work=df.copy(); work[group_col]=work[group_col].astype("string").str.strip().replace("",pd.NA); work=work.dropna(subset=[group_col]).copy()
    if work.empty: raise ValueError("No non-missing SA_Code groups are available")
    county_source=county_col if county_col in work else ("CountyName" if "CountyName" in work else None); rows=[]
    for group,part in work.groupby(group_col,sort=False):
        county="UNKNOWN_COUNTY" if county_source is None else (str(part[county_source].astype("string").dropna().mode().iloc[0]) if not part[county_source].astype("string").dropna().empty else "UNKNOWN_COUNTY")
        vals=pd.to_numeric(part[target_col],errors="coerce").dropna() if target_col in part else pd.Series(dtype=float); target=int(vals.mean()>=.5) if not vals.empty else -1
        rows.append({group_col:str(group),"n_rows":len(part),"county_stratum":county,"target_majority_stratum":target})
    clusters=pd.DataFrame(rows); clusters["stratum"]=clusters.county_stratum.astype(str)+"|"+clusters.target_majority_stratum.astype(str); total=int(clusters.n_rows.sum())
    if total<=max_rows:
        clusters["selected"]=True; clusters["selection_order"]=np.arange(1,len(clusters)+1); return work,clusters
    rng=np.random.default_rng(random_state); clusters["random_key"]=rng.random(len(clusters)); selected=[]; selected_set=set()
    for _,part in clusters.groupby("stratum",sort=True):
        quota=max(1,int(round(max_rows*part.n_rows.sum()/total))); running=0
        for row in part.sort_values("random_key").itertuples(index=False):
            if running>=quota and selected: break
            g=str(getattr(row,group_col)); selected.append(g); selected_set.add(g); running+=int(row.n_rows)
    selected_rows=int(clusters.loc[clusters[group_col].isin(selected_set),"n_rows"].sum())
    for row in clusters.loc[~clusters[group_col].isin(selected_set)].sort_values("random_key").itertuples(index=False):
        if selected_rows>=max_rows: break
        g=str(getattr(row,group_col)); selected.append(g); selected_set.add(g); selected_rows+=int(row.n_rows)
    order={g:i+1 for i,g in enumerate(selected)}; clusters["selected"]=clusters[group_col].isin(selected_set); clusters["selection_order"]=clusters[group_col].map(order); sample=work.loc[work[group_col].astype(str).isin(selected_set)].copy()
    original=work.groupby(group_col).size(); observed=sample.groupby(group_col).size(); incomplete=[g for g,n in observed.items() if int(n)!=int(original[g])]
    if incomplete: raise RuntimeError(f"Incomplete clusters: {incomplete[:10]}")
    return sample,clusters.sort_values(["selected","selection_order"],ascending=[False,True])
