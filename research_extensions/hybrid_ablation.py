"""Faithful structural ablation adapter around the repository's ORIGINAL hybrid.

Run only after provenance audit. Imports existing src.rq3_hybrid.assemble and
make_pipe rather than rewriting its feature or classifier pipeline.

No original files or archived results are modified.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from .shared import LABELS, SEED, load_gold, load_canonical_folds, require_columns, save_json, sha256


def run(args):
    # The entry point must be run from the actual original repo root.
    from src.rq3_hybrid import assemble, make_pipe
    from src.masking import load_selection_keywords
    df=load_canonical_folds(args.folds,load_gold(args.gold))
    require_columns(df,["has_stack","has_code","comments_model","n_comments_prefix"],args.gold)
    for col in ("has_stack","has_code","n_comments_prefix"):
        df[col]=pd.to_numeric(df[col],errors="raise")
        if df[col].isna().any():raise ValueError(f"Missing real numeric values for {col}")
    regex=None
    if args.masked:
        # Must use the exact original selection lexicon; do not infer from gold.
        _,regex=load_selection_keywords()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    saved=[]; metrics=[]
    for variant in ["reduced","corrected"]:
        wrapped=df.copy()
        wrapped["has_stack"]=(np.zeros(len(wrapped)) if variant=="reduced" else wrapped["has_stack"].to_numpy())
        wrapped["has_code"]=(np.zeros(len(wrapped)) if variant=="reduced" else wrapped["has_code"].to_numpy())
        # Preserve original assemble + original preprocessing + keyword variables.
        features, numeric=assemble(wrapped,regex,args.masked)
        for fold in sorted(wrapped.fold.unique()):
            train=np.flatnonzero(wrapped.fold.to_numpy()!=fold)
            test=np.flatnonzero(wrapped.fold.to_numpy()==fold)
            if set(wrapped.project.iloc[train]) & set(wrapped.project.iloc[test]):raise AssertionError("project leakage")
            search=GridSearchCV(make_pipe(numeric),{"clf__C":[0.25,0.5,1,2]},cv=StratifiedGroupKFold(4,shuffle=True,random_state=SEED),scoring="f1_macro",n_jobs=args.jobs)
            search.fit(features.iloc[train],wrapped.root_cause.iloc[train].to_numpy(),groups=wrapped.project.iloc[train].to_numpy())
            pred=search.predict(features.iloc[test])
            for idx,yhat in zip(test,pred):
                row=wrapped.iloc[idx]
                saved.append({"url":row.url,"project":row.project,"fold":int(fold),"y_true":row.root_cause,"prediction":yhat,"model":f"hybrid_{variant}","setting":"masked" if args.masked else "normal","best_C":search.best_params_["clf__C"],"source_hash":sha256(args.gold),"split_hash":sha256(args.folds),"run_id":f"structural_{variant}_{'masked' if args.masked else 'normal'}"})
        group=[r for r in saved if r["model"]==f"hybrid_{variant}"]
        score=f1_score([r["y_true"] for r in group],[r["prediction"] for r in group],labels=LABELS,average="macro",zero_division=0)
        metrics.append({"variant":variant,"macro_f1":score,"n":len(group)})
        print(variant,score,flush=True)
    pd.DataFrame(saved).to_csv(out/f"hybrid_structural_{'masked' if args.masked else 'normal'}_oof.csv",index=False)
    save_json(out/f"hybrid_structural_{'masked' if args.masked else 'normal'}_manifest.json",{"dataset_sha256":sha256(args.gold),"folds_sha256":sha256(args.folds),"reused_repo_functions":["src.rq3_hybrid.assemble","src.rq3_hybrid.make_pipe"],"variants":"numeric structural columns forced zero vs real (all else equal)","seed":SEED,"outer_folds":5,"inner_folds":4,"C_grid":[0.25,0.5,1,2],"masked":args.masked,"metrics":metrics,"caveat":"does not automatically establish equivalence to archived 0.770 run; compare full code and original splits"})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gold",required=True);p.add_argument("--folds",required=True)
    p.add_argument("--out",default="results/final_10d/rq3/hybrid_ablation")
    p.add_argument("--masked",action="store_true");p.add_argument("--jobs",type=int,default=-1)
    run(p.parse_args())
if __name__=="__main__":main()
