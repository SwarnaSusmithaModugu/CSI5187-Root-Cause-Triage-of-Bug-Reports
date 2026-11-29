"""Read-only artifact audit. Never creates an approved canonical mapping."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from .shared import LABELS, load_gold, require_columns, save_json, sha256


def check_oof(path, gold):
    df = pd.read_csv(path, keep_default_na=False)
    require_columns(df, ["url", "project", "fold_id", "y_true", "prediction"], path)
    issues = []
    if df.url.duplicated().any(): issues.append("duplicate URLs")
    if set(df.url) != set(gold.url): issues.append("test cohort differs from gold")
    comp = df.merge(gold[["url", "project", "root_cause"]], on="url", how="left", suffixes=("", "_gold"))
    if comp.root_cause.isna().any(): issues.append("unknown URLs")
    if not (comp.project == comp.project_gold).all(): issues.append("project metadata disagreement")
    if not (comp.y_true == comp.root_cause).all(): issues.append("label disagreement")
    if df.groupby("project").fold_id.nunique().max() != 1: issues.append("group leakage across folds")
    if len(set(df.fold_id)) != 5: issues.append("not five folds")
    return df, issues


def run(args):
    gold = load_gold(args.gold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    observations = [f"# Read-only artifact audit (not source-code approval)", "", f"Gold file: `{args.gold}` SHA256 `{sha256(args.gold)}`", f"Gold: {len(gold)} reports, {gold.project.nunique()} projects, counts `{gold.root_cause.value_counts().to_dict()}`", ""]
    for name, path in [("hybrid", args.hybrid), ("setfit", args.setfit)]:
        if not path: continue
        df, issues = check_oof(path, gold)
        observations += [f"## {name}", f"- File: `{path}`, SHA256 `{sha256(path)}`", f"- Status: {'BLOCKED' if issues else 'DATA CHECK PASSED; CODE REVIEW STILL REQUIRED'}", f"- Issues: {issues or 'none found in saved rows'}", f"- Fold sizes: `{df.fold_id.value_counts().sort_index().to_dict()}`", ""]
        if not issues and name == "hybrid":
            candidate = df[["url", "project", "fold_id"]].rename(columns={"fold_id": "fold"}).sort_values("url")
            candidate.to_csv(out / "candidate_folds_UNVERIFIED.csv", index=False)
            observations.append("Candidate mapping saved as `candidate_folds_UNVERIFIED.csv`. Manually verify code/ordering before renaming to canonical_folds.csv.\n")
    if args.hybrid and args.setfit:
        left, _ = check_oof(args.hybrid, gold)
        right, _ = check_oof(args.setfit, gold)
        a = left.set_index("url").fold_id
        b = right.set_index("url").fold_id
        observations.append(f"Different numeric fold IDs across files: `{int((a.sort_index()!=b.sort_index()).sum())}` of {len(gold)} (numeric identifiers are meaningful only after checking project membership).\n")
    observations += ["## Manual source-code gates", "", "- [ ] Inspect approved proposal and copy original four RQs verbatim", "- [ ] Inspect hybrid `assemble`, `run`, feature schema and silent defaulting", "- [ ] Inspect actual masked lexicon provenance and source hash", "- [ ] Inspect RQ4 selector visibility before restoration", "- [ ] Inspect timestamps, comments, duplicate code/stack units, restoration training inputs", "- [ ] Inspect actual original experimental data/report provenance", "", "**This script is NOT a replacement for source-code audit.**"]
    (out / "DATA_AUDIT_PRELIMINARY.md").write_text("\n".join(observations) + "\n", encoding="utf-8")
    save_json(out / "input_hashes.json", {"gold": sha256(args.gold), **{n:sha256(p) for n,p in [("hybrid",args.hybrid),("setfit",args.setfit)] if p}})
    print(f"Wrote {out / 'DATA_AUDIT_PRELIMINARY.md'}; no experiments executed")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--gold", required=True)
    p.add_argument("--hybrid")
    p.add_argument("--setfit")
    p.add_argument("--out", default="results/final_10d/audit")
    run(p.parse_args())
if __name__ == "__main__": main()
