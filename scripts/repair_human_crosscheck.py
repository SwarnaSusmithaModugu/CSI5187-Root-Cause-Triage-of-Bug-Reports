"""Aggregate existing human category judgments against frozen gold labels."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"concurrency", "memory", "semantic"}


def crosscheck(inputs, annotations, draws=2000):
    if not inputs.url.is_unique or not annotations.url.is_unique:
        raise ValueError("Inputs and annotations must have unique URLs")
    frame = annotations[["url", "inferred_category"]].merge(
        inputs[["url", "project", "label", "kw_present"]],
        on="url", how="left", validate="one_to_one", indicator=True,
    )
    if not frame["_merge"].eq("both").all() or frame.project.eq("").any():
        raise ValueError("Annotations do not all match reports with projects")
    frame["inferred_category"] = frame.inferred_category.str.strip().str.lower()
    if not frame.inferred_category.isin(LABELS | {"none", ""}).all():
        raise ValueError("Unknown human category")
    if not frame.label.isin(LABELS).all() or not frame.kw_present.isin(["0", "1"]).all():
        raise ValueError("Invalid gold label or keyword diagnostic")
    frame["valid"] = frame.inferred_category.isin(LABELS)
    frame["agree"] = frame.valid & frame.inferred_category.eq(frame.label)
    rng = np.random.default_rng(42)
    rows = []
    for keyword, group in frame.groupby("kw_present", sort=True):
        projects = group.groupby("project").agg(
            n=("url", "size"), valid=("valid", "sum"), agree=("agree", "sum")
        )
        sampled = rng.integers(0, len(projects), size=(draws, len(projects)))
        n = projects.n.to_numpy()[sampled].sum(axis=1)
        valid = projects.valid.to_numpy()[sampled].sum(axis=1)
        agree = projects.agree.to_numpy()[sampled].sum(axis=1)
        all_interval = np.percentile(agree / n, [2.5, 97.5])
        valid_ratios = agree[valid > 0] / valid[valid > 0]
        valid_interval = np.percentile(valid_ratios, [2.5, 97.5]) if len(valid_ratios) else [None, None]
        rows.append({
            "kw_present": keyword, "n": len(group), "projects": len(projects),
            "valid": int(group.valid.sum()), "agree": int(group.agree.sum()),
            "agreement_all": float(group.agree.mean()),
            "agreement_all_ci_low": all_interval[0], "agreement_all_ci_high": all_interval[1],
            "agreement_valid": float(group.agree.sum() / group.valid.sum()) if group.valid.any() else None,
            "agreement_valid_ci_low": valid_interval[0], "agreement_valid_ci_high": valid_interval[1],
        })
    counts = frame.groupby(["kw_present", "label", "inferred_category"], dropna=False).size().reset_index(name="n")
    return pd.DataFrame(rows), counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = pd.read_csv(args.inputs, dtype=str, keep_default_na=False)
    annotations = pd.read_csv(args.annotations, dtype=str, keep_default_na=False)
    if len(inputs) != 369 or len(annotations) != 201:
        raise ValueError("Expected 369 repair inputs and 201 existing annotations")
    summary, counts = crosscheck(inputs, annotations)
    args.out.mkdir(parents=True, exist_ok=False)
    summary.to_csv(args.out / "summary.csv", index=False, mode="x")
    counts.to_csv(args.out / "class_counts.csv", index=False, mode="x")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "seed": 42, "cluster_bootstrap_draws": 2000,
        "input_sha256": sha(args.inputs), "annotation_sha256": sha(args.annotations),
        "script_sha256": sha(Path(__file__)), "n_annotations": len(annotations),
        "interpretation": "Human saw report text; this is not independent fix-based validation.",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
