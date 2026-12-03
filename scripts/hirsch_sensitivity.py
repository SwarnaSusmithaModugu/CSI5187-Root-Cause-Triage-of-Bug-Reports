"""Evaluate saved cleaned-baseline predictions with frozen URL exclusions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.contamination_sensitivity import EXCLUSIONS
from src.hirsch_cleaned_adaptation import GOLD, LABELS, digest, frozen_hashes, metrics

EXCLUSION_SHA256 = "b3063ac06900dcb9d76dec8275329a06e5a71ec72417af338ad8b6a573f0a8d5"


def validate(predictions, gold, protocol):
    if predictions.duplicated(["split_id", "url"]).any():
        raise ValueError("Repeated URL within a split")
    aligned = predictions.merge(
        gold[["url", "project", "root_cause"]],
        on=["url", "project"], validate="many_to_one",
    )
    if len(aligned) != len(predictions) or not aligned.y_true.eq(aligned.root_cause).all():
        raise ValueError("Predictions do not align with frozen gold")
    if not aligned.prediction.isin(LABELS).all():
        raise ValueError("Unexpected baseline prediction")
    expected = 100 if protocol == "random100" else 5
    if aligned.split_id.nunique() != expected:
        raise ValueError("Incomplete split count")
    if protocol == "grouped" and (len(aligned) != 369 or not aligned.url.is_unique):
        raise ValueError("Grouped OOF predictions are not unique and complete")
    return aligned


def grouped_intervals(data, *, n_boot=2000, seed=42):
    projects = sorted(data.project.unique())
    groups = {project: data[data.project.eq(project)] for project in projects}
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        sample = pd.concat([groups[projects[i]] for i in rng.integers(len(projects), size=len(projects))])
        samples.append(metrics(sample.y_true, sample.prediction))
    result = pd.DataFrame(samples)
    return {metric: [float(result[metric].quantile(0.025)), float(result[metric].quantile(0.975))]
            for metric in result.columns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-run", type=Path, required=True)
    parser.add_argument("--grouped-run", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    output = Path("results/sensitivity") / args.run_id
    if output.exists():
        raise FileExistsError(f"Run already exists: {output}")
    frozen_hashes()
    if digest(EXCLUSIONS) != EXCLUSION_SHA256:
        raise ValueError("Frozen exclusion list digest mismatch")
    excluded = set(pd.read_csv(EXCLUSIONS).url)
    if len(excluded) != 3:
        raise ValueError("Expected three excluded URLs")
    gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False)
    if len(gold) != 369 or not gold.url.is_unique or not excluded.issubset(set(gold.url)):
        raise ValueError("Gold or exclusion cohort is invalid")
    rows, summary, paths = [], {}, [GOLD, EXCLUSIONS, Path(__file__)]
    for protocol, root in (("random100", args.random_run), ("grouped", args.grouped_run)):
        manifest_path = root / "manifest.json"
        predictions_path = root / "predictions.csv"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["protocol"] != protocol or manifest["smoke"]:
            raise ValueError("Wrong or smoke-only baseline input")
        paths.extend([manifest_path, predictions_path])
        predictions = validate(pd.read_csv(predictions_path), gold, protocol)
        if not excluded.issubset(set(predictions.url)):
            raise ValueError("Excluded URLs absent from predictions")
        for cohort in ("original", "excluded"):
            part = predictions if cohort == "original" else predictions[~predictions.url.isin(excluded)]
            for split_id, frame in part.groupby("split_id"):
                rows.append({"protocol": protocol, "cohort": cohort, "split_id": split_id,
                             "n": len(frame), **metrics(frame.y_true, frame.prediction)})
            if protocol == "grouped":
                summary[f"{protocol}_{cohort}"] = {
                    "n": len(part), "projects": part.project.nunique(),
                    "class_counts": part.y_true.value_counts().to_dict(),
                    "metrics": metrics(part.y_true, part.prediction),
                    "project_bootstrap_95_percentile": grouped_intervals(part),
                }
    stats = pd.DataFrame(rows)
    for cohort in ("original", "excluded"):
        subset = stats[(stats.protocol == "random100") & (stats.cohort == cohort)]
        if len(subset) != 100:
            raise ValueError("A random test split disappeared")
        columns = ["weighted_f1", "macro_f1", "mcc", "accuracy", *(f"f1_{x}" for x in LABELS)]
        summary[f"random100_{cohort}"] = {
            "n_splits": len(subset), "test_n_range": [int(subset.n.min()), int(subset.n.max())],
            "split_mean": subset[columns].mean().to_dict(),
            "split_2_5_97_5_percentiles": {
                column: [float(subset[column].quantile(.025)), float(subset[column].quantile(.975))]
                for column in columns
            },
            "interpretation": "Descriptive split variability, not confidence intervals; test sets overlap.",
        }
    frozen_hashes()
    hashes = {str(path).replace("\\", "/"): digest(path) for path in paths}
    output.mkdir()
    stats.to_csv(output / "split_metrics.csv", index=False, mode="x")
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({"run_id": args.run_id, "input_sha256": hashes,
                   "bootstrap": {"n": 2000, "seed": 42, "unit": "project"},
                   "evaluation_only": True, "training_time_exposure_removed": False}, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
