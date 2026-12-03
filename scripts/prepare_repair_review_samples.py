"""Freeze review samples without generating text or inventing human judgments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from scripts.contamination_sensitivity import GOLD, load_predictions
from src.rq3_hybrid_deletion import digest, frozen_hashes

ROOT = Path("results/review_samples/repair_v1")
QWEN = Path("results/rq3/runs/qwen3_8b_zeroshot_colab_v1/report_normal.csv")


def choose(gold, predictions):
    indices = np.arange(len(gold))
    _, selected = next(StratifiedShuffleSplit(n_splits=1, test_size=100, random_state=42).split(
        indices, gold.root_cause))
    robustness = gold.iloc[selected][["url", "project", "root_cause"]].sort_values("url")
    errors = predictions[predictions.y_true.ne(predictions.prediction)].sort_values("url")
    coding = errors.sample(n=min(50, len(errors)), random_state=42).sort_values("url")
    return robustness, coding


def main():
    if ROOT.exists():
        raise FileExistsError("Review samples already exist")
    frozen_hashes()
    gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False).sort_values("url").reset_index(drop=True)
    if len(gold) != 369 or not gold.url.is_unique:
        raise ValueError("Invalid frozen gold")
    predictions = load_predictions(QWEN, gold)
    robustness, errors = choose(gold, predictions)
    if len(robustness) != 100 or not robustness.url.is_unique or not errors.url.is_unique:
        raise ValueError("Invalid review samples")
    paths = [GOLD, QWEN, Path(__file__)]
    hashes = {str(path).replace("\\", "/"): digest(path) for path in paths}
    frozen_hashes()
    ROOT.mkdir(parents=True)
    robustness.to_csv(ROOT / "robustness_sample.csv", index=False, mode="x")
    errors[["url", "project", "y_true", "prediction"]].to_csv(
        ROOT / "qwen_report_normal_error_sample.csv", index=False, mode="x")
    for reviewer in ("reviewer_a", "reviewer_b"):
        robustness[["url"]].assign(plausible="", conflicts_with_original="", notes="").to_csv(
            ROOT / f"robustness_{reviewer}_blank.csv", index=False, mode="x")
        errors[["url"]].assign(code="", notes="").to_csv(
            ROOT / f"error_coding_{reviewer}_blank.csv", index=False, mode="x")
    manifest = {"run_id": ROOT.name, "seed": 42, "input_sha256": hashes,
                "robustness_n": len(robustness),
                "robustness_class_counts": robustness.root_cause.value_counts().to_dict(),
                "robustness_selection": "stratified 100 from frozen gold sorted by URL",
                "error_population_n": int(predictions.y_true.ne(predictions.prediction).sum()),
                "error_sample_n": len(errors),
                "error_selection": "uniform sample of Qwen report-normal errors sorted by URL",
                "status": "sampling only; no replacement generation or human coding completed"}
    with (ROOT / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print("Saved samples in", ROOT)


if __name__ == "__main__":
    main()
