"""Exploratory creation-time holdout using retrospective cleaned report text."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression

from scripts.contamination_sensitivity import paired_record
from src.hirsch_cleaned_adaptation import metrics
from src.masking import load_selection_keywords
from src.rq3_classical import model
from src.rq3_hybrid_deletion import GOLD, FOLDS, LEXICON, digest, frozen_hashes, validate_inputs
from src.rq3_matched_deletion import EXCLUSIONS, EXCLUSION_SHA256, MODEL_ID, MODEL_REVISION


def temporal_split(data):
    created = pd.to_datetime(data.created, errors="raise", utc=True)
    fix = pd.to_datetime(data.fix_date, errors="raise", utc=True)
    if created.isna().any() or fix.isna().any() or not data.fix_date_source.eq("commit").all():
        raise ValueError("Incomplete or non-commit timestamps")
    ordered = data.assign(created_at=created, fix_at=fix).sort_values(["created_at", "url"])
    cutoff_index = int(len(ordered) * 0.8)
    cutoff = ordered.created_at.iloc[cutoff_index]
    train = ordered[(ordered.created_at < cutoff) & (ordered.fix_at < cutoff)]
    unready = ordered[(ordered.created_at < cutoff) & (ordered.fix_at >= cutoff)]
    test = ordered[ordered.created_at >= cutoff]
    if len(train) + len(unready) + len(test) != len(data):
        raise ValueError("Ambiguous temporal split")
    if set(train.label) != {"concurrency", "memory", "semantic"} or not len(test):
        raise ValueError("Invalid temporal cohort")
    return train, unready, test, cutoff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    output = Path("results/rq3/runs") / args.run_id
    sensitivity = Path("results/sensitivity") / f"{args.run_id}_exclusion_v1"
    if output.exists() or (not args.smoke and sensitivity.exists()):
        raise FileExistsError("Run or sensitivity output already exists")
    frozen_hashes()
    if digest(EXCLUSIONS) != EXCLUSION_SHA256:
        raise ValueError("Frozen exclusion list digest mismatch")
    _, pattern = load_selection_keywords()
    inputs = validate_inputs(args.inputs, pattern)
    gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False)
    data = inputs.merge(gold[["url", "created", "fix_date", "fix_date_source"]],
                        on="url", validate="one_to_one")
    if len(data) != 369:
        raise ValueError("Temporal data do not align with frozen gold")
    train, unready, test, cutoff = temporal_split(data)
    if args.smoke:
        test = test.head(10)
    sources = [GOLD, FOLDS, LEXICON, EXCLUSIONS, args.inputs, Path("src/masking.py"),
               Path("src/repair_masking.py"), Path("scripts/build_repair_inputs.py"),
               Path("src/rq3_classical.py"), Path("src/rq3_matched_deletion.py"), Path(__file__)]
    hashes = {str(p).replace("\\", "/"): digest(p) for p in sources}
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer, __version__
    import torch

    model_path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
    encoder_files = {str(p.relative_to(model_path)).replace("\\", "/"): digest(p)
                     for p in sorted(model_path.rglob("*")) if p.is_file()}
    encoder = SentenceTransformer(str(model_path), local_files_only=True)
    if encoder.max_seq_length != 256:
        raise ValueError("Unexpected MiniLM maximum sequence length")
    X_train = train.report_text.to_numpy()
    X_test = test.report_text.to_numpy()
    embeddings_train = encoder.encode(X_train.tolist(), normalize_embeddings=True, show_progress_bar=False)
    embeddings_test = encoder.encode(X_test.tolist(), normalize_embeddings=True, show_progress_bar=False)
    records = []
    for model_name, classifier, xtr, xte in (
        ("svm", model("svm"), X_train, X_test),
        ("minilm", LogisticRegression(max_iter=1000, class_weight="balanced"),
         embeddings_train, embeddings_test),
    ):
        classifier.fit(xtr, train.label)
        for row, prediction in zip(test.itertuples(index=False), classifier.predict(xte)):
            records.append({"condition": model_name, "url": row.url, "project": row.project,
                            "fold_id": int(row.fold_id), "y_true": row.label, "prediction": prediction})
    predictions = pd.DataFrame(records)
    for _, part in predictions.groupby("condition"):
        if len(part) != len(test) or not part.url.is_unique:
            raise ValueError("Temporal predictions are incomplete")
    frozen_hashes()
    if any(digest(Path(path)) != sha for path, sha in hashes.items()):
        raise ValueError("Temporal inputs or code changed")
    output.mkdir()
    predictions.to_csv(output / "predictions.csv", index=False, mode="x")
    pd.concat([train[["url"]].assign(partition="train"), unready[["url"]].assign(partition="unready"),
               test[["url"]].assign(partition="test")]).to_csv(
                   output / "split_assignments.csv", index=False, mode="x")
    manifest = {"run_id": args.run_id, "smoke": args.smoke, "cutoff_utc": cutoff.isoformat(),
                "train_n": len(train), "unready_n": len(unready), "test_n": len(test),
                "project_overlap_n": len(set(train.project) & set(test.project)),
                "test_rows_in_seen_projects": int(test.project.isin(train.project).sum()),
                "eligibility": "issue created before cutoff and linked commit timestamp before cutoff",
                "limitation": "Archived text and human labels are not verified as available by cutoff.",
                "input_sha256": hashes, "encoder": {"model": MODEL_ID, "revision": MODEL_REVISION,
                "file_sha256": encoder_files, "max_seq_length": 256, "normalize_embeddings": True},
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__, "sklearn": sklearn.__version__,
                             "torch": torch.__version__, "sentence_transformers": __version__}}
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    if not args.smoke:
        saved = pd.read_csv(output / "predictions.csv")
        excluded = set(pd.read_csv(EXCLUSIONS).url)
        if len(excluded) != 3:
            raise ValueError("Invalid exclusion list")
        rows = []
        for name, part in saved.groupby("condition"):
            for scope in ("original", "excluded"):
                block = part if scope == "original" else part[~part.url.isin(excluded)]
                rows.append({"condition": name, "cohort": scope, "n": len(block),
                             "projects": block.project.nunique(), **metrics(block.y_true, block.prediction)})
        first = saved[saved.condition == "svm"]
        second = saved[saved.condition == "minilm"]
        comparison = paired_record("minilm_minus_svm", first, second, excluded, 42, 5000)
        sensitivity.mkdir()
        pd.DataFrame(rows).to_csv(sensitivity / "metrics.csv", index=False, mode="x")
        pd.DataFrame(comparison).to_csv(sensitivity / "paired_macro_f1.csv", index=False, mode="x")
        with (sensitivity / "manifest.json").open("x", encoding="utf-8") as handle:
            json.dump({"run_id": sensitivity.name, "prediction_sha256": digest(output / "predictions.csv"),
                       "excluded_urls_sha256": digest(EXCLUSIONS), "evaluation_only": True,
                       "training_time_exposure_removed": False}, handle, indent=2)
            handle.write("\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
