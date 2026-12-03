"""Canonical project-fold matched normal/deletion SVM and MiniLM runs."""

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
from src.rq3_classical import model as classical_model
from src.rq3_hybrid_deletion import GOLD, FOLDS, LEXICON, digest, frozen_hashes, validate_inputs

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EXCLUSIONS = Path("results/sensitivity/contamination_exclusion_v1/excluded_urls.csv")
EXCLUSION_SHA256 = "b3063ac06900dcb9d76dec8275329a06e5a71ec72417af338ad8b6a573f0a8d5"


def fold_indices(data, fold):
    train = np.flatnonzero(data.fold_id.to_numpy() != str(fold))
    test = np.flatnonzero(data.fold_id.to_numpy() == str(fold))
    if not len(test) or set(data.project.iloc[train]) & set(data.project.iloc[test]):
        raise ValueError(f"Invalid or project-overlapping fold {fold}")
    if set(data.label.iloc[train]) != {"concurrency", "memory", "semantic"}:
        raise ValueError(f"Missing training label in fold {fold}")
    return train, test


def evaluate(data, model_name, features, folds):
    predictions = []
    for mode in ("normal", "delete"):
        for fold in folds:
            train, test = fold_indices(data, fold)
            if model_name == "svm":
                classifier = classical_model("svm")
            elif model_name == "minilm":
                classifier = LogisticRegression(max_iter=1000, class_weight="balanced")
            else:
                raise ValueError("Unknown model")
            classifier.fit(features[mode][train], data.label.iloc[train])
            predicted = classifier.predict(features[mode][test])
            for idx, pred in zip(test, predicted):
                predictions.append({"condition": mode, "url": data.url.iloc[idx],
                                    "project": data.project.iloc[idx], "fold_id": int(fold),
                                    "y_true": data.label.iloc[idx], "prediction": pred})
            print(f"{model_name} {mode} fold {fold}: {len(test)} predictions", flush=True)
    return pd.DataFrame(predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["svm", "minilm"], required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke-fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    output = Path("results/rq3/runs") / args.run_id
    sensitivity = Path("results/sensitivity") / f"{args.run_id}_exclusion_v1"
    if output.exists() or (not args.smoke_fold and sensitivity.exists()):
        raise FileExistsError("Run or sensitivity output already exists")
    frozen_hashes()
    if digest(EXCLUSIONS) != EXCLUSION_SHA256:
        raise ValueError("Frozen exclusion-list digest mismatch")
    _, pattern = load_selection_keywords()
    data = validate_inputs(args.inputs, pattern)
    folds = [args.smoke_fold] if args.smoke_fold else list(range(1, 6))
    text = {"normal": data.report_text.to_numpy(), "delete": data.report_delete.to_numpy()}
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit_learn": sklearn.__version__}
    sources = [GOLD, FOLDS, LEXICON, args.inputs, Path("src/masking.py"),
               Path("src/repair_masking.py"), Path("scripts/build_repair_inputs.py"),
               Path("src/rq3_classical.py"), Path(__file__)]
    source_hashes = {str(p).replace("\\", "/"): digest(p) for p in sources}
    encoder_manifest = None
    if args.model == "minilm":
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer, __version__ as sentence_transformers_version
        import torch

        model_path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
        model_hashes = {str(p.relative_to(model_path)).replace("\\", "/"): digest(p)
                        for p in sorted(model_path.rglob("*")) if p.is_file()}
        encoder = SentenceTransformer(str(model_path), local_files_only=True)
        if encoder.max_seq_length != 256:
            raise ValueError("Unexpected MiniLM maximum sequence length")
        features = {mode: encoder.encode(values.tolist(), normalize_embeddings=True,
                                          show_progress_bar=False)
                    for mode, values in text.items()}
        encoder_manifest = {"model": MODEL_ID, "revision": MODEL_REVISION,
                            "file_sha256": model_hashes, "max_seq_length": 256,
                            "normalize_embeddings": True, "torch": torch.__version__,
                            "sentence_transformers": sentence_transformers_version}
    else:
        features = text
    predictions = evaluate(data, args.model, features, folds)
    for mode in ("normal", "delete"):
        part = predictions[predictions.condition == mode]
        if not part.url.is_unique or len(part) != data.fold_id.isin([str(f) for f in folds]).sum():
            raise ValueError("Missing or repeated predictions")
    frozen_hashes()
    if any(digest(Path(path)) != sha for path, sha in source_hashes.items()):
        raise ValueError("Input or code changed during experiment")
    output.mkdir()
    predictions.to_csv(output / "predictions.csv", index=False, mode="x")
    scores = {mode: metrics(p.y_true, p.prediction) for mode, p in predictions.groupby("condition")}
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({"run_id": args.run_id, "model": args.model, "smoke": bool(args.smoke_fold),
                   "folds": folds, "text": "Qwen-compatible Title and Description formatted report",
                   "deletion": "fixed-point deletion after full report formatting",
                   "input_sha256": source_hashes, "encoder": encoder_manifest,
                   "versions": versions, "metrics": scores,
                   "classifier": ("RQ3 classical SVM pipeline" if args.model == "svm"
                                  else "RQ2 balanced logistic regression on normalized embeddings")},
                  handle, indent=2)
        handle.write("\n")
    if not args.smoke_fold:
        excluded = set(pd.read_csv(EXCLUSIONS).url)
        if len(excluded) != 3 or not excluded.issubset(set(data.url)):
            raise ValueError("Invalid exclusion cohort")
        saved = pd.read_csv(output / "predictions.csv")
        a = saved[saved.condition == "normal"]
        b = saved[saved.condition == "delete"]
        comparisons = paired_record(f"{args.model}_delete_minus_normal", a, b, excluded, 42, 5000)
        records = []
        for mode, part in saved.groupby("condition"):
            for cohort in ("original", "excluded"):
                frame = part if cohort == "original" else part[~part.url.isin(excluded)]
                records.append({"condition": mode, "cohort": cohort, "n": len(frame),
                                **metrics(frame.y_true, frame.prediction)})
        sensitivity.mkdir()
        pd.DataFrame(records).to_csv(sensitivity / "metrics.csv", index=False, mode="x")
        pd.DataFrame(comparisons).to_csv(sensitivity / "paired_macro_f1.csv", index=False, mode="x")
        with (sensitivity / "manifest.json").open("x", encoding="utf-8") as handle:
            json.dump({"run_id": sensitivity.name, "prediction_sha256": digest(output / "predictions.csv"),
                       "excluded_urls_sha256": digest(EXCLUSIONS), "evaluation_only": True,
                       "training_time_exposure_removed": False}, handle, indent=2)
            handle.write("\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
