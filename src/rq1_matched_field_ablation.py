"""Canonical hard field ablations for the existing SVM and MiniLM models."""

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
from src.rq1_final import FIELDS, build
from src.rq3_classical import model
from src.rq3_hybrid_deletion import GOLD, FOLDS, digest, frozen_hashes
from src.rq3_matched_deletion import EXCLUSIONS, EXCLUSION_SHA256, MODEL_ID, MODEL_REVISION


def settings():
    result = {"full": FIELDS}
    for field in FIELDS:
        result[f"loo_{field}"] = [f for f in FIELDS if f != field]
        result[f"loi_{field}"] = [field]
    return result


def load_data():
    frozen_hashes()
    if digest(EXCLUSIONS) != EXCLUSION_SHA256:
        raise ValueError("Exclusion list digest mismatch")
    gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False)
    folds = pd.read_csv(FOLDS, dtype=str, keep_default_na=False)
    data = gold.merge(folds[["url", "project", "fold_id"]], on=["url", "project"],
                      validate="one_to_one")
    if len(data) != 369 or not data.url.is_unique or set(data.fold_id) != set("12345"):
        raise ValueError("Gold and canonical folds do not align")
    if data.groupby("project").fold_id.nunique().max() != 1:
        raise ValueError("Project overlap in canonical folds")
    return data.sort_values("url").reset_index(drop=True)


def evaluate(data, model_name, encoder, folds):
    results = []
    for condition, fields in settings().items():
        texts = np.array(build(data, fields, "hard"), dtype=object)
        if model_name == "minilm":
            features = encoder.encode(texts.tolist(), normalize_embeddings=True, show_progress_bar=False)
        else:
            features = texts
        for fold in folds:
            test = np.flatnonzero(data.fold_id.to_numpy() == str(fold))
            train = np.flatnonzero(data.fold_id.to_numpy() != str(fold))
            if not len(test) or set(data.project.iloc[train]) & set(data.project.iloc[test]):
                raise ValueError("Invalid project split")
            classifier = (model("svm") if model_name == "svm"
                          else LogisticRegression(max_iter=1000, class_weight="balanced"))
            classifier.fit(features[train], data.root_cause.iloc[train])
            predictions = classifier.predict(features[test])
            for idx, pred in zip(test, predictions):
                results.append({"condition": condition, "url": data.url.iloc[idx],
                                "project": data.project.iloc[idx], "fold_id": int(fold),
                                "y_true": data.root_cause.iloc[idx], "prediction": pred})
        print(f"{model_name} {condition}: completed {len(folds)} folds", flush=True)
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["svm", "minilm"], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke-fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    root = Path("results/rq1/runs") / args.run_id
    sensitivity = Path("results/sensitivity") / f"{args.run_id}_exclusion_v1"
    if root.exists() or (not args.smoke_fold and sensitivity.exists()):
        raise FileExistsError("Run or sensitivity output already exists")
    data = load_data()
    sources = [GOLD, FOLDS, EXCLUSIONS, Path("src/rq1_final.py"),
               Path("src/rq3_classical.py"), Path("src/rq3_matched_deletion.py"), Path(__file__)]
    hashes = {str(p).replace("\\", "/"): digest(p) for p in sources}
    encoder, encoder_info = None, None
    if args.model == "minilm":
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer, __version__
        import torch

        model_path = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
        encoder_info = {"revision": MODEL_REVISION, "model": MODEL_ID,
                        "file_sha256": {str(p.relative_to(model_path)).replace("\\", "/"): digest(p)
                                        for p in sorted(model_path.rglob("*")) if p.is_file()},
                        "sentence_transformers": __version__, "torch": torch.__version__}
        encoder = SentenceTransformer(str(model_path), local_files_only=True)
        if encoder.max_seq_length != 256:
            raise ValueError("Unexpected MiniLM maximum sequence length")
    folds = [args.smoke_fold] if args.smoke_fold else list(range(1, 6))
    predictions = evaluate(data, args.model, encoder, folds)
    for _, part in predictions.groupby("condition"):
        if not part.url.is_unique or len(part) != data.fold_id.isin([str(f) for f in folds]).sum():
            raise ValueError("Incomplete or duplicated OOF predictions")
    if set(predictions.condition) != set(settings()):
        raise ValueError("Missing field conditions")
    frozen_hashes()
    if any(digest(Path(path)) != sha for path, sha in hashes.items()):
        raise ValueError("Inputs or code changed during evaluation")
    root.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    predictions.to_csv(root / "predictions.csv", index=False, mode="x")
    with (root / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump({"run_id": args.run_id, "model": args.model, "smoke": bool(args.smoke_fold),
                   "folds": folds, "settings": settings(), "input_sha256": hashes,
                   "encoder": encoder_info, "normalization": "L2" if encoder else None,
                   "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
                   "classifier": ("RQ3 classical SVM pipeline" if args.model == "svm"
                                  else "RQ2 balanced logistic regression on normalized embeddings"),
                   "masking": "none; hard field removal only", "filler": "not used",
                   "input_warning": "archived comments may postdate filing"}, handle, indent=2)
        handle.write("\n")
    if not args.smoke_fold:
        saved = pd.read_csv(root / "predictions.csv")
        excluded = set(pd.read_csv(EXCLUSIONS).url)
        if len(excluded) != 3 or not excluded.issubset(set(data.url)):
            raise ValueError("Invalid excluded URLs")
        rows, paired = [], []
        full = saved[saved.condition == "full"]
        for condition, part in saved.groupby("condition"):
            for cohort in ("original", "excluded"):
                cohort_data = part if cohort == "original" else part[~part.url.isin(excluded)]
                rows.append({"condition": condition, "cohort": cohort, "n": len(cohort_data),
                             **metrics(cohort_data.y_true, cohort_data.prediction)})
            if condition != "full":
                paired.extend(paired_record(f"{condition}_minus_full", full, part, excluded, 42, 5000))
        sensitivity.mkdir()
        pd.DataFrame(rows).to_csv(sensitivity / "metrics.csv", index=False, mode="x")
        pd.DataFrame(paired).to_csv(sensitivity / "paired_macro_f1.csv", index=False, mode="x")
        with (sensitivity / "manifest.json").open("x", encoding="utf-8") as handle:
            json.dump({"run_id": sensitivity.name, "prediction_sha256": digest(root / "predictions.csv"),
                       "excluded_urls_sha256": digest(EXCLUSIONS), "evaluation_only": True,
                       "training_time_exposure_removed": False}, handle, indent=2)
            handle.write("\n")
    print(f"Saved {root}", flush=True)


if __name__ == "__main__":
    main()
