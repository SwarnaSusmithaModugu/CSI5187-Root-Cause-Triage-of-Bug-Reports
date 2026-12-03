"""Cleaned-input adaptation of the recovered Hirsch-Hofer SVM baseline."""

import argparse
import hashlib
import json
import platform
from functools import lru_cache
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import sklearn
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.rq3_hybrid_deletion import FOLDS, GOLD, digest, frozen_hashes

LABELS = ["concurrency", "memory", "semantic"]
SOURCE = Path("data/raw/RUN_ml_experiment.py")
INPUT_SOURCE = Path("data/raw/mlClassifier/InputDataCreator.py")
EXPECTED_SOURCE = {
    SOURCE: "adec5ad9ecc6aeb22ac5122f8ea7e9a087b4a21c3dfbeed0ea108bc49abeb8d7",
    INPUT_SOURCE: "3fa6f68210096b72f570b2b8a3a4ae12957b5183783ed118ef7fcddec0ee7624",
}


@lru_cache(maxsize=1)
def english_stemmer():
    return SnowballStemmer("english", ignore_stopwords=True)


@lru_cache(maxsize=200000)
def stem(token):
    return english_stemmer().stem(token)


class StemmedCountVectorizer(CountVectorizer):
    def build_analyzer(self):
        analyzer = super().build_analyzer()
        return lambda text: [stem(token) for token in analyzer(text)]


def pipeline():
    return Pipeline([
        ("vect", StemmedCountVectorizer(stop_words="english")),
        ("tfidf", TfidfTransformer(use_idf=False)),
        ("clf", LinearSVC(random_state=42)),
    ])


GRID = {"vect__ngram_range": [(1, 1), (1, 2)],
        "clf__loss": ["hinge", "squared_hinge"], "clf__C": [1]}


def metrics(y, pred):
    result = {
        "weighted_f1": float(f1_score(y, pred, labels=LABELS, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "accuracy": float(accuracy_score(y, pred)),
    }
    result.update({f"f1_{label}": float(score) for label, score in zip(
        LABELS, f1_score(y, pred, labels=LABELS, average=None, zero_division=0))})
    return result


def load_data():
    frozen_hashes()
    for path, expected in EXPECTED_SOURCE.items():
        if digest(path) != expected:
            raise ValueError(f"Recovered source hash mismatch: {path}")
    gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False)
    folds = pd.read_csv(FOLDS, dtype=str, keep_default_na=False)
    if len(gold) != 369 or not gold.url.is_unique or not folds.url.is_unique:
        raise ValueError("Frozen cohort is not 369 unique reports")
    data = gold[["url", "project", "root_cause", "title", "description_clean"]].merge(
        folds[["url", "project", "fold_id"]], on=["url", "project"], validate="one_to_one"
    )
    if len(data) != 369 or set(data.fold_id) != set("12345"):
        raise ValueError("Canonical folds do not align with frozen gold")
    if data.groupby("project").fold_id.nunique().max() != 1:
        raise ValueError("Canonical folds contain project overlap")
    return data.sort_values("url").reset_index(drop=True)


def splits(data, protocol, smoke):
    indices = np.arange(len(data))
    if protocol == "random100":
        for split in range(1 if smoke else 100):
            train, test = train_test_split(indices, test_size=0.2, random_state=split)
            yield split, train, test
    elif protocol == "grouped":
        for fold in ([1] if smoke else range(1, 6)):
            test = indices[data.fold_id.to_numpy() == str(fold)]
            train = indices[data.fold_id.to_numpy() != str(fold)]
            if set(data.project.iloc[train]) & set(data.project.iloc[test]):
                raise ValueError("Outer project leakage")
            yield fold, train, test
    else:
        raise ValueError(f"Unknown protocol: {protocol}")


def run(data, protocol, smoke=False):
    texts = (data.title + "\n" + data.description_clean).to_numpy()
    y = data.root_cause.to_numpy()
    groups = data.project.to_numpy()
    predictions, assignments, configurations = [], [], []
    for split_id, train, test in splits(data, protocol, smoke):
        if set(y[train]) != set(LABELS) or not len(test):
            raise ValueError(f"Invalid outer training or test data in split {split_id}")
        if protocol == "grouped":
            inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
                texts[train], y[train], groups[train]))
            for inner_train, inner_test in inner:
                if set(groups[train][inner_train]) & set(groups[train][inner_test]):
                    raise ValueError("Inner project leakage")
                if set(y[train][inner_train]) != set(LABELS):
                    raise ValueError("Inner training split lacks a class")
        else:
            inner = 5
        search = GridSearchCV(pipeline(), GRID, cv=inner, scoring="accuracy",
                              n_jobs=1, error_score="raise")
        search.fit(texts[train], y[train])
        predicted = search.predict(texts[test])
        for index, prediction in zip(test, predicted):
            predictions.append({"split_id": split_id, "url": data.url.iloc[index],
                                "project": groups[index], "fold_id": int(data.fold_id.iloc[index]),
                                "y_true": y[index], "prediction": prediction})
        for name, indices in (("train", train), ("test", test)):
            assignments.extend({"split_id": split_id, "url": data.url.iloc[index], "partition": name}
                               for index in indices)
        configurations.append({"split_id": split_id, "best_params": search.best_params_,
                               "inner_accuracy": float(search.best_score_)})
        print(f"{protocol} split {split_id}: test={len(test)}", flush=True)
    return pd.DataFrame(predictions), pd.DataFrame(assignments), configurations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["random100", "grouped"], required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid run ID")
    output = Path("results/rq3/runs") / args.run_id
    if output.exists():
        raise FileExistsError(f"Run already exists: {output}")
    data = load_data()
    sources = [GOLD, FOLDS, SOURCE, INPUT_SOURCE, Path(__file__)]
    hashes = {str(path).replace("\\", "/"): digest(path) for path in sources}
    stopword_digest = hashlib.sha256("\n".join(stopwords.words("english")).encode()).hexdigest()
    predictions, assignments, configurations = run(data, args.protocol, args.smoke)
    expected_splits = 1 if args.smoke else (100 if args.protocol == "random100" else 5)
    if predictions.duplicated(["split_id", "url"]).any() or predictions.split_id.nunique() != expected_splits:
        raise ValueError("Prediction splits are incomplete or duplicated")
    if args.protocol == "grouped" and not args.smoke and (
        len(predictions) != 369 or not predictions.url.is_unique
    ):
        raise ValueError("Grouped OOF predictions are incomplete")
    frozen_hashes()
    if any(digest(Path(path)) != value for path, value in hashes.items()):
        raise ValueError("Input or code changed during experiment")
    output.mkdir()
    predictions.to_csv(output / "predictions.csv", index=False, mode="x")
    assignments.to_csv(output / "split_assignments.csv", index=False, mode="x")
    split_metrics = [{"split_id": sid, "n": len(frame), **metrics(frame.y_true, frame.prediction)}
                     for sid, frame in predictions.groupby("split_id")]
    pd.DataFrame(split_metrics).to_csv(output / "split_metrics.csv", index=False, mode="x")
    manifest = {
        "run_id": args.run_id, "protocol": args.protocol, "smoke": args.smoke,
        "cohort_n": len(data), "text": "title + newline + description_clean",
        "historical_deviations": [
            "cleaned description instead of raw issue body",
            "frozen 369-report gold cohort instead of historical sampled corpus",
            "deterministic split seeds 0 through 99 instead of random_state=None",
            "grouped protocol uses canonical outer folds and grouped shuffled inner folds",
        ],
        "input_sha256": hashes, "nltk_english_stopwords_sha256": stopword_digest,
        "versions": {"python": platform.python_version(), "nltk": nltk.__version__,
                     "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "model": "SnowballStemmer(ignore_stopwords=True), sklearn English stopwords, "
                 "CountVectorizer, L2 TF without IDF, LinearSVC",
        "grid": GRID, "inner_scoring": "accuracy", "inner_folds": 5,
        "split_configurations": configurations,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
