"""Matched keyword-deletion hybrid conditions with fixed structural covariates."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from scripts.build_repair_inputs import build
from src.masking import load_selection_keywords
from src.repair_masking import keyword_features
from src.rq3_hybrid_structural_corrected import LABELS, SEED, make_pipe, metrics

GOLD = Path("data/processed/gold_v1.csv")
FOLDS = Path("results/rq3/configs/canonical_rq3_folds.csv")
LEXICON = Path("data/raw/keywordSearch/constants.py")
REGISTER = Path("docs/rq4/RQ4_ARTIFACT_REGISTER.md")
EXPECTED = {
    GOLD: "5ae3365e515e22ceb986859cb84c65a2b1d376872bd11a804033eeebf505da8e",
    FOLDS: "8b73d39e6d9125366db2a59656207d82e42fb32dd95641a7cba7ece5c62ff95c",
    LEXICON: "04f36a0650a84d9b9114ee04b76447c132e1cab6c3876c271ec8c75eadc0705e",
}
EXCEPTION = re.compile(r"\b([A-Z][A-Za-z]+(?:Exception|Error))\b")
NUMERIC = ["has_stack", "has_code", "loglen", "n_comments", "has_exc",
           "kw_present", "kw_count"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_hashes():
    registered = {}
    for line in REGISTER.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\|\s*`([^`]+)`\s*\|.*?`([0-9a-f]{64})`\s*\|\s*$", line)
        if match:
            registered[Path(match.group(1))] = match.group(2)
    if len(registered) != 28:
        raise ValueError(f"Expected 28 RQ4 registered inputs, found {len(registered)}")
    for path, expected in {**EXPECTED, **registered}.items():
        if digest(path) != expected:
            raise ValueError(f"Frozen input hash mismatch: {path}")
    return registered


def assemble(data, mode, pattern):
    if mode not in ("normal", "delete"):
        raise ValueError(f"Unknown condition: {mode}")
    text_column = "full_text" if mode == "normal" else "full_delete"
    description_column = "description" if mode == "normal" else "description_delete"
    output = []
    for row in data.itertuples(index=False):
        text = getattr(row, text_column)
        description = getattr(row, description_column)
        if mode == "delete":
            if keyword_features(text, pattern) != (0, 0) or keyword_features(description, pattern) != (0, 0):
                raise ValueError("Deletion feature text contains selection keywords")
            if "<KW>" in text or "<KW>" in description:
                raise ValueError("Deletion feature text contains a placeholder")
        flags = {}
        for flag in ("has_stack", "has_code"):
            value = str(getattr(row, flag)).lower()
            if value not in ("true", "false"):
                raise ValueError(f"Invalid frozen structural flag: {flag}")
            flags[flag] = float(value == "true")
        present, count = keyword_features(text, pattern)
        output.append({
            "text": text,
            **flags,
            "loglen": np.log1p(len(description)),
            "n_comments": np.log1p(int(row.n_comments_prefix)),
            "has_exc": int(bool(EXCEPTION.search(text))),
            "kw_present": present,
            "kw_count": count,
        })
    return pd.DataFrame(output, columns=["text", *NUMERIC])


def validate_inputs(path, pattern):
    actual = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected = build(GOLD, FOLDS, pattern).astype(str).reset_index(drop=True)
    if not actual.equals(expected):
        raise ValueError("Repair artifact differs from fresh frozen-input transformation")
    if len(actual) != 369 or actual.url.nunique() != 369:
        raise ValueError("Expected 369 unique reports")
    if set(actual.fold_id) != {"1", "2", "3", "4", "5"}:
        raise ValueError("Canonical folds must be numbered 1 through 5")
    if (actual.groupby("project").fold_id.nunique() != 1).any():
        raise ValueError("A project occurs in multiple canonical folds")
    for view in ("report", "full"):
        for column in (f"{view}_delete_kw_present", f"{view}_delete_kw_count"):
            if not actual[column].eq("0").all():
                raise ValueError(f"Nonzero deletion keyword features: {column}")
        if actual[f"{view}_delete"].map(lambda text: bool(pattern.search(text)) or "<KW>" in text).any():
            raise ValueError(f"Invalid deletion text: {view}")
    return actual


def evaluate(data, features, folds):
    labels = data.label.to_numpy()
    groups = data.project.to_numpy()
    predictions = []
    fold_params = {}
    for fold in folds:
        test = np.flatnonzero(data.fold_id.to_numpy() == str(fold))
        train = np.flatnonzero(data.fold_id.to_numpy() != str(fold))
        if set(groups[train]) & set(groups[test]):
            raise ValueError(f"Outer project overlap in fold {fold}")
        if set(labels[train]) != set(LABELS) or not len(test):
            raise ValueError(f"Invalid outer fold {fold}")
        inner = list(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(
            features.iloc[train], labels[train], groups[train]
        ))
        for inner_train, inner_test in inner:
            if set(groups[train][inner_train]) & set(groups[train][inner_test]):
                raise ValueError(f"Inner project overlap in fold {fold}")
            if set(labels[train][inner_train]) != set(LABELS):
                raise ValueError(f"Missing inner training class in fold {fold}")
        search = GridSearchCV(
            make_pipe(NUMERIC), {"clf__C": [0.25, 0.5, 1, 2]},
            cv=inner, scoring="f1_macro", n_jobs=1, error_score="raise",
        )
        search.fit(features.iloc[train], labels[train])
        predicted = search.predict(features.iloc[test])
        for index, prediction in zip(test, predicted):
            predictions.append({
                "url": data.url.iloc[index], "project": groups[index],
                "fold_id": int(fold), "y_true": labels[index], "prediction": prediction,
            })
        fold_params[str(fold)] = search.best_params_
    result = pd.DataFrame(predictions)
    if not result.url.is_unique or len(result) != data.fold_id.isin([str(f) for f in folds]).sum():
        raise ValueError("Incomplete or duplicated out-of-fold predictions")
    return result.sort_values("url"), fold_params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--smoke-fold", type=int, choices=range(1, 6))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
        raise ValueError("Run ID must contain only letters, digits, underscores or hyphens")
    registered = frozen_hashes()
    _, pattern = load_selection_keywords()
    data = validate_inputs(args.inputs, pattern)
    features = {mode: assemble(data, mode, pattern) for mode in ("normal", "delete")}
    counts = {
        mode: {
            "has_code": int(frame.has_code.sum()),
            "has_stack": int(frame.has_stack.sum()),
            "has_exc": int(frame.has_exc.sum()),
            "keyword_present": int(frame.kw_present.sum()),
            "keyword_count": int(frame.kw_count.sum()),
            "distinct_description_lengths": int(frame.loglen.nunique()),
            "nonzero_comment_counts": int(frame.n_comments.gt(0).sum()),
        }
        for mode, frame in features.items()
    }
    for flag in ("has_code", "has_stack"):
        if features["normal"][flag].nunique() != 2 or not features["normal"][flag].equals(features["delete"][flag]):
            raise ValueError(f"Fixed structural flag is constant or differs across conditions: {flag}")
    if counts["delete"]["keyword_present"] or counts["delete"]["keyword_count"]:
        raise ValueError("Deletion feature matrix contains keyword features")
    paths = {mode: Path("results/rq3/runs") / f"{args.run_id}_{mode}" for mode in features}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("A requested run directory already exists")
    folds = [args.smoke_fold] if args.smoke_fold else list(range(1, 6))
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit_learn": sklearn.__version__}
    source_paths = [GOLD, FOLDS, LEXICON, args.inputs, Path("src/masking.py"),
                    Path("src/repair_masking.py"), Path("src/clean.py"),
                    Path("src/rq3_hybrid_structural_corrected.py"),
                    Path("src/rq3_hybrid_deletion.py"), Path("scripts/build_repair_inputs.py")]
    source_hashes = {str(path).replace("\\", "/"): digest(path) for path in source_paths}
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    results = {}
    for mode in ("normal", "delete"):
        predictions, params = evaluate(data, features[mode], folds)
        results[mode] = (predictions, params, metrics(predictions.y_true, predictions.prediction))
    frozen_hashes()
    if any(digest(path) != expected for path, expected in registered.items()):
        raise ValueError("RQ4 registered inputs changed during evaluation")
    if any(digest(path) != source_hashes[str(path).replace("\\", "/")] for path in source_paths):
        raise ValueError("Experiment inputs or source changed during evaluation")
    for mode, path in paths.items():
        predictions, params, scores = results[mode]
        path.mkdir(parents=True, exist_ok=False)
        predictions.to_csv(path / "predictions.csv", index=False, mode="x")
        manifest = {
            "run_id": path.name, "condition": mode, "smoke": bool(args.smoke_fold),
            "folds": folds, "seed": SEED, "git_head": git_head, "versions": versions,
            "sha256": source_hashes, "registered_rq4_count": len(registered),
            "input_view": "Qwen full formatted source; fixed-point deletion after formatting",
            "structural_view": "frozen has_code/has_stack flags held fixed; no raw code/stack content",
            "text_derived_features": "description length; exception and exact-lexicon keyword presence/count in full source",
            "numeric_features": NUMERIC,
            "pipeline": "corrected word/char TF-IDF, scaled numeric features and LinearSVC",
            "inner_cv": "4-fold StratifiedGroupKFold; fit within each outer training fold",
            "C_grid": [0.25, 0.5, 1, 2], "best_params": params,
            "structural_counts_both_conditions": counts,
            "filing_time_verified": False, "leakage_free_verified": False,
            "predictions_sha256": digest(path / "predictions.csv"),
        }
        (path / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
        (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"{path}: rows={len(predictions)} macro_f1={scores['macro_f1']:.6f}")
    print("Structural counts:", json.dumps(counts))


if __name__ == "__main__":
    main()
