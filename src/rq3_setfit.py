"""RQ3 SetFit: audited project-grouped evaluation, normal and keyword-masked.

Run this script from the *repository root* after replacing src/rq3_setfit.py.

This is an updated implementation of the user's original rq3_setfit.py. It
retains the same three text fields, backbone, label order, and contrastive
training settings, but does NOT assume that regenerating StratifiedGroupKFold
will reproduce the canonical project assignment.

Main steps:
  1. Export a candidate fold mapping from a verified historical OOF artifact.
  2. AUDIT/APPROVE that mapping (including links to archived classical outputs).
  3. Validate a run with --check-only.
  4. Train normal, masked, or both using the approved mapping.

No pre-existing results/config files are ever overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

SEED = 42
LABELS = ("concurrency", "memory", "semantic")
MODEL_ID = "sentence-transformers/paraphrase-mpnet-base-v2"
TEXT_COLUMNS = ("title", "description_clean", "comments_model")
GOLD_PATH = Path("data/processed/gold_v1.csv")
OUTPUT_ROOT = Path("results/rq3/setfit_verified")
LEXICON_PATH = Path("data/raw/keywordSearch/constants.py")


def sha256_file(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def sha256_string(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_scalar(value: Any) -> str:
    return "" if pd.isna(value) else str(value)


def validate_gold(data: pd.DataFrame, text_columns: tuple[str, ...] = TEXT_COLUMNS) -> None:
    required = {"url", "project", "root_cause", *text_columns}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Gold file missing required columns: {missing}")
    if data.empty:
        raise ValueError("Gold data are empty")
    for column in ("url", "project", "root_cause"):
        if data[column].isna().any() or (data[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Missing/blank values in required column {column!r}")
    if data["url"].duplicated().any():
        raise ValueError("Gold URLs are not unique")
    labels = set(data["root_cause"].unique())
    if labels != set(LABELS):
        raise ValueError(f"Expected labels {LABELS}, found {sorted(labels)}")
    if not isinstance(data["url"].iloc[0], str):
        raise ValueError("URL identifiers must be strings")


def texts_from_columns(data: pd.DataFrame, text_columns: tuple[str, ...] = TEXT_COLUMNS) -> list[str]:
    missing = sorted(set(text_columns) - set(data.columns))
    if missing:
        raise ValueError(f"Missing text columns: {missing}")
    text = []
    for row in data[list(text_columns)].itertuples(index=False, name=None):
        text.append(" ".join(clean_scalar(value) for value in row))
    if any(not value.strip() for value in text):
        raise ValueError("At least one report has empty selected text")
    return text


def validate_fold_mapping(data: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Strict URL+project join; fail on unmatched reports or project leakage.

    Fold IDs are accepted as integers 1..5 only. No local fold generation.
    """
    required = {"url", "project", "fold_id"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise ValueError(f"Fold file missing columns: {missing}")
    mapping = mapping[["url", "project", "fold_id"]].copy()
    if mapping.isna().any().any():
        raise ValueError("Fold mapping contains missing values")
    if mapping["url"].duplicated().any():
        raise ValueError("Fold mapping contains duplicate URLs")
    numeric = pd.to_numeric(mapping["fold_id"], errors="coerce")
    if numeric.isna().any() or not np.all(numeric.to_numpy() == np.floor(numeric.to_numpy())):
        raise ValueError("Fold IDs must be integers")
    mapping["fold_id"] = numeric.astype(int)
    if set(mapping["fold_id"]) != {1, 2, 3, 4, 5}:
        raise ValueError("Canonical mapping must contain exactly folds 1..5")

    lookup = data[["url", "project", "root_cause"]].merge(
        mapping,
        on="url",
        how="outer",
        suffixes=("_gold", "_mapping"),
        validate="one_to_one",
        indicator=True,
    )
    if (lookup["_merge"] != "both").any():
        samples = lookup.loc[lookup["_merge"] != "both", "url"].head(5).tolist()
        raise ValueError(f"Mapping/gold URL mismatch: {samples}")
    if (lookup["project_gold"].astype(str) != lookup["project_mapping"].astype(str)).any():
        raise ValueError("Fold file project values disagree with gold project identities")

    project_folds = lookup.groupby("project_gold")["fold_id"].nunique()
    if (project_folds > 1).any():
        raise ValueError(f"Project leakage across folds: {project_folds[project_folds > 1].index.tolist()}")

    for fold_id in range(1, 6):
        heldout = lookup[lookup["fold_id"] == fold_id]
        train = lookup[lookup["fold_id"] != fold_id]
        if not len(heldout) or not len(train):
            raise ValueError(f"Empty train or test data for fold {fold_id}")
        if set(train["root_cause"]) != set(LABELS):
            raise ValueError(f"Training partition missing one or more labels for fold {fold_id}")
        if train.groupby("root_cause").size().min() < 2:
            raise ValueError(f"Too few examples of at least one label in train fold {fold_id}")
        if set(train["project_gold"]) & set(heldout["project_gold"]):
            raise ValueError(f"Project overlap in fold {fold_id}")

    # Restore *exact* gold row order via a many-to-one URL merge after validation.
    aligned = data[["url"]].merge(mapping[["url", "fold_id"]], on="url", how="left", validate="one_to_one")
    if aligned["fold_id"].isna().any():
        raise ValueError("Some gold reports have no fold assignment")
    return aligned


def read_mapping_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Approved fold file not found: {path}")
    return pd.read_csv(path)


def export_candidate_mapping(data: pd.DataFrame, oof_path: Path, destination: Path) -> None:
    """Create a *candidate* canonical mapping; explicit audit needed before training."""
    if destination.exists():
        raise FileExistsError(f"Will not overwrite {destination}")
    if not oof_path.is_file():
        raise FileNotFoundError(f"Historical OOF file not found: {oof_path}")
    oof = pd.read_csv(oof_path)
    aligned = validate_fold_mapping(data, oof)
    exported = data[["url", "project"]].copy()
    exported["fold_id"] = aligned["fold_id"].to_numpy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    exported.to_csv(destination, index=False)
    print(f"CANDIDATE mapping exported: {destination} ({len(exported)} reports, "
          f"{exported.project.nunique()} projects)")
    print("CAUTION: Do not treat this as audited canonical folds until historical "
          "hybrid/classical split provenance has been checked.")


def make_folds(aligned_mapping: pd.DataFrame) -> list[tuple[int, np.ndarray, np.ndarray]]:
    groups = aligned_mapping["fold_id"].to_numpy(dtype=int)
    return [
        (fold_id, np.flatnonzero(groups != fold_id), np.flatnonzero(groups == fold_id))
        for fold_id in range(1, 6)
    ]


def compare_historical_folds(aligned_mapping: pd.DataFrame, data: pd.DataFrame, paths: list[Path]) -> None:
    expected = data[["url", "project"]].copy()
    expected["fold_id"] = aligned_mapping["fold_id"].to_numpy(dtype=int)
    for path in paths:
        archived = pd.read_csv(path)
        if not {"url", "project", "fold_id"}.issubset(archived.columns):
            raise ValueError(f"Historical OOF lacks URL/project/fold_id: {path}")
        audit = validate_fold_mapping(data, archived)
        mismatched = int((audit["fold_id"].to_numpy() != expected["fold_id"].to_numpy()).sum())
        print(f"Historical fold comparison: {path.name}: {mismatched}/{len(data)} reports differ")
        if mismatched:
            print("  Different folds -> do NOT compare these archived scores as matched-fold results.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version
    packages = ["setfit", "sentence-transformers", "transformers", "datasets", "torch", "numpy", "pandas", "scikit-learn"]
    found = {}
    for package in packages:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = "not installed"
    return found


def get_git_info() -> dict[str, str | bool | None]:
    def read_git(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": read_git(["rev-parse", "HEAD"]),
            "dirty": bool(read_git(["status", "--porcelain"])) if read_git(["rev-parse", "HEAD"]) else None}


def read_keyword_masker(lexicon_path: Path):
    if not lexicon_path.is_file():
        raise FileNotFoundError(
            f"Cannot run masked SetFit: frozen selection keyword file missing: {lexicon_path}. "
            "Do not reconstruct it from labels or errors."
        )
    try:
        from src.masking import load_selection_keywords, mask
    except ImportError as exc:
        raise RuntimeError("Run from repository root; src.masking must be importable") from exc
    keywords, regex = load_selection_keywords()
    if regex is None:
        raise ValueError("Selection regex is missing")
    if len(keywords) == 0:
        raise ValueError("Selection keyword list is empty")
    return (lambda text: mask(text, regex)), sha256_file(lexicon_path), len(keywords)


def decode_predictions(predictions: Any, count: int) -> list[str]:
    if hasattr(predictions, "tolist"):
        predictions = predictions.tolist()
    if isinstance(predictions, (str, int, np.integer)):
        predictions = [predictions]
    if len(predictions) != count:
        raise ValueError(f"Prediction count mismatch: expected {count}, found {len(predictions)}")
    decoded: list[str] = []
    for value in predictions:
        if isinstance(value, str):
            label = value
        elif isinstance(value, (int, np.integer)) and 0 <= int(value) < len(LABELS):
            label = LABELS[int(value)]
        else:
            raise ValueError(f"Unknown SetFit prediction type or class: {value!r}")
        if label not in LABELS:
            raise ValueError(f"Unknown SetFit label: {label!r}")
        decoded.append(label)
    return decoded


def run_fold(
    data: pd.DataFrame,
    text: list[str],
    fold: tuple[int, np.ndarray, np.ndarray],
    setting: str,
    config: argparse.Namespace,
    run_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fresh model each fold; no test labels enter training or model selection."""
    from datasets import Dataset
    from setfit import SetFitModel, Trainer, TrainingArguments

    fold_id, train_idx, test_idx = fold
    seed_everything(config.seed)
    y = data["root_cause"].tolist()
    train_ds = Dataset.from_dict({
        "text": [text[i] for i in train_idx],
        "label": [LABELS.index(y[i]) for i in train_idx],
    })
    # These reproduce the explicit old settings. The old SetFitTrainer was
    # deprecated; this uses the current Trainer API, so do not claim bitwise
    # equivalence to results obtained with older package versions.
    kwargs = {"labels": list(LABELS)}
    if config.model_revision:
        kwargs["revision"] = config.model_revision
    model = SetFitModel.from_pretrained(config.model_id, **kwargs)
    training_args = TrainingArguments(
        output_dir=str(run_dir / "trainer_logs" / setting / f"fold_{fold_id}"),
        num_epochs=config.num_epochs,
        num_iterations=config.num_iterations,
        batch_size=config.batch_size,
        seed=config.seed,
        samples_per_label=config.samples_per_label,
        report_to=[],
        save_strategy="no",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds)
    print(f"[{setting}] fold={fold_id} train={len(train_idx)} test={len(test_idx)}", flush=True)
    started = time.perf_counter()
    trainer.train()
    seconds = time.perf_counter() - started
    preds = decode_predictions(model.predict([text[i] for i in test_idx]), len(test_idx))
    rows = []
    for idx, label in zip(test_idx, preds):
        rows.append({
            "url": str(data.iloc[idx]["url"]),
            "project": str(data.iloc[idx]["project"]),
            "fold_id": fold_id,
            "y_true": y[idx],
            "prediction": label,
            "setting": setting,
            "experiment_id": config.run_id,
            "model_id": config.model_id,
            "model_revision": config.model_revision or "UNPINNED",
            "train_seconds_fold": round(seconds, 3),
            "status": "completed",
        })
    frame = pd.DataFrame(rows)
    fold_path = run_dir / f"rq3_setfit_{setting}_fold{fold_id}.csv"
    frame.to_csv(fold_path, index=False)
    return frame, {"setting": setting, "fold_id": fold_id, "train_n": len(train_idx),
                   "test_n": len(test_idx), "train_seconds": round(seconds, 3),
                   "predictions_file": fold_path.name}


def save_completed_setting(data: pd.DataFrame, mapping: pd.DataFrame,
                           setting: str, frames: list[pd.DataFrame], run_dir: Path) -> dict[str, Any]:
    result = pd.concat(frames, ignore_index=True)
    if len(result) != len(data) or result["url"].nunique() != len(data):
        raise RuntimeError(f"OOF predictions incomplete for {setting}")
    check = data[["url", "project", "root_cause"]].merge(
        result[["url", "project", "fold_id", "y_true", "prediction"]],
        on=["url", "project"], how="left", validate="one_to_one"
    )
    if check["prediction"].isna().any():
        raise RuntimeError("OOF missing predictions")
    if (check["root_cause"] != check["y_true"]).any():
        raise RuntimeError("OOF true labels disagree with gold")
    if not np.array_equal(check["fold_id"].to_numpy(dtype=int),
                          mapping["fold_id"].to_numpy(dtype=int)):
        raise RuntimeError("OOF folds disagree with approved fold mapping")
    if not set(result["prediction"]).issubset(set(LABELS)):
        raise RuntimeError("OOF contains invalid predictions")
    # Gold-order output helps exact paired comparisons and reproducibility.
    ordering = pd.Series(range(len(data)), index=data["url"])
    result = result.sort_values("url", key=lambda series: series.map(ordering)).reset_index(drop=True)
    path = run_dir / f"rq3_setfit_{setting}.csv"
    result.to_csv(path, index=False)
    summary = {
        "macro_f1": float(f1_score(result["y_true"], result["prediction"], labels=list(LABELS), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(result["y_true"], result["prediction"])),
        "classification_report": classification_report(result["y_true"], result["prediction"], labels=list(LABELS), output_dict=True, zero_division=0),
        "n_reports": int(len(result)),
        "n_projects": int(result["project"].nunique()),
        "prediction_file": path.name,
        "predictions_sha256": sha256_file(path),
    }
    (run_dir / f"metrics_{setting}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def ensure_valid_run_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,99}", value):
        raise ValueError("--run-id must be 3-100 characters: letters, digits, hyphen, underscore")
    return value


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=GOLD_PATH)
    p.add_argument("--folds-file", type=Path, required=True, help="Approved canonical URL/project/fold_id mapping")
    p.add_argument("--export-folds-from", type=Path, help="Export CANDIDATE mapping from historical OOF and exit")
    p.add_argument("--compare-oof", action="append", default=[], type=Path,
                   help="Optional archived OOF CSV with url, project, fold_id to audit split differences")
    p.add_argument("--check-only", action="store_true", help="Validate input and folds; do not train")
    p.add_argument("--setting", choices=("normal", "masked", "both"), default="both")
    p.add_argument("--run-id", type=str, help="Required for training; written under new non-overwriting directory")
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    p.add_argument("--model-id", type=str, default=MODEL_ID)
    p.add_argument("--model-revision", type=str, default="", help="Pinned HF commit SHA strongly recommended")
    p.add_argument("--text-columns", nargs="+", default=list(TEXT_COLUMNS))
    p.add_argument("--lexicon-path", type=Path, default=LEXICON_PATH)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--num-epochs", type=int, default=1)
    p.add_argument("--num-iterations", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--samples-per-label", type=int, default=2)
    opts = p.parse_args(argv)
    for key in ("num_epochs", "num_iterations", "batch_size", "samples_per_label"):
        if getattr(opts, key) < 1:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if opts.seed < 0:
        p.error("--seed must be nonnegative")
    if opts.run_id:
        ensure_valid_run_id(opts.run_id)
    text_columns = tuple(opts.text_columns)
    data = pd.read_csv(opts.data)
    validate_gold(data, text_columns)

    if opts.export_folds_from:
        export_candidate_mapping(data, opts.export_folds_from, opts.folds_file)
        return

    mapping = validate_fold_mapping(data, read_mapping_file(opts.folds_file))
    print(f"VALID canonical mapping: {len(mapping)} reports, {data.project.nunique()} projects")
    print("Fold sizes:", mapping["fold_id"].value_counts().sort_index().to_dict())
    compare_historical_folds(mapping, data, opts.compare_oof)
    if opts.check_only:
        if opts.setting in ("masked", "both"):
            _, lex_hash, keyword_count = read_keyword_masker(opts.lexicon_path)
            print(f"Mask lexicon: {keyword_count} frozen keywords, SHA256={lex_hash}")
        print("CHECK PASSED. No training or output file writes performed.")
        return
    if not opts.run_id:
        p.error("--run-id is mandatory for training")

    settings = ("normal", "masked") if opts.setting == "both" else (opts.setting,)
    text = texts_from_columns(data, text_columns)
    keyword_meta = None
    mask_func = None
    if "masked" in settings:
        mask_func, lex_hash, keyword_count = read_keyword_masker(opts.lexicon_path)
        keyword_meta = {"lexicon_path": str(opts.lexicon_path),
                        "lexicon_sha256": lex_hash, "selection_keyword_count": keyword_count,
                        "masking_module": "src.masking",
                        "masking_code_sha256": sha256_file(Path("src/masking.py")) if Path("src/masking.py").is_file() else "NOT_AVAILABLE"}
    inputs = {"normal": text}
    if mask_func is not None:
        inputs["masked"] = [mask_func(value) for value in text]
        if not any(a != b for a, b in zip(text, inputs["masked"])):
            raise ValueError("Masking changed no reports; verify the lexicon and masker")

    run_dir = opts.output_root / opts.run_id
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}; use a new --run-id")
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": opts.run_id,
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gold_path": str(opts.data),
        "gold_sha256": sha256_file(opts.data),
        "folds_file": str(opts.folds_file),
        "folds_sha256": sha256_file(opts.folds_file),
        "n_reports": int(len(data)),
        "n_projects": int(data.project.nunique()),
        "fold_sizes": {str(k): int(v) for k, v in mapping.fold_id.value_counts().sort_index().items()},
        "model_id": opts.model_id,
        "model_revision": opts.model_revision or "UNPINNED; NOT FULLY REPRODUCIBLE",
        "seed": opts.seed,
        "training": {"trainer": "setfit.Trainer", "num_epochs": opts.num_epochs,
                     "num_iterations": opts.num_iterations, "batch_size": opts.batch_size,
                     "samples_per_label": opts.samples_per_label,
                     "sampling_note": "num_iterations explicitly set; do not claim oversampling strategy"},
        "labels": list(LABELS),
        "text_columns": list(text_columns),
        "setting": opts.setting,
        "masking": keyword_meta,
        "normal_text_sha256": sha256_string("\n".join(text)),
        "masked_text_sha256": sha256_string("\n".join(inputs["masked"])) if "masked" in inputs else None,
        "python": platform.python_version(),
        "versions": versions(),
        "git": get_git_info(),
        "script_sha256": sha256_file(Path(__file__)),
        "fold_runs": [],
        "metrics": {},
    }
    manifest_path = run_dir / "manifest.json"
    def persist() -> None:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    persist()
    folds = make_folds(mapping)
    try:
        for setting in settings:
            fold_frames = []
            for fold in folds:
                frame, detail = run_fold(data, inputs[setting], fold, setting, opts, run_dir)
                fold_frames.append(frame)
                manifest["fold_runs"].append(detail)
                persist()
            manifest["metrics"][setting] = save_completed_setting(data, mapping, setting, fold_frames, run_dir)
            persist()
        manifest["status"] = "completed"
        persist()
        print(f"RUN COMPLETED: {run_dir}")
        for setting in settings:
            print(f"  {setting}: macro-F1 {manifest['metrics'][setting]['macro_f1']:.4f}; "
                  f"accuracy {manifest['metrics'][setting]['accuracy']:.4f}")
    except Exception as exc:
        manifest["status"] = "FAILED; saved outputs are incomplete"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        persist()
        raise


if __name__ == "__main__":
    main()
