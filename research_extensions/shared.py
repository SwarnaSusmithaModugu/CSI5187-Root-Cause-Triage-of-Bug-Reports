from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd

LABELS = ["concurrency", "memory", "semantic"]
SEED = 42


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_string(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def require_columns(df: pd.DataFrame, columns, source="data"):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{source}: missing required columns: {missing}. Do not zero-fill.")


def load_gold(path):
    df = pd.read_csv(path, keep_default_na=False)
    require_columns(df, ["url", "project", "root_cause", "title", "description_clean"], str(path))
    if df.url.isna().any() or df.url.eq("").any() or df.url.duplicated().any():
        raise ValueError("Gold URLs must be nonempty and unique")
    if df.project.eq("").any() or df.root_cause.eq("").any():
        raise ValueError("Gold projects/labels must not be empty")
    invalid = set(df.root_cause) - set(LABELS)
    if invalid:
        raise ValueError(f"Unknown gold categories: {invalid}")
    df["text"] = df["title"].astype(str) + "\n" + df["description_clean"].astype(str)
    return df


def load_canonical_folds(path, gold):
    folds = pd.read_csv(path, keep_default_na=False)
    require_columns(folds, ["url", "project", "fold"], str(path))
    if folds.url.duplicated().any():
        raise ValueError("Duplicate URLs in folds")
    if set(gold.url) != set(folds.url):
        raise ValueError("Fold mapping URL cohort does not match gold exactly")
    merged = gold[["url", "project"]].merge(folds, on="url", validate="one_to_one", suffixes=("_gold", "_fold"))
    if not (merged.project_gold == merged.project_fold).all():
        raise ValueError("Project mismatch between gold and folds")
    if merged.groupby("project_gold").fold.nunique().max() != 1:
        raise ValueError("Project appears in multiple held-out folds")
    if len(merged.fold.unique()) != 5:
        raise ValueError("Expected exactly five frozen outer folds")
    return gold.merge(folds[["url", "fold"]], on="url", validate="one_to_one")
