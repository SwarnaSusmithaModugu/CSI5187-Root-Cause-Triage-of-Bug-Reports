
"""Nested grouped-CV hybrid text, keyword, and structure model."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.masking import load_selection_keywords, mask
from src.stats import mcnemar_test


SEED = 42
LABELS = ["concurrency", "memory", "semantic"]
RESULTS_DIR = Path("results/rq3/tables")

CONC_KW = re.compile(
    r"(race|deadlock|synchroniz|concurren|lock|atomic|thread|volatile)",
    re.I,
)

MEM_KW = re.compile(
    r"(leak|null|npe|memory|heap|buffer|oom|gc|allocate|dereference)",
    re.I,
)

EXC = re.compile(r"\b([A-Z][A-Za-z]+(Exception|Error))\b")


def assemble(data, regex, masked):
    """Build text and numeric features for the selected information setting."""

    base = (
        data["title"].fillna("")
        + " "
        + data["description_clean"].fillna("")
        + " "
        + data["comments_model"].fillna("")
    )

    text = base.apply(
        lambda value: mask(value, regex)
    ) if masked else base

    output = pd.DataFrame({"text": text.values})

    # Use the actual canonical columns in gold_v1.csv.
    output["has_stack"] = data["has_stack"].astype(float).values
    output["has_code"] = data["has_code"].astype(float).values

    output["loglen"] = np.log1p(
        data["description_clean"].fillna("").str.len().values
    )

    output["n_comments"] = np.log1p(
        data["n_comments_prefix"].fillna(0).values
    )

    numeric = [
        "has_stack",
        "has_code",
        "loglen",
        "n_comments",
    ]

    # These additional keyword features are excluded in masked mode.
    if not masked:
        output["kw_conc"] = base.apply(
            lambda value: int(bool(CONC_KW.search(value)))
        ).values

        output["kw_mem"] = base.apply(
            lambda value: int(bool(MEM_KW.search(value)))
        ).values

        output["has_exc"] = base.apply(
            lambda value: int(bool(EXC.search(value)))
        ).values

        numeric += ["kw_conc", "kw_mem", "has_exc"]

    return output, numeric


def make_pipe(numeric_columns):
    transformer = ColumnTransformer(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=3,
                    sublinear_tf=True,
                    stop_words="english",
                ),
                "text",
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                ),
                "text",
            ),
            (
                "num",
                StandardScaler(with_mean=False),
                numeric_columns,
            ),
        ]
    )

    return Pipeline(
        [
            ("feats", transformer),
            ("clf", LinearSVC(random_state=SEED)),
        ]
    )


def run(data, regex, masked, tag):
    features, numeric = assemble(data, regex, masked)

    labels = data["root_cause"].values
    groups = data["project"].values

    outer = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    predictions = np.empty(len(labels), dtype=object)

    for fold, (train, test) in enumerate(
        outer.split(features, labels, groups),
        start=1,
    ):
        print(f"[{tag}] Running outer fold {fold}/5")

        inner = StratifiedGroupKFold(
            n_splits=4,
            shuffle=True,
            random_state=SEED,
        )

        search = GridSearchCV(
            make_pipe(numeric),
            {"clf__C": [0.25, 0.5, 1, 2]},
            cv=inner,
            scoring="f1_macro",
            n_jobs=-1,
        )

        search.fit(
            features.iloc[train],
            labels[train],
            groups=groups[train],
        )

        predictions[test] = search.predict(
            features.iloc[test]
        )

        print(f"[{tag}] Best parameters: {search.best_params_}")

    macro = f1_score(
        labels,
        predictions,
        average="macro",
    )

    per_class = dict(
        zip(
            LABELS,
            f1_score(
                labels,
                predictions,
                average=None,
                labels=LABELS,
            ).round(3),
        )
    )

    print(
        f"[{tag}] Hybrid macro-F1={macro:.3f} "
        f"per-class={per_class}"
    )

    print(
        confusion_matrix(
            labels,
            predictions,
            labels=LABELS,
        )
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = pd.DataFrame(
        {
            "hybrid": predictions,
            "y": labels,
        }
    )

    output.to_csv(
        RESULTS_DIR / f"rq3_oof_hybrid_{tag}.csv",
        index=False,
    )

    print(
        f"[{tag}] Saved: "
        f"results/rq3/tables/rq3_oof_hybrid_{tag}.csv"
    )

    return predictions


def main():
    data = pd.read_csv(
        "data/processed/gold_v1.csv"
    )

    required_columns = [
        "title",
        "description_clean",
        "comments_model",
        "has_stack",
        "has_code",
        "n_comments_prefix",
        "root_cause",
        "project",
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required Gold v1 columns: {missing}"
        )

    if data[required_columns].isnull().any().any():
        print(
            "Warning: Required columns contain missing values. "
            "Text and comment-count fields will use their "
            "existing fillna handling."
        )

    # Verify the structural features are populated.
    print("=== Structural feature distributions ===")
    print(data["has_code"].value_counts(dropna=False))
    print(data["has_stack"].value_counts(dropna=False))

    # Confirm that both settings use the same Gold v1 rows.
    print("\nDataset rows:", len(data))
    print("Projects:", data["project"].nunique())
    print("\nClass distribution:")
    print(data["root_cause"].value_counts())

    _, regex = load_selection_keywords()

    print("\n=== NORMAL: CORRECTED HYBRID ===")

    normal = run(
        data,
        None,
        False,
        "normal_corrected",
    )

    print("\n=== KEYWORD MASKED: CORRECTED HYBRID ===")

    run(
        data,
        regex,
        True,
        "masked_corrected",
    )

    # Compare corrected normal hybrid predictions with
    # the existing classical SVM predictions.
    plain_path = RESULTS_DIR / "rq3_oof_normal.csv"

    if plain_path.exists():
        plain = pd.read_csv(plain_path)

        if len(plain) != len(data):
            raise ValueError(
                "Classical OOF file and Gold v1 have "
                "different row counts."
            )

        if not np.array_equal(
            plain["y"].values,
            data["root_cause"].values,
        ):
            raise ValueError(
                "Classical OOF labels do not align with "
                "the current Gold v1 row order."
            )

        hybrid_correct = normal == data["root_cause"].values
        svm_correct = (
            plain["svm"].values == data["root_cause"].values
        )

        result = mcnemar_test(
            hybrid_correct,
            svm_correct,
        )

        print(
            "\n[normal] Corrected hybrid vs classical SVM "
            f"McNemar exact p={result.pvalue:.4f}"
        )

    else:
        print(
            "\nClassical normal OOF file not found. "
            "Skipping paired comparison."
        )

    print("\nReference values are historical comparisons, "
          "not performance targets.")

    print(
        "Evaluation: project-grouped OOF estimates, "
        "not an untouched independent test."
    )


if __name__ == "__main__":
    main()
