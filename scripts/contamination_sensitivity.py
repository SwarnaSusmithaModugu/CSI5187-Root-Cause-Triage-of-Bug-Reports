"""Re-evaluate saved predictions after a fixed evaluation-only exclusion."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    matthews_corrcoef, recall_score, roc_auc_score,
)

from scripts.repair_human_crosscheck import crosscheck
from src.rq2_diagnostics import bootstrap_error_difference
from src.rq2_eval import aurc, err_at, paired_project_delta
from src.rq3_hybrid_deletion import frozen_hashes


ROOT = Path("results/sensitivity/contamination_exclusion_v3")
EXCLUSIONS = Path("results/sensitivity/contamination_exclusion_v1/excluded_urls.csv")
GOLD = Path("data/processed/gold_v1.csv")
ANNOTATIONS = Path("data/interim/sufficiency_labels.csv")
INPUTS = Path("local_only/repair_inputs_hybrid_structural_fixed_v2.csv")
LABELS = ["concurrency", "memory", "semantic"]
INVALID = "__invalid__"
PREDICTIONS = {
    "hybrid_fixed_normal": Path("results/rq3/runs/rq3_hybrid_fixed_structural_v2_normal/predictions.csv"),
    "hybrid_fixed_delete": Path("results/rq3/runs/rq3_hybrid_fixed_structural_v2_delete/predictions.csv"),
    "hybrid_historical_normal": Path("results/rq3/tables/rq3_oof_hybrid_structural_corrected_normal.csv"),
    "hybrid_historical_masked": Path("results/rq3/tables/rq3_oof_hybrid_structural_corrected_masked.csv"),
    "setfit_normal": Path("results/rq3/setfit_verified/setfit_canonical_normal/rq3_setfit_normal.csv"),
    "setfit_masked": Path("results/rq3/setfit_verified/setfit_canonical_masked/rq3_setfit_masked.csv"),
    "qwen_full_normal": Path("results/rq3/runs/qwen3_8b_zeroshot_colab_v1/full_normal.csv"),
    "qwen_full_masked": Path("results/rq3/runs/qwen3_8b_zeroshot_colab_v1/full_masked.csv"),
    "qwen_report_normal": Path("results/rq3/runs/qwen3_8b_zeroshot_colab_v1/report_normal.csv"),
    "qwen_report_masked": Path("results/rq3/runs/qwen3_8b_zeroshot_colab_v1/report_masked.csv"),
}
RQ2_ALL = Path("results/rq2_oof.csv")
RQ2_SUBSET = Path("results/rq2_evaluation_subset.csv")
RQ4 = Path("results/rq4/v2/reveal_predictions.csv")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classification(y, prediction):
    y = np.asarray(y)
    prediction = np.asarray(prediction)
    if not set(y).issubset(LABELS) or not set(prediction).issubset(LABELS + [INVALID]):
        raise ValueError("Unexpected truth or prediction label")
    values = {
        "macro_f1": f1_score(y, prediction, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, prediction, labels=LABELS, average="weighted", zero_division=0),
        "accuracy": accuracy_score(y, prediction),
        "mcc": matthews_corrcoef(y, prediction),
        "invalid": int(np.count_nonzero(prediction == INVALID)),
    }
    per_class = f1_score(y, prediction, labels=LABELS, average=None, zero_division=0)
    values.update({f"f1_{label}": score for label, score in zip(LABELS, per_class)})
    return values


def paired_interval(first, second, *, seed, resamples, multinomial=False):
    paired = first.merge(second, on="url", validate="one_to_one", suffixes=("_a", "_b"))
    if len(paired) != len(first) or len(paired) != len(second):
        raise ValueError("Paired prediction URLs do not match")
    if not paired.project_a.eq(paired.project_b).all() or not paired.y_true_a.eq(paired.y_true_b).all():
        raise ValueError("Paired project or truth mismatch")
    projects = sorted(paired.project_a.unique())
    if len(projects) < 2:
        raise ValueError("Project bootstrap requires at least two projects")
    labels = LABELS + [INVALID]
    matrices = []
    for column in ("prediction_a", "prediction_b"):
        matrices.append(np.stack([
            confusion_matrix(part.y_true_a, part[column], labels=labels)
            for _, part in paired.groupby("project_a", sort=True)
        ]))
    rng = np.random.default_rng(seed)
    if multinomial:
        counts = rng.multinomial(len(projects), np.full(len(projects), 1 / len(projects)), size=resamples)
    else:
        sample = rng.integers(len(projects), size=(resamples, len(projects)))
        counts = np.stack([np.bincount(row, minlength=len(projects)) for row in sample])
    differences = []
    for matrix in matrices:
        total = np.einsum("rp,pij->rij", counts, matrix)
        tp = np.diagonal(total, axis1=1, axis2=2)[:, :3]
        denominator = total[:, :3, :].sum(axis=2) + total[:, :, :3].sum(axis=1)
        scores = np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0)
        differences.append(scores.mean(axis=1))
    delta = differences[1] - differences[0]
    return tuple(float(x) for x in np.quantile(delta, [0.025, 0.975]))


def cohort(frame, label_column):
    counts = frame[label_column].value_counts()
    return {"n": len(frame), "projects": frame.project.nunique(),
            **{f"n_{label}": int(counts.get(label, 0)) for label in LABELS}}


def load_predictions(path, gold):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    if len(data) != 369 or not data.url.is_unique:
        raise ValueError(f"Expected 369 unique prediction URLs: {path}")
    reference = gold[["url", "project", "root_cause"]].rename(columns={"root_cause": "reference"})
    data = data.merge(reference, on=["url", "project"], validate="one_to_one")
    if len(data) != 369 or not data.y_true.eq(data.reference).all():
        raise ValueError(f"Prediction labels or projects disagree with gold: {path}")
    if "status" in data and data.status.isin(["valid", "invalid"]).all():
        data.loc[data.status.eq("invalid"), "prediction"] = INVALID
    if not data.prediction.isin(LABELS + [INVALID]).all():
        raise ValueError(f"Unexpected prediction value: {path}")
    return data[["url", "project", "y_true", "prediction"]]


def paired_record(name, first, second, excluded, seed, resamples):
    rows = []
    for cohort_name in ("original", "excluded"):
        a = first if cohort_name == "original" else first[~first.url.isin(excluded)]
        b = second if cohort_name == "original" else second[~second.url.isin(excluded)]
        low, high = paired_interval(a, b, seed=seed, resamples=resamples,
                                    multinomial=name.startswith("qwen_"))
        delta = classification(b.y_true, b.prediction)["macro_f1"] - classification(a.y_true, a.prediction)["macro_f1"]
        rows.append({"comparison": name, "cohort": cohort_name, "n": len(a),
                     "macro_f1_delta": delta, "ci_low": low, "ci_high": high,
                     "seed": seed, "resamples": resamples})
    return rows


def rq2_statistics(frame):
    truth = frame.sufficient.astype(int).to_numpy()
    prob = frame.p_sufficient.astype(float).to_numpy()
    confidence = frame.confidence.astype(float).to_numpy()
    correct = frame.correct.astype(int).to_numpy()
    hard = (prob >= 0.5).astype(int)
    results = {
        "root_cause_macro_f1": f1_score(frame.y, frame.pred, average="macro"),
        "sufficient_f1": f1_score(truth, hard, zero_division=0),
        "sufficiency_roc_auc": roc_auc_score(truth, prob),
        "insufficient_recall": recall_score(1 - truth, 1 - hard, zero_division=0),
        "insufficient_average_precision": average_precision_score(1 - truth, 1 - prob),
        "always_sufficient_f1": 2 * truth.sum() / (len(truth) + truth.sum()),
        "correctness_roc_auc_confidence": roc_auc_score(correct, confidence),
        "correctness_roc_auc_sufficiency": roc_auc_score(correct, prob),
        "confidence_sufficiency_spearman": spearmanr(confidence, prob).statistic,
    }
    for label, name in ((0, "insufficient"), (1, "sufficient")):
        group = correct[truth == label]
        if not len(group):
            raise ValueError(f"No {name} annotations")
        results[f"{name}_n"] = len(group)
        results[f"{name}_errors"] = int((1 - group).sum())
        results[f"{name}_error_rate"] = float(1 - group.mean())
    results["insufficient_minus_sufficient_error_rate"] = (
        results["insufficient_error_rate"] - results["sufficient_error_rate"]
    )
    for name, score in (("confidence", confidence), ("sufficiency", prob),
                        ("combined", confidence * prob)):
        results[f"{name}_aurc"] = aurc(score, correct)
        for coverage in (0.9, 0.8, 0.7):
            results[f"{name}_error_at_{int(coverage * 100)}"] = err_at(score, correct, coverage)
    return results


def main():
    frozen_hashes()
    paths = [GOLD, EXCLUSIONS, ANNOTATIONS, INPUTS, RQ2_ALL, RQ2_SUBSET, RQ4, *PREDICTIONS.values()]
    hashes = {str(path).replace("\\", "/"): digest(path) for path in paths}
    outfiles = [ROOT / name for name in ("cohorts.csv", "classification_metrics.csv",
                "paired_macro_f1.csv", "rq2_metrics.csv", "rq2_paired_aurc.csv",
                "rq2_human_crosscheck.csv", "metric_changes.csv", "manifest.json")]
    if ROOT.exists():
        raise FileExistsError("Sensitivity output already exists; choose a fresh run ID")
    excluded = set(pd.read_csv(EXCLUSIONS).url)
    if len(excluded) != 3:
        raise ValueError("Frozen exclusion list must contain exactly three unique URLs")
    gold = pd.read_csv(GOLD, dtype=str, keep_default_na=False)
    if len(gold) != 369 or not gold.url.is_unique or not excluded.issubset(set(gold.url)):
        raise ValueError("Exclusions do not match frozen gold")
    datasets = {name: load_predictions(path, gold) for name, path in PREDICTIONS.items()}
    records, paired = [], []
    for name, frame in datasets.items():
        for scope in ("original", "excluded"):
            part = frame if scope == "original" else frame[~frame.url.isin(excluded)]
            records.append({"family": "RQ3", "condition": name, "cohort": scope,
                            **cohort(part, "y_true"), **classification(part.y_true, part.prediction)})
    comparisons = [
        ("hybrid_fixed_delete_minus_normal", "hybrid_fixed_normal", "hybrid_fixed_delete", 42, 5000),
        ("hybrid_historical_normal_minus_masked", "hybrid_historical_masked", "hybrid_historical_normal", 42, 5000),
        ("setfit_normal_minus_masked", "setfit_masked", "setfit_normal", 42, 5000),
        ("qwen_full_minus_report_normal", "qwen_report_normal", "qwen_full_normal", 20261202, 10000),
        ("qwen_full_minus_report_masked", "qwen_report_masked", "qwen_full_masked", 20261202, 10000),
        ("qwen_full_normal_minus_masked", "qwen_full_masked", "qwen_full_normal", 20261202, 10000),
        ("qwen_report_normal_minus_masked", "qwen_report_masked", "qwen_report_normal", 20261202, 10000),
    ]
    for name, first, second, seed, n in comparisons:
        paired.extend(paired_record(name, datasets[first], datasets[second], excluded, seed, n))

    q4 = pd.read_csv(RQ4, dtype=str, keep_default_na=False)
    q4 = q4.merge(gold[["url", "project", "root_cause"]], on=["url", "project"], validate="many_to_one")
    if not q4.y_true.eq(q4.root_cause).all():
        raise ValueError("RQ4 prediction labels differ from gold")
    q4_sets = {}
    for condition, part in q4.groupby("condition"):
        if len(part) != 295 or not part.url.is_unique:
            raise ValueError(f"Invalid RQ4 condition: {condition}")
        q4_sets[condition] = part[["url", "project", "y_true", "prediction"]]
        for scope in ("original", "excluded"):
            block = part if scope == "original" else part[~part.url.isin(excluded)]
            records.append({"family": "RQ4", "condition": condition, "cohort": scope,
                            **cohort(block, "y_true"), **classification(block.y_true, block.prediction)})
    if len(q4_sets) != 16:
        raise ValueError("Expected 16 frozen RQ4 conditions")
    for scope in ("original", "excluded"):
        seeds = [row for row in records if row["family"] == "RQ4"
                 and row["cohort"] == scope and row["condition"].startswith("B1_seed_")]
        if len(seeds) != 10:
            raise ValueError("Expected ten frozen random-reveal seeds")
        seed_frame = pd.DataFrame(seeds)
        summary = seeds[0].copy()
        summary["condition"] = "B1_random_10_seed_mean"
        for column in ("macro_f1", "weighted_f1", "accuracy", "mcc",
                       *(f"f1_{label}" for label in LABELS)):
            summary[column] = seed_frame[column].mean()
        records.append(summary)
    paired.extend(paired_record("rq4_b3_minus_b0", q4_sets["B0_no_reveal"],
                                q4_sets["B3_same_type_control"], excluded, 42, 5000))

    annotations = pd.read_csv(ANNOTATIONS, dtype=str, keep_default_na=False)
    subset = pd.read_csv(RQ2_SUBSET, dtype=str, keep_default_na=False)
    all_oof = pd.read_csv(RQ2_ALL, dtype=str, keep_default_na=False)
    if len(subset) != 201 or len(all_oof) != 369 or not subset.url.is_unique or not all_oof.url.is_unique:
        raise ValueError("Invalid RQ2 saved cohorts")
    ref = gold.set_index("url").loc[all_oof.url]
    if not np.array_equal(ref.project.to_numpy(), all_oof.project.to_numpy()) or not np.array_equal(
        ref.root_cause.to_numpy(), all_oof.y.to_numpy()
    ):
        raise ValueError("RQ2 OOF URLs, projects or labels differ from frozen gold")
    saved_subset = all_oof.set_index("url").loc[subset.url]
    for column in ("project", "y", "pred", "correct", "confidence", "p_sufficient"):
        if not np.array_equal(saved_subset[column].to_numpy(), subset[column].to_numpy()):
            raise ValueError(f"RQ2 subset differs from saved OOF data: {column}")
    subset = subset.merge(annotations[["url", "sufficient"]], on="url", validate="one_to_one")
    if len(subset) != 201 or not subset.correct.astype(int).eq(subset.y.eq(subset.pred).astype(int)).all():
        raise ValueError("RQ2 annotations or correctness do not align")
    for scope in ("original", "excluded"):
        part = all_oof if scope == "original" else all_oof[~all_oof.url.isin(excluded)]
        records.append({"family": "RQ2", "condition": "root_cause_all", "cohort": scope,
                        **cohort(part, "y"), **classification(part.y, part.pred)})
    rq2_rows, rq2_paired, human_rows, cohort_rows = [], [], [], []
    inputs = pd.read_csv(INPUTS, dtype=str, keep_default_na=False)
    for scope in ("original", "excluded"):
        part = subset if scope == "original" else subset[~subset.url.isin(excluded)]
        cohort_rows.append({"family": "RQ2", "cohort": scope, **cohort(part, "y")})
        rq2_rows.append({"cohort": scope, "n": len(part), **rq2_statistics(part)})
        correct = part.correct.astype(int).to_numpy()
        confidence = part.confidence.astype(float).to_numpy()
        combined = confidence * part.p_sufficient.astype(float).to_numpy()
        obs, low, high = paired_project_delta(confidence, combined, correct, part.project.to_numpy(),
                                               metric="aurc", n_boot=2000, seed=42)
        rq2_paired.append({"cohort": scope, "n": len(part), "comparison": "confidence_minus_combined_aurc",
                           "delta": obs, "ci_low": low, "ci_high": high, "seed": 42, "resamples": 2000})
        diagnostic = part.assign(sufficient=part.sufficient.astype(int),
                                 error=1 - part.correct.astype(int))
        low, high, usable, invalid, projects = bootstrap_error_difference(diagnostic)
        rates = diagnostic.groupby("sufficient").error.mean()
        rq2_paired.append({"cohort": scope, "n": len(part),
                           "comparison": "insufficient_minus_sufficient_error_rate",
                           "delta": rates.loc[0] - rates.loc[1], "ci_low": low, "ci_high": high,
                           "seed": 42, "resamples": 2000, "usable": usable,
                           "invalid": invalid, "projects": projects})
        ann = annotations if scope == "original" else annotations[~annotations.url.isin(excluded)]
        human, _ = crosscheck(inputs, ann)
        human.insert(0, "cohort", scope)
        human_rows.append(human)

    frozen_hashes()
    if any(digest(Path(path)) != value for path, value in hashes.items()):
        raise ValueError("A sensitivity input changed during evaluation")
    classification_rows = pd.DataFrame(records)
    stats_rows = pd.DataFrame(rq2_rows)
    changes = []
    for (family, condition), group in classification_rows.groupby(["family", "condition"]):
        baseline = group.set_index("cohort").loc["original"]
        reduced = group.set_index("cohort").loc["excluded"]
        for metric in ("macro_f1", "weighted_f1", "accuracy", "mcc",
                       *(f"f1_{label}" for label in LABELS)):
            changes.append({"family": family, "condition": condition, "metric": metric,
                            "original": baseline[metric], "excluded": reduced[metric],
                            "excluded_minus_original": reduced[metric] - baseline[metric]})
    baseline = stats_rows.set_index("cohort").loc["original"]
    reduced = stats_rows.set_index("cohort").loc["excluded"]
    for metric in stats_rows.columns.difference(["cohort", "n"]):
        changes.append({"family": "RQ2", "condition": "annotated_subset", "metric": metric,
                        "original": baseline[metric], "excluded": reduced[metric],
                        "excluded_minus_original": reduced[metric] - baseline[metric]})
    ROOT.mkdir()
    pd.DataFrame(cohort_rows).to_csv(outfiles[0], index=False, mode="x")
    classification_rows.to_csv(outfiles[1], index=False, mode="x")
    pd.DataFrame(paired).to_csv(outfiles[2], index=False, mode="x")
    stats_rows.to_csv(outfiles[3], index=False, mode="x")
    pd.DataFrame(rq2_paired).to_csv(outfiles[4], index=False, mode="x")
    pd.concat(human_rows).to_csv(outfiles[5], index=False, mode="x")
    pd.DataFrame(changes).to_csv(outfiles[6], index=False, mode="x")
    manifest = {"run_id": ROOT.name, "method": "evaluation-only exclusion; no retraining",
                "excluded_urls_sha256": digest(EXCLUSIONS), "input_sha256": hashes,
                "script_sha256": digest(Path(__file__)), "primary_cohorts_unchanged": True,
                "training_time_contamination_removed": False,
                "bootstrap_sampling": "Qwen: multinomial over sorted projects; other macro-F1: integer draws"}
    with outfiles[7].open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print("Saved evaluation-only sensitivity outputs in", ROOT)


if __name__ == "__main__":
    main()
