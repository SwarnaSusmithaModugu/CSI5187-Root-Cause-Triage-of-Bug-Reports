import argparse
import hashlib
import json
import math
import re
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

CLASSES = ["concurrency", "memory", "semantic"]
CONDS = ["full_normal", "full_masked", "report_normal", "report_masked"]
GOLD_SHA = "5ae3365e515e22ceb986859cb84c65a2b1d376872bd11a804033eeebf505da8e"
FOLD_SHA = "8b73d39e6d9125366db2a59656207d82e42fb32dd95641a7cba7ece5c62ff95c"
MASK_SHA = "31d80171d2e173298d0a1dce838c215e96daf95df35fc517e756ab627ce3699f"
LEX_SHA = "04f36a0650a84d9b9114ee04b76447c132e1cab6c3876c271ec8c75eadc0705e"
REQUIRED = {"manifest.json", "summary_metrics.csv"} | {c + ".csv" for c in CONDS} | {
    c + "_metrics.json" for c in CONDS
}
FIELDS = set(
    "url project fold_id y_true setting prediction status raw_output input_sha256 input_tokens raw_chars used_chars was_truncated comment_chars_visible latency_seconds model_revision prompt_sha256 timestamp_utc".split()
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fsha(p):
    return sha(Path(p).read_bytes())


def check(ok, msg):
    if not bool(ok):
        raise ValueError(msg)


def near(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)


def table(p):
    return pd.read_csv(p, keep_default_na=False, dtype=str)


def extract(zpath, stage):
    with zipfile.ZipFile(zpath) as z:
        found = {}
        for i in z.infolist():
            p = PurePosixPath(i.filename.replace("\\", "/"))
            check(
                not p.is_absolute() and ".." not in p.parts and ":" not in str(p),
                "unsafe archive path",
            )
            check(not stat.S_ISLNK(i.external_attr >> 16), "symlink in ZIP")
            if i.is_dir() or p.name not in REQUIRED:
                continue
            check(p.name not in found, f"duplicate basename {p.name}")
            check(i.file_size <= 25_000_000, "oversize file")
            found[p.name] = i
        check(set(found) == REQUIRED, f"missing artifacts: {REQUIRED - set(found)}")
        for name, i in found.items():
            with z.open(i) as src, (stage / name).open("xb") as out:
                shutil.copyfileobj(src, out)


def validate(stage, gold, folds, masking, lexicon):
    m = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
    for p, key, expected in [
        (gold, "gold_sha256", GOLD_SHA),
        (folds, "canonical_folds_sha256", FOLD_SHA),
        (masking, "masking_sha256", MASK_SHA),
        (lexicon, "lexicon_sha256", LEX_SHA),
    ]:
        check(
            fsha(p) == expected == m[key],
            f"hash mismatch: {key}; review provenance, do not bypass",
        )
    check(m["protocol"] == "CSI5187_QWEN3_8B_COLAB_V1", "unexpected protocol")
    check(
        m["model_id"] == "Qwen/Qwen3-8B"
        and bool(re.fullmatch(r"[0-9a-f]{40}", m["revision"])),
        "model/revision mismatch",
    )
    check(
        m["prompt_sha256"] == sha(m["prompt"].encode("utf-8")),
        "prompt hash mismatch",
    )
    check(set(m["settings"]) == set(CONDS), "settings mismatch")
    check(
        m["max_chars"] == 5000
        and m["max_total_input_tokens"] == 2048
        and m["max_new_tokens"] == 16,
        "input/output limits differ",
    )
    check(
        m["non_thinking"] is True and m["do_sample"] is False and m["seed"] == 42,
        "decode settings differ",
    )
    check(
        m["input_fields_by_scope"]
        == {
            "full": ["title", "description_clean", "comments_model"],
            "report": ["title", "description_clean"],
        },
        "field policy differs",
    )
    g, f = table(gold), table(folds)
    for d in (g, f):
        check(len(d) == 369 and d.url.is_unique, "gold/fold identity")
    check(set(g.url) == set(f.url), "gold/fold URL mismatch")
    check(
        g.root_cause.value_counts().to_dict()
        == {"semantic": 126, "concurrency": 122, "memory": 121},
        "gold classes",
    )
    check(
        g.project.nunique() == 61 and f.groupby("project").fold_id.nunique().max() == 1,
        "project grouping",
    )
    check(f.fold_id.value_counts().to_dict() == {"1": 85, "2": 69, "3": 67, "4": 68, "5": 80}, "fold counts")
    ref = g[["url", "project", "root_cause"]].merge(
        f[["url", "project", "fold_id"]],
        on="url",
        validate="one_to_one",
        suffixes=("", "_fold"),
    )
    check(ref.project.eq(ref.project_fold).all(), "gold project mismatch")
    records = []
    for c in CONDS:
        d = table(stage / (c + ".csv"))
        check(
            set(d.columns) == FIELDS and len(d) == 369 and d.url.is_unique and set(d.url) == set(g.url),
            f"{c}: schema/coverage",
        )
        j = d.merge(ref, on="url", validate="one_to_one", suffixes=("", "_ref"))
        for left, right in [("project", "project_ref"), ("fold_id", "fold_id_ref"), ("y_true", "root_cause")]:
            check(j[left].eq(j[right]).all(), f"{c}: {left} mismatch")
        check(
            d.setting.eq(c).all()
            and d.model_revision.eq(m["revision"]).all()
            and d.prompt_sha256.eq(m["prompt_sha256"]).all(),
            f"{c}: mixed run",
        )
        p = d.raw_output.str.strip().str.lower()
        valid = p.isin(CLASSES)
        check(d.status.eq(valid.map({True: "valid", False: "invalid"})).all(), f"{c}: status mismatch")
        check(d.prediction.eq(p.where(valid, "")).all(), f"{c}: prediction mismatch")
        check(d.input_sha256.str.fullmatch("[0-9a-f]{64}").all(), f"{c}: invalid hash")
        raw = pd.to_numeric(d.raw_chars)
        used = pd.to_numeric(d.used_chars)
        tok = pd.to_numeric(d.input_tokens)
        trunc = d.was_truncated.str.lower()
        comments = pd.to_numeric(d.comment_chars_visible)
        latency = pd.to_numeric(d.latency_seconds)
        check(
            (
                (used >= 0)
                & (used <= raw)
                & (used <= m["max_chars"])
                & (tok > 0)
                & (tok <= m["max_total_input_tokens"])
            ).all(),
            f"{c}: input sizes",
        )
        check(
            trunc.eq((used < raw).map({True: "true", False: "false"})).all(),
            f"{c}: truncation flags",
        )
        check(
            ((comments >= 0) & (comments <= used)).all()
            and (c.startswith("full") or comments.eq(0).all()),
            f"{c}: comment visibility",
        )
        check(latency.map(math.isfinite).all() and latency.ge(0).all(), f"{c}: latency")
        y = d.y_true
        pred = d.prediction.where(valid, "__invalid__")
        per = dict(
            zip(CLASSES, f1_score(y, pred, labels=CLASSES, average=None, zero_division=0))
        )
        r = {
            "condition": c,
            "n": 369,
            "macro_f1": float(
                f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)
            ),
            "accuracy": float(accuracy_score(y, pred)),
            "invalid": int((~valid).sum()),
            "truncated": int(trunc.eq("true").sum()),
            "reports_with_visible_comments": int(comments.gt(0).sum()),
            "total_inference_seconds": float(latency.sum()),
        }
        old = json.loads((stage / (c + "_metrics.json")).read_text(encoding="utf-8"))
        check(
            old["condition"] == c and all(near(v, old[k]) for k, v in r.items() if k != "condition"),
            f"{c}: metrics JSON mismatch",
        )
        check(
            set(old["class_f1"]) == set(CLASSES)
            and all(near(v, old["class_f1"][k]) for k, v in per.items()),
            f"{c}: class F1 mismatch",
        )
        r.update({f"f1_{k}": float(v) for k, v in per.items()})
        r["mcc_with_invalid_as_fourth_prediction_label"] = float(
            matthews_corrcoef(y, pred)
        )
        r["status"] = (
            "historical_placeholder"
            if c.endswith("masked")
            else "normal_verified_metadata_pending_input_replay"
        )
        records.append(r)
    summary = table(stage / "summary_metrics.csv")
    check(
        len(summary) == 4 and summary.condition.is_unique and set(summary.condition) == set(CONDS),
        "summary condition mismatch",
    )
    for r in records:
        old = summary.set_index("condition").loc[r["condition"]]
        for k in [
            "n",
            "macro_f1",
            "accuracy",
            "invalid",
            "truncated",
            "reports_with_visible_comments",
            "total_inference_seconds",
        ]:
            check(near(old[k], r[k]), f'summary mismatch {r["condition"]}:{k}')
    return records, m


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--zip", required=True, type=Path)
    a.add_argument("--gold", required=True, type=Path)
    a.add_argument("--folds", required=True, type=Path)
    a.add_argument("--masking", required=True, type=Path)
    a.add_argument("--lexicon", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    x = a.parse_args()
    check(not x.out.exists(), "destination exists; never overwrite")
    stage = x.out.with_name(x.out.name + ".staging")
    stage.mkdir(parents=True, exist_ok=False)
    try:
        extract(x.zip, stage)
        records, m = validate(stage, x.gold, x.folds, x.masking, x.lexicon)
        hashes = {p.name: fsha(p) for p in sorted(stage.iterdir())}
        pd.DataFrame(records).to_csv(stage / "recomputed_metrics.csv", index=False)
        (stage / "import_audit.json").write_text(
            json.dumps(
                {
                    "zip_sha256": fsha(x.zip),
                    "files_sha256": hashes,
                    "model_revision": m["revision"],
                    "status": "metadata_and_metrics_pass_input_replay_pending",
                    "limitations": [
                        "No model/tokenizer replay performed",
                        "Masked placeholder is historical only",
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        check(not x.out.exists(), "destination appeared during validation")
        stage.rename(x.out)
    except Exception:
        print("IMPORT FAILED; inspect private staging folder; no final run promoted.")
        raise
    print("Imported with preserved bytes:", x.out)


if __name__ == "__main__":
    main()
