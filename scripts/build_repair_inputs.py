import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.masking import load_selection_keywords
from src.repair_masking import keyword_features, transform


def build(gold: Path, folds: Path, pattern):
    g = pd.read_csv(gold, keep_default_na=False, dtype=str)
    f = pd.read_csv(folds, keep_default_na=False, dtype=str)
    assert len(g) == len(f) == 369 and g.url.is_unique and f.url.is_unique
    assert set(g.url) == set(f.url)
    d = g.merge(
        f[["url", "project", "fold_id"]],
        on="url",
        suffixes=("", "_fold"),
        validate="one_to_one",
    )
    assert d.project.eq(d.project_fold).all()
    assert d.groupby("project").fold_id.nunique().max() == 1
    assert d.root_cause.value_counts().to_dict() == {
        "semantic": 126,
        "concurrency": 122,
        "memory": 121,
    }
    for flag, text in (("has_code", "code_text"), ("has_stack", "stack_text")):
        values = d[flag].str.lower()
        if not values.isin(["true", "false"]).all():
            raise ValueError(f"Invalid frozen structural flag: {flag}")
        if not values.eq("true").eq(d[text].str.strip().ne("")).all():
            raise ValueError(f"Frozen structural flag does not match {text}: {flag}")

    out = []
    for r in d.itertuples(index=False):
        prefix = f"Title: {r.title}\n\nDescription: "
        report = prefix + r.description_clean
        full = report + "\n\nComments: " + r.comments_model
        rd = transform(report, pattern, "delete")
        fd = transform(full, pattern, "delete")
        deleted_prefix = transform(prefix, pattern, "delete")
        if not rd.startswith(deleted_prefix) or not fd.startswith(rd):
            raise ValueError("Deletion changed a formatted field boundary")
        deleted_description = rd[len(deleted_prefix):]
        assert not pattern.search(rd) and not pattern.search(fd), (
            "residual selection match; investigate before training"
        )
        assert "<KW>" not in rd and "<KW>" not in fd, (
            "literal placeholder in input; investigate"
        )
        present, count = keyword_features(report, pattern)
        report_delete_present, report_delete_count = keyword_features(rd, pattern)
        full_delete_present, full_delete_count = keyword_features(fd, pattern)
        if any((report_delete_present, report_delete_count,
                full_delete_present, full_delete_count)):
            raise ValueError("Deletion inputs contain selection-keyword features")
        out.append(
            dict(
                url=r.url,
                project=r.project,
                label=r.root_cause,
                fold_id=int(r.fold_id),
                title=r.title,
                description=r.description_clean,
                comments_model=r.comments_model,
                n_comments_prefix=int(r.n_comments_prefix),
                has_code=r.has_code,
                has_stack=r.has_stack,
                report_text=report,
                full_text=full,
                report_delete=rd,
                full_delete=fd,
                description_delete=deleted_description,
                kw_present=present,
                kw_count=count,
                report_delete_kw_present=report_delete_present,
                report_delete_kw_count=report_delete_count,
                full_delete_kw_present=full_delete_present,
                full_delete_kw_count=full_delete_count,
            )
        )
    return pd.DataFrame(out).sort_values("url")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--folds", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    assert not a.out.exists()
    assert (
        hashlib.sha256(a.gold.read_bytes()).hexdigest()
        == "5ae3365e515e22ceb986859cb84c65a2b1d376872bd11a804033eeebf505da8e"
    )
    assert (
        hashlib.sha256(a.folds.read_bytes()).hexdigest()
        == "8b73d39e6d9125366db2a59656207d82e42fb32dd95641a7cba7ece5c62ff95c"
    )

    lex = Path("data/raw/keywordSearch/constants.py")
    assert (
        hashlib.sha256(lex.read_bytes()).hexdigest()
        == "04f36a0650a84d9b9114ee04b76447c132e1cab6c3876c271ec8c75eadc0705e"
    )

    keywords, pattern = load_selection_keywords()
    assert len(keywords) == 24
    a.out.parent.mkdir(parents=True, exist_ok=True)
    build(a.gold, a.folds, pattern).to_csv(a.out, index=False, mode="x")
