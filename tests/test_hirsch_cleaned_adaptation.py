import numpy as np

from src.hirsch_cleaned_adaptation import GRID, load_data, pipeline, splits


def test_recovered_analyzer_stems_after_stopword_filter_and_ngram_creation():
    vectorizer = pipeline().named_steps["vect"]
    vectorizer.set_params(ngram_range=(1, 2))
    analyzer = vectorizer.build_analyzer()
    assert analyzer("The running runners") == ["run", "runner", "running runn"]
    assert GRID["clf__loss"] == ["hinge", "squared_hinge"]
    assert pipeline().named_steps["tfidf"].use_idf is False


def test_grouped_and_random_splits_preserve_indices_and_project_isolation():
    data = load_data()
    for _, train, test in splits(data, "grouped", False):
        assert not set(data.project.iloc[train]) & set(data.project.iloc[test])
        assert len(np.union1d(train, test)) == 369
    _, train, test = next(splits(data, "random100", True))
    assert len(test) == 74 and len(train) == 295
