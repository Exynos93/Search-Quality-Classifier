"""
tests/test_classifier.py
========================
Unit tests for the Search Quality Classifier.

Run with:
    pytest tests/ -v
    pytest tests/ -v --tb=short   # compact tracebacks
    pytest tests/ -v -k "test_preprocess"  # filter by name
"""

import sys
import os
import pytest
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from search_quality_classifier import (
    TextPreprocessor,
    FeatureEngineer,
    SyntheticDataGenerator,
    SearchQualityClassifier,
    LABELS,
)
from src.utils import (
    validate_dataframe,
    compute_jaccard,
    word_count,
    truncate_text,
    get_sample_dataframe,
    QUICK_SAMPLES,
)


# ─────────────────────────────────────────────
#  FIXTURES
# ─────────────────────────────────────────────
@pytest.fixture(scope="module")
def small_df():
    """Small labeled DataFrame for fast tests."""
    return get_sample_dataframe()


@pytest.fixture(scope="module")
def preprocessor():
    return TextPreprocessor(use_stemming=True)


@pytest.fixture(scope="module")
def feature_engineer():
    return FeatureEngineer(max_features=500, ngram_range=(1, 1))


@pytest.fixture(scope="module")
def trained_classifier(small_df, tmp_path_factory):
    """
    Trains a classifier on synthetic data.
    Uses module scope to avoid re-training for every test.
    """
    import sys
    from io import StringIO

    clf = SearchQualityClassifier()

    # Patch DATA_DIR to use a temp directory for test isolation
    from search_quality_classifier import SyntheticDataGenerator
    gen = SyntheticDataGenerator(n_samples=300)  # small for speed
    df = gen.generate()

    # Manually run the training components
    y = clf.label_encoder.fit_transform(df["label"])
    X = clf.feature_engineer.fit_transform(df)

    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf.best_model = LogisticRegression(max_iter=300, random_state=42)
    clf.best_model.fit(X_tr, y_tr)
    clf.best_model_name = "LogisticRegression"

    return clf


# ─────────────────────────────────────────────
#  TEXT PREPROCESSOR TESTS
# ─────────────────────────────────────────────
class TestTextPreprocessor:

    def test_lowercase(self, preprocessor):
        result = preprocessor.clean("Hello World PYTHON")
        assert result == result.lower()

    def test_url_removal(self, preprocessor):
        result = preprocessor.clean("Visit https://example.com for more info")
        assert "https" not in result
        assert "example" not in result

    def test_html_removal(self, preprocessor):
        result = preprocessor.clean("<b>Bold text</b> and <p>paragraph</p>")
        assert "<b>" not in result
        assert "<p>" not in result
        assert "Bold text" in result

    def test_special_char_removal(self, preprocessor):
        result = preprocessor.clean("Hello! World??? This is @test #tag $100")
        assert "!" not in result
        assert "?" not in result
        assert "@" not in result

    def test_empty_string(self, preprocessor):
        result = preprocessor.clean("")
        assert result == ""

    def test_none_handling(self, preprocessor):
        result = preprocessor.clean(None)
        assert result == ""

    def test_stopword_removal(self, preprocessor):
        result = preprocessor.process("the quick brown fox jumps over the lazy dog")
        tokens = result.split()
        stopwords_in_result = {"the", "over"} & set(tokens)
        assert len(stopwords_in_result) == 0

    def test_stemming(self, preprocessor):
        result = preprocessor.process("running runners easily")
        # Stemmer should reduce 'running' to 'run'
        assert "run" in result

    def test_process_series(self, preprocessor):
        series = pd.Series(["Machine Learning", "Data Science", ""])
        result = preprocessor.process_series(series)
        assert isinstance(result, pd.Series)
        assert len(result) == 3

    def test_tokens_min_length(self, preprocessor):
        # Tokens shorter than 3 chars should be removed
        result = preprocessor.process("a to be or not to be")
        tokens = result.split()
        assert all(len(t) > 2 for t in tokens)


# ─────────────────────────────────────────────
#  FEATURE ENGINEER TESTS
# ─────────────────────────────────────────────
class TestFeatureEngineer:

    def test_fit_transform_shape(self, feature_engineer, small_df):
        X = feature_engineer.fit_transform(small_df)
        # Should have 1 row per sample
        assert X.shape[0] == len(small_df)
        # Should have more columns than handcrafted (10) alone
        assert X.shape[1] > 10

    def test_transform_without_fit_raises(self):
        fe = FeatureEngineer(max_features=100)
        df = get_sample_dataframe()
        with pytest.raises(RuntimeError, match="fit_transform"):
            fe.transform(df)

    def test_transform_consistency(self, feature_engineer, small_df):
        X1 = feature_engineer.transform(small_df)
        X2 = feature_engineer.transform(small_df)
        assert X1.shape == X2.shape

    def test_feature_names_length(self, feature_engineer):
        names = feature_engineer.get_feature_names()
        assert len(names) > 10
        # Handcrafted feature names should be at the end
        assert "query_len" in names
        assert "jaccard_similarity" in names
        assert "doc_sentence_count" in names

    def test_sparse_matrix_output(self, feature_engineer, small_df):
        X = feature_engineer.transform(small_df)
        # Should be a sparse matrix (not dense numpy array)
        from scipy.sparse import issparse
        assert issparse(X)


# ─────────────────────────────────────────────
#  SYNTHETIC DATA GENERATOR TESTS
# ─────────────────────────────────────────────
class TestSyntheticDataGenerator:

    def test_generates_correct_shape(self):
        gen = SyntheticDataGenerator(n_samples=300)
        df  = gen.generate()
        assert len(df) == 300

    def test_has_required_columns(self):
        gen = SyntheticDataGenerator(n_samples=100)
        df  = gen.generate()
        for col in ["query", "document", "label"]:
            assert col in df.columns

    def test_label_values(self):
        gen = SyntheticDataGenerator(n_samples=300)
        df  = gen.generate()
        assert set(df["label"].unique()).issubset(set(LABELS))

    def test_all_labels_present(self):
        gen = SyntheticDataGenerator(n_samples=300)
        df  = gen.generate()
        for label in LABELS:
            assert label in df["label"].values, f"Missing label: {label}"

    def test_no_null_values(self):
        gen = SyntheticDataGenerator(n_samples=300)
        df  = gen.generate()
        assert df[["query", "document", "label"]].isnull().sum().sum() == 0

    def test_non_empty_text(self):
        gen = SyntheticDataGenerator(n_samples=100)
        df  = gen.generate()
        assert (df["query"].str.len() > 0).all()
        assert (df["document"].str.len() > 0).all()

    def test_reproducibility(self):
        gen1 = SyntheticDataGenerator(n_samples=50, seed=0)
        gen2 = SyntheticDataGenerator(n_samples=50, seed=0)
        df1  = gen1.generate()
        df2  = gen2.generate()
        pd.testing.assert_frame_equal(df1, df2)


# ─────────────────────────────────────────────
#  CLASSIFIER PREDICT TESTS
# ─────────────────────────────────────────────
class TestClassifierPredict:

    def test_predict_returns_valid_label(self, trained_classifier):
        result = trained_classifier.predict(
            query="best python libraries",
            document="Pandas and NumPy are essential for data science.",
            verbose=False,
        )
        assert result["label"] in LABELS

    def test_predict_returns_dict_with_required_keys(self, trained_classifier):
        result = trained_classifier.predict(
            query="sql tutorial",
            document="SQL stands for Structured Query Language.",
            verbose=False,
        )
        assert "label"      in result
        assert "confidence" in result
        assert "scores"     in result

    def test_confidence_between_0_and_1(self, trained_classifier):
        result = trained_classifier.predict(
            query="what is machine learning",
            document="Machine learning is a subset of artificial intelligence.",
            verbose=False,
        )
        assert 0.0 <= result["confidence"] <= 1.0

    def test_scores_keys_are_valid_labels(self, trained_classifier):
        result = trained_classifier.predict(
            query="data cleaning",
            document="Some irrelevant text about cooking recipes.",
            verbose=False,
        )
        for key in result["scores"].keys():
            assert key in LABELS

    def test_obvious_irrelevant_prediction(self, trained_classifier):
        """
        A document about cooking should NOT be labeled GOOD
        for a tech query. (Soft test — checks model direction.)
        """
        result = trained_classifier.predict(
            query="deep learning neural networks",
            document=(
                "The Great Wall of China was built over many dynasties. "
                "It stretches more than 13,000 miles. A UNESCO World Heritage Site."
            ),
            verbose=False,
        )
        # Should not be GOOD — IRRELEVANT or BAD expected
        assert result["label"] in ["IRRELEVANT", "BAD"]

    def test_predict_handles_long_text(self, trained_classifier):
        long_doc = "machine learning " * 500
        result = trained_classifier.predict(
            query="machine learning", document=long_doc, verbose=False
        )
        assert result["label"] in LABELS

    def test_predict_handles_short_text(self, trained_classifier):
        result = trained_classifier.predict(
            query="ml", document="ok", verbose=False
        )
        assert result["label"] in LABELS


# ─────────────────────────────────────────────
#  UTILITY TESTS
# ─────────────────────────────────────────────
class TestUtils:

    def test_validate_dataframe_valid(self, small_df):
        is_valid, issues = validate_dataframe(small_df)
        assert is_valid
        assert len(issues) == 0

    def test_validate_dataframe_missing_column(self):
        df = pd.DataFrame({"query": ["hello"], "label": ["GOOD"]})
        is_valid, issues = validate_dataframe(df, required_cols=["query", "document", "label"])
        assert not is_valid
        assert any("document" in issue for issue in issues)

    def test_validate_dataframe_invalid_label(self):
        df = pd.DataFrame({
            "query": ["hello"],
            "document": ["world"],
            "label": ["UNKNOWN"],
        })
        is_valid, issues = validate_dataframe(df)
        assert not is_valid
        assert any("UNKNOWN" in issue for issue in issues)

    def test_validate_empty_df(self):
        df = pd.DataFrame(columns=["query", "document", "label"])
        is_valid, issues = validate_dataframe(df)
        assert not is_valid

    def test_compute_jaccard_identical(self):
        score = compute_jaccard("hello world", "hello world")
        assert score == 1.0

    def test_compute_jaccard_disjoint(self):
        score = compute_jaccard("apple orange", "banana grape")
        assert score == 0.0

    def test_compute_jaccard_partial(self):
        score = compute_jaccard("python data science", "python web development")
        assert 0.0 < score < 1.0

    def test_word_count(self):
        assert word_count("hello world") == 2
        assert word_count("") == 1  # split behavior on empty
        assert word_count("one two three four five") == 5

    def test_truncate_text_short(self):
        text = "Short text"
        assert truncate_text(text, max_len=50) == text

    def test_truncate_text_long(self):
        text = "A" * 100
        result = truncate_text(text, max_len=30)
        assert len(result) == 30

    def test_truncate_text_custom_suffix(self):
        text = "A" * 100
        result = truncate_text(text, max_len=20, suffix="---")
        assert result.endswith("---")

    def test_get_sample_dataframe_structure(self):
        df = get_sample_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert set(["query", "document", "label"]).issubset(df.columns)
        assert all(l in LABELS for l in df["label"])

    def test_all_quick_samples_have_required_keys(self):
        for sample in QUICK_SAMPLES:
            assert "query"    in sample
            assert "document" in sample
            assert "label"    in sample
            assert sample["label"] in LABELS


# ─────────────────────────────────────────────
#  INTEGRATION TEST
# ─────────────────────────────────────────────
class TestIntegration:

    def test_end_to_end_predict_pipeline(self, trained_classifier):
        """
        End-to-end test: provide raw text → get classification result.
        Tests that all pipeline components work together correctly.
        """
        test_cases = [
            {
                "query": "how to use pandas groupby",
                "document": (
                    "Pandas groupby is used to split data into groups. "
                    "Example: df.groupby('column').agg({'value': 'sum'}). "
                    "Supports multiple aggregation functions."
                ),
            },
            {
                "query": "sql window functions",
                "document": "Buy cheap products online. Best prices guaranteed!",
            },
        ]

        for case in test_cases:
            result = trained_classifier.predict(
                case["query"], case["document"], verbose=False
            )
            # All keys present
            assert "label" in result
            assert "confidence" in result
            assert "scores" in result
            # Label is valid
            assert result["label"] in LABELS
            # Confidence is a valid float
            assert isinstance(result["confidence"], float)
            # Scores sum to ~1.0 (if probabilities available)
            if result["scores"]:
                total = sum(result["scores"].values())
                assert abs(total - 1.0) < 0.01, f"Scores sum={total:.4f} (expected ~1.0)"

    def test_batch_consistency(self, trained_classifier, small_df):
        """Predicting the same item twice should give the same result."""
        row = small_df.iloc[0]
        r1 = trained_classifier.predict(row["query"], row["document"], verbose=False)
        r2 = trained_classifier.predict(row["query"], row["document"], verbose=False)
        assert r1["label"] == r2["label"]
        assert r1["confidence"] == r2["confidence"]
