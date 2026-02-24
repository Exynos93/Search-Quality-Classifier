"""
src/utils.py
============
Utility helpers for the Search Quality Classifier project.

Covers:
  - Data loading & validation
  - Metrics formatting
  - Sample data creation for quick testing
"""

from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

log = logging.getLogger(__name__)

LABELS = ["GOOD", "BAD", "IRRELEVANT"]


# ─────────────────────────────────────────────
#  DATA VALIDATION
# ─────────────────────────────────────────────
def validate_dataframe(df: pd.DataFrame,
                        required_cols: list[str] | None = None) -> tuple[bool, list[str]]:
    """
    Validate that a DataFrame has required columns and no fully empty rows.

    Args:
        df            : DataFrame to validate
        required_cols : List of required column names (default: query, document, label)

    Returns:
        (is_valid, list_of_issues)
    """
    if required_cols is None:
        required_cols = ["query", "document", "label"]

    issues = []

    # Check required columns
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        issues.append(f"Missing required columns: {missing}")

    # Check empty dataframe
    if len(df) == 0:
        issues.append("DataFrame is empty.")

    # Check for completely null rows
    null_rows = df[required_cols].isnull().all(axis=1).sum()
    if null_rows > 0:
        issues.append(f"{null_rows} completely empty rows found.")

    # Check label validity (if label column exists)
    if "label" in df.columns:
        invalid_labels = df[~df["label"].isin(LABELS)]["label"].unique().tolist()
        if invalid_labels:
            issues.append(f"Invalid labels found: {invalid_labels}. Expected: {LABELS}")

    is_valid = len(issues) == 0
    return is_valid, issues


def load_csv_safe(filepath: str | Path, required_cols: list[str] | None = None) -> pd.DataFrame:
    """Load a CSV and validate structure before returning."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)
    is_valid, issues = validate_dataframe(df, required_cols)

    if not is_valid:
        for issue in issues:
            log.warning(f"Validation issue: {issue}")
        raise ValueError(f"DataFrame validation failed: {issues}")

    log.info(f"Loaded {len(df)} rows from {path}")
    return df


# ─────────────────────────────────────────────
#  METRICS DISPLAY
# ─────────────────────────────────────────────
def print_metrics_table(report: dict):
    """Pretty-print an evaluation report dictionary."""
    bar = "─" * 55
    print(f"\n{bar}")
    print("  EVALUATION SUMMARY")
    print(bar)
    print(f"  Model        : {report.get('best_model', 'N/A')}")
    print(f"  Accuracy     : {report.get('test_accuracy', 0):.4f}")
    print(f"  F1 Macro     : {report.get('test_f1_macro', 0):.4f}")
    print(f"  F1 Weighted  : {report.get('test_f1_weighted', 0):.4f}")
    print(f"  Feature Dim  : {report.get('n_features', 'N/A')}")
    print(bar)

    cv = report.get("cv_scores", {})
    if cv:
        print("\n  Cross-Validation Scores (5-fold F1 Macro):")
        for name, scores in cv.items():
            print(f"    {name:<22} {scores['mean']:.4f} ± {scores['std']:.4f}")

    print(bar)


def load_and_print_report(report_path: str | Path = "reports/evaluation_report.json"):
    """Load and display a saved evaluation report."""
    path = Path(report_path)
    if not path.exists():
        log.warning(f"No report found at {path}. Run training first.")
        return None
    with open(path) as f:
        report = json.load(f)
    print_metrics_table(report)
    return report


# ─────────────────────────────────────────────
#  SAMPLE DATA HELPERS
# ─────────────────────────────────────────────
QUICK_SAMPLES = [
    {
        "query": "best practices for REST API design",
        "document": (
            "REST API design best practices: Use nouns for endpoints (/users not /getUsers). "
            "Version your API (/v1/users). Return meaningful HTTP status codes. "
            "Implement pagination for list endpoints. Use HTTPS always. "
            "Document with OpenAPI/Swagger specification."
        ),
        "label": "GOOD",
    },
    {
        "query": "python data cleaning tutorial",
        "document": (
            "Amazing sale! Get your new smartphone at 50% off. "
            "Limited time offer — buy now before stock runs out! "
            "Free delivery on all orders. Terms and conditions apply."
        ),
        "label": "BAD",
    },
    {
        "query": "machine learning interview questions",
        "document": (
            "The recipe for pasta carbonara: boil spaghetti al dente, "
            "mix eggs and Pecorino Romano cheese, fry guanciale until crispy. "
            "Combine off heat to avoid scrambling the eggs. Season with black pepper."
        ),
        "label": "IRRELEVANT",
    },
    {
        "query": "how to use pandas for data analysis",
        "document": (
            "Pandas is Python's go-to library for data analysis. Key operations: "
            "pd.read_csv() for loading data, df.head() to preview, "
            "df.describe() for summary statistics, df.groupby() for aggregations, "
            "and df.merge() for combining datasets. Pair with Matplotlib for visualization."
        ),
        "label": "GOOD",
    },
    {
        "query": "difference between supervised and unsupervised learning",
        "document": (
            "The Eiffel Tower was constructed between 1887 and 1889 as the entrance arch "
            "for the 1889 World's Fair in Paris. Designed by engineer Gustave Eiffel, "
            "it stands 330 meters tall and attracts millions of tourists annually."
        ),
        "label": "IRRELEVANT",
    },
    {
        "query": "sql join types explained",
        "document": (
            "SQL JOIN types: INNER JOIN returns matching rows from both tables. "
            "LEFT JOIN returns all rows from the left table plus matches from right. "
            "RIGHT JOIN is the mirror of LEFT JOIN. FULL OUTER JOIN returns all rows "
            "from both tables with NULLs where no match exists. CROSS JOIN returns "
            "the Cartesian product — use with caution on large tables."
        ),
        "label": "GOOD",
    },
]


def get_sample_dataframe() -> pd.DataFrame:
    """Return a small DataFrame with labeled examples for quick testing."""
    return pd.DataFrame(QUICK_SAMPLES)


def create_test_csv(output_path: str = "data/sample/quick_test.csv") -> str:
    """Write sample data to CSV for batch prediction testing."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = get_sample_dataframe()
    df.to_csv(path, index=False)
    log.info(f"Sample test CSV written → {path}")
    return str(path)


# ─────────────────────────────────────────────
#  TEXT HELPERS
# ─────────────────────────────────────────────
def truncate_text(text: str, max_len: int = 80, suffix: str = "...") -> str:
    """Truncate text to max_len characters."""
    if len(text) <= max_len:
        return text
    return text[: max_len - len(suffix)] + suffix


def word_count(text: str) -> int:
    """Count words in a text string."""
    return len(str(text).split())


def compute_jaccard(text_a: str, text_b: str) -> float:
    """Token-level Jaccard similarity between two texts."""
    set_a = set(str(text_a).lower().split())
    set_b = set(str(text_b).lower().split())
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)
