"""Self-check functions for the labs.

Each check prints a confirmation when the learner's answer is right, or raises
an AssertionError with a hint (not the answer) when it is not. Learners can
re-run a check as many times as they like.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.pipeline import Pipeline

EXPECTED_ROWS = 2000


def _ok(msg):
    print(f"✅ Correct! {msg}")


# ---------- Lab 1 ----------

def check_no_duplicates(df: pd.DataFrame):
    dupes = int(df.duplicated().sum())
    assert dupes == 0, f"Hint: there are still {dupes} duplicate rows. Which DataFrame method removes them?"
    assert len(df) == EXPECTED_ROWS, (
        f"Hint: expected {EXPECTED_ROWS:,} rows after removing duplicates, found {len(df):,}. "
        "Did you remove only exact duplicates, and reassign the result to df?")
    _ok(f"{len(df):,} unique customers remain.")


def check_categories(df: pd.DataFrame):
    plans = set(df["plan_type"].dropna().unique())
    assert plans == {"Prepaid", "Postpaid"}, (
        f"Hint: plan_type should contain only 'Prepaid' and 'Postpaid'. Found: {sorted(plans)}. "
        "Try stripping spaces, lower-casing, and removing hyphens before mapping.")
    assert df["plan_type"].notna().all(), "Hint: some plan_type values became missing. Check your mapping covers every variant."
    barred = set(df["is_barred"].dropna().unique())
    assert barred <= {0, 1} and df["is_barred"].notna().all(), (
        f"Hint: is_barred should be 0 or 1 with no missing values. Found: {sorted(map(str, barred))}.")
    _ok("plan_type and is_barred are clean and consistent.")


def check_no_missing_usage(df: pd.DataFrame):
    missing = int(df["data_usage_gb"].isna().sum())
    assert missing == 0, f"Hint: data_usage_gb still has {missing} missing values."
    expected = df.groupby("plan_type")["data_usage_gb"].median()
    assert expected.between(4, 9).all(), (
        "Hint: the filled values look unusual. Did you fill with the median of each plan_type group?")
    _ok("No missing data usage values remain.")


def check_churn_by_region(answer: pd.Series, df: pd.DataFrame):
    expected = df.groupby("region")["churned"].mean().sort_values(ascending=False)
    assert isinstance(answer, pd.Series), "Hint: your answer should be a pandas Series indexed by region."
    assert list(answer.index) == list(expected.index), (
        "Hint: check that regions are grouped correctly and sorted from highest to lowest churn rate.")
    assert np.allclose(answer.values, expected.values), "Hint: values should be churn *rates* (between 0 and 1)."
    _ok(f"Highest churn: {expected.index[0]} ({expected.iloc[0]:.1%}).")


# ---------- Lab 2 ----------

def check_model(model, X_test, y_test, min_recall=0.40):
    assert isinstance(model, Pipeline), (
        "Hint: wrap your preprocessing and classifier in a Pipeline so the same steps run on new data.")
    try:
        preds = model.predict(X_test)
    except Exception as exc:  # not fitted, wrong columns, etc.
        raise AssertionError(f"Hint: the model could not predict. Did you call .fit()? ({exc})")
    rec = recall_score(y_test, preds)
    assert rec >= min_recall, (
        f"Hint: recall is {rec:.2f}; aim for at least {min_recall:.2f}. "
        "Churners are the minority class. Have you tried class_weight='balanced'?")
    _ok(f"Recall on churners: {rec:.2f}.")


def check_threshold_recall(answer, model, X_test, y_test, threshold=0.3):
    proba = model.predict_proba(X_test)[:, 1]
    expected = recall_score(y_test, (proba >= threshold).astype(int))
    assert answer is not None, "Hint: assign your result to recall_03."
    assert abs(float(answer) - expected) < 1e-9, (
        "Hint: use predict_proba(...)[:, 1] to get churn probabilities, then compare with >= 0.3.")
    _ok(f"At a 0.3 threshold, the model catches {expected:.0%} of churners.")
