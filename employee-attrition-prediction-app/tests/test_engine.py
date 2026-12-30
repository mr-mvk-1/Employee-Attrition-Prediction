"""Automated pytest suite proving ml_engine works universally on ANY company schema.

Tests two completely different synthetic company datasets (TechNova CSV and
FreshMart Excel) with different column names, missing values, numeric/text
targets, pandas 2.x/3.x nullable dtypes, leakage warnings, and edge cases.
"""

from __future__ import annotations

import io
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
try:
    import pytest
except ImportError:  # pragma: no cover - allows direct execution without pytest
    pytest = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_engine import (  # noqa: E402
    DEFAULT_MODEL_NAMES,
    analyze_dataset,
    bundle_to_bytes,
    detect_target_columns,
    load_bundle,
    load_dataset,
    predict_employee,
    save_bundle,
    score_dataframe,
    train_models,
)


# ---------------------------------------------------------------------------
# Synthetic Company Dataset Generators
# ---------------------------------------------------------------------------

def make_technova_df(seed: int = 42, n_rows: int = 240) -> pd.DataFrame:
    """Company A: Tech company CSV schema with snake_case names & Yes/No text target."""
    rng = np.random.default_rng(seed)

    dept = rng.choice(["Engineering", "Sales", "Support", "People Ops"], size=n_rows, p=[0.4, 0.25, 0.2, 0.15])
    overtime_flag = rng.choice(["Yes", "No"], size=n_rows, p=[0.32, 0.68])
    monthly_income_usd = rng.normal(7500, 2200, size=n_rows).clip(2800, 18000).round(0)
    work_life_balance = rng.integers(1, 5, size=n_rows)
    years_with_manager = rng.integers(0, 10, size=n_rows)
    remote_friendly = rng.choice([True, False], size=n_rows, p=[0.6, 0.4])

    # Clear probabilistic signal so models achieve strong ROC-AUC
    logit = (
        -1.3
        + 1.6 * (overtime_flag == "Yes")
        + 0.9 * (dept == "Sales")
        - 0.00028 * (monthly_income_usd - 7000)
        - 0.55 * (work_life_balance - 2.5)
        - 0.18 * years_with_manager
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    attrition = np.where(rng.random(n_rows) < prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "employee_id": [f"TN-{1000 + i}" for i in range(n_rows)],
            "full_name": [f"Alex Morgan {i}" for i in range(n_rows)],
            "work_email": [f"user{i}@technova.example" for i in range(n_rows)],
            "phone_number": [f"+1-555-01{i:02d}-{1000 + i}" for i in range(n_rows)],
            "company_country": ["USA"] * n_rows,  # constant column
            "empty_notes": [np.nan] * n_rows,  # all-null column
            "exit_reason": np.where(attrition == "Yes", "Better offer", "Still employed"),  # leakage risk
            "department_name": dept,
            "works_overtime": overtime_flag,
            "monthly_income_usd": monthly_income_usd,
            "work_life_balance": work_life_balance,
            "years_with_manager": years_with_manager,
            "remote_friendly": remote_friendly,
            "attrition_status": attrition,
        }
    )

    # Inject realistic missing values across numeric & categorical columns
    miss_idx_num = rng.choice(n_rows, size=18, replace=False)
    miss_idx_cat = rng.choice(n_rows, size=14, replace=False)
    df.loc[miss_idx_num, "monthly_income_usd"] = np.nan
    df.loc[miss_idx_cat, "department_name"] = np.nan
    return df


def make_freshmart_df(seed: int = 123, n_rows: int = 220) -> pd.DataFrame:
    """Company B: Retail company Excel schema with Title Case spaces & numeric 1/0 target."""
    rng = np.random.default_rng(seed)

    store_region = rng.choice(["North", "South", "East", "West"], size=n_rows)
    shift_type = rng.choice(["Morning", "Evening", "Overnight"], size=n_rows, p=[0.45, 0.35, 0.20])
    hourly_wage = rng.normal(19.5, 4.2, size=n_rows).clip(12.0, 38.0).round(2)
    weekly_overtime = rng.integers(0, 20, size=n_rows)
    commute_km = rng.gamma(shape=2.5, scale=4.0, size=n_rows).round(1)
    tenure_months = rng.integers(1, 96, size=n_rows)

    logit = (
        -1.5
        + 1.35 * (shift_type == "Overnight")
        + 0.14 * weekly_overtime
        - 0.22 * (hourly_wage - 18.0)
        + 0.06 * commute_km
        - 0.025 * tenure_months
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    left_flag = (rng.random(n_rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "Badge Number": np.arange(5001, 5001 + n_rows),
            "Store Region": store_region,
            "Shift Type": shift_type,
            "Hourly Wage": hourly_wage,
            "Weekly Overtime Hours": weekly_overtime,
            "Commute Distance Km": commute_km,
            "Tenure Months": tenure_months,
            "Left Company": left_flag,
        }
    )

    # Inject missing values & nullable pandas dtypes (tests pandas 2.x/3.x!)
    df.loc[[2, 9, 17, 44], "Hourly Wage"] = np.nan
    df.loc[[3, 12, 31], "Shift Type"] = None
    df["Weekly Overtime Hours"] = pd.Series(df["Weekly Overtime Hours"], dtype="Int64")
    df.loc[[5, 25], "Weekly Overtime Hours"] = pd.NA
    df["Store Region"] = pd.Series(df["Store Region"], dtype="string")
    df["Full Time"] = pd.Series(rng.choice([True, False], size=n_rows), dtype="boolean")
    df.loc[[7, 19], "Full Time"] = pd.NA
    return df


# ---------------------------------------------------------------------------
# Company A Tests (CSV, snake_case, text target, noise & leakage columns)
# ---------------------------------------------------------------------------

def test_technova_csv_full_pipeline() -> None:
    df = make_technova_df()
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    loaded = load_dataset(io.BytesIO(csv_bytes), filename="technova_hr.csv")
    assert loaded.shape == df.shape

    analysis = analyze_dataset(loaded)
    assert analysis.target_suggestions, "Expected automatic target suggestion for attrition_status"
    top_suggestion = analysis.target_suggestions[0]
    assert top_suggestion.column == "attrition_status"
    assert top_suggestion.suggested_positive == "Yes"
    assert top_suggestion.is_binary is True

    # Confirm useless columns were automatically skipped
    report_map = {r.name: r for r in analysis.column_reports}
    for noise_col in ("employee_id", "full_name", "work_email", "phone_number", "company_country", "empty_notes"):
        assert report_map[noise_col].status == "Skip", f"{noise_col} should be skipped"

    # Confirm leakage column was flagged with a warning
    assert report_map["exit_reason"].leakage_warning is not None

    progress_events: list[tuple[float, str]] = []
    bundle = train_models(
        loaded,
        target_col="attrition_status",
        positive_label="Yes",
        excluded_cols=["exit_reason"],
        use_smote=True,
        progress_callback=lambda p, m: progress_events.append((p, m)),
    )

    assert len(progress_events) >= 4
    assert progress_events[-1][0] == 1.0
    assert set(bundle.models.keys()) == set(DEFAULT_MODEL_NAMES)
    assert bundle.winner_name in DEFAULT_MODEL_NAMES
    assert bundle.metrics[bundle.winner_name].is_winner is True
    assert sum(1 for m in bundle.metrics.values() if m.is_winner) == 1

    # Check ROC-AUC is genuinely strong on synthetic signal
    win_metrics = bundle.metrics[bundle.winner_name]
    assert not math.isnan(win_metrics.roc_auc)
    assert win_metrics.roc_auc >= 0.70

    # Check exact one-hot aggregation back to original underscore column names = 100%
    for model_name, factors in bundle.factors_by_model.items():
        names = {f.feature for f in factors}
        assert names == set(bundle.feature_cols), f"Feature name mismatch in {model_name}"
        total_pct = sum(f.importance_pct for f in factors)
        assert abs(total_pct - 100.0) <= 0.1, f"{model_name} importances summed to {total_pct}"


def test_technova_csv_latin1_and_semicolon() -> None:
    df = make_technova_df(n_rows=60)
    df.loc[0, "full_name"] = "Renée Müller"
    raw = df.to_csv(index=False, sep=";").encode("latin-1")

    loaded = load_dataset(io.BytesIO(raw), filename="europe_hr.csv")
    assert loaded.shape == df.shape
    assert loaded.loc[0, "full_name"] == "Renée Müller"


# ---------------------------------------------------------------------------
# Company B Tests (Excel .xlsx, Title Case spaces, numeric target, nullable dtypes)
# ---------------------------------------------------------------------------

def test_freshmart_excel_and_nullable_dtypes() -> None:
    df = make_freshmart_df()

    with tempfile.TemporaryDirectory() as tmpdir:
        xlsx_path = Path(tmpdir) / "freshmart_staff.xlsx"
        df.to_excel(xlsx_path, index=False, engine="openpyxl")
        loaded = load_dataset(xlsx_path)

    assert loaded.shape == df.shape

    # Re-apply nullable dtypes directly to verify pandas 2.x/3.x dtype compatibility inside train_models
    analysis = analyze_dataset(df)
    top_target = analysis.target_suggestions[0]
    assert top_target.column == "Left Company"
    assert top_target.suggested_positive == "1"

    report_map = {r.name: r for r in analysis.column_reports}
    assert report_map["Badge Number"].status == "Skip"
    assert report_map["Full Time"].detected_type == "Boolean"

    bundle = train_models(df, target_col="Left Company", positive_label="1", use_smote=True)
    assert set(bundle.models.keys()) == set(DEFAULT_MODEL_NAMES)
    assert "Full Time" in bundle.categorical_cols
    assert "Hourly Wage" in bundle.numeric_cols
    assert "Badge Number" not in bundle.feature_cols

    # Verify aggregated importances sum to 100% across Title Case spaced names
    total_pct = sum(f.importance_pct for f in bundle.top_factors)
    assert abs(total_pct - 100.0) <= 0.1

    # Verify unseen category + missing value tolerance in predict_employee
    sample_emp = {
        "Store Region": "Mars Colony",  # unseen category!
        "Shift Type": "Overnight",
        "Hourly Wage": np.nan,  # missing value!
        "Weekly Overtime Hours": 18,
        "Commute Distance Km": 25.0,
        "Tenure Months": 2,
        "Full Time": "True",
    }
    pred = predict_employee(bundle, sample_emp)
    assert 0.0 <= pred.probability <= 1.0
    assert pred.risk_tier in {"Low Risk", "Medium Risk", "High Risk"}
    assert len(pred.summary) > 10

    # Verify batch scoring
    scored = score_dataframe(bundle, df.head(25))
    assert "Predicted_Leaving_Risk_%" in scored.columns
    assert "Risk_Tier" in scored.columns
    assert len(scored) == 25
    assert scored["Predicted_Leaving_Risk_%"].between(0.0, 100.0).all()
    assert scored["Predicted_Leaving_Risk_%"].is_monotonic_decreasing

    # Verify persistence round-trip (disk + bytes)
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "freshmart_model.joblib"
        save_bundle(bundle, model_path)
        reloaded = load_bundle(model_path)
    reloaded_from_bytes = load_bundle(bundle_to_bytes(bundle))

    p1 = predict_employee(bundle, sample_emp).probability
    p2 = predict_employee(reloaded, sample_emp).probability
    p3 = predict_employee(reloaded_from_bytes, sample_emp).probability
    assert abs(p1 - p2) < 1e-6
    assert abs(p1 - p3) < 1e-6


# ---------------------------------------------------------------------------
# Edge Cases & Guardrails
# ---------------------------------------------------------------------------

def test_smote_skipped_safely_when_minority_too_small() -> None:
    rng = np.random.default_rng(7)
    n = 30
    df = pd.DataFrame(
        {
            "age": rng.integers(22, 60, size=n),
            "team": rng.choice(["A", "B", "C"], size=n),
            "salary": rng.normal(60000, 9000, size=n).round(0),
            "left": ["No"] * 26 + ["Yes"] * 4,  # fewer than 6 minority training rows
        }
    )
    bundle = train_models(df, target_col="left", positive_label="Yes", use_smote=True)
    assert bundle.smote_applied is False
    assert "Skipped" in bundle.smote_reason
    assert len(bundle.models) == 3


def test_multiclass_target_binarization() -> None:
    rng = np.random.default_rng(9)
    n = 90
    df = pd.DataFrame(
        {
            "pay_band": rng.choice(["Low", "Mid", "High"], size=n),
            "hours": rng.integers(30, 55, size=n),
            "job_status": rng.choice(["Active", "On Leave", "Resigned"], size=n, p=[0.6, 0.15, 0.25]),
        }
    )
    suggestions = detect_target_columns(df)
    assert suggestions[0].column == "job_status"
    assert suggestions[0].suggested_positive == "Resigned"

    bundle = train_models(df, target_col="job_status", positive_label="Resigned")
    assert bundle.left_count == int((df["job_status"] == "Resigned").sum())
    assert bundle.stayed_count == int((df["job_status"] != "Resigned").sum())


def test_duplicate_and_whitespace_headers() -> None:
    # CSV duplicate headers (pandas disambiguates duplicate names before returning)
    csv_text = " Dept , Dept , Salary , Left \n" + "\n".join(
        f"Sales,North,{4000 + i * 50},{'Yes' if i % 3 == 0 else 'No'}" for i in range(40)
    )
    loaded = load_dataset(io.BytesIO(csv_text.encode("utf-8")), filename="dupes.csv")
    assert len(loaded.columns) == 4
    assert len(set(loaded.columns)) == 4
    assert all(c == c.strip() for c in loaded.columns)

    # Direct DataFrame duplicate headers deduplicated cleanly by engine
    dup_df = pd.DataFrame(
        [[f"Team{i % 2}", f"Loc{i % 3}", 4000 + i * 50, "Yes" if i % 3 == 0 else "No"] for i in range(40)],
        columns=[" Dept ", " Dept ", " Salary ", " Left "],
    )
    analysis = analyze_dataset(dup_df)
    assert [r.name for r in analysis.column_reports] == ["Dept", "Dept_1", "Salary", "Left"]


def test_department_not_mistaken_for_target() -> None:
    rng = np.random.default_rng(42)
    n = 100
    df = pd.DataFrame(
        {
            "Department": rng.choice(["Data Science", "Sales", "HR", "Engineering", "Finance", "Ops"], size=n),
            "Salary": rng.normal(70000, 15000, size=n).round(0),
            "Left_Company": rng.choice(["Yes", "No"], size=n, p=[0.2, 0.8]),
        }
    )
    suggestions = detect_target_columns(df)
    assert suggestions[0].column == "Left_Company"
    assert all(s.column != "Department" for s in suggestions)


def _raises_value_error(fn, *args, **kwargs) -> None:
    if pytest is not None:
        with pytest.raises(ValueError):
            fn(*args, **kwargs)
        return
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError from {fn.__name__}, but none was raised.")


def test_invalid_inputs_raise_clear_errors() -> None:
    _raises_value_error(load_dataset, io.BytesIO(b""), filename="empty.csv")
    _raises_value_error(load_dataset, io.BytesIO(b"hello"), filename="data.json")

    one_col = pd.DataFrame({"only_col": [1, 2, 3, 4]})
    _raises_value_error(analyze_dataset, one_col)

    single_class = pd.DataFrame(
        {
            "salary": [50000 + i * 100 for i in range(20)],
            "dept": ["Eng"] * 10 + ["Sales"] * 10,
            "left": ["No"] * 20,
        }
    )
    _raises_value_error(train_models, single_class, target_col="left", positive_label="Yes")


if __name__ == "__main__":
    # Direct execution fallback when pytest isn't installed
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    passed = 0
    for fn in tests:
        print(f"Running {fn.__name__}...", end=" ", flush=True)
        fn()
        print("PASS")
        passed += 1
    print(f"\nAll {passed}/{len(tests)} tests passed!")
