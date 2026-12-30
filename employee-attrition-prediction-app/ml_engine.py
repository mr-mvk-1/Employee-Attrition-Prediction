"""Reusable, dataset-agnostic AutoML engine for employee attrition prediction.

Designed to work with ANY company's employee CSV or Excel file without
hardcoding column names, schemas, or target encodings. Compatible with both
pandas 2.x and pandas 3.x dtypes.
"""

from __future__ import annotations

import csv
import io
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Constants & Heuristics (schema-agnostic pattern cues, never exact schemas)
# ---------------------------------------------------------------------------

TARGET_KEYWORDS: tuple[tuple[str, float], ...] = (
    ("attrition", 10.0),
    ("turnover", 9.0),
    ("churn", 9.0),
    ("resign", 8.5),
    ("left", 8.0),
    ("terminat", 8.0),
    ("separated", 7.5),
    ("departed", 7.5),
    ("departure", 7.5),
    ("exited", 7.0),
    ("exit", 6.0),
    ("retained", 6.5),
    ("stayed", 6.5),
    ("active", 4.5),
    ("status", 4.0),
    ("voluntary", 3.5),
)

POSITIVE_VALUE_PATTERNS: tuple[tuple[str, float], ...] = (
    ("resigned", 10.0),
    ("terminated", 10.0),
    ("churned", 10.0),
    ("attrited", 10.0),
    ("departed", 10.0),
    ("separated", 10.0),
    ("exited", 9.5),
    ("left", 9.5),
    ("inactive", 8.5),
    ("former", 8.0),
    ("voluntary", 7.5),
    ("involuntary", 7.5),
    ("yes", 7.0),
    ("true", 6.5),
    ("y", 5.5),
    ("t", 5.0),
    ("1", 6.0),
    ("1.0", 6.0),
)

NEGATIVE_VALUE_PATTERNS: tuple[str, ...] = (
    "no",
    "false",
    "0",
    "0.0",
    "n",
    "f",
    "stayed",
    "stay",
    "retained",
    "active",
    "current",
    "employed",
)

EMAIL_NAME_HINTS = ("email", "e_mail", "e-mail", "mail")
PHONE_NAME_HINTS = ("phone", "mobile", "cell", "telephone", "tel", "contact_no")
URL_NAME_HINTS = ("url", "website", "linkedin", "profile_link", "homepage")
NAME_HINTS = (
    "employee_name",
    "emp_name",
    "full_name",
    "fullname",
    "first_name",
    "last_name",
    "firstname",
    "lastname",
    "surname",
    "staff_name",
    "worker_name",
    "person_name",
)
ID_EXACT_TOKENS = {
    "id",
    "empid",
    "employeeid",
    "employeenumber",
    "empno",
    "empnum",
    "staffid",
    "workerid",
    "badge",
    "badgeno",
    "ssn",
    "sin",
    "nationalid",
    "passport",
    "uuid",
    "guid",
    "recordid",
    "rowid",
    "index",
}
ID_SUFFIX_TOKENS = ("_id", " id", "-id", "_no", "_num", "_number", "_code", "_key", "_uuid")

LEAKAGE_HINTS = (
    "termination_date",
    "term_date",
    "resignation_date",
    "resign_date",
    "exit_date",
    "exit_reason",
    "exit_interview",
    "leaving_reason",
    "reason_for_leaving",
    "reason_left",
    "last_working_day",
    "last_day",
    "separation_date",
    "separation_reason",
    "departure_date",
    "departure_reason",
    "offboarding",
    "notice_period_served",
    "attrition_date",
    "rehire_eligible",
    "turnover_reason",
    "churn_date",
)

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
URL_REGEX = re.compile(r"^(https?://|www\.)", re.IGNORECASE)
PHONE_REGEX = re.compile(r"^\+?[\d\s().-]{7,20}$")

DEFAULT_MODEL_NAMES = ("Logistic Regression", "Random Forest", "XGBoost")
MIN_SMOTE_MINORITY_ROWS = 6
MAX_CATEGORICAL_UNIQUE = 50
HIGH_UNIQUE_RATIO = 0.95


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ColumnReport:
    """Profile of a single column in the uploaded dataset."""

    name: str
    detected_type: str  # "Numeric" | "Categorical" | "Boolean" | "Date/Time"
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: list[str]
    status: str  # "Keep" | "Skip" | "Target"
    reason: str
    leakage_warning: str | None = None


@dataclass
class TargetSuggestion:
    """Ranked candidate column representing employee attrition."""

    column: str
    score: float
    suggested_positive: str
    unique_values: list[str]
    is_binary: bool
    reason: str


@dataclass
class DatasetAnalysis:
    """Summary of automatic profiling before model training."""

    n_rows: int
    n_cols: int
    missing_total: int
    missing_pct: float
    numeric_cols: list[str]
    categorical_cols: list[str]
    target_suggestions: list[TargetSuggestion]
    column_reports: list[ColumnReport]


@dataclass
class FeatureSchema:
    """Schema metadata powering dynamic What-If UI controls."""

    name: str
    kind: str  # "numeric" | "categorical"
    default: Any
    missing_pct: float = 0.0
    # Numeric metadata
    min_val: float | None = None
    max_val: float | None = None
    median_val: float | None = None
    mean_val: float | None = None
    step: float | None = None
    is_int: bool = False
    # Categorical metadata
    categories: list[str] = field(default_factory=list)


@dataclass
class ModelMetrics:
    """Evaluation metrics and curves for one trained model."""

    name: str
    roc_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]  # [[tn, fp], [fn, tp]]
    fpr: list[float]
    tpr: list[float]
    thresholds: list[float]
    y_test: list[int]
    y_prob_test: list[float]
    smote_applied: bool
    training_seconds: float
    is_winner: bool = False


@dataclass
class FactorInsight:
    """Aggregated importance and plain-English direction for an original column."""

    feature: str
    importance_pct: float
    feature_type: str
    insight: str
    risk_direction: str  # "Higher risk" | "Lower risk" | "Varies by group"


@dataclass
class TrainingBundle:
    """Complete trained AutoML artifact ready for UI display, scoring, and saving."""

    winner_name: str
    models: dict[str, Any]
    metrics: dict[str, ModelMetrics]
    target_col: str
    positive_label: str
    negative_label: str
    feature_cols: list[str]
    numeric_cols: list[str]
    categorical_cols: list[str]
    skipped_cols: list[tuple[str, str]]
    feature_schemas: dict[str, FeatureSchema]
    top_factors: list[FactorInsight]
    factors_by_model: dict[str, list[FactorInsight]]
    train_rows: int
    test_rows: int
    train_positive_count: int
    test_positive_count: int
    smote_applied: bool
    smote_reason: str
    total_employees: int
    stayed_count: int
    left_count: int
    attrition_rate: float
    column_reports: list[ColumnReport]
    baseline_row: dict[str, Any]
    baseline_probability: float
    created_at: str
    library_versions: dict[str, str]


@dataclass
class PredictionResult:
    """Real-time attrition risk prediction for a single employee."""

    probability: float
    risk_tier: str  # "Low Risk" | "Medium Risk" | "High Risk"
    summary: str
    top_drivers: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Normalization & Dtype Helpers (pandas 2.x & 3.x safe)
# ---------------------------------------------------------------------------

def _normalize_token(text: str) -> str:
    """Lowercase alphanumeric-only token for robust header matching."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _is_bool_series(series: pd.Series) -> bool:
    """Check boolean dtype safely (must run BEFORE is_numeric_dtype)."""
    return bool(pd.api.types.is_bool_dtype(series))


def _is_datetime_series(series: pd.Series) -> bool:
    """Check datetime dtype safely across pandas 2.x/3.x."""
    return bool(pd.api.types.is_datetime64_any_dtype(series))


def _is_numeric_series(series: pd.Series) -> bool:
    """Check numeric dtype excluding booleans."""
    if _is_bool_series(series) or _is_datetime_series(series):
        return False
    return bool(pd.api.types.is_numeric_dtype(series))


def _clean_string_value(val: Any) -> str:
    """Normalize a non-null scalar into a clean display string."""
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, (float, np.floating)):
        if float(val).is_integer():
            return str(int(val))
        return f"{float(val):.6g}"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return str(val).strip()


def _deduplicate_columns(columns: Sequence[Any]) -> list[str]:
    """Strip whitespace and deduplicate repeated/empty column headers."""
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for idx, col in enumerate(columns):
        base = str(col).strip() if col is not None and not pd.isna(col) else ""
        if not base or base.lower().startswith("unnamed:"):
            base = base if base else f"Column_{idx + 1}"
        if base in seen:
            seen[base] += 1
            new_name = f"{base}_{seen[base]}"
            while new_name in seen:
                seen[base] += 1
                new_name = f"{base}_{seen[base]}"
            seen[new_name] = 0
            cleaned.append(new_name)
        else:
            seen[base] = 0
            cleaned.append(base)
    return cleaned


def _clean_dataframe_shell(df: pd.DataFrame) -> pd.DataFrame:
    """Copy DataFrame, normalize headers, drop completely empty rows."""
    cleaned = df.copy()
    cleaned.columns = _deduplicate_columns(cleaned.columns)
    cleaned = cleaned.dropna(how="all").reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("The uploaded file contains no employee rows.")
    if len(cleaned.columns) < 2:
        raise ValueError(
            "The uploaded file needs at least 2 columns (an outcome column and at least one feature)."
        )
    return cleaned


def _prepare_numeric_series(series: pd.Series) -> pd.Series:
    """Convert any numeric or nullable numeric series to float64 with np.nan missing values."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.astype("float64")


def _prepare_categorical_series(series: pd.Series) -> pd.Series:
    """Convert a non-numeric or boolean series to sklearn-safe strings with np.nan missing values."""
    values: list[Any] = []
    for val in series.tolist():
        if pd.isna(val):
            values.append(np.nan)
        else:
            text = _clean_string_value(val)
            values.append(np.nan if text == "" else text)
    return pd.Series(values, index=series.index, dtype=object)


def _prepare_model_matrix(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> pd.DataFrame:
    """Build a leak-free, pandas 2.x/3.x-safe DataFrame matching the pipeline schema."""
    data: dict[str, pd.Series] = {}
    for col in numeric_cols:
        if col in df.columns:
            data[col] = _prepare_numeric_series(df[col])
        else:
            data[col] = pd.Series(np.nan, index=df.index, dtype="float64")
    for col in categorical_cols:
        if col in df.columns:
            data[col] = _prepare_categorical_series(df[col])
        else:
            data[col] = pd.Series(np.nan, index=df.index, dtype=object)
    ordered_cols = list(numeric_cols) + list(categorical_cols)
    return pd.DataFrame(data, index=df.index)[ordered_cols]


# ---------------------------------------------------------------------------
# File Ingestion
# ---------------------------------------------------------------------------

def _sniff_delimiter(sample_text: str) -> str:
    """Detect CSV delimiter safely, defaulting to comma."""
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        counts = {sep: sample_text.count(sep) for sep in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _read_csv_bytes(raw: bytes) -> pd.DataFrame:
    """Read CSV bytes with encoding fallback and delimiter sniffing."""
    if not raw or not raw.strip():
        raise ValueError("The uploaded CSV file is empty.")

    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            sample = "\n".join(text.splitlines()[:25])
            sep = _sniff_delimiter(sample)
            return pd.read_csv(io.StringIO(text), sep=sep)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV file contains no readable data.") from exc
        except pd.errors.ParserError:
            try:
                text = raw.decode(encoding)
                return pd.read_csv(io.StringIO(text), sep=None, engine="python")
            except Exception as inner_exc:
                last_error = inner_exc

    raise ValueError(f"Could not read the CSV file: {last_error}")


def load_dataset(
    file_source: str | Path | io.BytesIO | Any,
    filename: str | None = None,
    sheet_name: str | int = 0,
) -> pd.DataFrame:
    """Safely load a CSV, XLSX, or XLS file into a cleaned DataFrame.

    Args:
        file_source: Path, bytes-like object, file handle, or Streamlit UploadedFile.
        filename: Optional explicit filename when reading from a generic stream.
        sheet_name: Excel worksheet name or 0-based index.

    Returns:
        Cleaned pandas DataFrame ready for profiling.
    """
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        name = filename or path.name
        raw = path.read_bytes()
    else:
        name = filename or getattr(file_source, "name", "")
        if hasattr(file_source, "getvalue"):
            raw = file_source.getvalue()
        elif hasattr(file_source, "read"):
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            raw = file_source.read()
        else:
            raise ValueError("Unsupported file input. Please upload a CSV or Excel file.")
        if isinstance(raw, str):
            raw = raw.encode("utf-8")

    if not name:
        raise ValueError("Could not determine file type. Use a .csv, .xlsx, or .xls file.")

    ext = Path(name).suffix.lower()
    if ext == ".csv":
        df = _read_csv_bytes(raw)
    elif ext == ".xlsx":
        try:
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet_name, engine="openpyxl")
        except ImportError as exc:
            raise RuntimeError(
                "Reading .xlsx files requires 'openpyxl'. Install it with: pip install openpyxl"
            ) from exc
        except Exception as exc:
            raise ValueError(f"Could not read the Excel (.xlsx) file: {exc}") from exc
    elif ext == ".xls":
        try:
            df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet_name, engine="xlrd")
        except ImportError as exc:
            raise RuntimeError(
                "Reading legacy .xls files requires 'xlrd'. Install it with: pip install xlrd "
                "or re-save the workbook as .xlsx or .csv."
            ) from exc
        except Exception as exc:
            raise ValueError(f"Could not read the Excel (.xls) file: {exc}") from exc
    else:
        raise ValueError(
            f"Unsupported file format '{ext}'. Please upload a .csv, .xlsx, or .xls file."
        )

    return _clean_dataframe_shell(df)


# ---------------------------------------------------------------------------
# Automatic Target Detection & Column Profiling
# ---------------------------------------------------------------------------

def get_target_values(df: pd.DataFrame, target_col: str) -> list[str]:
    """Return sorted unique non-null string representations for a target column."""
    if target_col not in df.columns:
        return []
    values = {_clean_string_value(v) for v in df[target_col].dropna().tolist()}
    values.discard("")
    return sorted(values)


def guess_positive_value(values: Sequence[str]) -> str:
    """Guess which category label represents an employee who left."""
    if not values:
        return ""
    best_val = str(values[-1])
    best_score = -1.0

    for val in values:
        raw_lower = str(val).strip().lower()
        score = 0.0
        for pattern, weight in POSITIVE_VALUE_PATTERNS:
            if raw_lower == pattern:
                score = max(score, weight + 2.0)
            elif len(pattern) > 2 and pattern in raw_lower:
                score = max(score, weight)
        for neg in NEGATIVE_VALUE_PATTERNS:
            if raw_lower == neg:
                score -= 6.0
        if score > best_score:
            best_score = score
            best_val = str(val)

    return best_val


def detect_target_columns(df: pd.DataFrame) -> list[TargetSuggestion]:
    """Rank candidate attrition target columns from best to least likely."""
    suggestions: list[TargetSuggestion] = []
    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        unique_vals = get_target_values(df, col)
        n_unique = len(unique_vals)
        if n_unique < 2 or n_unique > min(10, max(2, n_rows // 2)):
            continue

        col_lower = col.lower()
        norm_col = _normalize_token(col)
        score = 0.0
        reasons: list[str] = []

        for keyword, weight in TARGET_KEYWORDS:
            if keyword in col_lower or keyword in norm_col:
                score += weight
                reasons.append(f"name matches '{keyword}'")
                break

        is_binary = n_unique == 2
        if is_binary:
            score += 4.0
            reasons.append("exactly 2 values")
        else:
            score += 0.5
            reasons.append(f"{n_unique} values")

        suggested_pos = guess_positive_value(unique_vals)
        pos_lower = suggested_pos.strip().lower()
        if any(pos_lower == pat for pat, _ in POSITIVE_VALUE_PATTERNS):
            score += 3.0
            reasons.append(f"contains '{suggested_pos}'")

        if _is_bool_series(series):
            score += 1.5
            reasons.append("True/False column")

        if score >= 4.0:
            suggestions.append(
                TargetSuggestion(
                    column=col,
                    score=round(score, 2),
                    suggested_positive=suggested_pos,
                    unique_values=unique_vals,
                    is_binary=is_binary,
                    reason=", ".join(reasons).capitalize(),
                )
            )

    suggestions.sort(key=lambda item: (-item.score, 0 if item.is_binary else 1, item.column))

    # Fallback: guarantee at least one binary option if no keyword matched
    if not suggestions:
        for col in df.columns:
            unique_vals = get_target_values(df, col)
            if len(unique_vals) == 2:
                suggestions.append(
                    TargetSuggestion(
                        column=col,
                        score=1.0,
                        suggested_positive=guess_positive_value(unique_vals),
                        unique_values=unique_vals,
                        is_binary=True,
                        reason="Binary column (please confirm manually)",
                    )
                )

    return suggestions


def _detect_leakage_warning(col_name: str, series: pd.Series, y_binary: pd.Series | None = None) -> str | None:
    """Flag columns that look like post-departure data or leak the outcome."""
    col_lower = col_name.lower()
    norm_col = re.sub(r"[\s-]+", "_", col_lower)
    for hint in LEAKAGE_HINTS:
        if hint in norm_col:
            return (
                f"Possible hindsight column ('{hint.replace('_', ' ')}'). "
                "This may only be known after someone leaves."
            )

    if y_binary is not None and len(y_binary) >= 20:
        valid_mask = series.notna() & y_binary.notna()
        if valid_mask.sum() >= 20:
            s_valid = series[valid_mask]
            y_valid = y_binary[valid_mask]
            if _is_numeric_series(s_valid):
                num = _prepare_numeric_series(s_valid)
                if num.nunique(dropna=True) > 1:
                    corr = abs(float(num.corr(y_valid.astype(float))))
                    if not np.isnan(corr) and corr >= 0.90:
                        return (
                            f"Very strong correlation ({corr:.2f}) with leaving — "
                            "double-check this column isn't leaking the answer."
                        )
            else:
                cat = _prepare_categorical_series(s_valid)
                if 2 <= cat.nunique(dropna=True) <= 20:
                    rates = y_valid.groupby(cat).mean()
                    # Perfect separation across non-tiny groups
                    counts = y_valid.groupby(cat).count()
                    if (counts >= 5).sum() >= 2 and ((rates[counts >= 5] == 0.0) | (rates[counts >= 5] == 1.0)).all():
                        return (
                            "Values perfectly separate who stayed and left — "
                            "verify this is known before an employee departs."
                        )
    return None


def _is_email_column(col_name: str, sample_strings: list[str]) -> bool:
    if any(hint in col_name.lower() for hint in EMAIL_NAME_HINTS):
        return True
    if not sample_strings:
        return False
    hits = sum(1 for val in sample_strings if EMAIL_REGEX.match(val))
    return hits / len(sample_strings) >= 0.6


def _is_url_column(col_name: str, sample_strings: list[str]) -> bool:
    if any(hint in col_name.lower() for hint in URL_NAME_HINTS):
        return True
    if not sample_strings:
        return False
    hits = sum(1 for val in sample_strings if URL_REGEX.match(val))
    return hits / len(sample_strings) >= 0.6


def _is_phone_column(col_name: str, sample_strings: list[str]) -> bool:
    if any(hint in col_name.lower() for hint in PHONE_NAME_HINTS):
        return True
    if not sample_strings:
        return False
    hits = sum(
        1 for val in sample_strings if PHONE_REGEX.match(val) and sum(ch.isdigit() for ch in val) >= 7
    )
    return hits / len(sample_strings) >= 0.7


def _is_name_column(col_name: str, unique_ratio: float) -> bool:
    norm = re.sub(r"[\s-]+", "_", col_name.lower())
    if any(hint in norm for hint in NAME_HINTS) and unique_ratio >= 0.5:
        return True
    if norm == "name" and unique_ratio >= 0.6:
        return True
    return False


def _is_id_column(col_name: str, series: pd.Series, unique_count: int, non_null_count: int) -> bool:
    if non_null_count == 0:
        return False
    unique_ratio = unique_count / non_null_count
    norm_compact = _normalize_token(col_name)
    col_lower = col_name.lower()

    has_id_name = norm_compact in ID_EXACT_TOKENS or any(col_lower.endswith(sfx) for sfx in ID_SUFFIX_TOKENS)
    if has_id_name and unique_ratio >= 0.5:
        return True

    # Non-floating integer sequence or string code that is nearly unique per employee
    if non_null_count >= 10 and unique_ratio >= HIGH_UNIQUE_RATIO:
        if not _is_numeric_series(series):
            return True
        # Numeric ID check: strictly integer-like values with ID-like name or sequential spacing
        num = _prepare_numeric_series(series).dropna()
        if len(num) >= 10 and (num % 1 == 0).all():
            sorted_vals = np.sort(num.to_numpy())
            diffs = np.diff(sorted_vals)
            if has_id_name or (len(diffs) > 0 and np.median(diffs) == 1 and num.nunique() == len(num)):
                return True
    return False


def _encode_target_series(series: pd.Series, positive_label: str) -> pd.Series:
    """Map target column to binary 1 (positive_label) / 0 (all others), keeping NaN as NA."""
    pos_clean = str(positive_label).strip()
    mapped: list[float] = []
    for val in series.tolist():
        if pd.isna(val):
            mapped.append(np.nan)
        else:
            mapped.append(1.0 if _clean_string_value(val) == pos_clean else 0.0)
    return pd.Series(mapped, index=series.index, dtype="float64")


def analyze_dataset(
    df: pd.DataFrame,
    target_col: str | None = None,
    positive_label: str | None = None,
) -> DatasetAnalysis:
    """Profile every column, detect types, missing values, IDs, constants, and targets."""
    cleaned = _clean_dataframe_shell(df)
    n_rows, n_cols = cleaned.shape

    suggestions = detect_target_columns(cleaned)
    chosen_target = target_col if target_col in cleaned.columns else (suggestions[0].column if suggestions else None)
    y_binary: pd.Series | None = None
    if chosen_target is not None:
        pos = positive_label or guess_positive_value(get_target_values(cleaned, chosen_target))
        if pos:
            y_binary = _encode_target_series(cleaned[chosen_target], pos)

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    reports: list[ColumnReport] = []

    missing_total = int(cleaned.isna().sum().sum())
    missing_pct = (missing_total / (n_rows * n_cols) * 100.0) if (n_rows * n_cols) > 0 else 0.0

    for col in cleaned.columns:
        series = cleaned[col]
        missing_count = int(series.isna().sum())
        col_missing_pct = round(missing_count / n_rows * 100.0, 1) if n_rows > 0 else 0.0
        non_null = series.dropna()
        non_null_count = len(non_null)
        unique_count = int(non_null.nunique())
        unique_ratio = (unique_count / non_null_count) if non_null_count > 0 else 0.0

        sample_raw = non_null.head(25).tolist()
        sample_strings = [_clean_string_value(v) for v in sample_raw if _clean_string_value(v) != ""]
        sample_display = list(dict.fromkeys(sample_strings))[:4]

        if _is_bool_series(series):
            detected_type = "Boolean"
        elif _is_datetime_series(series):
            detected_type = "Date/Time"
        elif _is_numeric_series(series):
            detected_type = "Numeric"
        else:
            detected_type = "Categorical"

        status = "Keep"
        reason = "Ready for AI modeling"
        leakage_warning: str | None = None

        if chosen_target is not None and col == chosen_target:
            status = "Target"
            reason = "Selected outcome column (Stayed vs. Left)"
        elif non_null_count == 0:
            status = "Skip"
            reason = "All values are empty"
        elif unique_count <= 1:
            status = "Skip"
            reason = "Constant column (same value for every employee)"
        elif detected_type == "Date/Time":
            status = "Skip"
            reason = "Raw date/time column (skipped automatically)"
        elif detected_type == "Categorical" and _is_email_column(col, sample_strings):
            status = "Skip"
            reason = "Email address (personal identifier)"
        elif detected_type == "Categorical" and _is_url_column(col, sample_strings):
            status = "Skip"
            reason = "Website or profile link"
        elif _is_phone_column(col, sample_strings) and not (
            detected_type == "Numeric" and non_null.median() < 1_000_000
        ):
            status = "Skip"
            reason = "Phone number (personal identifier)"
        elif detected_type == "Categorical" and _is_name_column(col, unique_ratio):
            status = "Skip"
            reason = "Employee name (personal identifier)"
        elif _is_id_column(col, series, unique_count, non_null_count):
            status = "Skip"
            reason = "Unique ID or record number"
        elif detected_type == "Categorical" and unique_count > MAX_CATEGORICAL_UNIQUE:
            status = "Skip"
            reason = f"Too many unique text values ({unique_count:,}) for reliable grouping"
        else:
            leakage_warning = _detect_leakage_warning(col, series, y_binary)
            if detected_type == "Numeric":
                numeric_cols.append(col)
                reason = "Numeric feature (median imputation + scaling)"
            else:
                categorical_cols.append(col)
                reason = "Category feature (most-frequent imputation + encoding)"

        reports.append(
            ColumnReport(
                name=col,
                detected_type=detected_type,
                missing_count=missing_count,
                missing_pct=col_missing_pct,
                unique_count=unique_count,
                sample_values=sample_display,
                status=status,
                reason=reason,
                leakage_warning=leakage_warning,
            )
        )

    return DatasetAnalysis(
        n_rows=n_rows,
        n_cols=n_cols,
        missing_total=missing_total,
        missing_pct=round(missing_pct, 1),
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        target_suggestions=suggestions,
        column_reports=reports,
    )


# ---------------------------------------------------------------------------
# Feature Schemas, Preprocessing & Importance Aggregation
# ---------------------------------------------------------------------------

def _build_feature_schemas(
    df: pd.DataFrame,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> tuple[dict[str, FeatureSchema], dict[str, Any]]:
    """Build UI-friendly schema definitions and median/mode baseline row."""
    schemas: dict[str, FeatureSchema] = {}
    baseline: dict[str, Any] = {}
    n_rows = max(len(df), 1)

    for col in numeric_cols:
        s = _prepare_numeric_series(df[col])
        valid = s.dropna()
        missing_pct = round(float(s.isna().sum()) / n_rows * 100.0, 1)
        if valid.empty:
            min_v, max_v, med_v, mean_v, is_int, step = 0.0, 1.0, 0.0, 0.0, False, 0.1
        else:
            min_v = float(valid.min())
            max_v = float(valid.max())
            med_v = float(valid.median())
            mean_v = float(valid.mean())
            is_int = bool(((valid % 1) == 0).all())
            span = max_v - min_v
            if is_int:
                step = 1.0
                med_v = float(round(med_v))
            elif span <= 10:
                step = 0.1
            elif span <= 100:
                step = 0.5
            else:
                step = round(span / 100.0, 2) or 0.1

        schemas[col] = FeatureSchema(
            name=col,
            kind="numeric",
            default=int(med_v) if is_int else round(med_v, 2),
            missing_pct=missing_pct,
            min_val=min_v,
            max_val=max_v if max_v > min_v else min_v + 1.0,
            median_val=med_v,
            mean_val=mean_v,
            step=step,
            is_int=is_int,
        )
        baseline[col] = float(med_v)

    for col in categorical_cols:
        s = _prepare_categorical_series(df[col])
        missing_pct = round(float(s.isna().sum()) / n_rows * 100.0, 1)
        counts = s.dropna().value_counts()
        categories = sorted(counts.index.tolist())
        mode_val = str(counts.index[0]) if not counts.empty else ""
        schemas[col] = FeatureSchema(
            name=col,
            kind="categorical",
            default=mode_val,
            missing_pct=missing_pct,
            categories=categories,
        )
        baseline[col] = mode_val

    return schemas, baseline


def _build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer compatible with pandas 2.x/3.x and SMOTE."""
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, list(numeric_cols)))

    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, list(categorical_cols)))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _extract_raw_importances(estimator: Any) -> np.ndarray | None:
    """Return 1D non-negative importance vector from a fitted classifier."""
    if hasattr(estimator, "feature_importances_"):
        arr = np.asarray(estimator.feature_importances_, dtype=float)
        return np.abs(np.nan_to_num(arr, nan=0.0))
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        if coef.ndim == 2:
            arr = np.abs(coef[0])
        else:
            arr = np.abs(coef)
        return np.nan_to_num(arr, nan=0.0)
    return None


def _aggregate_importances_to_columns(
    pipeline: Any,
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> dict[str, float]:
    """Map transformed/one-hot feature importances back to exact original column names.

    Returns percentages summing to exactly 100.0% (or uniform percentages if all
    raw importances are zero).
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    raw_imp = _extract_raw_importances(estimator)

    all_cols = list(numeric_cols) + list(categorical_cols)
    totals: dict[str, float] = {col: 0.0 for col in all_cols}
    if not all_cols or raw_imp is None:
        return totals

    cursor = 0
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder" or not cols:
            continue
        if name == "num":
            for col in cols:
                if cursor < len(raw_imp):
                    totals[col] += float(raw_imp[cursor])
                cursor += 1
        elif name == "cat":
            encoder: OneHotEncoder = transformer.named_steps["encoder"]
            # Default input_features=None guarantees names "x{idx}_{category}"
            ohe_names = encoder.get_feature_names_out()
            for encoded_name in ohe_names:
                match = re.match(r"^x(\d+)_", str(encoded_name))
                if match and cursor < len(raw_imp):
                    col_idx = int(match.group(1))
                    if 0 <= col_idx < len(cols):
                        totals[cols[col_idx]] += float(raw_imp[cursor])
                cursor += 1

    total_sum = sum(totals.values())
    if total_sum <= 0.0:
        equal = round(100.0 / len(all_cols), 2)
        result = {col: equal for col in all_cols}
        result[all_cols[0]] = round(result[all_cols[0]] + (100.0 - sum(result.values())), 2)
        return result

    pct = {col: (val / total_sum) * 100.0 for col, val in totals.items()}
    rounded = {col: round(val, 2) for col, val in pct.items()}
    # Ensure exact 100.00% sum by applying rounding residue to top contributor
    top_col = max(rounded, key=rounded.get)
    rounded[top_col] = round(rounded[top_col] + (100.0 - sum(rounded.values())), 2)
    return rounded


def _describe_factor_direction(
    df: pd.DataFrame,
    y_binary: pd.Series,
    col: str,
    is_numeric: bool,
) -> tuple[str, str]:
    """Generate a plain-English takeaway showing how a column relates to leaving."""
    valid = y_binary.notna() & df[col].notna()
    if valid.sum() < 6:
        return "Not enough rows to summarize a clear pattern.", "Varies by group"

    if is_numeric:
        vals = _prepare_numeric_series(df.loc[valid, col])
        yv = y_binary.loc[valid]
        median_val = float(vals.median())
        low_mask = vals <= median_val
        high_mask = vals > median_val
        if low_mask.sum() < 2 or high_mask.sum() < 2:
            # Try splitting strictly below/above mean
            mean_val = float(vals.mean())
            low_mask = vals <= mean_val
            high_mask = vals > mean_val
            split_label = f"{mean_val:,.1f}"
        else:
            split_label = f"{median_val:,.1f}"

        if low_mask.sum() == 0 or high_mask.sum() == 0:
            return "Values are tightly clustered across employees.", "Varies by group"

        low_rate = float(yv[low_mask].mean()) * 100.0
        high_rate = float(yv[high_mask].mean()) * 100.0
        diff = high_rate - low_rate
        if abs(diff) < 1.5:
            return (
                f"Leaving rate is similar above ({high_rate:.1f}%) and below ({low_rate:.1f}%) {split_label}.",
                "Varies by group",
            )
        if diff > 0:
            return (
                f"Higher values (above {split_label}) show a {high_rate:.1f}% leaving rate vs. {low_rate:.1f}% below.",
                "Higher risk",
            )
        return (
            f"Lower values (up to {split_label}) show a {low_rate:.1f}% leaving rate vs. {high_rate:.1f}% above.",
            "Lower risk",
        )

    cats = _prepare_categorical_series(df.loc[valid, col])
    yv = y_binary.loc[valid]
    summary = (
        pd.DataFrame({"cat": cats, "y": yv})
        .groupby("cat", observed=False)["y"]
        .agg(["count", "mean"])
    )
    min_group = max(3, int(len(yv) * 0.02))
    filtered = summary[summary["count"] >= min_group]
    if len(filtered) >= 2:
        summary = filtered
    if len(summary) < 2:
        return "Most employees belong to a single group.", "Varies by group"

    top_row = summary.sort_values("mean", ascending=False).iloc[0]
    bot_row = summary.sort_values("mean", ascending=True).iloc[0]
    top_name = str(top_row.name)
    bot_name = str(bot_row.name)
    top_rate = float(top_row["mean"]) * 100.0
    bot_rate = float(bot_row["mean"]) * 100.0
    return (
        f"'{top_name}' has the highest leaving rate ({top_rate:.1f}%), compared with {bot_rate:.1f}% for '{bot_name}'.",
        "Varies by group",
    )


# ---------------------------------------------------------------------------
# Model Training & Benchmarking
# ---------------------------------------------------------------------------

def _build_candidate_models(random_state: int = 42) -> list[tuple[str, Any]]:
    """Construct the three benchmark classifiers."""
    return [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
                verbosity=0,
            ),
        ),
    ]


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, list[float], list[float], list[float]]:
    """Compute ROC-AUC and curve points safely even for tiny single-class splits."""
    if len(np.unique(y_true)) < 2:
        return float("nan"), [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]
    auc = float(roc_auc_score(y_true, y_prob))
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    # Replace inf threshold for JSON/UI friendliness
    clean_thresholds = [float(t) if np.isfinite(t) else 1.0 for t in thresholds]
    return (
        round(auc, 4),
        [round(float(v), 4) for v in fpr],
        [round(float(v), 4) for v in tpr],
        [round(t, 4) for t in clean_thresholds],
    )


def _rank_model_key(m: ModelMetrics) -> tuple[float, float, float, float]:
    """Select winner by ROC-AUC, tie-breaking on F1, Recall, then Accuracy."""
    auc_key = -1.0 if np.isnan(m.roc_auc) else m.roc_auc
    return (auc_key, m.f1, m.recall, m.accuracy)


def train_models(
    df: pd.DataFrame,
    target_col: str,
    positive_label: str,
    excluded_cols: Sequence[str] | None = None,
    use_smote: bool = True,
    test_size: float = 0.2,
    random_state: int = 42,
    progress_callback: Callable[[float, str], None] | None = None,
) -> TrainingBundle:
    """Run the complete leak-free AutoML workflow on any employee DataFrame.

    Args:
        df: Raw uploaded employee DataFrame.
        target_col: Column indicating whether an employee stayed or left.
        positive_label: Value inside ``target_col`` representing "Employee Left".
        excluded_cols: Optional user-selected columns to drop (e.g., leakage warnings).
        use_smote: Whether to apply SMOTE on training data when minority rows suffice.
        test_size: Fraction reserved for hold-out testing.
        random_state: Reproducible seed.
        progress_callback: Optional ``(fraction, message)`` hook for live UI progress.

    Returns:
        TrainingBundle containing fitted pipelines, metrics, factor insights, and schemas.
    """
    def _report(pct: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(pct, message)

    _report(0.08, "Cleaning headers and checking employee outcome column...")
    cleaned = _clean_dataframe_shell(df)
    if target_col not in cleaned.columns:
        raise ValueError(f"Target column '{target_col}' was not found in the dataset.")

    y_all = _encode_target_series(cleaned[target_col], positive_label)
    valid_target_mask = y_all.notna()
    cleaned = cleaned.loc[valid_target_mask].reset_index(drop=True)
    y = y_all.loc[valid_target_mask].astype(int).reset_index(drop=True)

    unique_targets = get_target_values(cleaned, target_col)
    if y.nunique() < 2:
        raise ValueError(
            f"Target column '{target_col}' must contain both employees who left "
            f"('{positive_label}') and employees who stayed."
        )
    other_labels = [lbl for lbl in unique_targets if lbl != str(positive_label).strip()]
    negative_label = other_labels[0] if len(other_labels) == 1 else "Stayed / Other"

    _report(0.20, "Analyzing columns, missing values, and skipping IDs/constants...")
    analysis = analyze_dataset(cleaned, target_col=target_col, positive_label=positive_label)
    excluded_set = set(excluded_cols or [])

    numeric_cols = [c for c in analysis.numeric_cols if c not in excluded_set]
    categorical_cols = [c for c in analysis.categorical_cols if c not in excluded_set]
    feature_cols = numeric_cols + categorical_cols

    if not feature_cols:
        raise ValueError(
            "No usable predictor columns remain after removing IDs, constants, and excluded columns."
        )

    skipped_cols: list[tuple[str, str]] = []
    for rep in analysis.column_reports:
        if rep.status == "Skip":
            skipped_cols.append((rep.name, rep.reason))
        elif rep.name in excluded_set and rep.name != target_col:
            skipped_cols.append((rep.name, "Excluded manually by user"))

    X = _prepare_model_matrix(cleaned, numeric_cols, categorical_cols)
    feature_schemas, baseline_row = _build_feature_schemas(cleaned, numeric_cols, categorical_cols)

    # Stratified split when feasible
    class_counts = y.value_counts()
    min_total_class = int(class_counts.min())
    n_total = len(y)
    if n_total < 8:
        raise ValueError(
            f"Only {n_total} usable employee rows found. Please provide at least 8 rows to train AI models."
        )

    stratify_arg = y if (min_total_class >= 2 and int(round(n_total * test_size)) >= 2) else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )

    # Decide SMOTE eligibility strictly using the TRAINING fold
    train_counts = y_train.value_counts()
    min_train_class = int(train_counts.min())
    max_train_class = int(train_counts.max())
    if not use_smote:
        apply_smote = False
        smote_reason = "Turned off by user."
    elif min_train_class < MIN_SMOTE_MINORITY_ROWS:
        apply_smote = False
        smote_reason = (
            f"Skipped automatically because the smaller group only has {min_train_class} "
            f"training row(s) (needs at least {MIN_SMOTE_MINORITY_ROWS})."
        )
    elif min_train_class == max_train_class:
        apply_smote = False
        smote_reason = "Skipped automatically because Stayed and Left groups are already balanced."
    else:
        apply_smote = True
        smote_reason = (
            f"Applied to training data only to balance minority group ({min_train_class} rows) "
            f"with majority group ({max_train_class} rows)."
        )

    candidates = _build_candidate_models(random_state=random_state)
    fitted_models: dict[str, Any] = {}
    metrics_map: dict[str, ModelMetrics] = {}
    factors_by_model: dict[str, list[FactorInsight]] = {}

    y_test_arr = y_test.to_numpy()
    total_models = len(candidates)

    for idx, (model_name, estimator) in enumerate(candidates):
        _report(0.32 + (idx / total_models) * 0.52, f"Training & testing {model_name}...")
        preprocessor = _build_preprocessor(numeric_cols, categorical_cols)
        steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
        if apply_smote:
            steps.append(("smote", SMOTE(random_state=random_state, k_neighbors=5)))
        steps.append(("model", estimator))
        pipeline = ImbPipeline(steps=steps)

        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        elapsed = round(time.perf_counter() - t0, 3)

        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        roc_auc, fpr, tpr, thresholds = _safe_roc_auc(y_test_arr, y_prob)
        cm = confusion_matrix(y_test_arr, y_pred, labels=[0, 1]).tolist()

        metrics_map[model_name] = ModelMetrics(
            name=model_name,
            roc_auc=roc_auc,
            accuracy=round(float(accuracy_score(y_test_arr, y_pred)), 4),
            precision=round(float(precision_score(y_test_arr, y_pred, zero_division=0)), 4),
            recall=round(float(recall_score(y_test_arr, y_pred, zero_division=0)), 4),
            f1=round(float(f1_score(y_test_arr, y_pred, zero_division=0)), 4),
            confusion_matrix=cm,
            fpr=fpr,
            tpr=tpr,
            thresholds=thresholds,
            y_test=y_test_arr.tolist(),
            y_prob_test=[round(float(p), 5) for p in y_prob],
            smote_applied=apply_smote,
            training_seconds=elapsed,
        )
        fitted_models[model_name] = pipeline

        # Extract aggregated percentages per original column
        agg_pct = _aggregate_importances_to_columns(pipeline, numeric_cols, categorical_cols)
        sorted_factors = sorted(agg_pct.items(), key=lambda kv: -kv[1])
        factor_list: list[FactorInsight] = []
        for col, pct in sorted_factors:
            is_num = col in numeric_cols
            insight, direction = _describe_factor_direction(cleaned, y, col, is_num)
            factor_list.append(
                FactorInsight(
                    feature=col,
                    importance_pct=round(pct, 2),
                    feature_type="Numeric" if is_num else "Category",
                    insight=insight,
                    risk_direction=direction,
                )
            )
        factors_by_model[model_name] = factor_list

    _report(0.90, "Selecting winning model & summarizing top drivers...")
    winner_name = max(metrics_map.values(), key=_rank_model_key).name
    metrics_map[winner_name].is_winner = True

    baseline_df = _prepare_model_matrix(pd.DataFrame([baseline_row]), numeric_cols, categorical_cols)
    baseline_prob = float(fitted_models[winner_name].predict_proba(baseline_df)[0, 1])

    left_count = int(y.sum())
    stayed_count = int(len(y) - left_count)
    attrition_rate = round(left_count / len(y) * 100.0, 2)

    bundle = TrainingBundle(
        winner_name=winner_name,
        models=fitted_models,
        metrics=metrics_map,
        target_col=target_col,
        positive_label=str(positive_label).strip(),
        negative_label=negative_label,
        feature_cols=feature_cols,
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        skipped_cols=skipped_cols,
        feature_schemas=feature_schemas,
        top_factors=factors_by_model[winner_name],
        factors_by_model=factors_by_model,
        train_rows=len(X_train),
        test_rows=len(X_test),
        train_positive_count=int(y_train.sum()),
        test_positive_count=int(y_test.sum()),
        smote_applied=apply_smote,
        smote_reason=smote_reason,
        total_employees=len(y),
        stayed_count=stayed_count,
        left_count=left_count,
        attrition_rate=attrition_rate,
        column_reports=analysis.column_reports,
        baseline_row=baseline_row,
        baseline_probability=round(baseline_prob, 5),
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        library_versions={
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    )

    _report(1.0, f"Done! Best model: {winner_name}.")
    return bundle


# ---------------------------------------------------------------------------
# Predictions, Risk Tiers & Model Persistence
# ---------------------------------------------------------------------------

def classify_risk_tier(probability: float) -> str:
    """Translate a leaving probability (0.0–1.0) into a plain-English risk tier."""
    if probability >= 0.65:
        return "High Risk"
    if probability >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def predict_employee(
    bundle: TrainingBundle,
    employee_data: Mapping[str, Any],
    model_name: str | None = None,
    explain_top_k: int = 5,
) -> PredictionResult:
    """Predict attrition probability for one employee with plain-English risk drivers.

    Drivers are computed via fast baseline perturbation: comparing the employee's
    predicted probability against replacing each top feature with the company
    median/mode baseline.
    """
    chosen_model = model_name if (model_name and model_name in bundle.models) else bundle.winner_name
    pipeline = bundle.models[chosen_model]

    row_dict = {col: employee_data.get(col, np.nan) for col in bundle.feature_cols}
    row_df = _prepare_model_matrix(pd.DataFrame([row_dict]), bundle.numeric_cols, bundle.categorical_cols)
    prob = float(pipeline.predict_proba(row_df)[0, 1])
    risk_tier = classify_risk_tier(prob)

    # Perturb top 12 globally important features (or all if <= 12) for fast live UI updates
    factors = bundle.factors_by_model.get(chosen_model, bundle.top_factors)
    candidate_cols = [f.feature for f in factors[:12]]

    perturbed_rows: list[dict[str, Any]] = []
    valid_cols: list[str] = []
    for col in candidate_cols:
        base_val = bundle.baseline_row.get(col)
        cur_val = row_dict.get(col)
        if pd.isna(cur_val):
            continue
        if _clean_string_value(cur_val) == _clean_string_value(base_val):
            continue
        mod = dict(row_dict)
        mod[col] = base_val
        perturbed_rows.append(mod)
        valid_cols.append(col)

    drivers: list[dict[str, Any]] = []
    if perturbed_rows:
        p_df = _prepare_model_matrix(
            pd.DataFrame(perturbed_rows),
            bundle.numeric_cols,
            bundle.categorical_cols,
        )
        p_probs = pipeline.predict_proba(p_df)[:, 1]
        for col, without_prob in zip(valid_cols, p_probs):
            delta_pp = (prob - float(without_prob)) * 100.0
            if abs(delta_pp) >= 0.2:
                drivers.append(
                    {
                        "feature": col,
                        "value": _clean_string_value(row_dict[col]),
                        "baseline": _clean_string_value(bundle.baseline_row.get(col)),
                        "impact_pp": round(delta_pp, 1),
                        "effect": "Increases risk" if delta_pp > 0 else "Lowers risk",
                    }
                )
        drivers.sort(key=lambda d: -abs(d["impact_pp"]))
        drivers = drivers[:explain_top_k]

    pct_text = f"{prob * 100:.1f}%"
    if risk_tier == "High Risk":
        summary = (
            f"This employee has a {pct_text} estimated likelihood of leaving. "
            "Consider a proactive check-in to address workload, growth, or compensation concerns."
        )
    elif risk_tier == "Medium Risk":
        summary = (
            f"This employee shows moderate risk ({pct_text}). "
            "Keeping engagement strong and monitoring key drivers is recommended."
        )
    else:
        summary = (
            f"This employee looks likely to stay ({pct_text} estimated leaving risk). "
            "Continue regular recognition and career support."
        )

    return PredictionResult(
        probability=round(prob, 4),
        risk_tier=risk_tier,
        summary=summary,
        top_drivers=drivers,
    )


def score_dataframe(
    bundle: TrainingBundle,
    df: pd.DataFrame,
    model_name: str | None = None,
) -> pd.DataFrame:
    """Batch-score an employee DataFrame with leaving probabilities and risk tiers."""
    chosen_model = model_name if (model_name and model_name in bundle.models) else bundle.winner_name
    pipeline = bundle.models[chosen_model]

    X = _prepare_model_matrix(df, bundle.numeric_cols, bundle.categorical_cols)
    probs = pipeline.predict_proba(X)[:, 1]

    scored = df.copy().reset_index(drop=True)
    scored["Predicted_Leaving_Risk_%"] = np.round(probs * 100.0, 1)
    scored["Risk_Tier"] = [classify_risk_tier(float(p)) for p in probs]
    return scored.sort_values("Predicted_Leaving_Risk_%", ascending=False).reset_index(drop=True)


def save_bundle(bundle: TrainingBundle, path: str | Path) -> Path:
    """Persist a trained bundle to disk using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return out_path


def bundle_to_bytes(bundle: TrainingBundle) -> bytes:
    """Serialize a trained bundle to bytes (handy for Streamlit downloads)."""
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()


def load_bundle(path_or_bytes: str | Path | bytes | io.BytesIO) -> TrainingBundle:
    """Load a persisted TrainingBundle from disk or raw bytes."""
    if isinstance(path_or_bytes, (str, Path)):
        obj = joblib.load(Path(path_or_bytes))
    elif isinstance(path_or_bytes, bytes):
        obj = joblib.load(io.BytesIO(path_or_bytes))
    else:
        obj = joblib.load(path_or_bytes)

    if not isinstance(obj, TrainingBundle):
        raise ValueError("The selected file is not a valid trained attrition model bundle.")
    return obj
