"""Data management foundation for FactoryGuard AI.

Provides Streamlit-compatible utilities for generating, loading, validating,
cleaning, summarizing, and auditing manufacturing disruption datasets.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "machine_id",
    "production_line",
    "temperature",
    "vibration",
    "machine_status",
    "maintenance_days_overdue",
    "material_stock",
    "material_required",
    "defect_percentage",
    "workers_available",
    "workers_required",
    "production_output",
    "production_target",
)

STRING_COLUMNS: Tuple[str, ...] = (
    "machine_id",
    "production_line",
    "machine_status",
)

NUMERIC_COLUMNS: Tuple[str, ...] = (
    "temperature",
    "vibration",
    "maintenance_days_overdue",
    "material_stock",
    "material_required",
    "defect_percentage",
    "workers_available",
    "workers_required",
    "production_output",
    "production_target",
)

NON_NEGATIVE_COLUMNS: Tuple[str, ...] = (
    "vibration",
    "maintenance_days_overdue",
    "material_stock",
    "material_required",
    "defect_percentage",
    "workers_available",
    "workers_required",
    "production_output",
    "production_target",
)

SUPPORTED_MACHINE_STATUSES: Tuple[str, ...] = (
    "Running",
    "Idle",
    "Maintenance",
    "Stopped",
    "Down",
)

DEFAULT_SAMPLE_DATA_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "sample_factory_data.csv"
)

_NULL_TOKENS = frozenset({"", "nan", "none", "null", "na", "n/a"})
_PRODUCTION_LINES = ("Line-A", "Line-B", "Line-C", "Line-D")


@dataclass(frozen=True)
class ValidationConfig:
    """Configuration rules for manufacturing dataset cleaning and quality checks."""

    temp_min: float = -10.0
    temp_max: float = 200.0
    supported_statuses: Tuple[str, ...] = SUPPORTED_MACHINE_STATUSES
    deduplicate_machine_ids: bool = True

    def __post_init__(self) -> None:
        if self.temp_min > self.temp_max:
            raise ValueError(
                f"Invalid temperature bounds: temp_min ({self.temp_min}) "
                f"must be <= temp_max ({self.temp_max})."
            )
        if not self.supported_statuses:
            raise ValueError("supported_statuses must contain at least one status.")


def _ensure_dataframe(df: Any) -> pd.DataFrame:
    """Verify that the input object is a Pandas DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas.DataFrame, got {type(df).__name__}.")
    return df


def _is_missing_series(series: pd.Series) -> pd.Series:
    """Return a boolean mask where values are null, blank, or null-like tokens."""
    is_na = series.isna()
    as_text = series.astype(str).str.strip().str.lower()
    return is_na | as_text.isin(_NULL_TOKENS)


def _coerce_numeric_series(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Coerce a Series to float64 while flagging non-missing invalid/infinite values.

    Returns:
        Tuple of (coerced_float_series, invalid_non_missing_mask).
    """
    missing_mask = _is_missing_series(series)
    if pd.api.types.is_bool_dtype(series):
        invalid_mask = ~missing_mask
        coerced = pd.Series(np.nan, index=series.index, dtype="float64")
        return coerced, invalid_mask

    # Guard against Python bool objects embedded in an object-dtype Series.
    if series.dtype == object:
        bool_obj_mask = series.map(lambda v: isinstance(v, bool))
    else:
        bool_obj_mask = pd.Series(False, index=series.index)

    numeric = pd.to_numeric(series, errors="coerce").astype("float64")
    numeric = numeric.mask(bool_obj_mask, np.nan)

    inf_mask = np.isinf(numeric.fillna(0.0))
    numeric = numeric.mask(inf_mask, np.nan)

    invalid_mask = (~missing_mask) & (numeric.isna() | inf_mask | bool_obj_mask)
    return numeric, invalid_mask


def _clean_string_series(series: pd.Series) -> pd.Series:
    """Trim strings and normalize blank/null-like tokens to np.nan."""
    missing_mask = _is_missing_series(series)
    cleaned = series.astype(str).str.strip()
    return cleaned.where(~missing_mask, np.nan).astype(object)


def _status_lookup(supported_statuses: Tuple[str, ...]) -> Dict[str, str]:
    """Map lowercase status names to their canonical spelling."""
    return {status.strip().lower(): status for status in supported_statuses}


def _to_native_number(value: Any) -> Optional[float]:
    """Convert NumPy scalar to native Python float, returning None for NaN."""
    if value is None or pd.isna(value):
        return None
    return round(float(value), 4)


def _build_scenario_record(
    index: int,
    scenario: str,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Synthesize one realistic machine telemetry record for a named scenario."""
    machine_id = f"M-{101 + index}"
    line = _PRODUCTION_LINES[index % len(_PRODUCTION_LINES)]

    # Baseline healthy operating profile
    temperature = float(rng.uniform(62.0, 78.0))
    vibration = float(rng.uniform(1.5, 3.8))
    status = "Running"
    overdue = 0
    material_required = int(rng.integers(450, 651))
    material_stock = int(material_required + rng.integers(150, 500))
    defect_pct = float(rng.uniform(0.5, 2.5))
    workers_required = int(rng.integers(15, 23))
    workers_available = workers_required + int(rng.integers(0, 3))
    target = int(rng.choice([900, 950, 1000, 1050]))
    output = int(target * float(rng.uniform(0.92, 1.02)))

    if scenario == "healthy_idle":
        status = "Idle"
        temperature = float(rng.uniform(55.0, 65.0))
        vibration = float(rng.uniform(0.5, 1.6))
        output = 0
        target = 500
    elif scenario == "healthy_maintenance":
        status = "Maintenance"
        temperature = float(rng.uniform(50.0, 62.0))
        vibration = float(rng.uniform(0.2, 1.2))
        output = 0
        target = 0
    elif scenario == "elevated_temp":
        temperature = float(rng.uniform(92.0, 112.0))
        vibration = float(rng.uniform(3.2, 4.6))
        defect_pct = float(rng.uniform(2.2, 4.0))
        output = int(target * float(rng.uniform(0.82, 0.92)))
    elif scenario == "abnormal_vibration":
        vibration = float(rng.uniform(7.5, 12.0))
        temperature = float(rng.uniform(73.0, 82.0))
        defect_pct = float(rng.uniform(2.8, 4.8))
        output = int(target * float(rng.uniform(0.78, 0.90)))
    elif scenario == "overdue_maintenance":
        overdue = int(rng.integers(4, 16))
        temperature = float(rng.uniform(74.0, 83.0))
        vibration = float(rng.uniform(3.5, 5.0))
        output = int(target * float(rng.uniform(0.80, 0.91)))
    elif scenario == "material_shortage":
        material_stock = int(material_required * float(rng.uniform(0.15, 0.48)))
        output = int(target * float(rng.uniform(0.45, 0.72)))
        if rng.random() < 0.35:
            status = "Stopped"
    elif scenario == "quality_defect":
        defect_pct = float(rng.uniform(6.5, 14.0))
        output = int(target * float(rng.uniform(0.75, 0.90)))
    elif scenario == "workforce_shortage":
        workers_available = max(1, int(workers_required * float(rng.uniform(0.45, 0.65))))
        output = int(target * float(rng.uniform(0.60, 0.76)))
    elif scenario == "multi_issue":
        temperature = float(rng.uniform(90.0, 114.0))
        vibration = float(rng.uniform(8.0, 12.5))
        overdue = int(rng.integers(4, 12))
        material_stock = int(material_required * float(rng.uniform(0.20, 0.45)))
        defect_pct = float(rng.uniform(7.5, 15.0))
        workers_available = max(1, int(workers_required * float(rng.uniform(0.45, 0.65))))
        output = int(target * float(rng.uniform(0.35, 0.72)))
        status = str(rng.choice(["Running", "Down", "Stopped"]))

    return {
        "machine_id": machine_id,
        "production_line": line,
        "temperature": round(temperature, 1),
        "vibration": round(vibration, 1),
        "machine_status": status,
        "maintenance_days_overdue": overdue,
        "material_stock": material_stock,
        "material_required": material_required,
        "defect_percentage": round(defect_pct, 1),
        "workers_available": workers_available,
        "workers_required": workers_required,
        "production_output": output,
        "production_target": target,
    }


def generate_sample_data(
    num_machines: int = 30,
    seed: int = 42,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Generate realistic synthetic manufacturing telemetry data as a DataFrame.

    Produces a balanced mixture of healthy, moderate-risk, and high-risk
    machine operating conditions matching the FactoryGuard AI schema.

    Args:
        num_machines: Number of machine records to generate (must be >= 1).
        seed: Random seed for reproducible generation.
        output_path: Optional CSV path to write the generated DataFrame.

    Returns:
        A Pandas DataFrame containing the generated machine records.
    """
    if not isinstance(num_machines, int) or isinstance(num_machines, bool) or num_machines < 1:
        raise ValueError("num_machines must be a positive integer.")

    rng = np.random.default_rng(seed)

    # Ordered cycle ensures all required disruption scenarios appear whenever num_machines >= 10.
    scenario_cycle = [
        "healthy",
        "multi_issue",
        "healthy",
        "elevated_temp",
        "abnormal_vibration",
        "healthy",
        "overdue_maintenance",
        "material_shortage",
        "quality_defect",
        "workforce_shortage",
        "healthy",
        "healthy_idle",
        "healthy_maintenance",
        "healthy",
        "elevated_temp",
        "abnormal_vibration",
        "overdue_maintenance",
        "material_shortage",
        "healthy",
        "multi_issue",
    ]

    records = [
        _build_scenario_record(i, scenario_cycle[i % len(scenario_cycle)], rng)
        for i in range(num_machines)
    ]
    df = pd.DataFrame(records, columns=list(REQUIRED_COLUMNS))

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(destination, index=False)

    return df


def load_factory_data(
    file: Union[str, Path, IO[bytes], IO[str]],
) -> pd.DataFrame:
    """Safely load manufacturing data from a CSV file path or file-like object.

    Compatible with local paths as well as Streamlit UploadedFile / BytesIO / StringIO
    streams.

    Args:
        file: Path to a CSV file or an open readable file-like object.

    Returns:
        Loaded Pandas DataFrame with trimmed column names.

    Raises:
        ValueError: If the file argument is invalid, empty, or malformed CSV.
        FileNotFoundError: If a path-like input does not exist.
    """
    if file is None:
        raise ValueError("No file or file path provided.")

    read_target: Union[Path, IO[bytes], IO[str]]
    if isinstance(file, (str, Path)):
        raw_path = str(file).strip()
        if not raw_path:
            raise ValueError("File path cannot be empty.")
        path = Path(raw_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")
        if path.is_dir():
            raise ValueError(f"Expected a CSV file, but got a directory: {path}")
        read_target = path
    elif hasattr(file, "read"):
        if hasattr(file, "seekable") and file.seekable():
            file.seek(0)
        read_target = file
    else:
        raise TypeError(
            "file must be a file path (str or Path) or a readable file-like object."
        )

    string_dtypes = {col: object for col in STRING_COLUMNS}
    try:
        df = pd.read_csv(
            read_target,
            encoding="utf-8-sig",
            dtype=string_dtypes,
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The provided CSV file is empty.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Malformed CSV format: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Unable to decode CSV file as UTF-8: {exc}") from exc

    df.columns = [str(col).strip() for col in df.columns]
    if len(df.columns) == 0:
        raise ValueError("The provided CSV file contains no columns.")

    return df.copy()


def validate_factory_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate that a DataFrame contains all required FactoryGuard AI columns.

    Args:
        df: Input DataFrame to inspect.

    Returns:
        Dictionary containing validation status, missing/extra columns,
        row/column counts, errors, and warnings.
    """
    _ensure_dataframe(df)

    present_columns = [str(col).strip() for col in df.columns]
    present_set = set(present_columns)
    required_set = set(REQUIRED_COLUMNS)

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in present_set]
    extra_columns = [col for col in present_columns if col not in required_set]

    errors: List[str] = []
    warnings: List[str] = []

    if missing_columns:
        errors.append(
            f"Missing required columns: {', '.join(missing_columns)}"
        )

    is_empty = len(df) == 0
    if is_empty:
        warnings.append("Dataset contains 0 rows.")

    if extra_columns:
        warnings.append(
            f"Dataset contains unrecognized extra columns: {', '.join(extra_columns)}"
        )

    return {
        "is_valid": len(missing_columns) == 0,
        "is_empty": is_empty,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "present_columns": present_columns,
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "errors": errors,
        "warnings": warnings,
    }


def clean_factory_data(
    df: pd.DataFrame,
    config: Optional[ValidationConfig] = None,
    return_report: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, Any]]]:
    """Clean manufacturing data without fabricating missing sensor measurements.

    Performs:
    - Trimming whitespace on string columns and normalizing null-like tokens to NaN.
    - Case-normalizing supported machine_status values (preserving unknown values).
    - Coercing numeric columns to float64 (converting invalid strings and inf to NaN).
    - Removing exact duplicate rows and optionally deduplicating duplicate machine_ids.

    Args:
        df: Input DataFrame containing all required columns.
        config: Optional ValidationConfig overriding defaults.
        return_report: When True, returns (cleaned_df, cleaning_report).

    Returns:
        Cleaned DataFrame (or tuple of DataFrame and cleaning report).
    """
    _ensure_dataframe(df)
    cfg = config or ValidationConfig()

    schema_check = validate_factory_data(df)
    if not schema_check["is_valid"]:
        raise ValueError("; ".join(schema_check["errors"]))

    cleaned = df.reset_index(drop=True).copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]

    coerced_invalid_counts: Dict[str, int] = {}
    status_lookup = _status_lookup(cfg.supported_statuses)

    for col in STRING_COLUMNS:
        cleaned[col] = _clean_string_series(cleaned[col])

    # Normalize recognized status spellings while leaving unsupported values intact for audit.
    cleaned["machine_status"] = cleaned["machine_status"].map(
        lambda val: status_lookup[val.lower()]
        if isinstance(val, str) and val.lower() in status_lookup
        else val
    )

    for col in NUMERIC_COLUMNS:
        numeric_series, invalid_mask = _coerce_numeric_series(cleaned[col])
        invalid_count = int(invalid_mask.sum())
        if invalid_count > 0:
            coerced_invalid_counts[col] = invalid_count
        cleaned[col] = numeric_series

    initial_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first")
    exact_duplicates_removed = initial_rows - len(cleaned)

    duplicate_machine_ids_removed: Dict[str, int] = {}
    if cfg.deduplicate_machine_ids and not cleaned.empty:
        valid_id_mask = cleaned["machine_id"].notna()
        missing_id_rows = cleaned[~valid_id_mask].copy()
        with_id_rows = cleaned[valid_id_mask].copy()

        if not with_id_rows.empty:
            id_counts = with_id_rows["machine_id"].value_counts()
            for machine_id, count in id_counts.items():
                if count > 1:
                    duplicate_machine_ids_removed[str(machine_id)] = int(count - 1)

            # Prefer the row with the fewest missing required values; tie-break by original order.
            with_id_rows["_missing_score"] = with_id_rows[list(REQUIRED_COLUMNS)].isna().sum(axis=1)
            with_id_rows["_orig_pos"] = np.arange(len(with_id_rows))
            with_id_rows = (
                with_id_rows.sort_values(
                    by=["machine_id", "_missing_score", "_orig_pos"],
                    kind="mergesort",
                )
                .drop_duplicates(subset=["machine_id"], keep="first")
                .sort_values(by="_orig_pos", kind="mergesort")
                .drop(columns=["_missing_score", "_orig_pos"])
            )

            cleaned = pd.concat([with_id_rows, missing_id_rows], axis=0)
            cleaned = cleaned.sort_index(kind="mergesort")

    # Preserve canonical column order plus any extra columns without altering schema.
    extra_cols = [col for col in cleaned.columns if col not in REQUIRED_COLUMNS]
    cleaned = cleaned[list(REQUIRED_COLUMNS) + extra_cols].reset_index(drop=True)

    report: Dict[str, Any] = {
        "input_rows": int(initial_rows),
        "output_rows": int(len(cleaned)),
        "exact_duplicates_removed": int(exact_duplicates_removed),
        "duplicate_machine_ids_removed": duplicate_machine_ids_removed,
        "invalid_numeric_coerced_to_nan": coerced_invalid_counts,
        "warnings": [],
    }
    if coerced_invalid_counts:
        report["warnings"].append(
            "Non-numeric values were coerced to NaN (not fabricated): "
            + ", ".join(f"{col} ({cnt})" for col, cnt in coerced_invalid_counts.items())
        )
    if duplicate_machine_ids_removed:
        report["warnings"].append(
            "Duplicate machine_id records were deduplicated and should be reviewed: "
            + ", ".join(
                f"{mid} (dropped {cnt})"
                for mid, cnt in duplicate_machine_ids_removed.items()
            )
        )

    cleaned.attrs["cleaning_report"] = report
    if return_report:
        return cleaned, report
    return cleaned


def check_data_quality(
    df: pd.DataFrame,
    config: Optional[ValidationConfig] = None,
) -> Dict[str, Any]:
    """Audit manufacturing data for missing values, duplicates, and domain violations.

    Inspects the DataFrame without modifying it and compiles a structured report
    listing every issue and all records requiring manual review.

    Args:
        df: Input DataFrame (raw or cleaned).
        config: Optional ValidationConfig for range and status rules.

    Returns:
        Structured data quality audit report dictionary.
    """
    _ensure_dataframe(df)
    cfg = config or ValidationConfig()

    schema_report = validate_factory_data(df)
    present_cols = set(schema_report["present_columns"])
    status_lookup = _status_lookup(cfg.supported_statuses)

    missing_by_col: Dict[str, int] = {}
    invalid_numeric_values: Dict[str, List[Dict[str, Any]]] = {}
    out_of_range_values: Dict[str, List[Dict[str, Any]]] = {}
    invalid_machine_ids: List[int] = []
    invalid_machine_statuses: List[Dict[str, Any]] = []
    duplicate_machine_ids: Dict[str, List[int]] = {}
    row_reasons: Dict[int, List[str]] = defaultdict(list)

    warnings: List[str] = list(schema_report["warnings"])
    errors: List[str] = list(schema_report["errors"])

    # Use a unique positional RangeIndex internally while preserving original index labels for reporting.
    orig_index_labels = list(df.index)
    working = df.reset_index(drop=True).copy()
    working.columns = [str(col).strip() for col in working.columns]

    def _orig_idx(pos: int) -> Any:
        return orig_index_labels[pos]

    def _row_machine_id(pos: int) -> Optional[str]:
        if "machine_id" not in working.columns:
            return None
        raw = working.at[pos, "machine_id"]
        if pd.isna(raw):
            return None
        text = str(raw).strip()
        return None if text.lower() in _NULL_TOKENS else text

    # 1. Missing values per required column present
    for col in REQUIRED_COLUMNS:
        if col not in present_cols:
            continue
        missing_mask = _is_missing_series(working[col])
        missing_count = int(missing_mask.sum())
        if missing_count > 0:
            missing_by_col[col] = missing_count
            for pos in working.index[missing_mask]:
                row_reasons[pos].append(f"Missing value in '{col}'")

    # 2. Empty / missing machine_id
    if "machine_id" in present_cols:
        missing_id_mask = _is_missing_series(working["machine_id"])
        invalid_machine_ids = [_orig_idx(pos) for pos in working.index[missing_id_mask]]
        if invalid_machine_ids:
            errors.append(
                f"Found {len(invalid_machine_ids)} record(s) with empty or missing machine_id."
            )

        # Duplicate machine_id detection (case-preserving after trim)
        clean_ids = _clean_string_series(working["machine_id"])
        id_groups: Dict[str, List[int]] = defaultdict(list)
        for pos, mid in clean_ids.items():
            if pd.notna(mid):
                id_groups[str(mid)].append(int(pos))
        duplicate_machine_ids = {
            mid: [_orig_idx(pos) for pos in positions]
            for mid, positions in id_groups.items()
            if len(positions) > 1
        }
        for mid, positions in id_groups.items():
            if len(positions) > 1:
                orig_idxs = [_orig_idx(pos) for pos in positions]
                warnings.append(
                    f"Duplicate machine_id '{mid}' found at rows {orig_idxs}."
                )
                for pos in positions:
                    row_reasons[pos].append(f"Duplicate machine_id '{mid}'")

    # 3. Exact duplicate rows
    exact_dup_mask = working.duplicated(keep=False)
    exact_duplicate_indices = [_orig_idx(pos) for pos in working.index[exact_dup_mask]]
    if exact_duplicate_indices:
        warnings.append(
            f"Found {len(exact_duplicate_indices)} row(s) involved in exact duplicates."
        )

    # 4. Machine status validation
    if "machine_status" in present_cols:
        clean_statuses = _clean_string_series(working["machine_status"])
        non_canonical_rows: List[Any] = []
        for pos, raw_status in clean_statuses.items():
            if pd.isna(raw_status):
                continue
            status_str = str(raw_status)
            canonical = status_lookup.get(status_str.lower())
            if canonical is None:
                entry = {
                    "row_index": _orig_idx(pos),
                    "machine_id": _row_machine_id(pos),
                    "value": status_str,
                }
                invalid_machine_statuses.append(entry)
                row_reasons[pos].append(f"Unsupported machine_status '{status_str}'")
            elif canonical != status_str:
                non_canonical_rows.append(_orig_idx(pos))

        if invalid_machine_statuses:
            errors.append(
                f"Found {len(invalid_machine_statuses)} record(s) with unsupported machine_status."
            )
        if non_canonical_rows:
            warnings.append(
                f"Found {len(non_canonical_rows)} record(s) with non-canonical machine_status casing."
            )

    # 5. Numeric coercion and range checks
    for col in NUMERIC_COLUMNS:
        if col not in present_cols:
            continue
        coerced, invalid_mask = _coerce_numeric_series(working[col])
        if invalid_mask.any():
            invalid_entries = []
            for pos in working.index[invalid_mask]:
                raw_val = working.at[pos, col]
                invalid_entries.append(
                    {
                        "row_index": _orig_idx(pos),
                        "machine_id": _row_machine_id(pos),
                        "value": None if pd.isna(raw_val) else str(raw_val),
                    }
                )
                row_reasons[pos].append(f"Non-numeric value '{raw_val}' in '{col}'")
            invalid_numeric_values[col] = invalid_entries
            errors.append(
                f"Column '{col}' contains {len(invalid_entries)} non-numeric value(s)."
            )

        # Range checks on valid coerced values
        col_violations: List[Tuple[int, float, str]] = []
        if col == "temperature":
            too_low = coerced < cfg.temp_min
            too_high = coerced > cfg.temp_max
            for pos in working.index[too_low]:
                val = float(coerced.at[pos])
                col_violations.append(
                    (int(pos), val, f"Temperature {val} below minimum {cfg.temp_min}")
                )
            for pos in working.index[too_high]:
                val = float(coerced.at[pos])
                col_violations.append(
                    (int(pos), val, f"Temperature {val} above maximum {cfg.temp_max}")
                )
        else:
            if col in NON_NEGATIVE_COLUMNS:
                neg_mask = coerced < 0
                for pos in working.index[neg_mask]:
                    val = float(coerced.at[pos])
                    col_violations.append(
                        (int(pos), val, f"Negative value {val} in '{col}'")
                    )
            if col == "defect_percentage":
                over_100 = coerced > 100
                for pos in working.index[over_100]:
                    val = float(coerced.at[pos])
                    col_violations.append(
                        (int(pos), val, f"defect_percentage {val} exceeds 100")
                    )

        if col_violations:
            out_of_range_values[col] = [
                {
                    "row_index": _orig_idx(pos),
                    "machine_id": _row_machine_id(pos),
                    "value": val,
                    "reason": reason,
                }
                for pos, val, reason in col_violations
            ]
            for pos, _, reason in col_violations:
                row_reasons[pos].append(reason)
            errors.append(
                f"Column '{col}' has {len(col_violations)} out-of-range value(s)."
            )

    if missing_by_col:
        warnings.append(
            "Missing values detected: "
            + ", ".join(f"{col}: {cnt}" for col, cnt in missing_by_col.items())
        )

    manual_review_records = [
        {
            "row_index": _orig_idx(pos),
            "machine_id": _row_machine_id(pos),
            "reasons": row_reasons[pos],
        }
        for pos in sorted(row_reasons.keys())
    ]

    total_missing = int(sum(missing_by_col.values()))
    has_blocking_issues = (
        not schema_report["is_valid"]
        or schema_report["is_empty"]
        or bool(errors)
        or total_missing > 0
        or bool(duplicate_machine_ids)
        or bool(exact_duplicate_indices)
    )

    return {
        "passed": not has_blocking_issues,
        "schema_valid": schema_report["is_valid"],
        "missing_columns": schema_report["missing_columns"],
        "total_rows": int(len(working)),
        "missing_values_by_column": missing_by_col,
        "total_missing_values": total_missing,
        "exact_duplicate_row_indices": exact_duplicate_indices,
        "exact_duplicate_count": int(len(exact_duplicate_indices)),
        "duplicate_machine_ids": duplicate_machine_ids,
        "invalid_machine_ids": invalid_machine_ids,
        "invalid_machine_statuses": invalid_machine_statuses,
        "invalid_numeric_values": invalid_numeric_values,
        "out_of_range_values": out_of_range_values,
        "manual_review_records": manual_review_records,
        "manual_review_count": int(len(manual_review_records)),
        "errors": errors,
        "warnings": warnings,
    }


def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute descriptive summary statistics for a FactoryGuard AI dataset.

    Safely handles uncleaned DataFrames by coercing numeric columns locally
    without mutating the input DataFrame.

    Args:
        df: Input DataFrame containing all required columns.

    Returns:
        Dictionary of dataset counts, categorical breakdowns, numeric stats,
        and descriptive operational highlights.
    """
    _ensure_dataframe(df)
    schema_report = validate_factory_data(df)
    if not schema_report["is_valid"]:
        raise ValueError("; ".join(schema_report["errors"]))

    working = df.copy()
    working.columns = [str(col).strip() for col in working.columns]

    for col in STRING_COLUMNS:
        working[col] = _clean_string_series(working[col])

    for col in NUMERIC_COLUMNS:
        working[col], _ = _coerce_numeric_series(working[col])

    total_records = int(len(working))
    unique_machines = int(working["machine_id"].dropna().nunique())

    line_counts = {
        str(k): int(v)
        for k, v in working["production_line"].dropna().value_counts().items()
    }
    status_counts = {
        str(k): int(v)
        for k, v in working["machine_status"].dropna().value_counts().items()
    }

    missing_values_count = int(working[list(REQUIRED_COLUMNS)].isna().sum().sum())

    numeric_summary: Dict[str, Dict[str, Optional[float]]] = {}
    for col in NUMERIC_COLUMNS:
        valid = working[col].dropna()
        if valid.empty:
            numeric_summary[col] = {
                "count": 0,
                "mean": None,
                "median": None,
                "min": None,
                "max": None,
                "std": None,
            }
        else:
            numeric_summary[col] = {
                "count": int(valid.count()),
                "mean": _to_native_number(valid.mean()),
                "median": _to_native_number(valid.median()),
                "min": _to_native_number(valid.min()),
                "max": _to_native_number(valid.max()),
                "std": _to_native_number(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
            }

    total_output = float(working["production_output"].sum(skipna=True))
    total_target = float(working["production_target"].sum(skipna=True))
    attainment_pct = (
        round((total_output / total_target) * 100.0, 2)
        if total_target > 0
        else None
    )

    material_shortage_mask = (
        working["material_stock"].notna()
        & working["material_required"].notna()
        & (working["material_stock"] < working["material_required"])
    )
    workforce_shortage_mask = (
        working["workers_available"].notna()
        & working["workers_required"].notna()
        & (working["workers_available"] < working["workers_required"])
    )
    overdue_mask = (
        working["maintenance_days_overdue"].notna()
        & (working["maintenance_days_overdue"] > 0)
    )

    operational_highlights = {
        "total_production_output": round(total_output, 2),
        "total_production_target": round(total_target, 2),
        "overall_target_attainment_pct": attainment_pct,
        "machines_with_overdue_maintenance": int(overdue_mask.sum()),
        "machines_with_material_shortage": int(material_shortage_mask.sum()),
        "machines_with_workforce_shortage": int(workforce_shortage_mask.sum()),
        "average_defect_percentage": numeric_summary["defect_percentage"]["mean"],
    }

    return {
        "total_records": total_records,
        "unique_machines": unique_machines,
        "production_lines": line_counts,
        "status_breakdown": status_counts,
        "missing_values_count": missing_values_count,
        "numeric_summary": numeric_summary,
        "operational_highlights": operational_highlights,
    }
