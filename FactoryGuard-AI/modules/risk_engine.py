"""Explainable manufacturing disruption risk intelligence engine for FactoryGuard AI.

Evaluates observed machine telemetry, maintenance status, material inventory,
product quality defects, and workforce availability using configurable thresholds
and transparent weighted scoring.

Important Scope & Interpretation Note:
    This module performs deterministic, threshold-based risk detection on observed
    factory conditions. Elevated risk scores and alerts highlight current operational
    abnormalities and risk exposure; they are NOT predictive failure guarantees and
    do not claim that a machine breakdown will definitely occur.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules.data_manager import (
    REQUIRED_COLUMNS,
    SUPPORTED_MACHINE_STATUSES,
    ValidationConfig,
    _clean_string_series,
    _coerce_numeric_series,
    _ensure_dataframe,
    _status_lookup,
    validate_factory_data,
)

ASSESSMENT_METHODOLOGY_NOTE = (
    "Observed threshold-based risk assessment: flags current telemetry, "
    "inventory, quality, workforce, and maintenance abnormalities. This is an "
    "early-warning indicator, not a deterministic prediction of machine failure."
)

ALERT_REQUIRED_FIELDS: Tuple[str, ...] = (
    "machine_id",
    "production_line",
    "risk_category",
    "risk_score",
    "severity",
    "detected_signals",
    "possible_cause",
    "business_impact",
    "recommended_action",
)

SEVERITY_ORDER: Dict[str, int] = {
    "Low": 1,
    "Medium": 2,
    "High": 3,
    "Critical": 4,
}


@dataclass(frozen=True)
class RiskConfig:
    """Configurable weights, thresholds, and severity bands for risk scoring."""

    # Weights across five non-overlapping risk dimensions (must sum to 1.0)
    machine_weight: float = 0.35
    inventory_weight: float = 0.25
    quality_weight: float = 0.20
    workforce_weight: float = 0.10
    maintenance_weight: float = 0.10

    # Temperature thresholds (Celsius)
    temp_min_plausible: float = -10.0
    temp_max_plausible: float = 200.0
    temp_normal_max: float = 80.0
    temp_warning: float = 85.0
    temp_high: float = 95.0
    temp_critical: float = 110.0

    # Vibration thresholds (mm/s)
    vib_normal_max: float = 4.5
    vib_warning: float = 6.0
    vib_high: float = 8.0
    vib_critical: float = 10.5

    # Overdue maintenance thresholds (days)
    maint_warning_days: float = 3.0
    maint_high_days: float = 7.0
    maint_critical_days: float = 14.0

    # Machine status risk scores (0-100)
    status_scores: Tuple[Tuple[str, float], ...] = (
        ("Running", 0.0),
        ("Idle", 10.0),
        ("Maintenance", 35.0),
        ("Stopped", 75.0),
        ("Down", 100.0),
    )

    # Inventory shortage ratio thresholds (0.0 - 1.0)
    inventory_critical_shortage_ratio: float = 0.50

    # Defect percentage thresholds (%)
    defect_normal_max: float = 2.0
    defect_warning: float = 4.0
    defect_high: float = 8.0
    defect_critical: float = 12.0

    # Workforce shortage ratio thresholds (0.0 - 1.0)
    workforce_moderate_shortage_ratio: float = 0.25
    workforce_critical_shortage_ratio: float = 0.50

    # Conservative non-healthy uncertainty score assigned to missing/invalid inputs
    missing_signal_score: float = 50.0

    # Severity upper bounds (inclusive upper bound for Low/Medium/High; > high_max -> Critical)
    low_max: float = 29.9999
    medium_max: float = 59.9999
    high_max: float = 79.9999

    # Minimum category risk score required to emit an operational alert
    min_alert_score: float = 15.0

    def __post_init__(self) -> None:
        weights = (
            self.machine_weight,
            self.inventory_weight,
            self.quality_weight,
            self.workforce_weight,
            self.maintenance_weight,
        )
        if any(w < 0.0 for w in weights):
            raise ValueError("All risk weights must be non-negative.")
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError(
                f"Risk weights must sum to 1.0, got {sum(weights):.6f}."
            )

        if not (
            self.temp_min_plausible
            <= self.temp_normal_max
            < self.temp_warning
            < self.temp_high
            < self.temp_critical
            <= self.temp_max_plausible
        ):
            raise ValueError("Temperature thresholds must be strictly ordered within plausible bounds.")

        if not (0.0 <= self.vib_normal_max < self.vib_warning < self.vib_high < self.vib_critical):
            raise ValueError("Vibration thresholds must be non-negative and strictly increasing.")

        if not (0.0 < self.maint_warning_days < self.maint_high_days < self.maint_critical_days):
            raise ValueError("Maintenance day thresholds must be positive and strictly increasing.")

        if not (0.0 < self.inventory_critical_shortage_ratio < 1.0):
            raise ValueError("inventory_critical_shortage_ratio must be strictly between 0 and 1.")

        if not (
            0.0 <= self.defect_normal_max < self.defect_warning < self.defect_high < self.defect_critical <= 100.0
        ):
            raise ValueError("Defect thresholds must be strictly increasing within [0, 100].")

        if not (
            0.0 < self.workforce_moderate_shortage_ratio < self.workforce_critical_shortage_ratio <= 1.0
        ):
            raise ValueError("Workforce shortage ratios must be ordered within (0, 1].")

        if not (0.0 <= self.missing_signal_score <= 100.0):
            raise ValueError("missing_signal_score must be between 0 and 100.")

        if not (0.0 <= self.low_max < self.medium_max < self.high_max < 100.0):
            raise ValueError("Severity boundaries must satisfy 0 <= low_max < medium_max < high_max < 100.")

        if not (0.0 <= self.min_alert_score <= 100.0):
            raise ValueError("min_alert_score must be between 0 and 100.")


def _clamp_score(value: float) -> float:
    """Clamp a numeric score strictly to [0.0, 100.0]."""
    return round(float(max(0.0, min(100.0, value))), 2)


def _piecewise_score(
    value: float,
    breakpoints: Tuple[Tuple[float, float], ...],
) -> float:
    """Evaluate a continuous piecewise-linear score curve clamped to [0, 100]."""
    if value <= breakpoints[0][0]:
        return _clamp_score(breakpoints[0][1])
    for (x0, y0), (x1, y1) in zip(breakpoints, breakpoints[1:]):
        if value <= x1:
            span = x1 - x0
            ratio = (value - x0) / span if span > 0 else 1.0
            return _clamp_score(y0 + ratio * (y1 - y0))
    return _clamp_score(breakpoints[-1][1])


def classify_severity(
    score: float,
    config: Optional[RiskConfig] = None,
) -> str:
    """Classify a 0-100 risk score into Low, Medium, High, or Critical."""
    cfg = config or RiskConfig()
    bounded = _clamp_score(score)
    if bounded <= cfg.low_max:
        return "Low"
    if bounded <= cfg.medium_max:
        return "Medium"
    if bounded <= cfg.high_max:
        return "High"
    return "Critical"


def _prepare_working_frame(
    df: pd.DataFrame,
    columns: Tuple[str, ...],
) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
    """Validate required schema and return a cleaned copy plus invalid-value masks.

    Never mutates the caller's DataFrame and never fabricates missing values.
    """
    _ensure_dataframe(df)
    schema = validate_factory_data(df)
    if not schema["is_valid"]:
        raise ValueError("; ".join(schema["errors"]))

    working = df.reset_index(drop=True).copy()
    working.columns = [str(c).strip() for c in working.columns]

    invalid_masks: Dict[str, pd.Series] = {}
    for col in columns:
        if col in ("machine_id", "production_line", "machine_status"):
            working[col] = _clean_string_series(working[col])
            invalid_masks[col] = pd.Series(False, index=working.index)
        else:
            coerced, inv_mask = _coerce_numeric_series(working[col])
            working[col] = coerced
            invalid_masks[col] = inv_mask

    return working, invalid_masks


def _label_machine_id(val: Any, pos: int) -> str:
    """Return a clean machine_id label or a positional fallback for missing IDs."""
    if pd.isna(val):
        return f"UNKNOWN-ROW-{pos}"
    return str(val)


def _label_line(val: Any) -> str:
    """Return a clean production_line label or 'Unknown' when missing."""
    if pd.isna(val):
        return "Unknown"
    return str(val)


def detect_machine_risk(
    df: pd.DataFrame,
    config: Optional[RiskConfig] = None,
) -> pd.DataFrame:
    """Detect machine condition and maintenance risks across temperature, vibration, status, and overdue days.

    Computes:
    - `machine_condition_score` (0-100): from temperature, vibration, and machine_status only.
    - `maintenance_risk_score` (0-100): from maintenance_days_overdue only.
    - `machine_risk_score` (0-100): non-double-counted combined summary of condition and maintenance.

    Missing or out-of-range readings are never fabricated or treated as healthy.
    """
    cfg = config or RiskConfig()
    cols = (
        "machine_id",
        "production_line",
        "temperature",
        "vibration",
        "machine_status",
        "maintenance_days_overdue",
    )
    working, invalid_masks = _prepare_working_frame(df, cols)

    output_columns = [
        "machine_id",
        "production_line",
        "temperature_risk_score",
        "vibration_risk_score",
        "status_risk_score",
        "machine_condition_score",
        "maintenance_risk_score",
        "machine_risk_score",
        "machine_risk_level",
        "machine_signals",
        "maintenance_signals",
        "missing_machine_fields",
        "has_missing_machine_data",
    ]
    if working.empty:
        return pd.DataFrame(columns=output_columns)

    status_map = {k.lower(): v for k, v in cfg.status_scores}
    canonical_statuses = _status_lookup(SUPPORTED_MACHINE_STATUSES)

    temp_breakpoints = (
        (cfg.temp_normal_max, 0.0),
        (cfg.temp_warning, 35.0),
        (cfg.temp_high, 75.0),
        (cfg.temp_critical, 100.0),
    )
    vib_breakpoints = (
        (cfg.vib_normal_max, 0.0),
        (cfg.vib_warning, 40.0),
        (cfg.vib_high, 75.0),
        (cfg.vib_critical, 100.0),
    )
    maint_breakpoints = (
        (0.0, 0.0),
        (cfg.maint_warning_days, 35.0),
        (cfg.maint_high_days, 70.0),
        (cfg.maint_critical_days, 100.0),
    )

    combined_denom = cfg.machine_weight + cfg.maintenance_weight
    cond_share = cfg.machine_weight / combined_denom if combined_denom > 0 else 0.78
    maint_share = cfg.maintenance_weight / combined_denom if combined_denom > 0 else 0.22

    rows: List[Dict[str, Any]] = []
    for pos in range(len(working)):
        mid = _label_machine_id(working.at[pos, "machine_id"], pos)
        line = _label_line(working.at[pos, "production_line"])
        machine_signals: List[str] = []
        maint_signals: List[str] = []
        missing_fields: List[str] = []

        # 1. Temperature
        temp = working.at[pos, "temperature"]
        if bool(invalid_masks["temperature"].at[pos]) or pd.isna(temp):
            temp_score = cfg.missing_signal_score
            missing_fields.append("temperature")
            machine_signals.append("Missing or invalid temperature reading (not treated as healthy)")
        elif temp < cfg.temp_min_plausible or temp > cfg.temp_max_plausible:
            temp_score = cfg.missing_signal_score
            missing_fields.append("temperature")
            machine_signals.append(
                f"Implausible temperature reading ({temp:.1f}°C outside [{cfg.temp_min_plausible}, {cfg.temp_max_plausible}])"
            )
        else:
            temp_score = _piecewise_score(float(temp), temp_breakpoints)
            if temp >= cfg.temp_critical:
                machine_signals.append(f"Critical temperature spike ({temp:.1f}°C)")
            elif temp >= cfg.temp_high:
                machine_signals.append(f"High operating temperature ({temp:.1f}°C)")
            elif temp > cfg.temp_normal_max:
                machine_signals.append(f"Elevated temperature ({temp:.1f}°C)")

        # 2. Vibration
        vib = working.at[pos, "vibration"]
        if bool(invalid_masks["vibration"].at[pos]) or pd.isna(vib):
            vib_score = cfg.missing_signal_score
            missing_fields.append("vibration")
            machine_signals.append("Missing or invalid vibration reading (not treated as healthy)")
        elif vib < 0:
            vib_score = cfg.missing_signal_score
            missing_fields.append("vibration")
            machine_signals.append(f"Invalid negative vibration reading ({vib:.2f})")
        else:
            vib_score = _piecewise_score(float(vib), vib_breakpoints)
            if vib >= cfg.vib_critical:
                machine_signals.append(f"Critical vibration anomaly ({vib:.1f} mm/s)")
            elif vib >= cfg.vib_high:
                machine_signals.append(f"Abnormal high vibration ({vib:.1f} mm/s)")
            elif vib > cfg.vib_normal_max:
                machine_signals.append(f"Elevated vibration ({vib:.1f} mm/s)")

        # 3. Machine status
        raw_status = working.at[pos, "machine_status"]
        if pd.isna(raw_status):
            status_score = cfg.missing_signal_score
            missing_fields.append("machine_status")
            machine_signals.append("Missing machine_status (not treated as healthy)")
        else:
            status_key = str(raw_status).strip().lower()
            if status_key not in status_map:
                status_score = cfg.missing_signal_score
                missing_fields.append("machine_status")
                machine_signals.append(f"Unsupported machine_status '{raw_status}'")
            else:
                status_score = _clamp_score(status_map[status_key])
                canonical = canonical_statuses.get(status_key, str(raw_status))
                if canonical == "Down":
                    machine_signals.append("Machine status is Down (production halted)")
                elif canonical == "Stopped":
                    machine_signals.append("Machine status is Stopped")
                elif canonical == "Maintenance":
                    machine_signals.append("Machine currently in Maintenance mode")
                elif canonical == "Idle":
                    machine_signals.append("Machine currently Idle")

        # Peak-aware condition score prevents masking a single critical sensor/state failure
        cond_mean = (temp_score + vib_score + status_score) / 3.0
        cond_peak = max(temp_score, vib_score, status_score)
        machine_condition_score = _clamp_score(0.60 * cond_peak + 0.40 * cond_mean)

        # 4. Overdue maintenance (tracked separately to prevent double counting)
        overdue = working.at[pos, "maintenance_days_overdue"]
        if bool(invalid_masks["maintenance_days_overdue"].at[pos]) or pd.isna(overdue):
            maint_score = cfg.missing_signal_score
            missing_fields.append("maintenance_days_overdue")
            maint_signals.append(
                "Missing or invalid maintenance_days_overdue (not treated as healthy)"
            )
        elif overdue < 0:
            maint_score = cfg.missing_signal_score
            missing_fields.append("maintenance_days_overdue")
            maint_signals.append(f"Invalid negative maintenance_days_overdue ({overdue:.1f})")
        else:
            maint_score = _piecewise_score(float(overdue), maint_breakpoints)
            if overdue >= cfg.maint_critical_days:
                maint_signals.append(f"Critically overdue maintenance ({int(round(overdue))} days)")
            elif overdue >= cfg.maint_high_days:
                maint_signals.append(f"High overdue maintenance ({int(round(overdue))} days)")
            elif overdue > 0:
                maint_signals.append(f"Maintenance overdue ({int(round(overdue))} days)")

        machine_risk_score = _clamp_score(
            cond_share * machine_condition_score + maint_share * maint_score
        )

        rows.append(
            {
                "machine_id": mid,
                "production_line": line,
                "temperature_risk_score": _clamp_score(temp_score),
                "vibration_risk_score": _clamp_score(vib_score),
                "status_risk_score": _clamp_score(status_score),
                "machine_condition_score": machine_condition_score,
                "maintenance_risk_score": _clamp_score(maint_score),
                "machine_risk_score": machine_risk_score,
                "machine_risk_level": classify_severity(machine_risk_score, cfg),
                "machine_signals": machine_signals,
                "maintenance_signals": maint_signals,
                "missing_machine_fields": missing_fields,
                "has_missing_machine_data": bool(missing_fields),
            }
        )

    return pd.DataFrame(rows, columns=output_columns)


def detect_inventory_risk(
    df: pd.DataFrame,
    config: Optional[RiskConfig] = None,
) -> pd.DataFrame:
    """Detect material shortage risk from material_stock and material_required."""
    cfg = config or RiskConfig()
    cols = ("machine_id", "production_line", "material_stock", "material_required")
    working, invalid_masks = _prepare_working_frame(df, cols)

    output_columns = [
        "machine_id",
        "production_line",
        "material_stock",
        "material_required",
        "material_deficit",
        "material_shortage_pct",
        "inventory_status",
        "inventory_risk_score",
        "inventory_signals",
        "missing_inventory_fields",
        "has_missing_inventory_data",
    ]
    if working.empty:
        return pd.DataFrame(columns=output_columns)

    crit_ratio = cfg.inventory_critical_shortage_ratio
    rows: List[Dict[str, Any]] = []

    for pos in range(len(working)):
        mid = _label_machine_id(working.at[pos, "machine_id"], pos)
        line = _label_line(working.at[pos, "production_line"])
        stock = working.at[pos, "material_stock"]
        required = working.at[pos, "material_required"]
        signals: List[str] = []
        missing_fields: List[str] = []

        stock_bad = bool(invalid_masks["material_stock"].at[pos]) or pd.isna(stock) or stock < 0
        req_bad = bool(invalid_masks["material_required"].at[pos]) or pd.isna(required) or required < 0

        if stock_bad:
            missing_fields.append("material_stock")
            signals.append("Missing or invalid material_stock (not treated as healthy)")
        if req_bad:
            missing_fields.append("material_required")
            signals.append("Missing or invalid material_required (not treated as healthy)")

        if missing_fields:
            rows.append(
                {
                    "machine_id": mid,
                    "production_line": line,
                    "material_stock": np.nan if stock_bad else float(stock),
                    "material_required": np.nan if req_bad else float(required),
                    "material_deficit": np.nan,
                    "material_shortage_pct": np.nan,
                    "inventory_status": "Data Unavailable",
                    "inventory_risk_score": _clamp_score(cfg.missing_signal_score),
                    "inventory_signals": signals,
                    "missing_inventory_fields": missing_fields,
                    "has_missing_inventory_data": True,
                }
            )
            continue

        stock_f = float(stock)
        req_f = float(required)
        deficit = max(0.0, req_f - stock_f)
        shortage_ratio = (deficit / req_f) if req_f > 0 else 0.0
        shortage_pct = round(shortage_ratio * 100.0, 2)

        if deficit == 0.0:
            inv_status = "Healthy Inventory"
            inv_score = 0.0
        elif shortage_ratio >= crit_ratio:
            inv_status = "Critical Shortage"
            inv_score = 70.0 + ((shortage_ratio - crit_ratio) / (1.0 - crit_ratio)) * 30.0
            signals.append(
                f"Critical material shortage: {stock_f:.0f}/{req_f:.0f} units ({shortage_pct:.1f}% deficit)"
            )
        else:
            inv_status = "Insufficient Stock"
            inv_score = 20.0 + (shortage_ratio / crit_ratio) * 50.0
            signals.append(
                f"Insufficient material stock: {stock_f:.0f}/{req_f:.0f} units ({shortage_pct:.1f}% deficit)"
            )

        rows.append(
            {
                "machine_id": mid,
                "production_line": line,
                "material_stock": stock_f,
                "material_required": req_f,
                "material_deficit": round(deficit, 2),
                "material_shortage_pct": shortage_pct,
                "inventory_status": inv_status,
                "inventory_risk_score": _clamp_score(inv_score),
                "inventory_signals": signals,
                "missing_inventory_fields": [],
                "has_missing_inventory_data": False,
            }
        )

    return pd.DataFrame(rows, columns=output_columns)


def detect_quality_risk(
    df: pd.DataFrame,
    config: Optional[RiskConfig] = None,
) -> pd.DataFrame:
    """Detect quality disruption risk from defect_percentage."""
    cfg = config or RiskConfig()
    cols = ("machine_id", "production_line", "defect_percentage")
    working, invalid_masks = _prepare_working_frame(df, cols)

    output_columns = [
        "machine_id",
        "production_line",
        "defect_percentage",
        "quality_status",
        "quality_risk_score",
        "quality_signals",
        "missing_quality_fields",
        "has_missing_quality_data",
    ]
    if working.empty:
        return pd.DataFrame(columns=output_columns)

    defect_breakpoints = (
        (cfg.defect_normal_max, 0.0),
        (cfg.defect_warning, 40.0),
        (cfg.defect_high, 75.0),
        (cfg.defect_critical, 100.0),
    )

    rows: List[Dict[str, Any]] = []
    for pos in range(len(working)):
        mid = _label_machine_id(working.at[pos, "machine_id"], pos)
        line = _label_line(working.at[pos, "production_line"])
        defect = working.at[pos, "defect_percentage"]
        signals: List[str] = []
        missing_fields: List[str] = []

        defect_bad = (
            bool(invalid_masks["defect_percentage"].at[pos])
            or pd.isna(defect)
            or defect < 0.0
            or defect > 100.0
        )

        if defect_bad:
            missing_fields.append("defect_percentage")
            signals.append(
                "Missing or out-of-range defect_percentage (not treated as healthy)"
            )
            rows.append(
                {
                    "machine_id": mid,
                    "production_line": line,
                    "defect_percentage": np.nan,
                    "quality_status": "Data Unavailable",
                    "quality_risk_score": _clamp_score(cfg.missing_signal_score),
                    "quality_signals": signals,
                    "missing_quality_fields": missing_fields,
                    "has_missing_quality_data": True,
                }
            )
            continue

        defect_f = float(defect)
        q_score = _piecewise_score(defect_f, defect_breakpoints)

        if defect_f >= cfg.defect_critical:
            q_status = "Critical Defects"
            signals.append(f"Critical defect rate ({defect_f:.1f}%)")
        elif defect_f >= cfg.defect_high:
            q_status = "High Defects"
            signals.append(f"High defect rate ({defect_f:.1f}%)")
        elif defect_f > cfg.defect_normal_max:
            q_status = "Elevated Defects"
            signals.append(f"Elevated defect rate ({defect_f:.1f}%)")
        else:
            q_status = "Healthy Quality"

        rows.append(
            {
                "machine_id": mid,
                "production_line": line,
                "defect_percentage": defect_f,
                "quality_status": q_status,
                "quality_risk_score": q_score,
                "quality_signals": signals,
                "missing_quality_fields": [],
                "has_missing_quality_data": False,
            }
        )

    return pd.DataFrame(rows, columns=output_columns)


def detect_workforce_risk(
    df: pd.DataFrame,
    config: Optional[RiskConfig] = None,
) -> pd.DataFrame:
    """Detect staffing shortage risk from workers_available and workers_required."""
    cfg = config or RiskConfig()
    cols = ("machine_id", "production_line", "workers_available", "workers_required")
    working, invalid_masks = _prepare_working_frame(df, cols)

    output_columns = [
        "machine_id",
        "production_line",
        "workers_available",
        "workers_required",
        "workforce_deficit",
        "workforce_shortage_pct",
        "workforce_status",
        "workforce_risk_score",
        "workforce_signals",
        "missing_workforce_fields",
        "has_missing_workforce_data",
    ]
    if working.empty:
        return pd.DataFrame(columns=output_columns)

    mod_ratio = cfg.workforce_moderate_shortage_ratio
    crit_ratio = cfg.workforce_critical_shortage_ratio
    rows: List[Dict[str, Any]] = []

    for pos in range(len(working)):
        mid = _label_machine_id(working.at[pos, "machine_id"], pos)
        line = _label_line(working.at[pos, "production_line"])
        avail = working.at[pos, "workers_available"]
        req = working.at[pos, "workers_required"]
        signals: List[str] = []
        missing_fields: List[str] = []

        avail_bad = bool(invalid_masks["workers_available"].at[pos]) or pd.isna(avail) or avail < 0
        req_bad = bool(invalid_masks["workers_required"].at[pos]) or pd.isna(req) or req < 0

        if avail_bad:
            missing_fields.append("workers_available")
            signals.append("Missing or invalid workers_available (not treated as healthy)")
        if req_bad:
            missing_fields.append("workers_required")
            signals.append("Missing or invalid workers_required (not treated as healthy)")

        if missing_fields:
            rows.append(
                {
                    "machine_id": mid,
                    "production_line": line,
                    "workers_available": np.nan if avail_bad else float(avail),
                    "workers_required": np.nan if req_bad else float(req),
                    "workforce_deficit": np.nan,
                    "workforce_shortage_pct": np.nan,
                    "workforce_status": "Data Unavailable",
                    "workforce_risk_score": _clamp_score(cfg.missing_signal_score),
                    "workforce_signals": signals,
                    "missing_workforce_fields": missing_fields,
                    "has_missing_workforce_data": True,
                }
            )
            continue

        avail_f = float(avail)
        req_f = float(req)
        deficit = max(0.0, req_f - avail_f)
        shortage_ratio = (deficit / req_f) if req_f > 0 else 0.0
        shortage_pct = round(shortage_ratio * 100.0, 2)

        if deficit == 0.0:
            wf_status = "Adequate Staffing"
            wf_score = 0.0
        elif shortage_ratio >= crit_ratio:
            wf_status = "Critical Workforce Shortage"
            denom = 1.0 - crit_ratio
            extra = ((shortage_ratio - crit_ratio) / denom) * 25.0 if denom > 0 else 25.0
            wf_score = 75.0 + extra
            signals.append(
                f"Critical workforce shortage: {avail_f:.0f}/{req_f:.0f} workers ({shortage_pct:.1f}% gap)"
            )
        elif shortage_ratio >= mod_ratio:
            wf_status = "Moderate Workforce Shortage"
            wf_score = 45.0 + ((shortage_ratio - mod_ratio) / (crit_ratio - mod_ratio)) * 30.0
            signals.append(
                f"Moderate workforce shortage: {avail_f:.0f}/{req_f:.0f} workers ({shortage_pct:.1f}% gap)"
            )
        else:
            wf_status = "Minor Workforce Shortage"
            wf_score = 15.0 + (shortage_ratio / mod_ratio) * 30.0
            signals.append(
                f"Minor workforce shortage: {avail_f:.0f}/{req_f:.0f} workers ({shortage_pct:.1f}% gap)"
            )

        rows.append(
            {
                "machine_id": mid,
                "production_line": line,
                "workers_available": avail_f,
                "workers_required": req_f,
                "workforce_deficit": round(deficit, 2),
                "workforce_shortage_pct": shortage_pct,
                "workforce_status": wf_status,
                "workforce_risk_score": _clamp_score(wf_score),
                "workforce_signals": signals,
                "missing_workforce_fields": [],
                "has_missing_workforce_data": False,
            }
        )

    return pd.DataFrame(rows, columns=output_columns)


def calculate_risk_scores(
    df: pd.DataFrame,
    config: Optional[RiskConfig] = None,
) -> pd.DataFrame:
    """Compute weighted overall disruption risk scores (0-100) and severity bands.

    Combines five orthogonal normalized components without double-counting
    maintenance risk:
    - Machine condition (temperature, vibration, status): default 35%
    - Inventory shortage risk: default 25%
    - Quality defect risk: default 20%
    - Workforce shortage risk: default 10%
    - Overdue maintenance risk: default 10%
    """
    cfg = config or RiskConfig()
    _ensure_dataframe(df)
    schema = validate_factory_data(df)
    if not schema["is_valid"]:
        raise ValueError("; ".join(schema["errors"]))

    output_columns = [
        "machine_id",
        "production_line",
        "machine_condition_score",
        "maintenance_risk_score",
        "machine_risk_score",
        "inventory_risk_score",
        "quality_risk_score",
        "workforce_risk_score",
        "overall_risk_score",
        "risk_severity",
        "primary_risk_driver",
        "detected_signals",
        "machine_signals",
        "maintenance_signals",
        "inventory_signals",
        "quality_signals",
        "workforce_signals",
        "missing_data_fields",
        "data_quality_warning",
        "assessment_type",
    ]
    if df.empty:
        return pd.DataFrame(columns=output_columns)

    machine_df = detect_machine_risk(df, config=cfg)
    inventory_df = detect_inventory_risk(df, config=cfg)
    quality_df = detect_quality_risk(df, config=cfg)
    workforce_df = detect_workforce_risk(df, config=cfg)

    clean_ids = _clean_string_series(df["machine_id"].reset_index(drop=True))
    clean_lines = _clean_string_series(df["production_line"].reset_index(drop=True))

    rows: List[Dict[str, Any]] = []
    for pos in range(len(machine_df)):
        m_cond = float(machine_df.at[pos, "machine_condition_score"])
        maint = float(machine_df.at[pos, "maintenance_risk_score"])
        m_comb = float(machine_df.at[pos, "machine_risk_score"])
        inv = float(inventory_df.at[pos, "inventory_risk_score"])
        qual = float(quality_df.at[pos, "quality_risk_score"])
        wf = float(workforce_df.at[pos, "workforce_risk_score"])

        overall = _clamp_score(
            cfg.machine_weight * m_cond
            + cfg.inventory_weight * inv
            + cfg.quality_weight * qual
            + cfg.workforce_weight * wf
            + cfg.maintenance_weight * maint
        )
        severity = classify_severity(overall, cfg)

        missing_fields: List[str] = []
        if pd.isna(clean_ids.at[pos]):
            missing_fields.append("machine_id")
        if pd.isna(clean_lines.at[pos]):
            missing_fields.append("production_line")
        missing_fields.extend(machine_df.at[pos, "missing_machine_fields"])
        missing_fields.extend(inventory_df.at[pos, "missing_inventory_fields"])
        missing_fields.extend(quality_df.at[pos, "missing_quality_fields"])
        missing_fields.extend(workforce_df.at[pos, "missing_workforce_fields"])
        # Preserve order while removing any accidental duplicates
        missing_fields = list(dict.fromkeys(missing_fields))

        m_sigs = list(machine_df.at[pos, "machine_signals"])
        maint_sigs = list(machine_df.at[pos, "maintenance_signals"])
        inv_sigs = list(inventory_df.at[pos, "inventory_signals"])
        q_sigs = list(quality_df.at[pos, "quality_signals"])
        wf_sigs = list(workforce_df.at[pos, "workforce_signals"])

        all_signals = list(
            dict.fromkeys(m_sigs + maint_sigs + inv_sigs + q_sigs + wf_sigs)
        )

        driver_scores = {
            "Machine Health": m_cond,
            "Inventory": inv,
            "Quality": qual,
            "Workforce": wf,
            "Maintenance": maint,
        }
        top_driver, top_val = max(driver_scores.items(), key=lambda kv: kv[1])
        primary_driver = "None" if top_val == 0.0 else top_driver

        rows.append(
            {
                "machine_id": machine_df.at[pos, "machine_id"],
                "production_line": machine_df.at[pos, "production_line"],
                "machine_condition_score": m_cond,
                "maintenance_risk_score": maint,
                "machine_risk_score": m_comb,
                "inventory_risk_score": inv,
                "quality_risk_score": qual,
                "workforce_risk_score": wf,
                "overall_risk_score": overall,
                "risk_severity": severity,
                "primary_risk_driver": primary_driver,
                "detected_signals": all_signals,
                "machine_signals": m_sigs,
                "maintenance_signals": maint_sigs,
                "inventory_signals": inv_sigs,
                "quality_signals": q_sigs,
                "workforce_signals": wf_sigs,
                "missing_data_fields": missing_fields,
                "data_quality_warning": bool(missing_fields),
                "assessment_type": ASSESSMENT_METHODOLOGY_NOTE,
            }
        )

    return pd.DataFrame(rows, columns=output_columns)


_CATEGORY_EXPLANATIONS: Dict[str, Dict[str, str]] = {
    "Machine Health": {
        "possible_cause": (
            "Thermal overload, bearing/alignment wear, lubrication degradation, "
            "or an unplanned equipment stop indicated by current telemetry."
        ),
        "business_impact": (
            "Elevated likelihood of unplanned line stoppage, accelerated wear, "
            "and secondary scrap if operating stress persists."
        ),
        "recommended_action": (
            "Inspect cooling, bearings, and drive assembly; verify sensor calibration "
            "and stabilize operating load before resuming full throughput."
        ),
    },
    "Maintenance": {
        "possible_cause": (
            "Scheduled preventive maintenance window has passed without documented completion."
        ),
        "business_impact": (
            "Increased exposure to unscheduled downtime and degraded process stability."
        ),
        "recommended_action": (
            "Prioritize preventive maintenance inspection and update the maintenance log "
            "during the next available window."
        ),
    },
    "Inventory": {
        "possible_cause": (
            "Raw material replenishment is lagging behind active production demand."
        ),
        "business_impact": (
            "Potential line starvation, missed production targets, and delayed customer orders."
        ),
        "recommended_action": (
            "Expedite material transfer from buffer stock or suppliers and rebalance "
            "short-term shift schedules around available inventory."
        ),
    },
    "Quality": {
        "possible_cause": (
            "Process drift, tooling wear, thermal/vibration instability, or input "
            "material inconsistency affecting output tolerances."
        ),
        "business_impact": (
            "Higher rework and scrap costs, reduced effective yield, and potential "
            "downstream customer quality escapes."
        ),
        "recommended_action": (
            "Perform root-cause quality sampling, verify machine calibration, and "
            "quarantine suspect batches until defect rates normalize."
        ),
    },
    "Workforce": {
        "possible_cause": (
            "Operator absenteeism, shift coverage gap, or cross-line reallocation "
            "leaving required stations understaffed."
        ),
        "business_impact": (
            "Reduced throughput capacity, higher operator fatigue, and slower "
            "response to line exceptions."
        ),
        "recommended_action": (
            "Reassign cross-trained operators from adequately staffed lines or adjust "
            "shift targets to match safe staffing levels."
        ),
    },
    "Data Quality": {
        "possible_cause": (
            "Missing telemetry, uncalibrated/faulty sensor inputs, or incomplete "
            "operational entry in the source dataset."
        ),
        "business_impact": (
            "Incomplete operational visibility; true equipment or resource risks "
            "cannot be ruled out without manual verification."
        ),
        "recommended_action": (
            "Audit source records and sensor feeds for the flagged fields and confirm "
            "actual machine and inventory conditions manually."
        ),
    },
}


def _filter_non_missing_signals(
    signals: List[str],
    missing_fields: List[str],
    category_fields: Tuple[str, ...],
) -> List[str]:
    """Separate genuine operational abnormality signals from missing-data messages."""
    cat_missing = [f for f in missing_fields if f in category_fields]
    if not cat_missing:
        return list(signals)
    return [
        sig
        for sig in signals
        if not sig.startswith("Missing or invalid")
        and not sig.startswith("Missing or out-of-range")
        and not sig.startswith("Missing machine_status")
        and not sig.startswith("Implausible temperature")
        and not sig.startswith("Invalid negative")
        and not sig.startswith("Unsupported machine_status")
    ]


def _estimate_business_impact_score(
    category_score: float,
    overall_score: float,
    category: str,
) -> float:
    """Compute a deterministic 0-100 business impact proxy for alert prioritization."""
    category_criticality = {
        "Machine Health": 1.00,
        "Inventory": 0.95,
        "Quality": 0.90,
        "Maintenance": 0.80,
        "Workforce": 0.75,
        "Data Quality": 0.70,
    }.get(category, 0.70)
    return round(
        (0.65 * category_score + 0.35 * overall_score) * category_criticality,
        2,
    )


def generate_alerts(
    df: pd.DataFrame,
    config: Optional[RiskConfig] = None,
) -> List[Dict[str, Any]]:
    """Generate deduplicated, prioritized operational alerts sorted by severity, risk score, and business impact.

    Each alert contains all required explanation fields and avoids duplicate alerts
    for the same underlying machine and risk category.
    """
    cfg = config or RiskConfig()
    scored_df = calculate_risk_scores(df, config=cfg)
    if scored_df.empty:
        return []

    alerts_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    duplicate_ids_flagged: set[str] = set()

    def _upsert_alert(key: Tuple[str, str], candidate: Dict[str, Any]) -> None:
        existing = alerts_by_key.get(key)
        if existing is None:
            alerts_by_key[key] = candidate
            return
        merged_signals = list(
            dict.fromkeys(existing["detected_signals"] + candidate["detected_signals"])
        )
        if candidate["risk_score"] > existing["risk_score"]:
            candidate["detected_signals"] = merged_signals
            alerts_by_key[key] = candidate
        else:
            existing["detected_signals"] = merged_signals

    # Detect duplicate machine_ids in raw input so we raise a single Data Quality note if present
    clean_ids = _clean_string_series(df["machine_id"].reset_index(drop=True)).dropna()
    dup_id_set = set(clean_ids[clean_ids.duplicated(keep=False)].astype(str))

    category_specs: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
        (
            "Machine Health",
            "machine_condition_score",
            "machine_signals",
            ("temperature", "vibration", "machine_status"),
        ),
        (
            "Maintenance",
            "maintenance_risk_score",
            "maintenance_signals",
            ("maintenance_days_overdue",),
        ),
        (
            "Inventory",
            "inventory_risk_score",
            "inventory_signals",
            ("material_stock", "material_required"),
        ),
        (
            "Quality",
            "quality_risk_score",
            "quality_signals",
            ("defect_percentage",),
        ),
        (
            "Workforce",
            "workforce_risk_score",
            "workforce_signals",
            ("workers_available", "workers_required"),
        ),
    )

    for pos in range(len(scored_df)):
        mid = str(scored_df.at[pos, "machine_id"])
        line = str(scored_df.at[pos, "production_line"])
        overall_score = float(scored_df.at[pos, "overall_risk_score"])
        missing_fields = list(scored_df.at[pos, "missing_data_fields"])

        # 1. Domain operational alerts (excluding missing-data-only signals, which route to Data Quality)
        for category, score_col, signal_col, cat_fields in category_specs:
            cat_score = float(scored_df.at[pos, score_col])
            raw_signals = list(scored_df.at[pos, signal_col])
            operational_signals = _filter_non_missing_signals(
                raw_signals, missing_fields, cat_fields
            )

            if not operational_signals or cat_score < cfg.min_alert_score:
                continue

            issue_key = (mid, category)
            severity = classify_severity(cat_score, cfg)
            impact_score = _estimate_business_impact_score(
                cat_score, overall_score, category
            )
            template = _CATEGORY_EXPLANATIONS[category]

            _upsert_alert(
                issue_key,
                {
                    "machine_id": mid,
                    "production_line": line,
                    "risk_category": category,
                    "risk_score": _clamp_score(cat_score),
                    "overall_risk_score": overall_score,
                    "severity": severity,
                    "detected_signals": operational_signals,
                    "possible_cause": template["possible_cause"],
                    "business_impact": template["business_impact"],
                    "recommended_action": template["recommended_action"],
                    "business_impact_score": impact_score,
                    "is_data_quality_alert": False,
                    "assessment_note": ASSESSMENT_METHODOLOGY_NOTE,
                },
            )

        # 2. Consolidated Data Quality alert per machine for missing/invalid/duplicate records
        dq_signals: List[str] = []
        if missing_fields:
            dq_signals.append(
                f"Missing or invalid values in: {', '.join(missing_fields)} (not treated as healthy)"
            )
        if mid in dup_id_set and mid not in duplicate_ids_flagged:
            dq_signals.append(f"Duplicate records detected for machine_id '{mid}'")
            duplicate_ids_flagged.add(mid)

        if dq_signals:
            issue_key = (mid, "Data Quality")
            dq_score = _clamp_score(
                max(
                    cfg.missing_signal_score,
                    min(100.0, cfg.missing_signal_score + 10.0 * max(0, len(missing_fields) - 1)),
                )
            )
            severity = classify_severity(dq_score, cfg)
            impact_score = _estimate_business_impact_score(
                dq_score, overall_score, "Data Quality"
            )
            template = _CATEGORY_EXPLANATIONS["Data Quality"]
            _upsert_alert(
                issue_key,
                {
                    "machine_id": mid,
                    "production_line": line,
                    "risk_category": "Data Quality",
                    "risk_score": dq_score,
                    "overall_risk_score": overall_score,
                    "severity": severity,
                    "detected_signals": dq_signals,
                    "possible_cause": template["possible_cause"],
                    "business_impact": template["business_impact"],
                    "recommended_action": template["recommended_action"],
                    "business_impact_score": impact_score,
                    "is_data_quality_alert": True,
                    "assessment_note": ASSESSMENT_METHODOLOGY_NOTE,
                },
            )

    alerts = list(alerts_by_key.values())
    alerts.sort(
        key=lambda a: (
            -SEVERITY_ORDER.get(a["severity"], 0),
            -float(a["risk_score"]),
            -float(a["business_impact_score"]),
            a["machine_id"],
            a["risk_category"],
        )
    )
    return alerts
