"""AI Decision Support Engine for FactoryGuard AI (Step 3).

Transforms prioritized risk alerts and optional factory telemetry into
plain-English root-cause explanations, grounded business impact analyses,
category-specific preventive recommendations, and unified dashboard insights.

Includes an optional, environment-configured LLM enhancement layer with strict
response validation and an always-available deterministic fallback engine.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from modules.data_manager import (
    _clean_string_series,
    _coerce_numeric_series,
)
from modules.risk_engine import ASSESSMENT_METHODOLOGY_NOTE, SEVERITY_ORDER

REQUIRED_ALERT_KEYS: Tuple[str, ...] = (
    "machine_id",
    "production_line",
    "risk_category",
    "risk_score",
    "severity",
    "detected_signals",
)

PROHIBITED_DETERMINISTIC_CLAIMS: Tuple[str, ...] = (
    "guaranteed breakdown",
    "guaranteed failure",
    "will definitely fail",
    "will certainly fail",
    "100% chance of failure",
    "inevitable breakdown",
)

_PRIORITY_MAP: Dict[str, str] = {
    "Critical": "Immediate (P1)",
    "High": "High (P2)",
    "Medium": "Moderate (P3)",
    "Low": "Routine (P4)",
}

_NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])")


@dataclass(frozen=True)
class LLMConfig:
    """Optional environment-driven configuration for an OpenAI-compatible LLM endpoint."""

    api_key: Optional[str] = None
    endpoint: Optional[str] = None
    model: Optional[str] = None
    timeout_seconds: float = 10.0
    enabled: bool = False

    def __repr__(self) -> str:
        masked_key = "***" if self.api_key else None
        return (
            f"LLMConfig(api_key={masked_key!r}, endpoint={self.endpoint!r}, "
            f"model={self.model!r}, timeout_seconds={self.timeout_seconds!r}, "
            f"enabled={self.enabled!r})"
        )

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load optional LLM settings from environment variables without exposing secrets."""
        api_key = os.getenv("FACTORYGUARD_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        endpoint = os.getenv("FACTORYGUARD_LLM_ENDPOINT")
        model = os.getenv("FACTORYGUARD_LLM_MODEL")
        raw_timeout = os.getenv("FACTORYGUARD_LLM_TIMEOUT", "10.0")
        try:
            timeout = max(1.0, float(raw_timeout))
        except ValueError:
            timeout = 10.0

        is_configured = bool(api_key and endpoint and model)
        return cls(
            api_key=api_key,
            endpoint=endpoint,
            model=model,
            timeout_seconds=timeout,
            enabled=is_configured,
        )


def _validate_alert(alert: Any) -> Dict[str, Any]:
    """Validate and normalize an alert dictionary before AI processing."""
    if not isinstance(alert, Mapping):
        raise TypeError(f"Alert must be a mapping/dictionary, got {type(alert).__name__}.")

    missing_keys = [key for key in REQUIRED_ALERT_KEYS if key not in alert]
    if missing_keys:
        raise ValueError(
            f"Invalid alert structure; missing required field(s): {', '.join(missing_keys)}"
        )

    machine_id = str(alert["machine_id"]).strip() if alert["machine_id"] is not None else ""
    if not machine_id:
        raise ValueError("Invalid alert structure; 'machine_id' cannot be empty.")

    risk_category = str(alert["risk_category"]).strip() if alert["risk_category"] is not None else ""
    if not risk_category:
        raise ValueError("Invalid alert structure; 'risk_category' cannot be empty.")

    severity = str(alert["severity"]).strip() if alert["severity"] is not None else ""
    if severity not in SEVERITY_ORDER:
        raise ValueError(
            f"Invalid alert severity '{severity}'. Expected one of {tuple(SEVERITY_ORDER.keys())}."
        )

    raw_score = alert["risk_score"]
    if isinstance(raw_score, bool):
        raise ValueError("Invalid alert 'risk_score': boolean is not a valid numeric score.")
    try:
        risk_score = float(raw_score)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid alert 'risk_score': {raw_score!r}") from exc
    if pd.isna(risk_score) or risk_score < 0.0 or risk_score > 100.0:
        raise ValueError(f"Alert 'risk_score' must be within [0, 100], got {risk_score}.")

    raw_signals = alert["detected_signals"]
    if isinstance(raw_signals, str):
        signals = [raw_signals.strip()] if raw_signals.strip() else []
    elif isinstance(raw_signals, Iterable) and not isinstance(raw_signals, Mapping):
        signals = [str(s).strip() for s in raw_signals if s is not None and str(s).strip()]
    else:
        raise ValueError("Alert 'detected_signals' must be a list/sequence of strings.")

    production_line = (
        str(alert["production_line"]).strip()
        if alert["production_line"] is not None and str(alert["production_line"]).strip()
        else "Unknown"
    )

    normalized = dict(alert)
    normalized["machine_id"] = machine_id
    normalized["production_line"] = production_line
    normalized["risk_category"] = risk_category
    normalized["severity"] = severity
    normalized["risk_score"] = round(risk_score, 2)
    normalized["detected_signals"] = signals
    return normalized


def _extract_machine_record(
    machine_data: Optional[Union[pd.DataFrame, pd.Series, Mapping[str, Any]]],
    machine_id: str,
) -> Optional[Dict[str, Any]]:
    """Safely extract and coerce a single machine record without mutating input data."""
    if machine_data is None:
        return None

    record_raw: Optional[Mapping[str, Any]] = None
    if isinstance(machine_data, pd.DataFrame):
        if machine_data.empty or "machine_id" not in machine_data.columns:
            return None
        working = machine_data.reset_index(drop=True).copy()
        working.columns = [str(c).strip() for c in working.columns]
        clean_ids = _clean_string_series(working["machine_id"])
        matches = working.index[clean_ids == machine_id]
        if len(matches) == 0:
            return None
        record_raw = working.iloc[int(matches[0])].to_dict()
    elif isinstance(machine_data, pd.Series):
        record_raw = machine_data.to_dict()
    elif isinstance(machine_data, Mapping):
        record_raw = dict(machine_data)
    else:
        raise TypeError(
            "machine_data must be a pandas.DataFrame, pandas.Series, dict, or None."
        )

    if record_raw is None:
        return None

    # Validate machine_id matches if provided inside a single-record mapping/Series
    rec_mid = record_raw.get("machine_id")
    if rec_mid is not None and not pd.isna(rec_mid) and str(rec_mid).strip() != machine_id:
        return None

    cleaned: Dict[str, Any] = {}
    numeric_fields = (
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
    for key, val in record_raw.items():
        k = str(key).strip()
        if k in numeric_fields:
            coerced, inv = _coerce_numeric_series(pd.Series([val]))
            cleaned[k] = None if (bool(inv.iloc[0]) or pd.isna(coerced.iloc[0])) else float(coerced.iloc[0])
        elif k in ("machine_id", "production_line", "machine_status"):
            clean_s = _clean_string_series(pd.Series([val]))
            cleaned[k] = None if pd.isna(clean_s.iloc[0]) else str(clean_s.iloc[0])
        else:
            cleaned[k] = val
    return cleaned


def _signal_relationships(category: str, signals: Sequence[str]) -> List[str]:
    """Map exact detected signals into plain-English cause-and-risk relationships."""
    joined = " ".join(signals).lower()
    notes: List[str] = []

    if "temperature" in joined or category == "Temperature":
        notes.append(
            "Elevated operating temperature places thermal stress on motors, seals, and "
            "lubrication, which can cause process tolerances to drift."
        )
    if "vibration" in joined or category == "Vibration":
        notes.append(
            "Abnormal vibration suggests mechanical imbalance, misalignment, or bearing "
            "wear that accelerates component stress while running."
        )
    if "status is down" in joined or "status is stopped" in joined or "maintenance mode" in joined:
        notes.append(
            "An inactive or halted equipment state directly interrupts machine availability "
            "and can create bottlenecks along the production line."
        )
    if category == "Maintenance" or "maintenance" in joined and "overdue" in joined:
        notes.append(
            "Overdue preventive maintenance means wear-related issues may remain uninspected "
            "past the scheduled service interval."
        )
    if category == "Inventory" or "material" in joined or "stock" in joined:
        notes.append(
            "A gap between available stock and required material leaves the machine exposed "
            "to material starvation and forced shift interruptions."
        )
    if category == "Quality" or "defect" in joined:
        notes.append(
            "Higher defect rates indicate unstable process quality, turning machine hours "
            "and raw material into scrap or rework."
        )
    if category == "Workforce" or "worker" in joined or "staff" in joined:
        notes.append(
            "Operating below required staffing reduces line coverage and slows operator "
            "response when minor anomalies occur."
        )
    if category == "Data Quality" or "missing" in joined or "invalid" in joined or "duplicate" in joined:
        notes.append(
            "Missing, invalid, or duplicate records prevent reliable verification of true "
            "operating conditions, so healthy performance cannot be assumed."
        )

    if not notes:
        notes.append(
            "The observed values crossed configured operational thresholds, indicating "
            "elevated disruption exposure compared to normal operating baselines."
        )
    return notes


def _deterministic_explain_risk(alert: Dict[str, Any]) -> str:
    """Build a transparent, manager-friendly deterministic root-cause explanation."""
    mid = alert["machine_id"]
    line = alert["production_line"]
    category = alert["risk_category"]
    severity = alert["severity"]
    score = alert["risk_score"]
    signals = alert["detected_signals"]

    signal_summary = "; ".join(signals) if signals else "no specific telemetry signal listed"
    relationships = " ".join(_signal_relationships(category, signals))

    if category == "Data Quality":
        consequence_note = (
            "Observed vs. Potential Impact: These data quality issues do not prove a physical "
            "equipment fault, nor do they guarantee downtime, but they create blind spots that "
            "could mask real operating risks until records and sensors are verified."
        )
    else:
        consequence_note = (
            "Observed vs. Potential Consequences: These detected abnormalities reflect current "
            "operating stress rather than a guaranteed equipment breakdown. However, if these "
            "conditions persist unaddressed, they may lead to unplanned stoppages, higher scrap, "
            "or missed production targets."
        )

    return (
        f"A {severity} {category} alert (risk score {score:.2f}/100) was generated for machine "
        f"{mid} on {line} based on the following observed signals: {signal_summary}. "
        f"{relationships} {consequence_note}"
    )


def _deterministic_recommend_actions(alert: Dict[str, Any]) -> List[str]:
    """Generate practical, category- and signal-grounded preventive actions."""
    category = alert["risk_category"]
    severity = alert["severity"]
    signals = alert["detected_signals"]
    joined = " ".join(signals).lower()
    actions: List[str] = []

    if category == "Machine Health" or "temperature" in joined or "vibration" in joined:
        if "temperature" in joined:
            actions.extend(
                [
                    "Inspect the cooling system and coolant/lubricant flow.",
                    "Verify thermal sensor readings directly at the machine.",
                    "Inspect ventilation, airflow paths, and heat-dissipation surfaces.",
                ]
            )
        if "vibration" in joined:
            actions.extend(
                [
                    "Inspect bearings for wear, overheating, or lubrication breakdown.",
                    "Check shaft, coupling, and drive alignment.",
                    "Examine machine mounting bolts and mechanical components for looseness.",
                ]
            )
        if "down" in joined or "stopped" in joined:
            actions.extend(
                [
                    "Review fault codes and lock-out/tag-out status before attempting restart.",
                    "Confirm mechanical and safety interlocks with maintenance supervision.",
                ]
            )
        if not actions:
            actions.extend(
                [
                    "Perform a physical walkdown inspection of the machine and telemetry sensors.",
                    "Stabilize operating load and monitor temperature and vibration trends.",
                ]
            )

    if category == "Maintenance":
        actions.extend(
            [
                "Review overdue maintenance work orders and service history.",
                "Schedule a preventive maintenance inspection at the earliest safe window.",
            ]
        )
        if severity in ("High", "Critical"):
            actions.append(
                "Escalate the overdue service request to the maintenance supervisor for priority scheduling."
            )
        else:
            actions.append(
                "Confirm technician and spare-parts readiness before the next shift handover."
            )

    if category == "Inventory":
        actions.extend(
            [
                "Verify physical available material stock against warehouse records.",
                "Check supplier replenishment status and expected delivery timelines.",
                "Evaluate approved alternative material availability or cross-line stock reallocation.",
            ]
        )

    if category == "Quality":
        actions.extend(
            [
                "Inspect and segregate affected production batches for containment.",
                "Review machine process parameters, calibration, and tooling condition.",
                "Verify in-line quality-control inspection procedures and sampling frequency.",
            ]
        )

    if category == "Workforce":
        actions.extend(
            [
                "Review current shift staffing allocation across production lines.",
                "Arrange qualified, cross-trained backup staff for understaffed stations.",
                "Prioritize staffing on critical production operations and bottlenecks.",
            ]
        )

    if category == "Data Quality":
        actions.extend(
            [
                "Audit source CSV entries and sensor feeds for the flagged missing or invalid fields.",
                "Verify physical machine, inventory, and staffing status on the shop floor before clearing the alert.",
                "Resolve duplicate or blank machine identifiers in the source tracking sheet.",
            ]
        )

    if not actions:
        actions.append(
            "Review the flagged operational metrics on the shop floor and confirm corrective ownership."
        )

    return list(dict.fromkeys(actions))


def _extract_grounding_numbers(
    alert: Dict[str, Any],
    machine_record: Optional[Dict[str, Any]],
) -> set[float]:
    """Collect all numeric values legitimately present in the alert and machine record."""
    allowed: set[float] = {
        float(alert["risk_score"]),
        round(float(alert["risk_score"]), 1),
        round(float(alert["risk_score"]), 0),
        100.0,
    }
    if "overall_risk_score" in alert and alert["overall_risk_score"] is not None:
        try:
            ov = float(alert["overall_risk_score"])
            allowed.update({ov, round(ov, 1), round(ov, 0)})
        except (TypeError, ValueError):
            pass

    for sig in alert.get("detected_signals", []):
        for match in _NUMBER_PATTERN.findall(str(sig)):
            try:
                allowed.add(float(match))
            except ValueError:
                pass

    if machine_record:
        for val in machine_record.values():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and not pd.isna(val):
                fval = float(val)
                allowed.update({fval, round(fval, 1), round(fval, 2), round(fval, 0)})

        # Include derived ratios/deficits computed strictly from grounded values
        out = machine_record.get("production_output")
        tgt = machine_record.get("production_target")
        if out is not None and tgt is not None:
            allowed.add(round(tgt - out, 2))
            if tgt > 0:
                allowed.add(round((out / tgt) * 100.0, 1))
                allowed.add(round((out / tgt) * 100.0, 2))
        stock = machine_record.get("material_stock")
        req = machine_record.get("material_required")
        if stock is not None and req is not None:
            allowed.add(round(abs(req - stock), 2))
        w_av = machine_record.get("workers_available")
        w_req = machine_record.get("workers_required")
        if w_av is not None and w_req is not None:
            allowed.add(round(abs(w_req - w_av), 2))

        defect = machine_record.get("defect_percentage")
        if out is not None and defect is not None:
            est_def = round(out * (defect / 100.0), 1)
            allowed.update({est_def, round(est_def, 0)})

    return allowed


def _validate_llm_payload(
    payload: Any,
    alert: Dict[str, Any],
    machine_record: Optional[Dict[str, Any]],
) -> Optional[Tuple[str, List[str]]]:
    """Validate optional LLM JSON output against schema, tone, and factual grounding rules."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return None

    if not isinstance(payload, Mapping):
        return None

    explanation = payload.get("root_cause_explanation")
    actions = payload.get("recommended_actions")

    if not isinstance(explanation, str) or len(explanation.strip()) < 15:
        return None
    if not isinstance(actions, list) or not actions:
        return None

    cleaned_actions = [str(a).strip() for a in actions if isinstance(a, str) and a.strip()]
    if len(cleaned_actions) != len(actions):
        return None

    combined_text = explanation + " " + " ".join(cleaned_actions)
    combined_lower = combined_text.lower()
    if any(phrase in combined_lower for phrase in PROHIBITED_DETERMINISTIC_CLAIMS):
        return None

    # Reject hallucinated numeric readings not grounded in alert or machine record
    allowed_numbers = _extract_grounding_numbers(alert, machine_record)
    for num_str in _NUMBER_PATTERN.findall(combined_text):
        try:
            val = float(num_str)
        except ValueError:
            continue
        if not any(abs(val - ref) <= 0.11 for ref in allowed_numbers):
            return None

    return explanation.strip(), list(dict.fromkeys(cleaned_actions))


def _call_optional_llm(
    alert: Dict[str, Any],
    machine_record: Optional[Dict[str, Any]],
    llm_config: Optional[LLMConfig],
    llm_client: Optional[Callable[[Dict[str, Any]], Any]],
) -> Optional[Tuple[str, List[str]]]:
    """Invoke an optional configured LLM client or HTTP endpoint and validate output."""
    cfg = llm_config or LLMConfig.from_env()
    if llm_client is None and not cfg.enabled:
        return None

    prompt_payload = {
        "alert": {
            "machine_id": alert["machine_id"],
            "production_line": alert["production_line"],
            "risk_category": alert["risk_category"],
            "risk_score": alert["risk_score"],
            "severity": alert["severity"],
            "detected_signals": alert["detected_signals"],
        },
        "machine_data": machine_record,
        "instructions": (
            "Return JSON with keys 'root_cause_explanation' (string) and "
            "'recommended_actions' (list of strings). Use only provided numbers, "
            "distinguish observed abnormalities from potential consequences, and "
            "never claim guaranteed equipment failure."
        ),
    }

    try:
        if llm_client is not None:
            raw_response = llm_client(prompt_payload)
        else:
            if not (cfg.api_key and cfg.endpoint and cfg.model):
                return None
            request_body = json.dumps(
                {
                    "model": cfg.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a manufacturing operations advisor. Output strictly "
                                "valid JSON with 'root_cause_explanation' and 'recommended_actions'. "
                                "Never invent metrics or claim guaranteed breakdown."
                            ),
                        },
                        {"role": "user", "content": json.dumps(prompt_payload)},
                    ],
                    "temperature": 0.1,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                cfg.endpoint,
                data=request_body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {cfg.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=cfg.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw_response = body["choices"][0]["message"]["content"]
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        return None
    except Exception:
        return None

    return _validate_llm_payload(raw_response, alert, machine_record)


def explain_risk(
    alert: Mapping[str, Any],
    llm_config: Optional[LLMConfig] = None,
    llm_client: Optional[Callable[[Dict[str, Any]], Any]] = None,
) -> str:
    """Generate a plain-English root-cause explanation for a risk alert.

    Uses optional validated LLM output if explicitly configured, and always falls
    back cleanly to the deterministic explanation engine without inventing readings.
    """
    normalized = _validate_alert(alert)
    llm_result = _call_optional_llm(normalized, None, llm_config, llm_client)
    if llm_result is not None:
        return llm_result[0]
    return _deterministic_explain_risk(normalized)


def recommend_actions(
    alert: Mapping[str, Any],
    llm_config: Optional[LLMConfig] = None,
    llm_client: Optional[Callable[[Dict[str, Any]], Any]] = None,
) -> List[str]:
    """Generate practical preventive recommendations tailored to the alert category and signals."""
    normalized = _validate_alert(alert)
    llm_result = _call_optional_llm(normalized, None, llm_config, llm_client)
    if llm_result is not None:
        return llm_result[1]
    return _deterministic_recommend_actions(normalized)


def analyze_business_impact(
    alert: Mapping[str, Any],
    machine_data: Optional[Union[pd.DataFrame, pd.Series, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Analyze operational business impact using only observed factory telemetry.

    Never invents financial losses or downtime durations. Explicitly reports when
    available operational data is insufficient to reliably quantify impact.
    """
    normalized = _validate_alert(alert)
    mid = normalized["machine_id"]
    severity = normalized["severity"]
    category = normalized["risk_category"]
    priority = _PRIORITY_MAP.get(severity, "Moderate (P3)")

    record = _extract_machine_record(machine_data, mid)
    if record is None:
        return {
            "potential_production_impact": (
                "Cannot be reliably quantified: machine operational telemetry was not provided."
            ),
            "potential_quality_impact": (
                "Cannot be reliably quantified: defect rate and output telemetry were not provided."
            ),
            "potential_material_impact": (
                "Cannot be reliably quantified: material stock and requirement data were not provided."
            ),
            "operational_priority": f"{priority} (Pending Telemetry Verification)",
            "data_sufficiency": "insufficient",
            "missing_operational_fields": [
                "machine_status",
                "production_output",
                "production_target",
                "material_stock",
                "material_required",
                "defect_percentage",
                "workers_available",
                "workers_required",
            ],
            "explanation": (
                f"Impact cannot be reliably quantified for {mid} because matching operational "
                f"machine data was not supplied. Operational priority ({priority}) is inferred "
                f"from the {severity} {category} alert alone; financial loss and downtime duration "
                f"are not estimated."
            ),
        }

    missing_fields: List[str] = []
    out = record.get("production_output")
    tgt = record.get("production_target")
    status = record.get("machine_status")
    stock = record.get("material_stock")
    req = record.get("material_required")
    defect = record.get("defect_percentage")
    w_avail = record.get("workers_available")
    w_req = record.get("workers_required")

    for field, val in (
        ("machine_status", status),
        ("production_output", out),
        ("production_target", tgt),
        ("material_stock", stock),
        ("material_required", req),
        ("defect_percentage", defect),
        ("workers_available", w_avail),
        ("workers_required", w_req),
    ):
        if val is None:
            missing_fields.append(field)

    # 1. Production impact
    if out is not None and tgt is not None:
        gap = round(tgt - out, 2)
        attainment = round((out / tgt) * 100.0, 1) if tgt > 0 else None
        status_note = f"Machine status is '{status}'." if status else "Machine status is missing."
        wf_note = (
            f" Staffing is {w_avail:.0f}/{w_req:.0f} workers."
            if w_avail is not None and w_req is not None
            else " Workforce staffing data is unavailable."
        )
        if gap > 0:
            gap_desc = f"{gap:.0f} units below target"
        elif gap < 0:
            gap_desc = f"{abs(gap):.0f} units above target"
        else:
            gap_desc = "on target"
        att_text = f" ({attainment:.1f}% attainment)" if attainment is not None else ""
        prod_impact = (
            f"Observed output is {out:.0f}/{tgt:.0f} units{att_text}, currently {gap_desc}. "
            f"{status_note}{wf_note}"
        )
    else:
        prod_impact = (
            "Production impact cannot be reliably quantified due to missing production_output "
            f"or production_target (machine status: {status or 'missing'})."
        )

    # 2. Quality impact
    if defect is not None:
        if out is not None:
            est_defects = round(out * (defect / 100.0), 1)
            qual_impact = (
                f"Observed defect rate is {defect:.1f}%, corresponding to ~{est_defects:.1f} "
                f"defective units at the current output of {out:.0f} units."
            )
        else:
            qual_impact = (
                f"Observed defect rate is {defect:.1f}%, though affected unit volume cannot be "
                "quantified without production_output."
            )
    else:
        qual_impact = "Quality impact cannot be reliably quantified: defect_percentage is missing."

    # 3. Material impact
    if stock is not None and req is not None:
        if stock < req:
            deficit = req - stock
            short_pct = round((deficit / req) * 100.0, 1) if req > 0 else 0.0
            mat_impact = (
                f"Material deficit of {deficit:.0f} units ({stock:.0f}/{req:.0f} available, "
                f"{short_pct:.1f}% below requirement) creates immediate supply constraint risk."
            )
        else:
            surplus = stock - req
            mat_impact = (
                f"Material stock is sufficient ({stock:.0f}/{req:.0f} units; {surplus:.0f}-unit buffer)."
            )
    else:
        mat_impact = (
            "Material impact cannot be reliably quantified: material_stock or material_required is missing."
        )

    if len(missing_fields) == 0:
        sufficiency = "sufficient"
    elif len(missing_fields) >= 5:
        sufficiency = "insufficient"
    else:
        sufficiency = "partial"

    if sufficiency == "insufficient":
        priority_label = f"{priority} (Limited Data — Verify Telemetry)"
    elif category == "Data Quality":
        priority_label = f"{priority} (Data Verification Required)"
    else:
        priority_label = priority

    missing_note = (
        f" Missing fields limiting quantification: {', '.join(missing_fields)}."
        if missing_fields
        else ""
    )
    explanation = (
        f"Operational impact assessment for {mid} ({normalized['production_line']}) under "
        f"{severity} {category} risk (score {normalized['risk_score']:.2f}/100) is based "
        f"strictly on observed telemetry ({sufficiency} data completeness).{missing_note} "
        "Financial losses and downtime durations are not estimated because cost rates and "
        "repair-time parameters are not included in the dataset."
    )

    return {
        "potential_production_impact": prod_impact,
        "potential_quality_impact": qual_impact,
        "potential_material_impact": mat_impact,
        "operational_priority": priority_label,
        "data_sufficiency": sufficiency,
        "missing_operational_fields": missing_fields,
        "explanation": explanation,
    }


def generate_ai_insights(
    alerts: Sequence[Mapping[str, Any]],
    machine_data: Optional[Union[pd.DataFrame, pd.Series, Mapping[str, Any]]] = None,
    llm_config: Optional[LLMConfig] = None,
    llm_client: Optional[Callable[[Dict[str, Any]], Any]] = None,
) -> List[Dict[str, Any]]:
    """Produce unified, dashboard-ready AI decision-support insights for all alerts."""
    if alerts is None or isinstance(alerts, (str, bytes, Mapping)) or not isinstance(alerts, Sequence):
        raise TypeError("alerts must be a sequence (e.g., list) of alert dictionaries.")

    if len(alerts) == 0:
        return []

    insights: List[Dict[str, Any]] = []
    for raw_alert in alerts:
        alert = _validate_alert(raw_alert)
        mid = alert["machine_id"]
        record = _extract_machine_record(machine_data, mid)

        llm_result = _call_optional_llm(alert, record, llm_config, llm_client)
        if llm_result is not None:
            explanation, actions = llm_result
            source = "llm_validated"
        else:
            explanation = _deterministic_explain_risk(alert)
            actions = _deterministic_recommend_actions(alert)
            source = "deterministic"

        impact = analyze_business_impact(alert, machine_data=machine_data)
        sufficiency = impact["data_sufficiency"]

        if alert["risk_category"] == "Data Quality" or sufficiency == "insufficient":
            confidence = "Low"
        elif sufficiency == "partial" or not alert["detected_signals"]:
            confidence = "Medium"
        else:
            confidence = "High"

        human_review = (
            alert["severity"] in ("High", "Critical")
            or alert["risk_category"] == "Data Quality"
            or sufficiency != "sufficient"
            or bool(alert.get("is_data_quality_alert", False))
        )

        insights.append(
            {
                "machine_id": mid,
                "production_line": alert["production_line"],
                "risk_category": alert["risk_category"],
                "risk_score": alert["risk_score"],
                "severity": alert["severity"],
                "root_cause_explanation": explanation,
                "supporting_evidence": list(alert["detected_signals"]),
                "potential_business_impact": impact,
                "recommended_actions": actions,
                "assessment_confidence": confidence,
                "human_review_required": bool(human_review),
                "explanation_source": source,
                "assessment_note": ASSESSMENT_METHODOLOGY_NOTE,
            }
        )

    return insights
