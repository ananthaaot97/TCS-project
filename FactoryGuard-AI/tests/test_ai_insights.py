"""Unit and integration tests for modules/ai_insights.py."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from modules.ai_insights import (
    LLMConfig,
    analyze_business_impact,
    explain_risk,
    generate_ai_insights,
    recommend_actions,
)
from modules.data_manager import DEFAULT_SAMPLE_DATA_PATH, REQUIRED_COLUMNS, load_factory_data
from modules.risk_engine import generate_alerts


def _make_alert(**overrides: Any) -> Dict[str, Any]:
    """Create a valid alert dictionary with optional field overrides."""
    base: Dict[str, Any] = {
        "machine_id": "M-102",
        "production_line": "Line-B",
        "risk_category": "Machine Health",
        "risk_score": 82.5,
        "overall_risk_score": 68.0,
        "severity": "Critical",
        "detected_signals": [
            "High operating temperature (91.0°C)",
            "Abnormal high vibration (8.5 mm/s)",
        ],
        "possible_cause": "Thermal or mechanical stress.",
        "business_impact": "Stoppage exposure.",
        "recommended_action": "Inspect cooling and bearings.",
    }
    base.update(overrides)
    return base


def _make_machine_df(**overrides: Any) -> pd.DataFrame:
    """Create a single-row factory DataFrame matching the shared schema."""
    row: Dict[str, Any] = {
        "machine_id": "M-102",
        "production_line": "Line-B",
        "temperature": 91.0,
        "vibration": 8.5,
        "machine_status": "Running",
        "maintenance_days_overdue": 4,
        "material_stock": 200,
        "material_required": 500,
        "defect_percentage": 8.0,
        "workers_available": 12,
        "workers_required": 20,
        "production_output": 750,
        "production_target": 1000,
    }
    row.update(overrides)
    return pd.DataFrame([row], columns=list(REQUIRED_COLUMNS))


class TestExplanationsByCategory:
    """Tests 1-5: Plain-English risk explanations without deterministic failure claims."""

    def test_1_critical_machine_risk_explanation(self) -> None:
        alert = _make_alert()
        text = explain_risk(alert)
        assert "M-102" in text
        assert "Line-B" in text
        assert "91.0" in text
        assert "8.5" in text
        assert "temperature" in text.lower()
        assert "vibration" in text.lower()
        assert "not a guaranteed" in text.lower() or "rather than a guaranteed" in text.lower()

    def test_2_inventory_shortage_explanation(self) -> None:
        alert = _make_alert(
            machine_id="M-123",
            risk_category="Inventory",
            risk_score=82.0,
            severity="Critical",
            detected_signals=["Critical material shortage: 180/600 units (70.0% deficit)"],
        )
        text = explain_risk(alert)
        assert "M-123" in text
        assert "180/600" in text
        assert "70.0%" in text
        assert "material" in text.lower() or "stock" in text.lower()

    def test_3_high_quality_defect_explanation(self) -> None:
        alert = _make_alert(
            machine_id="M-127",
            risk_category="Quality",
            risk_score=97.5,
            severity="Critical",
            detected_signals=["Critical defect rate (11.6%)"],
        )
        text = explain_risk(alert)
        assert "M-127" in text
        assert "11.6%" in text
        assert "defect" in text.lower()

    def test_4_workforce_shortage_explanation(self) -> None:
        alert = _make_alert(
            machine_id="M-128",
            risk_category="Workforce",
            risk_score=68.33,
            severity="High",
            detected_signals=["Moderate workforce shortage: 10/18 workers (44.4% gap)"],
        )
        text = explain_risk(alert)
        assert "M-128" in text
        assert "10/18" in text
        assert "staff" in text.lower() or "operator" in text.lower()

    def test_5_missing_data_explanation(self) -> None:
        alert = _make_alert(
            machine_id="M-999",
            risk_category="Data Quality",
            risk_score=60.0,
            severity="High",
            detected_signals=[
                "Missing or invalid values in: temperature, material_stock (not treated as healthy)"
            ],
        )
        text = explain_risk(alert)
        assert "M-999" in text
        assert "temperature" in text
        assert "material_stock" in text
        assert "do not prove a physical equipment fault" in text.lower()


class TestBusinessImpactAndRecommendations:
    """Tests 6-8: Grounded business impact and category-specific recommendations."""

    def test_6_business_impact_with_sufficient_data(self) -> None:
        alert = _make_alert()
        df = _make_machine_df()
        impact = analyze_business_impact(alert, machine_data=df)

        assert impact["data_sufficiency"] == "sufficient"
        assert impact["missing_operational_fields"] == []
        assert "750/1000" in impact["potential_production_impact"]
        assert "250 units below target" in impact["potential_production_impact"]
        assert "8.0%" in impact["potential_quality_impact"]
        assert "60.0 defective units" in impact["potential_quality_impact"]
        assert "300 units" in impact["potential_material_impact"]
        assert impact["operational_priority"] == "Immediate (P1)"
        # Must not fabricate dollar figures or downtime hour estimates
        assert "$" not in impact["explanation"]
        assert "financial losses and downtime durations are not estimated" in impact["explanation"].lower()

    def test_7_business_impact_with_insufficient_data(self) -> None:
        alert = _make_alert()
        # Case A: machine_data omitted
        no_data_impact = analyze_business_impact(alert, machine_data=None)
        assert no_data_impact["data_sufficiency"] == "insufficient"
        assert "cannot be reliably quantified" in no_data_impact["potential_production_impact"].lower()
        assert "cannot be reliably quantified" in no_data_impact["explanation"].lower()

        # Case B: machine record has critical missing fields
        sparse_df = _make_machine_df(
            production_output=np.nan,
            production_target=np.nan,
            material_stock=np.nan,
            defect_percentage=np.nan,
            workers_available=np.nan,
        )
        sparse_impact = analyze_business_impact(alert, machine_data=sparse_df)
        assert sparse_impact["data_sufficiency"] == "insufficient"
        assert "production_output" in sparse_impact["missing_operational_fields"]
        assert "cannot be reliably quantified" in sparse_impact["potential_production_impact"].lower()

    def test_8_relevant_recommendations_for_each_risk_category(self) -> None:
        cases = [
            (
                _make_alert(
                    risk_category="Machine Health",
                    detected_signals=["Elevated temperature (92.0°C)"],
                ),
                ("cooling", "thermal", "ventilation"),
            ),
            (
                _make_alert(
                    risk_category="Machine Health",
                    detected_signals=["Abnormal high vibration (8.5 mm/s)"],
                ),
                ("bearings", "alignment", "mounting"),
            ),
            (
                _make_alert(
                    risk_category="Maintenance",
                    severity="High",
                    detected_signals=["High overdue maintenance (8 days)"],
                ),
                ("overdue maintenance", "inspection", "escalate"),
            ),
            (
                _make_alert(
                    risk_category="Inventory",
                    detected_signals=["Critical material shortage: 100/500 units"],
                ),
                ("stock", "supplier", "alternative"),
            ),
            (
                _make_alert(
                    risk_category="Quality",
                    detected_signals=["High defect rate (8.5%)"],
                ),
                ("batches", "process parameters", "quality-control"),
            ),
            (
                _make_alert(
                    risk_category="Workforce",
                    detected_signals=["Moderate workforce shortage: 10/16 workers"],
                ),
                ("shift", "backup staff", "prioritize"),
            ),
            (
                _make_alert(
                    risk_category="Data Quality",
                    detected_signals=["Missing or invalid values in: temperature"],
                ),
                ("audit", "verify", "duplicate"),
            ),
        ]
        for alert, expected_keywords in cases:
            recs = recommend_actions(alert)
            assert len(recs) >= 3
            joined = " ".join(recs).lower()
            for kw in expected_keywords:
                assert kw in joined


class TestUnifiedInsightsAndValidation:
    """Tests 9-11: Unified structure, empty lists, and invalid alert guards."""

    def test_9_unified_ai_insights_structure_with_risk_engine_integration(self) -> None:
        sample_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        alerts = generate_alerts(sample_df)
        insights = generate_ai_insights(alerts[:5], machine_data=sample_df)

        assert len(insights) == 5
        required_keys = {
            "machine_id",
            "production_line",
            "risk_category",
            "risk_score",
            "severity",
            "root_cause_explanation",
            "supporting_evidence",
            "potential_business_impact",
            "recommended_actions",
            "assessment_confidence",
            "human_review_required",
        }
        for item in insights:
            assert required_keys.issubset(item.keys())
            assert isinstance(item["root_cause_explanation"], str) and item["root_cause_explanation"]
            assert isinstance(item["supporting_evidence"], list)
            assert isinstance(item["potential_business_impact"], dict)
            assert isinstance(item["recommended_actions"], list) and item["recommended_actions"]
            assert item["assessment_confidence"] in ("High", "Medium", "Low")
            assert isinstance(item["human_review_required"], bool)

    def test_10_empty_alerts_returns_empty_list(self) -> None:
        assert generate_ai_insights([]) == []

    def test_11_invalid_alert_structure_raises_clear_errors(self) -> None:
        with pytest.raises(TypeError):
            explain_risk("not-a-dict")  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="missing required field"):
            explain_risk({"machine_id": "M-101"})

        with pytest.raises(ValueError, match="severity"):
            explain_risk(_make_alert(severity="Catastrophic"))

        with pytest.raises(ValueError, match="risk_score"):
            explain_risk(_make_alert(risk_score=140.0))

        with pytest.raises(TypeError):
            generate_ai_insights({"machine_id": "M-101"})  # type: ignore[arg-type]


class TestOptionalLLMIntegrationAndSafety:
    """Tests 16-18: LLM fallback, invalid response rejection, and no fabricated measurements."""

    def test_16_llm_unavailable_or_failing_falls_back_cleanly(self) -> None:
        alert = _make_alert()
        df = _make_machine_df()

        # Secrets must never appear in LLMConfig repr
        cfg = LLMConfig(api_key="super-secret-key", endpoint="https://invalid.local", model="test", enabled=False)
        assert "super-secret-key" not in repr(cfg)

        def failing_client(_payload: Dict[str, Any]) -> str:
            raise RuntimeError("Simulated API timeout")

        insights = generate_ai_insights([alert], machine_data=df, llm_client=failing_client)
        assert len(insights) == 1
        assert insights[0]["explanation_source"] == "deterministic"
        assert "91.0" in insights[0]["root_cause_explanation"]

    def test_17_invalid_llm_responses_are_rejected_and_fallback_used(self) -> None:
        alert = _make_alert()
        df = _make_machine_df()

        # 1. Malformed JSON
        bad_json_res = generate_ai_insights([alert], machine_data=df, llm_client=lambda _p: "{not json")
        assert bad_json_res[0]["explanation_source"] == "deterministic"

        # 2. Deterministic breakdown claim rejected
        alarmist_payload = json.dumps(
            {
                "root_cause_explanation": "Machine M-102 has 91.0°C and guaranteed breakdown will occur.",
                "recommended_actions": ["Inspect cooling system."],
            }
        )
        alarmist_res = generate_ai_insights([alert], machine_data=df, llm_client=lambda _p: alarmist_payload)
        assert alarmist_res[0]["explanation_source"] == "deterministic"

        # 3. Valid grounded LLM response IS accepted
        valid_payload = json.dumps(
            {
                "root_cause_explanation": (
                    "Machine M-102 on Line-B recorded 91.0°C temperature and 8.5 mm/s vibration "
                    "(score 82.5/100). These observed conditions increase stoppage risk if unaddressed."
                ),
                "recommended_actions": ["Inspect cooling and bearings immediately."],
            }
        )
        valid_res = generate_ai_insights([alert], machine_data=df, llm_client=lambda _p: valid_payload)
        assert valid_res[0]["explanation_source"] == "llm_validated"
        assert "91.0°C" in valid_res[0]["root_cause_explanation"]

    def test_18_no_fabricated_measurements_in_llm_or_deterministic_outputs(self) -> None:
        alert = _make_alert(
            detected_signals=["High operating temperature (91.0°C)"],
            risk_score=70.0,
            overall_risk_score=50.0,
        )
        df = _make_machine_df()

        # LLM attempts to fabricate 142.8°C and $25000 loss -> must be rejected!
        hallucinated_payload = json.dumps(
            {
                "root_cause_explanation": (
                    "Machine M-102 reached 142.8°C causing $25000 in potential losses."
                ),
                "recommended_actions": ["Inspect cooling system."],
            }
        )
        res = generate_ai_insights([alert], machine_data=df, llm_client=lambda _p: hallucinated_payload)
        assert res[0]["explanation_source"] == "deterministic"
        assert "142.8" not in res[0]["root_cause_explanation"]
        assert "25000" not in res[0]["root_cause_explanation"]

        # Deterministic explanation must only reference numbers grounded in the alert
        det_text = explain_risk(alert)
        found_nums = [float(x) for x in re.findall(r"(?<![A-Za-z0-9_.-])-?\d+(?:\.\d+)?(?![A-Za-z0-9_.-])", det_text)]
        assert set(found_nums).issubset({70.0, 91.0, 100.0})
