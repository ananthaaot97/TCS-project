"""Unit and integration tests for modules/risk_engine.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.data_manager import (
    DEFAULT_SAMPLE_DATA_PATH,
    REQUIRED_COLUMNS,
    load_factory_data,
)
from modules.risk_engine import (
    ALERT_REQUIRED_FIELDS,
    SEVERITY_ORDER,
    RiskConfig,
    calculate_risk_scores,
    classify_severity,
    detect_inventory_risk,
    detect_machine_risk,
    detect_quality_risk,
    detect_workforce_risk,
    generate_alerts,
)


def _make_healthy_row(**overrides: object) -> dict[str, object]:
    """Return a single baseline healthy machine record with optional overrides."""
    base: dict[str, object] = {
        "machine_id": "M-901",
        "production_line": "Line-A",
        "temperature": 68.0,
        "vibration": 2.2,
        "machine_status": "Running",
        "maintenance_days_overdue": 0,
        "material_stock": 1000,
        "material_required": 500,
        "defect_percentage": 1.0,
        "workers_available": 20,
        "workers_required": 20,
        "production_output": 980,
        "production_target": 1000,
    }
    base.update(overrides)
    return base


def _df_from_rows(*rows: dict[str, object]) -> pd.DataFrame:
    """Build a schema-ordered DataFrame from row dictionaries."""
    return pd.DataFrame(list(rows), columns=list(REQUIRED_COLUMNS))


class TestIndividualRiskDetectors:
    """Tests for machine, inventory, quality, and workforce risk detectors."""

    def test_1_healthy_machine_has_zero_risk_and_no_alerts(self) -> None:
        df = _df_from_rows(_make_healthy_row())
        scores = calculate_risk_scores(df)
        alerts = generate_alerts(df)

        assert len(scores) == 1
        assert scores.loc[0, "overall_risk_score"] == 0.0
        assert scores.loc[0, "risk_severity"] == "Low"
        assert scores.loc[0, "primary_risk_driver"] == "None"
        assert scores.loc[0, "data_quality_warning"] == False  # noqa: E712
        assert alerts == []

    def test_2_high_temperature_machine_detected_with_configurable_thresholds(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(machine_id="M-TEMP-1", temperature=98.0),
            _make_healthy_row(machine_id="M-TEMP-2", temperature=78.0),
        )
        res = detect_machine_risk(df)
        assert res.loc[0, "temperature_risk_score"] > 75.0
        assert res.loc[1, "temperature_risk_score"] == 0.0
        assert any("temperature" in s.lower() for s in res.loc[0, "machine_signals"])

        strict_cfg = RiskConfig(
            temp_normal_max=70.0,
            temp_warning=75.0,
            temp_high=85.0,
            temp_critical=95.0,
        )
        strict_res = detect_machine_risk(df, config=strict_cfg)
        assert strict_res.loc[1, "temperature_risk_score"] > 35.0

    def test_3_abnormal_vibration_detected(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(machine_id="M-VIB", vibration=9.8),
        )
        res = detect_machine_risk(df)
        assert res.loc[0, "vibration_risk_score"] > 75.0
        assert res.loc[0, "machine_condition_score"] > 50.0
        assert any("vibration" in s.lower() for s in res.loc[0, "machine_signals"])

    def test_4_overdue_maintenance_detected_without_double_counting(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(machine_id="M-MAINT", maintenance_days_overdue=14),
        )
        machine_res = detect_machine_risk(df)
        assert machine_res.loc[0, "machine_condition_score"] == 0.0
        assert machine_res.loc[0, "maintenance_risk_score"] == 100.0

        scores = calculate_risk_scores(df)
        # Maintenance weight is 0.10 and condition is 0.0 -> overall must be strictly 10.0 (not inflated)
        assert scores.loc[0, "overall_risk_score"] == pytest.approx(10.0)
        assert scores.loc[0, "primary_risk_driver"] == "Maintenance"

    def test_5_material_shortage_levels_detected(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(machine_id="M-INV-OK", material_stock=700, material_required=500),
            _make_healthy_row(machine_id="M-INV-LOW", material_stock=350, material_required=500),
            _make_healthy_row(machine_id="M-INV-CRIT", material_stock=100, material_required=500),
        )
        inv = detect_inventory_risk(df)
        assert inv.loc[0, "inventory_status"] == "Healthy Inventory"
        assert inv.loc[0, "inventory_risk_score"] == 0.0

        assert inv.loc[1, "inventory_status"] == "Insufficient Stock"
        assert 20.0 < inv.loc[1, "inventory_risk_score"] < 70.0
        assert inv.loc[1, "material_deficit"] == 150.0

        assert inv.loc[2, "inventory_status"] == "Critical Shortage"
        assert inv.loc[2, "inventory_risk_score"] >= 70.0
        assert inv.loc[2, "material_shortage_pct"] == 80.0

    def test_6_high_defect_percentage_detected(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(machine_id="M-Q-OK", defect_percentage=1.5),
            _make_healthy_row(machine_id="M-Q-ELEV", defect_percentage=3.2),
            _make_healthy_row(machine_id="M-Q-HIGH", defect_percentage=8.5),
            _make_healthy_row(machine_id="M-Q-CRIT", defect_percentage=14.0),
        )
        qual = detect_quality_risk(df)
        assert qual.loc[0, "quality_status"] == "Healthy Quality"
        assert qual.loc[0, "quality_risk_score"] == 0.0
        assert qual.loc[1, "quality_status"] == "Elevated Defects"
        assert qual.loc[2, "quality_status"] == "High Defects"
        assert qual.loc[3, "quality_status"] == "Critical Defects"
        assert qual.loc[3, "quality_risk_score"] == 100.0

    def test_7_workforce_shortage_detected(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(machine_id="M-WF-OK", workers_available=20, workers_required=20),
            _make_healthy_row(machine_id="M-WF-MIN", workers_available=18, workers_required=20),
            _make_healthy_row(machine_id="M-WF-MOD", workers_available=14, workers_required=20),
            _make_healthy_row(machine_id="M-WF-CRIT", workers_available=8, workers_required=20),
        )
        wf = detect_workforce_risk(df)
        assert wf.loc[0, "workforce_status"] == "Adequate Staffing"
        assert wf.loc[0, "workforce_risk_score"] == 0.0
        assert wf.loc[1, "workforce_status"] == "Minor Workforce Shortage"
        assert wf.loc[2, "workforce_status"] == "Moderate Workforce Shortage"
        assert wf.loc[3, "workforce_status"] == "Critical Workforce Shortage"
        assert wf.loc[3, "workforce_deficit"] == 12.0
        assert wf.loc[3, "workforce_risk_score"] > 75.0


class TestWeightedScoringDataSafetyAndAlerts:
    """Tests for multi-risk scoring, data safety, boundaries, and alert prioritization."""

    def test_8_multiple_simultaneous_risks_produce_critical_score_and_multi_alerts(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(
                machine_id="M-CRIT-ALL",
                production_line="Line-B",
                temperature=108.5,
                vibration=10.6,
                machine_status="Down",
                maintenance_days_overdue=12,
                material_stock=100,
                material_required=500,
                defect_percentage=13.0,
                workers_available=8,
                workers_required=20,
            )
        )
        scores = calculate_risk_scores(df)
        assert scores.loc[0, "overall_risk_score"] >= 80.0
        assert scores.loc[0, "risk_severity"] == "Critical"

        alerts = generate_alerts(df)
        categories = {a["risk_category"] for a in alerts}
        assert categories == {
            "Machine Health",
            "Maintenance",
            "Inventory",
            "Quality",
            "Workforce",
        }
        for alert in alerts:
            for field in ALERT_REQUIRED_FIELDS:
                assert field in alert
                assert alert[field] is not None
            # Verify no deterministic breakdown claim
            combined_text = (
                f"{alert['possible_cause']} {alert['business_impact']} "
                f"{alert['recommended_action']} {alert['assessment_note']}"
            ).lower()
            assert "will definitely fail" not in combined_text
            assert "guaranteed breakdown" not in combined_text

    def test_9_missing_values_never_fabricated_or_treated_as_healthy(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(
                machine_id="M-MISSING",
                temperature=np.nan,
                material_stock=np.nan,
                defect_percentage=np.nan,
                workers_available=np.nan,
                maintenance_days_overdue=np.nan,
            )
        )
        original = df.copy(deep=True)
        scores = calculate_risk_scores(df)

        # Input DataFrame must never be mutated
        pd.testing.assert_frame_equal(df, original)

        assert scores.loc[0, "data_quality_warning"] == True  # noqa: E712
        assert scores.loc[0, "overall_risk_score"] > 0.0
        assert set(scores.loc[0, "missing_data_fields"]) == {
            "temperature",
            "maintenance_days_overdue",
            "material_stock",
            "defect_percentage",
            "workers_available",
        }

        alerts = generate_alerts(df)
        assert len(alerts) == 1
        assert alerts[0]["risk_category"] == "Data Quality"
        assert alerts[0]["is_data_quality_alert"] is True

    def test_10_invalid_numeric_values_and_out_of_range_flagged_not_healthy(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(
                machine_id="M-BAD-NUM",
                temperature="HOT_SENSOR_ERR",
                vibration="inf",
                material_stock=-50,
                defect_percentage=125.0,
                workers_required=-4,
            )
        )
        scores = calculate_risk_scores(df)
        assert scores.loc[0, "data_quality_warning"] == True  # noqa: E712
        assert scores.loc[0, "overall_risk_score"] > 0.0
        assert set(scores.loc[0, "missing_data_fields"]) == {
            "temperature",
            "vibration",
            "material_stock",
            "defect_percentage",
            "workers_required",
        }

        alerts = generate_alerts(df)
        assert len(alerts) == 1
        assert alerts[0]["risk_category"] == "Data Quality"

    def test_11_risk_score_boundaries_and_exact_weighted_math(self) -> None:
        df = _df_from_rows(
            _make_healthy_row(machine_id="M-MIN"),
            _make_healthy_row(
                machine_id="M-MAX",
                temperature=150.0,
                vibration=15.0,
                machine_status="Down",
                maintenance_days_overdue=30,
                material_stock=0,
                material_required=500,
                defect_percentage=50.0,
                workers_available=0,
                workers_required=20,
            ),
            _make_healthy_row(
                machine_id="M-MID",
                temperature=91.0,
                vibration=8.5,
                maintenance_days_overdue=4,
                material_stock=200,
                material_required=500,
                defect_percentage=8.0,
                workers_available=12,
                workers_required=20,
            ),
        )
        cfg = RiskConfig()
        scores = calculate_risk_scores(df, config=cfg)

        score_cols = [
            "machine_condition_score",
            "maintenance_risk_score",
            "machine_risk_score",
            "inventory_risk_score",
            "quality_risk_score",
            "workforce_risk_score",
            "overall_risk_score",
        ]
        for col in score_cols:
            assert (scores[col] >= 0.0).all()
            assert (scores[col] <= 100.0).all()

        assert scores.loc[0, "overall_risk_score"] == 0.0
        assert scores.loc[1, "overall_risk_score"] == 100.0

        # Exact weighted linear combination check on row 2
        expected = round(
            cfg.machine_weight * scores.loc[2, "machine_condition_score"]
            + cfg.inventory_weight * scores.loc[2, "inventory_risk_score"]
            + cfg.quality_weight * scores.loc[2, "quality_risk_score"]
            + cfg.workforce_weight * scores.loc[2, "workforce_risk_score"]
            + cfg.maintenance_weight * scores.loc[2, "maintenance_risk_score"],
            2,
        )
        assert scores.loc[2, "overall_risk_score"] == pytest.approx(expected)

        with pytest.raises(ValueError):
            RiskConfig(machine_weight=0.5, inventory_weight=0.5, quality_weight=0.2)

    def test_12_severity_classification_bands(self) -> None:
        assert classify_severity(0.0) == "Low"
        assert classify_severity(29.0) == "Low"
        assert classify_severity(29.99) == "Low"
        assert classify_severity(30.0) == "Medium"
        assert classify_severity(59.99) == "Medium"
        assert classify_severity(60.0) == "High"
        assert classify_severity(79.99) == "High"
        assert classify_severity(80.0) == "Critical"
        assert classify_severity(100.0) == "Critical"

        custom_cfg = RiskConfig(low_max=19.99, medium_max=49.99, high_max=69.99)
        assert classify_severity(25.0, custom_cfg) == "Medium"
        assert classify_severity(70.0, custom_cfg) == "Critical"

    def test_13_alert_prioritization_and_deduplication(self) -> None:
        row_med = _make_healthy_row(machine_id="M-MED", defect_percentage=5.0)
        row_crit = _make_healthy_row(machine_id="M-CRIT", material_stock=0, material_required=500)
        row_high = _make_healthy_row(machine_id="M-HIGH", vibration=8.2)
        # Include duplicate machine_id row with higher temperature to verify deduplication keeps max risk
        row_dup_low = _make_healthy_row(machine_id="M-DUP", temperature=83.0)
        row_dup_high = _make_healthy_row(machine_id="M-DUP", temperature=109.0)

        df = _df_from_rows(row_med, row_crit, row_high, row_dup_low, row_dup_high)
        alerts = generate_alerts(df)

        assert len(alerts) > 0
        # Verify monotonic prioritization order: severity desc, risk_score desc, business_impact_score desc
        sort_keys = [
            (
                SEVERITY_ORDER[a["severity"]],
                a["risk_score"],
                a["business_impact_score"],
            )
            for a in alerts
        ]
        assert sort_keys == sorted(sort_keys, reverse=True)

        # Verify zero duplicate (machine_id, risk_category) alerts
        keys = [(a["machine_id"], a["risk_category"]) for a in alerts]
        assert len(keys) == len(set(keys))

    def test_14_empty_dataset_handled_cleanly(self) -> None:
        empty_df = pd.DataFrame(columns=list(REQUIRED_COLUMNS))
        assert detect_machine_risk(empty_df).empty
        assert detect_inventory_risk(empty_df).empty
        assert detect_quality_risk(empty_df).empty
        assert detect_workforce_risk(empty_df).empty
        assert calculate_risk_scores(empty_df).empty
        assert generate_alerts(empty_df) == []

    def test_15_incorrect_schema_raises_value_error(self) -> None:
        bad_df = _df_from_rows(_make_healthy_row()).drop(columns=["vibration", "material_stock"])
        for fn in (
            detect_machine_risk,
            detect_inventory_risk,
            detect_quality_risk,
            detect_workforce_risk,
            calculate_risk_scores,
            generate_alerts,
        ):
            with pytest.raises(ValueError, match="Missing required columns"):
                fn(bad_df)

    def test_sample_dataset_healthy_machines_not_given_critical_alerts(self) -> None:
        sample_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        scores = calculate_risk_scores(sample_df)
        alerts = generate_alerts(sample_df)

        # Healthy sample machines (M-103..M-113) must stay Low overall and never trigger High/Critical alerts
        healthy_ids = {f"M-{n}" for n in range(103, 114)}
        healthy_scores = scores[scores["machine_id"].isin(healthy_ids)]
        assert (healthy_scores["risk_severity"] == "Low").all()

        healthy_high_crit = [
            a
            for a in alerts
            if a["machine_id"] in healthy_ids and a["severity"] in ("High", "Critical")
        ]
        assert healthy_high_crit == []

        # High-risk multi-issue sample machines (M-102, M-130) must be flagged High/Critical
        crit_ids = {"M-102", "M-130"}
        crit_scores = scores[scores["machine_id"].isin(crit_ids)]
        assert crit_scores["risk_severity"].isin(["High", "Critical"]).all()
