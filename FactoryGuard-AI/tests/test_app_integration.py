"""Integration and Streamlit AppTest smoke tests for app.py (Step 4)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import (
    NAV_PAGES,
    compute_dataset_fingerprint,
    compute_executive_metrics,
    filter_alerts,
    filter_risk_scores,
    run_integrated_pipeline,
)
from modules.data_manager import DEFAULT_SAMPLE_DATA_PATH, REQUIRED_COLUMNS, load_factory_data
from modules.simulator import simulate_machine_outage


class TestPipelineIntegration:
    """Tests integrating Steps 1, 2, and 3 via app.py helpers."""

    def test_sample_dataset_end_to_end_pipeline_and_kpis(self) -> None:
        raw_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        result = run_integrated_pipeline(raw_df)

        assert result["schema_valid"] is True
        assert result["quality_report"]["passed"] is True
        assert len(result["cleaned_df"]) == 30
        assert len(result["risk_scores"]) == 30
        assert len(result["alerts"]) > 0
        assert len(result["insights"]) == len(result["alerts"])

        kpis = compute_executive_metrics(
            result["summary"], result["risk_scores"], result["alerts"]
        )
        assert kpis["total_machines"] == 30
        assert kpis["healthy_machines"] + kpis["machines_requiring_attention"] == 30
        assert kpis["critical_alerts"] == sum(
            1 for a in result["alerts"] if a["severity"] == "Critical"
        )
        assert kpis["total_production_output"] == 22840.0
        assert kpis["total_production_target"] == 28160.0
        assert kpis["target_attainment_pct"] == pytest.approx(81.11)

    def test_custom_csv_upload_path_with_dirty_and_missing_values(self) -> None:
        csv_text = (
            "machine_id,production_line,temperature,vibration,machine_status,"
            "maintenance_days_overdue,material_stock,material_required,"
            "defect_percentage,workers_available,workers_required,"
            "production_output,production_target\n"
            "M-501,Line-X,70.0,2.0,running,0,900,500,1.0,10,10,800,1000\n"
            "M-502,Line-Y,bad_temp,9.0,Running,5,100,500,9.5,4,10,,1000\n"
        )
        uploaded_stream = io.BytesIO(csv_text.encode("utf-8"))
        uploaded_stream.name = "custom_upload.csv"

        raw_df = load_factory_data(uploaded_stream)
        result = run_integrated_pipeline(raw_df)

        assert result["schema_valid"] is True
        assert result["quality_report"]["passed"] is False
        assert len(result["cleaned_df"]) == 2
        assert result["cleaned_df"].loc[0, "machine_status"] == "Running"
        assert pd.isna(result["cleaned_df"].loc[1, "temperature"])
        assert pd.isna(result["cleaned_df"].loc[1, "production_output"])

        # Simulator handles missing production_output gracefully
        sim = simulate_machine_outage(result["cleaned_df"], "M-502")
        assert sim["quantifiable"] is False
        assert sim["data_completeness"] == "insufficient"

    def test_empty_dataset_pipeline_and_metrics(self) -> None:
        empty_df = pd.DataFrame(columns=list(REQUIRED_COLUMNS))
        result = run_integrated_pipeline(empty_df)

        assert result["schema_valid"] is True
        assert result["cleaned_df"].empty
        assert result["risk_scores"].empty
        assert result["alerts"] == []
        assert result["insights"] == []

        kpis = compute_executive_metrics(
            result["summary"], result["risk_scores"], result["alerts"]
        )
        assert kpis["total_machines"] == 0
        assert kpis["healthy_machines"] == 0
        assert kpis["target_attainment_pct"] is None

    def test_invalid_schema_and_invalid_csv_handling(self) -> None:
        bad_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH).drop(columns=["vibration"])
        result = run_integrated_pipeline(bad_df)

        assert result["schema_valid"] is False
        assert "vibration" in result["schema_validation"]["missing_columns"]
        assert result["alerts"] == []
        assert result["insights"] == []

        with pytest.raises(ValueError, match="empty"):
            load_factory_data(io.BytesIO(b""))

    def test_filter_alerts_and_filter_risk_scores(self) -> None:
        raw_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        result = run_integrated_pipeline(raw_df)
        alerts = result["alerts"]
        scores = result["risk_scores"]

        filtered_alerts = filter_alerts(
            alerts,
            production_lines=["Line-B"],
            severities=["Critical"],
            risk_categories=["Quality"],
        )
        assert len(filtered_alerts) >= 1
        assert all(
            a["production_line"] == "Line-B"
            and a["severity"] == "Critical"
            and a["risk_category"] == "Quality"
            for a in filtered_alerts
        )

        filtered_scores = filter_risk_scores(
            scores,
            production_lines=["Line-C"],
            machine_ids=["M-103"],
        )
        assert len(filtered_scores) == 1
        assert filtered_scores.iloc[0]["machine_id"] == "M-103"

    def test_dataset_fingerprint_changes_on_content_update(self) -> None:
        df1 = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        df2 = df1.copy()
        df2.loc[0, "temperature"] = 99.9
        assert compute_dataset_fingerprint(df1) != compute_dataset_fingerprint(df2)


class TestStreamlitAppSmoke:
    """End-to-end Streamlit AppTest smoke tests across all dashboard views."""

    def test_app_startup_and_all_navigation_pages(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(app_path, default_timeout=20).run()
        assert not at.exception
        assert len(at.metric) == 8  # Executive Overview displays 8 KPI metrics

        # Capture sidebar alert summary and confirm reruns do not duplicate alerts
        initial_captions = [c.value for c in at.sidebar.caption]

        # Navigate across every page and verify clean rendering without exceptions
        for page in NAV_PAGES:
            at.radio[0].set_value(page).run()
            assert not at.exception, f"Exception on page '{page}': {at.exception}"
            assert [c.value for c in at.sidebar.caption] == initial_captions

        # Verify What-If Simulator page renders quantifiable metrics for a selected machine
        at.radio[0].set_value("What-If Simulator").run()
        assert not at.exception
        assert len(at.metric) == 8
        at.selectbox[0].set_value("M-102").run()
        assert not at.exception

        # Verify Risk Monitoring filters do not crash
        at.radio[0].set_value("Risk Monitoring").run()
        assert not at.exception
        at.multiselect[2].set_value(["Critical"]).run()
        assert not at.exception

        # Verify AI Decision Support renders insights cleanly
        at.radio[0].set_value("AI Decision Support").run()
        assert not at.exception
        assert len(at.metric) == 4

        # Verify invalid temperature validation guard reports error gracefully
        at.sidebar.number_input[0].set_value(250.0).run()
        assert not at.exception
        assert len(at.error) >= 1
