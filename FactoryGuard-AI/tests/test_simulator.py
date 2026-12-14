"""Unit and integration tests for modules/simulator.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.data_manager import DEFAULT_SAMPLE_DATA_PATH, REQUIRED_COLUMNS, load_factory_data
from modules.simulator import simulate_machine_outage


def _build_fleet_df() -> pd.DataFrame:
    """Build a small multi-line factory DataFrame for exact simulation verification."""
    rows = [
        {
            "machine_id": "M-1",
            "production_line": "Line-A",
            "temperature": 70.0,
            "vibration": 2.5,
            "machine_status": "Running",
            "maintenance_days_overdue": 0,
            "material_stock": 800,
            "material_required": 500,
            "defect_percentage": 1.2,
            "workers_available": 10,
            "workers_required": 10,
            "production_output": 400,
            "production_target": 500,
        },
        {
            "machine_id": "M-2",
            "production_line": "Line-A",
            "temperature": 72.0,
            "vibration": 2.8,
            "machine_status": "Running",
            "maintenance_days_overdue": 0,
            "material_stock": 800,
            "material_required": 500,
            "defect_percentage": 1.0,
            "workers_available": 10,
            "workers_required": 10,
            "production_output": 600,
            "production_target": 600,
        },
        {
            "machine_id": "M-3",
            "production_line": "Line-B",
            "temperature": 68.0,
            "vibration": 2.0,
            "machine_status": "Running",
            "maintenance_days_overdue": 0,
            "material_stock": 900,
            "material_required": 500,
            "defect_percentage": 0.9,
            "workers_available": 12,
            "workers_required": 12,
            "production_output": 1000,
            "production_target": 1000,
        },
    ]
    return pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))


class TestWhatIfMachineOutageSimulator:
    """Tests 12-15 & 18 for simulate_machine_outage."""

    def test_12_what_if_machine_outage_basic_and_assumptions(self) -> None:
        df = _build_fleet_df()
        original = df.copy(deep=True)
        sim = simulate_machine_outage(df, "M-1")

        pd.testing.assert_frame_equal(df, original)
        assert sim["machine_id"] == "M-1"
        assert sim["production_line"] == "Line-A"
        assert sim["is_hypothetical"] is True
        assert sim["quantifiable"] is True
        assert sim["data_completeness"] == "complete"
        assert sim["affected_production_lines"] == ["Line-A"]
        assert "hypothetical" in sim["simulation_disclaimer"].lower()
        assert any("backup capacity" in a.lower() for a in sim["assumptions"])

    def test_13_unknown_machine_id_and_invalid_inputs_raise(self) -> None:
        df = _build_fleet_df()

        with pytest.raises(ValueError, match="not found"):
            simulate_machine_outage(df, "M-DOES-NOT-EXIST")

        with pytest.raises(ValueError, match="cannot be empty"):
            simulate_machine_outage(df, "   ")

        with pytest.raises(TypeError):
            simulate_machine_outage(df, 101)  # type: ignore[arg-type]

        empty_df = df.iloc[0:0]
        with pytest.raises(ValueError, match="empty"):
            simulate_machine_outage(empty_df, "M-1")

        bad_schema_df = df.drop(columns=["production_output"])
        with pytest.raises(ValueError, match="Missing required columns"):
            simulate_machine_outage(bad_schema_df, "M-1")

    def test_14_production_impact_calculations_exact_math(self) -> None:
        df = _build_fleet_df()
        # Total before: 400 + 600 + 1000 = 2000; total target = 2100
        # Outage on M-1 (400 on Line-A): after = 1600; capacity affected = 400 (20.0%)
        sim = simulate_machine_outage(df, "M-1")

        assert sim["machine_output_before"] == 400.0
        assert sim["machine_output_after"] == 0.0
        assert sim["production_output_before"] == 2000.0
        assert sim["production_output_after"] == 1600.0
        assert sim["production_target_total"] == 2100.0
        assert sim["capacity_affected"] == 400.0
        assert sim["capacity_affected_pct"] == 20.0
        assert sim["production_target_gap_before"] == 100.0
        assert sim["production_target_gap_after"] == 500.0
        assert sim["additional_target_gap"] == 400.0

        line_info = sim["line_impact"]
        assert line_info["production_line"] == "Line-A"
        assert line_info["machines_on_line"] == 2
        assert line_info["line_output_before"] == 1000.0
        assert line_info["line_output_after"] == 600.0
        assert line_info["line_target"] == 1100.0
        assert line_info["line_gap_before"] == 100.0
        assert line_info["line_gap_after"] == 500.0
        assert line_info["line_capacity_affected_pct"] == 40.0

    def test_15_missing_production_data_is_not_fabricated(self) -> None:
        df = _build_fleet_df()
        df.loc[0, "production_output"] = np.nan

        sim = simulate_machine_outage(df, "M-1")
        assert sim["quantifiable"] is False
        assert sim["data_completeness"] == "insufficient"
        assert sim["capacity_affected"] is None
        assert sim["production_output_after"] is None
        assert sim["production_target_gap_after"] is None
        assert any("cannot be reliably quantified" in n.lower() for n in sim["data_quality_notes"])

    def test_sample_dataset_simulation_consistency(self) -> None:
        sample_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        sim = simulate_machine_outage(sample_df, "M-101")
        assert sim["quantifiable"] is True
        assert sim["machine_output_before"] == 950.0
        assert sim["production_output_before"] == 22840.0
        assert sim["production_output_after"] == 21890.0
        assert sim["production_target_total"] == 28160.0
        assert sim["additional_target_gap"] == 950.0
