"""Unit tests for modules/data_manager.py."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modules.data_manager import (
    DEFAULT_SAMPLE_DATA_PATH,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    ValidationConfig,
    check_data_quality,
    clean_factory_data,
    generate_sample_data,
    get_data_summary,
    load_factory_data,
    validate_factory_data,
)


def _make_valid_df(rows: int = 3) -> pd.DataFrame:
    """Create a small, schema-valid baseline DataFrame for targeted unit tests."""
    return generate_sample_data(num_machines=rows, seed=99)


class TestSampleDataGenerationAndCSV:
    """Tests for sample data generation and sample CSV integrity."""

    def test_generate_sample_data_minimum_records_and_columns(self) -> None:
        df = generate_sample_data()
        assert isinstance(df, pd.DataFrame)
        assert len(df) >= 25
        assert list(df.columns) == list(REQUIRED_COLUMNS)

    def test_generate_sample_data_covers_healthy_and_disruption_scenarios(self) -> None:
        df = generate_sample_data(num_machines=30, seed=42)
        quality = check_data_quality(df)
        assert quality["passed"] is True

        # Healthy + elevated temp + high vibration + overdue + material/workforce shortage + defects
        assert (df["maintenance_days_overdue"] == 0).any()
        assert (df["maintenance_days_overdue"] > 0).any()
        assert (df["temperature"] >= 90).any()
        assert (df["vibration"] >= 7.5).any()
        assert (df["material_stock"] < df["material_required"]).any()
        assert (df["workers_available"] < df["workers_required"]).any()
        assert (df["defect_percentage"] >= 6.0).any()

    def test_generate_sample_data_invalid_count_raises(self) -> None:
        with pytest.raises(ValueError):
            generate_sample_data(num_machines=0)
        with pytest.raises(ValueError):
            generate_sample_data(num_machines=-5)

    def test_sample_csv_exists_has_min_25_records_and_passes_quality(self) -> None:
        assert DEFAULT_SAMPLE_DATA_PATH.exists()
        df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        assert len(df) >= 25

        validation = validate_factory_data(df)
        assert validation["is_valid"] is True
        assert validation["missing_columns"] == []

        quality = check_data_quality(df)
        assert quality["passed"] is True
        assert quality["manual_review_count"] == 0


class TestCSVLoadingAndSchemaValidation:
    """Tests for CSV loading and schema column validation."""

    def test_load_factory_data_from_path_and_stream(self, tmp_path: Path) -> None:
        sample_df = _make_valid_df(5)
        csv_path = tmp_path / "factory.csv"
        sample_df.to_csv(csv_path, index=False)

        loaded_from_path = load_factory_data(csv_path)
        assert len(loaded_from_path) == 5
        assert list(loaded_from_path.columns) == list(REQUIRED_COLUMNS)

        csv_bytes = io.BytesIO(sample_df.to_csv(index=False).encode("utf-8"))
        csv_bytes.seek(5)  # Ensure loader resets seekable streams to start
        loaded_from_stream = load_factory_data(csv_bytes)
        assert len(loaded_from_stream) == 5
        assert list(loaded_from_stream.columns) == list(REQUIRED_COLUMNS)

    def test_load_factory_data_error_cases(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            load_factory_data(None)  # type: ignore[arg-type]

        with pytest.raises(FileNotFoundError):
            load_factory_data(tmp_path / "does_not_exist.csv")

        empty_file = tmp_path / "empty.csv"
        empty_file.write_text("", encoding="utf-8")
        with pytest.raises(ValueError):
            load_factory_data(empty_file)

    def test_validate_factory_data_detects_missing_columns(self) -> None:
        df = _make_valid_df(4).drop(columns=["vibration", "defect_percentage"])
        result = validate_factory_data(df)
        assert result["is_valid"] is False
        assert result["missing_columns"] == ["vibration", "defect_percentage"]
        assert result["errors"]

    def test_validate_factory_data_detects_empty_rows(self) -> None:
        df = _make_valid_df(2).iloc[0:0]
        result = validate_factory_data(df)
        assert result["is_valid"] is True
        assert result["is_empty"] is True
        assert any("0 rows" in w for w in result["warnings"])


class TestCleaningAndDataQuality:
    """Tests for data cleaning, missing values, duplicates, and validation rules."""

    def test_duplicate_row_and_duplicate_machine_id_handling(self) -> None:
        base = _make_valid_df(3)
        # Exact duplicate of row 0 + conflicting duplicate machine_id with more NaNs
        dup_exact = base.iloc[[0]].copy()
        dup_conflict = base.iloc[[1]].copy()
        dup_conflict.loc[:, "temperature"] = np.nan
        dirty = pd.concat([base, dup_exact, dup_conflict], ignore_index=True)

        quality = check_data_quality(dirty)
        assert quality["passed"] is False
        assert quality["exact_duplicate_count"] == 2
        assert "M-101" in quality["duplicate_machine_ids"]
        assert "M-102" in quality["duplicate_machine_ids"]

        cleaned, report = clean_factory_data(dirty, return_report=True)
        assert len(cleaned) == 3
        assert report["exact_duplicates_removed"] == 1
        assert report["duplicate_machine_ids_removed"] == {"M-102": 1}
        # Kept the non-missing M-102 temperature record rather than the degraded duplicate
        m102_temp = cleaned.loc[cleaned["machine_id"] == "M-102", "temperature"].iloc[0]
        assert pd.notna(m102_temp)

    def test_invalid_numeric_data_coerced_without_fabrication_and_flagged(self) -> None:
        df = _make_valid_df(4).astype(object)
        df.loc[0, "temperature"] = "HOT_ERR"
        df.loc[1, "vibration"] = "inf"
        df.loc[2, "workers_available"] = "twelve"
        df.loc[3, "production_output"] = "N/A"

        quality = check_data_quality(df)
        assert quality["passed"] is False
        assert "temperature" in quality["invalid_numeric_values"]
        assert "vibration" in quality["invalid_numeric_values"]
        assert "workers_available" in quality["invalid_numeric_values"]
        assert quality["missing_values_by_column"]["production_output"] == 1
        assert quality["manual_review_count"] == 4

        cleaned = clean_factory_data(df)
        for col in NUMERIC_COLUMNS:
            assert pd.api.types.is_numeric_dtype(cleaned[col])
        # Critical missing/invalid numeric fields must remain NaN, never fabricated
        assert pd.isna(cleaned.loc[0, "temperature"])
        assert pd.isna(cleaned.loc[1, "vibration"])
        assert pd.isna(cleaned.loc[2, "workers_available"])
        assert pd.isna(cleaned.loc[3, "production_output"])

    def test_missing_values_and_empty_machine_id_flagged_for_manual_review(self) -> None:
        df = _make_valid_df(3)
        df.loc[0, "machine_id"] = "   "
        df.loc[1, "temperature"] = np.nan
        df.loc[2, "production_line"] = ""

        quality = check_data_quality(df)
        assert quality["passed"] is False
        assert quality["invalid_machine_ids"] == [0]
        assert quality["missing_values_by_column"]["machine_id"] == 1
        assert quality["missing_values_by_column"]["temperature"] == 1
        assert quality["missing_values_by_column"]["production_line"] == 1
        assert quality["manual_review_count"] == 3

        cleaned = clean_factory_data(df)
        assert pd.isna(cleaned.loc[0, "machine_id"])
        assert pd.isna(cleaned.loc[1, "temperature"])
        assert pd.isna(cleaned.loc[2, "production_line"])

    def test_invalid_percentage_detection(self) -> None:
        df = _make_valid_df(3)
        df.loc[0, "defect_percentage"] = -0.5
        df.loc[1, "defect_percentage"] = 104.2

        quality = check_data_quality(df)
        assert quality["passed"] is False
        violations = quality["out_of_range_values"]["defect_percentage"]
        assert len(violations) == 2
        assert {v["machine_id"] for v in violations} == {"M-101", "M-102"}

    def test_negative_inventory_workforce_vibration_and_output_detection(self) -> None:
        df = _make_valid_df(4)
        df.loc[0, "material_stock"] = -50
        df.loc[1, "material_required"] = -10
        df.loc[2, "workers_available"] = -2
        df.loc[2, "vibration"] = -1.3
        df.loc[3, "production_output"] = -100
        df.loc[3, "production_target"] = -200
        df.loc[3, "maintenance_days_overdue"] = -1

        quality = check_data_quality(df)
        assert quality["passed"] is False
        for col in (
            "material_stock",
            "material_required",
            "workers_available",
            "vibration",
            "production_output",
            "production_target",
            "maintenance_days_overdue",
        ):
            assert col in quality["out_of_range_values"]

    def test_configurable_temperature_range_and_status_validation(self) -> None:
        df = _make_valid_df(3)
        df.loc[0, "temperature"] = 165.0
        df.loc[1, "machine_status"] = " running "
        df.loc[2, "machine_status"] = "Exploded"

        strict_cfg = ValidationConfig(temp_min=0.0, temp_max=150.0)
        quality = check_data_quality(df, config=strict_cfg)
        assert quality["passed"] is False
        assert "temperature" in quality["out_of_range_values"]
        assert len(quality["invalid_machine_statuses"]) == 1
        assert quality["invalid_machine_statuses"][0]["value"] == "Exploded"

        cleaned = clean_factory_data(df, config=strict_cfg)
        assert cleaned.loc[1, "machine_status"] == "Running"
        # Unsupported status must remain preserved for review, not silently rewritten
        assert cleaned.loc[2, "machine_status"] == "Exploded"

    def test_duplicate_dataframe_index_does_not_crash_quality_check(self) -> None:
        df = _make_valid_df(2)
        dup_index_df = pd.concat([df, df], ignore_index=False)
        quality = check_data_quality(dup_index_df)
        assert quality["exact_duplicate_count"] == 4
        assert quality["manual_review_count"] == 4


class TestDataSummary:
    """Tests for dataset summary generation."""

    def test_get_data_summary_returns_accurate_statistics(self) -> None:
        df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
        summary = get_data_summary(df)

        assert summary["total_records"] == len(df)
        assert summary["unique_machines"] == df["machine_id"].nunique()
        assert summary["missing_values_count"] == 0
        assert sum(summary["production_lines"].values()) == len(df)
        assert sum(summary["status_breakdown"].values()) == len(df)

        for col in NUMERIC_COLUMNS:
            stats = summary["numeric_summary"][col]
            assert stats["count"] == len(df)
            assert stats["min"] <= stats["median"] <= stats["max"]

        highlights = summary["operational_highlights"]
        assert highlights["total_production_output"] > 0
        assert highlights["total_production_target"] > 0
        assert highlights["machines_with_overdue_maintenance"] > 0
        assert highlights["machines_with_material_shortage"] > 0
        assert highlights["machines_with_workforce_shortage"] > 0

    def test_get_data_summary_raises_on_missing_columns(self) -> None:
        df = _make_valid_df(3).drop(columns=["temperature"])
        with pytest.raises(ValueError, match="Missing required columns"):
            get_data_summary(df)


class TestEndToEndAndEdgeCases:
    """Tests for messy CSV pipelines, configuration guards, and type safety."""

    def test_end_to_end_messy_csv_workflow(self, tmp_path: Path) -> None:
        messy_csv = tmp_path / "messy.csv"
        messy_csv.write_text(
            " machine_id , production_line , temperature , vibration , machine_status , "
            "maintenance_days_overdue , material_stock , material_required , "
            "defect_percentage , workers_available , workers_required , "
            "production_output , production_target \n"
            "M-201,Line-A,72.5,2.4,running,0,500,400,1.2,10,10,900,1000\n"
            "M-202,Line-B,bad_temp,3.1,Running,2,-15,300,115.0,8,10,400,800\n"
            "M-201,Line-A,72.5,2.4,running,0,500,400,1.2,10,10,900,1000\n",
            encoding="utf-8",
        )

        raw = load_factory_data(messy_csv)
        schema = validate_factory_data(raw)
        assert schema["is_valid"] is True

        quality = check_data_quality(raw)
        assert quality["passed"] is False
        assert "M-201" in quality["duplicate_machine_ids"]
        assert "temperature" in quality["invalid_numeric_values"]
        assert "material_stock" in quality["out_of_range_values"]
        assert "defect_percentage" in quality["out_of_range_values"]

        cleaned, report = clean_factory_data(raw, return_report=True)
        assert len(cleaned) == 2
        assert report["exact_duplicates_removed"] == 1
        assert cleaned.loc[0, "machine_status"] == "Running"
        assert pd.isna(cleaned.loc[1, "temperature"])

        summary = get_data_summary(cleaned)
        assert summary["total_records"] == 2
        assert summary["missing_values_count"] == 1

    def test_deduplicate_machine_ids_can_be_disabled(self) -> None:
        df = _make_valid_df(2)
        conflict = df.iloc[[0]].copy()
        conflict.loc[:, "temperature"] = 85.0
        combined = pd.concat([df, conflict], ignore_index=True)

        cfg = ValidationConfig(deduplicate_machine_ids=False)
        cleaned = clean_factory_data(combined, config=cfg)
        assert len(cleaned) == 3

    def test_validation_config_and_type_guards(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            ValidationConfig(temp_min=100.0, temp_max=50.0)
        with pytest.raises(ValueError):
            ValidationConfig(supported_statuses=())

        with pytest.raises(TypeError):
            validate_factory_data([{"machine_id": "M-101"}])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            clean_factory_data("not_a_df")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            load_factory_data(tmp_path)  # Directory path instead of CSV file

