"""What-If Operational Outage Simulator for FactoryGuard AI (Step 3).

Models the hypothetical production capacity and target-gap impact if a selected
machine becomes unavailable, strictly distinguishing hypothetical estimates from
actual realized production losses and never inventing unrepresented backup capacity.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from modules.data_manager import (
    _clean_string_series,
    _coerce_numeric_series,
    _ensure_dataframe,
    validate_factory_data,
)

SIMULATION_DISCLAIMER = (
    "Hypothetical What-If Estimate: reflects modeled capacity impact if the selected "
    "machine became unavailable under current conditions, not an actual realized production loss."
)


def simulate_machine_outage(
    df: pd.DataFrame,
    machine_id: str,
) -> Dict[str, Any]:
    """Simulate a single machine becoming unavailable and quantify capacity impact.

    Args:
        df: Factory telemetry DataFrame conforming to the FactoryGuard AI schema.
        machine_id: Identifier of the machine whose outage is simulated.

    Returns:
        Structured dictionary containing factory-wide and line-level before/after
        production totals, target gaps, affected lines, explicit assumptions,
        and data completeness flags.

    Raises:
        TypeError: If df is not a DataFrame or machine_id is not a string.
        ValueError: If schema is invalid, machine_id is blank, or machine_id is absent.
    """
    _ensure_dataframe(df)
    if not isinstance(machine_id, str):
        raise TypeError(f"machine_id must be a string, got {type(machine_id).__name__}.")

    target_id = machine_id.strip()
    if not target_id:
        raise ValueError("machine_id cannot be empty.")

    schema = validate_factory_data(df)
    if not schema["is_valid"]:
        raise ValueError("; ".join(schema["errors"]))

    if df.empty:
        raise ValueError(f"Cannot simulate outage: dataset is empty (machine '{target_id}' not found).")

    working = df.reset_index(drop=True).copy()
    working.columns = [str(c).strip() for c in working.columns]

    working["machine_id"] = _clean_string_series(working["machine_id"])
    working["production_line"] = _clean_string_series(working["production_line"])
    working["machine_status"] = _clean_string_series(working["machine_status"])

    out_series, out_invalid = _coerce_numeric_series(working["production_output"])
    tgt_series, tgt_invalid = _coerce_numeric_series(working["production_target"])
    working["production_output"] = out_series
    working["production_target"] = tgt_series

    matching_indices = working.index[working["machine_id"] == target_id].tolist()
    if not matching_indices:
        raise ValueError(f"Machine '{target_id}' was not found in the factory dataset.")

    data_quality_notes: List[str] = []
    if len(matching_indices) > 1:
        data_quality_notes.append(
            f"Multiple rows found for machine_id '{target_id}'; simulation uses the first matching record."
        )

    target_pos = matching_indices[0]
    target_row = working.iloc[target_pos]
    target_line = (
        str(target_row["production_line"])
        if pd.notna(target_row["production_line"])
        else "Unknown"
    )
    target_status = (
        str(target_row["machine_status"])
        if pd.notna(target_row["machine_status"])
        else "Unknown"
    )

    target_out_missing = bool(out_invalid.iloc[target_pos]) or pd.isna(target_row["production_output"]) or float(target_row["production_output"]) < 0
    target_tgt_missing = bool(tgt_invalid.iloc[target_pos]) or pd.isna(target_row["production_target"]) or float(target_row["production_target"]) < 0

    other_missing_out = int(((out_invalid | working["production_output"].isna() | (working["production_output"] < 0)).drop(index=target_pos)).sum())
    other_missing_tgt = int(((tgt_invalid | working["production_target"].isna() | (working["production_target"] < 0)).drop(index=target_pos)).sum())

    if other_missing_out > 0 or other_missing_tgt > 0:
        data_quality_notes.append(
            f"Other fleet records have missing/invalid production metrics "
            f"(output: {other_missing_out}, target: {other_missing_tgt}); factory totals reflect valid records only."
        )

    valid_out_mask = (~out_invalid) & working["production_output"].notna() & (working["production_output"] >= 0)
    valid_tgt_mask = (~tgt_invalid) & working["production_target"].notna() & (working["production_target"] >= 0)

    factory_output_before: Optional[float] = (
        round(float(working.loc[valid_out_mask, "production_output"].sum()), 2)
        if valid_out_mask.any()
        else None
    )
    factory_target: Optional[float] = (
        round(float(working.loc[valid_tgt_mask, "production_target"].sum()), 2)
        if valid_tgt_mask.any()
        else None
    )

    assumptions: List[str] = [
        f"Assumes machine {target_id} becomes 100% unavailable (hypothetical output drops to 0).",
        "Does not invent replacement machines, overtime, or unrepresented backup capacity.",
        "Assumes remaining machines keep their currently observed output without cascading line starvation.",
        "Distinguishes hypothetical outage impact from actual realized production losses.",
    ]

    if target_out_missing:
        data_quality_notes.append(
            f"Machine '{target_id}' is missing a valid production_output; outage capacity loss cannot be reliably quantified."
        )
        line_mask = working["production_line"].fillna("Unknown") == target_line
        line_out_valid = working.loc[line_mask & valid_out_mask, "production_output"]
        line_tgt_valid = working.loc[line_mask & valid_tgt_mask, "production_target"]
        line_out_sum = round(float(line_out_valid.sum()), 2) if not line_out_valid.empty else None
        line_tgt_sum = round(float(line_tgt_valid.sum()), 2) if not line_tgt_valid.empty else None

        return {
            "machine_id": target_id,
            "production_line": target_line,
            "current_machine_status": target_status,
            "is_hypothetical": True,
            "simulation_disclaimer": SIMULATION_DISCLAIMER,
            "data_completeness": "insufficient",
            "quantifiable": False,
            "affected_production_lines": [target_line],
            "machine_output_before": None,
            "machine_output_after": 0.0,
            "machine_target": None if target_tgt_missing else round(float(target_row["production_target"]), 2),
            "production_output_before": factory_output_before,
            "production_output_after": None,
            "production_target_total": factory_target,
            "capacity_affected": None,
            "capacity_affected_pct": None,
            "production_target_gap_before": (
                round(factory_target - factory_output_before, 2)
                if factory_target is not None and factory_output_before is not None
                else None
            ),
            "production_target_gap_after": None,
            "additional_target_gap": None,
            "line_impact": {
                "production_line": target_line,
                "machines_on_line": int(line_mask.sum()),
                "line_output_before": line_out_sum,
                "line_output_after": None,
                "line_target": line_tgt_sum,
                "line_gap_before": (
                    round(line_tgt_sum - line_out_sum, 2)
                    if line_tgt_sum is not None and line_out_sum is not None
                    else None
                ),
                "line_gap_after": None,
                "line_capacity_affected_pct": None,
            },
            "assumptions": assumptions,
            "data_quality_notes": data_quality_notes,
        }

    machine_out = round(float(target_row["production_output"]), 2)
    machine_tgt: Optional[float] = (
        None if target_tgt_missing else round(float(target_row["production_target"]), 2)
    )
    if target_tgt_missing:
        data_quality_notes.append(
            f"Machine '{target_id}' is missing a valid production_target; factory target excludes this machine."
        )

    if machine_out == 0.0:
        assumptions.append(
            f"Note: Machine {target_id} currently has 0 observed production output (status: {target_status}), so an outage removes 0 additional units."
        )

    assert factory_output_before is not None
    factory_output_after = round(max(0.0, factory_output_before - machine_out), 2)
    capacity_affected = machine_out
    capacity_affected_pct = (
        round((capacity_affected / factory_output_before) * 100.0, 2)
        if factory_output_before > 0
        else 0.0
    )

    gap_before = (
        round(factory_target - factory_output_before, 2)
        if factory_target is not None
        else None
    )
    gap_after = (
        round(factory_target - factory_output_after, 2)
        if factory_target is not None
        else None
    )
    additional_gap = (
        round(gap_after - gap_before, 2)
        if gap_before is not None and gap_after is not None
        else machine_out
    )

    # Line-level capacity impact
    line_mask = working["production_line"].fillna("Unknown") == target_line
    line_valid_out = working.loc[line_mask & valid_out_mask, "production_output"]
    line_valid_tgt = working.loc[line_mask & valid_tgt_mask, "production_target"]

    line_output_before = round(float(line_valid_out.sum()), 2)
    line_output_after = round(max(0.0, line_output_before - machine_out), 2)
    line_target = round(float(line_valid_tgt.sum()), 2) if not line_valid_tgt.empty else None
    line_cap_pct = (
        round((machine_out / line_output_before) * 100.0, 2)
        if line_output_before > 0
        else 0.0
    )

    completeness = (
        "partial"
        if (target_tgt_missing or other_missing_out > 0 or other_missing_tgt > 0)
        else "complete"
    )

    return {
        "machine_id": target_id,
        "production_line": target_line,
        "current_machine_status": target_status,
        "is_hypothetical": True,
        "simulation_disclaimer": SIMULATION_DISCLAIMER,
        "data_completeness": completeness,
        "quantifiable": True,
        "affected_production_lines": [target_line],
        "machine_output_before": machine_out,
        "machine_output_after": 0.0,
        "machine_target": machine_tgt,
        "production_output_before": factory_output_before,
        "production_output_after": factory_output_after,
        "production_target_total": factory_target,
        "capacity_affected": capacity_affected,
        "capacity_affected_pct": capacity_affected_pct,
        "production_target_gap_before": gap_before,
        "production_target_gap_after": gap_after,
        "additional_target_gap": additional_gap,
        "line_impact": {
            "production_line": target_line,
            "machines_on_line": int(line_mask.sum()),
            "line_output_before": line_output_before,
            "line_output_after": line_output_after,
            "line_target": line_target,
            "line_gap_before": round(line_target - line_output_before, 2) if line_target is not None else None,
            "line_gap_after": round(line_target - line_output_after, 2) if line_target is not None else None,
            "line_capacity_affected_pct": line_cap_pct,
        },
        "assumptions": assumptions,
        "data_quality_notes": data_quality_notes,
    }
