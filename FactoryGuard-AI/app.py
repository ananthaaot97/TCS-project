"""FactoryGuard AI - Step 4: Integrated Manufacturing Disruption Dashboard.

Integrates Step 1 (Data Management), Step 2 (Risk Intelligence Engine), and
Step 3 (AI Decision Support & What-If Simulator) into an interactive Streamlit
operations dashboard without altering underlying business logic or CSV schemas.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import altair as alt
import pandas as pd
import streamlit as st

from modules.ai_insights import LLMConfig, generate_ai_insights
from modules.data_manager import (
    DEFAULT_SAMPLE_DATA_PATH,
    ValidationConfig,
    check_data_quality,
    clean_factory_data,
    get_data_summary,
    load_factory_data,
    validate_factory_data,
)
from modules.risk_engine import (
    RiskConfig,
    SEVERITY_ORDER,
    calculate_risk_scores,
    generate_alerts,
)
from modules.simulator import simulate_machine_outage

SEVERITY_COLORS: Dict[str, str] = {
    "Low": "#1f8b4c",
    "Medium": "#d97706",
    "High": "#ea580c",
    "Critical": "#dc2626",
}

SEVERITY_ORDER_LIST: List[str] = ["Low", "Medium", "High", "Critical"]

NAV_PAGES: Tuple[str, ...] = (
    "Executive Overview",
    "Risk Monitoring",
    "AI Decision Support",
    "What-If Simulator",
    "Data Management",
)


def compute_dataset_fingerprint(df: pd.DataFrame) -> str:
    """Create a deterministic content hash for safe, non-stale Streamlit caching."""
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def run_integrated_pipeline(
    raw_df: pd.DataFrame,
    validation_config: Optional[ValidationConfig] = None,
    risk_config: Optional[RiskConfig] = None,
) -> Dict[str, Any]:
    """Execute the end-to-end Step 1 -> Step 2 -> Step 3 pipeline on a loaded DataFrame."""
    val_cfg = validation_config or ValidationConfig()
    r_cfg = risk_config or RiskConfig()

    schema_validation = validate_factory_data(raw_df)
    if not schema_validation["is_valid"]:
        return {
            "schema_valid": False,
            "schema_validation": schema_validation,
            "quality_report": None,
            "cleaned_df": raw_df.copy(),
            "cleaning_report": None,
            "summary": None,
            "risk_scores": pd.DataFrame(),
            "alerts": [],
            "insights": [],
        }

    quality_report = check_data_quality(raw_df, config=val_cfg)
    cleaned_df, cleaning_report = clean_factory_data(
        raw_df, config=val_cfg, return_report=True
    )
    summary = get_data_summary(cleaned_df)
    risk_scores = calculate_risk_scores(cleaned_df, config=r_cfg)
    alerts = generate_alerts(cleaned_df, config=r_cfg)
    insights = generate_ai_insights(alerts, machine_data=cleaned_df)

    return {
        "schema_valid": True,
        "schema_validation": schema_validation,
        "quality_report": quality_report,
        "cleaned_df": cleaned_df,
        "cleaning_report": cleaning_report,
        "summary": summary,
        "risk_scores": risk_scores,
        "alerts": alerts,
        "insights": insights,
    }


@st.cache_data(show_spinner=False)
def _cached_pipeline(
    _raw_df: pd.DataFrame,
    fingerprint: str,
    temp_min: float,
    temp_max: float,
) -> Dict[str, Any]:
    """Safely cache deterministic pipeline outputs keyed by dataset hash and thresholds."""
    _ = fingerprint  # Used explicitly by Streamlit cache key
    val_cfg = ValidationConfig(temp_min=temp_min, temp_max=temp_max)
    risk_cfg = RiskConfig(temp_min_plausible=temp_min, temp_max_plausible=temp_max)
    return run_integrated_pipeline(
        _raw_df, validation_config=val_cfg, risk_config=risk_cfg
    )


def compute_executive_metrics(
    summary: Dict[str, Any],
    risk_scores: pd.DataFrame,
    alerts: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute factory-wide executive KPIs strictly from live pipeline results."""
    total_machines = int(len(risk_scores))
    if total_machines == 0:
        return {
            "total_machines": 0,
            "healthy_machines": 0,
            "machines_requiring_attention": 0,
            "critical_alerts": 0,
            "average_risk_score": 0.0,
            "total_production_output": 0.0,
            "total_production_target": 0.0,
            "target_attainment_pct": None,
        }

    alerted_machines = {str(a["machine_id"]) for a in alerts}
    attention_mask = risk_scores["machine_id"].astype(str).isin(alerted_machines) | (
        risk_scores["data_quality_warning"].astype(bool)
    )
    machines_requiring_attention = int(attention_mask.sum())
    healthy_machines = int(total_machines - machines_requiring_attention)
    critical_alerts = sum(1 for a in alerts if a.get("severity") == "Critical")
    avg_risk_score = round(float(risk_scores["overall_risk_score"].mean()), 2)

    highlights = summary.get("operational_highlights", {})
    return {
        "total_machines": total_machines,
        "healthy_machines": healthy_machines,
        "machines_requiring_attention": machines_requiring_attention,
        "critical_alerts": critical_alerts,
        "average_risk_score": avg_risk_score,
        "total_production_output": float(highlights.get("total_production_output", 0.0)),
        "total_production_target": float(highlights.get("total_production_target", 0.0)),
        "target_attainment_pct": highlights.get("overall_target_attainment_pct"),
    }


def filter_alerts(
    alerts: Sequence[Dict[str, Any]],
    production_lines: Optional[Sequence[str]] = None,
    machine_ids: Optional[Sequence[str]] = None,
    severities: Optional[Sequence[str]] = None,
    risk_categories: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Filter prioritized alerts by production line, machine ID, severity, and category."""
    line_set = set(production_lines) if production_lines else None
    machine_set = set(machine_ids) if machine_ids else None
    sev_set = set(severities) if severities else None
    cat_set = set(risk_categories) if risk_categories else None

    filtered: List[Dict[str, Any]] = []
    for alert in alerts:
        if line_set is not None and alert.get("production_line") not in line_set:
            continue
        if machine_set is not None and alert.get("machine_id") not in machine_set:
            continue
        if sev_set is not None and alert.get("severity") not in sev_set:
            continue
        if cat_set is not None and alert.get("risk_category") not in cat_set:
            continue
        filtered.append(alert)
    return filtered


def filter_risk_scores(
    risk_scores: pd.DataFrame,
    production_lines: Optional[Sequence[str]] = None,
    machine_ids: Optional[Sequence[str]] = None,
    severities: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Filter machine-level risk score table cleanly without mutating the source frame."""
    if risk_scores.empty:
        return risk_scores.copy()

    mask = pd.Series(True, index=risk_scores.index)
    if production_lines:
        mask &= risk_scores["production_line"].isin(production_lines)
    if machine_ids:
        mask &= risk_scores["machine_id"].isin(machine_ids)
    if severities:
        mask &= risk_scores["risk_severity"].isin(severities)
    return risk_scores.loc[mask].copy()


def _inject_industrial_styles() -> None:
    """Apply clean, understated industrial styling for readability."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(15, 23, 42, 0.04);
            border: 1px solid rgba(100, 116, 139, 0.22);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
        }
        .fg-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            color: #ffffff;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _severity_badge_html(severity: str) -> str:
    """Render an inline colored severity pill."""
    color = SEVERITY_COLORS.get(severity, "#475569")
    return f'<span class="fg-badge" style="background-color:{color};">{severity}</span>'


def _render_executive_overview(
    cleaned_df: pd.DataFrame,
    summary: Dict[str, Any],
    risk_scores: pd.DataFrame,
    alerts: List[Dict[str, Any]],
) -> None:
    """Render Phase 4: Executive Overview KPIs and analytical charts."""
    st.subheader("Executive Overview")
    st.caption(
        "Real-time operational snapshot combining verified telemetry, disruption risk scores, and production target tracking."
    )

    if cleaned_df.empty or risk_scores.empty:
        st.warning("No machine records are available to display executive metrics.")
        return

    kpis = compute_executive_metrics(summary, risk_scores, alerts)
    attainment = (
        f"{kpis['target_attainment_pct']:.1f}%"
        if kpis["target_attainment_pct"] is not None
        else "N/A"
    )

    row1 = st.columns(4)
    row1[0].metric("Total Machines", kpis["total_machines"])
    row1[1].metric("Healthy Machines", kpis["healthy_machines"])
    row1[2].metric("Machines Requiring Attention", kpis["machines_requiring_attention"])
    row1[3].metric("Critical Alerts", kpis["critical_alerts"])

    row2 = st.columns(4)
    row2[0].metric("Avg Factory Risk Score", f"{kpis['average_risk_score']:.1f} / 100")
    row2[1].metric("Total Production Output", f"{kpis['total_production_output']:,.0f}")
    row2[2].metric("Total Production Target", f"{kpis['total_production_target']:,.0f}")
    row2[3].metric("Target Attainment", attainment)

    st.divider()
    chart_row1 = st.columns(2)

    with chart_row1[0]:
        st.markdown("**Machine Severity Distribution**")
        sev_counts = (
            risk_scores["risk_severity"]
            .value_counts()
            .reindex(SEVERITY_ORDER_LIST, fill_value=0)
            .reset_index()
        )
        sev_counts.columns = ["Severity", "Machines"]
        sev_chart = (
            alt.Chart(sev_counts)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Severity:N", sort=SEVERITY_ORDER_LIST, title="Risk Severity Band"),
                y=alt.Y("Machines:Q", title="Machine Count"),
                color=alt.Color(
                    "Severity:N",
                    scale=alt.Scale(
                        domain=SEVERITY_ORDER_LIST,
                        range=[SEVERITY_COLORS[s] for s in SEVERITY_ORDER_LIST],
                    ),
                    legend=None,
                ),
                tooltip=["Severity", "Machines"],
            )
            .properties(height=280)
        )
        st.altair_chart(sev_chart, width="stretch")

    with chart_row1[1]:
        st.markdown("**Risk Category Distribution (Active Alerts)**")
        if alerts:
            cat_df = (
                pd.DataFrame(alerts)["risk_category"]
                .value_counts()
                .reset_index()
            )
            cat_df.columns = ["Risk Category", "Alerts"]
            cat_chart = (
                alt.Chart(cat_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2563eb")
                .encode(
                    x=alt.X("Alerts:Q", title="Alert Count"),
                    y=alt.Y("Risk Category:N", sort="-x", title="Category"),
                    tooltip=["Risk Category", "Alerts"],
                )
                .properties(height=280)
            )
            st.altair_chart(cat_chart, width="stretch")
        else:
            st.info("No active operational or data quality alerts detected.")

    chart_row2 = st.columns(2)

    with chart_row2[0]:
        st.markdown("**Production Output vs. Target by Line**")
        prod_line_df = (
            cleaned_df.groupby("production_line", dropna=False)[
                ["production_output", "production_target"]
            ]
            .sum(min_count=1)
            .reset_index()
        )
        prod_line_df["production_line"] = prod_line_df["production_line"].fillna("Unknown")
        melted_prod = prod_line_df.melt(
            id_vars="production_line",
            value_vars=["production_output", "production_target"],
            var_name="Metric",
            value_name="Units",
        ).dropna(subset=["Units"])
        melted_prod["Metric"] = melted_prod["Metric"].replace(
            {
                "production_output": "Actual Output",
                "production_target": "Target",
            }
        )
        if not melted_prod.empty:
            prod_chart = (
                alt.Chart(melted_prod)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("production_line:N", title="Production Line"),
                    xOffset="Metric:N",
                    y=alt.Y("Units:Q", title="Units"),
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(
                            domain=["Actual Output", "Target"],
                            range=["#0284c7", "#94a3b8"],
                        ),
                    ),
                    tooltip=["production_line", "Metric", "Units"],
                )
                .properties(height=280)
            )
            st.altair_chart(prod_chart, width="stretch")
        else:
            st.info("Production output and target values are unavailable.")

    with chart_row2[1]:
        st.markdown("**Production-Line Risk Comparison**")
        line_risk_df = (
            risk_scores.groupby("production_line", dropna=False)["overall_risk_score"]
            .agg(["mean", "max"])
            .reset_index()
        )
        line_risk_df.columns = ["Production Line", "Average Risk", "Peak Machine Risk"]
        melted_risk = line_risk_df.melt(
            id_vars="Production Line",
            value_vars=["Average Risk", "Peak Machine Risk"],
            var_name="Measure",
            value_name="Score",
        )
        melted_risk["Score"] = melted_risk["Score"].round(2)
        line_risk_chart = (
            alt.Chart(melted_risk)
            .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
            .encode(
                x=alt.X("Production Line:N", title="Production Line"),
                xOffset="Measure:N",
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 100]), title="Risk Score (0-100)"),
                color=alt.Color(
                    "Measure:N",
                    scale=alt.Scale(
                        domain=["Average Risk", "Peak Machine Risk"],
                        range=["#f59e0b", "#dc2626"],
                    ),
                ),
                tooltip=["Production Line", "Measure", "Score"],
            )
            .properties(height=280)
        )
        st.altair_chart(line_risk_chart, width="stretch")


def _render_risk_monitoring(
    risk_scores: pd.DataFrame,
    alerts: List[Dict[str, Any]],
) -> None:
    """Render Phase 5: Interactive risk score table, filters, and prioritized alerts."""
    st.subheader("Risk Monitoring & Prioritized Alerts")
    if risk_scores.empty:
        st.warning("Dataset contains 0 machines. No risk scores or alerts to display.")
        return

    all_lines = sorted(risk_scores["production_line"].astype(str).unique().tolist())
    all_machines = sorted(risk_scores["machine_id"].astype(str).unique().tolist())
    all_severities = [
        s for s in reversed(SEVERITY_ORDER_LIST)
        if s in set(risk_scores["risk_severity"]) or any(a["severity"] == s for a in alerts)
    ] or list(reversed(SEVERITY_ORDER_LIST))
    all_categories = sorted({str(a["risk_category"]) for a in alerts})

    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    sel_lines = f_col1.multiselect("Production Line", options=all_lines)
    sel_machines = f_col2.multiselect("Machine ID", options=all_machines)
    sel_severities = f_col3.multiselect("Severity", options=all_severities)
    sel_categories = f_col4.multiselect("Risk Category", options=all_categories)

    filtered_scores = filter_risk_scores(
        risk_scores,
        production_lines=sel_lines or None,
        machine_ids=sel_machines or None,
        severities=sel_severities or None,
    )
    filtered_alerts = filter_alerts(
        alerts,
        production_lines=sel_lines or None,
        machine_ids=sel_machines or None,
        severities=sel_severities or None,
        risk_categories=sel_categories or None,
    )

    st.markdown("**Machine-Wise Risk Breakdown**")
    score_display_cols = [
        "machine_id",
        "production_line",
        "overall_risk_score",
        "risk_severity",
        "machine_condition_score",
        "inventory_risk_score",
        "quality_risk_score",
        "workforce_risk_score",
        "maintenance_risk_score",
        "primary_risk_driver",
        "data_quality_warning",
    ]
    st.dataframe(
        filtered_scores[score_display_cols].sort_values(
            by=["overall_risk_score", "machine_id"], ascending=[False, True]
        ),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.markdown(f"**Prioritized Operational Alerts ({len(filtered_alerts)})**")
    if not filtered_alerts:
        st.info("No alerts match the selected filters.")
        return

    alert_table = pd.DataFrame(
        [
            {
                "Machine ID": a["machine_id"],
                "Line": a["production_line"],
                "Category": a["risk_category"],
                "Score": a["risk_score"],
                "Severity": a["severity"],
                "Detected Signals": "; ".join(a["detected_signals"]),
                "Possible Cause": a["possible_cause"],
                "Business Impact": a["business_impact"],
                "Recommended Action": a["recommended_action"],
            }
            for a in filtered_alerts
        ]
    )
    st.dataframe(alert_table, width="stretch", hide_index=True)

    st.markdown("**Alert Details**")
    for idx, alert in enumerate(filtered_alerts):
        header = (
            f"[{alert['severity']}] {alert['machine_id']} ({alert['production_line']}) — "
            f"{alert['risk_category']} (Score: {alert['risk_score']:.2f}/100)"
        )
        with st.expander(header, expanded=(idx == 0)):
            st.markdown(_severity_badge_html(alert["severity"]), unsafe_allow_html=True)
            st.markdown("**Detected Signals:**")
            for sig in alert["detected_signals"]:
                st.write(f"- {sig}")
            st.markdown(f"**Possible Cause:** {alert['possible_cause']}")
            st.markdown(f"**Business Impact:** {alert['business_impact']}")
            st.markdown(f"**Recommended Action:** {alert['recommended_action']}")


def _render_ai_decision_support(
    insights: List[Dict[str, Any]],
) -> None:
    """Render Phase 6: AI root-cause explanations, impact analysis, and recommendations."""
    st.subheader("AI Decision Support")

    llm_cfg = LLMConfig.from_env()
    if llm_cfg.enabled:
        st.caption(
            "Explanation Engine: Optional LLM endpoint configured (validated with deterministic safety fallback)."
        )
    else:
        st.caption(
            "Explanation Engine: Deterministic grounded advisor active (no external API key required)."
        )

    if not insights:
        st.info("No active alerts require AI decision-support analysis.")
        return

    machines_with_insights = sorted({str(i["machine_id"]) for i in insights})
    filter_col1, filter_col2 = st.columns([1, 2])
    selected_machine = filter_col1.selectbox(
        "Filter by Machine",
        options=["All Machines"] + machines_with_insights,
    )

    candidate_insights = (
        insights
        if selected_machine == "All Machines"
        else [i for i in insights if i["machine_id"] == selected_machine]
    )

    option_labels = [
        f"[{ins['severity']}] {ins['machine_id']} ({ins['production_line']}) — {ins['risk_category']} ({ins['risk_score']:.1f})"
        for ins in candidate_insights
    ]
    selected_idx = filter_col2.selectbox(
        "Select Alert Insight to Inspect",
        options=list(range(len(candidate_insights))),
        format_func=lambda i: option_labels[i],
    )
    selected = candidate_insights[selected_idx]
    impact = selected["potential_business_impact"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Severity / Score", f"{selected['severity']} ({selected['risk_score']:.1f})")
    m2.metric("Operational Priority", impact["operational_priority"])
    m3.metric("Assessment Confidence", selected["assessment_confidence"])
    m4.metric(
        "Human Review Required",
        "Yes" if selected["human_review_required"] else "No",
    )

    st.info(
        "Interpretation Guardrail: Explanations distinguish observed operational abnormalities "
        "from potential future consequences and do not claim guaranteed equipment failure."
    )

    st.markdown("**Root-Cause Explanation**")
    st.write(selected["root_cause_explanation"])

    col_ev, col_imp = st.columns(2)
    with col_ev:
        st.markdown("**Supporting Evidence**")
        for ev in selected["supporting_evidence"]:
            st.write(f"- {ev}")

        st.markdown("**Recommended Preventive Actions**")
        for step_num, action in enumerate(selected["recommended_actions"], start=1):
            st.write(f"{step_num}. {action}")

    with col_imp:
        st.markdown("**Potential Business Impact (Observed Telemetry Only)**")
        st.write(f"- **Production Impact:** {impact['potential_production_impact']}")
        st.write(f"- **Quality Impact:** {impact['potential_quality_impact']}")
        st.write(f"- **Material Impact:** {impact['potential_material_impact']}")
        st.caption(
            f"Data Sufficiency: `{impact['data_sufficiency']}` — {impact['explanation']}"
        )

    st.divider()
    st.markdown("**All Alert Insights Summary**")
    summary_rows = [
        {
            "Machine ID": ins["machine_id"],
            "Line": ins["production_line"],
            "Category": ins["risk_category"],
            "Severity": ins["severity"],
            "Score": ins["risk_score"],
            "Priority": ins["potential_business_impact"]["operational_priority"],
            "Confidence": ins["assessment_confidence"],
            "Human Review": ins["human_review_required"],
        }
        for ins in candidate_insights
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


def _render_what_if_simulator(cleaned_df: pd.DataFrame) -> None:
    """Render Phase 7: Interactive hypothetical single-machine outage simulator."""
    st.subheader("What-If Machine Outage Simulator")
    st.warning(
        "Hypothetical Simulation Only: Estimates direct capacity loss if the selected machine "
        "becomes unavailable. Results are not actual realized production losses, and no "
        "unrepresented backup capacity is assumed."
    )

    if cleaned_df.empty:
        st.info("Upload or load a dataset with at least one machine to run a simulation.")
        return

    available_machines = sorted(
        cleaned_df["machine_id"].dropna().astype(str).unique().tolist()
    )
    if not available_machines:
        st.error("No valid machine_id entries exist in the current dataset.")
        return

    selected_machine = st.selectbox(
        "Select Machine to Simulate Outage",
        options=available_machines,
    )

    try:
        sim = simulate_machine_outage(cleaned_df, selected_machine)
    except (TypeError, ValueError) as exc:
        st.error(f"Simulation could not be completed: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Affected Line(s)", ", ".join(sim["affected_production_lines"]))
    c2.metric("Current Machine Status", sim["current_machine_status"])
    c3.metric("Data Completeness", sim["data_completeness"].title())
    c4.metric(
        "Hypothetical Capacity Affected",
        f"{sim['capacity_affected']:,.0f} units" if sim["quantifiable"] else "N/A",
        delta=f"-{sim['capacity_affected_pct']:.2f}% of fleet"
        if sim["quantifiable"] and sim["capacity_affected_pct"] is not None
        else None,
        delta_color="inverse",
    )

    if not sim["quantifiable"]:
        st.error(
            "Outage capacity loss cannot be reliably quantified because the selected machine "
            "is missing a valid `production_output` value."
        )
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Factory Output Before",
            f"{sim['production_output_before']:,.0f}",
        )
        m2.metric(
            "Factory Output After",
            f"{sim['production_output_after']:,.0f}",
        )
        gap_before = sim["production_target_gap_before"]
        gap_after = sim["production_target_gap_after"]
        m3.metric(
            "Target Gap Before",
            f"{gap_before:,.0f}" if gap_before is not None else "N/A",
        )
        m4.metric(
            "Target Gap After",
            f"{gap_after:,.0f}" if gap_after is not None else "N/A",
            delta=f"+{sim['additional_target_gap']:,.0f} gap"
            if gap_after is not None
            else None,
            delta_color="inverse",
        )

        st.markdown("**Affected Production Line Breakdown**")
        line_info = sim["line_impact"]
        st.dataframe([line_info], width="stretch", hide_index=True)

        compare_df = pd.DataFrame(
            [
                {
                    "Scenario": "Before Outage (Observed)",
                    "Factory Output": sim["production_output_before"],
                    "Line Output": line_info["line_output_before"],
                },
                {
                    "Scenario": "After Hypothetical Outage",
                    "Factory Output": sim["production_output_after"],
                    "Line Output": line_info["line_output_after"],
                },
            ]
        ).melt(id_vars="Scenario", var_name="Scope", value_name="Units")
        sim_chart = (
            alt.Chart(compare_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Scope:N", title="Scope"),
                xOffset="Scenario:N",
                y=alt.Y("Units:Q", title="Production Units"),
                color=alt.Color(
                    "Scenario:N",
                    scale=alt.Scale(
                        domain=["Before Outage (Observed)", "After Hypothetical Outage"],
                        range=["#0284c7", "#dc2626"],
                    ),
                ),
                tooltip=["Scope", "Scenario", "Units"],
            )
            .properties(height=260)
        )
        st.altair_chart(sim_chart, width="stretch")

    if sim["data_quality_notes"]:
        st.markdown("**Data Quality Notes**")
        for note in sim["data_quality_notes"]:
            st.warning(note)

    st.markdown("**Simulation Assumptions**")
    for assumption in sim["assumptions"]:
        st.write(f"- {assumption}")


def _render_data_management(
    cleaned_df: pd.DataFrame,
    quality_report: Dict[str, Any],
    cleaning_report: Dict[str, Any],
    summary: Dict[str, Any],
) -> None:
    """Render Phase 3: Validation, quality audit, cleaning summary, and data preview."""
    st.subheader("Data Management & Quality Audit")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned Records", summary["total_records"])
    c2.metric("Unique Machines", summary["unique_machines"])
    c3.metric("Production Lines", len(summary["production_lines"]))
    c4.metric("Manual Review Rows", quality_report["manual_review_count"])

    if quality_report["passed"]:
        st.success("All raw data quality checks passed with zero blocking issues.")
    else:
        st.warning("Data quality issues were detected in the source data. Review details below.")
        for err in quality_report["errors"]:
            st.error(err)
        for warn in quality_report["warnings"]:
            st.warning(warn)

    if (
        cleaning_report["exact_duplicates_removed"] > 0
        or cleaning_report["duplicate_machine_ids_removed"]
        or cleaning_report["invalid_numeric_coerced_to_nan"]
    ):
        st.markdown("**Cleaning Actions Applied (No Measurements Fabricated)**")
        st.json(cleaning_report)

    if quality_report["manual_review_records"]:
        st.markdown("**Records Requiring Manual Review**")
        st.dataframe(quality_report["manual_review_records"], width="stretch", hide_index=True)

    st.markdown("**Validated & Cleaned Dataset Preview**")
    st.dataframe(cleaned_df, width="stretch", hide_index=True)


def main() -> None:
    """Run the FactoryGuard AI Streamlit dashboard."""
    st.set_page_config(
        page_title="FactoryGuard AI — Operations Early Warning",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_industrial_styles()

    st.title("FactoryGuard AI")
    st.caption("AI-Powered Production Disruption Early Warning and Decision Support System")

    with st.sidebar:
        st.header("Navigation")
        selected_page = st.radio("View", options=list(NAV_PAGES))

        st.divider()
        st.header("Data Source")
        uploaded_file = st.file_uploader(
            "Upload Custom CSV",
            type=["csv"],
            help="Leave empty to use the built-in 30-machine sample dataset.",
        )

        with st.expander("Validation Thresholds", expanded=False):
            temp_min = st.number_input("Min plausible temp (°C)", value=-10.0)
            temp_max = st.number_input("Max plausible temp (°C)", value=200.0)

    if temp_min > temp_max:
        st.error("Minimum plausible temperature cannot exceed maximum plausible temperature.")
        return

    try:
        if uploaded_file is not None:
            raw_df = load_factory_data(uploaded_file)
            source_label = f"Uploaded CSV: `{uploaded_file.name}`"
        else:
            raw_df = load_factory_data(DEFAULT_SAMPLE_DATA_PATH)
            source_label = f"Sample Dataset: `{DEFAULT_SAMPLE_DATA_PATH.name}`"
    except (FileNotFoundError, TypeError, ValueError) as exc:
        st.error(f"Failed to load manufacturing CSV: {exc}")
        return

    fingerprint = compute_dataset_fingerprint(raw_df)
    pipeline = _cached_pipeline(raw_df, fingerprint, float(temp_min), float(temp_max))

    if not pipeline["schema_valid"]:
        st.error("Uploaded dataset failed schema validation.")
        for err in pipeline["schema_validation"]["errors"]:
            st.write(f"- {err}")
        return

    cleaned_df = pipeline["cleaned_df"]
    quality_report = pipeline["quality_report"]
    cleaning_report = pipeline["cleaning_report"]
    summary = pipeline["summary"]
    risk_scores = pipeline["risk_scores"]
    alerts = pipeline["alerts"]
    insights = pipeline["insights"]

    with st.sidebar:
        st.caption(f"Active source: {source_label}")
        st.caption(
            f"Machines: {summary['unique_machines']} | Alerts: {len(alerts)}"
        )

    if not quality_report["passed"]:
        st.warning(
            f"Data quality warning: {quality_report['manual_review_count']} record(s) require "
            "manual review. Missing or invalid readings are flagged and never treated as healthy."
        )

    if selected_page == "Executive Overview":
        _render_executive_overview(cleaned_df, summary, risk_scores, alerts)
    elif selected_page == "Risk Monitoring":
        _render_risk_monitoring(risk_scores, alerts)
    elif selected_page == "AI Decision Support":
        _render_ai_decision_support(insights)
    elif selected_page == "What-If Simulator":
        _render_what_if_simulator(cleaned_df)
    elif selected_page == "Data Management":
        _render_data_management(cleaned_df, quality_report, cleaning_report, summary)


if __name__ == "__main__":
    main()
