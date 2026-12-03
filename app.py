"""Interactive ICU Sepsis Early Warning Dashboard (Streamlit + Plotly).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from config import ARTIFACTS_DIR, CLINICAL_RANGES, LABEL_COL
from src.data_loader import load_patient_psv
from src.inference import (
    PatientScoringResult,
    SepsisInferenceEngine,
    summarize_vital_anomalies,
)

st.set_page_config(
    page_title="ICU Sepsis Early Warning System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle clinical dashboard styling
st.markdown(
    """
    <style>
    .alert-banner {
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 14px;
        font-weight: 500;
        border-left: 6px solid;
    }
    .tier-CRITICAL { background: rgba(220, 38, 38, 0.14); border-color: #dc2626; }
    .tier-HIGH     { background: rgba(234, 88, 12, 0.14); border-color: #ea580c; }
    .tier-WATCH    { background: rgba(202, 138, 4, 0.14); border-color: #ca8a04; }
    .tier-LOW      { background: rgba(22, 163, 74, 0.12); border-color: #16a34a; }
    .small-muted { font-size: 0.85rem; opacity: 0.78; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained XGBoost, LSTM, GRU, and Ensemble models...")
def load_engine() -> Optional[SepsisInferenceEngine]:
    required = [
        ARTIFACTS_DIR / "preprocessor.joblib",
        ARTIFACTS_DIR / "xgb_model.joblib",
        ARTIFACTS_DIR / "lstm_model.pt",
        ARTIFACTS_DIR / "gru_model.pt",
        ARTIFACTS_DIR / "ensemble.json",
    ]
    if not all(p.exists() for p in required):
        return None
    return SepsisInferenceEngine.load(ARTIFACTS_DIR)


@st.cache_data(show_spinner=False)
def load_test_manifest() -> List[Dict]:
    manifest_path = ARTIFACTS_DIR / "test_manifest.json"
    if not manifest_path.exists():
        return []
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_patient_dataframe(path_str: str) -> pd.DataFrame:
    rec = load_patient_psv(Path(path_str))
    return rec.df


def build_risk_timeline_figure(
    res: PatientScoringResult,
    cur_idx: int,
    show_all_models: bool,
    reveal_ground_truth: bool,
) -> go.Figure:
    """Create interactive Plotly risk trajectory chart up to `cur_idx`."""
    sl = slice(0, cur_idx + 1)
    hrs = res.hours[sl]

    fig = go.Figure()

    # Optional retrospective ground-truth early-warning window [t_sepsis - 12, t_sepsis]
    if reveal_ground_truth and res.onset_hour is not None:
        win_start = max(float(res.hours[0]), float(res.hours[0]) + max(0, res.onset_hour - 12))
        onset_x = float(res.hours[0]) + res.onset_hour
        fig.add_vrect(
            x0=win_start,
            x1=onset_x,
            fillcolor="rgba(239, 68, 68, 0.11)",
            line_width=0,
            annotation_text="Early Warning Window (12h pre-onset)",
            annotation_position="top left",
            annotation_font_size=11,
        )
        fig.add_vline(
            x=onset_x,
            line_dash="dash",
            line_color="#dc2626",
            line_width=2,
            annotation_text=f"Clinical Onset (h={int(onset_x)})",
            annotation_position="top right",
        )

    if show_all_models:
        model_styles = [
            ("xgboost", "XGBoost (Time Windows)", "#3b82f6", "dot"),
            ("lstm", "LSTM (Sequence)", "#8b5cf6", "dash"),
            ("gru", "GRU (Sequence)", "#14b8a6", "dashdot"),
        ]
        for key, label, color, dash in model_styles:
            fig.add_trace(
                go.Scatter(
                    x=hrs,
                    y=res.probs[key][sl] * 100.0,
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.6, dash=dash),
                    opacity=0.72,
                )
            )

    # Primary active risk curve
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=res.active_prob[sl] * 100.0,
            mode="lines+markers",
            name="Active Alert Risk (%)",
            line=dict(color="#ef4444", width=3.0),
            marker=dict(size=5),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.12)",
        )
    )

    # Highlight triggered alert points up to cur_idx
    alert_mask = res.alerts[sl] == 1
    if np.any(alert_mask):
        fig.add_trace(
            go.Scatter(
                x=hrs[alert_mask],
                y=res.active_prob[sl][alert_mask] * 100.0,
                mode="markers",
                name="Sepsis Alert Active",
                marker=dict(color="#dc2626", size=10, symbol="diamond", line=dict(color="white", width=1.5)),
            )
        )

    # First alert vertical marker if reached
    if res.first_alert_hour is not None and res.first_alert_hour <= cur_idx:
        fa_x = float(res.hours[res.first_alert_hour])
        fig.add_vline(
            x=fa_x,
            line_dash="solid",
            line_color="#f97316",
            line_width=2,
            annotation_text=f"First Alert (h={int(fa_x)})",
            annotation_position="bottom right",
        )

    # Decision threshold line
    fig.add_hline(
        y=res.threshold * 100.0,
        line_dash="dot",
        line_color="#f59e0b",
        line_width=2,
        annotation_text=f"Alert Threshold ({res.threshold:.0%})",
        annotation_position="top left",
    )

    fig.update_layout(
        title="Hourly Sepsis Early-Warning Risk Trajectory",
        xaxis_title="ICU Length of Stay (Hours)",
        yaxis_title="Predicted Sepsis Risk (%)",
        yaxis=dict(range=[0, 102]),
        xaxis=dict(range=[float(res.hours[0]), float(res.hours[-1]) + 1.0]),
        height=370,
        margin=dict(l=40, r=20, t=48, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        hovermode="x unified",
    )
    return fig


def build_vitals_figure(
    raw_df: pd.DataFrame,
    res: PatientScoringResult,
    cur_idx: int,
) -> go.Figure:
    """Create 2x2 subplot grid of bedside vital signs & key organ biomarkers."""
    sl = slice(0, cur_idx + 1)
    hrs = res.hours[sl]
    imp = res.imputed_df.iloc[sl]
    raw = raw_df.iloc[sl]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Heart Rate (bpm) & Shock Index",
            "Blood Pressure: SBP / MAP (mmHg)",
            "Respiratory Rate (br/min) & SpO2 (%)",
            "Temperature (°C) & Lactate (mmol/L)",
        ),
        specs=[
            [{"secondary_y": True}, {"secondary_y": False}],
            [{"secondary_y": True}, {"secondary_y": True}],
        ],
        vertical_spacing=0.18,
        horizontal_spacing=0.09,
    )

    # Panel 1: HR + Shock Index
    fig.add_hrect(y0=60, y1=100, row=1, col=1, fillcolor="rgba(34,197,94,0.08)", line_width=0)
    fig.add_trace(
        go.Scatter(x=hrs, y=imp["HR"], name="HR (bpm)", line=dict(color="#ef4444", width=2.2)),
        row=1, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=res.clinical_scores["ShockIndex"].iloc[sl],
            name="Shock Index (HR/SBP)",
            line=dict(color="#f97316", width=1.8, dash="dot"),
        ),
        row=1, col=1, secondary_y=True,
    )

    # Panel 2: SBP & MAP
    fig.add_hrect(y0=65, y1=105, row=1, col=2, fillcolor="rgba(34,197,94,0.08)", line_width=0)
    fig.add_trace(
        go.Scatter(x=hrs, y=imp["SBP"], name="SBP (mmHg)", line=dict(color="#2563eb", width=2.0)),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=hrs, y=imp["MAP"], name="MAP (mmHg)", line=dict(color="#0ea5e9", width=2.4)),
        row=1, col=2,
    )
    fig.add_hline(y=65, row=1, col=2, line_dash="dash", line_color="#dc2626", line_width=1.2)

    # Panel 3: Resp + SpO2
    fig.add_trace(
        go.Scatter(x=hrs, y=imp["Resp"], name="Resp (br/min)", line=dict(color="#8b5cf6", width=2.2)),
        row=2, col=1, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=hrs, y=imp["O2Sat"], name="SpO2 (%)", line=dict(color="#10b981", width=2.0)),
        row=2, col=1, secondary_y=True,
    )

    # Panel 4: Temp + Lactate (show actual lab draw markers for Lactate)
    fig.add_hrect(y0=36.0, y1=38.0, row=2, col=2, fillcolor="rgba(34,197,94,0.08)", line_width=0)
    fig.add_trace(
        go.Scatter(x=hrs, y=imp["Temp"], name="Temp (°C)", line=dict(color="#eab308", width=2.0)),
        row=2, col=2, secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=hrs, y=imp["Lactate"], name="Lactate (carried)", line=dict(color="#ec4899", width=2.0, dash="dash")),
        row=2, col=2, secondary_y=True,
    )
    obs_lac = raw["Lactate"].notna()
    if obs_lac.any():
        fig.add_trace(
            go.Scatter(
                x=hrs[obs_lac.to_numpy()],
                y=raw.loc[obs_lac, "Lactate"],
                mode="markers",
                name="Lactate (Lab Draw)",
                marker=dict(color="#be185d", size=8, symbol="circle"),
            ),
            row=2, col=2, secondary_y=True,
        )

    fig.update_layout(
        height=470,
        margin=dict(l=40, r=35, t=42, b=35),
        legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5),
        hovermode="x unified",
    )
    return fig


def build_shap_figure(drivers: List[tuple]) -> go.Figure:
    """Horizontal bar chart of exact XGBoost TreeSHAP contributions at the current hour."""
    names = [f"{d[0]} ({d[2]:.2f})" for d in reversed(drivers)]
    vals = [d[1] for d in reversed(drivers)]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}" for v in vals],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_color="#64748b", line_width=1)
    fig.update_layout(
        title="Top Clinical Risk Drivers at Current Hour (TreeSHAP Log-Odds)",
        xaxis_title="Impact on Sepsis Risk (Red = Increases Risk, Green = Protective)",
        height=290,
        margin=dict(l=20, r=35, t=42, b=35),
    )
    return fig


def render_patient_monitor(
    engine: SepsisInferenceEngine,
    raw_df: pd.DataFrame,
    patient_id: str,
    model_key: str,
    threshold: float,
    smoothing_hours: int,
    sustain_hours: int,
    reveal_ground_truth: bool,
    key_prefix: str = "bed",
) -> None:
    """Render full interactive bedside early-warning monitor for a single patient."""
    res = engine.score_patient(
        raw_df,
        patient_id=patient_id,
        model_name=model_key,
        threshold=threshold,
        smoothing_hours=smoothing_hours,
        sustain_hours=sustain_hours,
    )

    n_hours = len(res.hours)
    age = float(res.imputed_df["Age"].iloc[0])
    sex = "Male" if float(res.imputed_df["Gender"].iloc[0]) >= 0.5 else "Female"
    unit = "MICU" if float(res.imputed_df["Unit1"].iloc[0]) >= 0.5 else "SICU"

    # Default playback position: first alert hour (if alerted) or end of stay
    default_idx = res.first_alert_hour if res.first_alert_hour is not None else n_hours - 1
    slider_key = f"{key_prefix}_hour_slider_{patient_id}"

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([4, 1.3, 1.3])
    with ctrl_col2:
        st.write("")
        if st.button("Jump to First Alert", key=f"{key_prefix}_jump_alert_{patient_id}", disabled=(res.first_alert_hour is None)):
            st.session_state[slider_key] = int(res.first_alert_hour) + 1
    with ctrl_col3:
        st.write("")
        if st.button("View Full Stay", key=f"{key_prefix}_full_stay_{patient_id}"):
            st.session_state[slider_key] = n_hours

    with ctrl_col1:
        selected_hour_num = st.slider(
            f"Simulated Bedside Clock — Patient {patient_id} ({age:.0f}y {sex}, {unit})",
            min_value=1,
            max_value=n_hours,
            value=min(n_hours, default_idx + 1),
            key=slider_key,
            help="Slide forward hour-by-hour to watch the early-warning score evolve in real time.",
        )

    cur_idx = selected_hour_num - 1
    cur_prob = float(res.active_prob[cur_idx])
    cur_tier = res.risk_tiers[cur_idx]
    alert_now = bool(res.alerts[cur_idx] == 1)
    ever_alerted_so_far = bool(np.any(res.alerts[: cur_idx + 1] == 1))

    # Clinical Early-Warning Status Banner
    if cur_tier in ("CRITICAL", "HIGH") or alert_now:
        lead_note = ""
        if reveal_ground_truth and res.onset_hour is not None and res.first_alert_hour is not None:
            if res.lead_time_hours is not None and res.lead_time_hours > 0:
                lead_note = f" | <b>Early Warning Lead Time: {res.lead_time_hours:.0f}h before clinical onset (h={res.onset_hour + 1})</b>"
            elif res.lead_time_hours is not None:
                lead_note = f" | Alerted {abs(res.lead_time_hours):.0f}h after onset"
        banner_html = (
            f"<div class='alert-banner tier-{cur_tier}'>"
            f"🚨 <b>SEPSIS EARLY WARNING ({cur_tier})</b> — ICU Hour {int(res.hours[cur_idx])}: "
            f"Predicted risk <b>{cur_prob:.1%}</b> (threshold {threshold:.0%}). "
            f"Recommend immediate bedside reassessment, repeat lactate, blood cultures, and Surviving Sepsis 1-hour bundle review."
            f"{lead_note}</div>"
        )
    elif cur_tier == "WATCH" or ever_alerted_so_far:
        banner_html = (
            f"<div class='alert-banner tier-WATCH'>"
            f"⚠️ <b>ELEVATED WATCH</b> — ICU Hour {int(res.hours[cur_idx])}: "
            f"Risk at <b>{cur_prob:.1%}</b> (threshold {threshold:.0%}). Monitor vitals closely and reassess trend."
            f"</div>"
        )
    else:
        banner_html = (
            f"<div class='alert-banner tier-LOW'>"
            f"✅ <b>LOW SEPSIS RISK</b> — ICU Hour {int(res.hours[cur_idx])}: "
            f"Risk at <b>{cur_prob:.1%}</b> (threshold {threshold:.0%}). Continue routine ICU surveillance."
            f"</div>"
        )
    st.markdown(banner_html, unsafe_allow_html=True)

    # Live Bedside KPI Strip
    cur_vitals = res.imputed_df.iloc[cur_idx]
    cur_scores = res.clinical_scores.iloc[cur_idx]
    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("Risk Score", f"{cur_prob:.1%}", f"{cur_tier}")
    k2.metric("Heart Rate", f"{cur_vitals['HR']:.0f} bpm", f"SI {cur_scores['ShockIndex']:.2f}")
    k3.metric("MAP / SBP", f"{cur_vitals['MAP']:.0f} / {cur_vitals['SBP']:.0f}", "mmHg")
    k4.metric("Resp / SpO2", f"{cur_vitals['Resp']:.0f} / {cur_vitals['O2Sat']:.0f}%", "br/min")
    k5.metric("Temp", f"{cur_vitals['Temp']:.1f} °C")
    k6.metric("Lactate", f"{cur_vitals['Lactate']:.2f}", "mmol/L")
    k7.metric("SIRS / NEWS2", f"{int(cur_scores['SIRS_score'])}/4  |  {int(cur_scores['NEWS2_proxy'])}", f"qSOFA {int(cur_scores['qSOFA_proxy'])}/2")

    # Main Risk Trajectory Chart
    show_all = st.checkbox("Overlay individual model curves (XGBoost, LSTM, GRU)", value=True, key=f"{key_prefix}_ov_{patient_id}")
    st.plotly_chart(
        build_risk_timeline_figure(res, cur_idx, show_all_models=show_all, reveal_ground_truth=reveal_ground_truth),
        width="stretch",
    )

    # Vital Signs & Labs Trajectory Grid
    st.plotly_chart(build_vitals_figure(raw_df, res, cur_idx), width="stretch")

    # Explainability & Clinical Decision Support Row
    exp_col1, exp_col2 = st.columns([1.35, 1.0])
    with exp_col1:
        st.plotly_chart(build_shap_figure(res.shap_explanations[cur_idx]), width="stretch")

    with exp_col2:
        st.subheader("Bedside Clinical Summary")
        anomalies = summarize_vital_anomalies(cur_vitals)
        if anomalies:
            st.caption("Out-of-range measurements at current hour:")
            st.dataframe(pd.DataFrame(anomalies), width="stretch", hide_index=True, height=175)
        else:
            st.success("All core monitored vitals & labs are currently within reference ranges.")

        if cur_tier in ("HIGH", "CRITICAL"):
            st.markdown(
                """
                **Suggested Clinical Review Checklist (Decision Support Only):**
                - Verify bedside vitals & repeat arterial/venous **Lactate**
                - Assess infection source & draw **blood cultures** prior to antibiotics
                - Evaluate fluid responsiveness if **MAP < 65 mmHg** or **Lactate > 2 mmol/L**
                """
            )


def main() -> None:
    st.title("🏥 ICU Sepsis Early Warning System")
    st.caption(
        "Time-series sepsis prediction from ICU vital signs & labs (PhysioNet / CinC Challenge 2019 format) "
        "using XGBoost on causal time windows, PyTorch LSTM, PyTorch GRU, and a calibrated Ensemble."
    )

    engine = load_engine()
    if engine is None:
        st.error("No trained models found in `artifacts/`. Run `python train.py` first to train XGBoost, LSTM, GRU, and Ensemble.")
        st.code("cd sepsis_early_warning\npython train.py", language="bash")
        return

    # Sidebar Controls
    st.sidebar.header("Alert Engine Settings")
    model_labels = {
        "Ensemble (XGBoost + LSTM + GRU)": "ensemble",
        "XGBoost (Causal Time Windows)": "xgboost",
        "LSTM (PyTorch Sequence)": "lstm",
        "GRU (PyTorch Sequence)": "gru",
    }
    chosen_label = st.sidebar.selectbox("Active Predictor", list(model_labels.keys()), index=0)
    model_key = model_labels[chosen_label]

    default_thr = float(engine.thresholds.get(model_key, 0.45))
    threshold = st.sidebar.slider(
        "Alert Probability Threshold",
        min_value=0.05,
        max_value=0.90,
        value=round(default_thr, 2),
        step=0.01,
        help="Default is optimized on the validation cohort for the official PhysioNet 2019 Utility Score.",
    )
    smoothing_hours = st.sidebar.slider(
        "Risk Smoothing Window (hours)",
        min_value=1,
        max_value=4,
        value=1,
        help="Trailing moving average over predicted risk to suppress single-hour spikes.",
    )
    sustain_hours = st.sidebar.slider(
        "Sustained Hours to Trigger Alert",
        min_value=1,
        max_value=3,
        value=1,
        help="Require risk >= threshold for N consecutive hours to reduce bedside alarm fatigue.",
    )
    reveal_ground_truth = st.sidebar.toggle(
        "Reveal Retrospective Ground-Truth Onset",
        value=True,
        help="Turn off to simulate blind prospective ICU monitoring.",
    )

    st.sidebar.divider()
    st.sidebar.markdown(
        "**PhysioNet 2019 Convention**\n\n"
        "`SepsisLabel = 1` begins **6 hours before** clinical onset (`t_sepsis`). "
        "Optimal clinical utility rewards alerts **6–12 hours in advance** while penalizing false alarms and missed cases."
    )
    st.sidebar.info("Research & educational prototype — not cleared for clinical diagnosis.")

    manifest = load_test_manifest()

    tab_ward, tab_bed, tab_upload, tab_bench = st.tabs(
        [
            "📋 ICU Ward Triage Board",
            "📈 Live Bedside Monitor",
            "📤 Upload PhysioNet .psv",
            "📊 Model Benchmarks",
        ]
    )

    # Pre-score held-out test patients for the ward board
    ward_rows: List[Dict] = []
    valid_manifest = [m for m in manifest if m.get("path") and Path(m["path"]).exists()]

    for item in valid_manifest:
        df = load_patient_dataframe(item["path"])
        res = engine.score_patient(
            df,
            patient_id=item["patient_id"],
            model_name=model_key,
            threshold=threshold,
            smoothing_hours=smoothing_hours,
            sustain_hours=sustain_hours,
            top_k_shap=0,
            compute_shap=False,
        )
        peak_prob = float(np.max(res.active_prob))
        alerted = res.first_alert_hour is not None
        peak_tier = res.risk_tiers[int(np.argmax(res.active_prob))]
        ward_rows.append(
            {
                "Patient ID": item["patient_id"],
                "Unit": item["unit"],
                "Age/Sex": f"{item['age']:.0f}{item['gender']}",
                "LOS (h)": item["n_hours"],
                "Peak Risk": round(peak_prob * 100.0, 1),
                "Status": f"🚨 {peak_tier}" if alerted else f"✅ {peak_tier}",
                "First Alert (h)": int(res.first_alert_hour + 1) if alerted else None,
                "True Sepsis": "Yes" if item["has_sepsis"] else "No",
                "Clinical Onset (h)": int(item["onset_hour"] + 1) if item["onset_hour"] is not None else None,
                "Lead Time (h)": round(res.lead_time_hours, 1) if res.lead_time_hours is not None else None,
                "_has_sepsis": item["has_sepsis"],
                "_alerted": alerted,
                "_path": item["path"],
            }
        )

    ward_df = pd.DataFrame(ward_rows)
    if not ward_df.empty:
        ward_df = ward_df.sort_values(by="Peak Risk", ascending=False).reset_index(drop=True)

    # --- TAB 1: ICU WARD TRIAGE BOARD ---
    with tab_ward:
        if ward_df.empty:
            st.warning("No held-out test patients found in `artifacts/test_manifest.json`.")
        else:
            sepsis_sub = ward_df[ward_df["_has_sepsis"]]
            non_sepsis_sub = ward_df[~ward_df["_has_sepsis"]]
            early_caught = sepsis_sub[sepsis_sub["Lead Time (h)"].notna() & (sepsis_sub["Lead Time (h)"] > 0)]
            false_alarms = non_sepsis_sub[non_sepsis_sub["_alerted"]]
            med_lead = float(early_caught["Lead Time (h)"].median()) if not early_caught.empty else 0.0

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Monitored Test Beds", len(ward_df))
            c2.metric("Active Sepsis Alerts", int(ward_df["_alerted"].sum()))
            c3.metric("Sepsis Caught Early", f"{len(early_caught)} / {len(sepsis_sub)}")
            c4.metric("Median Advance Notice", f"{med_lead:.1f} hrs")
            c5.metric("False Alarm Bed Rate", f"{len(false_alarms) / max(1, len(non_sepsis_sub)):.1%}")

            display_cols = ["Patient ID", "Unit", "Age/Sex", "LOS (h)", "Peak Risk", "Status", "First Alert (h)"]
            if reveal_ground_truth:
                display_cols += ["True Sepsis", "Clinical Onset (h)", "Lead Time (h)"]

            st.subheader("Held-Out ICU Cohort Triage (Sorted by Peak Risk)")
            st.dataframe(
                ward_df[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "Peak Risk": st.column_config.ProgressColumn("Peak Risk (%)", min_value=0, max_value=100, format="%.1f%%"),
                },
            )
            st.caption("Switch to the **Live Bedside Monitor** tab to replay any patient's vital signs hour-by-hour.")

    # --- TAB 2: LIVE BEDSIDE MONITOR ---
    with tab_bed:
        if ward_df.empty:
            st.warning("No test patients available.")
        else:
            filter_opt = st.radio(
                "Filter Held-Out Test Patients",
                ["All Test Patients", "Sepsis Patients Only", "Non-Sepsis Patients Only"],
                horizontal=True,
            )
            filtered = ward_df.copy()
            if filter_opt == "Sepsis Patients Only":
                filtered = filtered[filtered["_has_sepsis"]]
            elif filter_opt == "Non-Sepsis Patients Only":
                filtered = filtered[~filtered["_has_sepsis"]]

            options = filtered["Patient ID"].tolist()
            label_map = {
                row["Patient ID"]: (
                    f"{row['Patient ID']} — Peak {row['Peak Risk']:.1f}% | "
                    f"{'Sepsis' if (reveal_ground_truth and row['_has_sepsis']) else ('Non-Sepsis' if reveal_ground_truth else 'Blind')} | "
                    f"{row['Unit']} {row['Age/Sex']}"
                )
                for _, row in filtered.iterrows()
            }
            selected_pid = st.selectbox("Select ICU Bed / Patient", options, format_func=lambda x: label_map[x])
            sel_path = filtered.loc[filtered["Patient ID"] == selected_pid, "_path"].iloc[0]
            raw_df = load_patient_dataframe(sel_path)

            render_patient_monitor(
                engine=engine,
                raw_df=raw_df,
                patient_id=selected_pid,
                model_key=model_key,
                threshold=threshold,
                smoothing_hours=smoothing_hours,
                sustain_hours=sustain_hours,
                reveal_ground_truth=reveal_ground_truth,
                key_prefix="bed",
            )

    # --- TAB 3: UPLOAD CUSTOM PHYSIONET .PSV ---
    with tab_upload:
        st.subheader("Score Any PhysioNet / CinC 2019 Patient File")
        st.write(
            "Upload a standard pipe-separated `.psv` file from PhysioNet Challenge 2019 "
            "(`training_setA` / `training_setB`) or a comma-separated `.csv` with matching vital/lab columns."
        )
        uploaded = st.file_uploader("Upload `.psv` or `.csv` patient file", type=["psv", "csv", "txt"])
        if uploaded is not None:
            content = uploaded.getvalue().decode("utf-8", errors="replace")
            sep = "|" if "|" in content.splitlines()[0] else ","
            user_df = pd.read_csv(io.StringIO(content), sep=sep)
            if LABEL_COL not in user_df.columns:
                user_df[LABEL_COL] = 0
            st.success(f"Loaded `{uploaded.name}` ({len(user_df)} hourly rows, {len(user_df.columns)} columns).")
            render_patient_monitor(
                engine=engine,
                raw_df=user_df,
                patient_id=Path(uploaded.name).stem,
                model_key=model_key,
                threshold=threshold,
                smoothing_hours=smoothing_hours,
                sustain_hours=sustain_hours,
                reveal_ground_truth=reveal_ground_truth,
                key_prefix="upload",
            )

    # --- TAB 4: MODEL BENCHMARKS ---
    with tab_bench:
        report = engine.evaluation_report
        if not report:
            st.warning("No evaluation report found.")
        else:
            st.subheader("Held-Out Test Set Performance (PhysioNet 2019 Protocol)")
            test_m = report.get("test_metrics", {})
            rows = []
            for name in ("xgboost", "lstm", "gru", "ensemble"):
                if name not in test_m:
                    continue
                m = test_m[name]
                rows.append(
                    {
                        "Model": name.upper(),
                        "PhysioNet Utility": round(m["utility_score"], 4),
                        "AUROC": round(m["auroc"], 4),
                        "AUPRC": round(m["auprc"], 4),
                        "F1": round(m["f1"], 4),
                        "Patient Recall": f"{m['patient_sensitivity']:.1%}",
                        "Early Warning (<Onset)": f"{m['early_warning_sensitivity']:.1%}",
                        "False Alarm Beds": f"{m['false_alarm_patient_rate']:.1%}",
                        "Median Lead Time (h)": round(m["median_lead_time_hours"], 1),
                        "Val Threshold": round(m["threshold"], 2),
                    }
                )
            bench_df = pd.DataFrame(rows)
            st.dataframe(bench_df, width="stretch", hide_index=True)

            b1, b2 = st.columns(2)
            with b1:
                fig_bar = go.Figure()
                for metric_col, color in [("PhysioNet Utility", "#ef4444"), ("AUROC", "#3b82f6"), ("AUPRC", "#10b981")]:
                    fig_bar.add_trace(go.Bar(name=metric_col, x=bench_df["Model"], y=bench_df[metric_col], marker_color=color))
                fig_bar.update_layout(
                    title="Model Comparison on Held-Out Test Cohort",
                    barmode="group",
                    yaxis=dict(range=[0, 1.05]),
                    height=350,
                )
                st.plotly_chart(fig_bar, width="stretch")

            with b2:
                top_feats = report.get("top_xgb_features", [])[:15]
                if top_feats:
                    f_names = [x["feature"] for x in reversed(top_feats)]
                    f_vals = [x["importance"] for x in reversed(top_feats)]
                    fig_imp = go.Figure(go.Bar(x=f_vals, y=f_names, orientation="h", marker_color="#6366f1"))
                    fig_imp.update_layout(title="Top 15 Global XGBoost Time-Window Features", xaxis_title="Gain Importance", height=350)
                    st.plotly_chart(fig_imp, width="stretch")

            # Ensemble weights & RNN convergence curves
            w_col, c_col = st.columns([0.8, 1.2])
            with w_col:
                st.subheader("Learned Ensemble Weights")
                weights = report.get("ensemble_weights", {})
                st.json(weights)
                cohort = report.get("cohort_summary", {})
                st.caption(
                    f"Dataset: {int(cohort.get('n_patients', 0))} ICU patients "
                    f"({int(cohort.get('n_sepsis_patients', 0))} sepsis), "
                    f"{int(cohort.get('total_patient_hours', 0)):,} total patient-hours."
                )

            with c_col:
                histories = report.get("rnn_histories", {})
                if histories:
                    fig_hist = go.Figure()
                    for m_name, color in [("lstm", "#8b5cf6"), ("gru", "#14b8a6")]:
                        h = histories.get(m_name, [])
                        if h:
                            fig_hist.add_trace(
                                go.Scatter(
                                    x=[x["epoch"] for x in h],
                                    y=[x["val_auprc"] for x in h],
                                    mode="lines+markers",
                                    name=f"{m_name.upper()} Val AUPRC",
                                    line=dict(color=color, width=2.2),
                                )
                            )
                    fig_hist.update_layout(
                        title="LSTM & GRU Validation AUPRC Convergence",
                        xaxis_title="Epoch",
                        yaxis_title="Validation AUPRC",
                        height=300,
                    )
                    st.plotly_chart(fig_hist, width="stretch")


if __name__ == "__main__":
    main()
