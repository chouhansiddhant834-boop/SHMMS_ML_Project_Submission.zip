"""
Smart Hospital and Medical Management System Using Machine Learning (SHMMS)
Run: streamlit run app.py

Interactive Administrative Decision-Support & Resource Planning Dashboard.
"""
from pathlib import Path
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "noshow_classifier.joblib"
ALL_MODELS_PATH = ROOT / "models" / "all_classifiers.joblib"
BEST_MODEL_TXT = ROOT / "models" / "best_model.txt"
OUTPUT_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "data"

st.set_page_config(
    page_title="SHMMS — Smart Hospital Management ML",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 Smart Hospital & Medical Management System (SHMMS)")
st.caption("Machine Learning Administrative Decision-Support & Resource Planning Platform")
st.info(
    "**Governance & Safety Notice:** This platform provides probabilistic administrative decision-support estimates "
    "for scheduling, bed capacity, and staffing logistics only. It does **not** generate medical diagnoses, clinical "
    "treatment recommendations, or emergency triage decisions. All recommendations require authorized human oversight. "
    "Zero identifiable patient information (PII/PHI) is processed."
)

if not MODEL_PATH.exists():
    st.error("Trained model artifacts not found. Please run `python train_model.py` first.")
    st.stop()

best_model = joblib.load(MODEL_PATH)
all_models = joblib.load(ALL_MODELS_PATH) if ALL_MODELS_PATH.exists() else {"Best Model": best_model}
best_name = BEST_MODEL_TXT.read_text(encoding="utf-8").strip() if BEST_MODEL_TXT.exists() else "Selected Classifier"

if "audit_log" not in st.session_state:
    st.session_state.audit_log = [
        {
            "timestamp": "2026-01-01 08:30:00",
            "module": "Appointment No-Show",
            "record_id": "APT-104821",
            "estimate": "68.4% No-Show Risk (High)",
            "recommended_action": "Send 24h SMS reminder + waitlist buffer",
            "oversight_status": "Approved by Clinic Coordinator",
        },
        {
            "timestamp": "2026-01-01 09:15:00",
            "module": "Bed Occupancy Forecast",
            "record_id": "WARD-ALL-D3",
            "estimate": "87.4% Occupancy (306 beds)",
            "recommended_action": "Expedite morning discharge prep (+1 turnover crew)",
            "oversight_status": "Pending Bed Manager Review",
        },
    ]

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dashboard Overview",
    "📅 Appointment No-Show Predictor",
    "🛏️ Bed Occupancy Forecasting",
    "📈 Admission Trends & Resource Planning",
    "🧠 Model Benchmarks & Audit History",
])

# --- TAB 1: DASHBOARD OVERVIEW ---
with tab1:
    st.subheader("Hospital Administrative Operations Summary")
    summary_path = OUTPUT_DIR / "run_summary.json"
    run_meta = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("De-Identified Appointments", f"{run_meta.get('dedup_rows', 18000):,}", "Zero PII/PHI")
    c2.metric("Baseline No-Show Rate", f"{run_meta.get('base_noshow_rate', 0.248)*100:.1f}%", f"Best ROC-AUC: {run_meta.get('best_roc_auc', 0.83):.3f}")
    c3.metric("14-Day Peak Bed Forecast", f"{run_meta.get('peak_forecast_beds', 305.8):.0f} / 350", f"MAPE: {run_meta.get('forecast_mape_pct', 1.39):.2f}%")
    c4.metric("Surge Alert Days (>85%)", f"{run_meta.get('surge_alert_days', 3)} days", "Next 14-day window")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Bed Occupancy Forecast vs. Actual Holdout**")
        fc_img = OUTPUT_DIR / "bed_occupancy_forecast.png"
        if fc_img.exists():
            st.image(str(fc_img), use_container_width=True)
    with col_right:
        st.markdown("**Monthly Elective vs. Unscheduled Admissions**")
        trends_file = OUTPUT_DIR / "admission_trends.csv"
        if trends_file.exists():
            tdf = pd.read_csv(trends_file).set_index("month")
            st.bar_chart(tdf[["elective_admissions", "unscheduled_admissions"]])

# --- TAB 2: APPOINTMENT NO-SHOW PREDICTION ---
with tab2:
    st.subheader("Outpatient Appointment No-Show Risk Estimator")
    left, right = st.columns([1.1, 1.2])

    with left:
        apt_id = st.text_input("De-Identified Appointment Reference ID", value="APT-119402")
        dept = st.selectbox("Clinic Department", ["General Medicine", "Cardiology", "Orthopedics", "Pediatrics", "Dermatology"])
        lead_days = st.slider("Booking Lead Time (Days)", min_value=0, max_value=60, value=18)
        sms_rem = st.selectbox("SMS Reminder Sent?", ["No (0)", "Yes (1)"])
        prior_ns = st.slider("Prior Missed Appointments", min_value=0, max_value=6, value=1)
        age_grp = st.selectbox("Age Bracket", ["18-30", "31-50", "51-70", "70+"], index=0)
        dow = st.selectbox("Appointment Day of Week", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], index=0)
        ins = st.selectbox("Coverage Category", ["Public", "Private", "Self-Pay"], index=0)
        chronic = st.checkbox("Enrolled in Recurring Chronic Care Follow-up", value=False)

    sms_val = 1 if "1" in sms_rem else 0
    sample_row = pd.DataFrame([{
        "department": dept,
        "lead_time_days": lead_days,
        "sms_reminder": sms_val,
        "prior_noshows": prior_ns,
        "age_bracket": age_grp,
        "chronic_care_flag": int(chronic),
        "insurance_type": ins,
        "day_of_week": dow,
        "same_day_booking": int(lead_days == 0),
        "long_lead_unreminded": int(lead_days > 14 and sms_val == 0),
        "repeat_noshow_risk": int(prior_ns >= 2),
        "weekend_adjacent": int(dow in ["Mon", "Fri"]),
    }])

    with right:
        st.markdown("**Multi-Model No-Show Probability Comparison**")
        model_scores = []
        for m_name, m_pipe in all_models.items():
            p = float(m_pipe.predict_proba(sample_row)[0, 1])
            model_scores.append({"Classifier": m_name, "No-Show Probability (%)": round(p * 100, 1)})
        scores_df = pd.DataFrame(model_scores)
        st.dataframe(scores_df, use_container_width=True, hide_index=True)

        primary_prob = float(best_model.predict_proba(sample_row)[0, 1])
        if primary_prob >= 0.55:
            risk_label = "HIGH RISK"
            rec_action = "Trigger 48h & 24h automated SMS reminders and assign controlled waitlist buffer."
            st.error(f"**{best_name} Estimate:** {primary_prob*100:.1f}% ({risk_label}) — {rec_action}")
        elif primary_prob >= 0.30:
            risk_label = "MODERATE RISK"
            rec_action = "Send standard 24h SMS confirmation prompt."
            st.warning(f"**{best_name} Estimate:** {primary_prob*100:.1f}% ({risk_label}) — {rec_action}")
        else:
            risk_label = "LOW RISK"
            rec_action = "Standard clinic slot confirmation; no overbooking adjustment needed."
            st.success(f"**{best_name} Estimate:** {primary_prob*100:.1f}% ({risk_label}) — {rec_action}")

        if st.button("Log Estimate for Administrative Review", type="primary"):
            st.session_state.audit_log.insert(0, {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "module": "Appointment No-Show",
                "record_id": apt_id,
                "estimate": f"{primary_prob*100:.1f}% ({risk_label})",
                "recommended_action": rec_action,
                "oversight_status": "Pending Coordinator Approval",
            })
            st.toast(f"Logged {apt_id} to administrative audit history.")

    st.divider()
    st.markdown("### Batch Appointment CSV Scoring")
    st.write("Upload a de-identified CSV with columns: `department`, `scheduled_date`, `appointment_date`, `sms_reminder`, `prior_noshows`, `age_bracket`, `chronic_care_flag`, `insurance_type`.")
    uploaded_csv = st.file_uploader("Upload De-Identified Appointments CSV", type=["csv"])
    if uploaded_csv is not None:
        try:
            up_df = pd.read_csv(uploaded_csv)
            sched_dt = pd.to_datetime(up_df["scheduled_date"])
            appt_dt = pd.to_datetime(up_df["appointment_date"])
            up_df["lead_time_days"] = np.maximum(0, (appt_dt - sched_dt).dt.days)
            up_df["day_of_week"] = appt_dt.dt.day_name().str[:3]
            up_df["sms_reminder"] = up_df["sms_reminder"].fillna(0).astype(int)
            up_df["prior_noshows"] = up_df["prior_noshows"].fillna(0).astype(int)
            up_df["chronic_care_flag"] = up_df["chronic_care_flag"].fillna(0).astype(int)
            up_df["insurance_type"] = up_df["insurance_type"].fillna("Public")
            up_df["same_day_booking"] = (up_df["lead_time_days"] == 0).astype(int)
            up_df["long_lead_unreminded"] = ((up_df["lead_time_days"] > 14) & (up_df["sms_reminder"] == 0)).astype(int)
            up_df["repeat_noshow_risk"] = (up_df["prior_noshows"] >= 2).astype(int)
            up_df["weekend_adjacent"] = up_df["day_of_week"].isin(["Mon", "Fri"]).astype(int)

            probs = best_model.predict_proba(up_df)[:, 1]
            up_df["predicted_noshow_prob"] = np.round(probs, 4)
            up_df["risk_tier"] = np.where(probs >= 0.55, "High", np.where(probs >= 0.30, "Moderate", "Low"))
            st.dataframe(up_df.head(25), use_container_width=True)
            st.download_button(
                "Download Scored Appointments CSV",
                up_df.to_csv(index=False).encode("utf-8"),
                file_name="shmms_noshow_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Could not process uploaded CSV: {exc}")

# --- TAB 3: BED OCCUPANCY FORECASTING ---
with tab3:
    st.subheader("Hospital Bed Occupancy Time-Series Forecast (Seasonal Holt-Winters)")
    fc_path = OUTPUT_DIR / "bed_occupancy_forecast.csv"
    if fc_path.exists():
        fc_data = pd.read_csv(fc_path)
        ward_scale = st.selectbox(
            "Select Facility Scope",
            ["All Wards (350 Beds)", "General Medicine (160 Beds)", "Surgical Ward (90 Beds)", "ICU / Step-Down (45 Beds)", "Pediatrics (55 Beds)"],
        )
        scale_map = {
            "All Wards (350 Beds)": (350, 1.0),
            "General Medicine (160 Beds)": (160, 160 / 350),
            "Surgical Ward (90 Beds)": (90, 90 / 350),
            "ICU / Step-Down (45 Beds)": (45, 45 / 350),
            "Pediatrics (55 Beds)": (55, 55 / 350),
        }
        cap, factor = scale_map[ward_scale]
        view_df = fc_data.copy()
        for col in ["actual_beds", "forecast_beds", "lower_95ci", "upper_95ci"]:
            view_df[col] = np.round(view_df[col] * factor, 1)
        view_df["forecast_occ_pct"] = np.round((view_df["forecast_beds"] / cap) * 100, 1)
        view_df["surge_alert"] = np.where(view_df["forecast_occ_pct"] > 85.0, "ALERT (>85%)", "Normal")

        st.line_chart(view_df.set_index("date")[["actual_beds", "forecast_beds", "upper_95ci", "lower_95ci"]])
        st.dataframe(view_df, use_container_width=True, hide_index=True)

# --- TAB 4: ADMISSION TRENDS & RESOURCE PLANNING ---
with tab4:
    st.subheader("Admission Trend Analysis & What-If Resource Simulator")
    s1, s2 = st.columns(2)
    with s1:
        surge_pct = st.slider("Simulated Admission Surge (%)", min_value=-15, max_value=30, value=5)
        nurse_ratio = st.selectbox("Target Bed-to-Nurse Ratio", [4, 3, 2], index=0)
    with s2:
        clean_mins = st.slider("Bed Sanitization Turnaround (Minutes)", min_value=25, max_value=75, value=45)
        scheduled_outpatients = st.number_input("Scheduled Daily Outpatients", min_value=100, max_value=1000, value=420, step=20)

    base_peak = 305.8
    sim_beds = min(350.0, base_peak * (1.0 + surge_pct / 100.0))
    est_discharges = int(round(sim_beds * 0.145))
    req_nurses = int(np.ceil(sim_beds / nurse_ratio))
    req_turnover = int(np.ceil((est_discharges * clean_mins) / 480.0))
    exp_arrivals = int(round(scheduled_outpatients * (1.0 - 0.248)))
    req_desks = int(np.ceil(exp_arrivals / 55.0))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Simulated Occupied Beds", f"{sim_beds:.1f} / 350", f"{(sim_beds/350)*100:.1f}% Occ.")
    m2.metric("Required Nursing Shifts", f"{req_nurses} shifts", f"Ratio 1:{nurse_ratio}")
    m3.metric("Bed Turnover Crews", f"{req_turnover} crews", f"{est_discharges} est. discharges")
    m4.metric("Registration Desks", f"{req_desks} desks", f"{exp_arrivals} expected arrivals")

    res_path = OUTPUT_DIR / "resource_plan.csv"
    if res_path.exists():
        st.markdown("**14-Day Baseline Resource Allocation Schedule**")
        st.dataframe(pd.read_csv(res_path), use_container_width=True, hide_index=True)

# --- TAB 5: MODEL BENCHMARKS & PREDICTION HISTORY ---
with tab5:
    st.subheader("Supervised Classifier Comparison & Validation Metrics")
    comp_path = OUTPUT_DIR / "model_comparison.csv"
    if comp_path.exists():
        st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)

    cm_cols = st.columns(4)
    for idx, m_slug in enumerate(["logistic_regression", "gradient_boosting", "decision_tree", "random_forest"]):
        img_p = OUTPUT_DIR / f"confusion_matrix_{m_slug}.png"
        if img_p.exists():
            cm_cols[idx].image(str(img_p), use_container_width=True)

    st.divider()
    st.subheader("Administrative Prediction History & Human-Oversight Audit Log")
    audit_df = pd.DataFrame(st.session_state.audit_log)
    st.dataframe(audit_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Export Audit Log (CSV)",
        audit_df.to_csv(index=False).encode("utf-8"),
        file_name="shmms_audit_log.csv",
        mime="text/csv",
    )
