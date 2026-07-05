"""
app.py
======
TeamPulse AI — Streamlit Dashboard.

The single entry point for the enterprise dashboard. Pages are
implemented as functions and routed through a sidebar navigation menu
(streamlit-option-menu). Run with:

    streamlit run app.py
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

from src import visualization as viz
from src.database import (
    get_model_history,
    get_prediction_history,
    get_report_history,
    init_db,
    save_model_metadata,
    save_prediction,
    save_report_record,
)
from src.explainability import EXPLAIN_DIR, explain_predictions
from src.pdf_report import generate_pdf_report
from src.predict import REQUIRED_RAW_FIELDS, predict_batch, predict_single
from src.preprocessing import ALL_TARGETS, BINARY_TARGETS, REGRESSION_TARGETS
from src.recommendation_engine import generate_recommendations
from src.utils import MODEL_PATH, PROCESSED_DATA_PATH, RAW_DATA_PATH, REPORTS_DIR, score_to_level

# --------------------------------------------------------------------------
# Page configuration & global styling
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="TeamPulse AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

CUSTOM_CSS = """
<style>
    .kpi-card {
        background: linear-gradient(135deg, #1f6fb2 0%, #2a8fd6 100%);
        color: white;
        padding: 1.1rem 1.3rem;
        border-radius: 14px;
        text-align: left;
        box-shadow: 0 4px 14px rgba(31,111,178,0.25);
    }
    .kpi-card h3 { margin: 0; font-size: 0.85rem; font-weight: 500; opacity: 0.9; }
    .kpi-card h1 { margin: 0.2rem 0 0 0; font-size: 2rem; }
    .risk-low { color: #2E7D32; font-weight: 700; }
    .risk-medium { color: #F9A825; font-weight: 700; }
    .risk-high { color: #C62828; font-weight: 700; }
    .section-divider { border-top: 1px solid #E0E0E0; margin: 1.2rem 0; }
    footer {visibility: hidden;}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_raw_data() -> pd.DataFrame:
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)
    return pd.DataFrame()


def risk_html(level: str) -> str:
    css_class = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}.get(level, "")
    return f'<span class="{css_class}">{level}</span>'


def kpi_card(title: str, value: str) -> str:
    return f'<div class="kpi-card"><h3>{title}</h3><h1>{value}</h1></div>'


# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 TeamPulse AI")
    st.caption("AI-Powered Team Collaboration, Burnout & Conflict Prediction")
    page = option_menu(
        menu_title=None,
        options=[
            "Dashboard",
            "Dataset Explorer",
            "EDA",
            "Train Model",
            "Predictions",
            "Team Analytics",
            "Explain AI",
            "Reports",
            "Settings",
            "About",
        ],
        icons=[
            "speedometer2",
            "table",
            "bar-chart-line",
            "cpu",
            "person-check",
            "diagram-3",
            "lightbulb",
            "file-earmark-text",
            "gear",
            "info-circle",
        ],
        default_index=0,
    )
    st.markdown("---")
    st.session_state.theme = st.radio("Theme", ["Light", "Dark"], index=0 if st.session_state.theme == "Light" else 1, horizontal=True)
    st.caption(f"Model status: {'✅ Trained' if MODEL_PATH.exists() else '⚠️ Not trained'}")

if st.session_state.theme == "Dark":
    st.markdown(
        "<style>.stApp{background-color:#0E1117;color:#FAFAFA;} .kpi-card{opacity:0.95;}</style>",
        unsafe_allow_html=True,
    )

df_raw = load_raw_data()


# ==========================================================================
# PAGE: Dashboard
# ==========================================================================
if page == "Dashboard":
    st.title("Executive Dashboard")
    st.caption("Organization-wide snapshot of collaboration health and risk.")

    if df_raw.empty:
        st.warning("No dataset found. Go to **Settings** to generate the synthetic dataset first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(kpi_card("Employees", f"{len(df_raw):,}"), unsafe_allow_html=True)
        c2.markdown(kpi_card("Avg Burnout", f"{df_raw['burnout_level'].mean():.1f}"), unsafe_allow_html=True)
        c3.markdown(kpi_card("Conflict Rate", f"{df_raw['conflict_label'].mean() * 100:.1f}%"), unsafe_allow_html=True)
        c4.markdown(kpi_card("Avg Morale", f"{df_raw['morale_score'].mean():.1f}"), unsafe_allow_html=True)

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(viz.department_bar_chart(df_raw, "burnout_level"), use_container_width=True)
        with col2:
            st.plotly_chart(viz.department_pie_chart(df_raw), use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(viz.kpi_gauge(df_raw["burnout_level"].mean(), "Org. Burnout Index"), use_container_width=True)
        with col4:
            st.plotly_chart(viz.kpi_gauge(df_raw["morale_score"].mean(), "Org. Morale Index"), use_container_width=True)

        st.subheader("Recent Predictions")
        history = get_prediction_history(limit=10)
        if history:
            st.dataframe(pd.DataFrame(history).drop(columns=["recommendations"], errors="ignore"), use_container_width=True)
        else:
            st.info("No predictions logged yet — try the **Predictions** page.")


# ==========================================================================
# PAGE: Dataset Explorer
# ==========================================================================
elif page == "Dataset Explorer":
    st.title("Dataset Explorer")

    if df_raw.empty:
        st.warning("No dataset found. Go to **Settings** to generate it first.")
    else:
        st.caption(f"{df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")

        with st.expander("Filters", expanded=True):
            fc1, fc2, fc3 = st.columns(3)
            departments = fc1.multiselect("Department", sorted(df_raw["department"].unique()), default=[])
            burnout_range = fc2.slider("Burnout Level range", 0, 100, (0, 100))
            conflict_only = fc3.checkbox("Only show conflict cases", value=False)

        filtered = df_raw.copy()
        if departments:
            filtered = filtered[filtered["department"].isin(departments)]
        filtered = filtered[filtered["burnout_level"].between(*burnout_range)]
        if conflict_only:
            filtered = filtered[filtered["conflict_label"] == 1]

        st.dataframe(filtered, use_container_width=True, height=420)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("Download filtered CSV", csv_bytes, "teampulse_filtered.csv", "text/csv")

        st.subheader("Upload Your Own Dataset")
        uploaded = st.file_uploader("Upload a CSV with the same schema for exploration", type=["csv"])
        if uploaded is not None:
            user_df = pd.read_csv(uploaded)
            st.success(f"Loaded {len(user_df)} rows.")
            st.dataframe(user_df.head(50), use_container_width=True)


# ==========================================================================
# PAGE: EDA
# ==========================================================================
elif page == "EDA":
    st.title("Exploratory Data Analysis")

    if df_raw.empty:
        st.warning("No dataset found. Go to **Settings** to generate it first.")
    else:
        numeric_cols = df_raw.select_dtypes(include="number").columns.tolist()

        tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Correlations", "Department Comparison", "Relationships"])

        with tab1:
            col = st.selectbox("Column", numeric_cols, index=numeric_cols.index("burnout_level"))
            st.plotly_chart(viz.histogram(df_raw, col), use_container_width=True)
            col_a, col_b = st.columns(2)
            with col_a:
                st.plotly_chart(viz.box_plot(df_raw, "department", col), use_container_width=True)
            with col_b:
                st.plotly_chart(viz.violin_plot(df_raw, "department", col), use_container_width=True)

        with tab2:
            selected_cols = st.multiselect(
                "Columns for correlation matrix",
                numeric_cols,
                default=["burnout_level", "morale_score", "productivity_score", "collaboration_score", "stress_index", "negative_sentiment"],
            )
            if len(selected_cols) >= 2:
                st.plotly_chart(viz.correlation_heatmap(df_raw, selected_cols), use_container_width=True)

        with tab3:
            metric = st.selectbox("Metric", numeric_cols, index=numeric_cols.index("productivity_score"), key="dept_metric")
            st.plotly_chart(viz.department_bar_chart(df_raw, metric), use_container_width=True)
            st.plotly_chart(viz.department_pie_chart(df_raw), use_container_width=True)

        with tab4:
            x_col = st.selectbox("X axis", numeric_cols, index=numeric_cols.index("stress_index"))
            y_col = st.selectbox("Y axis", numeric_cols, index=numeric_cols.index("burnout_level"))
            st.plotly_chart(viz.scatter_plot(df_raw, x_col, y_col, color="morale_score"), use_container_width=True)


# ==========================================================================
# PAGE: Train Model
# ==========================================================================
elif page == "Train Model":
    st.title("Train Model")
    st.caption("Retrain the TeamPulse AI ANN from the current dataset.")

    col1, col2 = st.columns(2)
    epochs = col1.slider("Max epochs", 5, 150, 60)
    batch_size = col2.select_slider("Batch size", options=[64, 128, 256, 512], value=256)

    if st.button("🚀 Start Training", type="primary"):
        with st.spinner("Training in progress — this can take a few minutes..."):
            from src.train import train_model  # local import: keeps TF out of fast pages

            model, history = train_model(epochs=epochs, batch_size=batch_size)
            final_val_loss = float(history.history["val_loss"][-1])
            save_model_metadata(
                model_version="ann_v1",
                epochs_trained=len(history.history["loss"]),
                final_val_loss=final_val_loss,
                metrics={k: float(v[-1]) for k, v in history.history.items()},
            )
        st.success(f"Training complete. Final validation loss: {final_val_loss:.4f}")
        st.image(str(REPORTS_DIR / "training_history.png"), caption="Training History")

    st.subheader("Training Run History")
    model_history = get_model_history()
    if model_history:
        st.dataframe(pd.DataFrame(model_history).drop(columns=["metrics"], errors="ignore"), use_container_width=True)
    else:
        st.info("No training runs logged yet.")

    st.subheader("Evaluate Current Model")
    if st.button("📊 Run Evaluation"):
        from src.evaluate import run_evaluation

        with st.spinner("Evaluating..."):
            report = run_evaluation()
        for head, metrics in report.items():
            with st.expander(head):
                st.json({k: v for k, v in metrics.items() if k != "confusion_matrix"})
        img_col1, img_col2 = st.columns(2)
        if (REPORTS_DIR / "roc_curves.png").exists():
            img_col1.image(str(REPORTS_DIR / "roc_curves.png"), caption="ROC Curves")
        if (REPORTS_DIR / "confusion_matrices.png").exists():
            img_col2.image(str(REPORTS_DIR / "confusion_matrices.png"), caption="Confusion Matrices")


# ==========================================================================
# PAGE: Predictions
# ==========================================================================
elif page == "Predictions":
    st.title("Predictions")

    if not MODEL_PATH.exists():
        st.warning("No trained model found. Visit **Train Model** first.")
    else:
        tab1, tab2 = st.tabs(["Single Employee", "Batch Upload"])

        with tab1:
            with st.form("single_prediction_form"):
                c1, c2, c3 = st.columns(3)
                department = c1.selectbox("Department", ["Engineering", "Product", "Design", "Data Science", "QA", "DevOps", "Sales", "Marketing", "Customer Support", "HR"])
                team_size = c2.number_input("Team Size", 1, 50, 8)
                employee_id = c3.text_input("Employee ID (optional)", "")

                c4, c5, c6 = st.columns(3)
                daily_messages = c4.number_input("Daily Messages", 0, 200, 40)
                meeting_hours = c5.number_input("Meeting Hours / week", 0.0, 40.0, 6.0)
                working_hours = c6.number_input("Working Hours / day", 4.0, 18.0, 9.0)

                c7, c8, c9 = st.columns(3)
                weekend_work = c7.number_input("Weekend Work (hrs)", 0.0, 20.0, 1.0)
                response_time = c8.number_input("Avg Response Time (min)", 0.0, 300.0, 40.0)
                stress_index = c9.slider("Stress Index", 0, 100, 40)

                c10, c11, c12 = st.columns(3)
                positive_sentiment = c10.slider("Positive Sentiment", 0.0, 1.0, 0.55)
                negative_sentiment = c11.slider("Negative Sentiment", 0.0, 1.0, 0.30)
                task_completion_rate = c12.slider("Task Completion Rate", 0.0, 1.0, 0.80)

                c13, c14, c15 = st.columns(3)
                commit_frequency = c13.number_input("Commit Frequency / week", 0.0, 40.0, 6.0)
                jira_updates = c14.number_input("Jira Updates / week", 0.0, 40.0, 8.0)
                code_reviews = c15.number_input("Code Reviews / week", 0.0, 30.0, 5.0)

                c16, c17, c18 = st.columns(3)
                reopened_tasks = c16.number_input("Reopened Tasks", 0.0, 20.0, 1.0)
                communication_score = c17.slider("Communication Score", 0, 100, 65)
                manager_feedback = c18.slider("Manager Feedback (1-10)", 1.0, 10.0, 7.0)

                peer_feedback = st.slider("Peer Feedback (1-10)", 1.0, 10.0, 7.0)

                submitted = st.form_submit_button("🔮 Predict", type="primary")

            if submitted:
                payload = {
                    "department": department,
                    "team_size": team_size,
                    "daily_messages": daily_messages,
                    "positive_sentiment": positive_sentiment,
                    "negative_sentiment": negative_sentiment,
                    "meeting_hours": meeting_hours,
                    "working_hours": working_hours,
                    "weekend_work": weekend_work,
                    "response_time": response_time,
                    "commit_frequency": commit_frequency,
                    "jira_updates": jira_updates,
                    "code_reviews": code_reviews,
                    "reopened_tasks": reopened_tasks,
                    "task_completion_rate": task_completion_rate,
                    "stress_index": stress_index,
                    "communication_score": communication_score,
                    "manager_feedback": manager_feedback,
                    "peer_feedback": peer_feedback,
                }
                with st.spinner("Running inference..."):
                    prediction = predict_single(payload)
                    bundle = generate_recommendations(prediction)
                    save_prediction(
                        prediction, raw_input=payload, recommendations=bundle.as_list(),
                        employee_id=employee_id or None, department=department,
                    )

                st.session_state["last_prediction"] = prediction
                st.session_state["last_employee_id"] = employee_id or "N/A"
                st.session_state["last_department"] = department

                st.subheader("Results")
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Burnout", f"{prediction['burnout_level']:.1f}", prediction["burnout_risk_level"])
                m2.metric("Conflict Prob.", f"{prediction['conflict_probability']*100:.1f}%", prediction["conflict_risk_level"])
                m3.metric("Delay Prob.", f"{prediction['delivery_delay_probability']*100:.1f}%", prediction["delivery_delay_risk_level"])
                m4.metric("Morale", f"{prediction['morale_score']:.1f}", prediction["morale_level"])
                m5.metric("Productivity", f"{prediction['productivity_score']:.1f}", prediction["productivity_level"])
                m6.metric("Collaboration", f"{prediction['collaboration_score']:.1f}", prediction["collaboration_level"])

                st.subheader("Recommendations")
                for rec in bundle.sorted_by_priority():
                    st.markdown(f"**[{rec.priority}] {rec.category}** — {rec.message}")

                if st.button("📄 Generate PDF Report"):
                    with st.spinner("Building PDF..."):
                        pdf_path = generate_pdf_report(prediction, employee_id=employee_id or "N/A", department=department)
                        save_report_record("prediction_pdf", str(pdf_path), employee_id=employee_id or None)
                    with open(pdf_path, "rb") as f:
                        st.download_button("⬇️ Download Report", f.read(), Path(pdf_path).name, "application/pdf")

        with tab2:
            st.write("Upload a CSV of employees (same raw schema as the synthetic dataset) to score in bulk.")
            batch_file = st.file_uploader("Upload CSV", type=["csv"], key="batch_upload")
            if batch_file is not None:
                batch_df = pd.read_csv(batch_file)
                missing_cols = [c for c in REQUIRED_RAW_FIELDS if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing required columns: {missing_cols}")
                else:
                    with st.spinner("Scoring batch..."):
                        results = predict_batch(batch_df)
                    st.success(f"Scored {len(results)} records.")
                    st.dataframe(results, use_container_width=True)
                    st.download_button(
                        "⬇️ Download Scored CSV",
                        results.to_csv(index=False).encode("utf-8"),
                        "teampulse_batch_predictions.csv",
                        "text/csv",
                    )


# ==========================================================================
# PAGE: Team Analytics
# ==========================================================================
elif page == "Team Analytics":
    st.title("Team Analytics")

    if df_raw.empty:
        st.warning("No dataset found. Go to **Settings** to generate it first.")
    else:
        department = st.selectbox("Department", ["All"] + sorted(df_raw["department"].unique().tolist()))
        subset = df_raw if department == "All" else df_raw[df_raw["department"] == department]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Headcount", len(subset))
        c2.metric("Avg Burnout", f"{subset['burnout_level'].mean():.1f}")
        c3.metric("Conflict Rate", f"{subset['conflict_label'].mean()*100:.1f}%")
        c4.metric("Avg Collaboration", f"{subset['collaboration_score'].mean():.1f}")

        st.plotly_chart(
            viz.collaboration_network(df_raw, department=None if department == "All" else department, max_nodes=40),
            use_container_width=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(viz.scatter_plot(subset, "collaboration_score", "productivity_score", color="burnout_level"), use_container_width=True)
        with col2:
            st.plotly_chart(viz.violin_plot(subset if department == "All" else df_raw, "department", "collaboration_score"), use_container_width=True)


# ==========================================================================
# PAGE: Explain AI
# ==========================================================================
elif page == "Explain AI":
    st.title("Explainable AI (SHAP)")

    if not MODEL_PATH.exists():
        st.warning("No trained model found. Visit **Train Model** first.")
    else:
        target = st.selectbox("Prediction head to explain", BINARY_TARGETS + REGRESSION_TARGETS, index=REGRESSION_TARGETS.index("burnout_level") + len(BINARY_TARGETS))
        n_samples = st.slider("Number of samples to explain", 5, 50, 15)

        if st.button("🔍 Generate Explanations", type="primary"):
            with st.spinner("Computing SHAP values — this may take a minute..."):
                explain_predictions(target=target, n_samples=n_samples)
            st.success("Explanations generated.")

        cols = st.columns(2)
        plot_files = {
            "Feature Importance": EXPLAIN_DIR / f"{target}_feature_importance.png",
            "Summary Plot": EXPLAIN_DIR / f"{target}_summary.png",
            "Waterfall Plot": EXPLAIN_DIR / f"{target}_waterfall.png",
            "Decision Plot": EXPLAIN_DIR / f"{target}_decision.png",
            "Force Plot": EXPLAIN_DIR / f"{target}_force.png",
        }
        for i, (label, path) in enumerate(plot_files.items()):
            with cols[i % 2]:
                st.subheader(label)
                if path.exists():
                    st.image(str(path))
                else:
                    st.info("Not generated yet — click 'Generate Explanations' above.")


# ==========================================================================
# PAGE: Reports
# ==========================================================================
elif page == "Reports":
    st.title("Reports")

    if "last_prediction" in st.session_state:
        st.subheader("Generate Report for Last Prediction")
        if st.button("📄 Generate PDF for Last Prediction"):
            with st.spinner("Building PDF..."):
                pdf_path = generate_pdf_report(
                    st.session_state["last_prediction"],
                    employee_id=st.session_state.get("last_employee_id", "N/A"),
                    department=st.session_state.get("last_department", "N/A"),
                )
                save_report_record("prediction_pdf", str(pdf_path), employee_id=st.session_state.get("last_employee_id"))
            with open(pdf_path, "rb") as f:
                st.download_button("⬇️ Download Report", f.read(), Path(pdf_path).name, "application/pdf")
    else:
        st.info("Run a prediction on the **Predictions** page first to generate a report.")

    st.subheader("Report History")
    reports = get_report_history()
    if reports:
        for r in reports:
            col1, col2 = st.columns([4, 1])
            col1.write(f"**{r['report_type']}** — {r['timestamp']} — {r.get('employee_id') or 'N/A'}")
            file_path = Path(r["file_path"])
            if file_path.exists():
                with open(file_path, "rb") as f:
                    col2.download_button("Download", f.read(), file_path.name, "application/pdf", key=f"dl_{r['id']}")
    else:
        st.info("No reports generated yet.")


# ==========================================================================
# PAGE: Settings
# ==========================================================================
elif page == "Settings":
    st.title("Settings")

    st.subheader("Dataset")
    st.write(f"Raw dataset: `{RAW_DATA_PATH}` — {'✅ exists' if RAW_DATA_PATH.exists() else '❌ missing'}")
    st.write(f"Processed dataset: `{PROCESSED_DATA_PATH}` — {'✅ exists' if PROCESSED_DATA_PATH.exists() else '❌ missing'}")
    if st.button("🔄 Regenerate Synthetic Dataset (52,000 rows)"):
        from src.data_generator import generate_dataset, save_dataset

        with st.spinner("Generating dataset..."):
            dataset = generate_dataset()
            save_dataset(dataset)
        st.cache_data.clear()
        st.success(f"Generated {len(dataset):,} rows.")

    st.subheader("Model")
    st.write(f"Model file: `{MODEL_PATH}` — {'✅ exists' if MODEL_PATH.exists() else '❌ missing'}")

    st.subheader("Appearance")
    st.write(f"Current theme: **{st.session_state.theme}** (also switchable from the sidebar)")

    st.subheader("About This Instance")
    st.json(
        {
            "prediction_targets": ALL_TARGETS,
            "required_input_fields": REQUIRED_RAW_FIELDS,
            "database_path": str(Path("database/teampulse.db").resolve()),
        }
    )


# ==========================================================================
# PAGE: About
# ==========================================================================
elif page == "About":
    st.title("About TeamPulse AI")
    st.markdown(
        """
TeamPulse AI is an enterprise-grade decision-support system that uses a multi-output
Artificial Neural Network to model workplace collaboration health from real activity
signals — communication patterns, workload, delivery cadence, and feedback — rather
than relying on sentiment analysis alone.

**Predicted outcomes**
- Team Conflict Probability
- Employee Burnout Risk
- Productivity Decline
- Collaboration Health Score
- Delivery Delay Probability
- Team Morale Score

**Tech stack**: TensorFlow/Keras · Streamlit · FastAPI · SQLite · SHAP · Plotly

**Disclaimer**: All predictions are model-derived estimates meant to support — not
replace — human judgement in people-management decisions.
"""
    )
    st.caption(f"Session started: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
