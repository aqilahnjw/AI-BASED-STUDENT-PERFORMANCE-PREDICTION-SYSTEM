import streamlit as st
import pandas as pd
from PIL import Image
import matlab.engine
import matlab
import os


# --- PAGE CONFIG ----------------------------------------------------
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# --- GLOBAL DASHBOARD STYLES ----------------------------------------
st.markdown(
    """
<style>
/* ===============================
   Layout & base styling
   =============================== */

/* App background */
[data-testid="stAppViewContainer"] {
    background: #c2d8db;
}

/* Remove default top padding */
.block-container {
    padding-top: 3rem;      /* more space so logo isn’t cut */
    padding-bottom: 2rem;
}

/* center Streamlit images */
[data-testid="stImage"] img {
    display: block;
    margin-left: auto;
    margin-right: auto;
}

/* Dashboard header */
.dashboard-header {
    background: #283e51;     /* <-- SOLID COLOR */
    padding: 18px 28px;
    border-radius: 18px;
    box-shadow: 0 16px 32px rgba(0, 0, 0, 0.35);
    margin-bottom: 1.2rem;
    display: flex;
    flex-direction: column;
    gap: 6px;
}

.dashboard-title {
    font-size: 36px;
    font-weight: 800;
    letter-spacing: 0.06em;
    margin: 0;
}

.dashboard-subtitle {
    font-size: 15px;
    margin: 0;
}

/* Generic card */
.card {
    background: #111827;
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: 0 10px 22px rgba(0, 0, 0, 0.45);
    border: 1px solid rgba(148, 163, 184, 0.25);
}

/* Input card */
.input-card-title {
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 10px;
}

/* Prediction card */
.result-card {
    margin-top: 20px;
    padding: 24px 26px;
    border-radius: 18px;
    background: linear-gradient(135deg, #111827, #020617);
    box-shadow: 0 20px 35px rgba(0, 0, 0, 0.6);
    border: 1px solid rgba(148, 163, 184, 0.4);
}

.result-pill {
    display: inline-flex;
    align-items: center;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
    margin-left: 8px;
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.5);
}

.result-label {
    font-size: 32px;
    font-weight: 800;
    margin: 0;
}

.result-section-title {
    font-size: 15px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 4px;
}

/* Small stat cards (for analysis) */
.stat-card {
    background: #020617;
    border-radius: 16px;
    padding: 14px 16px;
    border: 1px solid rgba(148, 163, 184, 0.4);
    box-shadow: 0 14px 28px rgba(0, 0, 0, 0.55);
}

.stat-label {
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.12em;
}

.stat-value {
    font-size: 22px;
    font-weight: 800;
    margin-top: 2px;
}

.stat-chip {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid rgba(148, 163, 184, 0.4);
}

/* Tabs text size */
button[data-baseweb="tab"] > div[data-testid="stMarkdownContainer"] p {
    font-size: 14px;
}


/* ===============================
   Light blue accents where needed
   =============================== */

/* 1) Number input text + +/- icons */
.stNumberInput input[type="number"] {
    color: #d7e6ef !important;          /* light blue text */
}

.stNumberInput input::placeholder {
    color: #a8c8d6 !important;          /* softer light blue */
}

/* plus/minus buttons – text and SVG icons */
.stNumberInput button {
    color: #d7e6ef !important;
}

.stNumberInput button svg {
    fill: #d7e6ef !important;
    stroke: #d7e6ef !important;
}

/* 2) Predict Performance button text + icon */
.stButton button,
.stButton > button,
button[kind="primary"],
button[kind="secondary"] {
    color: #d7e6ef !important;          /* light blue text */
}

.stButton button span {
    color: #d7e6ef !important;          /* if text wrapped in span */
}

.stButton button svg {
    fill: #d7e6ef !important;           /* light blue emoji/icon if SVG */
}

/* 3) Top dark-blue header text */
.dashboard-header * {
    color: #d7e6ef !important;          /* default light blue in header */
}

/* Make main title slightly brighter than subtitle */
.dashboard-header .dashboard-title {
    color: #e7f4ff !important;          /* bright icy-blue */
}

.dashboard-header .dashboard-subtitle {
    color: #d7e6ef !important;          /* softer icy-blue */
}

/* ===============================
   Match input pills + button to top dark-blue pill
   =============================== */

/* Use same dark blue as the header bar */
:root {
    --pill-dark: #283e51;
}

/* Big number-input "pills" */
.stNumberInput > div {
    background-color: var(--pill-dark) !important;
    border-radius: 999px !important;   /* keep pill shape */
}

/* Keep the actual input field transparent so it blends with the pill */
.stNumberInput input[type="number"] {
    background-color: transparent !important;
}

/* Predict Performance button pill */
.stButton button {
    background-color: var(--pill-dark) !important;
    border-radius: 999px !important;
    border: 1px solid rgba(0, 0, 0, 0.25);
}

/* Make file-uploader text visible */
[data-testid="stFileUploaderDropzone"] * {
    color: #d7e6ef !important;
}
[data-testid="stFileUploaderDropzone"] a {
    color: #d7e6ef !important;
    text-decoration: underline;
}

</style>

""",
    unsafe_allow_html=True
)


# --- UTP LOGO -------------------------------------------------------
st.image("UTPLogo.svg", width=300)   # adjust width as you like


# Dashboard header (title + subtitle)
st.markdown(
    """
<div class="dashboard-header">
  <p class="dashboard-title">AI-BASED STUDENT PERFORMANCE PREDICTION SYSTEM</p>
  <p class="dashboard-subtitle">
    This dashboard estimates coursework performance using a MATLAB ANFIS fuzzy model
    based on attendance, assignment marks, and test marks.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

# --- MATLAB ENGINE SETUP -------------------------------------------
def get_matlab_engine():
    if "matlab_eng" not in st.session_state:
        eng = matlab.engine.start_matlab()

        # Set MATLAB current folder to where this app and FIS are
        base_dir = os.path.dirname(os.path.abspath(__file__))
        eng.cd(base_dir, nargout=0)

        st.session_state["matlab_eng"] = eng

    return st.session_state["matlab_eng"]


# --- FUZZY PREDICTION VIA MATLAB WRAPPER ---------------------------
def fuzzy_prediction(attendance, assignment, test_marks):
    eng = get_matlab_engine()

    # MATLAB function predictStudentPerformance(att, assign, test)
    m_label, m_score = eng.predictStudentPerformance(
        float(attendance),
        float(assignment),
        float(test_marks),
        nargout=2
    )

    label = str(m_label)
    score = float(m_score)

    return label, score


# --- SESSION STATE DEFAULTS ----------------------------------------
if "prediction" not in st.session_state:
    st.session_state["prediction"] = None
if "prediction_score" not in st.session_state:
    st.session_state["prediction_score"] = None
if "last_inputs" not in st.session_state:
    st.session_state["last_inputs"] = None


# --- TABS -----------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📥 Input", "📊 Results", "📈 Analysis"])


# --- TAB 1: INPUT (dashboard-style card) ---------------------------
with tab1:
    col_left, col_right = st.columns([2, 1.3])

    with col_left:
        st.markdown('<div class="input-card-title">Enter Student Data</div>', unsafe_allow_html=True)
        st.markdown(
            "<p style='color:#283e51; font-size:14px;'>"
            "Simulate a student's coursework profile. Then click "
            "<b>Predict Performance</b> to view the fuzzy and baseline scores."
            "</p>",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Assessment")
            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.00,
                max_value=100.00,
                value=70.00,
                step=0.01,
                format="%.2f",
            )
            assignment = st.number_input(
                "Assignment Marks (%)",
                min_value=0.00,
                max_value=100.00,
                value=75.00,
                step=0.01,
                format="%.2f",
            )

        with col2:
            st.subheader("Test Performance")
            test_marks = st.number_input(
                "Test Marks (%)",
                min_value=0.00,
                max_value=100.00,
                value=70.00,
                step=0.01,
                format="%.2f",
            )
            st.caption(
                "Tip: Higher test marks usually indicate better understanding and preparation."
            )

        st.markdown("<hr style='border:0.5px solid #1f2933;'>", unsafe_allow_html=True)

        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 1])
        with btn_col2:
            predict_clicked = st.button("🔮 Predict Performance", use_container_width=True)

        if predict_clicked:
            label, score = fuzzy_prediction(attendance, assignment, test_marks)

            st.session_state["prediction"] = label
            st.session_state["prediction_score"] = score
            st.session_state["last_inputs"] = {
                "attendance": attendance,
                "assignment": assignment,
                "test_marks": test_marks,
            }

            st.success("Prediction generated! Open the **Results** tab to view the dashboard.")


    # Right column: small explanation card
    with col_right:
        st.markdown(
            """
<p style="color:#283e51; font-weight:700; font-size:16px; margin-bottom:4px;">
How the model works
</p>
<p style="color:#283e51; font-size:13px;">
• <b>Baseline score</b> is a simple weighted formula:<br>
&nbsp;&nbsp;0.2 × Attendance + 0.3 × Assignment + 0.5 × Test.<br><br>
• <b>Fuzzy score</b> is generated by the MATLAB ANFIS model, which learns
non-linear patterns from historical student data.<br><br>
• Both scores are mapped into performance categories: <b>At-Risk</b>, <b>Average</b>, or <b>Good</b>.
</p>
""",
            unsafe_allow_html=True,
        )


# --- TAB 2: RESULTS (dashboard-style result card) ------------------
with tab2:
    st.subheader("Prediction Output")

    if st.session_state["prediction"] is None:
        st.info("No prediction yet. Go to the **Input** tab to generate one.")
    else:
        pred = st.session_state["prediction"]
        inputs = st.session_state["last_inputs"]

        score = st.session_state.get("prediction_score")
        score_text = f"{score:.2f}" if score is not None else "N/A"

        # Baseline score + category (using same rule as MATLAB wrapper)
        baseline_score = (
            0.2 * inputs["attendance"]
            + 0.3 * inputs["assignment"]
            + 0.5 * inputs["test_marks"]
        )
        baseline_text = f"{baseline_score:.2f}"

        if baseline_score < 50:
            baseline_cat = "At-Risk"
        elif baseline_score < 75:
            baseline_cat = "Average"
        else:
            baseline_cat = "Good"

        # Decide accent color based on fuzzy category
        if pred == "Good":
            color = "#3EC04F"   # green
            emoji = "✅"
        elif pred == "Average":
            color = "#d3a239"   # yellow
            emoji = "🟡"
        else:
            color = "#9c3a3a"   # red
            emoji = "‼️"


        # Header row
        st.markdown(
    f"""
<div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:12px;">
  <div>
    <p class="result-label" style="color:{color}; display:flex; align-items:center; gap:10px;">
      <span>{emoji}</span>
      <span>{pred}</span>
      <span class="result-pill">Fuzzy Category</span>
    </p>
    <p style="color:#283e51; font-size:13px; margin-top:2px;">
      Based on ANFIS fuzzy model trained from DIM coursework dataset.
    </p>
  </div>
</div>
""",
    unsafe_allow_html=True,
)



        # 2-column layout inside card: left = inputs, right = scores
        inner_col1, inner_col2 = st.columns([1.3, 1])

        with inner_col1:
            st.markdown('<p class="result-section-title">Input Summary</p>', unsafe_allow_html=True)
            st.markdown(
                f"""
<p style="color:#283e51; font-size:14px;">
Attendance: <b>{inputs['attendance']:.2f}%</b><br>
Assignment Marks: <b>{inputs['assignment']:.2f}%</b><br>
Test Marks: <b>{inputs['test_marks']:.2f}%</b>
</p>
""",
                unsafe_allow_html=True,
            )

        with inner_col2:
            st.markdown('<p class="result-section-title">Score Comparison</p>', unsafe_allow_html=True)
            st.markdown(
                f"""
<p style="color:#a9adb0; font-size:14px; margin-bottom:6px;">
<b>Fuzzy Output (Final Score)</b><br>
<span style="font-size:22px; font-weight:800; color:{color};">{score_text}</span>
<span class="result-pill">Category: {pred}</span>
</p>

<p style="color:#a9adb0; font-size:14px; margin-top:14px;">
<b>Baseline Score</b><br>
<span style="font-size:22px; font-weight:700; color:#8b5cf6;">{baseline_text}</span>
<span class="result-pill">Category: {baseline_cat}</span>
</p>
""",
                unsafe_allow_html=True,
            )

        st.markdown(
            """
<p style="color:#283e51; font-size:13px; margin-top:18px;">
<i>
Fuzzy scores are produced by the MATLAB ANFIS model
(<code>student_performance_anfis.fis</code>). Baseline score is computed using
0.2×Attendance + 0.3×Assignment + 0.5×Test.
</i>
</p>
""",
            unsafe_allow_html=True,
        )



# --- TAB 3: ANALYSIS (lecturer dataset dashboard) ------------------
with tab3:
    st.subheader("Lecturer Dataset Analysis")

    st.write("Upload an Excel file containing student performance data:")

    uploaded = st.file_uploader("Upload .xlsx file", type=["xlsx"])

    if uploaded is not None:
        df = pd.read_excel(uploaded)

        st.markdown(
            "<p style='color:#283e51; font-weight:600; margin-bottom:6px;'>Preview of Uploaded Data</p>",
            unsafe_allow_html=True,
        )
        st.dataframe(df.head(), use_container_width=True)

        required_cols = ["CAttendance", "CAssignment", "CTest"]

        if not all(col in df.columns for col in required_cols):
            st.error(f"Excel must contain the following columns: {required_cols}")
        else:
            st.success("Columns detected successfully. Generating predictions...")

            results = []

            for _, row in df.iterrows():
                att = float(row["CAttendance"])
                ass = float(row["CAssignment"])
                test = float(row["CTest"])

                # 1) Baseline score
                baseline_score = 0.2 * att + 0.3 * ass + 0.5 * test
                if baseline_score < 50:
                    baseline_cat = "At-Risk"
                elif baseline_score < 75:
                    baseline_cat = "Average"
                else:
                    baseline_cat = "Good"

                # 2) Fuzzy prediction
                pred_label, pred_score = fuzzy_prediction(att, ass, test)

                results.append(
                    {
                        "Baseline Score": baseline_score,
                        "Baseline Category": baseline_cat,
                        "Predicted Score (Fuzzy)": pred_score,
                        "Predicted Category (Fuzzy)": pred_label,
                    }
                )

            results_df = pd.DataFrame(results)
            df_out = pd.concat([df.reset_index(drop=True), results_df], axis=1)

            # --- Top summary cards ---------------------------------
            total_students = len(df_out)
            at_risk_fuzzy = (df_out["Predicted Category (Fuzzy)"] == "At-Risk").sum()
            avg_fuzzy = (df_out["Predicted Category (Fuzzy)"] == "Average").sum()
            good_fuzzy = (df_out["Predicted Category (Fuzzy)"] == "Good").sum()

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                
                st.markdown('<div class="stat-label">Total students</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="stat-value">{total_students}</div>', unsafe_allow_html=True)
                st.markdown('<div class="stat-chip">Records in dataset</div>', unsafe_allow_html=True)

            with c2:
                st.markdown('<div class="stat-label">At-Risk (Fuzzy)</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="stat-value" style="color:#fb7185;">{at_risk_fuzzy}</div>',
                            unsafe_allow_html=True)
                st.markdown('<div class="stat-chip">Needs early intervention</div>', unsafe_allow_html=True)

            with c3:
                st.markdown('<div class="stat-label">Average (Fuzzy)</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="stat-value" style="color:#facc15;">{avg_fuzzy}</div>',
                            unsafe_allow_html=True)
                st.markdown('<div class="stat-chip">Monitor progress</div>', unsafe_allow_html=True)

            with c4:
                st.markdown('<div class="stat-label">Good (Fuzzy)</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="stat-value" style="color:#4ade80;">{good_fuzzy}</div>',
                            unsafe_allow_html=True)
                st.markdown('<div class="stat-chip">Performing well</div>', unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # --- Detailed table ------------------------------------
            st.markdown(
                "<p style='color:#283e51; font-weight:600; margin-bottom:6px;'>"
                "Prediction Results for All Students</p>",
                unsafe_allow_html=True,
            )
            st.dataframe(df_out, use_container_width=True)

            # --- Charts & at-risk list -----------------------------
            chart_col, risk_col = st.columns([1.2, 1])

            with chart_col:
                st.markdown(
                    "<p style='color:#283e51; font-weight:600; margin-bottom:6px;'>"
                    "Fuzzy Category Distribution</p>",
                    unsafe_allow_html=True,
                )
                summary = (
                    df_out["Predicted Category (Fuzzy)"]
                    .value_counts()
                    .rename_axis("Category")
                    .reset_index(name="Count")
                )
                st.bar_chart(summary, x="Category", y="Count")

            with risk_col:
                st.markdown(
                    "<p style='color:#283e51; font-weight:600; margin-bottom:6px;'>"
                    "Students Requiring Attention (At-Risk, Fuzzy)</p>",
                    unsafe_allow_html=True,
                )
                at_risk_df = df_out[df_out["Predicted Category (Fuzzy)"] == "At-Risk"]
                st.dataframe(at_risk_df, use_container_width=True, height=260)


# --- FOOTER ----------------------------------------------------------
st.markdown(
    """
<hr>
<p style='text-align:center; font-size:14px; color:#888888;'>
Developed by Group 25 — Adnin, Aqilah, Reefqie, Adrianahafiy
</p>
""",
    unsafe_allow_html=True,
)
