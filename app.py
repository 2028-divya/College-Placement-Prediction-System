
import streamlit as st
import pandas as pd
import sys
import json
import io
import altair as alt
from pathlib import Path
import textwrap
from src.training_recommendations import add_training_recommendations
from src.data_quality import analyze_data_quality
from src.analytics import (
    get_cgpa_distribution,
    get_cgpa_placement_analysis,
    get_academic_performance_categories,
    get_skill_average_scores,
    get_skill_performance_categories,
    get_skill_gap_analysis,
    get_skill_training_priority,
    get_placement_probability_analysis
)
from src.explainability import (
    explain_prediction,
    get_top_contributors
)
from src.company_drive import (
    DEFAULT_COMPANY_CRITERIA,
    evaluate_company_drive,
    get_company_drive_summary,
    get_skill_development_recommendations,
    get_targeted_training_recommendation
)


BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

REPORT_PATH = BASE_DIR / "reports" / "model_evaluation.json"
COMPARISON_PATH = BASE_DIR / "reports" / "model_comparison.json"

with open(REPORT_PATH, "r") as file:
    evaluation = json.load(file)

with open(COMPARISON_PATH, "r") as file:
    comparison = json.load(file)

from src.predict import predict_placements

st.set_page_config(
    page_title="College Placement Prediction System",
    page_icon="🎓",
    layout="wide"
)


# Welcome Screen
if "dashboard_entered" not in st.session_state:
    st.session_state.dashboard_entered = False

if not st.session_state.dashboard_entered:


    st.html(
        """
        <style>
        [data-testid="stSidebar"] {
            display: none;
        }

        .welcome-screen {
            min-height: 82vh;
            display: flex;
            align-items: center;
            position: relative;
            overflow: hidden;
            padding: 45px 5%;
            background:
                radial-gradient(ellipse at 82% 48%, #12364b 0%, transparent 42%),
                radial-gradient(ellipse at 8% 5%, #103c42 0%, transparent 35%),
                #0B0F14;
        }

        .welcome-screen::before {
            content: "";
            position: absolute;
            width: 480px;
            height: 480px;
            right: 5%;
            top: 12%;
            border: 1px solid rgba(86,180,169,.15);
            border-radius: 50%;
            box-shadow: 0 0 90px rgba(35,190,190,.08);
            animation: orbit 18s linear infinite;
        }

        .welcome-content {
            width: 55%;
            position: relative;
            z-index: 2;
            animation: reveal .9s ease-out both;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 35px;
        }

        .brand-mark {
            width: 64px;
            height: 64px;
            border-radius: 18px;
            display: grid;
            place-items: center;
            background: linear-gradient(145deg, #1b5260, #12303c);
            border: 1px solid #327e82;
            color: #56D6C5;
            font-size: 27px;
        }

        .logo-symbol {
            position: relative;
            width: 48px;
            height: 48px;
        }

        .logo-cap {
            position: absolute;
            top: 2px;
            left: 4px;
            width: 34px;
            height: 19px;
            background: #56D6C5;
            clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%);
        }

        .logo-base {
            position: absolute;
            top: 17px;
            left: 11px;
            width: 20px;
            height: 11px;
            border: 2px solid #E2E8EE;
            border-top: 0;
            border-radius: 0 0 10px 10px;
        }

        .logo-bars {
            position: absolute;
            bottom: 1px;
            left: 9px;
            display: flex;
            align-items: flex-end;
            gap: 4px;
        }

        .logo-bars span {
            width: 4px;
            background: #56D6C5;
            border-radius: 2px;
        }

        .logo-bars span:nth-child(1) { height: 8px; }
        .logo-bars span:nth-child(2) { height: 13px; }
        .logo-bars span:nth-child(3) { height: 18px; }

        .logo-tassel {
            position: absolute;
            top: 11px;
            right: 1px;
            width: 2px;
            height: 13px;
            background: #D6A85F;
        }

        .brand-mark svg {
            display: block !important;
            width: 48px !important;
            height: 48px !important;
            visibility: visible !important;
            opacity: 1 !important;
            overflow: visible;
        }

        .brand-mark svg path,
        .brand-mark svg rect,
        .brand-mark svg circle {
            visibility: visible !important;
            opacity: 1 !important;
        }

        .brand-name {
            color: #E2E8EE;
            font-size: 19px;
            font-weight: 700;
            letter-spacing: .3px;
        }

        .brand-subtitle {
            color: #8DA4B4;
            font-size: 11px;
            letter-spacing: 2.5px;
            margin-top: 4px;
        }

        .brand {
            cursor: default;
            transition: transform .35s ease;
        }

        .brand:hover {
            transform: translateY(-4px);
        }

        .brand-mark {
            transition: transform .4s ease, box-shadow .4s ease;
        }

        .brand:hover .brand-mark {
            transform: rotate(-8deg) scale(1.1);
            box-shadow: 0 0 25px rgba(86, 214, 197, .35);
        }

        .brand-name {
            transition: color .3s ease, letter-spacing .3s ease;
        }

        .brand:hover .brand-name {
            color: #56D6C5;
            letter-spacing: 1px;
        }

        .brand-subtitle {
            transition: color .3s ease;
        }

        .brand:hover .brand-subtitle {
            color: #56B4A9;
        }

        .eyebrow {
            color: #56B4A9;
            font-size: 14px;
            letter-spacing: 2.5px;
            font-weight: 650;
            margin-bottom: 20px;
            text-transform: uppercase;
        }

        .hero-title {
            color: #E8EEF4;
            font-size: clamp(40px, 4.5vw, 62px);
            font-weight: 700;
            line-height: 1.12;
            letter-spacing: -1.8px;
            max-width: 700px;
        }

        .hero-title span {
            color: #56C7BA;
        }

        .hero-description {
            color: #AAB8C5;
            font-size: 15px;
            line-height: 1.75;
            max-width: 560px;
            margin-top: 24px;
        }

        .feature-row {
            display: flex;
            flex-wrap: wrap;
            gap: 22px;
            margin-top: 36px;
        }

        .feature {
            color: #C5D1DA;
            font-size: 13px;
            font-weight: 450;
            display: flex;
            align-items: center;
            gap: 9px;
            transition: color .25s ease, transform .25s ease;
        }

        .feature:hover {
            color: #E8EEF4;
            transform: translateY(-2px);
        }

        .feature-symbol {
            color: #56C7BA;
            font-size: 17px;
            transition: transform .25s ease;
        }

.feature:hover .feature-symbol {
    transform: scale(1.15);
}

        .hero-visual {
            width: 45%;
            min-height: 470px;
            display: flex;
            justify-content: center;
            align-items: center;
            position: relative;
            animation: reveal 1.2s ease-out both;
        }

        .visual-glow {
            position: absolute;
            width: 310px;
            height: 310px;
            border-radius: 50%;
            background: #087b83;
            filter: blur(110px);
            opacity: .22;
        }

        .analytics-card {
            position: relative;
            width: min(390px, 90%);
            padding: 32px;
            border-radius: 22px;
            background: linear-gradient(145deg,
                rgba(29,45,59,.96),
                rgba(16,25,36,.98));
            border: 1px solid rgba(86,180,169,.28);
            box-shadow: 0 25px 80px rgba(0,0,0,.4);
            transform: rotate(-5deg);
            animation: float 5s ease-in-out infinite;
        }

        .visual-label {
            color: #9EB4C2;
            font-size: 11px;
            letter-spacing: 2px;
        }

        .visual-heading {
            color: #E8EEF4;
            font-size: 22px;
            font-weight: 650;
            letter-spacing: -.4px;
            margin-top: 12px;
        }

        .chart-bars {
            height: 170px;
            display: flex;
            align-items: end;
            gap: 15px;
            margin-top: 30px;
            border-bottom: 1px solid #49616E;
        }

        .chart-bars span {
            flex: 1;
            border-radius: 7px 7px 0 0;
            background: linear-gradient(180deg, #56D6C5, #167A85);
            box-shadow: 0 0 18px rgba(86,214,197,.16);
        }

        .chart-bars span:nth-child(1) { height: 32%; }
        .chart-bars span:nth-child(2) { height: 47%; }
        .chart-bars span:nth-child(3) { height: 43%; }
        .chart-bars span:nth-child(4) { height: 66%; }
        .chart-bars span:nth-child(5) { height: 78%; }
        .chart-bars span:nth-child(6) { height: 95%; }

        .visual-footer {
            color: #56B4A9;
            font-size: 11px;
            font-weight: 600;
            margin-top: 22px;
            letter-spacing: 1.2px;
        }


        .card-stack {
            position: relative;
            width: min(390px, 90%);
            height: 300px;
        }

        .rotating-card {
            position: absolute;
            inset: 0;
            padding: 30px;
            border-radius: 22px;
            background: linear-gradient(145deg,
                rgba(29,48,63,.99),
                rgba(18,30,43,.99));
            border: 1px solid rgba(86,180,169,.5);
            box-shadow: 0 25px 80px rgba(0,0,0,.45);
            opacity: 0;
            animation: cardCycle 15s infinite;
        }

        .rotating-card:nth-child(1) {
            animation-delay: 0s;
        }

        .rotating-card:nth-child(2) {
            animation-delay: 5s;
        }

        .rotating-card:nth-child(3) {
            animation-delay: 10s;
        }

        .card-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .card-icon {
            color: #56D6C5;
            font-size: 24px;
        }

        .card-stat {
            color: #56D6C5;
            font-size: 27px;
            font-weight: 700;
            margin-top: 25px;
        }

        .card-detail {
            color: #C0CCD6;
            font-size: 13px;
            line-height: 1.6;
            margin-top: 7px;
        }

        .card-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 9px;
            margin-top: 28px;
        }

        .card-tag {
            color: #D2E6E6;
            background: rgba(86,180,169,.14);
            border: 1px solid rgba(86,180,169,.3);
            border-radius: 20px;
            padding: 7px 11px;
            font-size: 11px;
        }

        @keyframes cardCycle {
            0% {
                opacity: 0;
                transform: translateY(18px) rotate(-3deg);
            }
            5%, 28% {
                opacity: 1;
                transform: translateY(0) rotate(-3deg);
            }
            34% {
                opacity: 0;
                transform: translateY(-18px) rotate(1deg);
            }
            100% {
                opacity: 0;
                transform: translateY(-18px) rotate(1deg);
            }
        }

        @media (max-width: 520px) {
            .welcome-screen {
                padding: 28px 6%;
            }

            .hero-title {
                font-size: clamp(34px, 9vw, 44px);
                letter-spacing: -1.2px;
            }

            .hero-description {
                font-size: 14px;
                line-height: 1.7;
            }

            .feature-row {
                gap: 16px;
                margin-top: 28px;
            }

            .hero-visual {
                min-height: 330px;
            }

            .analytics-card {
                padding: 24px;
            }

            .chart-bars {
                height: 135px;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            .rotating-card {
                animation: none;
            }

            .rotating-card:first-child {
                opacity: 1;
            }
        }


        @keyframes reveal {
            from { opacity: 0; transform: translateY(22px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes float {
            0%, 100% { transform: translateY(0) rotate(-5deg); }
            50% { transform: translateY(-13px) rotate(-3deg); }
        }

        @keyframes orbit {
            to { transform: rotate(360deg); }
        }

        @media (max-width: 850px) {
            .welcome-screen {
                flex-direction: column;
                align-items: flex-start;
                padding: 35px 7%;
            }

            .welcome-content, .hero-visual {
                width: 100%;
            }

            .brand { margin-bottom: 28px; }
            .hero-visual { min-height: 390px; }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important;
                transition: none !important;
            }
        }
        </style>

        <div class="welcome-screen">

            <div class="welcome-content">

                <div class="brand">
                    <div class="brand-mark">
                        <div class="logo-symbol">
                            <div class="logo-cap"></div>
                            <div class="logo-base"></div>
                            <div class="logo-bars">
                                <span></span>
                                <span></span>
                                <span></span>
                            </div>
                            <div class="logo-tassel"></div>
                        </div>
                    </div>
                </div>

                <div class="eyebrow">PLACEMENT CELL INTELLIGENCE</div>

                <div class="hero-title">
                    Smarter Insights.<br>
                    <span>Better Placement Decisions.</span>
                </div>

                <div class="hero-description">
                    An intelligent platform designed to help college
                    Placement Cells analyze student readiness, identify
                    skill gaps, evaluate company eligibility and make
                    data-driven placement decisions.
                </div>

                <div class="feature-row">
                    <div class="feature">
                        <span class="feature-symbol">▥</span>
                        Placement Analytics
                    </div>
                    <div class="feature">
                        <span class="feature-symbol">▣</span>
                        Company Drive Intelligence
                    </div>
                    <div class="feature">
                        <span class="feature-symbol">◈</span>
                        Student Skill Insights
                    </div>
                </div>

            </div>

            <div class="hero-visual">

            <div class="visual-glow"></div>

            <div class="card-stack">

                <div class="rotating-card">
                    <div class="card-top">
                        <div class="visual-label">PLACEMENT OVERVIEW</div>
                        <div class="card-icon">▥</div>
                    </div>
                    <div class="visual-heading">Student Readiness</div>
                    <div class="card-stat">Analytics</div>
                    <div class="card-detail">
                        Academic performance and placement insights
                    </div>
                    <div class="card-tags">
                        <span class="card-tag">CGPA Analysis</span>
                        <span class="card-tag">Placement Trends</span>
                    </div>
                </div>

                <div class="rotating-card">
                    <div class="card-top">
                        <div class="visual-label">COMPANY DRIVE</div>
                        <div class="card-icon">▣</div>
                    </div>
                    <div class="visual-heading">Eligibility Insights</div>
                    <div class="card-stat">Smart Matching</div>
                    <div class="card-detail">
                        Compare student profiles with company criteria
                    </div>
                    <div class="card-tags">
                        <span class="card-tag">Eligible Students</span>
                        <span class="card-tag">Skill Gaps</span>
                    </div>
                </div>

                <div class="rotating-card">
                    <div class="card-top">
                        <div class="visual-label">SKILL INTELLIGENCE</div>
                        <div class="card-icon">◈</div>
                    </div>
                    <div class="visual-heading">Development Priorities</div>
                    <div class="card-stat">Skill Analysis</div>
                    <div class="card-detail">
                        Identify training needs and improvement areas
                    </div>
                    <div class="card-tags">
                        <span class="card-tag">Technical Skills</span>
                        <span class="card-tag">Aptitude</span>
                    </div>
                </div>

            </div>

            </div>

        </div>
        """
    )

    # Hidden navigation trigger
    if st.button("Continue", key="welcome_navigation"):
        st.session_state.dashboard_entered = True
        st.rerun()

    # Hide the trigger button
    st.markdown(
        """
        <style>
        div[data-testid="stButton"] {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    # Keyboard and mouse navigation
    st.components.v1.html(
        """
        <script>
        (() => {
            const doc = window.parent.document;
            const win = window.parent;

            // Remove previous listeners
            if (win.__placementLandingHandlers) {
                doc.removeEventListener(
                    "keydown",
                    win.__placementLandingHandlers.key,
                    true
                );
                doc.removeEventListener(
                    "click",
                    win.__placementLandingHandlers.click,
                    true
                );
            }

            if (win.placementKeyHandler) {
                doc.removeEventListener(
                    "keydown",
                    win.placementKeyHandler,
                    true
                );
            }

            let activated = false;

            function activateDashboard() {
                if (activated) return;

                const button = [...doc.querySelectorAll("button")]
                    .find(b => b.textContent.trim() === "Continue");

                if (button) {
                    activated = true;
                    button.click();
                }
            }

            function handleKey(event) {
                if (event.repeat) return;

                if (event.code !== "Space" && event.code !== "Enter") {
                    return;
                }

                event.preventDefault();
                activateDashboard();
            }

            function handleClick(event) {
                const landing = doc.querySelector(".welcome-screen");

                if (landing && landing.contains(event.target)) {
                    activateDashboard();
                }
            }

            doc.addEventListener("keydown", handleKey, true);
            doc.addEventListener("click", handleClick, true);

            win.__placementLandingHandlers = {
                key: handleKey,
                click: handleClick
            };
        })();
        </script>
        """,
        height=0
    )

    st.stop()

    st.components.v1.html(
        """
        <script>
        (function () {
            const parentDoc = window.parent.document;
            const parentWin = window.parent;

            if (parentWin.placementKeyHandler) {
                parentDoc.removeEventListener(
                    "keydown",
                    parentWin.placementKeyHandler,
                    true
                );
            }

            const handler = function(event) {
                if (event.repeat) return;

                const target = event.target;

                if (
                    target &&
                    (
                        target.isContentEditable ||
                        ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)
                    )
                ) return;

                const button = parentDoc.querySelector(
                    'button[kind="secondary"]'
                );

                if (button) {
                    event.preventDefault();
                    button.click();
                }
            };

            parentWin.placementKeyHandler = handler;

            parentDoc.addEventListener("keydown", handler, true);
        })();
        </script>
        """,
        height=0
    )

    st.stop()



st.title("🎓 College Placement Prediction System")
st.caption("Placement Cell Analytics Dashboard")

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #171E26;
        border: 1px solid #293642;
        padding: 16px;
        border-radius: 12px;
    }

    [data-testid="stMetricLabel"] {
        color: #AAB8C5;
        font-size: 14px;
    }

    [data-testid="stMetricValue"] {
        color: #56B4A9;
        font-size: 27px;
        font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.divider()

# Dashboard Navigation
st.sidebar.title("🎓 Placement Dashboard")

selected_page = st.sidebar.radio(
    "Navigate to",
    [
        "Overview",
        "Company Drive Intelligence",
        "Placement Intelligence",
        "What-If Simulator",
        "Student Support",
        "Training Recommendations",
        "Academic Analytics",
        "Skill Gap Analytics",
        "Model Performance"
    ]
)
st.sidebar.divider()

# Required model features
REQUIRED_COLUMNS = [
    "cgpa",
    "tenth_percentage",
    "twelfth_percentage",
    "backlogs",
    "attendance_percentage",
    "aptitude_score",
    "technical_skills_score",
    "communication_skills_score",
    "internship_experience"
]

NUMERIC_COLUMNS = [
    "cgpa",
    "tenth_percentage",
    "twelfth_percentage",
    "backlogs",
    "attendance_percentage",
    "aptitude_score",
    "technical_skills_score",
    "communication_skills_score"
]

# Upload section
st.subheader("📁 Upload Student Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

try:
    if uploaded_file is not None:

        if uploaded_file.name.endswith(".csv"):
            uploaded_df = pd.read_csv(uploaded_file)
        else:
            uploaded_df = pd.read_excel(
                uploaded_file,
                engine="openpyxl"
            )

        st.success("File uploaded successfully!")

        # Validate columns
        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in uploaded_df.columns
        ]

        if missing_columns:
            st.error(f"Missing required columns: {missing_columns}")
            st.stop()

        # Generate IDs if unavailable
        if "student_id" not in uploaded_df.columns:
            uploaded_df.insert(
                0,
                "student_id",
                [f"UPLOAD_{i+1:04d}" for i in range(len(uploaded_df))]
            )

        # Analyze data quality
        quality_summary, quality_report = analyze_data_quality(uploaded_df)

        # Display data quality summary
        st.subheader("📊 Data Quality Report")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", quality_summary["total_records"])
        col2.metric("Valid Records", quality_summary["valid_records"])
        col3.metric("Invalid Records", quality_summary["invalid_records"])

        # Display records with issues
        invalid_records = quality_report[
            quality_report["has_issues"]
        ]

        if not invalid_records.empty:
            st.warning("Some records contain data-quality issues.")

            st.dataframe(
                invalid_records,
                use_container_width=True,
                hide_index=True,
                height=300
            )

        # Keep only valid records
        valid_mask = ~quality_report["has_issues"]

        uploaded_df = uploaded_df.loc[valid_mask].copy()

        if uploaded_df.empty:
            st.error("No valid records available for prediction.")
            st.stop()

        # Convert numerical columns
        for col in NUMERIC_COLUMNS:
            uploaded_df[col] = pd.to_numeric(
                uploaded_df[col],
                errors="coerce"
            )

        # Normalize internship categories
        uploaded_df["internship_experience"] = (
            uploaded_df["internship_experience"]
            .astype("string")
            .str.strip()
            .str.title()
        )

        st.success(
            f"{len(uploaded_df)} valid records ready for prediction."
        )

        st.write("Valid Uploaded Dataset Preview")
        st.dataframe(
            uploaded_df.head(),
            use_container_width=True,
            hide_index=True,
            height=250
        )

        # Predict only valid records
        results = predict_placements(uploaded_df)

    else:
        st.info("No file uploaded. Showing sample dataset predictions.")

        @st.cache_data
        def load_sample_data():
            data_path = BASE_DIR / "data" / "processed" / "cleaned_student_data.csv"
            df = pd.read_csv(data_path)
            return predict_placements(df)

        results = load_sample_data()


    # Generate academic training recommendations
    results = add_training_recommendations(results)

    # Preserve complete results for Company Drive analysis

    all_results = results.copy()


    # ==========================================
    # GLOBAL INTERACTIVE FILTERS
    # ==========================================

    st.sidebar.title("🎛️ Dashboard Filters")
    st.sidebar.caption("Customize your student analysis")

    # 1. CGPA Range Filter
    min_cgpa = float(results["cgpa"].min())
    max_cgpa = float(results["cgpa"].max())

    selected_cgpa = st.sidebar.slider(
        "CGPA Range",
        min_value=min_cgpa,
        max_value=max_cgpa,
        value=(min_cgpa, max_cgpa),
        step=0.1
    )

    # 2. Placement Status Filter
    placement_options = ["Placed", "Not Placed"]

    selected_placement = st.sidebar.multiselect(
        "Predicted Placement",
        placement_options,
        default=placement_options
    )

    # 3. Support Priority Filter
    priority_options = ["High", "Medium", "Low"]

    selected_priority = st.sidebar.multiselect(
        "Support Priority",
        priority_options,
        default=priority_options
    )

    # 4. Training Area Filter
    training_options = sorted(
        results["recommended_training"]
        .str.split(", ")
        .explode()
        .unique()
        .tolist()
    )

    selected_global_training = st.sidebar.selectbox(
        "Training Area",
        ["All"] + training_options
    )

    # Apply Global Filters
    filtered_results = results[
        results["cgpa"].between(
            selected_cgpa[0],
            selected_cgpa[1]
        ) &
        results["predicted_placement"].isin(selected_placement) &
        results["risk_level"].isin(selected_priority)
    ].copy()

    if selected_global_training != "All":
        filtered_results = filtered_results[
            filtered_results["recommended_training"].str.contains(
                selected_global_training,
                regex=False
            )
        ]

    # Use filtered data throughout the dashboard
    results = filtered_results

    st.sidebar.divider()

    st.sidebar.metric(
        "Students After Filtering",
        len(results)
    )

    if results.empty:
        st.warning(
            "No students match the selected filters. "
            "Please adjust your filters."
        )
        st.stop()


    # Download Prediction Reports

    st.divider()
    st.subheader("📥 Download Prediction Reports")

    report_columns = [
        "student_id",
        "predicted_placement",
        "placement_probability",
        "risk_level",
        "recommended_training"
    ]

    report_data = results[report_columns]

    csv_report = report_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download CSV Report",
        data=csv_report,
        file_name="placement_prediction_report.csv",
        mime="text/csv"
    )

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        report_data.to_excel(writer, index=False, sheet_name="Placement Report")

    st.download_button(
        label="⬇️ Download Excel Report",
        data=excel_buffer.getvalue(),
        file_name="placement_prediction_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    if selected_page == "Overview":
        # Dashboard KPIs
        total_students = len(results)

        predicted_placed = (
            results["predicted_placement"] == "Placed"
        ).sum()

        predicted_not_placed = (
            results["predicted_placement"] == "Not Placed"
        ).sum()

        placement_rate = (
            predicted_placed / total_students * 100
            if total_students > 0 else 0
        )

        st.divider()
        st.subheader("📊 Placement Overview")

        # Model Performance
        st.divider()
        st.subheader("🤖 Model Test Performance")

        st.caption(
            "Performance metrics evaluated on the held-out synthetic test dataset (200 records). "
            "These metrics do not represent accuracy on uploaded student data."
        )

        metric1, metric2, metric3, metric4, metric5 = st.columns(5)

        metric1.metric(
            "Accuracy",
            f"{evaluation['accuracy'] * 100:.2f}%"
        )

        metric2.metric(
            "Precision",
            f"{evaluation['precision'] * 100:.2f}%"
        )

        metric3.metric(
            "Recall",
            f"{evaluation['recall'] * 100:.2f}%"
        )

        metric4.metric(
            "F1 Score",
            f"{evaluation['f1_score'] * 100:.2f}%"
        )

        metric5.metric(
            "ROC-AUC",
            f"{evaluation['roc_auc'] * 100:.2f}%"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Students", total_students)
        col2.metric("Predicted Placed", predicted_placed)
        col3.metric("Predicted Not Placed", predicted_not_placed)
        col4.metric("Predicted Placement Rate", f"{placement_rate:.2f}%")

        st.divider()
        st.subheader("📋 Management Summary")

        # Students requiring support
        support_mask = (
            (results["risk_level"] != "Low") |
            (results["recommended_training"] != "No Immediate Training Required")
        )

        students_requiring_support = support_mask.sum()

        # High-priority students
        high_priority_students = (
            results["risk_level"] == "High"
        ).sum()

        # Students requiring academic support
        academic_support = results["recommended_training"].str.contains(
            "Academic Improvement|Backlog Support",
            regex=True
        ).sum()

        # Students needing skill improvement
        skill_columns = [
            "aptitude_score",
            "technical_skills_score",
            "communication_skills_score"
        ]

        skill_support = (
            results[skill_columns] < 50
        ).any(axis=1).sum()

        summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)

        summary_col1.metric(
            "Students Requiring Support",
            students_requiring_support
        )

        summary_col2.metric(
            "High-Priority Students",
            high_priority_students
        )

        summary_col3.metric(
            "Academic Support Needed",
            academic_support
        )

        summary_col4.metric(
            "Skill Improvement Needed",
            skill_support
        )



        # Analytics charts
        st.subheader("📈 Placement Analytics")

        chart_col1, chart_col2 = st.columns(2)

        # Shared chart styling
        chart_axis = {
            "labelColor": "#AAB8C5",
            "titleColor": "#E2E8EE",
            "gridColor": "#293642",
            "domainColor": "#526170",
            "tickColor": "#526170"
        }

        if True:
            with chart_col1:
                st.write("Predicted Placement Distribution")

                placement_counts = (
                    results["predicted_placement"]
                    .value_counts()
                    .rename_axis("Placement")
                    .reset_index(name="Students")
                )

                placement_chart = alt.Chart(placement_counts).mark_bar().encode(
                    x=alt.X(
                        "Placement:N",
                        axis=alt.Axis(
                            labelAngle=0,
                            title="Placement",
                            titleFontSize=15,
                            titlePadding=17
                        )
                    ),
                    y=alt.Y(
                        "Students:Q",
                        title="Number of Students",
                        axis=alt.Axis(titleFontSize=14)
                    ),
                    color=alt.Color(
                        "Placement:N",
                        scale=alt.Scale(
                            domain=["Placed", "Not Placed"],
                            range=["#56B4A9", "#8296A8"]
                        ),
                        legend=None
                    ),
                    tooltip=["Placement", "Students"]
                ).properties(
                    height=300
                ).configure(
                    background="#0B0F14"
                ).configure_axis(
                    **chart_axis
                ).configure_view(
                    strokeOpacity=0
                )

                st.altair_chart(
                    placement_chart,
                    use_container_width=True
                )

            with chart_col2:
                st.write("Student Support Priority")

                risk_counts = (
                    results["risk_level"]
                    .value_counts()
                    .rename_axis("Priority")
                    .reset_index(name="Students")
                )

                risk_counts["Priority"] = pd.Categorical(
                    risk_counts["Priority"],
                    categories=["High", "Medium", "Low"],
                    ordered=True
                )

                risk_counts = risk_counts.sort_values("Priority")

                risk_chart = alt.Chart(risk_counts).mark_bar().encode(
                    x=alt.X(
                        "Priority:N",
                        sort=["High", "Medium", "Low"],
                        axis=alt.Axis(
                            labelAngle=0,
                            title="Support Priority",
                            titleFontSize=15,
                            titlePadding=17
                        )
                    ),
                    y=alt.Y(
                        "Students:Q",
                        title="Number of Students",
                        axis=alt.Axis(titleFontSize=14)
                    ),
                    color=alt.Color(
                        "Priority:N",
                        scale=alt.Scale(
                            domain=["High", "Medium", "Low"],
                            range=["#D6A85F", "#8296A8", "#56B4A9"]
                        ),
                        legend=None
                    ),
                    tooltip=["Priority", "Students"]
                ).properties(
                    height=300
                ).configure(
                    background="#0B0F14"
                ).configure_axis(
                    **chart_axis
                ).configure_view(
                    strokeOpacity=0
                )

                st.altair_chart(
                    risk_chart,
                    use_container_width=True
                )

        # Placement Probability Analysis
        st.write("### Placement Probability Distribution")

        probability_analysis = get_placement_probability_analysis(results)

        probability_df = probability_analysis.reset_index()
        probability_df.columns = ["Probability Range", "Students"]

        probability_chart = alt.Chart(probability_df).mark_bar(
            color="#56B4A9"
        ).encode(
            x=alt.X(
                "Probability Range:N",
                axis=alt.Axis(
                    labelAngle=0,
                    title="Placement Probability",
                    titleFontSize=15,
                    titlePadding=17
                )
            ),
            y=alt.Y(
                "Students:Q",
                title="Number of Students",
                axis=alt.Axis(titleFontSize=14)
            ),
            tooltip=["Probability Range", "Students"]
                ).properties(
                    height=350
                ).configure(
                    background="#0B0F14"
                ).configure_axis(
                    **chart_axis
                ).configure_view(
                    strokeOpacity=0
                )

        st.altair_chart(
            probability_chart,
            use_container_width=True
        )

    if selected_page == "Placement Intelligence":
        # ==========================================
        # PLACEMENT INTELLIGENCE
        # ==========================================

        st.divider()

        st.subheader("🧠 Placement Intelligence")

        st.caption(
            "Understand the factors influencing an individual "
            "student's placement prediction."
        )

        # Select a student from the filtered dataset
        student_options = (
            results["student_id"].astype(str).drop_duplicates().tolist()
        )

        selected_student_id = st.selectbox(
            "Select Student",
            student_options,
            key="intelligence_student"
        )

        selected_student = results[
            results["student_id"].astype(str) == selected_student_id
        ].head(1)

        # Display prediction details
        student_col1, student_col2, student_col3 = st.columns(3)

        student_col1.metric(
            "Predicted Placement",
            selected_student["predicted_placement"].iloc[0]
        )

        student_col2.metric(
            "Placement Probability",
            f"{selected_student['placement_probability'].iloc[0]:.2f}%"
        )

        student_col3.metric(
            "Support Priority",
            selected_student["risk_level"].iloc[0]
        )

        # Calculate feature contributions
        explanation = explain_prediction(selected_student)

        top_factors = get_top_contributors(
            explanation,
            top_n=3
        )[0]

        positive_col, negative_col = st.columns(2)

        with positive_col:
            st.write("#### ✅ Factors Supporting Placement")

            positive_factors = pd.DataFrame(
                list(top_factors["positive_factors"].items()),
                columns=["Feature", "Contribution"]
            )

            if not positive_factors.empty:
                st.dataframe(
                    positive_factors,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    positive_factors.set_index("Feature"),
                    horizontal=True
                )
            else:
                st.info("No positive contributing factors found.")

        with negative_col:
            st.write("#### ⚠️ Factors Pulling Placement Prediction Down")

            negative_factors = pd.DataFrame(
                list(top_factors["negative_factors"].items()),
                columns=["Feature", "Contribution"]
            )

            if not negative_factors.empty:
                st.dataframe(
                    negative_factors,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    negative_factors.set_index("Feature"),
                    horizontal=True
                )
            else:
                st.info("No negative contributing factors found.")

        st.caption(
            "Contributions explain the model's log-odds, not direct "
            "percentage-point changes in placement probability. "
            "They show model associations, not proven causes."
        )


    # ==========================================
    # WHAT-IF PLACEMENT SIMULATOR
    # ==========================================
    if selected_page == "What-If Simulator":
        st.divider()
        st.write("### 🔬 What-If Placement Simulator")

        st.caption(
            "Adjust hypothetical student scores to compare "
            "the model's original and simulated predictions."
        )
        # Select a student for simulation
        sim_student_options = (
            results["student_id"].astype(str).drop_duplicates().tolist()
        )

        sim_selected_id = st.selectbox(
            "Select Student for Simulation",
            sim_student_options,
            key="sim_student_select"
        )

        selected_student = results[
            results["student_id"].astype(str) == sim_selected_id
        ].copy()

        # Current student values
        current = selected_student.iloc[0]

        cgpa_value = st.slider(
            "Hypothetical CGPA",
            min_value=0.0,
            max_value=10.0,
            value=float(current["cgpa"]),
            step=0.1,
            key="sim_cgpa"
        )

        aptitude_value = st.slider(
            "Hypothetical Aptitude Score",
            0,
            100,
            int(current["aptitude_score"]),
            key="sim_aptitude"
        )

        technical_value = st.slider(
            "Hypothetical Technical Skills",
            0,
            100,
            int(current["technical_skills_score"]),
            key="sim_technical"
        )

        communication_value = st.slider(
            "Hypothetical Communication Skills",
            0,
            100,
            int(current["communication_skills_score"]),
            key="sim_communication"
        )

        # Create modified student input
        simulated_student = selected_student[
            ["student_id"] + REQUIRED_COLUMNS
        ].copy()

        simulated_student["cgpa"] = cgpa_value
        simulated_student["aptitude_score"] = aptitude_value
        simulated_student["technical_skills_score"] = technical_value
        simulated_student["communication_skills_score"] = communication_value

        # Generate hypothetical prediction
        simulated_result = predict_placements(simulated_student)

        original_probability = float(
            current["placement_probability"]
        )

        simulated_probability = float(
            simulated_result["placement_probability"].iloc[0]
        )

        probability_change = (
            simulated_probability - original_probability
        )

        # Display comparison
        st.write("#### Original vs Simulated Prediction")

        comparison_col1, comparison_col2, comparison_col3 = st.columns(3)

        comparison_col1.metric(
            "Original Probability",
            f"{original_probability:.2f}%"
        )

        comparison_col2.metric(
            "Simulated Probability",
            f"{simulated_probability:.2f}%"
        )

        comparison_col3.metric(
            "Probability Change",
            f"{probability_change:+.2f}%",
            delta=f"{probability_change:+.2f}%"
        )

        st.info(
            "This is a hypothetical model simulation, not a guarantee "
            "of actual placement outcomes. It does not establish "
            "causation between score changes and placement."
        )

    if selected_page == "Model Performance":
        st.subheader("🤖 Model Test Performance")

        st.caption(
            "Metrics evaluated on the held-out synthetic test dataset (200 records)."
        )

        st.divider()
        st.subheader("Model Comparison (5-Fold Cross-Validation)")

        st.caption(
            "Comparison of six model configurations using the same "
            "stratified cross-validation setup."
        )

        comparison_data = pd.DataFrame(comparison["models"])

        comparison_data = comparison_data.rename(columns={
            "model": "Model",
            "cv_accuracy": "Accuracy",
            "cv_precision": "Precision",
            "cv_recall": "Recall",
            "cv_f1": "F1 Score",
            "cv_roc_auc": "ROC-AUC",
            "cv_f1_std": "F1 Std"
        })

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "F1 Std"
        ]

        comparison_data[metric_columns] = (
            comparison_data[metric_columns] * 100
        ).round(2)

        st.dataframe(
            comparison_data,
            use_container_width=True,
            hide_index=True
        )

        st.write("### F1 Score vs ROC-AUC Comparison")

        chart_data = comparison_data.melt(
            id_vars=["Model"],
            value_vars=["F1 Score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score"
        )

        comparison_chart = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X(
                "Score:Q",
                title="Score (%)",
                scale=alt.Scale(domain=[0, 100])
            ),
            y=alt.Y(
                "Model:N",
                title="Model Configuration",
                sort=alt.SortField(
                    field="Score",
                    order="descending"
                ),
                axis=alt.Axis(labelLimit=400)
            ),
            color=alt.Color(
                "Metric:N",
                title="Performance Metric"
            ),
            yOffset="Metric:N",
            tooltip=["Model", "Metric", "Score"]
        ).properties(
            height=400
        )

        st.altair_chart(
            comparison_chart,
            use_container_width=True
        )

        metric1, metric2, metric3, metric4, metric5 = st.columns(5)

        metric1.metric("Accuracy", f"{evaluation['accuracy'] * 100:.2f}%")
        metric2.metric("Precision", f"{evaluation['precision'] * 100:.2f}%")
        metric3.metric("Recall", f"{evaluation['recall'] * 100:.2f}%")
        metric4.metric("F1 Score", f"{evaluation['f1_score'] * 100:.2f}%")
        metric5.metric("ROC-AUC", f"{evaluation['roc_auc'] * 100:.2f}%")

        st.divider()
        # Confusion Matrix
        st.write("### Confusion Matrix")

        confusion_data = pd.DataFrame(
            evaluation["confusion_matrix"],
            index=["Actual Not Placed", "Actual Placed"],
            columns=["Predicted Not Placed", "Predicted Placed"]
        )

        st.dataframe(
            confusion_data,
            use_container_width=True
        )

        # Classification Report
        st.write("### Class-wise Performance")

        classification_data = pd.DataFrame(
            evaluation["classification_report"]
        ).transpose()

        classification_data = classification_data.drop(
            index=["accuracy"]
        )

        st.dataframe(
            classification_data,
            use_container_width=True
        )

        # Class-wise Performance Chart
        st.write("### Class-wise Metrics Comparison")

        class_metrics = classification_data.loc[
            ["Not Placed", "Placed"],
            ["precision", "recall", "f1-score"]
        ]

        st.bar_chart(
            class_metrics,
            horizontal=True,
            height=270
        )

        # Probability Calibration Analysis
        st.divider()
        st.subheader("Probability Calibration Analysis")

        calibration = evaluation["calibration"]

        st.metric(
            "Brier Score",
            f"{calibration['brier_score']:.4f}"
        )

        st.caption(
            "Lower Brier Score indicates better probability accuracy. "
            "Results are based on the held-out synthetic test dataset."
        )

        calibration_data = calibration["calibration_curve"]

        chart_records = []

        for point in calibration_data:
            chart_records.append({
                "Predicted Probability": point["mean_predicted_probability"],
                "Rate": point["fraction_of_positives"],
                "Metric": "Actual Placement Rate"
            })

            chart_records.append({
                "Predicted Probability": point["mean_predicted_probability"],
                "Rate": point["mean_predicted_probability"],
                "Metric": "Predicted Probability"
            })

        chart_records.extend([
            {
                "Predicted Probability": 0.0,
                "Rate": 0.0,
                "Metric": "Ideal Calibration"
            },
            {
                "Predicted Probability": 1.0,
                "Rate": 1.0,
                "Metric": "Ideal Calibration"
            }
        ])

        calibration_chart_data = pd.DataFrame(chart_records)

        calibration_chart = alt.Chart(
            calibration_chart_data
        ).mark_line(
            point=True
        ).encode(
            x=alt.X(
                "Predicted Probability:Q",
                title="Mean Predicted Probability",
                axis=alt.Axis(format="%")
            ),
            y=alt.Y(
                "Rate:Q",
                title="Actual / Predicted Placement Rate",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")
            ),
            color=alt.Color(
                "Metric:N",
                title="Calibration Metric"
            ),
            detail="Metric:N",
            order=alt.Order("Predicted Probability:Q"),
            tooltip=[
                "Predicted Probability",
                "Rate",
                "Metric"
            ]
        ).properties(
            height=350
        )

        st.altair_chart(
            calibration_chart,
            use_container_width=True
        )
        calibration_data = pd.DataFrame(
            calibration["calibration_curve"]
        )

        calibration_chart_data = pd.concat(
            [
                calibration_data.assign(
                    Line="Actual Placement Rate"
                ).rename(
                    columns={
                        "fraction_of_positives": "Probability"
                    }
                ),
                calibration_data.assign(
                    Line="Predicted Probability"
                ).rename(
                    columns={
                        "mean_predicted_probability": "Probability"
                    }
                )
            ],
            ignore_index=True
        )

    st.divider()
    if selected_page == "Student Support":
        # Student Support Filter
        st.subheader("🎯 Student Support Analysis")

        priority_options = ["All", "High", "Medium", "Low"]

        selected_priority = st.selectbox(
            "Filter students by support priority",
            priority_options
        )

        if selected_priority == "All":
            filtered_results = results.copy()
        else:
            filtered_results = results[
                results["risk_level"] == selected_priority
            ]

        st.write(f"Students found: {len(filtered_results)}")

        display_columns = [
            "student_id",
            "cgpa",
            "predicted_placement",
            "placement_probability",
            "risk_level"
        ]

        display_df = filtered_results[display_columns].rename(
            columns={
                "student_id": "Student ID",
                "cgpa": "CGPA",
                "predicted_placement": "Placement Prediction",
                "placement_probability": "Placement Probability (%)",
                "risk_level": "Support Priority"
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "CGPA": st.column_config.NumberColumn(
                    "CGPA",
                    format="%.2f"
                ),
                "Placement Probability (%)": st.column_config.NumberColumn(
                    "Placement Probability (%)",
                    format="%.2f"
                )
            }
        )

        st.divider()

    if selected_page == "Training Recommendations":
        # Academic Training Recommendations
        st.subheader("📚 Academic Training Recommendations")

        training_counts = (
            results["recommended_training"]
            .str.split(", ")
            .explode()
            .value_counts()
        )

        training_col1, training_col2 = st.columns(2)

        with training_col1:
            st.write("Training-wise Student Count")

            training_df = (
                training_counts
                .rename_axis("Training Area")
                .reset_index(name="Students")
            )

            training_chart = alt.Chart(training_df).mark_bar().encode(
                x=alt.X(
                    "Training Area:N",
                    axis=alt.Axis(
                        labelAngle=90,
                        title="Training Area",
                        titleFontSize=14
                    )
                ),
                y=alt.Y(
                    "Students:Q",
                    title="Number of Students"
                ),
                tooltip=["Training Area", "Students"]
            ).properties(height=350)

            st.altair_chart(
                training_chart,
                use_container_width=True
            )

        with training_col2:
            selected_training = st.selectbox(
                "Select Training Area",
                ["All"] + sorted(
                    results["recommended_training"]
                    .str.split(", ")
                    .explode()
                    .unique()
                    .tolist()
                )
            )

            if selected_training == "All":
                training_students = results[
                    results["recommended_training"] !=
                    "No Immediate Training Required"
                ]
            else:
                training_students = results[
                    results["recommended_training"].str.contains(
                        selected_training,
                        regex=False
                    )
                ]

            st.write(f"Students requiring this training: {len(training_students)}")

            display_df = training_students[
            ["student_id", "cgpa", "recommended_training"]
        ].rename(
            columns={
                "student_id": "Student ID",
                "cgpa": "CGPA",
                "recommended_training": "Recommended Training"
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "CGPA": st.column_config.NumberColumn(
                    "CGPA",
                    format="%.2f"
                )
            }
        )
    # Academic Performance Analytics

    if selected_page == "Academic Analytics":
        st.divider()
        st.subheader("📊 Academic Performance Analytics")

        # 1. CGPA Distribution
        st.write("### CGPA-wise Student Distribution")
        cgpa_distribution = get_cgpa_distribution(results)
        st.bar_chart(
            cgpa_distribution,
            height=300
        )

        # 2. CGPA vs Predicted Placement
        st.write("### CGPA Range vs Predicted Placement")
        cgpa_placement = get_cgpa_placement_analysis(results)
        st.bar_chart(
            cgpa_placement,
            horizontal=True,
            height=450
        )

        # 3. Academic Performance Categories
        st.write("### Academic Performance Categories")
        academic_categories = get_academic_performance_categories(results)
        st.bar_chart(
            academic_categories,
            horizontal=True,
            height=280
        )

    if selected_page == "Skill Gap Analytics":
        st.divider()
        st.subheader("🛠️ Skill Gap Analytics")

        # 1. Average Skill Scores
        st.write("### Average Skill Scores")
        skill_averages = get_skill_average_scores(results)
        st.bar_chart(
            skill_averages,
            horizontal=True,
            height=250
        )

        # 2. Skill Performance Categories
        st.write("### Skill Performance Categories")
        skill_categories = get_skill_performance_categories(results)
        st.bar_chart(
            skill_categories,
            horizontal=True,
            height=350
        )

        # 3. Skill Gap Analysis
        st.write("### Students Needing Skill Improvement")
        skill_gaps = get_skill_gap_analysis(results)
        st.bar_chart(
            skill_gaps,
            horizontal=True,
            height=250
        )

        # 4. Skill Training Priority
        st.write("### Skill Training Priority")

        skill_priority = get_skill_training_priority(results)

        display_df = skill_priority.reset_index()

        display_df = display_df.rename(
            columns={
                "index": "Skill Area",
                "students_needing_improvement": "Students Needing Improvement",
                "priority_rank": "Priority Rank"
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

    if selected_page == "Company Drive Intelligence":

        st.divider()
        st.subheader("Company Drive Intelligence")

        st.caption(
            "Configure company eligibility requirements "
            "to evaluate students for a placement drive."
        )

        criteria = DEFAULT_COMPANY_CRITERIA.copy()

        st.write("### Company Eligibility Criteria")

        col1, col2 = st.columns(2)

        with col1:
            criteria["min_cgpa"] = st.number_input(
                "Minimum CGPA",
                min_value=0.0,
                max_value=10.0,
                value=float(criteria["min_cgpa"]),
                step=0.1
            )

            criteria["min_tenth_percentage"] = st.number_input(
                "Minimum 10th Percentage",
                min_value=0.0,
                max_value=100.0,
                value=float(criteria["min_tenth_percentage"]),
                step=1.0
            )

            criteria["min_twelfth_percentage"] = st.number_input(
                "Minimum 12th Percentage",
                min_value=0.0,
                max_value=100.0,
                value=float(criteria["min_twelfth_percentage"]),
                step=1.0
            )

            criteria["max_backlogs"] = st.number_input(
                "Maximum Backlogs",
                min_value=0,
                max_value=20,
                value=int(criteria["max_backlogs"]),
                step=1
            )

        with col2:
            criteria["min_aptitude_score"] = st.number_input(
                "Minimum Aptitude Score",
                min_value=0.0,
                max_value=100.0,
                value=float(criteria["min_aptitude_score"]),
                step=1.0
            )

            criteria["min_technical_skills_score"] = st.number_input(
                "Minimum Technical Skills Score",
                min_value=0.0,
                max_value=100.0,
                value=float(criteria["min_technical_skills_score"]),
                step=1.0
            )

            criteria["min_communication_skills_score"] = st.number_input(
                "Minimum Communication Skills Score",
                min_value=0.0,
                max_value=100.0,
                value=float(criteria["min_communication_skills_score"]),
                step=1.0
            )

            criteria["internship_required"] = st.checkbox(
                "Internship Experience Required",
                value=criteria["internship_required"]
            )

        st.divider()
        st.write("### Eligibility Analysis")

        drive_results = evaluate_company_drive(
            all_results,
            criteria
        )

        drive_summary = get_company_drive_summary(
            drive_results
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Total Students",
                drive_summary["total_students"]
            )

        with col2:
            st.metric(
                "Eligible Students",
                drive_summary["eligible_students"]
            )

        col3, col4 = st.columns(2)

        with col3:
            st.metric(
                "Not Eligible",
                drive_summary["not_eligible_students"]
            )

        with col4:
            st.metric(
                "Near Eligible",
                drive_summary["near_eligible_students"]
            )

        st.metric(
            "Eligibility Percentage",
            f'{drive_summary["eligibility_percentage"]}%'
        )
        st.divider()
        st.write("### Student-wise Eligibility Details")

        display_columns = [
            "student_id",
            "eligibility_status",
            "failed_criteria",
            "near_eligible",
            "improvement_area",
            "improvement_gap"
        ]

        available_columns = [
            col for col in display_columns
            if col in drive_results.columns
        ]

        eligibility_display = drive_results[available_columns].copy()

        if "near_eligible" in eligibility_display.columns:
            eligibility_display["near_eligible"] = (
                eligibility_display["near_eligible"]
                .map({True: "Yes", False: "No"})
            )

        st.dataframe(
            eligibility_display,
            use_container_width=True,
            hide_index=True,
            height=350,
            column_config={
                "student_id": st.column_config.TextColumn(
                    "Student ID",
                    width="small"
                ),
                "eligibility_status": st.column_config.TextColumn(
                    "Eligibility Status",
                    width="small"
                ),
                "failed_criteria": st.column_config.TextColumn(
                    "Failed Criteria",
                    width="medium"
                ),
                "near_eligible": st.column_config.TextColumn(
                    "Near Eligible",
                    width="small"
                ),
                "improvement_area": st.column_config.TextColumn(
                    "Improvement Area",
                    width="small"
                ),
                "improvement_gap": st.column_config.TextColumn(
                    "Improvement Gap",
                    width="small"
                )
            }
        )

        st.divider()
        st.write("### Download Company Drive Report")

        company_report = drive_results[available_columns].copy()

        csv_report = company_report.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download CSV Report",
            data=csv_report,
            file_name="company_drive_report.csv",
            mime="text/csv"
        )

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:
            company_report.to_excel(
                writer,
                index=False,
                sheet_name="Company Drive Report"
            )

        st.download_button(
            label="Download Excel Report",
            data=excel_buffer.getvalue(),
            file_name="company_drive_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.divider()
        st.write("### Eligible Students Shortlist")

        eligible_shortlist = drive_results[
            drive_results["eligibility_status"] == "Eligible"
        ].copy()

        eligible_shortlist["skill_development_suggestions"] = (
            eligible_shortlist.apply(
                lambda student: get_skill_development_recommendations(
                    student,
                    criteria
                ),
                axis=1
            )
        )

        shortlist_columns = [
            "student_id",
            "cgpa",
            "tenth_percentage",
            "twelfth_percentage",
            "backlogs",
            "aptitude_score",
            "technical_skills_score",
            "communication_skills_score",
            "internship_experience",
            "predicted_placement",
            "placement_probability",
            "risk_level",
            "skill_development_suggestions"
        ]

        available_shortlist_columns = [
            col for col in shortlist_columns
            if col in eligible_shortlist.columns
        ]

        eligible_shortlist = eligible_shortlist[
            available_shortlist_columns
        ]

        st.metric(
            "Total Eligible Students",
            len(eligible_shortlist)
        )

        st.dataframe(
            eligible_shortlist,
            use_container_width=True,
            hide_index=True,
            height=400,
            column_config={
                "student_id": st.column_config.TextColumn(
                    "Student ID",
                    width="small"
                ),
                "cgpa": st.column_config.NumberColumn(
                    "CGPA",
                    format="%.2f"
                ),
                "tenth_percentage": st.column_config.NumberColumn(
                    "10th %",
                    format="%.1f"
                ),
                "twelfth_percentage": st.column_config.NumberColumn(
                    "12th %",
                    format="%.1f"
                ),
                "backlogs": st.column_config.NumberColumn(
                    "Backlogs",
                    format="%d"
                ),
                "aptitude_score": st.column_config.NumberColumn(
                    "Aptitude",
                    format="%.1f"
                ),
                "technical_skills_score": st.column_config.NumberColumn(
                    "Technical Skills",
                    format="%.1f"
                ),
                "communication_skills_score": st.column_config.NumberColumn(
                    "Communication",
                    format="%.1f"
                ),
                "internship_experience": st.column_config.TextColumn(
                    "Internship",
                    width="small"
                ),
                "predicted_placement": st.column_config.TextColumn(
                    "Predicted Placement",
                    width="medium"
                ),
                "placement_probability": st.column_config.ProgressColumn(
                    "Placement Probability",
                    format="%.1f%%",
                    min_value=0,
                    max_value=100
                ),
                "risk_level": st.column_config.TextColumn(
                    "Risk Level",
                    width="small"
                ),
                "skill_development_suggestions": st.column_config.TextColumn(
                    "Skill Development Suggestions",
                    width="large"
                )
            }
        )

        shortlist_csv = eligible_shortlist.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Eligible Shortlist (CSV)",
            data=shortlist_csv,
            file_name="eligible_students_shortlist.csv",
            mime="text/csv"
        )

        shortlist_excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            shortlist_excel_buffer,
            engine="openpyxl"
        ) as writer:
            eligible_shortlist.to_excel(
                writer,
                index=False,
                sheet_name="Eligible Shortlist"
            )

        st.download_button(
            label="Download Eligible Shortlist (Excel)",
            data=shortlist_excel_buffer.getvalue(),
            file_name="eligible_students_shortlist.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.divider()
        st.write("### Near-Eligible Students Training List")

        near_eligible_students = drive_results[
            drive_results["near_eligible"] == True
        ].copy()

        near_eligible_students["targeted_training_recommendation"] = (
        near_eligible_students.apply(
            lambda student: get_targeted_training_recommendation(
                student,
                criteria
            ),
            axis=1
        )
    )

        near_eligible_columns = [
            "student_id",
            "improvement_area",
            "improvement_gap",
            "failed_criteria",
            "placement_probability",
            "targeted_training_recommendation"
        ]

        available_near_columns = [
            col for col in near_eligible_columns
            if col in near_eligible_students.columns
        ]

        near_eligible_students = near_eligible_students[
            available_near_columns
        ]

        st.metric(
            "Students Needing Targeted Training",
            len(near_eligible_students)
        )

        st.dataframe(
            near_eligible_students,
            use_container_width=True,
            hide_index=True
        )

        near_csv = near_eligible_students.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Near-Eligible Report (CSV)",
            data=near_csv,
            file_name="near_eligible_students.csv",
            mime="text/csv"
        )

        near_excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            near_excel_buffer,
            engine="openpyxl"
        ) as writer:
            near_eligible_students.to_excel(
                writer,
                index=False,
                sheet_name="Near Eligible"
            )

        st.download_button(
            label="Download Near-Eligible Report (Excel)",
            data=near_excel_buffer.getvalue(),
            file_name="near_eligible_students.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

except Exception as e:
    st.error(f"Something went wrong: {e}")