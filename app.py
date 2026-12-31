import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ---------------------------------
# PAGE CONFIG
# ---------------------------------

st.set_page_config(
    page_title="NEUROCAST AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------
# PREMIUM THEME
# ---------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071426, #0B1930, #111C36);
    color: #F1F5F9;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #091528;
    border-right: 1px solid #243650;
}

section[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label {
    color: #CBD5E1;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142641, #101D33);
    border: 1px solid #29415F;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.18);
}

div[data-testid="stMetricLabel"] {
    color: #A5B9D1;
}

div[data-testid="stMetricValue"] {
    color: #5CE1E6;
}

div.stButton > button {
    background: linear-gradient(90deg, #087E9C, #6555B8);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px;
    font-weight: 600;
    transition: 0.2s;
}

div.stButton > button:hover {
    border: 1px solid #5CE1E6;
    color: white;
    background: #173B59;
}

div[data-testid="stPlotlyChart"] {
    background: #101F35;
    border: 1px solid #263D59;
    border-radius: 15px;
    padding: 10px;
}

.hero {
    background: linear-gradient(110deg, #12314D, #30285A);
    padding: 30px;
    border-radius: 20px;
    border: 1px solid #36516E;
    margin-bottom: 25px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: 1px;
}

.hero-subtitle {
    color: #A9DDE8;
    font-size: 15px;
}

.panel {
    background: linear-gradient(145deg, #142641, #101D33);
    border: 1px solid #29415F;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}

.feedback-panel {
    background: linear-gradient(120deg, #15324D, #29264D);
    border: 1px solid #52628B;
    border-radius: 18px;
    padding: 24px;
    margin-top: 12px;
}

.small-text {
    color: #A9BCD2;
    font-size: 13px;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, #28C9D5, #9676F5);
}

hr {
    border-color: #263D59;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# HEADER
# ---------------------------------

st.markdown("""
<div class="hero">
    <div class="hero-title">🧠 NEUROCAST AI</div>
    <div class="hero-subtitle">
        PREDICTIVE HUMAN BEHAVIOUR INTELLIGENCE
    </div>
    <p style="color:#D8E5F2; margin-top:15px;">
        AI-powered Activity Recognition & Behaviour Analytics
    </p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------
# LOAD DATASET
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent

possible_files = [
    BASE_DIR / "results" / "activity_results.csv",
    BASE_DIR / "activity_results.csv"
]

file = next((p for p in possible_files if p.exists()), None)

if file is None:
    st.error("Activity dataset not found! Please check activity_results.csv.")
    st.stop()

data = pd.read_csv(file)

if "Predicted Activity" not in data.columns:
    st.error("Predicted Activity column is missing from the CSV file.")
    st.stop()

activities = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}

# Convert activity values safely
numeric_activity = pd.to_numeric(
    data["Predicted Activity"],
    errors="coerce"
)

data["Activity"] = numeric_activity.map(activities)

data["Activity"] = data["Activity"].fillna(
    data["Predicted Activity"].astype(str)
)

data["Activity"] = data["Activity"].replace(
    {"nan": "Unknown"}
)

# ---------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.markdown("## 🧠 NEUROCAST AI")
st.sidebar.caption("Intelligence Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Behaviour Analysis",
        "Activity History"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### ABOUT PROJECT")
st.sidebar.caption(
    "Machine Learning based human activity recognition "
    "and behaviour pattern analysis."
)

st.sidebar.markdown(
    "<p style='color:#5CE1E6;'>● System Interface Active</p>",
    unsafe_allow_html=True
)


# ---------------------------------
# DASHBOARD
# ---------------------------------

if page == "Dashboard":

    st.markdown("## 📊 Intelligence Overview")
    st.caption("Your activity prediction analytics at a glance.")

    total = len(data)
    activity_types = data["Activity"].nunique()

    activity = data["Activity"].mode().iloc[0]
    activity_count = int((data["Activity"] == activity).sum())

    percentage = round(
        (activity_count / total) * 100, 1
    ) if total else 0

    # KPI CARDS
    c1, c2, c3 = st.columns(3)

    c1.metric("TOTAL PREDICTIONS", f"{total:,}")
    c2.metric("ACTIVITY TYPES", activity_types)
    c3.metric("MOST RECORDED ACTIVITY", activity)

    st.divider()

    # CHART DATA
    chart = data["Activity"].value_counts().reset_index()
    chart.columns = ["Activity", "Count"]

    colors = [
        "#35C9D5",
        "#9275F5",
        "#F6A65B",
        "#5ACB9B",
        "#E779A8",
        "#8BA7CF"
    ]

    # CHARTS
    st.markdown("### 📈 Activity Intelligence")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            chart,
            names="Activity",
            values="Count",
            hole=0.58,
            color="Activity",
            color_discrete_sequence=colors,
            title="Activity Distribution"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
            legend_title_text="Activities"
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            chart,
            x="Activity",
            y="Count",
            color="Activity",
            color_discrete_sequence=colors,
            title="Activity Comparison"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
            showlegend=False,
            xaxis_title="Activity",
            yaxis_title="Number of Records"
        )

        st.plotly_chart(fig, use_container_width=True)

    # AI RECOMMENDATION
    st.divider()

    st.markdown("## 🤖 AI Recommendation")

    st.markdown("""
    <div class="panel">
        <h3 style="color:#5CE1E6;">Activity Awareness Insight</h3>
        <p>
        Review your activity distribution regularly and
        maintain awareness of your daily activity patterns.
        </p>
        <p class="small-text">
        Generated using the recorded activity distribution.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # FEEDBACK SECTION
    st.markdown("## 📝 Recommendation Feedback")

    st.markdown("""
    <div class="feedback-panel">
        <h3 style="color:#FFFFFF;">Was this recommendation useful?</h3>
        <p style="color:#C5D5E8;">
        Your feedback helps demonstrate the user feedback
        feature of NEUROCAST AI.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if "recommendation_feedback" not in st.session_state:
        st.session_state["recommendation_feedback"] = None

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "👍 Helpful",
            key="feedback_yes",
            use_container_width=True
        ):
            st.session_state["recommendation_feedback"] = "Helpful"

    with col2:
        if st.button(
            "👎 Not Relevant",
            key="feedback_no",
            use_container_width=True
        ):
            st.session_state["recommendation_feedback"] = "Not Relevant"

    feedback = st.session_state["recommendation_feedback"]

    if feedback == "Helpful":
        st.success("✅ Thank you! Positive feedback received.")

    elif feedback == "Not Relevant":
        st.warning("Thank you! Your feedback has been received.")

    else:
        st.info("Your feedback has not been submitted yet.")

    # PREDICTION EXPLANATION
    st.divider()

    st.markdown("## 💡 Prediction Explanation")

    st.markdown(
        f"""
        The most frequently recorded activity is **{activity}**.

        It appears **{activity_count} times** and represents
        **{percentage}%** of the recorded predictions.
        """
    )

    # ANOMALY INDICATOR
    st.markdown("## ⚠️ Activity Distribution Indicator")

    if total:
        activity_percent = data["Activity"].value_counts(
            normalize=True
        ) * 100

        dominant_percent = activity_percent.max()

        if dominant_percent >= 80:
            st.error("🔴 High Activity Dominance Indicator")

        elif dominant_percent >= 60:
            st.warning("🟠 Moderate Activity Dominance Indicator")

        else:
            st.success("🟢 Low Activity Dominance Indicator")

        st.caption(
            "This is a demo indicator based on dataset distribution. "
            "It is not a medical or psychological assessment."
        )


# ---------------------------------
# BEHAVIOUR ANALYSIS
# ---------------------------------

elif page == "Behaviour Analysis":

    st.markdown("## 🔍 What-If Behaviour Simulator")

    st.caption(
        "Explore how changing selected activity hours affects "
        "this educational rule-based simulation."
    )

    if "sleep_value" not in st.session_state:
        st.session_state.sleep_value = 8

    if "walking_value" not in st.session_state:
        st.session_state.walking_value = 1

    st.markdown("### 🎮 Demo Presets")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Normal Day", use_container_width=True):
            st.session_state.sleep_value = 8
            st.session_state.walking_value = 1

    with col2:
        if st.button("Exam Week", use_container_width=True):
            st.session_state.sleep_value = 7
            st.session_state.walking_value = 1

    with col3:
        if st.button("Rest Day", use_container_width=True):
            st.session_state.sleep_value = 9
            st.session_state.walking_value = 0

    st.divider()

    sleep = st.slider(
        "😴 Sleep Hours",
        min_value=0,
        max_value=12,
        key="sleep_value"
    )

    walking = st.slider(
        "🚶 Walking Hours",
        min_value=0,
        max_value=8,
        key="walking_value"
    )

    st.divider()

    st.markdown("### 📈 Simulation Results")

    sleep_score = min(sleep / 12, 1) * 50
    walking_score = min(walking / 2, 1) * 50

    score = min(int(sleep_score + walking_score), 100)

    if score >= 80:
        prediction = "Active & Balanced Pattern"

    elif score >= 60:
        prediction = "Moderate Activity Pattern"

    else:
        prediction = "Different Activity Pattern"

    col1, col2 = st.columns(2)

    col1.metric("Simulation Score", f"{score}/100")
    col2.metric("Selected Sleep Hours", f"{sleep} Hours")

    st.progress(score / 100)

    st.success("Simulated Result: " + prediction)

    st.info(
        f"Sleep selected: {sleep} hours | "
        f"Walking selected: {walking} hours"
    )

    st.markdown("### 💡 Simulation Explanation")

    if sleep < 8 and walking < 2:
        reason = "Both selected values are below the demo reference values."

    elif sleep < 8:
        reason = "Selected sleep hours are below the demo reference value."

    elif walking < 2:
        reason = "Selected walking hours are below the demo reference value."

    else:
        reason = "Both selected values meet the demo reference values."

    st.write("**Prediction:** " + prediction)
    st.write("**Reason:** " + reason)

    st.caption(
        "Educational rule-based simulation only. "
        "It is not a trained ML prediction or medical assessment."
    )


# ---------------------------------
# ACTIVITY HISTORY
# ---------------------------------

elif page == "Activity History":

    st.markdown("## 📋 Activity History")

    st.caption("Explore the recorded activity prediction dataset.")

    st.metric("Total Records", len(data))

    st.dataframe(
        data,
        use_container_width=True,
        hide_index=True
    )

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Activity History CSV",
        data=csv,
        file_name="NEUROCAST_Activity_History.csv",
        mime="text/csv",
        use_container_width=True
    )


# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.markdown("""
<div style="text-align:center; padding:15px;">
    <h3 style="color:#5CE1E6;">🧠 NEUROCAST AI</h3>
    <p style="color:#9FB3C8;">
    Predictive Human Behaviour Intelligence
    </p>
    <p style="color:#70849D; font-size:12px;">
    AI • Machine Learning • Data Science • Analytics
    </p>
</div>
""", unsafe_allow_html=True)
