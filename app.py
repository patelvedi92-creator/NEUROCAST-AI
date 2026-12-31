import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from io import BytesIO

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
    background: linear-gradient(135deg,#071426,#0B1930,#111C36);
    color: #F1F5F9;
}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {
    background:#091528;
    border-right:1px solid #243650;
}
section[data-testid="stSidebar"] * {color:#E2E8F0;}
h1,h2,h3 {color:#F8FAFC !important;}
p,label {color:#CBD5E1;}
div[data-testid="stMetric"] {
    background:linear-gradient(145deg,#142641,#101D33);
    border:1px solid #29415F;
    padding:18px;
    border-radius:16px;
}
div[data-testid="stMetricValue"] {color:#5CE1E6;}
div.stButton > button {
    background:linear-gradient(90deg,#087E9C,#6555B8);
    color:white;
    border:none;
    border-radius:10px;
    padding:10px;
    font-weight:600;
}
div.stButton > button:hover {
    border:1px solid #5CE1E6;
    color:white;
}
.panel {
    background:linear-gradient(145deg,#142641,#101D33);
    border:1px solid #29415F;
    border-radius:16px;
    padding:20px;
    margin-bottom:15px;
}
.hero {
    background:linear-gradient(110deg,#12314D,#30285A);
    padding:28px;
    border-radius:20px;
    border:1px solid #36516E;
    margin-bottom:22px;
}
.small-text {color:#A9BCD2;font-size:13px;}
hr {border-color:#263D59;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# HEADER
# ---------------------------------

st.markdown("""
<div class="hero">
    <h1>🧠 NEUROCAST AI</h1>
    <h4 style="color:#A9DDE8;">
    PREDICTIVE HUMAN BEHAVIOUR INTELLIGENCE
    </h4>
    <p>AI-powered Activity Recognition & Behaviour Analytics</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------
# LOAD DATA
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent

possible_files = [
    BASE_DIR / "results" / "activity_results.csv",
    BASE_DIR / "activity_results.csv"
]

file = next((p for p in possible_files if p.exists()), None)

if file is None:
    st.error("Activity dataset not found. Check activity_results.csv.")
    st.stop()

data = pd.read_csv(file)

if "Predicted Activity" not in data.columns:
    st.error("Predicted Activity column is missing.")
    st.stop()

activities = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}

numeric_activity = pd.to_numeric(
    data["Predicted Activity"], errors="coerce"
)

data["Activity"] = numeric_activity.map(activities)
data["Activity"] = data["Activity"].fillna(
    data["Predicted Activity"].astype(str)
)
data["Activity"] = data["Activity"].replace({"nan": "Unknown"})

# Detect an actual date/time column, if available
date_column = None
date_keywords = [
    "datetime", "timestamp", "date_time",
    "created_at", "date", "time"
]

for col in data.columns:
    if any(word in col.lower().replace(" ", "_")
           for word in date_keywords):
        converted = pd.to_datetime(data[col], errors="coerce")
        if converted.notna().sum() > 0:
            data["_DateTime"] = converted
            date_column = col
            break

has_dates = (
    "_DateTime" in data.columns
    and data["_DateTime"].notna().any()
)

if has_dates:
    data = data.sort_values("_DateTime").reset_index(drop=True)

# ---------------------------------
# COMMON ANALYSIS
# ---------------------------------

total = len(data)
counts = data["Activity"].value_counts()
activity_types = data["Activity"].nunique()

most_common = counts.index[0] if total else "Unknown"
most_count = int(counts.iloc[0]) if total else 0
most_percent = round(most_count / total * 100, 1) if total else 0

colors = [
    "#35C9D5", "#9275F5", "#F6A65B",
    "#5ACB9B", "#E779A8", "#8BA7CF"
]

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.markdown("## 🧠 NEUROCAST AI")
st.sidebar.caption("Intelligence Dashboard")
st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Behaviour Analysis",
        "Activity History",
        "Smart Activity Timeline",
        "AI Behaviour Forecast",
        "Weekly Activity Heatmap",
        "AI Insight Assistant",
        "Progress Comparison",
        "AI Report Generator"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### ABOUT PROJECT")
st.sidebar.caption(
    "Machine Learning based Human Activity Recognition "
    "and Behaviour Pattern Analysis."
)
st.sidebar.success("● System Interface Active")

# ---------------------------------
# 1. DASHBOARD
# ---------------------------------

if page == "Dashboard":

    st.markdown("## 📊 Intelligence Overview")
    st.caption("Your activity prediction analytics at a glance.")

    c1, c2, c3 = st.columns(3)
    c1.metric("TOTAL PREDICTIONS", f"{total:,}")
    c2.metric("ACTIVITY TYPES", activity_types)
    c3.metric("MOST RECORDED ACTIVITY", most_common)

    st.divider()
    st.markdown("### 📈 Activity Intelligence")

    chart = counts.reset_index()
    chart.columns = ["Activity", "Count"]

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            chart,
            names="Activity",
            values="Count",
            hole=0.58,
            color_discrete_sequence=colors,
            title="Activity Distribution"
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0"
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
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("## 🤖 AI Recommendation")
    st.markdown(f"""
    <div class="panel">
    <h3 style="color:#5CE1E6;">Activity Awareness Insight</h3>
    <p>Your most frequently recorded activity is
    <b>{most_common}</b>, appearing {most_count} times
    ({most_percent}% of records).</p>
    <p class="small-text">Based on recorded dataset distribution.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 📝 Recommendation Feedback")

    if "recommendation_feedback" not in st.session_state:
        st.session_state.recommendation_feedback = None

    a, b = st.columns(2)

    with a:
        if st.button("👍 Helpful", use_container_width=True):
            st.session_state.recommendation_feedback = "Helpful"

    with b:
        if st.button("👎 Not Relevant", use_container_width=True):
            st.session_state.recommendation_feedback = "Not Relevant"

    if st.session_state.recommendation_feedback == "Helpful":
        st.success("Thank you! Positive feedback received.")
    elif st.session_state.recommendation_feedback == "Not Relevant":
        st.info("Thank you! Feedback received.")
    else:
        st.caption("Your feedback has not been submitted yet.")

    st.markdown("## ⚠️ Activity Distribution Indicator")

    dominant = most_percent

    if dominant >= 80:
        st.error("High Activity Dominance Indicator")
    elif dominant >= 60:
        st.warning("Moderate Activity Dominance Indicator")
    else:
        st.success("Low Activity Dominance Indicator")

    st.caption(
        "Dataset distribution indicator only. "
        "Not a medical or psychological assessment."
    )

# ---------------------------------
# BEHAVIOUR ANALYSIS
# ---------------------------------

elif page == "Behaviour Analysis":

    st.markdown("## 🔍 What-If Behaviour Simulator")

    if "sleep_value" not in st.session_state:
        st.session_state.sleep_value = 8
    if "walking_value" not in st.session_state:
        st.session_state.walking_value = 1

    a, b, c = st.columns(3)

    with a:
        if st.button("Normal Day"):
            st.session_state.sleep_value = 8
            st.session_state.walking_value = 1

    with b:
        if st.button("Exam Week"):
            st.session_state.sleep_value = 7
            st.session_state.walking_value = 1

    with c:
        if st.button("Rest Day"):
            st.session_state.sleep_value = 9
            st.session_state.walking_value = 0

    sleep = st.slider(
        "😴 Sleep Hours", 0, 12, key="sleep_value"
    )
    walking = st.slider(
        "🚶 Walking Hours", 0, 8, key="walking_value"
    )

    sleep_score = min(sleep / 12, 1) * 50
    walking_score = min(walking / 2, 1) * 50
    score = min(int(sleep_score + walking_score), 100)

    if score >= 80:
        prediction = "Active & Balanced Pattern"
    elif score >= 60:
        prediction = "Moderate Activity Pattern"
    else:
        prediction = "Different Activity Pattern"

    c1, c2 = st.columns(2)
    c1.metric("Simulation Score", f"{score}/100")
    c2.metric("Selected Sleep Hours", f"{sleep} Hours")

    st.progress(score / 100)
    st.success("Simulated Result: " + prediction)

    st.write(f"Sleep selected: {sleep} hours")
    st.write(f"Walking selected: {walking} hours")

    st.caption(
        "Educational rule-based simulation, not a trained ML "
        "prediction or medical assessment."
    )

# ---------------------------------
# ACTIVITY HISTORY
# ---------------------------------

elif page == "Activity History":

    st.markdown("## 📋 Activity History")
    st.metric("Total Records", total)
    st.dataframe(data, use_container_width=True, hide_index=True)

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇️ Download Activity History CSV",
        data=csv,
        file_name="NEUROCAST_Activity_History.csv",
        mime="text/csv",
        use_container_width=True
    )

# ---------------------------------
# 2. SMART ACTIVITY TIMELINE
# ---------------------------------

elif page == "Smart Activity Timeline":

    st.markdown("## 🕒 Smart Activity Timeline")
    st.caption("Explore the order of recorded activity predictions.")

    timeline = data.copy().reset_index(drop=True)
    timeline["Record Number"] = range(1, len(timeline) + 1)

    if has_dates:
        timeline["Timeline Label"] = timeline["_DateTime"].dt.strftime(
            "%d %b %Y, %H:%M"
        )
        st.success("Actual date/time information found in the dataset.")
        x_label = "Recorded Date & Time"
    else:
        timeline["Timeline Label"] = (
            "Record " + timeline["Record Number"].astype(str)
        )
        st.info(
            "No usable date/time column found. Showing dataset row order, "
            "not actual clock time."
        )
        x_label = "Dataset Record Order"

    timeline_view = timeline.tail(100)

    fig = px.scatter(
        timeline_view,
        x="Record Number",
        y="Activity",
        color="Activity",
        hover_data=["Timeline Label"],
        color_discrete_sequence=colors,
        title="Activity Sequence Timeline"
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E2E8F0",
        xaxis_title=x_label
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Recent Activity Records")
    st.dataframe(
        timeline_view[["Record Number", "Timeline Label", "Activity"]],
        use_container_width=True,
        hide_index=True
    )

# ---------------------------------
# 3. AI BEHAVIOUR FORECAST
# ---------------------------------

elif page == "AI Behaviour Forecast":

    st.markdown("## 🔮 AI Behaviour Forecast")
    st.caption("An exploratory next-activity estimate using recorded sequence patterns.")

    sequence = data["Activity"].tolist()

    if len(sequence) < 2:
        st.warning("At least two activity records are needed.")
    else:
        transitions = {}

        for previous, current in zip(sequence[:-1], sequence[1:]):
            transitions.setdefault(previous, {})
            transitions[previous][current] = (
                transitions[previous].get(current, 0) + 1
            )

        last_activity = sequence[-1]
        next_counts = transitions.get(last_activity, {})

        if next_counts:
            forecast_activity = max(
                next_counts, key=next_counts.get
            )
            forecast_count = next_counts[forecast_activity]
            total_next = sum(next_counts.values())
            confidence = round(forecast_count / total_next * 100, 1)

            st.markdown("### Estimated Next Activity")

            c1, c2 = st.columns(2)
            c1.metric("Last Recorded Activity", last_activity)
            c2.metric("Estimated Next Activity", forecast_activity)

            st.progress(confidence / 100)
            st.metric("Observed Transition Share", f"{confidence}%")

            st.info(
                f"In the available sequence, after {last_activity}, "
                f"{forecast_activity} was the most frequently observed "
                "next activity."
            )
        else:
            st.warning(
                "There are not enough repeated transitions after the "
                "last activity to estimate the next activity."
            )

        st.markdown("### Activity Frequency Baseline")
        baseline = counts.reset_index()
        baseline.columns = ["Activity", "Count"]

        fig = px.bar(
            baseline,
            x="Activity",
            y="Count",
            color="Activity",
            title="Recorded Activity Frequency",
            color_discrete_sequence=colors
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#E2E8F0",
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "This is a sequence-based exploratory estimate, not a validated "
        "future-behaviour prediction. Results depend on CSV row order "
        "or detected date/time order."
    )

# ---------------------------------
# 4. WEEKLY ACTIVITY HEATMAP
# ---------------------------------

elif page == "Weekly Activity Heatmap":

    st.markdown("## 🗓️ Activity Heatmap")

    if has_dates:
        heat_data = data.dropna(subset=["_DateTime"]).copy()
        heat_data["Day"] = heat_data["_DateTime"].dt.day_name()

        day_order = [
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday"
        ]

        pivot = pd.crosstab(
            heat_data["Activity"], heat_data["Day"]
        )
        pivot = pivot.reindex(
            columns=day_order, fill_value=0
        )

        st.success("Heatmap uses actual dates found in the CSV.")
        title = "Recorded Activity by Day of Week"

    else:
        st.info(
            "No date/time column found. This is a dataset-segment "
            "heatmap, not a real Monday-to-Sunday weekly report."
        )

        heat_data = data.copy()
        heat_data["Dataset Segment"] = pd.cut(
            range(len(heat_data)),
            bins=min(5, max(1, len(heat_data))),
            labels=[
                f"Segment {i+1}"
                for i in range(min(5, max(1, len(heat_data))))
            ]
        )

        pivot = pd.crosstab(
            heat_data["Activity"], heat_data["Dataset Segment"]
        )
        title = "Activity Distribution by Dataset Segment"

    fig = px.imshow(
        pivot,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Teal",
        title=title
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#E2E8F0"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Activity Summary")
    st.dataframe(pivot, use_container_width=True)

# ---------------------------------
# 5. AI INSIGHT ASSISTANT
# ---------------------------------

elif page == "AI Insight Assistant":

    st.markdown("## 🤖 AI Insight Assistant")
    st.caption("Ask questions about the activity records in this dataset.")

    questions = [
        "Which activity is most common?",
        "How many total predictions are recorded?",
        "What percentage is the most common activity?",
        "How many different activities are present?",
        "Show me the least common activity.",
        "Summarize my activity dataset."
    ]

    question = st.selectbox("Choose your question", questions)

    if st.button("Generate Insight", use_container_width=True):

        if question == "Which activity is most common?":
            answer = (
                f"{most_common} is the most frequently recorded activity, "
                f"with {most_count} records."
            )

        elif question == "How many total predictions are recorded?":
            answer = f"The dataset contains {total:,} activity predictions."

        elif question == "What percentage is the most common activity?":
            answer = (
                f"{most_common} represents {most_percent}% "
                "of all recorded predictions."
            )

        elif question == "How many different activities are present?":
            answer = (
                f"There are {activity_types} different activity categories "
                "in the dataset."
            )

        elif question == "Show me the least common activity.":
            least = counts.idxmin()
            answer = (
                f"{least} is the least common activity, "
                f"with {int(counts.min())} records."
            )

        else:
            answer = (
                f"The dataset contains {total} records across "
                f"{activity_types} activity types. "
                f"The most common activity is {most_common} "
                f"({most_percent}%)."
            )

        st.markdown(
            f"""
            <div class="panel">
            <h3 style="color:#5CE1E6;">🧠 NEUROCAST Insight</h3>
            <p>{answer}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        "This assistant answers using dataset statistics. "
        "It is not a general-purpose AI chatbot."
    )

# ---------------------------------
# 6. PERSONAL PROGRESS COMPARISON
# ---------------------------------

elif page == "Progress Comparison":

    st.markdown("## 📊 Personal Progress Comparison")

    if has_dates:
        dated = data.dropna(subset=["_DateTime"]).copy()
        dated["Week"] = dated["_DateTime"].dt.to_period("W").astype(str)

        weeks = sorted(dated["Week"].unique())

        if len(weeks) >= 2:
            current_week = weeks[-1]
            previous_week = weeks[-2]

            current_data = dated[dated["Week"] == current_week]
            previous_data = dated[dated["Week"] == previous_week]

            st.success(
                "Comparison uses the two most recent recorded weeks."
            )
            st.write(f"Current period: **{current_week}**")
            st.write(f"Previous period: **{previous_week}**")

        else:
            current_data = dated
            previous_data = pd.DataFrame(columns=dated.columns)
            st.info(
                "Only one recorded week is available. "
                "Showing its activity summary."
            )

    else:
        midpoint = len(data) // 2
        previous_data = data.iloc[:midpoint]
        current_data = data.iloc[midpoint:]

        st.info(
            "No dates found. Comparing first half and second half "
            "of the dataset, not actual calendar weeks."
        )

    comparison = pd.DataFrame({
        "Previous Period": previous_data["Activity"].value_counts(),
        "Current Period": current_data["Activity"].value_counts()
    }).fillna(0).astype(int)

    comparison.index.name = "Activity"
    comparison = comparison.reset_index()

    c1, c2 = st.columns(2)
    c1.metric("Previous Period Records", len(previous_data))
    c2.metric("Current Period Records", len(current_data))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=comparison["Activity"],
        y=comparison["Previous Period"],
        name="Previous Period"
    ))
    fig.add_trace(go.Bar(
        x=comparison["Activity"],
        y=comparison["Current Period"],
        name="Current Period"
    ))

    fig.update_layout(
        barmode="group",
        title="Activity Comparison",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E2E8F0"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(comparison, use_container_width=True, hide_index=True)

# ---------------------------------
# 7. AI REPORT GENERATOR
# ---------------------------------

elif page == "AI Report Generator":

    st.markdown("## 📄 NEUROCAST AI Report Generator")
    st.caption("Create a downloadable PDF summary of the activity dataset.")

    st.markdown("### Report Preview")

    st.metric("Total Predictions", total)
    st.metric("Different Activities", activity_types)
    st.metric("Most Common Activity", most_common)

    report_table = counts.rename_axis("Activity").reset_index(name="Records")

    st.dataframe(
        report_table,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Generate PDF Report", use_container_width=True):

        try:
            from reportlab.lib import colors as pdf_colors
            from reportlab.lib.pagesizes import A4
            from reportlab.platypus import (
                SimpleDocTemplate, Paragraph, Spacer, Table,
                TableStyle
            )
            from reportlab.lib.styles import getSampleStyleSheet

            buffer = BytesIO()
            doc = SimpleDocTemplate(
                buffer,
                pagesize=A4,
                rightMargin=40,
                leftMargin=40,
                topMargin=40,
                bottomMargin=40
            )

            styles = getSampleStyleSheet()
            story = []

            story.append(Paragraph(
                "NEUROCAST AI - Activity Analysis Report",
                styles["Title"]
            ))
            story.append(Spacer(1, 18))

            story.append(Paragraph(
                f"Total Predictions: {total}",
                styles["Normal"]
            ))
            story.append(Paragraph(
                f"Activity Categories: {activity_types}",
                styles["Normal"]
            ))
            story.append(Paragraph(
                f"Most Common Activity: {most_common}",
                styles["Normal"]
            ))
            story.append(Paragraph(
                f"Most Common Activity Percentage: {most_percent}%",
                styles["Normal"]
            ))
            story.append(Spacer(1, 18))

            table_data = [["Activity", "Number of Records"]]

            for activity_name, count in counts.items():
                table_data.append([str(activity_name), str(count)])

            report_table_pdf = Table(
                table_data,
                colWidths=[250, 180]
            )

            report_table_pdf.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0),
                 pdf_colors.HexColor("#12314D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), pdf_colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, pdf_colors.grey),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]))

            story.append(report_table_pdf)
            story.append(Spacer(1, 18))

            story.append(Paragraph(
                "Note: This report summarizes recorded activity "
                "predictions. It is not a medical or psychological "
                "assessment.",
                styles["Normal"]
            ))

            doc.build(story)
            buffer.seek(0)

            st.download_button(
                "⬇️ Download NEUROCAST AI PDF",
                data=buffer.getvalue(),
                file_name="NEUROCAST_AI_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

            st.success("PDF report generated successfully!")

        except ImportError:
            st.error(
                "PDF library is missing. Add reportlab to requirements.txt "
                "and redeploy the app."
            )

        except Exception as error:
            st.error(f"PDF generation error: {error}")

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.markdown("""
<div style="text-align:center;padding:15px;">
<h3 style="color:#5CE1E6;">🧠 NEUROCAST AI</h3>
<p style="color:#9FB3C8;">
Predictive Human Behaviour Intelligence
</p>
<p style="color:#70849D;font-size:12px;">
AI • Machine Learning • Data Science • Analytics
</p>
</div>
""", unsafe_allow_html=True)
