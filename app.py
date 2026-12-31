import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="NEUROCAST AI", page_icon="🧠", layout="wide")

st.title("🧠 NEUROCAST AI")
st.subheader("Predictive Human Behaviour Intelligence")

from pathlib import Path

file = Path("results/activity_results.csv")

if not file.exists():
    file = Path("activity_results.csv")

data = pd.read_csv(file)

activities = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}

data["Activity"] = data["Predicted Activity"].map(activities)

st.metric("Total Predictions", len(data))

chart = data["Activity"].value_counts().reset_index()
chart.columns = ["Activity", "Count"]

col1, col2 = st.columns(2)

with col1:
    fig = px.pie(chart, names="Activity", values="Count", title="Activity Distribution")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.bar(chart, x="Activity", y="Count", title="Activity Comparison")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Activity History")
st.dataframe(data, use_container_width=True)

st.subheader("AI Recommendation")
activity = data["Activity"].mode()[0]
st.success("Your most common activity is: " + activity)

st.info("Keep maintaining your daily activity routine.")

st.success("NEUROCAST AI Dashboard Running Successfully!")