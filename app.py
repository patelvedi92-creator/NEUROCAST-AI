import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="NEUROCAST AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 NEUROCAST AI")
st.subheader("Predictive Human Behaviour Intelligence")

st.markdown("---")

data = pd.read_csv("results/activity_results.csv")

activities = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}

data["Activity"] = data["Predicted_Activity"].map(activities)

total = len(data)

st.metric("Total Predictions", total)

chart = data["Activity"].value_counts().reset_index()
chart.columns = ["Activity", "Count"]

col1, col2 = st.columns(2)

with col1:
    fig1 = px.pie(
        chart,
        names="Activity",
        values="Count",
        title="Activity Distribution",
        hole=0.4
    )
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    fig2 = px.bar(
        chart,
        x="Activity",
        y="Count",
        title="Activity Comparison",
        color="Activity"
    )
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
st.success("NEUROCAST AI Dashboard Running Successfully!")