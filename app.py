import streamlit as st
import pandas as pd
import plotly.express as px
import sqlite3
import hashlib
import secrets
from pathlib import Path

st.set_page_config(
    page_title="NEUROCAST AI",
    page_icon="🧠",
    layout="wide"
)

# DATABASE
conn = sqlite3.connect("users.db", check_same_thread=False)
conn.execute("""
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    password TEXT NOT NULL,
    salt TEXT NOT NULL
)
""")
conn.commit()

def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        200000
    ).hex()

def register(username, password):
    username = username.strip()

    if not username or not password:
        return False, "Fill all fields."

    if len(password) < 8:
        return False, "Password must be at least 8 characters."

    try:
        salt = secrets.token_hex(16)
        hashed = hash_password(password, salt)

        conn.execute(
            "INSERT INTO users VALUES (?, ?, ?)",
            (username, hashed, salt)
        )
        conn.commit()
        return True, "Account created successfully!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."

def login(username, password):
    result = conn.execute(
        "SELECT password, salt FROM users WHERE username=?",
        (username.strip(),)
    ).fetchone()

    if result:
        stored_hash, salt = result
        entered_hash = hash_password(password, salt)

        if secrets.compare_digest(stored_hash, entered_hash):
            return True

    return False

# SESSION
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

# LOGIN PAGE
if not st.session_state.logged_in:

    st.title("🧠 NEUROCAST AI")
    st.subheader("Predictive Human Behaviour Intelligence")

    st.markdown("---")

    tab1, tab2 = st.tabs(["Login", "Create Account"])

    with tab1:
        st.subheader("User Login")

        username = st.text_input("Username", key="login_user")
        password = st.text_input(
            "Password",
            type="password",
            key="login_pass"
        )

        if st.button("Login", use_container_width=True):
            if login(username, password):
                st.session_state.logged_in = True
                st.session_state.username = username.strip()
                st.rerun()
            else:
                st.error("Invalid username or password.")

    with tab2:
        st.subheader("New User Registration")

        new_user = st.text_input("Create Username")
        new_pass = st.text_input(
            "Create Password",
            type="password"
        )
        confirm_pass = st.text_input(
            "Confirm Password",
            type="password"
        )

        if st.button("Register", use_container_width=True):

            if new_pass != confirm_pass:
                st.error("Passwords do not match.")

            else:
                success, message = register(new_user, new_pass)

                if success:
                    st.success(message)
                    st.info("Now go to Login and sign in.")
                else:
                    st.error(message)

    st.stop()

# MAIN DASHBOARD
st.sidebar.title("🧠 NEUROCAST AI")
st.sidebar.success("Welcome, " + st.session_state.username)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Activity Tracking",
        "Behaviour Analysis",
        "Prediction History",
        "Reports",
        "AI Recommendations",
        "My Profile"
    ]
)

if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.rerun()

# LOAD CSV
file = Path("results/activity_results.csv")

if not file.exists():
    file = Path("activity_results.csv")

st.title("🧠 NEUROCAST AI")
st.caption("Predictive Human Behaviour Intelligence")

if not file.exists():
    st.error("Activity results CSV not found.")
    st.stop()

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
data["Activity"] = data["Activity"].fillna("Unknown")

if page == "Dashboard":

    st.header("Overview Dashboard")

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Predictions", len(data))
    c2.metric("Activity Types", data["Activity"].nunique())
    c3.metric("Most Common", data["Activity"].mode()[0])

    chart = data["Activity"].value_counts().reset_index()
    chart.columns = ["Activity", "Count"]

    col1, col2 = st.columns(2)

    with col1:
        fig = px.pie(
            chart,
            names="Activity",
            values="Count",
            hole=0.4,
            title="Activity Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            chart,
            x="Activity",
            y="Count",
            title="Activity Comparison"
        )
        st.plotly_chart(fig, use_container_width=True)

elif page == "Activity Tracking":

    st.header("Activity Tracking")
    st.dataframe(data, use_container_width=True)

elif page == "Behaviour Analysis":

    st.header("Behaviour Analysis")

    counts = data["Activity"].value_counts()

    for name, count in counts.items():
        percentage = count / len(data)
        st.write(f"{name}: {percentage:.1%}")
        st.progress(float(percentage))

elif page == "Prediction History":

    st.header("Prediction History")
    st.dataframe(data, use_container_width=True)

    st.download_button(
        "Download CSV",
        data.to_csv(index=False).encode("utf-8"),
        "neurocast_history.csv",
        "text/csv"
    )

elif page == "Reports":

    st.header("Activity Reports")
    st.dataframe(
        data["Activity"].value_counts().rename("Count"),
        use_container_width=True
    )

elif page == "AI Recommendations":

    st.header("🤖 AI Recommendations")

    common = data["Activity"].mode()[0]
    st.metric("Most Common Activity", common)

    recommendations = {
        "Walking": "Maintain a varied daily activity routine.",
        "Walking Upstairs": "Keep a balanced activity routine.",
        "Walking Downstairs": "Review your activity patterns.",
        "Sitting": "Consider taking regular movement breaks.",
        "Standing": "Maintain a balanced routine.",
        "Laying": "Maintain a consistent daily routine."
    }

    st.success(recommendations.get(common, "Review activity records."))

elif page == "My Profile":

    st.header("👤 My Profile")

    st.write("Username:", st.session_state.username)
    st.write("Account Status: Active")
    st.write("Project: NEUROCAST AI")
    st.write("Role: User")

    st.info("Welcome to your NEUROCAST AI profile.")

st.markdown("---")
st.caption("NEUROCAST AI | Predictive Human Behaviour Intelligence")
