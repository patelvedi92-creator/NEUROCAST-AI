import os
import joblib
import pandas as pd
import mysql.connector
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
app = FastAPI(title="NEUROCAST AI")
# CORS Settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load AI Model
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "machine learning",
    "har_activity_model.pkl"
)
model = joblib.load(MODEL_PATH)
# MySQL Connection
def get_db_connection():
    return mysql.connector.connect (
        host="localhost",
        user="neurocast_user",
        password=os.getenv("DB_PASSWORD"),
        database="neurocast_ai"
    )
# Activity Names
activity_labels = {
    1: "Walking",
    2: "Walking Upstairs",
    3: "Walking Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying"
}
class ActivityData(BaseModel):
    features: list[float]
@app.get("/")
def home():
    return {
        "message": "NEUROCAST AI Backend is Running!"
    }
@app.post("/predict")
def predict(data: ActivityData):
    if len(data.features) != 561:
        return {
            "error": "Please provide exactly 561 features"
        }
    input_data = pd.DataFrame([data.features])
    prediction = model.predict(input_data)
    activity = activity_labels[int(prediction[0])]
    # Save Prediction in MySQL
    connection = get_db_connection()
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO prediction_history (predicted_activity)
        VALUES (%s)
        """,
        (activity,)
    )
    connection.commit()
    cursor.close()
    connection.close()
    return {
        "predicted_activity": activity,
        "database_status": "Prediction Saved Successfully"
    }
@app.get("/history")
def get_history():
    connection = get_db_connection()
    cursor = connection.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT id, predicted_activity, prediction_time
        FROM prediction_history
        ORDER BY id DESC
        """
    )
    records = cursor.fetchall()
    cursor.close()
    connection.close()
    return records
