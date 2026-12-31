import joblib
import pandas as pd

model = joblib.load("activity_model.pkl")

path = "dataset/raw/UCI HAR Dataset/test/X_test.txt"
data = pd.read_csv(path, sep=r"\s+", header=None)

result = model.predict(data.iloc[[0]])

activities = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING"
}

print("NEUROCAST AI")
print("Predicted Activity:", activities[result[0]])