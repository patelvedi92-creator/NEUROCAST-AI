import pandas as pd
import joblib

model = joblib.load("activity_model.pkl")

path = "dataset/raw/UCI HAR Dataset/test/X_test.txt"
data = pd.read_csv(path, sep=r"\s+", header=None)

result = model.predict(data)

df = pd.DataFrame({
    "Predicted_Activity": result
})

df.to_csv("activity_results.csv", index=False)

print("CSV File Saved Successfully!")