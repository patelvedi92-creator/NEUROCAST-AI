import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

model = joblib.load("notebooks/activity_model.pkl")

path = "dataset/raw/UCI HAR Dataset/test/X_test.txt"
data = pd.read_csv(path, sep=r"\s+", header=None)

y_pred = model.predict(data)

y_true = pd.read_csv(
    "dataset/raw/UCI HAR Dataset/test/y_test.txt",
    header=None
).values.ravel()

cm = confusion_matrix(y_true, y_pred)

sns.heatmap(cm, annot=True, fmt="d")
plt.title("NEUROCAST AI")
plt.savefig("NEUROCAST_Pie_Chart.png", dpi=300, bbox_inches="tight")
plt.savefig("NEUROCAST_Confusion_Matrix.png")
import os

os.makedirs("results", exist_ok=True)

results_df = pd.DataFrame({
    "Actual Activity": y_true,
    "Predicted Activity": y_pred
})

results_df.to_csv("results/activity_results.csv", index=False)

print("Activity results CSV saved successfully!")
plt.show()