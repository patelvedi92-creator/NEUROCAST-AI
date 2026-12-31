import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

path = "dataset/raw/UCI HAR Dataset/"

X_train = pd.read_csv(path + "train/X_train.txt", sep=r"\s+", header=None)
y_train = pd.read_csv(path + "train/y_train.txt", header=None)

X_test = pd.read_csv(path + "test/X_test.txt", sep=r"\s+", header=None)
y_test = pd.read_csv(path + "test/y_test.txt", header=None)

model = RandomForestClassifier()
model.fit(X_train, y_train.values.ravel())
joblib.dump(model, "activity_model.pkl")
print("Model Saved Successfully!")

print("Model Training Completed!")
print("Accuracy:", model.score(X_test, y_test))

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))