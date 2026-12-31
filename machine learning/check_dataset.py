import pandas as pd

path = "dataset/raw/UCI HAR Dataset/"

# Load training data
X_train = pd.read_csv(path + "train/X_train.txt", sep=r"\s+", header=None)
y_train = pd.read_csv(path + "train/y_train.txt", header=None)

# Load testing data
X_test = pd.read_csv(path + "test/X_test.txt", sep=r"\s+", header=None)
y_test = pd.read_csv(path + "test/y_test.txt", header=None)

print("Training Data:", X_train.shape)
print("Training Labels:", y_train.shape)

print("Testing Data:", X_test.shape)
print("Testing Labels:", y_test.shape)

print("Dataset Loaded Successfully!")
print("Missing Values:", X_train.isnull().sum().sum())
print("Missing Values:", X_test.isnull().sum().sum())
labels = pd.read_csv(
    "dataset/raw/UCI HAR Dataset/activity_labels.txt",
    sep=r"\s+",
    header=None
)

print(labels)