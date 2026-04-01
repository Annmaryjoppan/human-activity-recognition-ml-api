import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

def load_data():
    base_path = "UCI HAR Dataset/UCI HAR Dataset"

    X_train = pd.read_csv(
        os.path.join(base_path, "train", "X_train.txt"),
        sep=r"\s+",
        header=None
    )

    y_train = pd.read_csv(
        os.path.join(base_path, "train", "y_train.txt"),
        header=None
    )

    X_test = pd.read_csv(
        os.path.join(base_path, "test", "X_test.txt"),
        sep=r"\s+",
        header=None
    )

    y_test = pd.read_csv(
        os.path.join(base_path, "test", "y_test.txt"),
        header=None
    )

    return X_train, X_test, y_train, y_test


def preprocess_data(X_train, X_test):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled