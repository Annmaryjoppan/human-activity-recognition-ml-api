import requests
import pandas as pd

# Load one row from dataset
sample = pd.read_csv(
    "UCI HAR Dataset/UCI HAR Dataset/test/X_test.txt",
    sep=r"\s+",
    header=None
)

features = sample.iloc[0].tolist()

response = requests.post(
    "http://127.0.0.1:8000/predict",
    json={"features": features}
)

print(response.json())