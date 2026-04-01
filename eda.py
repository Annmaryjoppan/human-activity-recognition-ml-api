import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

base_path = "./UCI HAR Dataset/"

# Load data
features = pd.read_csv(base_path + "features.txt", sep="\s+", header=None)
feature_names = features[1].tolist()

X_train = pd.read_csv(base_path + "train/X_train.txt", sep="\s+", header=None)
X_train.columns = feature_names

y_train = pd.read_csv(base_path + "train/y_train.txt", header=None)

activity_labels = pd.read_csv(base_path + "activity_labels.txt", sep="\s+", header=None)

# Map labels
activity_map = dict(zip(activity_labels[0], activity_labels[1]))
y_train[0] = y_train[0].map(activity_map)
print(y_train[0].value_counts())
plt.figure(figsize=(8,5))
sns.countplot(x=y_train[0])
plt.xticks(rotation=45)
plt.title("Activity Distribution")
plt.show()
print(X_train.head())
print(X_train.describe())
plt.figure(figsize=(10,8))
corr = X_train.iloc[:, :20].corr()  # only first 20 features
sns.heatmap(corr, cmap="coolwarm")
plt.title("Feature Correlation (Sample)")
plt.show()