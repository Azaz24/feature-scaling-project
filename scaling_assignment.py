import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Task 1:Create dataset
data = {
    "feature_1": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
    "feature_2": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
    "target":    [0, 0, 0, 0, 1, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# Task 2: Split features and target
X = df[["feature_1", "feature_2"]]
y = df["target"]

# Task 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Task 4: Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Task 5:Final output
print("Scaled X_train:")
print(X_train_scaled)

print("\nScaled X_test:")
print(X_test_scaled)