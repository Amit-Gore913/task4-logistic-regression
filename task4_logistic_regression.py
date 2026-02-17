
"""
Task 4: Classification with Logistic Regression

IMPORTANT:
Make sure 'data.csv' is in the SAME folder as this file before running.

Run using:
python task4_logistic_regression.py
"""

# ==============================
# 1. Import Required Libraries
# ==============================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve
)

# ==============================
# 2. Load Dataset
# ==============================

df = pd.read_csv("data.csv")

print("Initial Dataset Shape:", df.shape)
print(df.head())

# ==============================
# 3. Data Cleaning
# ==============================

# Drop unnecessary columns
df = df.drop(columns=["id", "Unnamed: 32"])

# Convert diagnosis column to binary
# M -> 1 (Malignant)
# B -> 0 (Benign)
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

print("\nAfter Cleaning Shape:", df.shape)

# ==============================
# 4. Define Features and Target
# ==============================

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# ==============================
# 5. Train-Test Split
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# 6. Standardize Features
# ==============================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# 7. Train Logistic Regression Model
# ==============================

model = LogisticRegression(max_iter=10000)
model.fit(X_train_scaled, y_train)

# ==============================
# 8. Predictions
# ==============================

y_pred = model.predict(X_test_scaled)
y_probs = model.predict_proba(X_test_scaled)[:, 1]

# ==============================
# 9. Evaluation Metrics
# ==============================

cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_probs)

print("\nConfusion Matrix:")
print(cm)

print("\nPrecision:", precision)
print("Recall:", recall)
print("ROC-AUC Score:", roc_auc)

# ==============================
# 10. ROC Curve
# ==============================

fpr, tpr, thresholds = roc_curve(y_test, y_probs)

plt.figure()
plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.show()

# ==============================
# 11. Threshold Tuning
# ==============================

custom_threshold = 0.3

y_pred_custom = (y_probs >= custom_threshold).astype(int)

cm_custom = confusion_matrix(y_test, y_pred_custom)
precision_custom = precision_score(y_test, y_pred_custom)
recall_custom = recall_score(y_test, y_pred_custom)

print("\nUsing Custom Threshold =", custom_threshold)
print("Confusion Matrix:")
print(cm_custom)
print("Precision:", precision_custom)
print("Recall:", recall_custom)

# ==============================
# 12. Sigmoid Function Explanation
# ==============================

"""
Logistic Regression uses the Sigmoid Function:

        1
-----------------
1 + e^(-z)

It converts any real value into a probability between 0 and 1.

Default classification threshold = 0.5
If probability >= threshold -> Class 1
If probability < threshold  -> Class 0

Changing threshold changes model sensitivity.
"""
