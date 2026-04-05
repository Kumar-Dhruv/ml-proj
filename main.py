# ==========================================
# CREDIT CARD FRAUD DETECTION (FINAL)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score,roc_curve

# 1. LOAD DATA
df = pd.read_csv("fraudTest_optimized.csv")

# 6. ENCODE
label_cols = ['merchant','category','gender','city','state','job']

for col in label_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# 7. SPLIT
X = df.drop("is_fraud", axis=1)
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==========================================
# 8. RANDOM FOREST (MAIN MODEL)
# ==========================================
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
)

rf_model.fit(X_train, y_train)

# Predictions
y_prob_rf = rf_model.predict_proba(X_test)[: , 1]
y_pred_rf = (y_prob_rf > 0.3).astype(int)

print("\n===== RANDOM FOREST =====")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_rf))

# ==========================================
# 9. DECISION TREE (ENTROPY)
# ==========================================
# dt_model = DecisionTreeClassifier(
#     criterion='entropy',   # INFORMATION GAIN 🔥
#     class_weight='balanced',
#     max_depth=5
# )

# dt_model.fit(X_train, y_train)

# y_prob_dt = dt_model.predict_proba(X_test)[:,1]
# y_pred_dt = dt_model.predict(X_test)

# print("\n===== DECISION TREE (ENTROPY)")
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))
# print("\nClassification Report:\n", classification_report(y_test, y_pred_dt))
# print("ROC-AUC:", roc_auc_score(y_test, y_prob_dt))

# ==========================================
# 10. ROC CURVE
# ==========================================
fpr_rf, tpr_rf = roc_curve(y_test, y_prob_rf)

plt.plot(fpr_rf, tpr_rf, label="Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()  
plt.show()

# ==========================================
# 11. FEATURE IMPORTANCE
# ==========================================
importances = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop Features:\n", importances.head(5))


# 100 est = 0.9, 0.73 0.81
# 200 = 0.91, 0.74, 0.82
# 400 = 0.9, 0.74 ,0.81
# 500 = 0.9 0.74, 0.81