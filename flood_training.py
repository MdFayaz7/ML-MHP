"""
Flood prediction model training. Trains XGBoost on India flood dataset,
saves xgb_flood_model.pkl and india_flood_dataset_processed.csv.
Run: python flood_training.py
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOTS_DIR = "static/plots"

# -----------------------------
# Load dataset
# -----------------------------
data = pd.read_csv("india flood dataset.csv")

# Fix any column name issues (remove leading/trailing spaces)
data.columns = [col.strip() for col in data.columns]

# -----------------------------
# Features and target
# -----------------------------
# Use monthly columns as features
month_cols = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC']
X = data[month_cols]

# Target variable: ANNUAL
y = data['ANNUAL']

# -----------------------------
# Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Train XGBoost regressor
# -----------------------------
model = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# -----------------------------
# Predict and evaluate
# -----------------------------
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("XGBoost Regression Results")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# -----------------------------
# Save processed dataset
# -----------------------------
data.to_csv("india_flood_dataset_processed.csv", index=False)
print("Dataset saved as india_flood_dataset_processed.csv")

# -----------------------------
# Save trained model
# -----------------------------
joblib.dump(model, "xgb_flood_model.pkl")
print("Trained XGBoost model saved as xgb_flood_model.pkl")

# -----------------------------
# Visualizations
# -----------------------------
os.makedirs(PLOTS_DIR, exist_ok=True)

# 1) Actual vs Predicted scatter plot
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidth=0.5)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
ax.plot([min_val, max_val], [min_val, max_val], "r--", lw=2, label="Perfect fit")
ax.set_xlabel("Actual Annual Rainfall (mm)")
ax.set_ylabel("Predicted Annual Rainfall (mm)")
ax.set_title("Flood Model: Actual vs Predicted\nR² = {:.4f}, MSE = {:.2f}".format(r2, mse))
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "flood_actual_vs_predicted.png"), dpi=120, bbox_inches="tight")
plt.close()
print("Saved flood_actual_vs_predicted.png")

# 2) Residuals distribution
residuals = y_test.values - y_pred
fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(residuals, bins=50, edgecolor="black", alpha=0.7)
ax.axvline(0, color="red", linestyle="--", lw=2)
ax.set_xlabel("Residual (Actual - Predicted)")
ax.set_ylabel("Frequency")
ax.set_title("Flood Model: Residual Distribution")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "flood_residuals.png"), dpi=120, bbox_inches="tight")
plt.close()
print("Saved flood_residuals.png")

# 3) Feature importance
imp = model.feature_importances_
feat_names = month_cols
idx = sorted(range(len(imp)), key=lambda i: imp[i], reverse=True)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh([feat_names[i] for i in idx], [imp[i] for i in idx], color="steelblue", edgecolor="black")
ax.set_xlabel("Importance")
ax.set_title("Flood Model: Feature Importance (Monthly Rainfall)")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "flood_feature_importance.png"), dpi=120, bbox_inches="tight")
plt.close()
print("Saved flood_feature_importance.png")
