"""
Earthquake risk training script (no TensorFlow – avoids DLL issues on Windows).
Fetches USGS earthquake data, builds flattened sequences, trains XGBoost for
3-class risk (0=Low, 1=Medium, 2=High) with class-imbalance handling, prints
metrics, and saves model + scaler.
Run: python earthquake_training.py
Requires: pandas, numpy, scikit-learn, xgboost, requests; imblearn for SMOTE.
"""

import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

PLOTS_DIR = "static/plots"

try:
    import xgboost as xgb
except ImportError:
    raise ImportError("Install xgboost: pip install xgboost")

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SEQUENCE_STEPS = 10
MODEL_PATH = "earthquake_model.pkl"
RANDOM_STATE = 42

USGS_URL = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query"
    "?format=csv"
    "&starttime=2020-01-01"
    "&endtime=2025-12-31"
    "&minmagnitude=3"
    "&limit=15000"
)
FEATURE_COLS = ["latitude", "longitude", "depth", "mag"]


def assign_risk(mag):
    """0 = Low (<4), 1 = Medium (4–6), 2 = High (>=6)."""
    if mag < 4.0:
        return 0
    elif mag < 6.0:
        return 1
    return 2


def load_earthquake_data():
    """Fetch USGS CSV and return cleaned DataFrame with risk labels."""
    print("Fetching earthquake data from USGS...")
    try:
        df = pd.read_csv(USGS_URL)
    except Exception as e:
        raise RuntimeError(f"Failed to fetch USGS data: {e}")

    if not all(c in df.columns for c in FEATURE_COLS):
        raise ValueError(f"USGS CSV missing columns. Need: {FEATURE_COLS}")

    df = df[FEATURE_COLS].copy()
    df.dropna(inplace=True)
    df["risk"] = df["mag"].apply(assign_risk)
    print(f"Loaded {len(df)} events. Risk counts:\n{df['risk'].value_counts().sort_index()}")
    return df


def make_sequences_flat(X, y, steps=10):
    """Build flattened sequences: each row = X[i:i+steps] flattened, target = y[i+steps]."""
    Xs, ys = [], []
    for i in range(len(X) - steps):
        Xs.append(X[i : i + steps].flatten())
        ys.append(y[i + steps])
    return np.array(Xs), np.array(ys)


def main():
    # 1) Load data
    df = load_earthquake_data()
    X = df[FEATURE_COLS].values
    y = df["risk"].values

    # 2) Scale features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # 3) Flattened sequences (one row = 10 events * 4 features = 40 columns)
    X_flat, y_seq = make_sequences_flat(X_scaled, y, steps=SEQUENCE_STEPS)
    print(f"\nFeature matrix shape: X={X_flat.shape}, y={y_seq.shape}")

    # 4) Split (stratify so all classes appear in train and test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_flat, y_seq, test_size=0.2, random_state=RANDOM_STATE, stratify=y_seq
    )
    print(f"Train: {len(y_train)}, Test: {len(y_test)}")
    print(f"Train class counts: Low={np.sum(y_train==0)}, Medium={np.sum(y_train==1)}, High={np.sum(y_train==2)}")

    # 5) Handle class imbalance: SMOTE on training set only (never on test)
    X_fit, y_fit = X_train, y_train
    if HAS_SMOTE:
        n_high_train = int(np.sum(y_train == 2))
        if n_high_train >= 6:
            smote_target_high = min(1000, max(500, n_high_train * 5))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X_fit, y_fit = SMOTE(
                    sampling_strategy={2: smote_target_high},
                    random_state=RANDOM_STATE,
                    k_neighbors=min(5, n_high_train - 1),
                ).fit_resample(X_train, y_train)
            print(f"After SMOTE (train only): {X_fit.shape[0]} samples, High={np.sum(y_fit==2)}")
        else:
            print("SMOTE skipped: too few High samples in train for k_neighbors.")
    else:
        print("imblearn not installed; using class weighting only (pip install imbalanced-learn for SMOTE).")

    # 6) Class weights so model learns High (2): balanced sample_weight for XGBoost
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_fit)

    # 7) XGBoost with anti-overfitting and weighted fit
    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.3,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric="mlogloss",
    )
    print("\nTraining XGBoost (with class weighting)...")
    model.fit(X_fit, y_fit, sample_weight=sample_weight)

    # 8) Evaluation on untouched test set (no SMOTE, no reweighting)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Classification report with zero_division=0 to avoid UndefinedMetricWarning
    target_names = ["Low", "Medium", "High"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report_str = classification_report(
            y_test, y_pred, target_names=target_names, zero_division=0
        )

    n_high_test = int(np.sum(y_test == 2))
    if n_high_test > 0:
        recall_high = np.sum((y_test == 2) & (y_pred == 2)) / n_high_test
    else:
        recall_high = 0.0

    print("\n" + "=" * 50)
    print("OUTPUT – Evaluation on test set (test data never resampled)")
    print("=" * 50)
    print(f"Test accuracy: {acc:.4f}")
    print("\nClassification report:")
    print(report_str)
    print("High-risk (class 2) recall: {:.4f}".format(recall_high))
    print("Confusion matrix (Rows = True, Cols = Predicted; 0=Low, 1=Medium, 2=High):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print("=" * 50)

    n_cv = max(2, min(5, len(y_seq) // 4))
    cv_scores = None
    if len(y_seq) >= 10:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_scores = cross_val_score(model, X_flat, y_seq, cv=n_cv, scoring="accuracy")
        print(f"\nCross-validation accuracy ({n_cv}-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # 7) Save single pkl for earth_quake.py (no .keras)
    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_cols": FEATURE_COLS,
        "sequence_steps": SEQUENCE_STEPS,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nModel and scaler saved to {MODEL_PATH}")

    # Visualizations
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # 1) Confusion matrix heatmap
    target_names = ["Low", "Medium", "High"]
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Oranges")
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(target_names)
    ax.set_yticklabels(target_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Earthquake Model: Confusion Matrix\nTest Accuracy = {:.2%}".format(acc))
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.colorbar(im, ax=ax, label="Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "earthquake_confusion_matrix.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved earthquake_confusion_matrix.png")

    # 2) Class distribution in dataset
    class_counts = df["risk"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(target_names, [class_counts.get(i, 0) for i in range(3)], color=["#22c55e", "#eab308", "#ef4444"], edgecolor="black")
    ax.set_ylabel("Count")
    ax.set_title("Earthquake Dataset: Class Distribution")
    for bar, c in zip(bars, [class_counts.get(i, 0) for i in range(3)]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, str(c), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "earthquake_class_distribution.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved earthquake_class_distribution.png")

    # 3) Top feature importance (flattened sequence - use f0, f1, ... f39 or grouped)
    imp = model.feature_importances_
    top_n = min(15, len(imp))
    idx = sorted(range(len(imp)), key=lambda i: imp[i], reverse=True)[:top_n]
    feat_labels = [f"Seq_{i // 4}_" + FEATURE_COLS[i % 4] for i in idx]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(feat_labels, [imp[i] for i in idx], color="#f97316", alpha=0.8, edgecolor="black")
    ax.set_xlabel("Importance")
    ax.set_title("Earthquake Model: Top {} Feature Importance (Sequence Features)".format(top_n))
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "earthquake_feature_importance.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved earthquake_feature_importance.png")

    # 4) Metrics summary bar
    fig, ax = plt.subplots(figsize=(5, 4))
    metrics = ["Test Acc", "CV Acc", "High Recall"]
    values = [acc, cv_scores.mean() if cv_scores is not None else 0, recall_high]
    colors = ["#0ea5e9", "#8b5cf6", "#ef4444"]
    ax.bar(metrics, values, color=colors, edgecolor="black")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Earthquake Model: Key Metrics")
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, "{:.2%}".format(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "earthquake_metrics.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("Saved earthquake_metrics.png")

    print("Done.")


if __name__ == "__main__":
    main()
