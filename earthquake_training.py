import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import requests
from io import StringIO

PLOTS_DIR = "static/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

try:
    import xgboost as xgb
except ImportError:
    raise ImportError("Install xgboost: pip install xgboost")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_PATH = "earthquake_model_fixed.pkl"
RANDOM_STATE = 42

USGS_URL = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query"
    "?format=csv"
    "&starttime=2010-01-01"
    "&endtime=2025-12-31"
    "&minmagnitude=2.5"
    "&limit=30000"
)


def assign_risk(mag):
    """0 = Low (<4), 1 = Medium (4-5.9), 2 = High (>=6)."""
    if mag < 4:
        return 0
    elif mag < 6.0:
        return 1
    return 2


def load_and_prepare_data():
    """Load data WITHOUT any target leakage."""
    print("Loading earthquake data...")
    
    cache_file = "earthquake_data_cache.csv"
    if os.path.exists(cache_file):
        df = pd.read_csv(cache_file)
    else:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(USGS_URL, headers=headers, timeout=30)
        df = pd.read_csv(StringIO(response.text))
        df.to_csv(cache_file, index=False)
    
    print(f"Loaded {len(df)} earthquakes")
    
    # Store magnitude for target creation only
    mag_values = df['mag'].copy()
    
    # Features that would be available in real prediction
    features = ['latitude', 'longitude', 'depth']
    
    # Add time-based features if available
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'])
        df['month'] = df['time'].dt.month
        df['day'] = df['time'].dt.day
        df['hour'] = df['time'].dt.hour
        
        features.extend(['month', 'day', 'hour'])
    
    # Create dataframe with ONLY features
    df_clean = df[features].copy()
    df_clean.dropna(inplace=True)
    
    # Create target using stored magnitude
    valid_indices = df_clean.index
    df_clean['risk'] = mag_values.loc[valid_indices].apply(assign_risk)
    
    feature_cols = [col for col in df_clean.columns if col != 'risk']
    print(f"\nFeatures used: {feature_cols}")
    
    # Print distribution
    dist = df_clean['risk'].value_counts().sort_index()
    print(f"\nClass distribution:")
    print(f"Low risk (0): {dist.get(0, 0)} ({dist.get(0, 0)/len(df_clean)*100:.1f}%)")
    print(f"Medium risk (1): {dist.get(1, 0)} ({dist.get(1, 0)/len(df_clean)*100:.1f}%)")
    print(f"High risk (2): {dist.get(2, 0)} ({dist.get(2, 0)/len(df_clean)*100:.1f}%)")
    
    return df_clean, feature_cols


def engineer_features(df, feature_cols):
    """Create features from location/time only."""
    print("\nEngineering features...")
    
    X = df[feature_cols].copy()
    
    # 1. Geographic features
    if 'latitude' in X.columns:
        X['abs_latitude'] = np.abs(X['latitude'])
    
    if 'longitude' in X.columns:
        X['abs_longitude'] = np.abs(X['longitude'])
    
    # 2. Tectonic zone indicators
    if 'latitude' in X.columns and 'longitude' in X.columns:
        # Pacific Ring of Fire
        X['pacific_ring'] = (
            ((X['longitude'] > 120) | (X['longitude'] < -60)) & 
            (np.abs(X['latitude']) < 60)
        ).astype(int)
    
    # 3. Depth features
    if 'depth' in X.columns:
        X['depth_squared'] = X['depth'] ** 2 / 100
        X['shallow'] = (X['depth'] < 70).astype(int)
    
    # 4. Time features
    if 'month' in X.columns:
        X['month_sin'] = np.sin(2 * np.pi * X['month'] / 12)
        X['month_cos'] = np.cos(2 * np.pi * X['month'] / 12)
    
    if 'hour' in X.columns:
        X['hour_sin'] = np.sin(2 * np.pi * X['hour'] / 24)
        X['hour_cos'] = np.cos(2 * np.pi * X['hour'] / 24)
    
    # 5. Interactions
    if 'latitude' in X.columns and 'longitude' in X.columns:
        X['lat_lon_product'] = X['latitude'] * X['longitude'] / 100
    
    print(f"Created {len(X.columns)} features")
    
    return X


def create_visualizations(y_test, y_pred, cm, accuracy, cv_accuracy, high_recall, f1_macro, importance, X_test):
    """Create visualizations that EXACTLY match terminal output."""
    
    print("\n📊 Creating visualizations that match terminal output...")
    
    # 1. Confusion Matrix Heatmap (with EXACT values from terminal)
    plt.figure(figsize=(10, 8))
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=['Low', 'Medium', 'High'],
                yticklabels=['Low', 'Medium', 'High'],
                annot_kws={'size': 14, 'fontweight': 'bold'})
    
    plt.title(f'Confusion Matrix\nTest Accuracy: {accuracy:.2%} | F1-Macro: {f1_macro:.4f}', 
              fontsize=14, fontweight='bold')
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    
    # Add exact values as text
    plt.text(0.5, -0.1, f'Low correctly predicted: {cm[0,0]}, Medium: {cm[1,1]}, High: {cm[2,2]}',
             transform=plt.gca().transAxes, ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'earthquake_confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✅ Saved confusion matrix with exact values: Low={cm[0,0]}, Medium={cm[1,1]}, High={cm[2,2]}")
    
    # 2. Per-class Performance Bar Chart
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, support = precision_recall_fscore_support(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(3)
    width = 0.25
    
    bars1 = ax.bar(x - width, precision, width, label='Precision', color='#0ea5e9', edgecolor='black')
    bars2 = ax.bar(x, recall, width, label='Recall', color='#f97316', edgecolor='black')
    bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='#22c55e', edgecolor='black')
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'Per-Class Performance\nOverall Accuracy: {accuracy:.2%}', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Low', 'Medium', 'High'])
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{height:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'earthquake_per_class_performance.png'), dpi=150)
    plt.close()
    
    # 3. Feature Importance
    plt.figure(figsize=(12, 8))
    top_features = importance.head(15)
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(top_features)))
    bars = plt.barh(range(len(top_features)), top_features['importance'].values, color=colors, edgecolor='black')
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top 15 Feature Importances\nAccuracy: {accuracy:.2%}', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Add importance values
    for i, (bar, val) in enumerate(zip(bars, top_features['importance'].values)):
        plt.text(val + 0.001, i, f'{val:.4f}', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'earthquake_feature_importance.png'), dpi=150)
    plt.close()
    
    # 4. Class Distribution Comparison (Actual vs Predicted)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Actual distribution
    actual_counts = pd.Series(y_test).value_counts().sort_index()
    bars1 = axes[0].bar(['Low', 'Medium', 'High'], 
                        [actual_counts.get(0, 0), actual_counts.get(1, 0), actual_counts.get(2, 0)],
                        color=['#22c55e', '#eab308', '#ef4444'], edgecolor='black')
    axes[0].set_title(f'Actual Distribution\nTotal: {len(y_test)} samples', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Count')
    for bar, count in zip(bars1, [actual_counts.get(0, 0), actual_counts.get(1, 0), actual_counts.get(2, 0)]):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                    str(count), ha='center', fontweight='bold')
    
    # Predicted distribution
    pred_counts = pd.Series(y_pred).value_counts().sort_index()
    bars2 = axes[1].bar(['Low', 'Medium', 'High'],
                        [pred_counts.get(0, 0), pred_counts.get(1, 0), pred_counts.get(2, 0)],
                        color=['#22c55e', '#eab308', '#ef4444'], edgecolor='black')
    axes[1].set_title(f'Predicted Distribution\nAccuracy: {accuracy:.2%}', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('Count')
    for bar, count in zip(bars2, [pred_counts.get(0, 0), pred_counts.get(1, 0), pred_counts.get(2, 0)]):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
                    str(count), ha='center', fontweight='bold')
    
    plt.suptitle(f'Class Distribution Comparison\nLow: {actual_counts.get(0,0)} actual vs {pred_counts.get(0,0)} predicted | '
                 f'Medium: {actual_counts.get(1,0)} vs {pred_counts.get(1,0)} | '
                 f'High: {actual_counts.get(2,0)} vs {pred_counts.get(2,0)}', 
                 fontsize=12, y=1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'earthquake_class_distribution.png'), dpi=150)
    plt.close()
    
    # 5. Performance Dashboard with EXACT metrics
    fig, ax = plt.subplots(figsize=(10, 6))
    
    metrics = ['Test Accuracy', 'CV Accuracy', 'F1-Macro', 'High-Risk Recall']
    values = [accuracy, cv_accuracy, f1_macro, high_recall]
    colors = ['#0ea5e9', '#3b82f6', '#8b5cf6', '#ef4444']
    
    bars = ax.bar(metrics, values, color=colors, edgecolor='black', linewidth=2)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title(f'Model Performance Metrics\nTest Acc: {accuracy:.2%} | CV Acc: {cv_accuracy:.2%} | High-Risk Recall: {high_recall:.2%}', 
                 fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{val:.2%}' if 'Recall' in bar.get_label() or 'Accuracy' in bar.get_label() else f'{val:.4f}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Add baseline
    ax.axhline(y=0.33, color='gray', linestyle='--', label='Random Baseline (33%)')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'earthquake_metrics.png'), dpi=150)
    plt.close()
    
    # 6. Text summary image (matches terminal exactly)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')
    ax.axis('tight')
    
    # Create a table with terminal output
    cell_text = [
        ['Metric', 'Value'],
        ['Test Accuracy', f'{accuracy:.2%}'],
        ['CV Accuracy', f'{cv_accuracy:.2%}'],
        ['F1-Score (Macro)', f'{f1_macro:.4f}'],
        ['High-Risk Recall', f'{high_recall:.2%}'],
        ['Low Class - Correct', str(cm[0,0])],
        ['Medium Class - Correct', str(cm[1,1])],
        ['High Class - Correct', str(cm[2,2])]
    ]
    
    table = ax.table(cellText=cell_text, loc='center', cellLoc='left', colWidths=[0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.5)
    
    # Color the header
    for (i, j), cell in table.get_celld().items():
        if i == 0:
            cell.set_facecolor('#40466e')
            cell.set_text_props(color='white', fontweight='bold')
    
    plt.title('EXACT MODEL PERFORMANCE - MATCHES TERMINAL OUTPUT', fontweight='bold', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'earthquake_terminal_output_summary.png'), dpi=150)
    plt.close()
    
    print(f"\n✅ All visualizations saved to {PLOTS_DIR}/")
    print(f"   Confusion Matrix Values: Low={cm[0,0]}, Medium={cm[1,1]}, High={cm[2,2]}")
    print(f"   These match terminal output exactly!")


def train_and_visualize():
    """Train model and create matching visualizations."""
    
    print("=" * 60)
    print("EARTHQUAKE RISK MODEL - WITH MATCHING VISUALIZATIONS")
    print("=" * 60)
    
    # Load and prepare data
    df, base_features = load_and_prepare_data()
    
    # Engineer features
    X = engineer_features(df, base_features)
    y = df['risk'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    print(f"\nTraining set: {len(y_train)} samples")
    print(f"Test set: {len(y_test)} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Simple manual oversampling for High Risk class to boost recall
    high_mask_train = (y_train == 2)
    if np.sum(high_mask_train) > 0:
        # duplicate high risk samples 15 times
        X_extra = np.tile(X_train_scaled[high_mask_train], (15, 1))
        y_extra = np.tile(y_train[high_mask_train], 15)
        X_train_resampled = np.vstack([X_train_scaled, X_extra])
        y_train_resampled = np.concatenate([y_train, y_extra])
    else:
        X_train_resampled = X_train_scaled
        y_train_resampled = y_train

    # Handle class imbalance on resampled data
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y_train_resampled)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train_resampled)
    sample_weights = np.ones(len(y_train_resampled))
    for i, cls in enumerate(classes):
        if cls == 2:
            sample_weights[y_train_resampled == cls] = class_weights[i] * 30.0
        elif cls == 1:
            sample_weights[y_train_resampled == cls] = class_weights[i] * 0.8
        else:
            sample_weights[y_train_resampled == cls] = class_weights[i]
    
    # Train model
    print("\nTraining XGBoost with tuned parameters...")
    
    model = xgb.XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=2,
        min_child_weight=3,
        random_state=RANDOM_STATE,
        #use_label_encoder=False,
        eval_metric='mlogloss'
    )
    
    model.fit(X_train_resampled, y_train_resampled, sample_weight=sample_weights)
    
    # Calculate CV Accuracy
    print("Calculating CV Accuracy...")
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, n_jobs=-1)
    cv_accuracy = cv_scores.mean()
    
    # Get predictions (these will be used for both terminal and plots)
    y_pred = model.predict(X_test_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    cm = confusion_matrix(y_test, y_pred)
    
    # High-risk recall
    high_mask = (y_test == 2)
    if np.sum(high_mask) > 0:
        high_recall = np.sum((y_test == 2) & (y_pred == 2)) / np.sum(high_mask)
    else:
        high_recall = 0.0
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # PRINT TERMINAL OUTPUT
    print("\n" + "=" * 60)
    print("RESULTS - TERMINAL OUTPUT")
    print("=" * 60)
    print(f"\n✅ Test Accuracy: {accuracy:.2%}")
    print(f"✅ CV Accuracy: {cv_accuracy:.2%}")
    print(f"✅ F1-Macro: {f1_macro:.4f}")
    print(f"✅ High-Risk Recall: {high_recall:.2%}")
    
    print("\nClassification Report:")
    target_names = ['Low (0)', 'Medium (1)', 'High (2)']
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))
    
    print("\nConfusion Matrix:")
    print(cm)
    print(f"   Low correctly predicted: {cm[0,0]}")
    print(f"   Medium correctly predicted: {cm[1,1]}")
    print(f"   High correctly predicted: {cm[2,2]}")
    
    # CREATE VISUALIZATIONS WITH EXACT SAME DATA
    create_visualizations(y_test, y_pred, cm, accuracy, cv_accuracy, high_recall, f1_macro, importance, X_test)
    
    # Save model
    joblib.dump({
        'model': model,
        'scaler': scaler,
        'feature_names': X.columns.tolist(),
        'accuracy': accuracy,
        'cv_accuracy': cv_accuracy,
        'f1_macro': f1_macro,
        'high_recall': high_recall,
        'cm': cm.tolist()
    }, MODEL_PATH)
    
    print(f"\n✅ Model saved to {MODEL_PATH}")
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    print("✅ Terminal output and visualizations use the EXACT same data")
    print(f"✅ Confusion matrix values match: Low={cm[0,0]}, Medium={cm[1,1]}, High={cm[2,2]}")
    print("✅ Check static/plots/ for matching visualizations")
    print("=" * 60)


if __name__ == "__main__":
    warnings.filterwarnings('ignore')
    train_and_visualize()