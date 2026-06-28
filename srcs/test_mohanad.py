"""
NIDS Model Test & Visualization Script
Tests the 'professor mohanad sarhan.joblib' model on a balanced data sample
and generates comparative evaluation plots.
"""

import os
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
# Use Agg backend for headless systems to prevent GUI window blocking
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    confusion_matrix, roc_curve, auc, ConfusionMatrixDisplay
)

# Paths
MODELS_DIR = r"d:\SOC\models"
MODEL_PATH = os.path.join(MODELS_DIR, "professor mohanad sarhan.joblib")
META_PATH  = os.path.join(MODELS_DIR, "feature_names_mohanad.json")
DATA_DIR   = r"d:\SOC\data\idk\DATA train"

def main():
    print("=" * 60)
    print("             NIDS MODEL TEST & VISUALIZATION")
    print("=" * 60)

    # 1. Check model files existence
    if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
        raise FileNotFoundError("Model or feature metadata not found. Please train the model first using train_mohanad.ipynb.")

    # 2. Load model and metadata
    print("Loading model and schema metadata...")
    clf = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    
    expected_features = meta["feature_columns_expected_by_model"]
    dropped_cols = meta["dropped_columns"]
    print(f"Model successfully loaded: {type(clf).__name__}")
    print(f"Features expected by model: {len(expected_features)} columns")

    # 3. Locate dataset to test
    test_csv_path = meta.get("combined_test_csv", r"d:\SOC\data\combined_test.csv")
    if not os.path.exists(test_csv_path):
        raise FileNotFoundError(f"Combined test CSV not found at {test_csv_path}. Please run train_mohanad.ipynb first to generate it.")
        
    print(f"Loading pre-generated combined test split from: {test_csv_path}")
    df = pd.read_csv(test_csv_path)

    # 4. Clean and preprocess test sample
    print("Preprocessing test sample...")
    # Convert inputs, handle missing/inf values
    for col in expected_features:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # For any expected features not in df, fill with 0
    missing_features = [col for col in expected_features if col not in df.columns]
    if missing_features:
        print(f"Warning: {len(missing_features)} expected features are missing in the test set. Filling with 0.0.")
        for col in missing_features:
            df[col] = 0.0
            
    df[expected_features] = df[expected_features].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Extract target and features
    if "Label" not in df.columns:
        raise ValueError("Target column 'Label' not found in test sample.")
        
    y_test = df["Label"].astype(int)
    X_test = df[expected_features].copy()
    
    # Clip values to float32 range to prevent overflow in scikit-learn
    f32_min = np.finfo(np.float32).min
    f32_max = np.finfo(np.float32).max
    X_test = X_test.clip(lower=f32_min, upper=f32_max)

    print(f"Test sample shape: {X_test.shape}")
    print(f"Label distribution:\n{y_test.value_counts().rename({0: 'Benign', 1: 'Attack'}).to_string()}")

    # 5. Inference & Predictions
    print("\nRunning inference...")
    t0 = time.perf_counter()
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    t1 = time.perf_counter()
    total_time = (t1 - t0) * 1000.0
    print(f"Inference complete in {total_time:.2f} ms ({total_time/len(X_test):.4f} ms/row average)")

    # 6. Evaluation metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    f2 = fbeta_score(y_test, y_pred, beta=2, zero_division=0)

    print("\n" + "="*45)
    print("             TEST SET PERFORMANCE")
    print("="*45)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f} (detection rate)")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  F2-Score  : {f2:.4f} (recall-weighted)")
    print("="*45)

    # 7. Generate Visual Report
    print("\nGenerating visualization plots...")
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))

    # Plot 1: Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Attack"]).plot(ax=ax[0], cmap="Blues")
    ax[0].set_title("Confusion Matrix")

    # Plot 2: ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    ax[1].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax[1].set_xlim([0.0, 1.0])
    ax[1].set_ylim([0.0, 1.05])
    ax[1].set_xlabel("False Positive Rate")
    ax[1].set_ylabel("True Positive Rate")
    ax[1].set_title("Receiver Operating Characteristic (ROC)")
    ax[1].legend(loc="lower right")

    # Plot 3: Probability Distribution by Class
    sns.kdeplot(data=pd.DataFrame({"prob": y_prob, "label": y_test}), 
                x="prob", hue="label", fill=True, ax=ax[2], palette={0: "green", 1: "red"},
                alpha=0.5, warn_singular=False)
    ax[2].set_title("Prediction Probability Distribution")
    ax[2].set_xlabel("Predicted Probability of Attack")
    ax[2].set_ylabel("Density")
    ax[2].legend(labels=["Attack", "Benign"], loc="upper center")

    plt.tight_layout()
    
    # Save visualization to disk
    save_path = os.path.join(MODELS_DIR, "test_results_mohanad.png")
    plt.savefig(save_path, dpi=150)
    print(f"Visual report successfully generated and saved to:\n  -> {save_path}")

if __name__ == "__main__":
    main()
