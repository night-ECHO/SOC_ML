import os
import time
import json
import shutil
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, fbeta_score

# Paths
MODELS_DIR    = r"d:\SOC\models"
TEST_DATA_PATH = r"d:\SOC\data\processed\test.csv.gz"
FEATURES_PATH  = os.path.join(MODELS_DIR, "feature_names.json")

MODEL_FILES = {
    "HistGradientBoosting": "hist_gb_model.joblib",
    "XGBoost": "xgb_model.joblib",
    "LightGBM": "lgb_model.joblib"
}

def main():
    print("="*65)
    print("             ML MODEL COMPARISON & SELECTION")
    print("="*65)

    # 1. Load test data & schema
    if not os.path.exists(TEST_DATA_PATH):
        raise FileNotFoundError(f"Test data not found at {TEST_DATA_PATH}. Make sure to preprocess first!")
    
    if not os.path.exists(FEATURES_PATH):
        raise FileNotFoundError(f"Feature metadata not found at {FEATURES_PATH}. Make sure to run the notebook first!")
        
    print(f"Loading test dataset from: {TEST_DATA_PATH}")
    test_df = pd.read_csv(TEST_DATA_PATH)
    
    with open(FEATURES_PATH) as f:
        meta = json.load(f)
    features = meta["feature_columns_fed_to_model"]
    
    X_test = test_df[features].copy()
    y_test = test_df["is_attack"]
    
    print(f"Test dataset shape: {X_test.shape}")
    
    # 2. Evaluate each model
    comparison_results = []
    
    for name, filename in MODEL_FILES.items():
        model_path = os.path.join(MODELS_DIR, filename)
        if not os.path.exists(model_path):
            print(f"\n❌ Error: Model file '{filename}' not found in {MODELS_DIR}!")
            print(f"Please run the notebook 'notebooks/Model_Pipeline.ipynb' cells to train and save all 3 models first.")
            return

        # Load model
        model = joblib.load(model_path)
        
        # Calculate file size in KB
        file_size_kb = os.path.getsize(model_path) / 1024.0
        
        # Make batch predictions and measure accuracy / metrics
        preds = model.predict(X_test)
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        f2 = fbeta_score(y_test, preds, beta=2, zero_division=0)
        
        # Measure single-row latency (simulate production microsecond latency)
        # We run on 100 random rows and take the average time in milliseconds
        latencies = []
        sample_rows = X_test.sample(n=100, random_state=42)
        for _, row in sample_rows.iterrows():
            row_df = pd.DataFrame([row])
            t0 = time.perf_counter()
            _ = model.predict(row_df)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0) # in ms
            
        avg_latency_ms = np.mean(latencies)
        
        comparison_results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "F2-Score": f2,
            "File Size (KB)": file_size_kb,
            "Inference Latency (ms)": avg_latency_ms,
            "path": model_path
        })
        
    # 3. Print comparison table
    print("\n" + "-"*105)
    print(f"{'Model Name':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'F2-Score':<10} | {'Size (KB)':<10} | {'Latency (ms)':<12}")
    print("-"*105)
    for res in comparison_results:
        print(f"{res['Model']:<22} | {res['Accuracy']:<10.4f} | {res['Precision']:<10.4f} | {res['Recall']:<10.4f} | {res['F1-Score']:<10.4f} | {res['F2-Score']:<10.4f} | {res['File Size (KB)']:<10.1f} | {res['Inference Latency (ms)']:<12.3f}")
    print("-"*105)
    
    # 4. Determine best model (based on test F2-score)
    best_res = max(comparison_results, key=lambda x: x["F2-Score"])
    print(f"\n🏆 Best Model Selected (by F2-Score): {best_res['Model']} (F2-Score: {best_res['F2-Score']:.4f}, Recall: {best_res['Recall']:.4f})")
    
    # 5. Copy best model to bestmodel.joblib
    dest_path = os.path.join(MODELS_DIR, "bestmodel.joblib")
    print(f"Copying '{MODEL_FILES[best_res['Model']]}' to '{dest_path}'...")
    shutil.copy2(best_res["path"], dest_path)
    
    print("\nSUCCESS: Model comparison and deployment to 'bestmodel.joblib' completed successfully!")
    print("="*65)

if __name__ == "__main__":
    main()
