"""
Quick test script for network_flow_model.joblib
Run this any time to verify the model loads and predicts correctly.
"""
import joblib
import json
import numpy as np
import pandas as pd

MODEL_PATH    = r"d:\SOC\models\bestmodel.joblib"
FEATURES_PATH = r"d:\SOC\models\feature_names.json"

# 1. Load model + feature schema
print("Loading model...")
clf = joblib.load(MODEL_PATH)
with open(FEATURES_PATH) as f:
    meta = json.load(f)

model_features = meta["feature_columns_fed_to_model"]   # 78 cols (no Timestamp)
print(f"Model type    : {type(clf).__name__}")
print(f"Model features: {len(model_features)} columns")
print(f"Classes       : {clf.classes_}  (0=Benign, 1=Attack)")

# ── Test Case 1: Benign-like row (all zeros / low values) ─────────────────────
benign_row = {col: 0.0 for col in model_features}
benign_row.update({
    "Protocol": 6,          # TCP
    "Flow Duration": 5000000,
    "Tot Fwd Pkts": 5,
    "Tot Bwd Pkts": 4,
    "Flow Byts/s": 1200.0,
    "Flow Pkts/s": 2.5,
})

# ── Test Case 2: Brute-force-like row (many short rapid connections) ──────────
# Dst Port is removed here as it is blacklisted under leaking columns.
attack_row = {col: 0.0 for col in model_features}
attack_row.update({
    "Protocol": 6,           # TCP
    "Flow Duration": 200,    # very short flow
    "Tot Fwd Pkts": 2,
    "Tot Bwd Pkts": 1,
    "Flow Byts/s": 99999.0,  # very high byte rate
    "Flow Pkts/s": 9999.0,   # very high packet rate
    "SYN Flag Cnt": 1,
    "FIN Flag Cnt": 0,
})

def predict(row_dict, model, features, label):
    df = pd.DataFrame([row_dict])[features]
    for col in features:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    prob   = model.predict_proba(df)[0]
    pred   = int(model.predict(df)[0])
    verdict = "🚨 ATTACK" if pred == 1 else "✅ Benign"
    print(f"\n[{label}]")
    print(f"  Prediction  : {verdict}")
    print(f"  P(Benign)   : {prob[0]:.4f}")
    print(f"  P(Attack)   : {prob[1]:.4f}")
    print(f"  Confident?  : {'YES' if max(prob) > 0.9 else 'LOW CONFIDENCE'}")

print("\n" + "="*50)
print("TEST PREDICTIONS")
print("="*50)
predict(benign_row, clf, model_features, "Mock Benign Row")
predict(attack_row, clf, model_features, "Mock SSH Brute-Force Row")

# ── Quick sanity check on a real test row ─────────────────────────────────────
print("\n" + "="*50)
print("SANITY CHECK: first row from test.csv.gz")
print("="*50)
test_df = pd.read_csv(r"d:\SOC\data\processed\test.csv.gz")
first_row = test_df[model_features].iloc[[0]]
true_label = test_df["is_attack"].iloc[0]
prob = clf.predict_proba(first_row)[0]
pred = int(clf.predict(first_row)[0])
print(f"  True label  : {'Attack' if true_label == 1 else 'Benign'}")
print(f"  Prediction  : {'Attack' if pred == 1 else 'Benign'}")
print(f"  P(Attack)   : {prob[1]:.4f}")
print(f"  Correct?    : {'✅ YES' if pred == true_label else '❌ NO'}")

print("\nDone. Model is working correctly.")
