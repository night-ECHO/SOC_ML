import os
import json
import joblib
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

MODELS_DIR = r"d:\SOC\models"
PROCESSED_DIR = r"d:\SOC\data\processed"
FEATURES_PATH = os.path.join(MODELS_DIR, "feature_names.json")

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    print("Loading datasets...")
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv.gz"))
    val_df   = pd.read_csv(os.path.join(PROCESSED_DIR, "val.csv.gz"))
    
    # Load features to keep
    if not os.path.exists(FEATURES_PATH):
        # Generate default schema if not exists
        from preprocess import FEATURE_COLUMNS, LEAKING_COLUMNS
        features = [c for c in FEATURE_COLUMNS if c != 'Timestamp' and c not in LEAKING_COLUMNS]
        # save metadata
        meta = {
            "feature_columns_expected_by_api": FEATURE_COLUMNS,
            "feature_columns_fed_to_model": features,
            "leaking_columns_removed": LEAKING_COLUMNS,
            "pipeline_version": "v2"
        }
        with open(FEATURES_PATH, 'w') as f:
            json.dump(meta, f, indent=4)
    else:
        with open(FEATURES_PATH) as f:
            meta = json.load(f)
        features = meta["feature_columns_fed_to_model"]
        
    X_train, y_train = train_df[features].copy(), train_df["is_attack"]
    X_val, y_val     = val_df[features].copy(), val_df["is_attack"]
    
    print(f"Features count : {len(features)}")
    print(f"X_train shape  : {X_train.shape}")
    print(f"X_val shape    : {X_val.shape}")
    
    print("\n1. Training LightGBM (tuned, max 1000 trees, early stopping @ 50)...")
    clf_lgb = LGBMClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=6, num_leaves=63,
        min_child_samples=50, reg_alpha=0.1, reg_lambda=1.0,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
    )
    clf_lgb.fit(
        X_train, y_train, eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)]
    )
    
    print("\n2. Training XGBoost (tuned, max 1000 trees, early stopping @ 50)...")
    clf_xgb = XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=6, min_child_weight=50,
        reg_alpha=0.1, reg_lambda=1.0, subsample=0.8, colsample_bytree=0.8,
        random_state=42, eval_metric="logloss", early_stopping_rounds=50, verbosity=0
    )
    clf_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
    
    print("\n3. Training HistGradientBoosting (tuned, max 500 iter, early stopping @ 50)...")
    clf_hgb = HistGradientBoostingClassifier(
        max_iter=500, learning_rate=0.05, max_depth=6, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=True, n_iter_no_change=50,
        validation_fraction=0.1, random_state=42, verbose=0
    )
    clf_hgb.fit(X_train, y_train)
    
    # Save models
    print("\nSaving trained models...")
    joblib.dump(clf_lgb, os.path.join(MODELS_DIR, "lgb_model.joblib"))
    joblib.dump(clf_xgb, os.path.join(MODELS_DIR, "xgb_model.joblib"))
    joblib.dump(clf_hgb, os.path.join(MODELS_DIR, "hist_gb_model.joblib"))
    print("All models successfully trained and exported!")

if __name__ == "__main__":
    main()
