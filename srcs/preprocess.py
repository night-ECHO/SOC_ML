import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Define the exact 79 features expected from the plugin/dashboard
FEATURE_COLUMNS = [
    "Dst Port", "Protocol", "Timestamp", "Flow Duration", "Tot Fwd Pkts", 
    "Tot Bwd Pkts", "TotLen Fwd Pkts", "TotLen Bwd Pkts", "Fwd Pkt Len Max", 
    "Fwd Pkt Len Min", "Fwd Pkt Len Mean", "Fwd Pkt Len Std", "Bwd Pkt Len Max", 
    "Bwd Pkt Len Min", "Bwd Pkt Len Mean", "Bwd Pkt Len Std", "Flow Byts/s", 
    "Flow Pkts/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", 
    "Flow IAT Min", "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", 
    "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Tot", "Bwd IAT Mean", 
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", 
    "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Len", 
    "Bwd Header Len", "Fwd Pkts/s", "Bwd Pkts/s", "Pkt Len Min", 
    "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var", 
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", 
    "ACK Flag Cnt", "URG Flag Cnt", "CWE Flag Count", "ECE Flag Cnt", 
    "Down/Up Ratio", "Pkt Size Avg", "Fwd Seg Size Avg", "Bwd Seg Size Avg", 
    "Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg", "Bwd Byts/b Avg", 
    "Bwd Pkts/b Avg", "Bwd Blk Rate Avg", "Subflow Fwd Pkts", "Subflow Fwd Byts", 
    "Subflow Bwd Pkts", "Subflow Bwd Byts", "Init Fwd Win Byts", 
    "Init Bwd Win Byts", "Fwd Act Data Pkts", "Fwd Seg Size Min", "Active Mean", 
    "Active Std", "Active Max", "Active Min", "Idle Mean", "Idle Std", 
    "Idle Max", "Idle Min"
]

# Leaking features that cause artificial 100% accuracy and fail in production.
# These capture OS-specific socket properties and static ports rather than behavioral patterns.
LEAKING_COLUMNS = [
    "Dst Port", 
    "Fwd Seg Size Min", 
    "Init Fwd Win Byts", 
    "Init Bwd Win Byts", 
    "Fwd Header Len", 
    "Bwd Header Len"
]

def load_and_clean_file_chunked(file_path, chunksize=100_000):
    """
    RAM-safe chunked loader.
    Cleans chunks, drops leaking columns to prevent model overfit, 
    and samples benign rows to control dataset size.
    """
    print(f"Reading '{os.path.basename(file_path)}' in chunks of {chunksize:,} rows...")
    attack_dfs = []
    benign_dfs = []

    # Features we keep (drop Timestamp and the leaking columns)
    features_to_keep = [c for c in FEATURE_COLUMNS if c != 'Timestamp' and c not in LEAKING_COLUMNS]

    try:
        for i, chunk in enumerate(pd.read_csv(file_path, chunksize=chunksize)):
            # Clean column names
            chunk.columns = chunk.columns.str.strip()

            # Drop duplicated header rows
            if 'Label' in chunk.columns:
                chunk = chunk[chunk['Label'] != 'Label']
            else:
                continue

            # Convert to numeric, replace inf/nan
            for col in FEATURE_COLUMNS:
                if col == 'Timestamp' or col not in chunk.columns:
                    continue
                chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
            
            # Fill numeric gaps
            chunk_features = [c for c in FEATURE_COLUMNS if c != 'Timestamp' and c in chunk.columns]
            chunk[chunk_features] = chunk[chunk_features].replace([np.inf, -np.inf], np.nan).fillna(0.0)

            # Create target column
            chunk['is_attack'] = (chunk['Label'].astype(str).str.strip().str.lower() != 'benign').astype(int)

            # Extract model features + target label
            # Create any missing columns as zeros (schema protection)
            for col in features_to_keep:
                if col not in chunk.columns:
                    chunk[col] = 0.0

            cleaned = chunk[features_to_keep + ['is_attack']].copy()

            attacks = cleaned[cleaned['is_attack'] == 1]
            benigns = cleaned[cleaned['is_attack'] == 0]

            rng_seed = 42 + i
            if len(attacks) > 0:
                # To prevent dataset from exploding when processing all files,
                # we sample attack rows if there are too many in a single chunk.
                sample_att = min(15_000, len(attacks))
                attack_dfs.append(attacks.sample(n=sample_att, random_state=rng_seed) if len(attacks) > sample_att else attacks)
            if len(benigns) > 0:
                # Downsample benigns to control RAM and balance files
                sample_ben = min(10_000, len(benigns))
                benign_dfs.append(benigns.sample(n=sample_ben, random_state=rng_seed) if len(benigns) > sample_ben else benigns)

    except Exception as e:
        print(f"  Error reading {file_path}: {e}")
        return pd.DataFrame(), pd.DataFrame()

    all_attacks = pd.concat(attack_dfs, ignore_index=True) if attack_dfs else pd.DataFrame()
    all_benigns = pd.concat(benign_dfs, ignore_index=True) if benign_dfs else pd.DataFrame()

    print(f"    -> {len(all_attacks):,} attack rows | {len(all_benigns):,} sampled benign rows")
    return all_attacks, all_benigns

def preprocess_pipeline():
    raw_dir = r"d:\SOC\data\raw"
    processed_dir = r"d:\SOC\data\processed"
    os.makedirs(processed_dir, exist_ok=True)
    
    # Process all available 10 raw CSV files for maximum diversity
    files_to_process = [
        "02-14-2018.csv", "02-15-2018.csv", "02-16-2018.csv", 
        "02-20-2018.csv", "02-21-2018.csv", "02-22-2018.csv", 
        "02-23-2018.csv", "02-28-2018.csv", "03-01-2018.csv", 
        "03-02-2018.csv"
    ]
    
    all_attack_dfs = []
    all_benign_dfs = []
    
    print("Loading and cleaning files (chunked, RAM-safe, leakage removed):")
    for filename in files_to_process:
        file_path = os.path.join(raw_dir, filename)
        if not os.path.exists(file_path):
            print(f"  WARNING: '{file_path}' not found - skipping.")
            continue
        attacks, benigns = load_and_clean_file_chunked(file_path)
        if not attacks.empty:
            all_attack_dfs.append(attacks)
        if not benigns.empty:
            all_benign_dfs.append(benigns)
            
    if not all_attack_dfs:
        raise RuntimeError("No data files were processed. Check your raw data directory.")
        
    print("\nCombining across files...")
    full_attacks = pd.concat(all_attack_dfs, ignore_index=True)
    full_benigns = pd.concat(all_benign_dfs, ignore_index=True)
    
    n_attacks = len(full_attacks)
    n_benigns = len(full_benigns)
    print(f"Total attacks collected: {n_attacks:,}")
    print(f"Total benigns collected: {n_benigns:,}")
    
    # Perform 1:1 balance downsampling
    if n_benigns > n_attacks:
        print(f"Downsampling benign to {n_attacks:,} rows...")
        full_benigns = full_benigns.sample(n=n_attacks, random_state=42)
    else:
        print(f"Downsampling attack to {n_benigns:,} rows...")
        full_attacks = full_attacks.sample(n=n_benigns, random_state=42)
        
    balanced_df = pd.concat([full_benigns, full_attacks], ignore_index=True)
    balanced_df = balanced_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    # CRITICAL: Deduplicate before split (12.6% exact row overlap between train/test found in audit)
    n_before = len(balanced_df)
    features_to_keep = [c for c in FEATURE_COLUMNS if c != 'Timestamp' and c not in LEAKING_COLUMNS]
    balanced_df = balanced_df.drop_duplicates(subset=features_to_keep).reset_index(drop=True)
    print(f"Removed {n_before - len(balanced_df):,} duplicate rows ({(n_before - len(balanced_df))/n_before*100:.1f}%)")
    
    print(f"\nBalanced dataset shape: {balanced_df.shape}")
    print(f"Class distribution:\n{balanced_df['is_attack'].value_counts()}")
    
    # Split: Train (70%), Val (15%), Test (15%)
    print("\nSplitting into Train (70%), Val (15%), and Test (15%)...")
    train_df, temp_df = train_test_split(
        balanced_df, test_size=0.30, random_state=42, stratify=balanced_df['is_attack']
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df['is_attack']
    )
    
    print(f"Train size : {train_df.shape}")
    print(f"Val size   : {val_df.shape}")
    print(f"Test size  : {test_df.shape}")
    
    print("\nSaving splits to data/processed/...")
    train_df.to_csv(os.path.join(processed_dir, "train.csv.gz"), index=False, compression="gzip")
    val_df.to_csv(os.path.join(processed_dir, "val.csv.gz"),   index=False, compression="gzip")
    test_df.to_csv(os.path.join(processed_dir, "test.csv.gz"), index=False, compression="gzip")
    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    preprocess_pipeline()
