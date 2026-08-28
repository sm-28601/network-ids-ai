import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler


# ============================================================
# CIC-IDS2017 FEATURE SCALING
# ============================================================

print("=" * 70)
print("CIC-IDS2017 FEATURE SCALING")
print("=" * 70)


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"

X_TRAIN_PATH = "data/processed/X_train_scaled.csv"
X_TEST_PATH = "data/processed/X_test_scaled.csv"

Y_TRAIN_PATH = "data/processed/y_train.csv"
Y_TEST_PATH = "data/processed/y_test.csv"

SCALER_PATH = "data/processed/scaler.pkl"

CHUNK_SIZE = 100_000


# ------------------------------------------------------------
# CHECK INPUT FILES
# ------------------------------------------------------------

print("\nChecking input files...")

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(f"Training file not found: {TRAIN_PATH}")

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(f"Testing file not found: {TEST_PATH}")

print("✓ Training dataset found")
print("✓ Testing dataset found")


# ------------------------------------------------------------
# IDENTIFY FEATURES
# ------------------------------------------------------------

print("\n" + "-" * 70)
print("IDENTIFYING FEATURES")
print("-" * 70)

sample = pd.read_csv(TRAIN_PATH, nrows=5)

LABEL_COLUMNS = ["Label", "Binary_Label"]

feature_columns = [
    col for col in sample.columns
    if col not in LABEL_COLUMNS
]

print(f"Total columns: {len(sample.columns)}")
print(f"Feature columns: {len(feature_columns)}")

print("\nLabel columns:")
for col in LABEL_COLUMNS:
    if col in sample.columns:
        print(f"  - {col}")

print("\nFirst few features:")
for col in feature_columns[:10]:
    print(f"  - {col}")


# ------------------------------------------------------------
# CREATE SCALER
# ------------------------------------------------------------

print("\n" + "-" * 70)
print("FITTING STANDARD SCALER")
print("-" * 70)

print("Training data will be processed in chunks...")
print(f"Chunk size: {CHUNK_SIZE:,}")

scaler = StandardScaler()

total_rows = 0
chunk_number = 0


# ------------------------------------------------------------
# FIRST PASS:
# FIT SCALER ONLY ON TRAINING DATA
# ------------------------------------------------------------

for chunk in pd.read_csv(
    TRAIN_PATH,
    usecols=feature_columns,
    chunksize=CHUNK_SIZE
):

    chunk_number += 1

    # Convert everything to numeric
    chunk = chunk.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values
    chunk = chunk.replace([np.inf, -np.inf], np.nan)

    # Fill any unexpected missing values
    chunk = chunk.fillna(0)

    scaler.partial_fit(chunk)

    total_rows += len(chunk)

    print(
        f"Processed training chunk {chunk_number} | "
        f"Rows: {total_rows:,}"
    )


print("\n✓ Scaler fitted successfully")
print(f"Training rows used: {total_rows:,}")


# ------------------------------------------------------------
# SAVE SCALER
# ------------------------------------------------------------

joblib.dump(scaler, SCALER_PATH)

print(f"\nScaler saved to:")
print(SCALER_PATH)


# ------------------------------------------------------------
# FUNCTION TO SCALE DATASET
# ------------------------------------------------------------

def scale_dataset(input_path, output_path, label_output_path):

    print("\n" + "-" * 70)
    print(f"SCALING: {input_path}")
    print("-" * 70)

    first_chunk = True
    total_rows = 0
    chunk_number = 0

    for chunk in pd.read_csv(
        input_path,
        chunksize=CHUNK_SIZE
    ):

        chunk_number += 1

        # Separate labels
        labels = chunk[LABEL_COLUMNS].copy()

        # Extract features
        features = chunk[feature_columns].copy()

        # Convert to numeric
        features = features.apply(
            pd.to_numeric,
            errors="coerce"
        )

        # Replace infinite values
        features = features.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Fill unexpected missing values
        features = features.fillna(0)

        # Apply already-fitted scaler
        scaled_features = scaler.transform(features)

        # Convert back to DataFrame
        scaled_df = pd.DataFrame(
            scaled_features,
            columns=feature_columns
        )

        # Save scaled features
        scaled_df.to_csv(
            output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        # Save labels
        labels.to_csv(
            label_output_path,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False
        total_rows += len(chunk)

        print(
            f"Processed chunk {chunk_number} | "
            f"Rows: {total_rows:,}"
        )

    print(f"\n✓ Dataset scaled successfully")
    print(f"Total rows: {total_rows:,}")


# ------------------------------------------------------------
# SCALE TRAINING DATA
# ------------------------------------------------------------

scale_dataset(
    TRAIN_PATH,
    X_TRAIN_PATH,
    Y_TRAIN_PATH
)


# ------------------------------------------------------------
# SCALE TEST DATA
# ------------------------------------------------------------

scale_dataset(
    TEST_PATH,
    X_TEST_PATH,
    Y_TEST_PATH
)


# ------------------------------------------------------------
# VERIFY SCALER
# ------------------------------------------------------------

print("\n" + "-" * 70)
print("SCALER VERIFICATION")
print("-" * 70)

print(
    f"Number of features scaled: "
    f"{len(scaler.feature_names_in_)}"
)

print("\nScaler mean sample:")
print(scaler.mean_[:5])

print("\nScaler standard deviation sample:")
print(scaler.scale_[:5])


# ------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE SCALING COMPLETED")
print("=" * 70)

print("\nOutput files:")

print(f"  ✓ {X_TRAIN_PATH}")
print(f"  ✓ {X_TEST_PATH}")
print(f"  ✓ {Y_TRAIN_PATH}")
print(f"  ✓ {Y_TEST_PATH}")
print(f"  ✓ {SCALER_PATH}")

print("\nFeatures:")
print(f"  Original features: {len(feature_columns)}")
print(f"  Scaled features:   {len(feature_columns)}")

print("\nImportant:")
print("  ✓ Scaler fitted ONLY on training data")
print("  ✓ Same scaler applied to test data")
print("  ✓ No data leakage")

print("\n✓ Feature scaling completed successfully.")