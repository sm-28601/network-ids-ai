import pandas as pd
import numpy as np
import joblib
import os


# ============================================================
# CIC-IDS2017 CLASS WEIGHT GENERATION
# ============================================================

print("=" * 70)
print("CIC-IDS2017 CLASS WEIGHT GENERATION")
print("=" * 70)


TRAIN_PATH = "data/processed/train.csv"
OUTPUT_PATH = "data/processed/class_weights.pkl"


# ------------------------------------------------------------
# CHECK INPUT
# ------------------------------------------------------------

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_PATH}"
    )


# ------------------------------------------------------------
# LOAD LABELS ONLY
# ------------------------------------------------------------

print("\nLoading training labels...")

df = pd.read_csv(
    TRAIN_PATH,
    usecols=["Label", "Binary_Label"]
)

print(f"Training samples: {len(df):,}")


# ============================================================
# 1. BINARY CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("1. BINARY CLASS WEIGHTS")
print("=" * 70)


binary_counts = df["Binary_Label"].value_counts().sort_index()

total = len(df)
num_classes = len(binary_counts)

binary_weights = {}

for class_id, count in binary_counts.items():

    weight = total / (num_classes * count)

    binary_weights[int(class_id)] = float(weight)

    name = "BENIGN" if class_id == 0 else "ATTACK"

    print(
        f"{name:<10} "
        f"Samples: {count:>12,} "
        f"Weight: {weight:.6f}"
    )


# ============================================================
# 2. MULTI-CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("2. MULTI-CLASS CLASS WEIGHTS")
print("=" * 70)


class_counts = df["Label"].value_counts()

total = len(df)
num_classes = len(class_counts)

multi_class_weights = {}

for label, count in class_counts.items():

    weight = total / (num_classes * count)

    multi_class_weights[str(label)] = float(weight)

    print(
        f"{str(label):<35} "
        f"Samples: {count:>10,} "
        f"Weight: {weight:>12.6f}"
    )


# ============================================================
# 3. SAVE WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("SAVING CLASS WEIGHTS")
print("=" * 70)


weights = {
    "binary": binary_weights,
    "multiclass": multi_class_weights
}

joblib.dump(weights, OUTPUT_PATH)

print(f"\nSaved to:")
print(OUTPUT_PATH)


# ============================================================
# 4. VERIFICATION
# ============================================================

print("\n" + "=" * 70)
print("WEIGHT VERIFICATION")
print("=" * 70)


loaded_weights = joblib.load(OUTPUT_PATH)

print(
    f"\nBinary classes: "
    f"{len(loaded_weights['binary'])}"
)

print(
    f"Multi-class classes: "
    f"{len(loaded_weights['multiclass'])}"
)


print("\nBinary weights:")

for class_id, weight in loaded_weights["binary"].items():

    name = "BENIGN" if class_id == 0 else "ATTACK"

    print(
        f"  {name:<10}: {weight:.6f}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("CLASS WEIGHT GENERATION COMPLETED")
print("=" * 70)

print("\nCreated:")
print(f"  ✓ {OUTPUT_PATH}")

print("\nThe weights will be used during model training.")
print("No training or testing data was modified.")

print("\n✓ Class weight generation completed successfully.")