"""
Verify label encoding in CIC-IDS2017 test data.
"""

import os
import sys
import pandas as pd

# Allow importing from src/utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from label_cleanup import clean_label


TEST_FILE = "data/processed/y_test.csv"


def main():

    print("=" * 70)
    print("CIC-IDS2017 TEST LABEL ENCODING VERIFICATION")
    print("=" * 70)

    if not os.path.exists(TEST_FILE):
        print(f"\n✗ File not found: {TEST_FILE}")
        return

    print(f"\nLoading: {TEST_FILE}")

    df = pd.read_csv(
        TEST_FILE,
        encoding="utf-8",
        low_memory=False
    )

    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    if "Label" not in df.columns:
        print("\n✗ Label column not found.")
        return

    labels_before = sorted(df["Label"].astype(str).unique())

    print("\n" + "-" * 70)
    print("LABELS BEFORE CLEANUP")
    print("-" * 70)

    for label in labels_before:
        print(f"  {label}")

    # Apply cleanup
    cleaned_labels = df["Label"].apply(clean_label)

    labels_after = sorted(cleaned_labels.unique())

    print("\n" + "-" * 70)
    print("LABELS AFTER CLEANUP")
    print("-" * 70)

    for label in labels_after:
        print(f"  {label}")

    corrupted_before = sum("�" in label for label in labels_before)
    corrupted_after = sum("�" in label for label in labels_after)

    print("\n" + "-" * 70)
    print("ENCODING CHECK")
    print("-" * 70)

    print(f"Unique labels before : {len(labels_before)}")
    print(f"Unique labels after  : {len(labels_after)}")
    print(f"Corrupted before     : {corrupted_before}")
    print(f"Corrupted after      : {corrupted_after}")

    if corrupted_after == 0:
        print("\n✓ ENCODING CLEANUP VERIFIED")
        print("✓ No corrupted replacement characters remain.")
    else:
        print("\n✗ Corrupted characters still remain.")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()