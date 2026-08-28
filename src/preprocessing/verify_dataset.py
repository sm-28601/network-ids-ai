import os
import glob
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

PROCESSED_DIR = os.path.join("data", "processed", "CICIDS2017")


# ============================================================
# MAIN VERIFICATION
# ============================================================

def verify_dataset():

    print("=" * 70)
    print("CIC-IDS2017 CLEANED DATASET VERIFICATION")
    print("=" * 70)

    # Find all CSV files
    files = glob.glob(os.path.join(PROCESSED_DIR, "*.csv"))

    if not files:
        print("\nERROR: No CSV files found!")
        print(f"Expected location: {PROCESSED_DIR}")
        return

    print(f"\nFound {len(files)} cleaned CSV files")

    total_rows = 0
    total_missing = 0
    total_duplicates = 0
    total_infinite = 0

    all_checks_passed = True

    expected_columns = None

    # ========================================================
    # VERIFY EACH FILE
    # ========================================================

    for file in sorted(files):

        filename = os.path.basename(file)

        print("\n" + "-" * 70)
        print(f"FILE: {filename}")
        print("-" * 70)

        try:
            df = pd.read_csv(file)

        except Exception as e:
            print(f"ERROR reading file: {e}")
            all_checks_passed = False
            continue

        rows, columns = df.shape

        total_rows += rows

        print(f"Rows: {rows:,}")
        print(f"Columns: {columns}")

        # ----------------------------------------------------
        # 1. Column count
        # ----------------------------------------------------

        if columns == 79:
            print("✓ Column count: 79")
        else:
            print(f"✗ Column count: {columns} (expected 79)")
            all_checks_passed = False

        # ----------------------------------------------------
        # 2. Label column
        # ----------------------------------------------------

        if " Label" in df.columns:
            label_column = " Label"
        elif "Label" in df.columns:
            label_column = "Label"
        else:
            print("✗ Label column NOT found")
            all_checks_passed = False
            label_column = None

        if label_column:
            print(f"✓ Label column found: '{label_column}'")

        # ----------------------------------------------------
        # 3. Missing values
        # ----------------------------------------------------

        missing = df.isnull().sum().sum()

        total_missing += missing

        if missing == 0:
            print("✓ Missing values: 0")
        else:
            print(f"✗ Missing values: {missing}")
            all_checks_passed = False

        # ----------------------------------------------------
        # 4. Duplicate rows
        # ----------------------------------------------------

        duplicates = df.duplicated().sum()

        total_duplicates += duplicates

        if duplicates == 0:
            print("✓ Duplicate rows: 0")
        else:
            print(f"✗ Duplicate rows: {duplicates}")
            all_checks_passed = False

        # ----------------------------------------------------
        # 5. Infinite values
        # ----------------------------------------------------

        numeric_df = df.select_dtypes(include=[np.number])

        infinite_values = np.isinf(numeric_df).sum().sum()

        total_infinite += infinite_values

        if infinite_values == 0:
            print("✓ Infinite values: 0")
        else:
            print(f"✗ Infinite values: {infinite_values}")
            all_checks_passed = False

        # ----------------------------------------------------
        # 6. Numeric feature verification
        # ----------------------------------------------------

        if label_column:

            feature_columns = [
                col for col in df.columns
                if col != label_column
            ]

            non_numeric_columns = df[feature_columns].select_dtypes(
                exclude=[np.number]
            ).columns.tolist()

            if len(non_numeric_columns) == 0:
                print("✓ All feature columns are numeric")
            else:
                print("✗ Non-numeric feature columns:")
                for col in non_numeric_columns:
                    print(f"   - {col}")
                all_checks_passed = False

            # ------------------------------------------------
            # 7. Empty labels
            # ------------------------------------------------

            empty_labels = df[label_column].isnull().sum()

            if empty_labels == 0:
                print("✓ Empty labels: 0")
            else:
                print(f"✗ Empty labels: {empty_labels}")
                all_checks_passed = False

            # ------------------------------------------------
            # 8. Label distribution
            # ------------------------------------------------

            print("\nLabel Distribution:")

            label_counts = df[label_column].value_counts()

            for label, count in label_counts.items():

                percentage = (count / len(df)) * 100

                print(
                    f"  {str(label):35s} "
                    f"{count:10,} "
                    f"({percentage:6.2f}%)"
                )

        # ----------------------------------------------------
        # 9. Save column structure for comparison
        # ----------------------------------------------------

        if expected_columns is None:

            expected_columns = list(df.columns)

        else:

            if list(df.columns) == expected_columns:
                print("✓ Column structure matches other files")
            else:
                print("✗ Column structure differs")
                all_checks_passed = False


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 70)

    print(f"\nCSV files checked:       {len(files)}")
    print(f"Total rows verified:     {total_rows:,}")
    print(f"Total missing values:    {total_missing:,}")
    print(f"Total duplicate rows:    {total_duplicates:,}")
    print(f"Total infinite values:   {total_infinite:,}")

    print("\n" + "-" * 70)

    if all_checks_passed:

        print("✓ ALL VERIFICATION CHECKS PASSED")
        print("✓ Dataset is ready for the next preprocessing stage.")

    else:

        print("✗ SOME VERIFICATION CHECKS FAILED")
        print("Please fix the issues before continuing.")

    print("-" * 70)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    verify_dataset()