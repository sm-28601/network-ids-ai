import os
import glob
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = os.path.join(
    "data",
    "processed",
    "CICIDS2017"
)

OUTPUT_DIR = os.path.join(
    "data",
    "processed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "CICIDS2017_combined.csv"
)


# ============================================================
# MAIN FUNCTION
# ============================================================

def combine_datasets():

    print("=" * 70)
    print("CIC-IDS2017 DATASET COMBINATION")
    print("=" * 70)

    # --------------------------------------------------------
    # Find cleaned CSV files
    # --------------------------------------------------------

    files = sorted(
        glob.glob(
            os.path.join(INPUT_DIR, "*.csv")
        )
    )

    if not files:

        print("\nERROR: No cleaned CSV files found.")
        print(f"Expected directory: {INPUT_DIR}")
        return

    print(f"\nFound {len(files)} CSV files")

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Remove old combined dataset if it exists
    # --------------------------------------------------------

    if os.path.exists(OUTPUT_FILE):

        print("\nExisting combined dataset found.")
        print("Removing old file...")

        os.remove(OUTPUT_FILE)

    # --------------------------------------------------------
    # Combine files one at a time
    # --------------------------------------------------------

    total_rows = 0
    header_written = False

    for index, file in enumerate(files, start=1):

        filename = os.path.basename(file)

        print("\n" + "-" * 70)
        print(
            f"[{index}/{len(files)}] Processing: {filename}"
        )
        print("-" * 70)

        # Read current file
        df = pd.read_csv(file)

        rows = len(df)

        print(f"Rows: {rows:,}")

        # Write header only for first file
        if not header_written:

            df.to_csv(
                OUTPUT_FILE,
                index=False
            )

            header_written = True

        else:

            df.to_csv(
                OUTPUT_FILE,
                mode="a",
                header=False,
                index=False
            )

        total_rows += rows

        print(
            f"Rows combined so far: {total_rows:,}"
        )

        # Free memory
        del df

    # --------------------------------------------------------
    # Final verification
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("COMBINATION COMPLETED")
    print("=" * 70)

    print(
        f"\nTotal rows combined: {total_rows:,}"
    )

    print(
        f"Output file:\n{OUTPUT_FILE}"
    )

    # Check file size
    file_size = os.path.getsize(OUTPUT_FILE)

    file_size_gb = file_size / (
        1024 ** 3
    )

    print(
        f"\nOutput file size: "
        f"{file_size_gb:.2f} GB"
    )

    print("\n✓ Dataset combination successful")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    combine_datasets()