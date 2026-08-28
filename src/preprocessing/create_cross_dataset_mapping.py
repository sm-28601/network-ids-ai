"""
CIC-IDS2017 + UNSW-NB15
Cross-Dataset Feature Mapping

Purpose
-------
CIC-IDS2017 and UNSW-NB15 use different feature names.

This script creates a semantic mapping between features
that represent approximately the same network-flow concept.

IMPORTANT:
This script does NOT modify the original datasets.
It only creates a mapping file for the next preprocessing step.
"""

from pathlib import Path
import json
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "feature_compatibility"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "cross_dataset_feature_mapping.json"
)


# ============================================================
# SEMANTIC FEATURE MAPPING
# ============================================================

FEATURE_MAPPING = {

    # --------------------------------------------------------
    # FLOW BASIC INFORMATION
    # --------------------------------------------------------

    "Flow_Duration": {
        "unsw_feature": "dur",
        "description": "Duration of the network flow",
        "mapping_type": "direct"
    },

    # --------------------------------------------------------
    # PACKET COUNTS
    # --------------------------------------------------------

    "Total_Fwd_Packets": {
        "unsw_feature": "spkts",
        "description": "Number of source/forward packets",
        "mapping_type": "direct"
    },

    "Total_Backward_Packets": {
        "unsw_feature": "dpkts",
        "description": "Number of destination/backward packets",
        "mapping_type": "direct"
    },

    # --------------------------------------------------------
    # BYTE COUNTS
    # --------------------------------------------------------

    "Total_Length_of_Fwd_Packets": {
        "unsw_feature": "sbytes",
        "description": "Total source/forward bytes",
        "mapping_type": "direct"
    },

    "Total_Length_of_Bwd_Packets": {
        "unsw_feature": "dbytes",
        "description": "Total destination/backward bytes",
        "mapping_type": "direct"
    },

    # --------------------------------------------------------
    # PACKET SIZE
    # --------------------------------------------------------

    "Fwd_Packet_Length_Mean": {
        "unsw_feature": "smeansz",
        "description": "Mean source/forward packet size",
        "mapping_type": "approximate"
    },

    "Bwd_Packet_Length_Mean": {
        "unsw_feature": "dmeansz",
        "description": "Mean destination/backward packet size",
        "mapping_type": "approximate"
    },

    # --------------------------------------------------------
    # PACKET RATE
    # --------------------------------------------------------

    "Fwd_Packets/s": {
        "unsw_feature": "spkts",
        "description": "Forward/source packet rate derived from packet count and duration",
        "mapping_type": "derived"
    },

    "Bwd_Packets/s": {
        "unsw_feature": "dpkts",
        "description": "Backward/destination packet rate derived from packet count and duration",
        "mapping_type": "derived"
    },

    # --------------------------------------------------------
    # TCP WINDOW
    # --------------------------------------------------------

    "Init_Win_bytes_forward": {
        "unsw_feature": "swin",
        "description": "Forward/source TCP window related feature",
        "mapping_type": "approximate"
    },

    "Init_Win_bytes_backward": {
        "unsw_feature": "dwin",
        "description": "Backward/destination TCP window related feature",
        "mapping_type": "approximate"
    },

    # --------------------------------------------------------
    # TCP TTL
    # --------------------------------------------------------

    "Fwd_Header_Length": {
        "unsw_feature": "sttl",
        "description": "Forward/source-side TCP/IP related flow information",
        "mapping_type": "approximate"
    },

    "Bwd_Header_Length": {
        "unsw_feature": "dttl",
        "description": "Backward/destination-side TCP/IP related flow information",
        "mapping_type": "approximate"
    },

    # --------------------------------------------------------
    # PORTS
    # --------------------------------------------------------

    "Destination_Port": {
        "unsw_feature": "dsport",
        "description": "Destination port",
        "mapping_type": "direct"
    },

}


# ============================================================
# FEATURES THAT SHOULD NOT BE FORCED INTO THE MAPPING
# ============================================================

UNMAPPED_CIC_FEATURES = [
    "ACK_Flag_Count",
    "CWE_Flag_Count",
    "ECE_Flag_Count",
    "FIN_Flag_Count",
    "Fwd_PSH_Flags",
    "Fwd_URG_Flags",
    "PSH_Flag_Count",
    "RST_Flag_Count",
    "SYN_Flag_Count",
    "URG_Flag_Count",
    "Down/Up_Ratio",
    "Idle_Max",
    "Idle_Mean",
    "Idle_Min",
    "Idle_Std",
    "Active_Max",
    "Active_Mean",
    "Active_Min",
    "Active_Std",
    "Flow_IAT_Max",
    "Flow_IAT_Mean",
    "Flow_IAT_Min",
    "Flow_IAT_Std",
    "Fwd_IAT_Max",
    "Fwd_IAT_Mean",
    "Fwd_IAT_Min",
    "Fwd_IAT_Std",
    "Fwd_IAT_Total",
    "Bwd_IAT_Max",
    "Bwd_IAT_Mean",
    "Bwd_IAT_Min",
    "Bwd_IAT_Std",
    "Bwd_IAT_Total",
]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CIC-IDS2017 + UNSW-NB15")
    print("CROSS-DATASET FEATURE MAPPING")
    print("=" * 70)

    print("\nCreating semantic feature mapping...")

    # --------------------------------------------------------
    # Print mapping
    # --------------------------------------------------------

    print("\n" + "-" * 70)
    print("FEATURE MAPPING")
    print("-" * 70)

    for index, (
        cic_feature,
        information
    ) in enumerate(
        FEATURE_MAPPING.items(),
        start=1
    ):

        print(
            f"{index:2}. "
            f"{cic_feature:35} "
            f"<-> "
            f"{information['unsw_feature']:20} "
            f"[{information['mapping_type']}]"
        )

    # --------------------------------------------------------
    # Validate against processed UNSW columns
    # --------------------------------------------------------

    unsw_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "UNSWNB15"
        / "unsw_X.csv"
    )

    if not unsw_path.exists():

        raise FileNotFoundError(
            f"UNSW feature file not found:\n{unsw_path}"
        )

    print("\n" + "-" * 70)
    print("VALIDATING UNSW FEATURES")
    print("-" * 70)

    unsw_df = pd.read_csv(
        unsw_path,
        nrows=5,
        low_memory=False
    )

    unsw_columns = set(
        unsw_df.columns
    )

    valid_mapping = {}
    invalid_mapping = {}

    for cic_feature, information in FEATURE_MAPPING.items():

        unsw_feature = information["unsw_feature"]

        if unsw_feature in unsw_columns:

            valid_mapping[cic_feature] = information

        else:

            invalid_mapping[cic_feature] = information

    print(
        f"\nMappings defined : {len(FEATURE_MAPPING)}"
    )

    print(
        f"Valid UNSW mappings: {len(valid_mapping)}"
    )

    print(
        f"Invalid mappings   : {len(invalid_mapping)}"
    )

    if invalid_mapping:

        print("\nInvalid mappings:")

        for cic_feature, information in invalid_mapping.items():

            print(
                f"  {cic_feature} -> "
                f"{information['unsw_feature']}"
            )

    # --------------------------------------------------------
    # Save mapping
    # --------------------------------------------------------

    output = {

        "description": (
            "Semantic feature mapping between "
            "CIC-IDS2017 and UNSW-NB15"
        ),

        "mapping_count": len(valid_mapping),

        "mappings": valid_mapping,

        "excluded_cic_features": (
            UNMAPPED_CIC_FEATURES
        ),

        "warning": (
            "Mappings marked approximate or derived "
            "must be validated before being used "
            "for cross-dataset model training."
        )
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=4
        )

    print("\n" + "-" * 70)
    print("OUTPUT")
    print("-" * 70)

    print(
        f"\n✓ Mapping saved:\n{OUTPUT_FILE}"
    )

    print("\n" + "=" * 70)
    print("CROSS-DATASET FEATURE MAPPING COMPLETED")
    print("=" * 70)

    print("\nNEXT STEP:")
    print(
        "Review the mapping before creating the "
        "aligned CIC/UNSW dataset."
    )


if __name__ == "__main__":
    main()