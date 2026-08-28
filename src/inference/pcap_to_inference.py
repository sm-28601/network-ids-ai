"""CICFlowMeter-to-joint-model inference for PCAP files or live capture.

CICFlowMeter must be installed separately. Set --cicflowmeter to its JAR or
executable, or CICFLOWMETER_COMMAND to a command template containing
{input} and {output}.
"""

from __future__ import annotations

import argparse
import os
import pickle
import shlex
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "joint_transfer_xgboost.pkl"
FEATURES = [
    "Fwd_Header_Length", "Bwd_Packet_Length_Mean", "Destination_Port",
    "Bwd_Header_Length", "Init_Win_bytes_backward", "Init_Win_bytes_forward",
    "Total_Length_of_Bwd_Packets", "Total_Length_of_Fwd_Packets",
    "Fwd_Packet_Length_Mean", "Total_Fwd_Packets",
]
ALIASES = {name.lower().replace(" ", "_"): name for name in FEATURES}


def extract_flows(source: Path | None, interface: str | None, cicflowmeter: str | None, output_csv: Path) -> Path:
    command_template = os.environ.get("CICFLOWMETER_COMMAND")
    if command_template:
        command = command_template.format(input=source or interface or "", output=output_csv)
        subprocess.run(shlex.split(command), check=True)
    elif not cicflowmeter:
        raise RuntimeError("Set --cicflowmeter or CICFLOWMETER_COMMAND; CICFlowMeter is not installed/configured.")
    else:
        if not source:
            raise RuntimeError("Live interface capture requires a CICFLOWMETER_COMMAND configured for your capture tool.")
        command = ["java", "-jar", cicflowmeter, "-f", str(source), "-c", str(output_csv)] if cicflowmeter.lower().endswith(".jar") else [cicflowmeter, "-f", str(source), "-c", str(output_csv)]
        subprocess.run(command, check=True)
    if not output_csv.exists():
        raise FileNotFoundError(f"CICFlowMeter did not produce {output_csv}")
    return output_csv


def map_features(flow_csv: Path) -> pd.DataFrame:
    flows = pd.read_csv(flow_csv)
    normalized = {str(column).strip().lower().replace(" ", "_"): column for column in flows.columns}
    columns = []
    for feature in FEATURES:
        source = normalized.get(feature.lower().replace(" ", "_"))
        if source is None:
            raise ValueError(f"CICFlowMeter output is missing model feature '{feature}'")
        columns.append(source)
    X = flows[columns].copy()
    X.columns = FEATURES
    return X.replace([np.inf, -np.inf], np.nan).apply(pd.to_numeric, errors="coerce").fillna(0).astype(np.float32)


def predict(flow_csv: Path, output_csv: Path) -> pd.DataFrame:
    with MODEL_PATH.open("rb") as handle:
        saved = pickle.load(handle)
    model = saved["model"] if isinstance(saved, dict) else saved
    X = map_features(flow_csv)
    probabilities = model.predict_proba(X)[:, 1]
    result = pd.DataFrame({"attack_probability": probabilities, "prediction": (probabilities >= 0.5).astype(int)})
    result.to_csv(output_csv, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CICFlowMeter flows and infer attack probabilities.")
    parser.add_argument("--pcap", type=Path)
    parser.add_argument("--interface")
    parser.add_argument("--cicflowmeter")
    parser.add_argument("--flows-csv", type=Path, help="Skip extraction and infer from an existing CICFlowMeter CSV.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "live_predictions.csv")
    args = parser.parse_args()
    if not args.flows_csv and not (args.pcap or args.interface):
        parser.error("provide --pcap, --interface, or --flows-csv")
    with tempfile.TemporaryDirectory() as temp_dir:
        flows_csv = args.flows_csv or extract_flows(args.pcap, args.interface, args.cicflowmeter, Path(temp_dir) / "flows.csv")
        result = predict(flows_csv, args.output)
    print(f"Predicted {len(result)} flows; wrote {args.output}")


if __name__ == "__main__":
    main()
