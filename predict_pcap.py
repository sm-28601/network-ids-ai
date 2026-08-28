from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "binary_random_forest.pkl"
RESULTS_DIR = PROJECT_ROOT / "data" / "pcap" / "results"

FEATURE_MAPPING = {
    "Destination_Port": "dst_port",
    "Flow_Duration": "flow_duration",
    "Total_Fwd_Packets": "tot_fwd_pkts",
    "Total_Backward_Packets": "tot_bwd_pkts",
    "Total_Length_of_Fwd_Packets": "totlen_fwd_pkts",
    "Total_Length_of_Bwd_Packets": "totlen_bwd_pkts",

    "Fwd_Packet_Length_Max": "fwd_pkt_len_max",
    "Fwd_Packet_Length_Min": "fwd_pkt_len_min",
    "Fwd_Packet_Length_Mean": "fwd_pkt_len_mean",
    "Fwd_Packet_Length_Std": "fwd_pkt_len_std",

    "Bwd_Packet_Length_Max": "bwd_pkt_len_max",
    "Bwd_Packet_Length_Min": "bwd_pkt_len_min",
    "Bwd_Packet_Length_Mean": "bwd_pkt_len_mean",
    "Bwd_Packet_Length_Std": "bwd_pkt_len_std",

    "Flow_Bytes/s": "flow_byts_s",
    "Flow_Packets/s": "flow_pkts_s",

    "Flow_IAT_Mean": "flow_iat_mean",
    "Flow_IAT_Std": "flow_iat_std",
    "Flow_IAT_Max": "flow_iat_max",
    "Flow_IAT_Min": "flow_iat_min",

    "Fwd_IAT_Total": "fwd_iat_tot",
    "Fwd_IAT_Mean": "fwd_iat_mean",
    "Fwd_IAT_Std": "fwd_iat_std",
    "Fwd_IAT_Max": "fwd_iat_max",
    "Fwd_IAT_Min": "fwd_iat_min",

    "Bwd_IAT_Total": "bwd_iat_tot",
    "Bwd_IAT_Mean": "bwd_iat_mean",
    "Bwd_IAT_Std": "bwd_iat_std",
    "Bwd_IAT_Max": "bwd_iat_max",
    "Bwd_IAT_Min": "bwd_iat_min",

    "Fwd_PSH_Flags": "fwd_psh_flags",
    "Fwd_URG_Flags": "fwd_urg_flags",

    "Fwd_Header_Length": "fwd_header_len",
    "Bwd_Header_Length": "bwd_header_len",

    "Fwd_Packets/s": "fwd_pkts_s",
    "Bwd_Packets/s": "bwd_pkts_s",

    "Min_Packet_Length": "pkt_len_min",
    "Max_Packet_Length": "pkt_len_max",
    "Packet_Length_Mean": "pkt_len_mean",
    "Packet_Length_Std": "pkt_len_std",
    "Packet_Length_Variance": "pkt_len_var",

    "FIN_Flag_Count": "fin_flag_cnt",
    "SYN_Flag_Count": "syn_flag_cnt",
    "RST_Flag_Count": "rst_flag_cnt",
    "PSH_Flag_Count": "psh_flag_cnt",
    "ACK_Flag_Count": "ack_flag_cnt",
    "URG_Flag_Count": "urg_flag_cnt",

    "CWE_Flag_Count": "cwr_flag_count",
    "ECE_Flag_Count": "ece_flag_cnt",

    "Down/Up_Ratio": "down_up_ratio",
    "Average_Packet_Size": "pkt_size_avg",

    "Avg_Fwd_Segment_Size": "fwd_seg_size_avg",
    "Avg_Bwd_Segment_Size": "bwd_seg_size_avg",

    "Fwd_Header_Length.1": "fwd_header_len",

    "Subflow_Fwd_Packets": "subflow_fwd_pkts",
    "Subflow_Fwd_Bytes": "subflow_fwd_byts",
    "Subflow_Bwd_Packets": "subflow_bwd_pkts",
    "Subflow_Bwd_Bytes": "subflow_bwd_byts",

    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",

    "act_data_pkt_fwd": "fwd_act_data_pkts",
    "min_seg_size_forward": "fwd_seg_size_min",

    "Active_Mean": "active_mean",
    "Active_Std": "active_std",
    "Active_Max": "active_max",
    "Active_Min": "active_min",

    "Idle_Mean": "idle_mean",
    "Idle_Std": "idle_std",
    "Idle_Max": "idle_max",
    "Idle_Min": "idle_min",
}

def stop_process_tree(process):
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        children = []
    for child in children:
        try:
            child.terminate()
        except psutil.Error:
            pass
    try:
        process.terminate()
    except OSError:
        pass
    _, alive = psutil.wait_procs(children, timeout=2)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass
    try:
        process.wait(timeout=2)
    except (subprocess.TimeoutExpired, OSError):
        try:
            process.kill()
        except OSError:
            pass
        process.wait()


def request_process_stop(process):
    if os.name == "nt":
        try:
            process.send_signal(signal.CTRL_C_EVENT)
            process.wait(timeout=5)
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
    stop_process_tree(process)


def wait_for_file_release(output_csv, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with output_csv.open("ab"):
                return
        except PermissionError:
            time.sleep(0.1)


def run_cicflowmeter(command, output_csv, duration=None):
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        shell=isinstance(command, str),
        creationflags=creationflags,
    )
    stopped_by_runner = False
    try:
        process.wait(timeout=duration)
    except subprocess.TimeoutExpired:
        stopped_by_runner = True
        request_process_stop(process)
    except KeyboardInterrupt:
        stopped_by_runner = True
        request_process_stop(process)
    if process.returncode != 0 and not stopped_by_runner:
        raise RuntimeError(f"CICFlowMeter failed with exit code {process.returncode}.")
    if stopped_by_runner and output_csv.exists():
        wait_for_file_release(output_csv)


def extract_flows(pcap_path, output_csv, cicflowmeter=None):
    template = os.environ.get("CICFLOWMETER_COMMAND")
    executable = cicflowmeter or shutil.which("cicflowmeter")
    try:
        if template:
            subprocess.run(template.format(input=str(pcap_path), output=str(output_csv)), shell=True, check=True, cwd=PROJECT_ROOT)
        elif executable:
            subprocess.run([executable, "-f", str(pcap_path), "-c", str(output_csv)], check=True, cwd=PROJECT_ROOT)
        else:
            raise RuntimeError("CICFlowMeter was not found. Install it, set CICFLOWMETER_COMMAND, or pass --cicflowmeter.")
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"CICFlowMeter failed for '{pcap_path}': {error}") from error
    if not output_csv.exists() or output_csv.stat().st_size == 0:
        raise RuntimeError("CICFlowMeter completed but generated no flow CSV.")


def capture_live(interface, output_csv, cicflowmeter=None, duration=None):
    template = os.environ.get("CICFLOWMETER_COMMAND")
    executable = cicflowmeter or shutil.which("cicflowmeter")
    try:
        if template:
            command = template.format(input=interface, output=str(output_csv), interface=interface)
            run_cicflowmeter(command, output_csv, duration)
        elif executable:
            run_cicflowmeter([executable, "-i", interface, "-c", str(output_csv)], output_csv, duration)
        else:
            raise RuntimeError("CICFlowMeter was not found. Install it, set CICFLOWMETER_COMMAND, or pass --cicflowmeter.")
    except OSError as error:
        raise RuntimeError(f"Could not start CICFlowMeter for interface '{interface}': {error}") from error
    if not output_csv.exists() or output_csv.stat().st_size == 0:
        raise RuntimeError("Live capture completed but generated no flow CSV.")


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file is missing: {MODEL_PATH}")
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as error:
        raise RuntimeError(f"Could not load model file '{MODEL_PATH}': {error}") from error
    features = list(getattr(model, "feature_names_in_", []))
    if len(features) != 70:
        raise RuntimeError(f"Expected a model with exactly 70 features, found {len(features)}.")
    if set(getattr(model, "classes_", [])) != {0, 1}:
        raise RuntimeError(f"Expected binary model classes [0, 1], found {list(model.classes_)}.")
    return model


def predict(flows, model):
    model_features = list(model.feature_names_in_)
    missing = [feature for feature in model_features if feature not in FEATURE_MAPPING or FEATURE_MAPPING[feature] not in flows.columns]
    if missing:
        raise ValueError("Required model features are missing from CICFlowMeter output: " + ", ".join(missing))
    features = pd.DataFrame({feature: flows[FEATURE_MAPPING[feature]] for feature in model_features}, index=flows.index)
    features = features.replace([np.inf, -np.inf], np.nan).apply(pd.to_numeric, errors="coerce").fillna(0)
    predictions = model.predict(features).astype(int)
    probabilities = model.predict_proba(features)
    attack_probability = probabilities[:, list(model.classes_).index(1)]
    columns = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol"]
    results = flows[[column for column in columns if column in flows.columns]].copy()
    results["prediction"] = predictions
    results["attack_probability"] = attack_probability
    results["label"] = np.where(predictions == 0, "NORMAL", "ATTACK")
    return results


def run(pcap_path=None, interface=None, cicflowmeter=None, duration=None, output_name=None):
    if not pcap_path and not interface:
        raise ValueError("Provide either --pcap or --interface.")
    if pcap_path and (not pcap_path.exists() or not pcap_path.is_file()):
        raise FileNotFoundError(f"PCAP file does not exist: {pcap_path}")
    mode = "PCAP" if pcap_path else "LIVE INTERFACE"
    source = str(pcap_path) if pcap_path else interface
    print(f"Mode: {mode}\nSource: {source}")
    with tempfile.TemporaryDirectory(prefix="cicflowmeter_") as temp_dir:
        flow_csv = Path(temp_dir) / "flows.csv"
        if pcap_path:
            print("Running CICFlowMeter on PCAP...")
            extract_flows(pcap_path, flow_csv, cicflowmeter)
        else:
            print("Capturing live traffic. Press Ctrl+C to stop...")
            capture_live(interface, flow_csv, cicflowmeter, duration)
        flows = pd.read_csv(flow_csv)
        if flows.empty:
            raise RuntimeError("No flows were generated from the PCAP.")
        print(f"Flows extracted: {len(flows)}\nLoading binary_random_forest.pkl...")
        results = predict(flows, load_model())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_stem = pcap_path.stem if pcap_path else (output_name or "live")
    output_path = RESULTS_DIR / f"{output_stem}_predictions.csv"
    results.to_csv(output_path, index=False)
    attack_count = int((results["prediction"] == 1).sum())
    print("\n" + "=" * 90 + "\nNETWORK IDS RESULTS\n" + "=" * 90)
    print(results.to_string(index=False))
    print("\nSUMMARY")
    print(f"Total flows     : {len(results)}")
    print(f"Normal flows    : {len(results) - attack_count}")
    print(f"Attack flows    : {attack_count}")
    print(f"Attack percentage: {attack_count / len(results) * 100:.2f}%")
    print(f"\nPrediction file saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Predict network attacks from a PCAP file.")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--pcap", type=Path, help="Input PCAP file")
    source_group.add_argument("--interface", help="Live network interface for CICFlowMeter capture")
    parser.add_argument("--duration", type=float, help="Stop live capture after this many seconds")
    parser.add_argument("--output-name", help="Base name for live output (default: live)")
    parser.add_argument("--cicflowmeter", help="CICFlowMeter executable path; PATH is used by default")
    args = parser.parse_args()
    pcap_path = args.pcap if args.pcap and args.pcap.is_absolute() else PROJECT_ROOT / args.pcap if args.pcap else None
    try:
        run(pcap_path, args.interface, args.cicflowmeter, args.duration, args.output_name)
    except (FileNotFoundError, RuntimeError, ValueError, pd.errors.ParserError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())