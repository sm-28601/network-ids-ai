# AI-Powered Real-Time Network Intrusion Detection System

An AI-based network intrusion detection system using CIC-IDS2017 and
UNSW-NB15 datasets.

## Planned Components

- Feature selection
- IDRandom-Forest
- XGBoost / LightGBM comparison
- Two-stage intrusion detection
- Live network traffic analysis
- Kafka streaming
- Explainable AI
- LLM-based security analysis

## PCAP and Live Inference

The same binary Random Forest pipeline supports reproducible PCAP analysis
and live interface capture. CICFlowMeter must be installed and available as
`cicflowmeter` on `PATH`. On Windows, live capture also requires Npcap or
WinPcap with packet-capture support enabled.

Run offline analysis:

```powershell
python predict_pcap.py --pcap "data\pcap\dns.cap"
```

Run live analysis with automatic physical adapter detection (stop with `Ctrl+C`
when `--duration` is omitted):

```powershell
python live_ids.py --duration 60
```

The program selects an active physical Ethernet adapter first, then Wi-Fi,
requiring an IPv4 address and default gateway. VirtualBox, WSL, Hyper-V,
Docker, Wi-Fi Direct, and other virtual adapters are excluded. To override
automatic selection for a demo, use `python live_ids.py --interface "Ethernet"`
or `python live_ids.py --interface "Wi-Fi"`. Results are written to
`data\pcap\results\` and use the same 70-feature mapping and binary model as
offline inference.
- MLflow experiment tracking