from __future__ import annotations

import argparse
import sys

from network_interface import print_adapter_summary, select_interface
from predict_pcap import PROJECT_ROOT, run


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the live network IDS on the active physical adapter.")
    parser.add_argument("--interface", help="Manual interface override, such as Ethernet or Wi-Fi")
    parser.add_argument("--duration", type=float, help="Stop live capture after this many seconds")
    parser.add_argument("--output-name", default="live", help="Base name for the prediction CSV")
    parser.add_argument("--cicflowmeter", help="CICFlowMeter executable path; PATH is used by default")
    args = parser.parse_args()

    try:
        if args.interface:
            interface = args.interface
            print(f"Selected interface: {interface}\n")
        else:
            selected, adapters = select_interface()
            print_adapter_summary(adapters, selected)
            interface = selected.name
        print("\nStarting LIVE IDS...\n")
        run(None, interface, args.cicflowmeter, args.duration, args.output_name)
    except (RuntimeError, ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())