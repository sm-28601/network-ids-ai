"""Publish newline-delimited JSON flow records to Kafka."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    from confluent_kafka import Producer

    parser = argparse.ArgumentParser(description="Replay a flow CSV into Kafka.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--topic", default=os.environ.get("KAFKA_INPUT_TOPIC", "network-flows"))
    parser.add_argument("--bootstrap-servers", default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    args = parser.parse_args()
    producer = Producer({"bootstrap.servers": args.bootstrap_servers})
    for record in __import__("pandas").read_csv(args.csv).to_dict(orient="records"):
        producer.produce(args.topic, json.dumps(record, allow_nan=False).encode("utf-8"))
        producer.poll(0)
    producer.flush()
    print(f"Published flow records from {args.csv} to {args.topic}")


if __name__ == "__main__":
    main()
