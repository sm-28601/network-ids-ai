"""Consume flow JSON from Kafka, run the final model, publish predictions."""

from __future__ import annotations

import json
import os
import pickle

import pandas as pd

from src.inference.pcap_to_inference import FEATURES, MODEL_PATH


def main() -> None:
    from confluent_kafka import Consumer, Producer

    bootstrap = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
    input_topic = os.environ.get("KAFKA_INPUT_TOPIC", "network-flows")
    output_topic = os.environ.get("KAFKA_OUTPUT_TOPIC", "network-predictions")
    consumer = Consumer({"bootstrap.servers": bootstrap, "group.id": os.environ.get("KAFKA_GROUP_ID", "network-ids-inference"), "auto.offset.reset": "earliest"})
    producer = Producer({"bootstrap.servers": bootstrap})
    with MODEL_PATH.open("rb") as handle:
        saved = pickle.load(handle)
    model = saved["model"] if isinstance(saved, dict) else saved
    consumer.subscribe([input_topic])
    print(f"Consuming {input_topic}; publishing predictions to {output_topic}")
    try:
        while True:
            message = consumer.poll(1.0)
            if message is None:
                continue
            if message.error():
                raise RuntimeError(message.error())
            record = json.loads(message.value().decode("utf-8"))
            missing = sorted(set(FEATURES) - set(record))
            if missing:
                raise ValueError(f"Flow record missing model features: {missing}")
            X = pd.DataFrame([[record[feature] for feature in FEATURES]], columns=FEATURES).apply(pd.to_numeric, errors="coerce").fillna(0)
            probability = float(model.predict_proba(X)[:, 1][0])
            prediction = {"attack_probability": probability, "prediction": int(probability >= 0.5), "flow": record}
            producer.produce(output_topic, json.dumps(prediction).encode("utf-8"))
            producer.poll(0)
            producer.flush()
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
