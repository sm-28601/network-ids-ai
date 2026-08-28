"""SHAP explanations for the leakage-free final joint XGBoost model."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "joint_transfer_xgboost.pkl"
SPLITS_DIR = PROJECT_ROOT / "data" / "processed" / "leakage_free_transfer_splits"
OUTPUT_DIR = PROJECT_ROOT / "results" / "xai"


def load_model() -> tuple[Any, list[str]]:
    with MODEL_PATH.open("rb") as handle:
        saved = pickle.load(handle)
    model = saved["model"] if isinstance(saved, dict) else saved
    features = saved.get("feature_columns") if isinstance(saved, dict) else None
    if not features:
        features = list(model.feature_names_in_)
    return model, list(features)


def load_test_data(dataset: str) -> tuple[pd.DataFrame, pd.Series]:
    prefix = dataset.lower()
    X = pd.read_csv(SPLITS_DIR / f"{prefix}_test_X.csv")
    y = pd.read_csv(SPLITS_DIR / f"{prefix}_test_y.csv").squeeze("columns")
    return X, y


def _values(explanation: shap.Explanation) -> tuple[list[str], list[float], float]:
    values = explanation.values
    if values.ndim == 3:
        values = values[:, :, 1]
    if values.ndim == 2:
        values = values[0]
    base = explanation.base_values
    if hasattr(base, "ndim") and base.ndim > 0:
        base = base[0]
    if hasattr(base, "__len__") and not isinstance(base, str):
        base = base[1] if len(base) > 1 else base[0]
    return list(explanation.feature_names), [float(value) for value in values], float(base)


def explain_row(model: Any, row: pd.DataFrame, label: int | None = None) -> dict[str, Any]:
    explainer = shap.TreeExplainer(model, model_output="raw")
    explanation = explainer(row)
    names, values, base = _values(explanation)
    contributions = sorted(
        ({"feature": name, "shap_value": value, "direction": "attack" if value > 0 else "normal", "value": float(row.iloc[0][name])} for name, value in zip(names, values)),
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )
    probability = float(model.predict_proba(row)[:, 1][0])
    result = {
        "prediction": int(probability >= 0.5),
        "attack_probability": probability,
        "actual_label": label,
        "base_value_raw": base,
        "contributions": contributions,
    }
    result["text"] = natural_language_summary(result)
    return result


def natural_language_summary(result: dict[str, Any], top_n: int = 3) -> str:
    top = result["contributions"][:top_n]
    attack = [item["feature"] for item in top if item["direction"] == "attack"]
    normal = [item["feature"] for item in top if item["direction"] == "normal"]
    parts = [f"The model estimates a {result['attack_probability']:.1%} probability of attack."]
    if attack:
        parts.append("The strongest attack-pushing features are " + ", ".join(attack) + ".")
    if normal:
        parts.append("The strongest normal-pushing features are " + ", ".join(normal) + ".")
    return " ".join(parts)


def run(dataset: str, row_index: int, sample_size: int, seed: int) -> dict[str, Any]:
    model, features = load_model()
    X, y = load_test_data(dataset)
    missing = sorted(set(features) - set(X.columns))
    if missing:
        raise ValueError(f"Test data is missing model features: {missing}")
    X = X[features]
    sample = X.sample(n=min(sample_size, len(X)), random_state=seed)
    explainer = shap.TreeExplainer(model, model_output="raw")
    global_values = explainer(sample)
    values = global_values.values
    if values.ndim == 3:
        values = values[:, :, 1]
    importance = pd.DataFrame({"feature": features, "mean_abs_shap": abs(values).mean(axis=0)})
    importance = importance.sort_values("mean_abs_shap", ascending=False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    importance.to_csv(OUTPUT_DIR / f"{dataset.lower()}_global_feature_importance.csv", index=False)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(global_values, sample, show=False, max_display=len(features))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"{dataset.lower()}_shap_summary.png", dpi=160, bbox_inches="tight")
    plt.close()
    if not 0 <= row_index < len(X):
        raise IndexError(f"row_index must be between 0 and {len(X) - 1}")
    result = explain_row(model, X.iloc[[row_index]], int(y.iloc[row_index]))
    with (OUTPUT_DIR / f"{dataset.lower()}_row_{row_index}_explanation.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate global and individual SHAP explanations.")
    parser.add_argument("--dataset", choices=["cic", "unsw"], default="unsw")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run(args.dataset, args.row, args.sample_size, args.seed)
    print(json.dumps({key: value for key, value in result.items() if key != "contributions"}, indent=2))
    print(f"Wrote SHAP artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
