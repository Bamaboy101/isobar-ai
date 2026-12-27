"""Count the learned parameters of every published model (README "Model size").

Each histogram gradient-boosting model is a list of trees; a split node stores a
feature and a threshold, a leaf stores one value.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"high": "High", "low": "Low", "rain_reported": "Rain", "wind_max": "Wind",
          "humidity_mean": "Humidity", "pressure_mean": "Pressure"}


def main() -> None:
    rows = defaultdict(lambda: [0, 0, 0, 0])
    for path in sorted((ROOT / "models").rglob("*.joblib")):
        artifact = joblib.load(path)
        trees = [tree for iteration in artifact["model"]._predictors for tree in iteration]
        leaves = sum(int(tree.nodes["is_leaf"].sum()) for tree in trees)
        splits = sum(len(tree.nodes) for tree in trees) - leaves
        row = rows[artifact["question"]]
        row[0] += 1
        row[1] += len(trees)
        row[2] += splits
        row[3] += leaves
    print("| Variable | Models | Trees | Split nodes | Leaf values | Splits + leaves |")
    print("|---|---:|---:|---:|---:|---:|")
    total = [0, 0, 0, 0]
    for question, label in LABELS.items():
        models, trees, splits, leaves = rows[question]
        total = [a + b for a, b in zip(total, rows[question])]
        print(f"| {label} | {models} | {trees:,} | {splits:,} | {leaves:,} | {splits + leaves:,} |")
    models, trees, splits, leaves = total
    print(f"| **Total** | **{models}** | **{trees:,}** | **{splits:,}** | **{leaves:,}** | **{splits + leaves:,}** |")
    print(f"\nmean trees per model {trees / models:.2f}; mean leaf values {leaves / models:.2f}; "
          f"stored values (2 per split + leaves) {2 * splits + leaves:,}; starting values {models}")


if __name__ == "__main__":
    main()
