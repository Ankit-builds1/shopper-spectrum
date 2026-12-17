import json
from difflib import get_close_matches
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "artifacts"


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def predict(model, days, orders, spend):
    v = np.array([days, orders, spend])
    if not np.isfinite(v).all() or days < 0 or orders < 1 or spend <= 0:
        raise ValueError("Enter valid purchase history")
    x = (np.log1p(v) - model["mean"]) / model["scale"]
    return model["labels"][np.linalg.norm(model["centers"] - x, axis=1).argmin()]


def find_products(graph, query):
    """Resolve full names and suggest alternatives for partial or misspelled names."""

    def normalize(text):
        return " ".join(text.upper().split())

    key = normalize(query)
    if not key:
        return None, []
    if query.strip().upper() in graph:
        return query.strip().upper(), []
    matches = [item for item in graph if key == normalize(item)]
    if len(matches) == 1:
        return matches[0], []
    partial = [item for item in graph if key in normalize(item)]
    partial.sort(key=lambda item: (len(item), item))
    return None, partial[:5] or get_close_matches(key, graph, n=5, cutoff=0.7)
