import json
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
