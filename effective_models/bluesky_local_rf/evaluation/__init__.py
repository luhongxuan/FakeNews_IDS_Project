"""Mean log1p prediction from the three fixed forests."""
import numpy as np


def scores(estimators: list, x: np.ndarray) -> np.ndarray:
    return np.mean([model.predict(x) for model in estimators], axis=0)
