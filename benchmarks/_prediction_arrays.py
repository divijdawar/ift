"""Array conversion shared by the literature benchmark evaluators."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

def real_prediction_array(values: ArrayLike) -> NDArray[np.float64]:
    # Object conversion preserves booleans in mixed lists before float coercion.
    raw = np.asarray(values, dtype=object)
    if any(isinstance(value, (bool, np.bool_, complex, np.complexfloating)) for value in raw.flat):
        raise ValueError("Prediction arrays require real numbers.")
    return raw.astype(float)
