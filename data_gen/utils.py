import numpy as np


def norm(x):
    min_val = np.min(x)
    max_val = np.max(x)
    if max_val - min_val == 0:
        return np.zeros_like(x)
    return (x - min_val) / (max_val - min_val)

def flat(data, mean=None, std=None, scaling=1.0):
    data = np.asarray(data, dtype=np.float64)

    if mean is None:
        mean = np.mean(data)
    if std is None:
        std = np.std(data)

    vmin = mean - 1.5 * std * scaling
    vmax = mean + 3.0 * std * scaling

    if vmax - vmin == 0:
        return np.zeros_like(data)

    data_clipped = np.clip(data, vmin, vmax)

    data_norm = (data_clipped - vmin) / (vmax - vmin)

    return data_norm
