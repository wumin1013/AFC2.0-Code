"""NumPy equivalent of the exact 1-D median and quadratic speed filters used by the parser."""
import numpy as np


def median_filter(signal, size):
    if size != 3 or np.ndim(signal) != 1:
        raise ValueError("Expected 3-point speed median")
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(signal, 1, "edge"), 3), axis=1)


def savgol_filter(signal, window, degree, deriv=0, delta=1.):
    if degree != 2 or deriv not in (0, 1) or window < 5 or window % 2 != 1 or delta <= 0:
        raise ValueError("Expected an odd quadratic speed window and derivative 0 or 1")
    x = np.asarray(signal, float)
    if x.ndim != 1 or len(x) < window:
        raise ValueError("Insufficient speed samples")
    radius = window // 2
    t = np.arange(-radius, radius + 1, dtype=float)
    design = np.column_stack([np.ones(window), t, t*t])
    inverse = np.linalg.pinv(design)
    y = np.convolve(x, inverse[deriv, ::-1] / delta**deriv, mode="same")
    # The two ends are evaluations of the nearest full-window fit, never padded speeds.
    evaluation = design if not deriv else np.column_stack([0*t, np.ones(window), 2*t]) / delta
    y[:radius] = evaluation[:radius] @ (inverse @ x[:window])
    y[-radius:] = evaluation[-radius:] @ (inverse @ x[-window:])
    return y
