"""
Walk-forward validation by date.

Splits the validation set into N non-overlapping date windows (default 3) so a
threshold can be judged on robustness across time, not just aggregate score.

Leakage safety: windows are cut on the `date` axis, and feature building
already prevents windows from crossing date/session/sym boundaries, so no
single 100-tick window straddles two folds.
"""
import numpy as np


def make_walkforward_masks(val_dates, n_windows: int = 3, min_samples: int = 50):
    """
    Return a list of boolean masks over val rows, one per date window.

    val_dates : 1-D array of the date for each validation row (same order as
                the proba / y arrays).
    Windows with fewer than min_samples rows are dropped.
    """
    val_dates = np.asarray(val_dates)
    unique = sorted(set(val_dates.tolist()))
    if len(unique) == 0:
        return []
    k = max(1, len(unique) // n_windows)

    masks = []
    for i in range(n_windows):
        lo_idx = i * k
        if lo_idx >= len(unique):
            break
        hi_idx = min((i + 1) * k - 1, len(unique) - 1)
        # last window absorbs any remaining dates
        if i == n_windows - 1:
            hi_idx = len(unique) - 1
        lo, hi = unique[lo_idx], unique[hi_idx]
        m = (val_dates >= lo) & (val_dates <= hi)
        if int(m.sum()) >= min_samples:
            masks.append(m)
    return masks
