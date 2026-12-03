"""Causal, paced full-frame inspection for the existing finite AdaptiveLoop budget."""

import math
from statistics import fmean


def contrast_shape(cells):
    low = min(cells)
    # The public input is cell-mean luminance in 8-bit levels. A one-code
    # sensor fluctuation in a flat image must not become full-scale motion.
    scale = max(16., max(cells) - low)
    return tuple((v - low) / scale for v in cells)


def inspection_due(elapsed, calls, cap, age, cells, last_cells):
    # Allocate one credit on arrival and one per 0.5 s of source time.
    # This allows saved credits to be used later within the original cap.
    credits = min(cap, 1 + math.floor(2 * elapsed + 1e-9))
    if calls >= credits:
        return False
    if last_cells is None:
        return True
    change = fmean(abs(a - b) for a, b in zip(contrast_shape(cells), contrast_shape(last_cells)))
    return age + 1e-9 >= 20 / 30 or (age + 1e-9 >= 4 / 30 and change >= .08)


def paced_features(gray):
    """32 cell means of the original analysis image. No full-resolution copy."""
    height, width = gray.shape
    if height < 4 or width < 8:
        raise ValueError("analysis image too small for a 4 by 8 grid")
    cells = tuple(float(gray[r * height // 4:(r + 1) * height // 4,
                             c * width // 8:(c + 1) * width // 8].mean())
                  for r in range(4) for c in range(8))
    return {None: {"paced_luma": cells}}


class PacedDetailPolicy:
    """Pass to AdaptiveLoop; provide paced_features(frame.gray) on each tick."""

    def __init__(self):
        self.last_stamp = self.origin = self.last_attempt = self.last_cells = None
        self.initial_charge = 0

    def begin_domain(self, stamp):
        from loop import check_domain_switch
        check_domain_switch(self.last_stamp, stamp)
        self.__init__()

    def step(self, views, stamp, relevance, features, budget, detail_busy=False):
        cells = features.get(None, {}).get("paced_luma")
        if cells is None or len(cells) != 32:
            raise ValueError("paired coarse luma required")
        if self.origin is None:
            self.origin, self.initial_charge = stamp.t, budget.calls
        self.last_stamp = stamp
        if detail_busy or not budget.available():
            return None
        age = 0 if self.last_attempt is None else stamp.t - self.last_attempt
        if inspection_due(stamp.t - self.origin, budget.calls - self.initial_charge,
                          budget.call_cap - self.initial_charge, age, cells, self.last_cells):
            # In AdaptiveLoop a valid full-frame request charges before the
            # recognizer is invoked, including when the recognizer raises.
            self.last_attempt, self.last_cells = stamp.t, cells
            return dict(roi=(0., 0., 1., 1.), object_id=None)
        return None
