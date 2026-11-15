"""Turn the eye-openness signal into deliberate 'click' events.

A natural blink lasts ~0.1-0.3 s, so it is ignored. A deliberate click is either one long blink
(0.45-1.1 s, default) or two quick blinks ('double'). The click is reported when the eyes re-open, but it
carries the time the eyes CLOSED, which is the moment the user meant (the scan highlight has moved on since).
"""
from .events import ClickEvent


class BlinkDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self._closed_at = None
        self._last_short = None      # (start, end) of the previous short blink ('double' style)

    def update(self, t, ear):
        """Feed one sample (ear=None when no face is visible). Returns a ClickEvent or None."""
        c = self.cfg
        if ear is None:                                   # face lost: forget any half-seen blink
            self._closed_at = None
            return None
        if self._closed_at is None:
            if ear < c.ear_closed:
                self._closed_at = t
            return None
        if ear < c.ear_closed + c.ear_hysteresis:          # still closed
            return None
        t0, d = self._closed_at, t - self._closed_at
        self._closed_at = None
        style = c.blink_style
        if style in ("long", "both") and c.blink_select_min_s <= d <= c.blink_select_max_s:
            self._last_short = None
            return ClickEvent(t, "select", "blink", t0)
        if style in ("double", "both") and d <= c.blink_short_max_s:
            prev = self._last_short
            if prev is not None and t0 - prev[1] <= c.blink_double_gap_s:
                self._last_short = None
                return ClickEvent(t, "select", "blink", prev[0])
            self._last_short = (t0, t)
        return None
