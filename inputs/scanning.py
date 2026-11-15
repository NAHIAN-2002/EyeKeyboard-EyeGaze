"""Row-column scanning for users who can only give one 'click' (a deliberate blink or a switch).

Rows of keys are highlighted one after another; a click picks the row, then the keys of that row are
highlighted and a second click picks the key. Safety keys (SOS, CLEAR, REST, WAKE...) must be confirmed
with a second click. Scanning pauses ("sleeps") after a few idle cycles so it does not tire the user.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class ScanView:
    level: str = "idle"                # idle | row | key | confirm
    row_rect: Optional[tuple] = None
    key_id: Optional[str] = None
    confirm_left: float = 0.0
    sleeping: bool = False


def group_rows(keys):
    """Cluster keys into visual rows (top to bottom), each row sorted left to right."""
    rows = []
    for k in sorted(keys, key=lambda k: (k.rect[1], k.rect[0])):
        cy = (k.rect[1] + k.rect[3]) / 2
        for r in rows:
            if r["y0"] <= cy <= r["y1"]:
                r["keys"].append(k)
                break
        else:
            rows.append({"y0": k.rect[1], "y1": k.rect[3], "keys": [k]})
    return [sorted(r["keys"], key=lambda k: k.rect[0]) for r in sorted(rows, key=lambda r: r["y0"])]


def _bbox(keys):
    return (min(k.rect[0] for k in keys), min(k.rect[1] for k in keys),
            max(k.rect[2] for k in keys), max(k.rect[3] for k in keys))


class Scanner:
    def __init__(self, ui):
        self.ui = ui
        self.interval = ui.scan_interval_s
        self.auto = ui.scan_auto
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        self.level = "pause"          # pause | row | key | confirm
        self.row = self.key = self.cycles = 0
        self.sleeping = False
        self.next_t = None            # when the highlight moves / the pause ends
        self.confirm_key = None
        self.confirm_until = 0.0
        self._rows, self._sig = [], None
        self._hist = []
        self._last_select = -1e9
        self._now = 0.0

    def adjust(self, delta):
        self.interval = min(4.0, max(0.4, round(self.interval + delta, 2)))
        return self.interval

    def _record(self, now):
        self._hist.append((now, self.level, self.row, self.key))
        del self._hist[:-60]

    def _transition(self, now, level, row=0, key=0):
        self.level, self.row, self.key, self.cycles = level, row, key, 0
        self.next_t = now + self.interval + self.ui.scan_first_hold_s
        self._hist = []
        self._record(now)

    def _begin_pause(self, now):
        self.level, self.row, self.key, self.cycles = "pause", 0, 0, 0
        self.next_t = now + self.ui.scan_pause_after_select_s
        self.confirm_key = None
        self._hist = []

    def _state_at(self, t):
        """Highlight that was showing at time t (clicks are recognised late, e.g. blinks)."""
        for (et, level, row, key) in reversed(self._hist):
            if et <= t:
                return level, row, key
        return self.level, self.row, self.key

    # ------------------------------------------------------------ layout tracking
    def _sync(self, layout, now):
        if layout.sig == self._sig:
            return
        old = self._rows[self.row] if self._rows and self.level in ("row", "key") and self.row < len(self._rows) else None
        self._rows, self._sig = group_rows(layout.keys), layout.sig
        if self.level == "confirm" and (self.confirm_key is None or layout.get(self.confirm_key.id) is None):
            self._begin_pause(now)
        elif self.level in ("row", "key"):
            ids = [k.id for k in old] if old else []
            idx = next((i for i, r in enumerate(self._rows) if [k.id for k in r] == ids), None)
            if idx is None:
                self._begin_pause(now)
            else:
                self.row = idx
                self.key = min(self.key, len(self._rows[idx]) - 1)

    # ------------------------------------------------------------ main entry point
    def update(self, now, layout, clicks=()):
        """Advance the scan. Returns the Key chosen by the user (or None)."""
        self._now = now
        self._sync(layout, now)
        if not self._rows:
            return None
        if self.level == "pause" and self.next_t is None:      # very first update: start scanning at once
            self.next_t = now
        if self.level == "confirm" and now > self.confirm_until:
            self._begin_pause(now)
        chosen = None
        for c in sorted(clicks, key=lambda c: c.t):
            if c.kind == "next":
                if self.sleeping:
                    self.sleeping = False
                    self._transition(now, "row")
                elif self.level in ("row", "key"):
                    self._advance(now)
            elif c.kind == "select":
                if c.t - self._last_select < self.ui.select_debounce_s:
                    continue
                self._last_select = c.t
                chosen = self._select(c, now)
                if chosen is not None:
                    break
        if chosen is None and self.next_t is not None and now >= self.next_t and not self.sleeping:
            if self.level == "pause":
                self._transition(now, "row")
            elif self.auto and self.level in ("row", "key"):
                self._advance(now)
        return chosen

    def _advance(self, now):
        self.next_t = now + self.interval
        if self.level == "row":
            self.row += 1
            if self.row >= len(self._rows):
                self.row, self.cycles = 0, self.cycles + 1
                if self.auto and self.cycles >= self.ui.scan_sleep_cycles:
                    self.sleeping, self.next_t = True, None
        else:
            self.key += 1
            if self.key >= len(self._rows[self.row]):
                self.key, self.cycles = 0, self.cycles + 1
                if self.cycles >= self.ui.scan_key_cycles:
                    self._transition(now, "row", row=self.row)
                    return
        self._record(now)

    def _select(self, c, now):
        if self.sleeping:                                   # the first click only wakes scanning up
            self.sleeping = False
            self._transition(now, "row")
            return None
        if self.level == "pause":
            return None
        if self.level == "confirm":
            key = self.confirm_key
            self._begin_pause(now)
            return key
        level, row, key = self._state_at(c.t_start if c.t_start is not None else c.t)
        if row >= len(self._rows) or level not in ("row", "key"):
            return None
        keys = self._rows[row]
        if level == "row":
            if len(keys) == 1:
                return self._choose(keys[0], now)
            self._transition(now, "key", row=row)
            return None
        return self._choose(keys[min(key, len(keys) - 1)], now)

    def _choose(self, key, now):
        if key.min_dwell_s >= self.ui.scan_confirm_min_dwell:
            self.level, self.confirm_key = "confirm", key
            self.confirm_until = now + self.ui.scan_confirm_s
            self.next_t = None
            self._hist = []
            return None
        self._begin_pause(now)
        return key

    # ------------------------------------------------------------ for the renderer
    def view(self):
        if self.sleeping or self.level == "pause" or not self._rows:
            return ScanView(sleeping=self.sleeping)
        if self.level == "confirm":
            return ScanView("confirm", None, self.confirm_key.id, max(0.0, self.confirm_until - self._now))
        row = self._rows[min(self.row, len(self._rows) - 1)]
        if self.level == "row":
            return ScanView("row", _bbox(row))
        return ScanView("key", _bbox(row), row[min(self.key, len(row) - 1)].id)
