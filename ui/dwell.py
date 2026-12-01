"""Dwell selection: a key fires when gaze rests on it long enough."""
from dataclasses import dataclass
from typing import Optional

from .layout import Key


@dataclass
class DwellResult:
    event: Optional[Key] = None      # key that just fired (or repeated)
    active_id: Optional[str] = None  # key currently being dwelled on
    progress: float = 0.0            # 0..1 towards firing


class DwellSelector:
    def __init__(self, ui_cfg):
        self.cfg = ui_cfg
        self.reset()

    def reset(self):
        self.active_id = None
        self.acc = 0.0            # seconds of dwell accumulated on the active key
        self.fired = False
        self._off = 0.0           # seconds spent away from the active key
        self._next_repeat = 0.0
        self._last_t = None

    def required(self, key, scale=1.0):
        return max(self.cfg.dwell_s * scale * key.factor, key.min_dwell_s)

    def _switch(self, key):
        self.active_id = key.id if key else None
        self.acc, self._off, self.fired, self._next_repeat = 0.0, 0.0, False, 0.0

    def update(self, t, x, y, enabled, layout, scale=1.0):
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.1)
        self._last_t = t
        if not enabled or layout is None:
            self._switch(None)
            return DwellResult()

        active = layout.get(self.active_id) if self.active_id else None
        if self.active_id and active is None:              # layout changed under us
            self._switch(None)
        k = layout.hit(x, y, self.cfg.hover_inflate, prefer=active, snap=getattr(self.cfg, 'snap', 0.0))

        if active is not None and k is not None and k.id == active.id:
            self._off = 0.0
            self.acc += dt
        elif active is not None:
            self._off += dt
            if self._off > self.cfg.leave_grace_s:          # really moved on
                self._switch(k)
                active = k
        else:
            self._switch(k)
            active = k

        event = None
        if active is not None:
            req = self.required(active, scale)
            if not self.fired and self.acc >= req:
                self.fired, event = True, active
                self._next_repeat = self.acc + self.cfg.repeat_s
            elif self.fired and active.repeat and self.acc >= self._next_repeat:
                event = active
                self._next_repeat += self.cfg.repeat_s
            progress = min(self.acc / req, 1.0) if req > 0 else 1.0
        else:
            progress = 0.0
        return DwellResult(event, self.active_id, progress)
