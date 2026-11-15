"""Decides when to pause input: no face, eyes closed too long, gaze off-screen, head turned away."""

REASON_TEXT = {
    "ok": "Tracking",
    "no_face": "Paused: face not visible",
    "eyes_closed": "Paused: eyes closed",
    "off_screen": "Paused: looking away from screen",
    "head_turned": "Paused: head turned away",
    "rest": "Rest mode",
}


class PresenceMonitor:
    """Feed it one observation per frame; read .enabled / .reason.

    Input is paused once a bad condition lasts longer than its grace period
    (short blinks and glances are ignored). It resumes only after everything
    has been fine for `resume_delay_s` seconds.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.enabled = True
        self.reason = "ok"
        self._bad_since = {}
        self._good_since = None

    def update(self, t, face_found, ear, gaze_norm, yaw):
        """gaze_norm: unclipped predicted gaze in 0-1 screen units, or None if unknown."""
        c = self.cfg
        outside = False
        if gaze_norm is not None:
            m = c.off_screen_margin
            outside = not (-m <= gaze_norm[0] <= 1 + m and -m <= gaze_norm[1] <= 1 + m)
        conds = {
            "no_face": not face_found,
            "eyes_closed": face_found and ear is not None and ear < c.ear_closed,
            "head_turned": face_found and yaw is not None and abs(yaw) > c.yaw_limit,
            "off_screen": face_found and outside,
        }
        grace = {"no_face": c.no_face_grace_s, "eyes_closed": c.closed_grace_s,
                 "head_turned": c.head_turn_grace_s, "off_screen": c.off_screen_grace_s}

        tripped = None
        for reason, active in conds.items():
            if active:
                since = self._bad_since.setdefault(reason, t)
                if tripped is None and t - since >= grace[reason]:
                    tripped = reason
            else:
                self._bad_since.pop(reason, None)

        if tripped is not None:
            self.enabled, self.reason, self._good_since = False, tripped, None
        elif not self.enabled:
            if any(conds.values()):
                self._good_since = None
            else:
                if self._good_since is None:
                    self._good_since = t
                if t - self._good_since >= c.resume_delay_s:
                    self.enabled, self.reason, self._good_since = True, "ok", None
        return self.enabled, self.reason
