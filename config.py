"""Central configuration for EyeKeyboard. Tune values here, not in the code."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CALIBRATION_FILE = DATA_DIR / "calibration.json"
PHRASES_FILE = DATA_DIR / "phrases.json"


@dataclass
class GazeConfig:
    # --- camera ---
    camera_index: int = 0
    frame_width: int = 1280         # a sharper picture makes the iris landmarks less jittery (try 640x480 if slow)
    frame_height: int = 720
    camera_fps: int = 30

    # --- screen (overwritten at start-up with the real screen size) ---
    screen_width: int = 1920
    screen_height: int = 1080

    # --- eyes / blinks ---
    # Eye-aspect-ratio below this = eye closed (open eye is typically 0.25-0.35).
    ear_closed: float = 0.17
    ear_hysteresis: float = 0.03    # eye counts as re-opened above ear_closed + this

    # --- deliberate blinks (used as a "click" in scanning mode) ---
    blink_style: str = "long"       # 'long' = hold a blink, 'double' = two quick blinks, 'both'
    blink_select_min_s: float = 0.45   # a blink must last at least this long (natural blinks are shorter)
    blink_select_max_s: float = 1.10   # longer closures count as resting, not as a click
    blink_short_max_s: float = 0.35    # 'double': each blink must be shorter than this ...
    blink_double_gap_s: float = 0.60   # ... and the two must follow within this time

    # --- calibration ---
    calib_points: int = 12          # 9 = classic 3x3 | 12 = 3x3 plus an extra row in the upper part (default) | 20 | 30
    calib_grid: tuple = None        # advanced: plain uniform (cols, rows) grid; overrides calib_points
    calib_margin: float = 0.08      # distance of the outer dots from the screen edge (uniform grids)
    calib_model: str = "classic"    # 'classic' (robust, default) or 'auto' (experimental richer model)
    calib_validation: int = 9       # accuracy-test dots after the calibration dots (0 = skip)
    calib_settle_s: float = 0.7     # time to let the eyes land on a dot
    calib_collect_s: float = 1.5    # time spent recording per dot
    calib_min_samples: int = 10     # re-do a dot if fewer samples than this
    calib_ok_px: float = 120.0      # warn if the measured error is larger than this (pixels)

    # --- pointer smoothing (see gaze/stabilizer.py) ---
    smoothing_level: int = 2        # 1 = most direct ... 2 = smooth and responsive (default) ... 5 = steadiest

    # --- presence / off-screen detection ---
    no_face_grace_s: float = 0.5    # face missing this long -> pause input
    closed_grace_s: float = 1.2     # eyes closed this long -> pause (normal blinks ignored)
    off_screen_grace_s: float = 0.6  # gaze outside screen this long -> pause
    head_turn_grace_s: float = 0.6  # head turned away this long -> pause
    resume_delay_s: float = 0.8     # stable, on-screen gaze needed before resuming
    off_screen_margin: float = 0.15  # gaze may overshoot the screen by this fraction
    yaw_limit: float = 0.22         # head-turn threshold (nose offset between cheeks)


@dataclass
class UIConfig:
    # --- dwell selection ---
    dwell_s: float = 1.0             # base time to hold gaze on a key (per-key factors apply)
    leave_grace_s: float = 0.30      # a glance away shorter than this keeps the progress
    hover_inflate: float = 0.20      # active key's hit-box grows by this fraction (anti-jitter)
    snap: float = 0.30               # a gaze point in a gap / just outside the keys counts for the nearest key
                                     # (fraction of the key's shorter side)
    repeat_s: float = 0.6            # hold-to-repeat interval (backspace)
    flash_s: float = 0.35            # green flash after a selection
    toast_s: float = 2.0             # how long messages stay on screen

    # --- safety / comfort ---
    sos_dwell_s: float = 2.5         # SOS needs a long, deliberate dwell
    cancel_alert_dwell_s: float = 2.0
    wake_dwell_s: float = 3.0        # leaving rest mode
    clear_dwell_s: float = 1.5       # minimum dwell for CLEAR
    rest_dwell_s: float = 1.5        # minimum dwell for REST
    auto_rest_s: float = 0.0         # go to rest after this much inactivity (0 = never)

    # --- input mode / scanning (fallback when gaze is unreliable) ---
    input_mode: str = "dwell"        # 'dwell' (gaze) or 'scan' (blink / switch)
    blink_select: bool = True        # deliberate blinks act as the scanning click
    scan_interval_s: float = 1.2     # time each row / key stays highlighted
    scan_auto: bool = True           # False = step scanning (one input advances, another selects)
    scan_first_hold_s: float = 0.4   # extra time on the first item of a row / row list
    scan_key_cycles: int = 2         # passes through a row before returning to row scanning
    scan_sleep_cycles: int = 4       # idle passes through all rows before scanning pauses
    scan_pause_after_select_s: float = 0.8
    scan_confirm_s: float = 3.0      # time allowed to confirm a safety key (SOS, CLEAR, REST, WAKE...)
    scan_confirm_min_dwell: float = 1.5   # keys with at least this min dwell need confirming
    select_debounce_s: float = 0.35  # ignore clicks closer together than this

    # --- display ---
    key_size: str = "large"         # 'normal' | 'large' | 'xlarge' (bigger keys, fewer suggestions)
    suggestions: int = 5             # suggestion slots above the keyboard
    show_gaze_dot: bool = True


SETTINGS_FILE = DATA_DIR / "user_settings.json"


@dataclass
class UserSettings:
    """Settings the user/caregiver changes while using the keyboard (kept between runs)."""
    smoothing: int = 2
    key_size: str = "large"

    def save(self, path=SETTINGS_FILE):
        import json
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps({"smoothing": self.smoothing, "key_size": self.key_size}))
        except OSError:
            pass

    @classmethod
    def load(cls, path=SETTINGS_FILE):
        import json
        try:
            d = json.loads(Path(path).read_text())
            sm = min(max(int(d.get("smoothing", 2)), 1), 5)
            ks = d.get("key_size", "large")
            return cls(sm, ks if ks in ("normal", "large", "xlarge") else "large")
        except (OSError, ValueError, TypeError, AttributeError):
            return cls()
