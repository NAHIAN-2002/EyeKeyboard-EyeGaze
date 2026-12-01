"""EyeKeyboard - gaze module demo.

    python main.py            webcam gaze tracking (calibrates on first run)
    python main.py --mock     no webcam: the mouse acts as the eyes (for UI development)

Keys while running:  q / Esc quit | c recalibrate | d drift correction (look at the centre dot)
                     o simulate looking away (mock mode only)
"""
import argparse
import sys
import time

import cv2
import numpy as np

from config import CALIBRATION_FILE, GazeConfig, UserSettings
from gaze import (Calibration, CalibrationSession, CameraView, GazeTracker, MockGazeSource, REASON_TEXT,
                  face_guidance)

WINDOW = "EyeKeyboard"
CAMERA_VIEW = None            # the separate camera window (None in mock mode or with --no-camera-window)
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, AMBER, WHITE, GREY = (80, 220, 80), (60, 60, 230), (0, 190, 255), (240, 240, 240), (150, 150, 150)
CYAN = (255, 220, 0)


# ------------------------------------------------------------------ small helpers
def detect_screen_size():
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = int(root.winfo_screenwidth()), int(root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return 1920, 1080


def parse_pair(text, what):
    try:
        a, b = text.lower().split("x")
        a, b = int(a), int(b)
        if a < 1 or b < 1:
            raise ValueError
        return a, b
    except ValueError:
        sys.exit(f"Invalid {what} '{text}'. Use the form 1920x1080 / 3x3.")


def put_text(img, text, org, scale=0.9, color=WHITE, thick=2, center=False):
    if center:
        (w, _), _ = cv2.getTextSize(text, FONT, scale, thick)
        org = (org[0] - w // 2, org[1])
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def key_pressed():
    return cv2.waitKey(1) & 0xFF


def is_quit(key):
    return key in (27, ord("q"))


# ------------------------------------------------------------------ camera window
def camera_update(tracker, sample=None, target=None, note=""):
    if CAMERA_VIEW is not None and CAMERA_VIEW.enabled and tracker is not None:
        CAMERA_VIEW.update(tracker.last_frame, tracker.last_feats, sample, target, note)


def toggle_camera_view():
    if CAMERA_VIEW is not None:
        CAMERA_VIEW.toggle()


# ------------------------------------------------------------------ calibration screens
def ready_screen(tracker, cfg):
    """Instructions + live positioning checks. Starts on Space/Enter, or by itself after 4 s of good positioning."""
    W, H = cfg.screen_width, cfg.screen_height
    steady = None
    while True:
        raw = tracker.read_raw()
        canvas = np.zeros((H, W, 3), np.uint8)
        items, countdown = [(False, "Waiting for the camera...")], None
        if raw is not None:
            t, feats = raw
            items = face_guidance(tracker.last_frame, feats, cfg.ear_closed)
            camera_update(tracker, None, None, "Get ready")
            if feats is not None and all(ok for ok, _ in items):
                steady = t if steady is None else steady
                countdown = 4.0 - (t - steady)
                if countdown <= 0:
                    return True
            else:
                steady = None
        put_text(canvas, "Eye calibration", (W // 2, int(H * 0.14)), 1.6, WHITE, 3, center=True)
        n_cal = CalibrationSession.from_config(cfg).n_cal
        lines = ["Sit about 60 cm from the screen, with light on your face.",
                 "Keep your head still and look at each dot until it moves.",
                 f"{n_cal} calibration dots, then {cfg.calib_validation} accuracy-check dots (about "
                 f"{int((n_cal * 2.2 + cfg.calib_validation * 1.8) / 10) * 10 + 10} seconds).",
                 "The accuracy check measures and corrects the remaining error - look at those dots carefully too."]
        for k, line in enumerate(lines):
            put_text(canvas, line, (W // 2, int(H * 0.28) + k * int(H * 0.06)), 0.9, GREY, 2, center=True)
        for k, (ok, text) in enumerate(items[:5]):
            put_text(canvas, ("OK  " if ok else "FIX ") + text, (W // 2, int(H * 0.58) + k * int(H * 0.055)),
                     0.9, GREEN if ok else RED, 2, center=True)
        msg = "Starting in %d..." % (int(countdown) + 1) if countdown is not None else "Fix the points above to start automatically"
        put_text(canvas, msg, (W // 2, int(H * 0.88)), 1.0, AMBER, 2, center=True)
        put_text(canvas, "Space = start now    Esc = cancel", (W // 2, int(H * 0.94)), 0.7, GREY, 1, center=True)
        cv2.imshow(WINDOW, canvas)
        key = key_pressed()
        if key in (32, 13):
            return True
        if is_quit(key):
            return False


def calibration_screen(tracker, cfg):
    """Full calibration (dots + accuracy check). Returns a Calibration, or None if cancelled / failed."""
    W, H = cfg.screen_width, cfg.screen_height
    if not ready_screen(tracker, cfg):
        return None
    sess = CalibrationSession.from_config(cfg)
    tracker.calibration = None
    interim = False
    while not sess.done:
        raw = tracker.read_raw()
        canvas = np.zeros((H, W, 3), np.uint8)
        t, face_ok, live = 0.0, False, None
        if raw is not None:
            t, feats = raw
            face_ok = feats is not None
            if sess.stage == "validate" and not interim:      # show the live gaze dot while checking accuracy
                try:
                    tracker.set_calibration(sess.interim_fit(W, H))
                    interim = True
                except ValueError:
                    pass
            if face_ok and feats.ear >= cfg.ear_closed:
                sess.add_sample(t, feats.vector)
            if interim:
                live = tracker.update(t, feats)
            if sess.done:
                break
            camera_update(tracker, live, sess.target, f"Dot {sess.progress[0] + 1}/{sess.progress[1]}")
        phase, frac = sess.phase(t)
        if sess.done:
            break
        tx, ty = sess.target
        c = (int(tx * W), int(ty * H))
        check = sess.stage == "validate"
        color = CYAN if check else (AMBER if phase == "settling" else GREEN)
        cv2.circle(canvas, c, int(34 - 20 * frac), color, 3, cv2.LINE_AA)
        cv2.circle(canvas, c, 4, WHITE, -1, cv2.LINE_AA)
        if live is not None and live.input_enabled:
            cv2.circle(canvas, (int(live.x), int(live.y)), 14, WHITE, 1, cv2.LINE_AA)
        i, n = sess.progress
        cv2.rectangle(canvas, (0, H - 8), (int(W * i / n), H), color, -1)
        title = ("Accuracy check: look at the dot" if check
                 else "Look at the dot and keep your head still")
        put_text(canvas, f"{title}   ({i + 1}/{n})", (W // 2, 60), 0.9, WHITE, 2, center=True)
        put_text(canvas, "Esc = cancel", (W // 2, H - 40), 0.7, GREY, 1, center=True)
        if not face_ok:
            put_text(canvas, "Face not detected - check lighting and camera position",
                     (W // 2, H // 2), 1.0, RED, 2, center=True)
        cv2.imshow(WINDOW, canvas)
        if is_quit(key_pressed()):
            return None
    try:
        cal = sess.fit(W, H, model=cfg.calib_model)
    except (ValueError, np.linalg.LinAlgError) as e:
        print("Calibration failed:", e)
        return None
    _result_screen(cfg, cal)
    return cal


def _result_screen(cfg, cal, title="Calibration complete"):
    lines = [title]
    if cal.val_before_px is not None:
        kind = {"none": "no correction needed", "offset": "shift corrected", "gain": "scale corrected",
                "vquad": "scale and top-of-screen curve corrected"}.get(cal.correction.kind, cal.correction.kind)
        lines.append(f"Accuracy test: error {cal.val_before_px:.0f} px  ->  about {cal.val_after_px:.0f} px   ({kind})")
        if cal.region_after:
            lines.append("after correction (px):  " + "   ".join(f"{k} {v:.0f}" for k, v in sorted(cal.region_after.items())))
        err = cal.val_after_px
    else:
        err = cal.cv_rmse_px
        lines.append(f"Estimated accuracy: about {err:.0f} px")
    if err > cfg.calib_ok_px:
        lines += ["Accuracy is low. Try: more even light, camera at eye level, keep your head still.",
                  "Press a for a quick accuracy re-check, or c to calibrate again."]
    _message(cfg, lines, 6.0)
    print(f"Calibration: base model {cal.model}, correction {cal.correction.kind}, "
          f"accuracy test {cal.val_before_px} -> {cal.val_after_px} px, regions {cal.region_after}")


def accuracy_screen(tracker, cfg):
    """Quick accuracy re-check: look at ~9 dots; the measured drift/top-of-screen error is corrected. No recalibration."""
    W, H = cfg.screen_width, cfg.screen_height
    cal = tracker.calibration
    if cal is None:
        return False
    sess = CalibrationSession.from_config(cfg, only_check=True)
    start = None
    while not sess.done:
        raw = tracker.read_raw()
        canvas = np.zeros((H, W, 3), np.uint8)
        t, live = 0.0, None
        if raw is not None:
            t, feats = raw
            start = t if start is None else start
            if t - start > 1.5 and feats is not None and feats.ear >= cfg.ear_closed:
                sess.add_sample(t, feats.vector)
            live = tracker.update(t, feats)
            camera_update(tracker, live, sess.target, f"Accuracy check {sess.progress[0] + 1}/{sess.progress[1]}")
        if sess.done:
            break
        phase, frac = sess.phase(t)
        tx, ty = sess.target
        c = (int(tx * W), int(ty * H))
        cv2.circle(canvas, c, int(34 - 20 * frac), CYAN, 3, cv2.LINE_AA)
        cv2.circle(canvas, c, 4, WHITE, -1, cv2.LINE_AA)
        if live is not None and live.input_enabled:
            cv2.circle(canvas, (int(live.x), int(live.y)), 14, WHITE, 1, cv2.LINE_AA)
        i, n = sess.progress
        cv2.rectangle(canvas, (0, H - 8), (int(W * i / n), H), CYAN, -1)
        put_text(canvas, f"Accuracy check: look at each dot   ({i + 1}/{n})", (W // 2, 60), 0.9, WHITE, 2, center=True)
        put_text(canvas, "Esc = cancel", (W // 2, H - 40), 0.7, GREY, 1, center=True)
        cv2.imshow(WINDOW, canvas)
        if is_quit(key_pressed()):
            return False
    try:
        sess.correct(cal)
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
        print("Accuracy check failed:", e)
        return False
    tracker.set_calibration(cal)
    cal.save(CALIBRATION_FILE)
    _result_screen(cfg, cal, "Accuracy check complete")
    return True


def drift_screen(tracker, cfg):
    """One-point recalibration: look at the centre dot for ~2 s."""
    W, H = cfg.screen_width, cfg.screen_height
    start, vecs = None, []
    settle, total = 1.0, 2.5
    while True:
        raw = tracker.read_raw()
        canvas = np.zeros((H, W, 3), np.uint8)
        if raw is not None:
            t, feats = raw
            start = t if start is None else start
            camera_update(tracker, None, (0.5, 0.5), "Look at the centre dot")
            el = t - start
            if el >= settle and feats is not None and feats.ear >= cfg.ear_closed:
                vecs.append(feats.vector)
            if el >= total:
                break
        cv2.circle(canvas, (W // 2, H // 2), 24, AMBER, 3, cv2.LINE_AA)
        cv2.circle(canvas, (W // 2, H // 2), 4, WHITE, -1, cv2.LINE_AA)
        put_text(canvas, "Look at the centre dot", (W // 2, 60), 0.9, WHITE, 2, center=True)
        cv2.imshow(WINDOW, canvas)
        if is_quit(key_pressed()):
            return False
    if len(vecs) < cfg.calib_min_samples:
        _message(cfg, ["Drift correction failed - face not seen", "Try again with 'd'"], 2.0)
        return False
    cal = tracker.calibration
    cal.recenter(vecs, (0.5, 0.5))
    tracker.set_calibration(cal)
    cal.save(CALIBRATION_FILE)
    _message(cfg, ["Drift corrected"], 1.0)
    return True


def _message(cfg, lines, seconds):
    W, H = cfg.screen_width, cfg.screen_height
    canvas = np.zeros((H, W, 3), np.uint8)
    for k, line in enumerate(lines):
        put_text(canvas, line, (W // 2, H // 2 + 50 * k), 1.0, GREEN if k == 0 else WHITE, 2, center=True)
    cv2.imshow(WINDOW, canvas)
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if key_pressed() in (32, 13):
            break


# ------------------------------------------------------------------ live view
def live_view(source, tracker, cfg):
    W, H = cfg.screen_width, cfg.screen_height
    fps, last = 0.0, time.monotonic()
    while True:
        s = source.read()
        key = key_pressed()
        if is_quit(key):
            return
        if key == ord("v"):
            toggle_camera_view()
            continue
        if key in (ord("["), ord("]")) and hasattr(source, "set_smoothing"):
            lvl = source.set_smoothing(source.smoothing_level + (1 if key == ord("]") else -1))
            print(f"Pointer smoothing level {lvl} (1 = direct ... 5 = steadiest)")
            continue
        if key == ord("a") and tracker is not None and tracker.calibrated:
            accuracy_screen(tracker, cfg)
            continue
        if key == ord("c") and tracker is not None:
            cal = calibration_screen(tracker, cfg)
            if cal is not None:
                cal.save(CALIBRATION_FILE)
                tracker.set_calibration(cal)
            continue
        if key == ord("d") and tracker is not None and tracker.calibrated:
            drift_screen(tracker, cfg)
            continue
        if key == ord("o") and tracker is None:
            source.simulate_away = not source.simulate_away
        if s is None:
            continue

        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now

        canvas = np.full((H, W, 3), 24, np.uint8)
        pos = (int(s.x), int(s.y))
        if s.input_enabled:
            cv2.circle(canvas, pos, 22, GREEN, 3, cv2.LINE_AA)
            cv2.circle(canvas, pos, 3, GREEN, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, pos, 12, RED, 2, cv2.LINE_AA)
            put_text(canvas, REASON_TEXT.get(s.reason, s.reason), (W // 2, H // 2), 1.4, RED, 3, center=True)
            put_text(canvas, "Input is paused - look at the screen to resume", (W // 2, H // 2 + 60),
                     0.9, GREY, 2, center=True)
        status = "blink" if s.blink else ("tracking" if s.input_enabled else "paused")
        put_text(canvas, f"{status}   {fps:4.0f} fps", (20, 40), 0.8, WHITE, 2)
        put_text(canvas, "q quit | c recalibrate | d drift fix" + (" | o simulate away" if tracker is None else ""),
                 (20, H - 25), 0.6, GREY, 1)
        camera_update(tracker, s)
        cv2.imshow(WINDOW, canvas)


# ------------------------------------------------------------------ shared setup (also used by keyboard_app.py)
def add_common_args(ap):
    ap.add_argument("--mock", action="store_true", help="use the mouse instead of a webcam")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--screen", help="screen size, e.g. 1920x1080 (default: auto-detect)")
    ap.add_argument("--calib", type=int, choices=(9, 12, 20, 30), help="number of calibration dots (default 12; 9 = the classic 3x3)")
    ap.add_argument("--grid", help="advanced: plain calibration grid COLSxROWS, e.g. 5x4")
    ap.add_argument("--calib-model", choices=("classic", "auto"), default="classic",
                    help="'auto' = experimental richer gaze model (default: classic)")
    ap.add_argument("--smooth", type=int, choices=(1, 2, 3, 4, 5), help="pointer smoothing: 1 direct ... 2 default ... 5 steadiest")
    ap.add_argument("--keys", choices=("normal", "large", "xlarge"), help="key size (default large)")
    ap.add_argument("--resolution", help="camera resolution, e.g. 640x480 (default 1280x720: sharper iris, less jitter)")
    ap.add_argument("--recalibrate", action="store_true", help="ignore the saved calibration")
    ap.add_argument("--windowed", action="store_true", help="1280x720 window instead of fullscreen")
    ap.add_argument("--no-camera-window", action="store_true", help="do not open the separate camera/tracking window")
    ap.add_argument("--quick-calib", action="store_true", help="shortest calibration: 9 dots, no accuracy check")


def build_config(args):
    cfg = GazeConfig(camera_index=args.camera)
    if args.screen:
        cfg.screen_width, cfg.screen_height = parse_pair(args.screen, "--screen")
    elif args.windowed:
        cfg.screen_width, cfg.screen_height = 1280, 720
    else:
        cfg.screen_width, cfg.screen_height = detect_screen_size()
    if args.grid:
        cfg.calib_grid = parse_pair(args.grid, "--grid")
    if args.calib:
        cfg.calib_points = args.calib
    if args.quick_calib:
        cfg.calib_points, cfg.calib_validation = 9, 0
    cfg.calib_model = args.calib_model
    settings = UserSettings.load()
    cfg.smoothing_level = args.smooth or settings.smoothing
    if args.resolution:
        cfg.frame_width, cfg.frame_height = parse_pair(args.resolution, "--resolution")
    return cfg


def setup_window(cfg, windowed):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if windowed:
        cv2.resizeWindow(WINDOW, cfg.screen_width, cfg.screen_height)
    else:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def open_source(args, cfg):
    """Create the gaze source (mock or real, calibrated). Returns (source, tracker) or None if cancelled/failed."""
    if args.mock:
        mouse = [cfg.screen_width // 2, cfg.screen_height // 2]

        def on_mouse(event, x, y, flags, param):
            mouse[0], mouse[1] = x, y

        cv2.setMouseCallback(WINDOW, on_mouse)
        return MockGazeSource(cfg, lambda: tuple(mouse)), None

    global CAMERA_VIEW
    tracker = GazeTracker(cfg)
    try:
        tracker.open()
    except RuntimeError as e:
        print(e)
        return None
    if not args.no_camera_window:
        CAMERA_VIEW = CameraView(cfg, monitor=detect_screen_size())
        CAMERA_VIEW.open()
    cal = None
    if CALIBRATION_FILE.exists() and not args.recalibrate:
        try:
            cal = Calibration.load(CALIBRATION_FILE)
            if (cal.screen_w, cal.screen_h) != (cfg.screen_width, cfg.screen_height):
                cal = None                              # different screen -> must recalibrate
        except (ValueError, KeyError, OSError):
            cal = None
    while cal is None:
        cal = calibration_screen(tracker, cfg)
        if cal is None:
            print("Calibration cancelled.")
            tracker.close()
            return None
        cal.save(CALIBRATION_FILE)
    tracker.set_calibration(cal)
    return tracker, tracker


# ------------------------------------------------------------------ entry point
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args(argv)

    cfg = build_config(args)
    setup_window(cfg, args.windowed)
    tracker = None
    try:
        opened = open_source(args, cfg)
        if opened is None:
            return 1
        source, tracker = opened
        live_view(source, tracker, cfg)
    finally:
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
