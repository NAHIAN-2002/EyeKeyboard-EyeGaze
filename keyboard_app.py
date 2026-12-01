"""EyeKeyboard - the gaze-typing keyboard.

    python keyboard_app.py --mock        mouse acts as the eyes (no webcam needed)
    python keyboard_app.py               real gaze (calibrates on first run)

Keys on the physical keyboard:
    Space / Enter  = the SWITCH ("select"; an external switch usually sends one of these)
    n / Tab        = "next" (step scanning, with --scan-step)
    m  gaze <-> scanning      two quick Space presses in gaze mode also start scanning
    q / Esc  quit    c  recalibrate    a  quick accuracy re-check (corrects drift / top-of-screen error)
    d  one-dot drift fix    v  show/hide camera window    k  bigger / smaller keys    [ ]  pointer less / more smoothing
    r  rest / wake   + / -  slower / faster (dwell time, or scan step in scanning mode)
    mock mode only:  o  simulate looking away    b  simulate a deliberate blink

Evaluation: each session writes timings/counts (no typed text) to data/logs/; see eval_tool.py.
Copy-typing study: --study 10.
Suggestions learn from what you speak (data/personal_model.json, stays on this computer; see
prediction_tool.py). Use --no-learning to switch learning off.
Voices: on screen PHRASES > VOICE. Clone a voice with voice_tool.py (see README).
"""
import argparse
import sys
import time

import cv2

from config import CALIBRATION_FILE, PHRASES_FILE, UIConfig, UserSettings
from main import (WINDOW, accuracy_screen, add_common_args, build_config, calibration_screen, camera_update, drift_screen,
                  is_quit, key_pressed, open_source, setup_window, toggle_camera_view)
from evaluation import (STUDY_PHRASES, EventLogger, StudySession, compute_metrics, format_summary, load_events,
                        load_phrases)
from prediction import build_default_suggester
from speech import build_default_services
from ui import ConsoleServices, KeyboardApp, PhraseBook


def run(app, source, tracker, cfg, settings):
    while True:
        sample = source.read()
        key = key_pressed()
        if is_quit(key):
            return
        if key == ord("v"):
            toggle_camera_view()
        if key == ord("c") and tracker is not None:
            cal = calibration_screen(tracker, cfg)
            if cal is not None:
                cal.save(CALIBRATION_FILE)
                tracker.set_calibration(cal)
            continue
        if key == ord("d") and tracker is not None and tracker.calibrated:
            drift_screen(tracker, cfg)
            continue
        if key == ord("a") and tracker is not None and tracker.calibrated:
            accuracy_screen(tracker, cfg)
            continue
        if key in (ord("["), ord("]")) and hasattr(source, "set_smoothing"):
            lvl = source.set_smoothing(source.smoothing_level + (1 if key == ord("]") else -1))
            app.say(f"Pointer smoothing {lvl}/5 ({'direct' if lvl == 1 else 'steadiest' if lvl == 5 else 'balanced'})")
            settings.smoothing = lvl
            settings.save()
            continue
        if key == ord("k"):
            settings.key_size = app.cycle_key_size()
            settings.save()
            continue
        if key == ord("r"):
            if app.state.mode == "rest":
                app.state.set_mode("letters")
                app.dwell.reset()
            else:
                app.enter_rest()
        elif key == ord("o") and tracker is None:
            source.simulate_away = not source.simulate_away
        elif key == ord("b") and tracker is None:
            source.blink(0.7)
        elif key in (32, 13):
            app.switch("select")
        elif key in (ord("n"), 9):
            app.switch("next")
        elif key == ord("m"):
            app.set_input_mode("dwell" if app.input_mode == "scan" else "scan",
                               app.last_sample.t if app.last_sample else time.monotonic())
        elif key in (ord("+"), ord("=")):
            app.adjust_dwell(+0.1)
        elif key in (ord("-"), ord("_")):
            app.adjust_dwell(-0.1)
        if sample is None:
            continue
        camera_update(tracker, sample)
        cv2.imshow(WINDOW, app.step(sample))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--dwell", type=float, default=None, help="base dwell time in seconds (default 1.0)")
    ap.add_argument("--no-log", action="store_true", help="do not write the evaluation log (data/logs/)")
    ap.add_argument("--log-text", action="store_true",
                    help="also record typed text in the log (research use, with the user's consent)")
    ap.add_argument("--label", default="", help="free label stored in the log (e.g. participant or condition)")
    ap.add_argument("--study", type=int, metavar="N", default=0,
                    help="copy-typing study: N phrases shown one by one (SPEAK submits; implies --no-learning)")
    ap.add_argument("--study-file", help="text file with one study phrase per line")
    ap.add_argument("--no-learning", action="store_true", help="do not learn from what is typed or spoken")
    ap.add_argument("--silent", action="store_true", help="no speech engine: print spoken text to the console")
    ap.add_argument("--input", choices=("dwell", "scan"), default="dwell",
                    help="start in gaze (dwell) or scanning (blink / switch) mode")
    ap.add_argument("--scan-interval", type=float, default=1.2, help="seconds each row/key is highlighted")
    ap.add_argument("--scan-step", action="store_true", help="step scanning: 'n' advances, Space selects")
    ap.add_argument("--blink-style", choices=("long", "double", "both"), default="long",
                    help="deliberate blink = one long blink, two quick blinks, or either")
    ap.add_argument("--auto-rest", type=float, default=0.0, help="go to rest after N idle seconds (0 = off)")
    args = ap.parse_args(argv)

    cfg = build_config(args)
    settings = UserSettings.load()
    if not 0.4 <= args.scan_interval <= 4.0:
        sys.exit("--scan-interval must be between 0.4 and 4 seconds")
    cfg.blink_style = args.blink_style
    ui = UIConfig(key_size=args.keys or settings.key_size, auto_rest_s=args.auto_rest, input_mode=args.input, scan_interval_s=args.scan_interval,
                  scan_auto=not args.scan_step)
    if args.dwell is not None:
        if not 0.3 <= args.dwell <= 5.0:
            sys.exit("--dwell must be between 0.3 and 5 seconds")
        ui.dwell_s = args.dwell
    setup_window(cfg, args.windowed)
    tracker, app, logger = None, None, None
    try:
        opened = open_source(args, cfg)
        if opened is None:
            return 1
        source, tracker = opened
        phrases = PhraseBook.load(PHRASES_FILE)
        services = None if args.silent else build_default_services(phrases.phrases)
        if services is None:
            if not args.silent:
                print("No speech engine found (pip install pyttsx3; Linux: sudo apt install espeak-ng). "
                      "Speech will only be printed.")
            services = ConsoleServices()
        suggester = build_default_suggester(learning=not (args.no_learning or args.study))
        app = KeyboardApp(cfg, ui, services=services, suggester=suggester, phrases=phrases)
        if not args.no_log:
            logger = EventLogger(log_text=args.log_text, label=args.label, header={
                "input_mode": args.input, "dwell_s": ui.dwell_s, "scan_interval_s": ui.scan_interval_s,
                "blink_style": args.blink_style, "study": args.study, "mock": bool(args.mock),
                "learning": not (args.no_learning or args.study)})
            app.add_observer(logger.log)
        if args.study:
            try:
                pool = load_phrases(args.study_file) if args.study_file else STUDY_PHRASES
            except (OSError, ValueError) as e:
                sys.exit(f"Cannot use the study phrases: {e}")
            app.start_study(StudySession(pool, count=args.study), time.monotonic())
        run(app, source, tracker, cfg, settings)
    finally:
        if logger is not None:
            logger.close()
            if args.study and logger.path is not None:
                print(format_summary(compute_metrics(load_events(logger.path))))
            elif logger.path is not None:
                print(f"Session log: {logger.path}  (python eval_tool.py summary)")
        if app is not None:
            app.close()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
