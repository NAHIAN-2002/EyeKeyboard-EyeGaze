"""Checks that EyeKeyboard can run on this computer and writes the result to setup_report.txt.

    python check_setup.py               full check (camera + speech included)
    python check_setup.py --no-camera   skip the camera test
    python check_setup.py --no-speech   skip the speech test
Send setup_report.txt to whoever is helping you if something fails.
"""
import argparse
import importlib
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

LINES = []
FAILS = []


def say(text=""):
    print(text)
    LINES.append(text)


def ok(msg):
    say(f"  [ OK ] {msg}")


def bad(msg, fix=""):
    FAILS.append(msg)
    say(f"  [FAIL] {msg}")
    if fix:
        say(f"         -> {fix}")


def warn(msg):
    say(f"  [warn] {msg}")


def check_python():
    say("1. Python")
    v = sys.version_info
    say(f"  {platform.platform()} | Python {v.major}.{v.minor}.{v.micro} | {sys.executable}")
    if (3, 10) <= (v.major, v.minor) <= (3, 12):
        ok("Python version is supported (3.10 - 3.12)")
    else:
        bad("Python version not supported", "install Python 3.12 and delete the .venv folder, then run start.bat")


def check_packages():
    say("2. Packages")
    for mod, required, hint in (("numpy", True, ""), ("cv2", True, ""), ("mediapipe", True, ""),
                                ("pyttsx3", True, "speech"), ("wordfreq", False, "better word suggestions"),
                                ("sounddevice", False, "cloned voices only"), ("TTS", False, "cloned voices only")):
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "")
            if mod == "mediapipe" and not hasattr(m, "solutions"):
                bad(f"mediapipe {ver} has no face-mesh module", "pip install mediapipe==0.10.21")
            else:
                ok(f"{mod} {ver}")
        except Exception as e:
            if required:
                bad(f"{mod} missing ({type(e).__name__}: {e})", "run start.bat again, or: pip install -r requirements.txt")
            else:
                warn(f"{mod} not installed ({hint}) - optional")


def check_folder():
    say("3. Data folder")
    d = ROOT / "data"
    try:
        d.mkdir(exist_ok=True)
        t = d / ".write_test"
        t.write_text("x")
        t.unlink()
        ok(f"{d} is writable")
    except OSError as e:
        bad(f"cannot write to {d}: {e}", "move the project to a folder like C:\\EyeKeyboard")


def check_camera(max_index=2):
    say("4. Camera and face tracking")
    try:
        import cv2
        from config import GazeConfig
        from gaze import GazeTracker
        from gaze.landmarks import FaceLandmarker
        from gaze.overlay import face_guidance
    except Exception as e:
        bad(f"cannot load the tracker: {type(e).__name__}: {e}")
        return
    found = False
    for index in range(max_index + 1):
        cfg = GazeConfig(camera_index=index)
        tracker = GazeTracker(cfg, landmarker=object())
        try:
            t0 = time.time()
            tracker._cap, tracker.camera_info = tracker._open_camera()
            name, w, h = tracker.camera_info
            ok(f"camera {index} opened with {name} backend, {w}x{h}, in {time.time() - t0:.1f}s")
        except RuntimeError as e:
            say(f"  camera {index}: {e}")
            continue
        found = True
        try:
            lm = FaceLandmarker()
        except Exception as e:
            bad(f"face tracker would not start: {e}")
            tracker.close()
            return
        found_frames, ears, tips, fps_t0 = 0, [], set(), time.time()
        n = 40
        for _ in range(n):
            okr, frame = tracker._cap.read()
            if not okr:
                continue
            feats = lm.process(frame)
            if feats is not None:
                found_frames += 1
                ears.append(feats.ear)
            for good, text in face_guidance(frame, feats, cfg.ear_closed):
                if not good:
                    tips.add(text)
        fps = n / max(time.time() - fps_t0, 1e-6)
        say(f"  speed: {fps:.0f} frames per second (tracking included)")
        (ok if found_frames >= n * 0.8 else bad)(
            f"face found in {found_frames}/{n} frames" + (f", eye openness about {sum(ears) / len(ears):.2f}" if ears else ""),
            "sit 50-70 cm away with light on your face" if found_frames < n * 0.8 else "")
        for tip in sorted(tips):
            warn(f"tip: {tip}")
        if fps < 12:
            warn("slow: close other programs; tracking needs at least about 15 fps")
        lm.close()
        tracker.close()
        break
    if not found:
        bad("no camera could be opened", "close Zoom/Teams/Camera, allow camera access in Windows Settings > Privacy > Camera")


def check_speech():
    say("5. Speech (you should HEAR three short sentences)")
    try:
        from speech import Pyttsx3Backend
    except Exception as e:
        bad(f"cannot load speech: {e}")
        return
    b = Pyttsx3Backend()
    try:
        t0 = time.time()
        voices = b.list_voices()
        ok(f"{len(voices)} system voice(s) found in {time.time() - t0:.1f}s, e.g. " + ", ".join(v.short_name for v in voices[:3]))
        for k, text in enumerate(("Hello, this is test number one.", "Number two.", "And number three.")):
            t0 = time.time()
            b.speak(text, voices[0].id if voices else None, 170, __import__("threading").Event())
            ok(f"sentence {k + 1} finished after {time.time() - t0:.1f}s")
        say("  (If you did not hear anything: check the volume and the default playback device.)")
    except Exception as e:
        bad(f"speech failed: {type(e).__name__}: {e}", "Windows: Settings > Time & language > Speech must list a voice; Linux: sudo apt install espeak-ng")
    finally:
        b.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--no-speech", action="store_true")
    args = ap.parse_args()
    say(f"EyeKeyboard setup check - {time.strftime('%Y-%m-%d %H:%M:%S')}")
    check_python()
    check_packages()
    check_folder()
    if not args.no_camera:
        check_camera()
    if not args.no_speech:
        check_speech()
    say("")
    say("RESULT: " + ("everything looks fine" if not FAILS else f"{len(FAILS)} problem(s) found:\n  - " + "\n  - ".join(FAILS)))
    try:
        (ROOT / "setup_report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
        print(f"\n(report saved to {ROOT / 'setup_report.txt'})")
    except OSError:
        pass
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
