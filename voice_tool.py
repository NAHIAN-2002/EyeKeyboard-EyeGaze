"""Voice tools: list voices, test speech, clone a voice from old recordings.

    python voice_tool.py list
    python voice_tool.py say "Hello there" [--voice ID] [--rate 170]
    python voice_tool.py setup-clone                      one-time: accept licence + download model
    python voice_tool.py clone --name "My voice" --audio rec1.mp3 rec2.wav [--language en]
    python voice_tool.py delete my-voice

Cloning only works with the voice owner's consent. Recordings should be clean speech from ONE person
(no music or background voices); 10-30 seconds in total is best, at least 6 seconds is required.
"""
import argparse
import importlib.util
import sys
import time

from config import DATA_DIR
from speech import Pyttsx3Backend, SpeechSettings, VoiceStore, build_default_services
from speech.clone_tts import LICENSE_MARKER, XTTSBackend


def confirm(prompt):
    try:
        return input(prompt + " Type YES to confirm: ").strip() == "YES"
    except EOFError:
        return False


def cmd_list(args):
    store = VoiceStore()
    system = Pyttsx3Backend()
    print("System voices:")
    try:
        for v in system.list_voices():
            print(f"  {v.id:<40} {v.short_name}  {v.language}")
    except Exception as e:
        print(f"  (not available: {e})")
    print("Cloned voices:")
    profiles = store.list()
    for p in profiles:
        print(f"  clone:{p.id:<34} {p.name}  [{p.language}, {p.ref_seconds}s of reference]")
    if not profiles:
        print("  (none)")
    return 0


def cmd_say(args):
    svc = build_default_services()
    if svc is None:
        print("No speech engine found. Install pyttsx3 (Linux: sudo apt install espeak-ng).")
        return 1
    try:
        if args.voice:
            svc.set_voice(args.voice)
        if args.rate:
            svc.settings.rate_wpm = args.rate
        svc.speak(args.text)
        time.sleep(0.2)
        while svc.is_speaking():
            time.sleep(0.1)
        err = svc.pop_error()
        if err:
            print("Problem:", err)
            return 1
    except ValueError as e:
        print(e)
        return 1
    finally:
        svc.close()
    return 0


def cmd_setup_clone(args):
    missing = [m for m in ("TTS", "sounddevice") if importlib.util.find_spec(m) is None]
    if missing:
        print("Missing packages. Run:  pip install -r requirements-voice.txt")
        return 1
    print("The XTTS-v2 voice model is licensed by Coqui for NON-COMMERCIAL use (CPML: https://coqui.ai/cpml).")
    if not LICENSE_MARKER.exists() and not (args.yes or confirm("Do you accept these terms?")):
        print("Cancelled.")
        return 1
    LICENSE_MARKER.parent.mkdir(parents=True, exist_ok=True)
    LICENSE_MARKER.write_text("accepted\n")
    print("Downloading / loading the model (about 1.8 GB the first time)...")
    try:
        XTTSBackend(VoiceStore()).load_model()
    except Exception as e:
        print("Model setup failed:", e)
        return 1
    print("Done. Cloned voices now work offline.")
    return 0


def cmd_clone(args):
    store = VoiceStore()
    consent = args.yes or confirm("Is this recording YOUR OWN voice (or did the voice owner give permission)?")
    if not consent:
        print("Cancelled: cloning needs the voice owner's permission.")
        return 1
    try:
        p = store.create(args.name, args.audio, language=args.language, consent_confirmed=True,
                         consent_note="confirmed in voice_tool.py")
    except (ValueError, RuntimeError, OSError) as e:
        print("Could not create the voice:", e)
        return 1
    print(f"Created voice 'clone:{p.id}' from {p.ref_seconds}s of speech.")
    if not LICENSE_MARKER.exists():
        print("Next: python voice_tool.py setup-clone   (one-time model download), then restart the keyboard.")
    print("Choose it on the keyboard: PHRASES > VOICE.")
    return 0


def cmd_delete(args):
    if VoiceStore().delete(args.id):
        print("Deleted", args.id)
        return 0
    print("No such voice:", args.id)
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    s = sub.add_parser("say"); s.add_argument("text"); s.add_argument("--voice"); s.add_argument("--rate", type=int)
    s.set_defaults(fn=cmd_say)
    s = sub.add_parser("setup-clone"); s.add_argument("--yes", action="store_true", help="accept the licence")
    s.set_defaults(fn=cmd_setup_clone)
    s = sub.add_parser("clone"); s.add_argument("--name", required=True)
    s.add_argument("--audio", nargs="+", required=True, help="one or more recordings")
    s.add_argument("--language", default="en"); s.add_argument("--yes", action="store_true",
                                                                help="I confirm this is my own voice / I have permission")
    s.set_defaults(fn=cmd_clone)
    s = sub.add_parser("delete"); s.add_argument("id"); s.set_defaults(fn=cmd_delete)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
