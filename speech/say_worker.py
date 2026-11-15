"""One-shot speech worker. Runs in its OWN process (started by speech/system_tts.py), never imported.

Why: system speech engines (especially Windows SAPI5 through pyttsx3) are unreliable when one engine object is
reused for many utterances or driven from a background thread: speech can go silent after the first sentence
and stopping is slow. A fresh process per utterance always works, and killing the process stops speech at once.

Protocol: one JSON object per line on stdin, replies on stdout.
    (startup)                      prints READY when the engine is initialised
    {"cmd": "voices"}              prints {"voices": [{"id":..., "name":..., "lang":...}]}
    {"cmd": "speak", "text": ..., "voice": id-or-null, "rate": wpm}   speaks, prints DONE, exits
    {"cmd": "quit"}                exits
Errors are printed as {"error": "..."} and the process exits with a non-zero code.
"""
import json
import sys


def _reply(obj):
    print(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False), flush=True)


def _lang(v):
    langs = getattr(v, "languages", None) or []
    if not langs:
        return ""
    first = langs[0]
    if isinstance(first, bytes):
        first = first.decode("utf-8", "ignore")
    return str(first).strip("\x05\x02\x00 ")


def main():
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    try:
        import pyttsx3
        engine = pyttsx3.init()
    except Exception as e:
        _reply({"error": f"{type(e).__name__}: {e}"})
        return 2
    _reply("READY")
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        cmd = msg.get("cmd")
        try:
            if cmd == "voices":
                voices = [{"id": v.id, "name": v.name or v.id, "lang": _lang(v)}
                          for v in (engine.getProperty("voices") or [])]
                _reply({"voices": voices})
            elif cmd == "speak":
                if msg.get("voice"):
                    engine.setProperty("voice", msg["voice"])
                if msg.get("rate"):
                    engine.setProperty("rate", int(msg["rate"]))
                engine.say(str(msg.get("text", "")))
                engine.runAndWait()
                _reply("DONE")
                return 0
            elif cmd == "quit":
                return 0
        except Exception as e:
            _reply({"error": f"{type(e).__name__}: {e}"})
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
