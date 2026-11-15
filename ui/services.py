"""Hooks the keyboard uses to talk to the outside world (speech, alarm, logging).

ConsoleServices is the default stand-in. Module 3 supplies real text-to-speech; module 6 uses
on_event() for evaluation logging.
"""
import sys
import threading
from collections import deque

from common import Voice


def default_beep():
    try:
        import winsound                                   # Windows only
        winsound.Beep(1200, 350)
    except ImportError:
        sys.stdout.write("\a")
        sys.stdout.flush()


class AlarmSound:
    """Repeating beep on a background thread until stop() is called."""

    def __init__(self, beep=None, interval=0.7):
        self._beep = beep or default_beep
        self._interval = interval
        self._stop = threading.Event()
        self._thread = None

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                self._beep()
            except Exception:
                pass
            self._stop.wait(self._interval)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class ConsoleServices:
    def __init__(self, alarm=None):
        self.alarm = alarm or AlarmSound()
        self.events = deque(maxlen=2000)        # recent (name, data) pairs
        self.listeners = []                     # callables(name, data): e.g. the evaluation logger

    def speak(self, text):
        print(f"[speak] {text}")

    def stop_speech(self):
        pass

    def sos_start(self):
        print("[SOS] alarm ON")
        self.alarm.start()

    def sos_stop(self):
        self.alarm.stop()
        print("[SOS] alarm off")

    def on_event(self, name, data):
        self.events.append((name, data))
        for fn in list(self.listeners):
            try:
                fn(name, data)
            except Exception:
                pass                            # a logging problem must never disturb the keyboard

    # ---- speech-related API (real implementations live in speech.SpeechServices) ----
    rate_wpm = 170

    def is_speaking(self):
        return False

    def status(self):
        return "idle"

    def list_voices(self, refresh=False):
        return [Voice("console", "Console voice")]

    def voice_id(self):
        return "console"

    def set_voice(self, voice_id):
        pass

    def adjust_rate(self, steps):
        pass

    def pop_error(self):
        return ""

    def close(self):
        self.alarm.stop()
